import Foundation
import ArgumentParser
import BasaltCore
import BasaltCloud
import BasaltInference
import BasaltServer

enum ComposeHeld: Sendable {
    case resident(any ModelOrchestrating)
    case onDemand(OnDemandModel)
    case cloud(String)
    case decision(any DecisionEngine)
    case onDemandDecision(OnDemandDecision)
    case speaker(SpeechSynthesizerLoader.LoadedSynthesizer)
    case onDemandSpeaker(OnDemandSpeechSynthesizer)
    case imageGenerator(any ImageSynthesizer)
    case onDemandImageGenerator(OnDemandImageSynthesizer)
    case imageDecoder(source: String, path: String)
}

struct ComposeStart: Sendable {
    let chat: any ModelOrchestrating
    let decider: (any DecisionEngine)?
    let decisions: (any DecisionEngine)?
    let cloudGate: CloudGate
    let startup: PipelineStages
    let besideDecode: Bool
    var admission = ComposeAdmission.machine
    var registry = PipelineRegistry([:])
    var events = ComposeEvents()
    var presetRevision: String?
}

struct ComposeAdmission: Sendable {
    var sizes: ComposeSpec.Sizes
    var budget: @Sendable () async -> (bytes: Int64, power: PowerState)

    static let machine = ComposeAdmission(sizes: ComposeCommand.sizes) { (await SystemProfiler().detectResources().gpuMemory, PowerSource.current()) }
}

actor ComposeHost {
    let services: ComposeServices
    let chat: any ModelOrchestrating
    let startDecider: (any DecisionEngine)?
    var selfDecider: (any DecisionEngine)?
    let cloudGate: CloudGate
    let startup: PipelineStages
    let besideDecode: Bool
    let admission: ComposeAdmission
    let registry: PipelineRegistry
    let events: ComposeEvents
    private(set) var spec: ComposeSpec
    private(set) var presetRevision: String?
    private(set) var held: [String: ComposeHeld] = [:]
    var failures: [String: String] = [:]
    private(set) var deployments = ComposeDeploymentBook()
    private(set) var registered: [String: [String: URL]] = [:]
    private(set) var inventory: ComposeReviewCache?
    private(set) var applying = false
    private(set) var applyEpoch: UInt64 = 0

    init(services: ComposeServices, spec: ComposeSpec, start: ComposeStart) {
        (self.services, self.spec, self.chat, self.cloudGate) = (services, spec, start.chat, start.cloudGate)
        (startDecider, selfDecider) = spec.decider == "self" ? (nil, start.decider) : (start.decider, nil)
        (self.startup, self.besideDecode, self.admission) = (start.startup, start.besideDecode, start.admission)
        (registry, events) = (start.registry, start.events)
        presetRevision = start.presetRevision
    }

    func start(defaultDecisions: (any DecisionEngine)?) async throws {
        if let media = spec.unservedMediaModels.sorted().first {
            throw BasaltError.invalidRequestStructure(details: "compose: the music: or video: block (\(media)) is not served by compose yet; serve the model with basalt serve --video, or remove the block")
        }
        held = try await loadOrderedTargets(
            Array(spec.models.keys.sorted()),
            in: spec,
            base: startupHeld()
        )
        registered = try await registerComposeAdapters(for: spec, held: held)
        try await ensureSelfDecider(spec)
        await applyExperimental(spec)
        await registry.replace(try await systems(for: spec, held: held, defaultDecisions: defaultDecisions), preset: spec, revision: presetRevision)
    }

    func startupHeld() -> [String: ComposeHeld] {
        var held: [String: ComposeHeld] = spec.answer.isEmpty ? [:] : [spec.answer: .resident(chat)]
        if let name = spec.deciderModel, spec.models[name]?.keep != .onDemand, let startDecider { held[name] = .decision(startDecider) }
        for (name, perceiver, orchestrator) in [(spec.ocr, PipelineCore.Perceiver.ocrModel, startup.ocr), (spec.speech, .speechModel, startup.audio)] {
            guard let name, let orchestrator else { continue }
            held[name] = startup.onDemand[perceiver].map(ComposeHeld.onDemand) ?? .resident(orchestrator)
        }
        return held
    }

    func load(_ name: String, in spec: ComposeSpec, visibleHeld: [String: ComposeHeld]? = nil) async throws -> ComposeHeld {
        guard let model = spec.models[name] else { throw ExitCode.failure }
        switch model.source {
        case .cloud(_, let id): return .cloud(id)
        case .local(let source):
            if spec.deciderModels.contains(name) { return try await loadDecider(name, source: source, model: model) }
            if spec.speakerModels.contains(name) { return try await loadSpeaker(name, source: source, model: model) }
            if spec.imagineDecoderModels.contains(name) { return try await loadImageDecoder(name, source: source, model: model) }
            if spec.imageGeneratorModels.contains(name) {
                return try await loadImageGenerator(name, source: source, model: model, in: spec, held: visibleHeld ?? held)
            }
            let path = try await resolveTarget(source)
            if spec.usesOCRModel(name),
               let refusal = ServeCommand.ocrRefusal(source, path: path) { throw BasaltError.invalidRequestStructure(details: refusal) }
            if spec.usesSpeechModel(name),
               let refusal = ServeCommand.audioRefusal(source, path: path) { throw BasaltError.invalidRequestStructure(details: refusal) }
            let onDemand = model.keep == .onDemand
            await events.emit(onDemand ? "registered" : "loading", model: name, source)
            guard let orchestrator = try await services.load(source, path, name, onDemand) else { throw ExitCode.failure }
            if !onDemand { await events.emit("ready", model: name, source) }
            return onDemand ? .onDemand(OnDemandModel(model: orchestrator, path: path, idle: .seconds(model.idleUnload ?? ComposeSpec.defaultIdleUnload), adapters: spec.adapters(forBase: name))) : .resident(orchestrator)
        }
    }

    func change(
        _ document: ComposeDeploymentBook.State, id: UUID, cached: ComposeReviewCache? = nil, undoable: Bool = false
    ) async throws(BasaltError) -> ComposeDiff {
        guard !applying, !deployments.degraded else { throw .serverBusy(retryAfterSeconds: 5) }
        applying = true
        applyEpoch &+= 1
        inventory = cached
        defer {
            inventory = nil
            applying = false
            applyEpoch &+= 1
        }
        let next = document.spec
        let diff = try checkedChange(next)
        let order = try await admit(diff, next)
        let originalPath = try await recoveryPath()
        var attempt = ComposeAttempt(
            diff: diff, order: order, chatPath: originalPath, decider: selfDecider, failures: failures
        )
        guard !Task.isCancelled else { throw .cancelled }
        try await verifyInventory(next)
        if order == .unloadFirst {
            for name in attempt.replaced { await Self.unload(held[name]) }
            if diff.chat != nil { await chat.unloadModel() }
        }
        do {
            try await switchChat(diff, next)
            var retained = held.filter { diff.kept.contains($0.key) }
            if !next.answer.isEmpty { retained[next.answer] = .resident(chat) }
            attempt.fresh = try await loadNewTargets(diff.added + diff.reloaded, in: next, baseHeld: retained)
            if diff.chat != nil { selfDecider = nil }
            try await ensureSelfDecider(next)
            let targets = retained.merging(attempt.fresh) { $1 }
            let built = try await systems(for: next, held: targets, defaultDecisions: nil)
            try await installAdapters(next, targets, attempt: &attempt)
            guard !Task.isCancelled else { throw BasaltError.cancelled }
            try await verifyInventory(next, targets: targets)
            let previous = ComposeDeploymentBook.State(spec: spec, revision: presetRevision)
            let prior = undoable ? cached.map { ComposeDeploymentBook.RestorePoint(state: previous, inventory: $0) } : nil
            await withTaskCancellationShield {
                await publish(document, targets, built, attempt, id: id, restoring: prior)
            }
            if !Task.isCancelled { await probe(diff.added + diff.reloaded + (diff.chat.map { [$0] } ?? []), in: next) }
        } catch {
            await withTaskCancellationShield { await recover(attempt) }
            if error is CancellationError { throw .cancelled }
            throw error as? BasaltError ?? .invalidRequestStructure(details: "compose apply: \(error.localizedDescription)")
        }
        return diff
    }

    private func checkedChange(_ next: ComposeSpec) throws(BasaltError) -> ComposeDiff {
        let diff = ComposeDiff.between(spec, next)
        if let restart = diff.restart { throw .invalidRequestStructure(details: "compose apply: \(restart)") }
        if let missing = next.missingKeys(ProcessInfo.processInfo.environment).first { throw .invalidRequestStructure(details: "compose apply: \(missing) in the server's environment") }
        if let media = next.unservedMediaModels.sorted().first { throw .invalidRequestStructure(details: "compose apply: the music: or video: block (\(media)) is not served by compose yet") }
        return diff
    }

    static func parse(_ request: ComposeApply) throws(BasaltError) -> ComposeSpec {
        try resolvePreset(request).spec
    }

    static func resolvePreset(_ request: ComposeApply) throws(BasaltError) -> ComposeFile.Document {
        var context = ComposeContext.machine
        let resolvedBase: URL?
        if let rawBase = request.base {
            guard !rawBase.isEmpty, !rawBase.contains("\0") else {
                throw .invalidRequestStructure(details: "compose apply: invalid base directory")
            }
            let candidate = URL(fileURLWithPath: rawBase).standardizedFileURL
            var isDir: ObjCBool = false
            guard FileManager.default.fileExists(atPath: candidate.path, isDirectory: &isDir), isDir.boolValue else {
                throw .invalidRequestStructure(details: "compose apply: base directory does not exist")
            }
            resolvedBase = candidate
        } else {
            resolvedBase = nil
        }
        (context.base, context.variables, context.profiles) = (resolvedBase, request.variables ?? [:], request.profiles)
        do {
            return try ComposeFile.document(request.yaml, file: "compose apply", context: context)
        } catch {
            throw .invalidRequestStructure(details: error.description)
        }
    }

    func admit(_ diff: ComposeDiff, _ next: ComposeSpec) async throws(BasaltError) -> ComposeDiff.Order {
        let (bytes, power) = await admission.budget()
        switch diff.admission(previous: spec, next: next, sizes: inventory?.sizes ?? admission.sizes, budgetBytes: bytes, power: power) {
        case .success(let order): return order
        case .failure(let refusal): throw .invalidRequestStructure(details: "compose apply: the new system does not fit, nothing changed: \(refusal.reason)")
        }
    }

    static func cloudID(_ model: ComposeSpec.Model?) -> String? {
        guard case .cloud(_, let id)? = model?.source else { return nil }
        return id
    }

    static func unload(_ held: ComposeHeld?) async {
        switch held {
        case .resident(let orchestrator): await orchestrator.unloadModel()
        case .onDemand(let model): await model.unload()
        case .decision(let engine): await engine.unload()
        case .onDemandDecision(let decider): await decider.unload()
        case .speaker(let loaded): await loaded.synthesizer.unload()
        case .onDemandSpeaker(let speaker): await speaker.unload()
        case .imageGenerator(let generator): await generator.unload()
        case .onDemandImageGenerator(let generator): await generator.unload()
        case .imageDecoder, .cloud, nil: break
        }
    }
}

extension ComposeHost {
    func apply(_ request: ComposeApply) async throws(BasaltError) -> ComposeDiff {
        do {
            guard !applying, !deployments.degraded else { throw BasaltError.serverBusy(retryAfterSeconds: 5) }
            let parsed = try Self.resolvePreset(request)
            let next = ComposeDeploymentBook.State(spec: parsed.spec, revision: parsed.revision)
            let diff = try await change(next, id: UUID(), undoable: false)
            await events.emit("applied", diff.lines.joined(separator: "\n"))
            return diff
        } catch {
            let typed = error as? BasaltError ?? .invalidRequestStructure(details: "compose apply: \(error.localizedDescription)")
            if case .serverBusy = typed {} else { await events.emit("refused", "\(typed)") }
            throw typed
        }
    }

    func preview(_ request: ComposeApply) async throws(BasaltError) -> ComposeDiff {
        guard !applying, !deployments.degraded else { throw .serverBusy(retryAfterSeconds: 5) }
        return try await previewSpec(Self.parse(request), sizes: admission.sizes)
    }

    func previewSpec(_ next: ComposeSpec, sizes: ComposeSpec.Sizes) async throws(BasaltError) -> ComposeDiff {
        guard !applying, !deployments.degraded else { throw .serverBusy(retryAfterSeconds: 5) }
        let epoch = applyEpoch
        var diff = ComposeDiff.between(spec, next)
        if let missing = next.missingKeys(ProcessInfo.processInfo.environment).first {
            diff.refusal = "\(missing) in the server's environment"
        } else if diff.restart == nil {
            let (bytes, power) = await admission.budget()
            guard !Task.isCancelled else { throw .cancelled }
            guard !applying, epoch == applyEpoch else { throw .serverBusy(retryAfterSeconds: 5) }
            if case .failure(let refusal) = diff.admission(previous: spec, next: next, sizes: sizes, budgetBytes: bytes, power: power) { diff.refusal = refusal.reason }
        }
        return diff
    }
}

struct ComposeAttempt: Sendable {
    let diff: ComposeDiff
    let order: ComposeDiff.Order
    let chatPath: String
    let decider: (any DecisionEngine)?
    let failures: [String: String]
    var resetAdapters = Set<String>()
    var nextAdapters: [String: [String: URL]] = [:]
    var fresh: [String: ComposeHeld] = [:]
    var replaced: [String] { diff.removed + diff.reloaded }
}

extension ComposeHost {
    private func publish(
        _ next: ComposeDeploymentBook.State, _ targets: [String: ComposeHeld], _ built: [String: PipelineSystem],
        _ attempt: ComposeAttempt, id: UUID, restoring prior: ComposeDeploymentBook.RestorePoint?
    ) async {
        let diff = attempt.diff
        let previous = held
        (held, spec, presetRevision) = (targets, next.spec, next.revision)
        failures = failures.filter { diff.kept.contains($0.key) }
        await applyExperimental(spec)
        await registry.replace(built, preset: spec, revision: presetRevision)
        await cloudGate.update(
            limits: services.cloudLimits(spec), rekeyed: Set(diff.rekeyed.compactMap { Self.cloudID(spec.models[$0]) })
        )
        if attempt.order == .loadFirst {
            for name in attempt.replaced { await Self.unload(previous[name]) }
        }
        registered = attempt.nextAdapters
        deployments.committed(id, restoring: prior)
    }

    private func recover(_ attempt: ComposeAttempt) async {
        for model in attempt.fresh.values { await Self.unload(model) }
        selfDecider = attempt.decider
        failures = attempt.failures
        var reset = attempt.resetAdapters
        let reload = attempt.order == .unloadFirst ? attempt.replaced : []
        for name in reload { held[name] = nil }
        if attempt.diff.chat != nil {
            switch await restoreChat(attempt.chatPath) {
            case .failed: return await abandonDeployment()
            case .reloaded:
                if registered[spec.answer]?.isEmpty == false { reset.insert(spec.answer) }
            case .unchanged: break
            }
        }
        await restoreTargets(reload, reset: reset)
    }

    private func restoreTargets(_ reload: [String], reset prior: Set<String>) async {
        var reset = prior
        do {
            if !reload.isEmpty {
                let restored = try await loadNewTargets(reload, in: spec, baseHeld: held)
                held.merge(restored) { _, restored in restored }
                for name in reload where registered[name]?.isEmpty == false { reset.insert(name) }
            }
            guard await recoverAdapters(reset) else { return await abandonDeployment() }
            if !reload.isEmpty {
                let built = try await systems(for: spec, held: held, defaultDecisions: nil)
                await registry.replace(built, preset: spec, revision: presetRevision)
            }
        } catch {
            for name in reload where held[name] == nil { failures[name] = error.localizedDescription }
            await abandonDeployment()
        }
    }

    private func abandonDeployment() async {
        deployments.restorationFailed()
        let stale = held
        let decider = selfDecider
        held.removeAll()
        registered.removeAll()
        selfDecider = nil
        await registry.replace([:])
        for model in stale.values {
            if case .resident(let target) = model, target === chat { continue }
            await Self.unload(model)
        }
        await chat.unloadModel()
        await decider?.unload()
        await events.emit("failed", "Compose restoration failed. Restart the host.")
    }

    func issueTicket(
        _ binding: ComposeDeploymentBook.Binding, inventory: ComposeReviewCache
    ) -> String? {
        deployments.issue(binding, inventory: inventory)
    }

    func takeTicket(_ token: String) -> ComposeDeploymentBook.Ticket? {
        deployments.take(token)
    }

    func resolveTarget(_ source: String) async throws -> String {
        if let inventory { return try inventory.path(source) }
        return try await services.resolve(source)
    }
}

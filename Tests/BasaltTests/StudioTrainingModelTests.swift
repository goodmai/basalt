import ArgumentParser
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLMCommon
import Testing
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Studio training on a pinned Qwen3 snapshot", .serialized, TrainingScratch(), .timeLimit(.minutes(10)))
struct StudioTrainingModelTests {
    private static let environment = ProcessInfo.processInfo.environment
    private static let path = environment["BASALT_E2E"] == "1" ? environment["BASALT_E2E_STUDIO_MODEL_PATH"] : nil

    @Test("CLI and REST publish identical LoRA weights, then SSE confirms cancellation after real work",
          .enabled(if: StudioTrainingModelTests.path != nil, "Set BASALT_E2E=1 and BASALT_E2E_STUDIO_MODEL_PATH"))
    func replay() async throws {
        let model = URL(fileURLWithPath: try #require(Self.path)).resolvingSymlinksInPath()
        let pin = ModelRunLog.replayIdentity(for: model)
        try #require(pin.model == "goodmai/Qwen3-0.6B-4bit")
        try #require(pin.revision == "f99a6932dfb7731182e686705d7019d82b88f049")
        try #require(ModelRunLog.gpuLock == "/private/tmp/basalt-gpu.lock")
        let fixture = try StudioReplay(model: model)
        let id = UUID()
        let check = try await ModelRunLog("studio-1671", modelPath: model.path, replayID: id)
        let digest: String
        do {
            defer { withTaskCancellationShield { check.releaseGPU() } }
            try #require(Device.defaultDevice() == .gpu)
            digest = try await check.step("inputs") { try fixture.modelDigest() }
            check.record("model-manifest", digest)
        }
        let cli = try await check.step("models train") { try await fixture.reference() }
        try Task.checkCancellation()
        let log = try await ModelRunLog("studio-1671", modelPath: model.path, replayID: id)
        defer { withTaskCancellationShield { log.releaseGPU() } }
        try await log.step("studio") {
            try #require(Device.defaultDevice() == .gpu)
            let afterCLI = try fixture.modelDigest()
            try #require(afterCLI == digest)
            let report = try await fixture.serve(log: log, cli: cli)
            try Task.checkCancellation()
            let afterREST = try fixture.modelDigest()
            try #require(afterREST == digest)
            let header = "# Studio #1671\n\n\(pin.model) @ \(pin.revision)\n\nModel manifest SHA-256 \(digest)\n\n"
            try PosixIO.writeAtomic(data: Data((header + report).utf8), to: log.url.appendingPathExtension("md"))
        }
    }
}

private struct StudioReplay: Sendable {
    let model: URL
    let root: URL
    var corpora: URL { root.appending(component: "corpora") }
    var dataset: URL { corpora.appending(component: "train.jsonl") }
    var cliDirectory: URL { root.appending(component: "cli") }

    init(model: URL) throws {
        self.model = model
        root = try TrainingScratch.make().resolvingSymlinksInPath()
        let files = FileManager.default
        try files.setAttributes([.posixPermissions: 0o700], ofItemAtPath: root.path)
        try files.createDirectory(at: corpora, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        let data = """
        {"prompt":"Add two and two.","answer":"The sum is four.","split":"train"}
        {"prompt":"Add four and five.","answer":"The sum is nine.","split":"validation"}
        {"prompt":"Add three and five.","answer":"The sum is eight.","split":"train"}
        """
        try Data(data.utf8).write(to: dataset, options: .withoutOverwriting)
    }

    func modelDigest() throws -> String {
        let blobs = model.deletingLastPathComponent().deletingLastPathComponent().appending(component: "blobs")
        var hashes: [String: String] = [:]
        for file in try FileManager.default.contentsOfDirectory(at: model, includingPropertiesForKeys: nil) {
            guard ["safetensors", "json", "model", "txt", "jinja"].contains(file.pathExtension) else { continue }
            try Task.checkCancellation()
            let target = file.resolvingSymlinksInPath()
            let directory = target.deletingLastPathComponent().path
            try #require(directory == model.path || directory == blobs.path)
            let hash = try SelfUpdateCore.sha256Hex(ofFileAt: target)
            if directory == blobs.path && target.lastPathComponent.count == 64 {
                try #require(hash == target.lastPathComponent)
            }
            hashes[file.lastPathComponent] = hash
        }
        try #require(hashes["config.json"] != nil && hashes.keys.contains { $0.hasSuffix(".safetensors") })
        return try CanonicalManifestDigest.sha256Hex(of: hashes)
    }

    func reference() async throws -> CorpusTrainRequest {
        var command = try TrainSubcommand.parse([
            model.path, "--dataset", dataset.path, "--output", cliDirectory.path, "--max-rows", "3",
            "--adapter-method", "lora", "--rank", "8", "--lora-alpha", "16", "--seed", "42",
            "--iterations", "2", "--batch-size", "1", "--max-seq-len", "512",
            "--learning-rate", "0.0001", "--checkpoint-every", "0"
        ])
        let method = try command.adapter.resolveMethod(
            fallbackRank: command.rank, adaLoRATargetRank: command.adaLoRATargetRank,
            moeOptions: command.moeOptions, basisOptions: command.basisOptions,
            veraOptions: command.spectral, classicOptions: command.classicOptions
        )
        let rate = try QuantizedLRPolicy.effectiveLearningRate(baseLR: command.learningRate, weightBits: command.quantizedBaseBits)
        let request = command.buildCorpusRequest(
            dataset: try #require(command.dataset), method: method, effectiveLR: rate,
            outputPath: command.output, applyOverlay: command.checkGate
        )
        try #require(request.effectiveMethod == .lora(rank: 8, scale: 2))
        try #require(request.output == cliDirectory.path && request.corpus.source == dataset.path)
        try Task.checkCancellation()
        try await command.run()
        return request
    }

    func serve(log: ModelRunLog, cli: CorpusTrainRequest) async throws -> String {
        var config = EngineConfiguration.standard
        config.promptCacheBytes = 0
        let engine = MLXInferenceEngine(config)
        let owner = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        defer {
            await withTaskCancellationShield {
                await owner.unloadModel()
                await owner.shutdown()
            }
        }
        try await log.step("load") { try await owner.loadModel(path: model.path) }
        await owner.setModelId(log.model)
        let token = UUID().uuidString
        let settings = try ServerConfig(modelPath: log.model, restPort: 0, host: "127.0.0.1", apiKey: token)
        var server = RESTServer(orchestrator: owner, config: settings, handleSignals: false)
        server.webAdminState = WebAdminStateActor(studioRoot: root)
        server.simpleRoot = root
        let listener = server.listener
        let jobs = server.webAdminState.studioJobs
        let app = Application(router: server.makeRouter(), server: BasaltHTTPServer.http1())
        return try await app.test(.live) { live in
            defer { await withTaskCancellationShield { await jobs.shutdown() } }
            let port = try #require(live.port)
            listener.assign(port)
            let endpoint = EngineEndpoint(base: try #require(URL(string: "http://localhost:\(port)")), token: token)
            return try await URLSession.withIsolated { session in
                let client = try #require(LocalStudioClient(endpoint: endpoint, epoch: 1, session: session))
                let api = StudioHTTP(client: client, session: session, endpoint: endpoint, log: log)
                let preview = try await api.inspect(steps: 2)
                let identity = StudioRuntimeIdentity(
                    serverSessionID: preview.sessionID, modelID: log.model, orchestratorEpoch: await owner.loaded.epoch
                )
                let corpus = try await StudioCorpus.load(preview.recipe, root: corpora)
                let plan = try await engine.prepareStudio(preview.recipe, corpus: corpus, identity: identity, lease: nil)
                try #require(plan.inspection == preview)
                let report = try await compare(api: api, plan: plan, cli: cli, owner: owner, engine: engine)
                try #require(await engine.activeAdapter == nil)
                return report
            }
        }
    }
}

private struct StudioHTTP: Sendable {
    let client: LocalStudioClient
    let session: URLSession
    let endpoint: EngineEndpoint
    let log: ModelRunLog

    private func request(_ action: LocalStudioCommand) throws -> URLRequest {
        var request = try client.request(for: action)
        request.setValue(endpoint.base.absoluteString, forHTTPHeaderField: "Origin")
        request.setValue("same-origin", forHTTPHeaderField: "Sec-Fetch-Site")
        request.timeoutInterval = 120
        return request
    }

    private func rejectForeignOrigin(_ action: LocalStudioCommand) async throws {
        var request = try request(action)
        request.setValue("https://outside.invalid", forHTTPHeaderField: "Origin")
        let (_, response) = try await session.data(for: request, delegate: NoRedirects())
        try #require((response as? HTTPURLResponse)?.statusCode == 403)
    }

    private func check(_ response: URLResponse, request: URLRequest, status: Int) throws {
        try LocalStudioClient.check(response, for: request)
        let http = try #require(response as? HTTPURLResponse)
        try #require(http.statusCode == status)
        try #require(http.value(forHTTPHeaderField: "Cache-Control") == "no-store")
    }

    private func json<T: Decodable & Sendable>(_ action: LocalStudioCommand, as type: T.Type, status: Int = 200) async throws -> T {
        try Task.checkCancellation()
        let request = try request(action)
        let (data, response) = try await session.data(for: request, delegate: NoRedirects())
        try check(response, request: request, status: status)
        return try JSONDecoder().decode(type, from: data)
    }

    func inspect(steps: Int) async throws -> StudioInspection {
        var draft = LocalStudioDraft()
        draft.steps = steps
        let recipe = try #require(draft.recipe(modelID: log.model))
        try await rejectForeignOrigin(.inspect(recipe))
        let preview = try await json(.inspect(recipe), as: StudioInspection.self)
        try #require(preview.matches(recipe) && preview.recipe == recipe)
        try #require(preview.trainCount == 2 && preview.validationCount == 1 && preview.accepted == 3)
        try #require(preview.malformed + preview.filtered + preview.duplicates == 0)
        try #require(preview.histogram == [3, 0, 0, 0])
        let validate = LocalStudioCommand.validate(preview.recipe.corpus)
        try await rejectForeignOrigin(validate)
        let result = try await json(validate, as: WebAdminController.StudioValidationResponse.self)
        try #require(result.valid && result.warnings.isEmpty && result.normalizedCorpus == recipe.corpus)
        log.record("inspect", "steps \(steps) fingerprint \(preview.fingerprint) tokenizer \(preview.tokenizerRevision)")
        return preview
    }

    private func stream(_ initial: StudioJobSnapshot, start: StudioStart, disconnect: Bool) async throws -> StudioJobSnapshot {
        let request = try request(.events(initial))
        let (bytes, response) = try await session.bytes(for: request, delegate: NoRedirects())
        defer { bytes.task.cancel() }
        try check(response, request: request, status: 200)
        var parser = LocalStudioFrames()
        var history = initial.events
        var last = initial
        for try await byte in bytes {
            guard let next = try parser.push(byte) else { continue }
            try Task.checkCancellation()
            try #require(next.follows(last) && next.sequence > last.sequence)
            try #require(next.sequence - last.sequence == next.events.count)
            history.append(contentsOf: next.events)
            last = next
            log.record("sse", "\(next.jobID) #\(next.sequence) \(next.phase.rawValue) \(next.step)/\(next.totalSteps)")
            if disconnect && next.phase == .running && next.step > 0 { break }
        }
        try Task.checkCancellation()
        if disconnect {
            try #require(last.loss?.isFinite == true && last.phase == .running && last.step > 0 && last.step < last.totalSteps)
        } else {
            try #require(last.phase.isTerminal)
        }
        let full = StudioJobSnapshot(
            jobID: last.jobID, start: start, latest: try #require(history.last),
            artifactID: last.artifactID, failure: last.failure, events: history
        )
        try #require(full.matches(start) && full.sequence == history.count)
        return full
    }

    private func stopAfterProgress(_ queued: StudioJobSnapshot, start: StudioStart) async throws -> StudioJobSnapshot {
        let progress = try await stream(queued, start: start, disconnect: true)
        let resumed = try await json(.status(progress), as: StudioJobSnapshot.self)
        try #require(resumed.follows(progress) && resumed.phase == .running)
        try #require(resumed.sequence - progress.sequence == resumed.events.count)
        try await rejectForeignOrigin(.stop(resumed))
        let stopping = try await json(.stop(resumed), as: StudioJobSnapshot.self)
        try #require(stopping.follows(resumed, fullHistory: true) && stopping.phase == .cancelling)
        try #require(stopping.step > 0 && stopping.step < stopping.totalSteps)
        let recovered = progress.events + resumed.events
        try #require(Array(stopping.events.prefix(recovered.count)) == recovered)
        log.record("cancel", "disconnected at \(progress.step), recovered at \(resumed.step), stopping at \(stopping.step)")
        return stopping
    }

    @MainActor
    private func retryLostResponse(_ preview: StudioInspection, start: StudioStart) async throws -> StudioJobSnapshot {
        var state = LocalStudioState(mode: .advanced)
        var draft = LocalStudioDraft()
        draft.steps = preview.recipe.hyperparameters.steps
        func apply(_ action: LocalStudioAction) { _ = LocalStudioState.reduce(&state, action) }
        apply(.bind(client.scope))
        apply(.model(preview.recipe.modelID))
        apply(.edit(draft))
        apply(.intent(.inspect))
        apply(.response(state.generation, .inspected(preview)))
        apply(.intent(.validate))
        apply(.response(state.generation, .validated(preview.recipe.corpus)))
        let id = try #require(UUID(uuidString: start.requestID))
        apply(.intent(.start(generation: state.generation, id: id)))
        try #require(state.stage == .submitting(start))
        apply(.response(state.generation, .failure(.unavailable)))
        try #require(state.stage == .uncertain(start))
        let handle = LocalStudioClient.handler { client }
        let store = LocalStudioStore(state, reduce: LocalStudioState.reduce, handle: handle)
        store.send(.intent(.retry(generation: state.generation)))
        await store.settle()
        try Task.checkCancellation()
        let result = try #require(store.state.stage.snapshot)
        try #require(store.running.isEmpty && result.phase.isTerminal && result.matches(start))
        return result
    }

    func run(_ preview: StudioInspection, cancel: Bool) async throws -> StudioJobSnapshot {
        let start = StudioStart(
            recipe: preview.recipe, fingerprint: preview.fingerprint, requestID: UUID().uuidString, sessionID: preview.sessionID
        )
        try await rejectForeignOrigin(.start(start))
        let queued = try await json(.start(start), as: StudioJobSnapshot.self, status: 202)
        try #require(queued.matches(start) && queued.phase == .queued && queued.sequence == 1 && queued.events.count == 1)
        let native: StudioJobSnapshot? = cancel ? nil : try await retryLostResponse(preview, start: start)
        let cursor = cancel ? try await stopAfterProgress(queued, start: start) : queued
        let full = try await stream(cursor, start: start, disconnect: false)
        if let native {
            try #require(native.jobID == full.jobID && native.sequence == full.sequence)
            try #require(native.phase == full.phase && native.artifactID == full.artifactID)
            try #require(!native.events.isEmpty && Array(full.events.suffix(native.events.count)) == native.events)
        }
        let progress = full.events.filter { $0.phase == .running && $0.step > 0 }
        try #require(full.step > 0)
        try #require(progress.map(\.step) == Array(1...full.step))
        try #require(progress.allSatisfy { $0.loss?.isFinite == true })
        if cancel {
            try #require(full.phase == .cancelled && full.step == cursor.step)
            try #require(full.artifactID == nil && full.failure == .cancelled)
        } else {
            try #require(full.phase == .succeeded && full.step == 2 && full.failure == nil)
        }
        let retry = try await json(.start(start), as: StudioJobSnapshot.self, status: 202)
        let late = try await json(.stop(full), as: StudioJobSnapshot.self)
        try #require(retry == full && late == full)
        return full
    }

    func telemetry() async throws -> ServerTelemetrySnapshot {
        let stats = try await capture("api/v1/stats", name: "stats", as: ServerTelemetrySnapshot.self)
        let frontier = try await capture("v1/telemetry/frontier", name: "frontier", as: FrontierTelemetryResponse.self)
        try #require(frontier.loaded && frontier.modelId == log.model && stats.activeRequests == 0)
        return stats
    }

    private func capture<T: Decodable & Sendable>(_ path: String, name: String, as type: T.Type) async throws -> T {
        let (data, response) = try await session.data(for: endpoint.request(path), delegate: NoRedirects())
        try #require((response as? HTTPURLResponse)?.statusCode == 200)
        let value = try JSONDecoder().decode(type, from: data)
        try PosixIO.writeAtomic(data: data, to: log.url.appendingPathExtension(name + ".json"))
        return value
    }
}

private extension StudioReplay {
    func compare(
        api: StudioHTTP, plan: StudioPlan, cli: CorpusTrainRequest,
        owner: ModelOrchestratorActor<MLXInferenceEngine>, engine: MLXInferenceEngine
    ) async throws -> String {
        let recipe = try matchedRecipe(plan, cli: cli)
        api.log.record("parity", "resolved recipe \(recipe) encoded rows \(plan.rowDigest)")
        let completed = try await api.log.step("publish") { try await api.run(plan.inspection, cancel: false) }
        let id = try #require(completed.artifactID)
        try #require(UUID(uuidString: id)?.uuidString == id)
        let published = root.appending(component: "studio").appending(component: id)
        let original = try artifactDigest(published)
        let second = try await api.inspect(steps: 64)
        try #require(second.sessionID == plan.inspection.sessionID && second.fingerprint != plan.inspection.fingerprint)
        try #require(second.tokenizerRevision == plan.inspection.tokenizerRevision)
        let cancelled = try await api.log.step("cancel after progress") { try await api.run(second, cancel: true) }
        try #require(cancelled.jobID != completed.jobID && cancelled.requestID != completed.requestID)
        let after = try artifactDigest(published)
        try #require(after == original)
        let (provenance, config) = try matchedProvenance(published, plan: plan)
        let tensors = try matchedTensors(published, config: config)
        try await api.log.step("promotion and rollback") {
            try await api.promote(published, owner: owner, engine: engine)
        }
        try #require(try artifactDigest(published) == original)
        let stats = try await api.telemetry()
        api.log.record("adapter", "\(id) tensors \(tensors) held-out NLL \(provenance.nllBefore) -> \(provenance.nllAfter)")
        let repo = api.log.url.deletingLastPathComponent().deletingLastPathComponent()
        let commit = ModelRunLog.output("/usr/bin/git", ["-C", repo.path, "rev-parse", "HEAD"])
        try #require(commit.count == 40)
        return """
        Basalt \(commit) on \(stats.chipModel). Log \(api.log.url.lastPathComponent)

        CLI and REST used LoRA rank 8, alpha 16, scale 2, AdamW, LR 0.0001, seed 42, batch 1, sequence limit 512.
        Train rows 1 and 3. Validation row 2. Tokenizer \(plan.inspection.tokenizerRevision).
        Resolved request SHA-256 \(recipe). Encoded row digest \(plan.rowDigest).
        Held-out NLL \(provenance.nllBefore) → \(provenance.nllAfter) on both paths.
        Identical tensor names, shapes, dtypes and bytes. FP32 tensor digest \(tensors).

        \(Self.trace(completed))
        Published \(id). File manifest SHA-256 \(original).

        \(Self.trace(cancelled))
        No second artifact or staging directory. The first artifact remained unchanged.
        Simple chat used the published adapter and returned to base. Paired history accompanies the log.
        Post-run stats and frontier telemetry accompany the log. GPU peak \(stats.gpuPeakBytes) bytes.
        """
    }

    static func trace(_ job: StudioJobSnapshot) -> String {
        let events = job.events.map { event in
            let loss = event.loss.map { String($0) } ?? "–"
            return "| \(event.sequence) | \(event.phase.rawValue) | \(event.step) | \(loss) | \(event.elapsedSeconds) |"
        }
        return """
        ## \(job.jobID) — \(job.phase.rawValue) at \(job.step)/\(job.totalSteps)

        | Sequence | State | Step | Loss | Seconds |
        | --- | --- | --- | --- | --- |
        \(events.joined(separator: "\n"))

        """
    }

    func matchedRecipe(_ plan: StudioPlan, cli: CorpusTrainRequest) throws -> String {
        let input = try String(contentsOf: dataset, encoding: .utf8)
        let split = try NemotronRowMapper.prepare(
            rows: NemotronRowMapper.parseJSONLines(input), spec: cli.corpus, heldOutFraction: cli.heldOutFraction
        )
        try #require(split.rejected.isEmpty)
        try #require(plan.train.map(\.rowIndex) == [1, 3] && plan.validation.map(\.rowIndex) == [2])
        let train = plan.train.map { MLXInferenceEngine.corpusExample(from: $0, systemPromptOverride: nil) }
        let validation = plan.validation.map { MLXInferenceEngine.corpusExample(from: $0, systemPromptOverride: nil) }
        try #require(split.train == train && split.heldOut == validation)
        var studio = plan.request
        var reference = cli
        try #require(studio.corpus.source == "studio:\(plan.inspection.fingerprint)" && studio.output == nil)
        try #require(studio.optimizer == .adamw && studio.corpus.seed == 42 && studio.effectiveLearningRate == 0.0001)
        try #require(studio.maxSeqLen == 512 && studio.batchSize == 1 && studio.gradAccumSteps == 1)
        reference.output = nil
        reference.corpus.source = studio.corpus.source
        reference.heldOutFraction = Float(split.heldOut.count) / Float(split.train.count + split.heldOut.count)
        reference.optimizerOptions = reference.effectiveOptimizerOptions
        studio.optimizerOptions = studio.effectiveOptimizerOptions
        try #require(reference == studio)
        return try CanonicalManifestDigest.sha256Hex(of: studio)
    }

    func artifactDigest(_ published: URL) throws -> String {
        let files = FileManager.default
        let directories = try files.contentsOfDirectory(atPath: published.deletingLastPathComponent().path)
        try #require(directories == [published.lastPathComponent])
        let names = try files.contentsOfDirectory(atPath: published.path).sorted()
        try #require(names == ["adapter_config.json", "adapter_provenance.json", "adapters.safetensors"])
        var manifest: [String: String] = [:]
        for name in names {
            manifest[name] = try SelfUpdateCore.sha256Hex(ofFileAt: published.appending(component: name))
        }
        return try CanonicalManifestDigest.sha256Hex(of: manifest)
    }
}

private extension StudioReplay {
    func matchedProvenance(_ published: URL, plan: StudioPlan) throws -> (AdapterProvenance, LoRAConfiguration) {
        func read<T: Decodable>(_ directory: URL, _ file: String, as type: T.Type) throws -> T {
            let data = try PosixIO.readRegularFile(path: directory.appending(component: file).path, maxBytes: 1 << 20)
            return try JSONDecoder().decode(type, from: data)
        }
        let config = try read(published, "adapter_config.json", as: LoRAConfiguration.self)
        let reference = try read(cliDirectory, "adapter_config.json", as: LoRAConfiguration.self)
        try #require(config.fineTuneType == .lora && config.loraParameters.rank == 8 && config.loraParameters.scale == 2)
        let signature = try CanonicalManifestDigest.sha256Hex(of: config)
        let baseline = try CanonicalManifestDigest.sha256Hex(of: reference)
        try #require(signature == baseline)
        let native = try read(published, "adapter_provenance.json", as: AdapterProvenance.self)
        var cli = try read(cliDirectory, "adapter_provenance.json", as: AdapterProvenance.self)
        try #require(native.datasetSource == plan.request.corpus.source && native.split == "admitted")
        try #require(cli.datasetSource == dataset.path && cli.split == nil)
        try #require(native.trainRows == 2 && native.heldOutRows == 1 && native.iterations == 2)
        try #require(native.method == plan.request.effectiveMethod && native.rowDigest == plan.rowDigest)
        try #require(!native.baseModelFingerprint.isEmpty && native.gatePassed == nil)
        try #require(native.nllBefore.isFinite && native.nllAfter.isFinite)
        cli.datasetSource = native.datasetSource
        cli.split = native.split
        try #require(cli.nllBefore == native.nllBefore && cli.nllAfter == native.nllAfter)
        let matches = cli == native
        try #require(matches)
        return (native, config)
    }

    func matchedTensors(_ published: URL, config: LoRAConfiguration) throws -> String {
        let reference = try MLX.loadArrays(url: cliDirectory.appending(component: "adapters.safetensors"))
        let studio = try MLX.loadArrays(url: published.appending(component: "adapters.safetensors"))
        try #require(!reference.isEmpty && Set(reference.keys) == Set(studio.keys))
        let targets = try #require(config.loraParameters.keys)
        try #require(!targets.isEmpty && config.numLayers > 0 && config.loraParameters.dropout == 0)
        let left = reference.keys.filter { $0.hasSuffix(".lora_a") }
        try #require(reference.count == 2 * left.count && Set(targets).count == targets.count)
        try #require(left.count.isMultiple(of: targets.count) && left.count / targets.count == config.numLayers)
        for target in targets {
            try #require(left.filter { $0.hasSuffix(".\(target).lora_a") }.count == config.numLayers)
        }
        for key in left {
            let a = try #require(reference[key])
            let b = try #require(reference[String(key.dropLast()) + "b"])
            try #require(a.shape.count == 2 && b.shape.count == 2)
            try #require(a.shape.last == config.loraParameters.rank && b.shape.first == config.loraParameters.rank)
        }
        var learned = false
        for (key, tensor) in reference {
            try Task.checkCancellation()
            let other = try #require(studio[key])
            try #require(tensor.shape == other.shape && tensor.dtype == other.dtype && tensor.size > 0)
            let equal = tensor.asData(access: .copy).data == other.asData(access: .copy).data
            try #require(equal, "Tensor mismatch in \(key)")
            let values = tensor.asType(.float32).asArray(Float.self)
            try #require(values.allSatisfy { $0.isFinite })
            if key.hasSuffix(".lora_b") && values.contains(where: { $0 != 0 }) { learned = true }
        }
        try #require(learned)
        return WSDTrunkStore.tensorDigest(reference)
    }
}

private extension StudioHTTP {
    func promote(_ directory: URL, owner: ModelOrchestratorActor<MLXInferenceEngine>, engine: MLXInferenceEngine) async throws {
        let api = try #require(SimpleSelectionClient(endpoint, epoch: 1, session: session))
        let initial = try await api.read()
        try #require(initial.current == nil && !initial.canRollback)
        let model = try await api.preview(.model, from: initial)
        let base = try await api.finish(model, confirm: true)
        try #require(base.current?.modelID == log.model && base.current?.kind == .model)
        let name = "studio"
        try await owner.loadAdapters([name: directory])
        try #require(await engine.activeAdapter == nil)
        let verified = AdapterContentDigest.verifiedSHA256(at: directory) { !Task.isCancelled }
        let digest = try #require(verified)
        let namespace = AdapterContentDigest.namespaceTag(name: name, sha256: digest)
        let plain = try await measure(nil)
        try #require(plain.measurement?.adapter == nil)
        let ticket = try await api.preview(.adapter(name), from: base)
        let saved = try await api.finish(ticket, confirm: true)
        try #require(saved.previous == base.current && saved.current?.id == name)
        try #require(await engine.activeAdapter == nil)
        try await chat(using: api, state: saved)
        try #require(await engine.activeAdapter == name)
        let adapted = try await measure(name)
        try #require(adapted.measurement?.adapter == namespace)
        try await history(plain, adapted)
        let undo = try await api.preview(nil, from: saved)
        let restored = try await api.finish(undo, confirm: true)
        try #require(restored.current == base.current && !restored.canRollback && restored.previous == nil)
        try #require(await engine.activeAdapter == name)
        try await chat(using: api, state: restored)
        try #require(await engine.activeAdapter == nil)
        log.record("simple", "\(base.version) -> \(saved.version) -> \(restored.version) \(namespace)")
    }

    private func chat(using api: SimpleSelectionClient, state: SimpleSelectionState) async throws {
        let resolved = try await api.resolve(state)
        let route = try #require(resolved)
        try #require(route.selection == state.current && route.version == state.version)
        try await route.check(endpoint, session: session, attachments: false)
        let json = """
        {"model":"\(log.model)","messages":[{"role":"user","content":"Add two and two."}],
         "temperature":0,"max_tokens":8,"stream":false,"enable_thinking":false}
        """
        var request = endpoint.request("v1/chat/completions", method: "POST", body: Data(json.utf8))
        route.apply(to: &request)
        let (body, response) = try await session.data(for: request, delegate: NoRedirects())
        try route.verify(response, for: request)
        try #require((response as? HTTPURLResponse)?.statusCode == 200)
        let result = try JSONDecoder().decode(OpenAIController.ChatCompletionResponse.self, from: body)
        try #require(result.model == log.model && result.choices.count == 1)
        let choice = try #require(result.choices.first)
        try #require(choice.finishReason == "stop" || choice.finishReason == "length")
        let answer = try #require(choice.message.content?.textValue)
        try #require(!answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        try #require((1...8).contains(result.usage.completionTokens))
    }

    private func measure(_ adapter: String?) async throws -> WebAdminBenchmarkReport {
        let input = WebAdminBenchmarkRequest(
            suite: .accuracy, model: nil, maxTokens: 16, contextLength: 4096, iterations: 1, adapter: adapter
        )
        var request = endpoint.request("admin/api/benchmarks/run", method: "POST", body: try JSONEncoder().encode(input))
        request.timeoutInterval = 120
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        let (body, response) = try await session.data(for: request, delegate: NoRedirects())
        try check(response, request: request, status: 200)
        let report = try JSONDecoder().decode(WebAdminBenchmarkReport.self, from: body)
        let evidence = try #require(report.measurement)
        try #require(report.execution?.runtimeModel == log.model && report.execution?.maxTokens == 16)
        try #require(evidence.checkpoint?.parent == log.model)
        try #require(evidence.checkpoint?.modelRevision == "f99a6932dfb7731182e686705d7019d82b88f049")
        try #require(report.samples.count == 2 && evidence.total == 2)
        try #require(evidence.completionTokens == report.samples.map(\.completionTokens).reduce(0, +))
        return report
    }

    private func history(_ base: WebAdminBenchmarkReport, _ adapted: WebAdminBenchmarkReport) async throws {
        var request = endpoint.request("admin/api/benchmarks")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        let (body, response) = try await session.data(for: request, delegate: NoRedirects())
        try check(response, request: request, status: 200)
        let list = try JSONDecoder().decode(BenchmarkHistory.self, from: body)
        try #require(list.runs.map(\.id) == [adapted.id, base.id] && adapted.id != base.id)
        try #require(list.runs.map(\.measurement) == [adapted.measurement, base.measurement])
        let instance = try #require(list.session)
        request.url = request.url?.appending(queryItems: [
            .init(name: "baseline", value: base.id), .init(name: "candidate", value: adapted.id),
            .init(name: "session", value: instance)
        ])
        let (data, reply) = try await session.data(for: request, delegate: NoRedirects())
        try check(reply, request: request, status: 200)
        let pair = try JSONDecoder().decode(BenchmarkHistory.self, from: data)
        try #require(pair.session == instance && pair.runs == list.runs)
        let comparison = try #require(pair.comparison)
        try #require(comparison.reason == nil)
        let points = try #require(comparison.frontier)
        try #require(points.map(\.id) == [base.id, adapted.id].sorted())
        try #require(points.allSatisfy { $0.status == .frontier || $0.status == .dominated })
        try PosixIO.writeAtomic(data: data, to: log.url.appendingPathExtension("history.json"))
    }
}

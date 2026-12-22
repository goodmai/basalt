import Foundation
import Synchronization
import Testing
@testable import BasaltCLI
@testable import BasaltCloud
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("A Compose preview belongs to one active deployment (#1674)", .serialized, .timeLimit(.minutes(1)))
struct ComposePreviewEpochTests {
    private actor FirstAdmission {
        nonisolated let entered = AsyncStream<Void>.makeStream()
        private var reached = false
        private var ticket: CheckedContinuation<Void, Never>?
        private(set) var loaded: ModelOrchestratorActor<MLXInferenceEngine>?

        func record(_ model: ModelOrchestratorActor<MLXInferenceEngine>) {
            loaded = model
        }

        func pauseOnce() async {
            guard !reached else { return }
            reached = true
            await withCheckedContinuation { continuation in
                ticket = continuation
                entered.continuation.yield(())
            }
        }

        func arm() { reached = false }

        func release() {
            reached = true
            ticket?.resume()
            ticket = nil
        }
    }

    private static func source(_ output: String) throws -> ComposeApply {
        let graph = ComposeBlockGraph(
            nodes: [
                ComposeBlockNode(id: "chat", kind: .model, label: "Chat", modelOrRef: "org/chat"),
                ComposeBlockNode(id: "result", kind: .output, label: "Result", modelOrRef: output)
            ],
            edges: [ComposeBlockEdge(from: "chat", to: "result")])
        return ComposeApply(yaml: try graph.compileComposeV3YAML(name: "preview", distillation: nil))
    }

    private static func makeHost(
        _ gate: FirstAdmission, revision: String? = nil, selection: Selection? = nil,
        owner: ModelOrchestratorActor<MLXInferenceEngine>? = nil, managed: URL? = nil,
        loadGate: FirstAdmission? = nil
    ) async throws -> ComposeHost {
        var spec = try ComposeHost.parse(source("text"))
        if let managed {
            var entry = ComposeAdapterSpec(base: spec.answer, corpus: CorpusSourceSpec(source: "unused"))
            entry.output = managed.path
            spec.adapters["a"] = entry
        }
        let chat = owner ?? ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
        let services = ComposeServices(
            resolve: { _ in
                Issue.record("An editor must not enter the downloading resolver")
                throw BasaltError.modelNotLoaded
            }, load: { _, _, _, _ in
                guard let loadGate else { return chat }
                let fresh = ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
                await loadGate.record(fresh)
                await loadGate.pauseOnce()
                return fresh
            }, decider: { _ in throw BasaltError.modelNotLoaded },
            decisions: { _, _, _, _, _ in nil }, key: { _ in "" }, cloudLimits: { _ in [:] },
            cached: { source in
                let version = selection?.version.load(ordering: .acquiring) ?? 0
                guard ["org/chat", "org/zero", "org/other"].contains(source), version != 1 else { return nil }
                let bytes: Int64 = source == "org/zero" ? 0 : ComposeFileTests.gb
                let path = "/nonexistent/basalt-readonly-review/" + source
                return .init(
                    path: version == 2 ? path + "/changed" : path,
                    bytes: version == 3 ? 2 * bytes : bytes, neuralEngine: version == 4
                )
            })
        var start = ComposeStart(
            chat: chat, decider: nil, decisions: nil, cloudGate: CloudGate(limits: [:], storage: nil),
            startup: PipelineStages(), besideDecode: true)
        start.presetRevision = revision
        start.admission = ComposeAdmission(
            sizes: ComposeFileTests.sizes(["org/chat": ComposeFileTests.gb, "org/other": ComposeFileTests.gb])
        ) {
            await gate.pauseOnce()
            return (16 * ComposeFileTests.gb, .desktop)
        }
        let host = ComposeHost(services: services, spec: spec, start: start)
        try await host.start(defaultDecisions: nil)
        return host
    }

    private static func run(
        _ host: ComposeHost, _ input: ComposeApply, apply: Bool, signal: AsyncStream<Void>.Continuation? = nil
    ) async -> Result<ComposeDiff, BasaltError> {
        defer { signal?.finish() }
        do {
            if apply { return .success(try await host.apply(input)) }
            return .success(try await host.preview(input))
        } catch {
            return .failure(error)
        }
    }

    @Test("An overlapping apply invalidates dry runs on either side of admission", arguments: [false, true])
    func overlapping(applyFirst: Bool) async throws {
        let gate = FirstAdmission()
        let host = try await Self.makeHost(gate)
        let next = try Self.source("json")
        let current = await host.spec
        let target = try ComposeHost.parse(next)
        try #require(current != target)
        async let pending = Self.run(host, next, apply: applyFirst, signal: gate.entered.continuation)
        var waiting = gate.entered.stream.makeAsyncIterator()
        guard await waiting.next() != nil else {
            await gate.release()
            _ = try await pending.get()
            Issue.record("The first request did not reach admission")
            return
        }
        let other = await Self.run(host, next, apply: !applyFirst)
        await gate.release()
        let first = await pending
        let (applied, preview) = applyFirst ? (first, other) : (other, first)
        _ = try applied.get()
        guard case .failure(.serverBusy(retryAfterSeconds: 5)) = preview else {
            Issue.record("A stale Compose dry run passed admission")
            return
        }
        #expect(await host.spec == target)
        let fresh = try await host.preview(next)
        #expect(fresh.refusal == nil && fresh.restart == nil && fresh.reloaded.isEmpty)
    }
}

extension ComposePreviewEpochTests {
    private static func application(_ host: ComposeHost, _ yaml: String) async throws -> ComposeBlockAPI.Edit {
        let preview = try await host.review(.preview(yaml))
        #expect(preview.operation == .apply)
        #expect(preview.valid)
        let token = try #require(preview.token)
        return .apply(.init(yaml: yaml, token: token))
    }

    private static func assertPublished(_ host: ComposeHost, _ target: ComposeSpec, revision: String?) async {
        let live = await host.registry.system(ComposeSpec.defaultPipeline)
        let preset = await host.registry.simpleSelections.preset
        #expect(live?.graph != nil)
        #expect(await host.spec == target)
        #expect(preset?.revision == revision)
        #expect(preset?.spec == (revision == nil ? nil : target))
        guard case .resident(let chat) = await host.held[target.answer] else {
            Issue.record("The chat service was not restored")
            return
        }
        #expect(await host.chat === chat)
    }

    @Test("The host restores the live graph, service and Simple revision without the original draft", arguments: [false, true])
    func reverse(hasRevision: Bool) async throws {
        let gate = FirstAdmission()
        await gate.release()
        let revision = hasRevision ? String(repeating: "a", count: 64) : nil
        let host = try await Self.makeHost(gate, revision: revision)
        let current = await host.spec
        let next = try Self.source("json")
        let proposed = try ComposeHost.parse(next)
        let apply = try await Self.application(host, next.yaml)
        await Self.assertPublished(host, current, revision: revision)
        let result = try await host.review(apply)
        #expect(result.token == nil)
        #expect(result.canRollback == true)
        let changed = try #require(await host.presetRevision)
        await Self.assertPublished(host, proposed, revision: changed)
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await host.review(apply) }
        let same = try await host.review(.preview(next.yaml))
        #expect(same.status == .unchanged)
        #expect(same.token == nil)
        let reverse = try await host.review(.previewRollback)
        #expect(reverse.operation == .rollback)
        let rollback = ComposeBlockAPI.Edit.rollback(.init(token: try #require(reverse.token)))
        let undone = try await host.review(rollback)
        #expect(undone.canRollback == false)
        await Self.assertPublished(host, current, revision: revision)
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await host.review(rollback) }
        let empty = try await host.review(.previewRollback)
        #expect(empty.token == nil)
        #expect(empty.canRollback == false)
    }

    @Test("A different host and a later successful legacy publication invalidate a review")
    func stale() async throws {
        let gate = FirstAdmission()
        await gate.release()
        let host = try await Self.makeHost(gate)
        let other = try await Self.makeHost(gate)
        let json = try Self.source("json")
        let apply = try await Self.application(host, json.yaml)
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await other.review(apply) }
        _ = try await host.review(apply)
        let restore = try await host.review(.previewRollback)
        let rollback = ComposeBlockAPI.Edit.rollback(.init(token: try #require(restore.token)))
        _ = try await host.apply(json)
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await host.review(rollback) }
        #expect(await host.deployments.previous == nil)
    }

    @Test("A cancelled admission leaves the deployment and earlier restore point intact")
    func cancelled() async throws {
        let gate = FirstAdmission()
        await gate.release()
        let host = try await Self.makeHost(gate)
        let apply = try await Self.application(host, Self.source("json").yaml)
        _ = try await host.review(apply)
        let ticket = try await host.review(.previewRollback)
        let rollback = ComposeBlockAPI.Edit.rollback(.init(token: try #require(ticket.token)))
        let before = await host.deployments
        await gate.arm()
        let job = Task {
            defer { gate.entered.continuation.finish() }
            return try await host.review(rollback)
        }
        var entries = gate.entered.stream.makeAsyncIterator()
        let entered = await entries.next() != nil
        if entered {
            await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await host.review(.previewRollback) }
        }
        job.cancel()
        await gate.release()
        #expect(entered)
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await job.value }
        let after = await host.deployments
        #expect(after.previous?.id == before.previous?.id)
        #expect(after.generation == before.generation)
        #expect(!after.degraded)
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await host.review(rollback) }
        let retry = try await host.review(.previewRollback)
        #expect(retry.token != ticket.token)
        #expect(retry.token != nil)
    }

    @Test("No review ticket for cache misses, paths, container IDs or unbudgeted models")
    func localOnly() async throws {
        let gate = FirstAdmission()
        await gate.release()
        let host = try await Self.makeHost(gate)
        let base = try Self.source("json").yaml
        for invalid in ["./weights", "../x", "/tmp/weights", "~/local", "org/missing", "org/zero", "docker.io/x", "cr.hf.co/owner/id:Q4"] {
            let input = base.replacingOccurrences(of: "org/chat", with: invalid)
            try #require(input != base)
            await #expect(throws: ComposeBlockAPI.Failure.refused) { _ = try await host.review(.preview(input)) }
        }
        #expect(await host.deployments.previous == nil)
    }
}

extension ComposePreviewEpochTests {
    private final class Selection: Sendable {
        let version = Atomic<Int>(0)
    }

    @Test("Loss or replacement of a cached model consumes the ticket even when the path returns", arguments: [1, 2, 3, 4])
    func lostCache(version: Int) async throws {
        let gate = FirstAdmission()
        await gate.release()
        let selected = Selection()
        let host = try await Self.makeHost(gate, selection: selected)
        let before = await host.spec
        let request = try await Self.application(host, Self.source("json").yaml)
        selected.version.store(version, ordering: .releasing)
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await host.review(request) }
        selected.version.store(0, ordering: .releasing)
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await host.review(request) }
        await Self.assertPublished(host, before, revision: nil)
    }

    @Test("A hot chat switch to a missing pinned folder never reaches the network resolver")
    func pinnedSwitch() async throws {
        let gate = FirstAdmission()
        await gate.release()
        let host = try await Self.makeHost(gate)
        let initial = await host.spec
        let source = try Self.source("json").yaml.replacingOccurrences(of: "org/chat", with: "org/other")
        let diff = try await host.review(.preview(source))
        try #require(diff.switchesChat)
        let token = try #require(diff.token)
        await #expect(throws: ComposeBlockAPI.Failure.refused) {
            _ = try await host.review(.apply(.init(yaml: source, token: token)))
        }
        #expect(!(await host.chat.isLoaded))
        #expect(!(await host.deployments.degraded))
        await Self.assertPublished(host, initial, revision: nil)
    }

    @Test("A replacement host cannot return a review issued by its predecessor")
    func replacement() async throws {
        let gate = FirstAdmission()
        let first = try await Self.makeHost(gate)
        let next = try await Self.makeHost(gate)
        let source = try Self.source("json").yaml
        let slot = ComposeSlot(spec: await first.spec, cloudGate: CloudGate(limits: [:], storage: nil), key: { _ in "" })
        await #expect(throws: ComposeBlockAPI.Failure.unavailable) { _ = try await slot.review(.preview(source)) }
        await slot.started(first)
        let task = Task {
            defer { gate.entered.continuation.finish() }
            return try await slot.review(.preview(source))
        }
        var entries = gate.entered.stream.makeAsyncIterator()
        let entered = await entries.next() != nil
        await slot.started(next)
        await gate.release()
        try #require(entered)
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await task.value }
        let ticket = try await slot.review(.preview(source))
        #expect(ticket.token != nil)
    }

    @Test("Wrong source, wrong operation and a redundant confirmation preserve the restore point")
    func noOp() async throws {
        let gate = FirstAdmission()
        await gate.release()
        let host = try await Self.makeHost(gate)
        let yaml = try Self.source("json").yaml
        let offer = try await host.review(.preview(yaml))
        let token = try #require(offer.token)
        let wrong = ComposeBlockAPI.Edit.apply(.init(yaml: "unsupported", token: token))
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await host.review(wrong) }
        let replay = ComposeBlockAPI.Edit.apply(.init(yaml: yaml, token: token))
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await host.review(replay) }
        let fresh = try await Self.application(host, yaml)
        _ = try await host.review(fresh)
        let point = try #require(await host.deployments.previous?.id)
        let restore = try await host.review(.previewRollback)
        let reversed = try #require(restore.token)
        await #expect(throws: ComposeBlockAPI.Failure.changed) {
            _ = try await host.review(.apply(.init(yaml: yaml, token: reversed)))
        }
        #expect(await host.deployments.previous?.id == point)
    }
}

extension ComposePreviewEpochTests {
    @Test("Never overwrite an external chat adapter registration", TrainingScratch())
    func externalAdapter() async throws {
        let gate = FirstAdmission()
        await gate.release()
        let (engine, chat, directories) = try await AdapterServingTests.served()
        defer { await withTaskCancellationShield { await chat.unloadModel() } }
        let host = try await Self.makeHost(gate, owner: chat)
        let yaml = try Self.source("json").yaml
        #expect(!(await host.canPublishBlocks()))
        await #expect(throws: ComposeBlockAPI.Failure.refused) { _ = try await host.review(.preview(yaml)) }
        #expect(Set(await engine.adapterNames) == Set(directories.keys))
        try await chat.loadAdapters([:])
        #expect(await host.canPublishBlocks())
        let allowed = try await host.review(.preview(yaml))
        #expect(allowed.token != nil)
        #expect(await host.deployments.previous == nil)
    }

    @Test("A missing registered adapter does not become an empty successful restoration", TrainingScratch())
    func snapshot() async throws {
        let gate = FirstAdmission()
        await gate.release()
        let (engine, chat, directories) = try await AdapterServingTests.served()
        defer { await withTaskCancellationShield { await chat.unloadModel() } }
        let first = try #require(directories["a"])
        let host = try await Self.makeHost(gate, owner: chat, managed: first)
        let name = await host.spec.answer
        #expect(await engine.adapterNames == ["a"])
        try await chat.loadAdapters([:])
        let moved = try TrainingScratch.make().appending(component: "saved")
        try FileManager.default.moveItem(at: first, to: moved)
        #expect(await host.registered[name]?["a"]?.path == first.path)
        #expect(!(await host.recoverAdapters([name])))
        #expect(await host.failures[name] != nil)
    }
}

extension ComposePreviewEpochTests {
    @Test("Inventory drift while loading new targets rejects publication and rolls back cleanly (#1674)")
    func driftDuringLoad() async throws {
        let gate = FirstAdmission()
        await gate.release()
        let loadGate = FirstAdmission()
        let selected = Selection()
        let host = try await Self.makeHost(gate, selection: selected, loadGate: loadGate)
        let before = await host.spec
        let graph = ComposeBlockGraph(
            nodes: [
                ComposeBlockNode(id: "chat", kind: .model, label: "Chat", modelOrRef: "org/chat"),
                ComposeBlockNode(id: "other", kind: .model, label: "Other", modelOrRef: "org/other"),
                ComposeBlockNode(id: "result", kind: .output, label: "Result", modelOrRef: "text")
            ],
            edges: [
                ComposeBlockEdge(from: "chat", to: "other"),
                ComposeBlockEdge(from: "other", to: "result")
            ]
        )
        let yaml = try graph.compileComposeV3YAML(name: "preview", distillation: nil)
        let request = try await Self.application(host, yaml)
        let job = Task {
            defer { loadGate.entered.continuation.finish() }
            return try await host.review(request)
        }
        var entries = loadGate.entered.stream.makeAsyncIterator()
        let entered = await entries.next() != nil
        selected.version.store(2, ordering: .releasing)
        await loadGate.release()
        try #require(entered)
        await #expect(throws: ComposeBlockAPI.Failure.changed) { _ = try await job.value }
        let fresh = try #require(await loadGate.loaded)
        #expect(!(await fresh.isLoaded))
        #expect(await host.held["other"] == nil)
        #expect(await host.spec == before)
        #expect(await host.deployments.previous == nil)
        #expect(!(await host.deployments.degraded))
    }

    @Test("A file-booted editable graph previews as unchanged before apply and after rollback (#1674)")
    func fileBootedUnchangedPreview() async throws {
        let gate = FirstAdmission()
        await gate.release()
        let initial = try Self.source("text").yaml
        let fileContext = ComposeContext(base: URL(fileURLWithPath: "/tmp/compose-gate"))
        let fileDoc = try ComposeFile.document(initial, file: "/tmp/compose-gate/graph.yaml", context: fileContext)
        let inlineDoc = try ComposeHost.resolvePreset(ComposeApply(yaml: initial))
        try #require(fileDoc.revision != inlineDoc.revision)
        let host = try await Self.makeHost(gate, revision: fileDoc.revision)
        let before = try await host.review(.preview(initial))
        #expect(before.status == .unchanged && before.token == nil)
        let next = try Self.source("json").yaml
        let apply = try await Self.application(host, next)
        _ = try await host.review(apply)
        #expect(await host.presetRevision != fileDoc.revision)
        let back = try await host.review(.previewRollback)
        let token = try #require(back.token)
        _ = try await host.review(.rollback(.init(token: token)))
        #expect(await host.presetRevision == fileDoc.revision)
        let after = try await host.review(.preview(initial))
        #expect(after.status == .unchanged && after.token == nil)
    }
}

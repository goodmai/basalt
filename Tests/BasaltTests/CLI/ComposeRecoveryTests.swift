import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCloud
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("A failed editor publication either restores the actual graph or invalidates it", .serialized, .timeLimit(.minutes(1)))
struct ComposeRecoveryTests {
    private actor Loads {
        private var paths: [String] = []
        let fault: Fault
        let companion: ModelOrchestratorActor<MLXInferenceEngine>

        init(_ fault: Fault, engine: MLXInferenceEngine) {
            self.fault = fault
            companion = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        }

        func load(_ path: String) throws -> any ModelOrchestrating {
            if path == "/startup/org/companion" { return companion }
            paths.append(path)
            if path == "/pinned/org/bad", fault == .cancel { throw CancellationError() }
            if path == "/pinned/org/bad" || (fault == .unrecoverable && path == "/pinned/org/side") {
                throw BasaltError.modelNotLoaded
            }
            return ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
        }

        func recorded() -> [String] { paths }
    }

    private static func source(_ model: String) throws -> String {
        let graph = ComposeBlockGraph(
            nodes: [
                ComposeBlockNode(id: "chat", kind: .model, label: "Chat", modelOrRef: "org/chat"),
                ComposeBlockNode(id: "side", kind: .model, label: "Side", modelOrRef: model),
                ComposeBlockNode(id: "companion", kind: .model, label: "Companion", modelOrRef: "org/companion")
            ],
            edges: [ComposeBlockEdge(from: "chat", to: "side"), ComposeBlockEdge(from: "side", to: "companion")]
        )
        return try graph.compileComposeV3YAML(name: "recover")
    }

    private static func cached(_ source: String) -> ComposeReviewCache.Entry? {
        let size = source == "org/chat" || source == "org/companion" ? 1 : 6
        return .init(path: "/pinned/" + source, bytes: Int64(size) * ComposeFileTests.gb, neuralEngine: false)
    }

    private static func makeHost(
        _ old: ComposeSpec, _ next: ComposeSpec, _ loads: Loads, revision: String
    ) async throws -> ComposeHost {
        let cache = try #require(ComposeReviewCache(old, next, cached: cached))
        let diff = ComposeDiff.between(old, next)
        try #require(diff.reloaded == ["side"])
        let budget = try #require((7...24).map { Int64($0) * ComposeFileTests.gb }.first {
            diff.admission(previous: old, next: next, sizes: cache.sizes, budgetBytes: $0) == .success(.unloadFirst)
        })
        let services = ComposeServices(
            resolve: { "/startup/" + $0 },
            load: { _, path, _, _ in try await loads.load(path) },
            decider: { _ in throw BasaltError.modelNotLoaded },
            decisions: { _, _, _, _, _ in nil }, key: { _ in "" }, cloudLimits: { _ in [:] },
            cached: cached
        )
        let chat = ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
        var start = ComposeStart(
            chat: chat, decider: nil, decisions: nil, cloudGate: CloudGate(limits: [:], storage: nil),
            startup: PipelineStages(), besideDecode: true, presetRevision: revision
        )
        start.admission = ComposeAdmission(sizes: cache.sizes) { (budget, .desktop) }
        let host = ComposeHost(services: services, spec: old, start: start)
        try await host.start(defaultDecisions: nil)
        return host
    }

    enum Fault: Sendable, CaseIterable {
        case unload, unrecoverable, cancel

        var failure: ComposeBlockAPI.Failure {
            switch self {
            case .unload: .refused
            case .unrecoverable: .degraded
            case .cancel: .changed
            }
        }
    }

    @Test("An unload-first failure never exposes a dead service through the registry", arguments: Fault.allCases)
    func recover(_ fault: Fault) async throws {
        let deny = fault == .unrecoverable
        let previous = try ComposeHost.parse(ComposeApply(yaml: Self.source("org/side")))
        let yaml = try Self.source("org/bad")
        let proposed = try ComposeHost.parse(ComposeApply(yaml: yaml))
        let calls = try await Loads(fault, engine: TinyModel.engine(.qwen3))
        let companion = calls.companion
        defer { await withTaskCancellationShield { await companion.unloadModel() } }
        let revision = String(repeating: "b", count: 64)
        let host = try await Self.makeHost(previous, proposed, calls, revision: revision)
        let original = await host.deployments.generation
        try #require(await companion.isLoaded)
        let first = try await host.review(.preview(yaml))
        let other = try await host.review(.preview(yaml))
        let token = try #require(first.token)
        await #expect(throws: fault.failure) {
            _ = try await host.review(.apply(.init(yaml: yaml, token: token)))
        }
        let actual = await host.deployments
        #expect(actual.degraded == deny)
        #expect(await companion.isLoaded == !deny)
        #expect((actual.generation != original) == deny)
        #expect(await calls.recorded() == ["/startup/org/side", "/pinned/org/bad", "/pinned/org/side"])
        let held = await host.held
        #expect((held["side"] == nil) == deny)
        let registry = await host.registry.system(ComposeSpec.defaultPipeline)
        #expect((registry?.graph == nil) == deny)
        let preset = await host.registry.simpleSelections.preset
        #expect(preset?.spec == (deny ? nil : previous))
        #expect(preset?.revision == (deny ? nil : revision))
        if deny {
            #expect(held.isEmpty)
            #expect(await host.selfDecider == nil)
            #expect(!(await host.chat.isLoaded))
            await #expect(throws: BasaltError.self) { _ = try await host.preview(ComposeApply(yaml: yaml)) }
            await #expect(throws: BasaltError.self) { _ = try await host.apply(ComposeApply(yaml: yaml)) }
            let stale = try #require(other.token)
            await #expect(throws: ComposeBlockAPI.Failure.degraded) {
                _ = try await host.review(.apply(.init(yaml: yaml, token: stale)))
            }
            await #expect(throws: ComposeBlockAPI.Failure.degraded) { _ = try await host.review(.preview(yaml)) }
        } else {
            #expect(await host.failures.isEmpty)
            await #expect(throws: ComposeBlockAPI.Failure.changed) {
                _ = try await host.review(.apply(.init(yaml: yaml, token: token)))
            }
        }
    }
}

extension ComposeRecoveryTests {
    @Test("The same deploy succeeds only after removing newly registered companion adapters", TrainingScratch())
    func pendingAdapters() async throws {
        let previous = try ComposeHost.parse(ComposeApply(yaml: Self.source("org/side")))
        let yaml = try Self.source("org/replacement")
        let proposed = try ComposeHost.parse(ComposeApply(yaml: yaml))
        let directories = ["late": try LabGateTests.adapterDirectory(rank: 2, storedRank: 2, seed: 3)]
        let engine = try await TinyModel.engine(.qwen3)
        let calls = Loads(.unload, engine: engine)
        let companion = calls.companion
        defer { await withTaskCancellationShield { await companion.unloadModel() } }
        let host = try await Self.makeHost(previous, proposed, calls, revision: String(repeating: "e", count: 64))
        try #require(!(await host.chat.isLoaded))
        let first = try await host.review(.preview(yaml))
        let token = try #require(first.token)
        try await companion.loadAdapters(directories)
        await #expect(throws: ComposeBlockAPI.Failure.changed) {
            _ = try await host.review(.apply(.init(yaml: yaml, token: token)))
        }
        #expect(await host.spec == previous)
        #expect(await calls.recorded() == ["/startup/org/side"])
        #expect(Set(await engine.adapterNames) == Set(directories.keys))
        #expect(await host.deployments.previous == nil)
        try await companion.loadAdapters([:])
        let retry = try await host.review(.preview(yaml))
        let fresh = try #require(retry.token)
        _ = try await host.review(.apply(.init(yaml: yaml, token: fresh)))
        #expect(await host.spec == proposed)
        #expect(await calls.recorded() == ["/startup/org/side", "/pinned/org/replacement"])
        #expect(await host.deployments.previous != nil)
    }
}

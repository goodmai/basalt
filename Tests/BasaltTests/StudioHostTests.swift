import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Studio reservations and progress on the serving gate", .serialized, TrainingScratch())
struct StudioHostTests {
    private typealias Host = ModelOrchestratorActor<MLXInferenceEngine>

    private static func preview(_ host: Host, _ root: URL) async throws -> StudioStart {
        let session = UUID().uuidString
        let rows = (1...5).map { #"{"prompt":"Question \#($0)","target":"Answer \#($0)"}"# }
        try Data(rows.joined(separator: "\n").utf8).write(to: root.appending(component: "train.jsonl"))
        let entry = CorpusSourceEntry(id: "a", kind: .localJSONL, locator: "train.jsonl", weight: 1)
        let recipe = StudioTrainingRecipe(
            modelID: "local", method: .lora,
            hyperparameters: StudioHyperparameters(
                learningRate: 1e-4, rank: 2, alpha: 6, steps: 2,
                batch: .init(size: 1, gradAccum: 1, evalEvery: 2, sequenceLength: 128)
            ), corpus: .init(entries: [entry])
        )
        let inspection = try await host.inspectStudio(recipe, root: root, sessionID: session)
        #expect(inspection.trainCount == 4 && inspection.validationCount == 1)
        #expect(inspection.recipe.modelID == "local/qwen3")
        #expect(await host.state.training == false)
        return StudioStart(
            recipe: inspection.recipe, fingerprint: inspection.fingerprint, requestID: UUID().uuidString, sessionID: session
        )
    }

    private static func serving() async throws -> Host {
        let host = Host(engine: try await TinyModel.engine(.qwen3), telemetry: TelemetryTracker())
        await host.setModelId("local/qwen3")
        return host
    }

    @Test
    func reservationsExcludeOtherTrainingAndIgnoreStaleRelease() async throws {
        let host = try await Self.serving()
        let root = try TrainingScratch.make()
        let start = try await Self.preview(host, root)
        try await host.markTraining(true)
        await #expect(throws: BasaltError.self) { try await host.reserveStudio(start) }
        try await host.markTraining(false)
        try await host.reserveStudio(start)
        await #expect(throws: BasaltError.self) { try await host.markTraining(true) }
        await #expect(throws: BasaltError.self) { try await host.reserveStudio(start) }
        try await host.markTraining(false)
        #expect(await host.state.studio?.start == start)
        await host.releaseStudio(UUID().uuidString, sessionID: start.sessionID)
        await host.releaseStudio(start.requestID, sessionID: UUID().uuidString)
        #expect(await host.state.studio?.start == start)
        await host.releaseStudio(start.requestID, sessionID: start.sessionID)
        let replacement = StudioStart(
            recipe: start.recipe, fingerprint: start.fingerprint,
            requestID: UUID().uuidString, sessionID: start.sessionID
        )
        try await host.reserveStudio(replacement)
        await host.releaseStudio(start.requestID, sessionID: start.sessionID)
        #expect(await host.state.studio?.start == replacement)
        await host.releaseStudio(replacement.requestID, sessionID: replacement.sessionID)
        #expect(await host.state.training == false)
    }

    @Test
    func servingAliasesAndRevokedOwners() async throws {
        let host = try await Self.serving()
        let root = try TrainingScratch.make()
        let start = try await Self.preview(host, root)
        try await host.reserveStudio(start)
        await host.releaseStudio(start.requestID, sessionID: start.sessionID)
        let failure = await #expect(throws: BasaltError.self) {
            try await host.trainStudio(start, root: root, staging: root, onCancel: {}) { _, _ in
                Issue.record("A revoked owner cannot train")
            }
        }
        guard case .inferenceError("Cancelled")? = failure else {
            Issue.record("A revoked owner must observe cancellation")
            return
        }
        await host.setModelId("org/hf_" + String(repeating: "a", count: 32))
        let recipe = StudioTrainingRecipe(
            modelID: "local", method: .lora, hyperparameters: start.recipe.hyperparameters, corpus: start.recipe.corpus
        )
        let inspection = try await host.inspectStudio(recipe, root: root, sessionID: start.sessionID)
        #expect(inspection.recipe.modelID == "local")
    }

    @Test
    func inspectionRespectsRunningWorkAndActiveAdapter() async throws {
        let (engine, host, _) = try await AdapterServingTests.served()
        await host.setModelId("local/qwen3")
        let root = try TrainingScratch.make()
        let start = try await Self.preview(host, root)
        func refused() async {
            await #expect(throws: BasaltError.self) {
                try await host.inspectStudio(start.recipe, root: root, sessionID: start.sessionID)
            }
        }
        try await host.markTraining(true)
        await refused()
        try await host.markTraining(false)
        let active = try await host.gate.admit()
        await refused()
        await host.gate.release(active)
        try await engine.useAdapter("a")
        let missing = root.appending(component: "missing")
        let error = await #expect(throws: BasaltError.self) {
            try await host.inspectStudio(start.recipe, root: missing, sessionID: start.sessionID)
        }
        guard case .invalidRequestStructure("studio_requires_base_model")? = error else {
            Issue.record("The active adapter must be refused before opening the corpus")
            return
        }
        await refused()
        #expect(await engine.activeAdapter == "a")
        await #expect(throws: BasaltError.self) { try await host.reserveStudio(start) }
        #expect(await host.state.training == false)
        #expect(await engine.activeAdapter == "a")
        try await engine.useAdapter(nil)
    }

    @Test
    func changedNameRefusesReservedWorkBeforeSaving() async throws {
        let host = try await Self.serving()
        let root = try TrainingScratch.make()
        let staging = root.appending(component: "staged")
        let start = try await Self.preview(host, root)
        try await host.reserveStudio(start)
        defer { await host.releaseStudio(start.requestID, sessionID: start.sessionID) }
        await host.setModelId("local/other")
        let failure = await #expect(throws: BasaltError.self) {
            try await host.trainStudio(start, root: root, staging: staging, onCancel: {}) { _, _ in
                Issue.record("A stale reservation reached training")
            }
        }
        guard case .invalidRequestStructure(let detail)? = failure else {
            Issue.record("A changed model must invalidate the inspection")
            return
        }
        #expect(detail == StudioAdmission.staleInspection)
        #expect(!FileManager.default.fileExists(atPath: staging.path))
        #expect(await host.gate.inFlight == 0)
    }

    @Test
    func cancellationAfterStepReleasesGateAndProtectsBase() async throws {
        let host = try await Self.serving()
        let container = try #require(await host.engine.container)
        let original = await DistillTests.baseWeights(container)
        let root = try TrainingScratch.make()
        let start = try await Self.preview(host, root)
        try await host.reserveStudio(start)
        defer { await host.releaseStudio(start.requestID, sessionID: start.sessionID) }
        let staging = root.appending(component: "staged")
        let (boundaries, announced) = AsyncStream<Int>.makeStream()
        let (resume, permit) = AsyncStream<Void>.makeStream()
        let worker = Task {
            defer { announced.finish() }
            try await host.trainStudio(start, root: root, staging: staging, onCancel: {}) { step, loss in
                #expect(loss.isFinite)
                #expect(await host.gate.inFlight == 0)
                announced.yield(step)
                for await _ in resume { break }
            }
        }
        var events = boundaries.makeAsyncIterator()
        let first = await events.next()
        worker.cancel()
        permit.finish()
        #expect(first == 1)
        let error = await #expect(throws: BasaltError.self) { try await worker.value }
        guard case .inferenceError("Cancelled")? = error else {
            Issue.record("The cancelled job must end as cancelled")
            return
        }
        let remaining = await events.next()
        #expect(remaining == nil)
        #expect(await host.gate.inFlight == 0)
        #expect(await DistillTests.baseWeights(container) == original)
        #expect(!FileManager.default.fileExists(atPath: staging.appending(component: "adapter_provenance.json").path))
    }
}

@Suite("Training step admission on a concurrent server")
struct StudioStepGateTests {
    @Test
    func idleStepWaitsForServingAndBlocksParallelAdmission() async throws {
        let gate = GenerationGate(maxConcurrent: 3, maxQueue: 0)
        let request = try await gate.admit()
        #expect(try await gate.admitIdleStep(onCancel: {}) == nil)
        await gate.release(request)
        await gate.arrive()
        #expect(try await gate.admitIdleStep(onCancel: {}) == nil)
        await gate.arrived()
        let step = try #require(try await gate.admitIdleStep(onCancel: {}))
        #expect(await gate.inFlight == 1)
        await #expect(throws: BasaltError.self) { try await gate.admit() }
        #expect(try await gate.admitIdleStep(onCancel: {}) == nil)
        await gate.release(step)
        let second = try await gate.admit()
        await gate.release(second)
        #expect(await gate.checkInvariants(idle: true).isEmpty)
    }

    @Test
    func shutdownCancelsAnActiveStepAndClosesAdmission() async throws {
        let gate = GenerationGate(maxConcurrent: 4)
        let (stream, signal) = AsyncStream<Int>.makeStream()
        let step = try #require(try await gate.admitIdleStep(onCancel: { signal.yield(1) }))
        await gate.shutdown(deadline: .zero)
        signal.finish()
        var callbacks = 0
        for await n in stream { callbacks += n }
        #expect(callbacks == 1)
        await gate.release(step)
        await #expect(throws: BasaltError.self) { try await gate.admitIdleStep(onCancel: {}) }
        #expect(await gate.checkInvariants(idle: true).isEmpty)
    }
}

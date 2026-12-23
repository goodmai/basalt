@testable import BasaltCLI
import BasaltCore
@testable import BasaltInference
import Foundation
import Testing

private actor SurgeryTestEngine: InferenceEngine, ModelLab {
    private var loaded = false
    private var activeOverlays: [OverlayInfo] = []
    private var nextID = 1
    private var compareRows: [CompareRow]
    private var currentAdapter: String?
    private var onBeforeExclusive: (@Sendable () async -> Void)?
    private(set) var appliedDeltas: [WeightDelta] = []
    private(set) var comparedRequests: [CompareRequest] = []
    private(set) var gatedRequests: [GateRequest] = []
    private(set) var undoneIDs: [OverlayID] = []

    init(compareKL: Float = 0.01) {
        self.compareRows = [
            CompareRow(
                prompt: LiveProSurgeryCore.defaultGatePrompt,
                baselineText: "Paris",
                overlayText: "Paris",
                klDivergence: compareKL,
                baselinePerplexity: 1.5,
                overlayPerplexity: 1.52
            )
        ]
    }

    var isLoaded: Bool { loaded }
    var activeAdapter: String? { currentAdapter }

    func setCompareRows(_ rows: [CompareRow]) {
        compareRows = rows
    }

    func injectOverlay(id: Int, description: String = "external") {
        activeOverlays.append(OverlayInfo(id: OverlayID(rawValue: id), description: description, createdAt: Date()))
    }

    func scheduleBeforeExclusive(_ hook: @escaping @Sendable () async -> Void) {
        currentAdapter = "pending-swap"
        onBeforeExclusive = hook
    }

    func useAdapter(_ name: String?) async throws(BasaltError) {
        currentAdapter = name
        if let hook = onBeforeExclusive {
            onBeforeExclusive = nil
            await hook()
        }
    }

    func load(modelPath: String) async throws(BasaltError) {
        loaded = true
        activeOverlays.removeAll()
    }

    func unload() async {
        loaded = false
        activeOverlays.removeAll()
    }

    func generate(request: GenerationRequest) async throws(BasaltError) -> GenerationResponse {
        GenerationResponse(
            generatedText: "ok",
            promptTokens: 1,
            completionTokens: 1,
            tokensPerSecond: 1,
            generationTime: 0,
            timeToFirstToken: 0,
            memory: .init(peakBytes: 0, activeBytes: 0, cacheBytes: 0),
            finishReason: .stop
        )
    }

    func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        throw .inferenceError("stream_unused")
    }

    func anatomy() async throws(BasaltError) -> ModelAnatomy {
        throw .invalidRequestStructure(details: "unscripted")
    }

    func tensors(matching filter: String?) async throws(BasaltError) -> [TensorInfo] { [] }

    func tensor(_ request: TensorRequest) async throws(BasaltError) -> TensorReport {
        throw .invalidRequestStructure(details: "unscripted")
    }

    func promptCacheReport(namespace: String?) async -> PromptCacheReport {
        PromptCacheReport(budget: 0, bytes: 0, evictions: 0, namespaces: [])
    }

    func trace(_ request: TraceRequest) async throws(BasaltError) -> TraceReport {
        TraceReport(tokens: [], position: 0, layers: [], final: [])
    }

    func intervene(_ intervention: Intervention) async throws(BasaltError) -> OverlayInfo {
        throw .invalidRequestStructure(details: "unscripted")
    }

    func applyDelta(_ delta: WeightDelta) async throws(BasaltError) -> OverlayInfo {
        appliedDeltas.append(delta)
        let info = OverlayInfo(id: OverlayID(rawValue: nextID), description: delta.tensor, createdAt: Date())
        nextID += 1
        activeOverlays.append(info)
        return info
    }

    func overlays() async -> [OverlayInfo] {
        activeOverlays
    }

    func undo(_ overlay: OverlayID) async throws(BasaltError) {
        guard let index = activeOverlays.firstIndex(where: { $0.id == overlay }) else {
            throw .invalidRequestStructure(details: "no_overlay")
        }
        activeOverlays.remove(at: index)
        undoneIDs.append(overlay)
    }

    func compare(_ request: CompareRequest) async throws(BasaltError) -> CompareReport {
        comparedRequests.append(request)
        return CompareReport(rows: compareRows)
    }

    func gate(_ request: GateRequest) async throws(BasaltError) -> GateReport {
        gatedRequests.append(request)
        let maxKL = compareRows.map(\.klDivergence).max() ?? 0
        let passed = !compareRows.isEmpty && maxKL <= request.maxKL
        let check = GateCheck(name: "held-out mean KL", passed: passed, value: maxKL, limit: request.maxKL)
        let compare = compareRows.isEmpty ? nil : CompareReport(rows: compareRows)
        return GateReport(checks: [check], compare: compare)
    }
}

private actor ResearchOnlyTestEngine: InferenceEngine, ModelResearch {
    private var loaded = false
    private var activeOverlays: [OverlayInfo] = []
    private var nextID = 1
    private(set) var comparedRequests: [CompareRequest] = []

    var isLoaded: Bool { loaded }
    func load(modelPath: String) async throws(BasaltError) { loaded = true }
    func unload() async { loaded = false; activeOverlays.removeAll() }
    func generate(request: GenerationRequest) async throws(BasaltError) -> GenerationResponse {
        GenerationResponse(
            generatedText: "ok", promptTokens: 1, completionTokens: 1, tokensPerSecond: 1,
            generationTime: 0, timeToFirstToken: 0,
            memory: .init(peakBytes: 0, activeBytes: 0, cacheBytes: 0), finishReason: .stop
        )
    }
    func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        throw .inferenceError("stream_unused")
    }
    func anatomy() async throws(BasaltError) -> ModelAnatomy { throw .invalidRequestStructure(details: "unscripted") }
    func tensors(matching filter: String?) async throws(BasaltError) -> [TensorInfo] { [] }
    func tensor(_ request: TensorRequest) async throws(BasaltError) -> TensorReport { throw .invalidRequestStructure(details: "unscripted") }
    func promptCacheReport(namespace: String?) async -> PromptCacheReport { PromptCacheReport(budget: 0, bytes: 0, evictions: 0, namespaces: []) }
    func trace(_ request: TraceRequest) async throws(BasaltError) -> TraceReport { TraceReport(tokens: [], position: 0, layers: [], final: []) }
    func intervene(_ intervention: Intervention) async throws(BasaltError) -> OverlayInfo { throw .invalidRequestStructure(details: "unscripted") }
    func applyDelta(_ delta: WeightDelta) async throws(BasaltError) -> OverlayInfo {
        let info = OverlayInfo(id: OverlayID(rawValue: nextID), description: delta.tensor, createdAt: Date())
        nextID += 1
        activeOverlays.append(info)
        return info
    }
    func overlays() async -> [OverlayInfo] { activeOverlays }
    func undo(_ overlay: OverlayID) async throws(BasaltError) {
        activeOverlays.removeAll { $0.id == overlay }
    }
    func compare(_ request: CompareRequest) async throws(BasaltError) -> CompareReport {
        comparedRequests.append(request)
        return CompareReport(rows: [])
    }
}

@Suite("LiveProObservabilityHost surgery wiring (#1675)")
struct LiveProSurgeryHostTests {
    private static let session = "master-digest::s1"

    private static func makeLoadedHost(
        compareKL: Float = 0.012,
        researchTools: Bool = true,
        modelPath: String = "/models/org/model-a",
        modelID: String = "org/model-a",
        gate: GenerationGate = GenerationGate()
    ) async throws -> (SurgeryTestEngine, ModelOrchestratorActor<SurgeryTestEngine>, LiveProObservabilityHost) {
        let engine = SurgeryTestEngine(compareKL: compareKL)
        let orchestrator = ModelOrchestratorActor(engine: engine, gate: gate)
        try await orchestrator.loadModel(path: modelPath)
        await orchestrator.setModelId(modelID)
        let host = LiveProObservabilityHost(
            orchestrator: orchestrator,
            researchTools: researchTools,
            masterKeyDigest: "master-digest"
        )
        return (engine, orchestrator, host)
    }

    @Test("Full plan, apply, gate, status, and undo lifecycle updates live snapshots")
    func fullPlanApplyGateStatusUndoFlow() async throws {
        let (engine, _, host) = try await Self.makeLoadedHost()
        let initial = try await host.snapshot(sessionID: Self.session)
        #expect(initial.surgeryAvailable && !initial.baseWeightRevision.isEmpty)
        #expect(initial.currentOverlayID == nil && initial.activeOverlays.isEmpty)

        let plan = try await host.planSurgery(
            SurgeryPlanRequest(sessionID: Self.session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.5, note: "test")
        )
        #expect(plan.modelGeneration == initial.modelGeneration && plan.baseWeightRevision == initial.baseWeightRevision)
        #expect(await host.plannedToolName(planID: plan.planID, sessionID: Self.session) == "weights_delta")

        let applied = try await host.applySurgery(
            SurgeryApplyRequest(planID: plan.planID, sessionID: Self.session, canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true)
        )
        let overlayID = try #require(applied.appliedOverlayID)
        #expect(applied.state == .appliedPendingGate && applied.liveCurrentOverlayID == overlayID)

        let afterApply = try await host.snapshot(sessionID: Self.session)
        #expect(afterApply.currentOverlayID == overlayID && afterApply.activeOverlays.count == 1)
        #expect(afterApply.modelGeneration == initial.modelGeneration)

        let gated = try await host.gateSurgery(
            SurgeryGateRequest(planID: plan.planID, sessionID: Self.session, overlayID: overlayID, maxKLThreshold: 0.05)
        )
        #expect(gated.state == .gatePassed && gated.gate?.status == .passed && gated.reversible)

        let status = try await host.surgeryStatus(planID: plan.planID, sessionID: Self.session)
        #expect(status.state == .gatePassed && status.appliedOverlayID == overlayID)

        let undone = try await host.undoSurgery(
            SurgeryUndoRequest(
                sessionID: Self.session,
                overlayID: overlayID,
                expectedModelGeneration: initial.modelGeneration,
                expectedBaseWeightRevision: initial.baseWeightRevision
            )
        )
        #expect(undone.state == .undone && undone.liveCurrentOverlayID == nil)

        let afterUndo = try await host.snapshot(sessionID: Self.session)
        #expect(afterUndo.currentOverlayID == nil && afterUndo.activeOverlays.isEmpty)
        let appliedDeltas = await engine.appliedDeltas
        let gatedRequests = await engine.gatedRequests
        let comparedRequests = await engine.comparedRequests
        let undoneIDs = await engine.undoneIDs
        #expect(appliedDeltas.count == 1 && appliedDeltas.first?.values == [1.0])
        #expect(gatedRequests.count == 1 && comparedRequests.isEmpty)
        #expect(undoneIDs == [OverlayID(rawValue: Int(overlayID))])
    }

    @Test("All surgery endpoints refuse calls when researchTools is false")
    func refusesWhenResearchToolsDisabled() async throws {
        let (_, _, host) = try await Self.makeLoadedHost(researchTools: false)
        let snap = try await host.snapshot(sessionID: Self.session)
        #expect(!snap.surgeryAvailable && !snap.researchToolsEnabled)
        #expect(await host.plannedToolName(planID: "p1", sessionID: Self.session) == nil)
        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "weights_delta")) {
            _ = try await host.planSurgery(
                SurgeryPlanRequest(sessionID: Self.session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.2)
            )
        }
        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "weights_delta")) {
            _ = try await host.applySurgery(
                SurgeryApplyRequest(planID: "p1", sessionID: Self.session, canonicalOperationDigest: "d", confirmApply: true)
            )
        }
        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "gate_check")) {
            _ = try await host.gateSurgery(
                SurgeryGateRequest(planID: "p1", sessionID: Self.session, overlayID: 1, maxKLThreshold: 0.05)
            )
        }
        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "overlay_undo")) {
            _ = try await host.undoSurgery(
                SurgeryUndoRequest(
                    sessionID: Self.session, overlayID: 1,
                    expectedModelGeneration: snap.modelGeneration, expectedBaseWeightRevision: snap.baseWeightRevision
                )
            )
        }
        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "overlays_list")) {
            _ = try await host.surgeryStatus(planID: "p1", sessionID: Self.session)
        }
    }

    @Test("Rejects stale model generation and wrong operation digest")
    func rejectsStaleGenerationAndWrongDigest() async throws {
        let (engine, orchestrator, host) = try await Self.makeLoadedHost()
        let plan = try await host.planSurgery(
            SurgeryPlanRequest(sessionID: Self.session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.5)
        )
        await #expect(throws: ProSurgeryError.digestMismatch) {
            _ = try await host.applySurgery(
                SurgeryApplyRequest(
                    planID: plan.planID, sessionID: Self.session,
                    canonicalOperationDigest: "bad-digest", confirmApply: true
                )
            )
        }
        try await orchestrator.loadModel(path: "/models/org/model-b")
        await orchestrator.setModelId("org/model-b")
        let refreshed = try await host.snapshot(sessionID: Self.session)
        #expect(refreshed.modelGeneration > plan.modelGeneration)
        await #expect(throws: ProSurgeryError.generationMismatch(expected: plan.modelGeneration, actual: refreshed.modelGeneration)) {
            _ = try await host.applySurgery(
                SurgeryApplyRequest(
                    planID: plan.planID, sessionID: Self.session,
                    canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true
                )
            )
        }
        #expect(await engine.appliedDeltas.isEmpty)
    }
}

extension LiveProSurgeryHostTests {
    @Test("Gate check fails closed on empty compare rows and rejects unsupported operations")
    func gateFailsClosedAndUnsupportedOperationRejected() async throws {
        let (engine, _, host) = try await Self.makeLoadedHost()
        await engine.setCompareRows([])
        let unsupportedPlan = try await host.planSurgery(
            SurgeryPlanRequest(sessionID: Self.session, kind: .adapterApply, target: "layers.0.mlp", scale: 0.5)
        )
        await #expect(throws: ProSurgeryError.invalidRequest("unsupported_operation")) {
            _ = try await host.applySurgery(
                SurgeryApplyRequest(
                    planID: unsupportedPlan.planID, sessionID: Self.session,
                    canonicalOperationDigest: unsupportedPlan.canonicalOperationDigest, confirmApply: true
                )
            )
        }
        let plan = try await host.planSurgery(
            SurgeryPlanRequest(sessionID: Self.session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.5)
        )
        let applied = try await host.applySurgery(
            SurgeryApplyRequest(
                planID: plan.planID, sessionID: Self.session,
                canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true
            )
        )
        let overlayID = try #require(applied.appliedOverlayID)
        let gated = try await host.gateSurgery(
            SurgeryGateRequest(planID: plan.planID, sessionID: Self.session, overlayID: overlayID, maxKLThreshold: 0.05)
        )
        #expect(gated.state == .gateFailedReversible && gated.gate?.status == .failed)
        #expect(gated.gate?.summary == "no_compare_rows" && gated.reversible)
    }

    @Test("H1: gateSurgery fails closed on non-ModelLab engine without calling compare")
    func gateFailsClosedWithoutModelLab() async throws {
        let engine = ResearchOnlyTestEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "/models/org/model-a")
        await orchestrator.setModelId("org/model-a")
        let host = LiveProObservabilityHost(orchestrator: orchestrator, researchTools: true, masterKeyDigest: "master-digest")
        let plan = try await host.planSurgery(
            SurgeryPlanRequest(sessionID: Self.session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.5)
        )
        let applied = try await host.applySurgery(
            SurgeryApplyRequest(
                planID: plan.planID, sessionID: Self.session,
                canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true
            )
        )
        let overlayID = try #require(applied.appliedOverlayID)
        await #expect(throws: ProSurgeryError.invalidRequest("quality gate is not available on this engine")) {
            _ = try await host.gateSurgery(
                SurgeryGateRequest(planID: plan.planID, sessionID: Self.session, overlayID: overlayID, maxKLThreshold: 0.5)
            )
        }
        #expect(await engine.comparedRequests.isEmpty)
    }

    @Test("H2: apply, gate, and undo reject swaps between initial check and exclusive closure")
    func rejectsSwapsBeforeExclusiveClosure() async throws {
        let (engine, _, host) = try await Self.makeLoadedHost()
        let applyPlan = try await host.planSurgery(
            SurgeryPlanRequest(sessionID: Self.session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.5)
        )
        await engine.scheduleBeforeExclusive {
            await engine.injectOverlay(id: 99)
        }
        await #expect(throws: ProSurgeryError.overlayMismatch(expected: nil, actual: 99)) {
            _ = try await host.applySurgery(
                SurgeryApplyRequest(
                    planID: applyPlan.planID, sessionID: Self.session,
                    canonicalOperationDigest: applyPlan.canonicalOperationDigest, confirmApply: true
                )
            )
        }
        #expect(await engine.appliedDeltas.isEmpty)

        let clean = try await Self.makeLoadedHost()
        let plan = try await clean.2.planSurgery(
            SurgeryPlanRequest(sessionID: Self.session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.5)
        )
        let applied = try await clean.2.applySurgery(
            SurgeryApplyRequest(
                planID: plan.planID, sessionID: Self.session,
                canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true
            )
        )
        let overlayID = try #require(applied.appliedOverlayID)
        await clean.0.scheduleBeforeExclusive {
            await clean.0.injectOverlay(id: 77)
        }
        await #expect(throws: ProSurgeryError.overlayMismatch(expected: overlayID, actual: 77)) {
            _ = try await clean.2.gateSurgery(
                SurgeryGateRequest(planID: plan.planID, sessionID: Self.session, overlayID: overlayID, maxKLThreshold: 0.05)
            )
        }
        #expect(await clean.0.gatedRequests.isEmpty)

        let undoHost = try await Self.makeLoadedHost()
        let undoPlan = try await undoHost.2.planSurgery(
            SurgeryPlanRequest(sessionID: Self.session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.5)
        )
        let undoApplied = try await undoHost.2.applySurgery(
            SurgeryApplyRequest(
                planID: undoPlan.planID, sessionID: Self.session,
                canonicalOperationDigest: undoPlan.canonicalOperationDigest, confirmApply: true
            )
        )
        let undoID = try #require(undoApplied.appliedOverlayID)
        let swapOrch = undoHost.1
        await undoHost.0.scheduleBeforeExclusive {
            await swapOrch.setModelId("org/model-b")
        }
        await #expect(throws: ProSurgeryError.generationMismatch(expected: undoPlan.modelGeneration, actual: undoPlan.modelGeneration + 1)) {
            _ = try await undoHost.2.undoSurgery(
                SurgeryUndoRequest(
                    sessionID: Self.session, overlayID: undoID,
                    expectedModelGeneration: undoPlan.modelGeneration,
                    expectedBaseWeightRevision: undoPlan.baseWeightRevision
                )
            )
        }
        #expect(await undoHost.0.undoneIDs.isEmpty)
    }
}

extension LiveProSurgeryHostTests {
    @Test("H3: transient busy error propagates and preserves overlay ownership across retry")
    func transientBusyPropagatesAndPreservesOwnership() async throws {
        let (_, orchestrator, host) = try await Self.makeLoadedHost(gate: GenerationGate(maxConcurrent: 1, maxQueue: 0))
        let plan = try await host.planSurgery(
            SurgeryPlanRequest(sessionID: Self.session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.5)
        )
        let applied = try await host.applySurgery(
            SurgeryApplyRequest(
                planID: plan.planID, sessionID: Self.session,
                canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true
            )
        )
        let overlayID = try #require(applied.appliedOverlayID)
        let held = try await orchestrator.gate.admit()
        await #expect(throws: ProSurgeryError.busy) {
            _ = try await host.surgeryStatus(planID: plan.planID, sessionID: Self.session)
        }
        await #expect(throws: ProSurgeryError.busy) {
            _ = try await host.snapshot(sessionID: Self.session)
        }
        await orchestrator.gate.release(held)
        let retried = try await host.surgeryStatus(planID: plan.planID, sessionID: Self.session)
        #expect(retried.state == .appliedPendingGate && retried.appliedOverlayID == overlayID && retried.reversible)
        let afterRetry = try await host.snapshot(sessionID: Self.session)
        #expect(afterRetry.currentOverlayID == overlayID && afterRetry.activeOverlays.count == 1)
        let undone = try await host.undoSurgery(
            SurgeryUndoRequest(
                sessionID: Self.session, overlayID: overlayID,
                expectedModelGeneration: plan.modelGeneration,
                expectedBaseWeightRevision: plan.baseWeightRevision
            )
        )
        #expect(undone.state == .undone && undone.liveCurrentOverlayID == nil)
    }
}

@Suite("LiveProObservabilityHost real ModelLab gate parity (#1675)", .serialized)
struct LiveProSurgeryRealGateTests {
    @Test("H1: real weight delta produces non-zero pristine-baseline KL; below threshold fails and at or above passes")
    func realDeltaGateChecksAgainstPristineBaseline() async throws {
        let engine = try await TinyModel.engine(.qwen3)
        await engine.skipJournalForDeltaTests()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        await orchestrator.setModelId("org/tiny-qwen3")
        let host = LiveProObservabilityHost(
            orchestrator: orchestrator,
            researchTools: true,
            masterKeyDigest: "master-digest"
        )
        let session = "master-digest::s1"
        let initial = try await host.snapshot(sessionID: session)
        let plan = try await host.planSurgery(
            SurgeryPlanRequest(sessionID: session, kind: .weightsDelta, target: "model.norm.weight", scale: 5.0, note: "h1")
        )
        let applied = try await host.applySurgery(
            SurgeryApplyRequest(
                planID: plan.planID, sessionID: session,
                canonicalOperationDigest: plan.canonicalOperationDigest, confirmApply: true
            )
        )
        let overlayID = try #require(applied.appliedOverlayID)
        let probe = try await host.gateSurgery(
            SurgeryGateRequest(planID: plan.planID, sessionID: session, overlayID: overlayID, maxKLThreshold: 1e-6)
        )
        let measuredKL = try #require(probe.gate?.maxKL)
        #expect(measuredKL > 0)
        #expect(probe.state == .gateFailedReversible && probe.gate?.status == .failed)

        let below = try await host.gateSurgery(
            SurgeryGateRequest(planID: plan.planID, sessionID: session, overlayID: overlayID, maxKLThreshold: measuredKL * 0.5)
        )
        #expect(below.state == .gateFailedReversible && below.gate?.status == .failed)

        let atOrAbove = try await host.gateSurgery(
            SurgeryGateRequest(planID: plan.planID, sessionID: session, overlayID: overlayID, maxKLThreshold: measuredKL * 1.01)
        )
        #expect(atOrAbove.state == .gatePassed && atOrAbove.gate?.status == .passed)

        let undone = try await host.undoSurgery(
            SurgeryUndoRequest(
                sessionID: session, overlayID: overlayID,
                expectedModelGeneration: initial.modelGeneration,
                expectedBaseWeightRevision: initial.baseWeightRevision
            )
        )
        #expect(undone.state == .undone && undone.liveCurrentOverlayID == nil)
    }
}

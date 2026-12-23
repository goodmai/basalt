@testable import BasaltCLI
import BasaltCore
import Foundation
import Testing

private actor SurgeryTestEngine: InferenceEngine, ModelResearch {
    private var loaded = false
    private var activeOverlays: [OverlayInfo] = []
    private var nextID = 1
    private var compareRows: [CompareRow]
    private(set) var appliedDeltas: [WeightDelta] = []
    private(set) var comparedRequests: [CompareRequest] = []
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

    func setCompareRows(_ rows: [CompareRow]) {
        compareRows = rows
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
}

@Suite("LiveProObservabilityHost surgery wiring (#1675)")
struct LiveProSurgeryHostTests {
    private static let session = "master-digest::s1"

    private static func makeLoadedHost(
        compareKL: Float = 0.012,
        researchTools: Bool = true,
        modelPath: String = "/models/org/model-a",
        modelID: String = "org/model-a"
    ) async throws -> (SurgeryTestEngine, ModelOrchestratorActor<SurgeryTestEngine>, LiveProObservabilityHost) {
        let engine = SurgeryTestEngine(compareKL: compareKL)
        let orchestrator = ModelOrchestratorActor(engine: engine)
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
        let comparedRequests = await engine.comparedRequests
        let undoneIDs = await engine.undoneIDs
        #expect(appliedDeltas.count == 1 && appliedDeltas.first?.values == [1.0])
        #expect(comparedRequests.count == 1 && undoneIDs == [OverlayID(rawValue: Int(overlayID))])
    }

    @Test("All surgery endpoints refuse calls when researchTools is false")
    func refusesWhenResearchToolsDisabled() async throws {
        let engine = SurgeryTestEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "/models/org/model-a")
        await orchestrator.setModelId("org/model-a")
        let host = LiveProObservabilityHost(
            orchestrator: orchestrator,
            researchTools: false,
            masterKeyDigest: "master-digest"
        )
        let session = "master-digest::s1"

        let snap = try await host.snapshot(sessionID: session)
        #expect(!snap.surgeryAvailable)
        #expect(!snap.researchToolsEnabled)
        #expect(await host.plannedToolName(planID: "p1", sessionID: session) == nil)

        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "weights_delta")) {
            _ = try await host.planSurgery(
                SurgeryPlanRequest(sessionID: session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.2)
            )
        }
        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "weights_delta")) {
            _ = try await host.applySurgery(
                SurgeryApplyRequest(planID: "p1", sessionID: session, canonicalOperationDigest: "d", confirmApply: true)
            )
        }
        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "gate_check")) {
            _ = try await host.gateSurgery(
                SurgeryGateRequest(planID: "p1", sessionID: session, overlayID: 1, maxKLThreshold: 0.05)
            )
        }
        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "overlay_undo")) {
            _ = try await host.undoSurgery(
                SurgeryUndoRequest(
                    sessionID: session,
                    overlayID: 1,
                    expectedModelGeneration: snap.modelGeneration,
                    expectedBaseWeightRevision: snap.baseWeightRevision
                )
            )
        }
        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "overlays_list")) {
            _ = try await host.surgeryStatus(planID: "p1", sessionID: session)
        }
    }

    @Test("Rejects stale model generation and wrong operation digest")
    func rejectsStaleGenerationAndWrongDigest() async throws {
        let engine = SurgeryTestEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "/models/org/model-a")
        await orchestrator.setModelId("org/model-a")
        let host = LiveProObservabilityHost(
            orchestrator: orchestrator,
            researchTools: true,
            masterKeyDigest: "master-digest"
        )
        let session = "master-digest::s1"

        let plan = try await host.planSurgery(
            SurgeryPlanRequest(sessionID: session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.5)
        )
        await #expect(throws: ProSurgeryError.digestMismatch) {
            _ = try await host.applySurgery(
                SurgeryApplyRequest(
                    planID: plan.planID,
                    sessionID: session,
                    canonicalOperationDigest: "bad-digest",
                    confirmApply: true
                )
            )
        }

        try await orchestrator.loadModel(path: "/models/org/model-b")
        await orchestrator.setModelId("org/model-b")
        let refreshed = try await host.snapshot(sessionID: session)
        #expect(refreshed.modelGeneration > plan.modelGeneration)

        await #expect(throws: ProSurgeryError.generationMismatch(expected: plan.modelGeneration, actual: refreshed.modelGeneration)) {
            _ = try await host.applySurgery(
                SurgeryApplyRequest(
                    planID: plan.planID,
                    sessionID: session,
                    canonicalOperationDigest: plan.canonicalOperationDigest,
                    confirmApply: true
                )
            )
        }
        #expect(await engine.appliedDeltas.isEmpty)
    }

    @Test("Gate check fails closed on empty compare rows and rejects unsupported operations")
    func gateFailsClosedAndUnsupportedOperationRejected() async throws {
        let engine = SurgeryTestEngine()
        await engine.setCompareRows([])
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "/models/org/model-a")
        await orchestrator.setModelId("org/model-a")
        let host = LiveProObservabilityHost(
            orchestrator: orchestrator,
            researchTools: true,
            masterKeyDigest: "master-digest"
        )
        let session = "master-digest::s1"

        let unsupportedPlan = try await host.planSurgery(
            SurgeryPlanRequest(sessionID: session, kind: .adapterApply, target: "layers.0.mlp", scale: 0.5)
        )
        await #expect(throws: ProSurgeryError.invalidRequest("unsupported_operation")) {
            _ = try await host.applySurgery(
                SurgeryApplyRequest(
                    planID: unsupportedPlan.planID,
                    sessionID: session,
                    canonicalOperationDigest: unsupportedPlan.canonicalOperationDigest,
                    confirmApply: true
                )
            )
        }

        let plan = try await host.planSurgery(
            SurgeryPlanRequest(sessionID: session, kind: .weightsDelta, target: "layers.0.mlp", scale: 0.5)
        )
        let applied = try await host.applySurgery(
            SurgeryApplyRequest(
                planID: plan.planID,
                sessionID: session,
                canonicalOperationDigest: plan.canonicalOperationDigest,
                confirmApply: true
            )
        )
        let overlayID = try #require(applied.appliedOverlayID)
        let gated = try await host.gateSurgery(
            SurgeryGateRequest(planID: plan.planID, sessionID: session, overlayID: overlayID, maxKLThreshold: 0.05)
        )
        #expect(gated.state == .gateFailedReversible)
        #expect(gated.gate?.status == .failed)
        #expect(gated.gate?.summary == "no_compare_rows")
        #expect(gated.reversible)
    }
}

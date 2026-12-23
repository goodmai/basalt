@testable import BasaltCLI
import BasaltCore
import Foundation
import Testing

private actor BackendTestEngine: InferenceEngine, ModelLab {
    private var loaded = false
    private var activeOverlays: [OverlayInfo] = []
    private var nextRawID = 1
    private var compareRows: [CompareRow]
    private(set) var appliedDeltas: [WeightDelta] = []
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
                overlayPerplexity: 1.51
            )
        ]
    }

    var isLoaded: Bool { loaded }

    func setNextRawID(_ rawID: Int) { nextRawID = rawID }
    func setCompareRows(_ rows: [CompareRow]) { compareRows = rows }
    func removeAllOverlaysExternally() { activeOverlays.removeAll() }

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
        let info = OverlayInfo(id: OverlayID(rawValue: nextRawID), description: delta.tensor, createdAt: Date())
        nextRawID += 1
        activeOverlays.append(info)
        return info
    }

    func overlays() async -> [OverlayInfo] { activeOverlays }

    func undo(_ overlay: OverlayID) async throws(BasaltError) {
        guard let index = activeOverlays.firstIndex(where: { $0.id == overlay }) else {
            throw .invalidRequestStructure(details: "no_overlay")
        }
        activeOverlays.remove(at: index)
        undoneIDs.append(overlay)
    }

    func compare(_ request: CompareRequest) async throws(BasaltError) -> CompareReport {
        CompareReport(rows: compareRows)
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

@Suite("LiveProSurgeryCore validation and mapping (#1675, #1597)")
struct LiveProSurgeryCoreTests {
    @Test("makeWeightDelta trims valid weights_delta target and rejects unsupported operations")
    func makeWeightDeltaAcceptsValidAndRejectsUnsupported() throws {
        let delta = try LiveProSurgeryCore.makeWeightDelta(
            draft: SurgeryDraft(kind: .weightsDelta, target: "  model.norm.weight  ", scale: 0.25, note: "ok")
        )
        #expect(delta.tensor == "model.norm.weight")
        #expect(delta.values == [1.0])
        #expect(delta.scale == 0.25)

        for unsupported in [SurgeryOperationKind.adapterApply, .steerCommit] {
            #expect(throws: ProSurgeryError.invalidRequest("unsupported_operation")) {
                _ = try LiveProSurgeryCore.makeWeightDelta(
                    draft: SurgeryDraft(kind: unsupported, target: "model.norm.weight", scale: 0.25)
                )
            }
        }
    }

    @Test("makeWeightDelta rejects invalid targets, notes, and scales including Float underflow")
    func makeWeightDeltaRejectsInvalidDrafts() {
        let emptyTargets = ["", "   "]
        for target in emptyTargets {
            #expect(throws: ProSurgeryError.invalidRequest(SurgeryValidationError.emptyTarget.errorKey)) {
                _ = try LiveProSurgeryCore.makeWeightDelta(
                    draft: SurgeryDraft(kind: .weightsDelta, target: target, scale: 0.5)
                )
            }
        }
        let invalidTargets = ["../secret", "layers.0/bad space", String(repeating: "a", count: 161)]
        for target in invalidTargets {
            #expect(throws: ProSurgeryError.invalidRequest(SurgeryValidationError.invalidTarget.errorKey)) {
                _ = try LiveProSurgeryCore.makeWeightDelta(
                    draft: SurgeryDraft(kind: .weightsDelta, target: target, scale: 0.5)
                )
            }
        }
        let invalidScales: [Double] = [0, .nan, .infinity, -.infinity, 100.1, -100.1, 1e-50]
        for scale in invalidScales {
            #expect(throws: ProSurgeryError.invalidRequest(SurgeryValidationError.invalidScale.errorKey)) {
                _ = try LiveProSurgeryCore.makeWeightDelta(
                    draft: SurgeryDraft(kind: .weightsDelta, target: "model.norm.weight", scale: scale)
                )
            }
        }
        #expect(throws: ProSurgeryError.invalidRequest(SurgeryValidationError.noteTooLong.errorKey)) {
            _ = try LiveProSurgeryCore.makeWeightDelta(
                draft: SurgeryDraft(
                    kind: .weightsDelta,
                    target: "model.norm.weight",
                    scale: 0.5,
                    note: String(repeating: "x", count: 241)
                )
            )
        }
    }

    @Test("makeGateRequest clamps huge finite threshold and rejects non-positive or non-finite values")
    func makeGateRequestBounds() throws {
        let capped = try LiveProSurgeryCore.makeGateRequest(thresholdKL: .greatestFiniteMagnitude)
        #expect(capped.maxKL == .greatestFiniteMagnitude)
        #expect(capped.heldOut == [LiveProSurgeryCore.defaultGatePrompt])

        for bad in [0.0, -0.01, .nan, .infinity, -.infinity] {
            #expect(throws: ProSurgeryError.invalidRequest("invalid_gate_threshold")) {
                _ = try LiveProSurgeryCore.makeGateRequest(thresholdKL: bad)
            }
        }
    }

    @Test("computeGateOutcome fails closed on missing or non-finite KL and checks inclusive threshold")
    func computeGateOutcomeBoundaries() {
        let empty = LiveProSurgeryCore.computeGateOutcome(report: GateReport(checks: [], compare: nil), thresholdKL: 0.1)
        #expect(empty.status == .failed && empty.maxKL == nil && empty.summary == "no_compare_rows")

        let nanRow = CompareRow(
            prompt: "p", baselineText: "a", overlayText: "a",
            klDivergence: .nan, baselinePerplexity: 1, overlayPerplexity: 1
        )
        let nanOutcome = LiveProSurgeryCore.computeGateOutcome(report: CompareReport(rows: [nanRow]), thresholdKL: 1.0)
        #expect(nanOutcome.status == .failed && nanOutcome.maxKL == nil && nanOutcome.summary == "non_finite_kl")

        let negRow = CompareRow(
            prompt: "p", baselineText: "a", overlayText: "a",
            klDivergence: -0.001, baselinePerplexity: 1, overlayPerplexity: 1
        )
        let negOutcome = LiveProSurgeryCore.computeGateOutcome(report: CompareReport(rows: [negRow]), thresholdKL: 1.0)
        #expect(negOutcome.status == .failed && negOutcome.maxKL == nil && negOutcome.summary == "non_finite_kl")

        let exactRow = CompareRow(
            prompt: "p", baselineText: "a", overlayText: "a",
            klDivergence: 0.05, baselinePerplexity: 1, overlayPerplexity: 1
        )
        let atLimit = LiveProSurgeryCore.computeGateOutcome(report: CompareReport(rows: [exactRow]), thresholdKL: Double(Float(0.05)))
        let belowLimit = LiveProSurgeryCore.computeGateOutcome(report: CompareReport(rows: [exactRow]), thresholdKL: 0.04)
        #expect(atLimit.status == .passed && belowLimit.status == .failed)
    }

    @Test("baseWeightRevision and mapError preserve deterministic identities and error semantics")
    func baseWeightRevisionAndErrorMapping() {
        #expect(LiveProSurgeryCore.baseWeightRevision(displayModelID: "org/m", modelPath: "/m", modelEpoch: 1, loaded: false).isEmpty)
        let rev1 = LiveProSurgeryCore.baseWeightRevision(displayModelID: "org/m", modelPath: "/m", modelEpoch: 1, loaded: true)
        let rev2 = LiveProSurgeryCore.baseWeightRevision(displayModelID: "org/m", modelPath: "/m", modelEpoch: 2, loaded: true)
        #expect(!rev1.isEmpty && rev1 != rev2)
        #expect(LiveProSurgeryCore.mapError(.modelNotLoaded) == .invalidRequest("model_not_loaded"))
        #expect(LiveProSurgeryCore.mapError(.serverBusy(retryAfterSeconds: 1)) == .busy)
        #expect(LiveProSurgeryCore.mapError(.invalidRequestStructure(details: "bad")) == .invalidRequest("bad"))
        if case .backendFailed = LiveProSurgeryCore.mapError(.inferenceError("boom")) {
        } else {
            Issue.record("expected backendFailed for inferenceError")
        }
    }

    @Test("verifyPrecondition enforces loaded model, generation, modelID, revision, and overlay")
    func verifyPreconditionChecks() throws {
        let live = ProObservabilityEngineState(
            modelID: "org/a", modelLoaded: true, modelGeneration: 3,
            baseWeightRevision: "rev-a", currentOverlayID: 7, activeOverlays: []
        )
        let matching = SurgeryMutationPrecondition(
            modelID: "org/a", modelGeneration: 3, baseWeightRevision: "rev-a",
            ownerSessionID: "s1", planID: "p1", expectedOverlayID: 7
        )
        try LiveProSurgeryCore.verifyPrecondition(matching, live: live)

        let unloaded = ProObservabilityEngineState(
            modelID: "org/a", modelLoaded: false, modelGeneration: 3,
            baseWeightRevision: "rev-a", currentOverlayID: 7, activeOverlays: []
        )
        #expect(throws: ProSurgeryError.invalidRequest("model_not_loaded")) {
            try LiveProSurgeryCore.verifyPrecondition(matching, live: unloaded)
        }
        let wrongGen = SurgeryMutationPrecondition(
            modelID: "org/a", modelGeneration: 2, baseWeightRevision: "rev-a",
            ownerSessionID: "s1", planID: "p1", expectedOverlayID: 7
        )
        #expect(throws: ProSurgeryError.generationMismatch(expected: 2, actual: 3)) {
            try LiveProSurgeryCore.verifyPrecondition(wrongGen, live: live)
        }
        let wrongRev = SurgeryMutationPrecondition(
            modelID: "org/a", modelGeneration: 3, baseWeightRevision: "rev-b",
            ownerSessionID: "s1", planID: "p1", expectedOverlayID: 7
        )
        #expect(throws: ProSurgeryError.revisionMismatch(expected: "rev-b", actual: "rev-a")) {
            try LiveProSurgeryCore.verifyPrecondition(wrongRev, live: live)
        }
        let wrongOverlay = SurgeryMutationPrecondition(
            modelID: "org/a", modelGeneration: 3, baseWeightRevision: "rev-a",
            ownerSessionID: "s1", planID: "p1", expectedOverlayID: 8
        )
        #expect(throws: ProSurgeryError.overlayMismatch(expected: 8, actual: 7)) {
            try LiveProSurgeryCore.verifyPrecondition(wrongOverlay, live: live)
        }
    }
}

@Suite("LiveProSurgeryBackend direct dispatch and fail-closed guards (#1675, #1597)")
struct LiveProSurgeryBackendTests {
    private static func makeBackend(
        compareKL: Float = 0.01,
        researchTools: Bool = true
    ) async throws -> (BackendTestEngine, ModelOrchestratorActor<BackendTestEngine>, LiveProSurgeryBackend) {
        let engine = BackendTestEngine(compareKL: compareKL)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "/models/org/model-a")
        await orchestrator.setModelId("org/model-a")
        let backend = LiveProSurgeryBackend(orchestrator: orchestrator, researchTools: researchTools)
        return (engine, orchestrator, backend)
    }

    private static func makePlan(
        state: ProObservabilityEngineState,
        planID: String = "plan-1",
        sessionID: String = "sess-1"
    ) -> SurgeryPlanToken {
        let binding = SurgeryModelBinding(
            modelID: state.modelID,
            modelGeneration: state.modelGeneration,
            baseWeightRevision: state.baseWeightRevision,
            expectedCurrentOverlayID: state.currentOverlayID
        )
        return SurgeryPlanToken(
            planID: planID,
            sessionID: sessionID,
            binding: binding,
            canonicalOperationDigest: "digest-1",
            expiresAtMs: 99_999
        )
    }

    private static func makePrecondition(
        state: ProObservabilityEngineState,
        expectedOverlayID: UInt64?,
        planID: String = "plan-1",
        sessionID: String = "sess-1"
    ) -> SurgeryMutationPrecondition {
        SurgeryMutationPrecondition(
            modelID: state.modelID,
            modelGeneration: state.modelGeneration,
            baseWeightRevision: state.baseWeightRevision,
            ownerSessionID: sessionID,
            planID: planID,
            expectedOverlayID: expectedOverlayID
        )
    }

    @Test("Direct backend refuses mutations when researchTools is false")
    func directBackendRefusesMutationsWhenDisabled() async throws {
        let (engine, _, backend) = try await Self.makeBackend(researchTools: false)
        let state = try await backend.liveEngineState()
        let plan = Self.makePlan(state: state)
        let pre = Self.makePrecondition(state: state, expectedOverlayID: nil)
        let draft = SurgeryDraft(kind: .weightsDelta, target: "model.norm.weight", scale: 0.5)

        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "weights_delta")) {
            _ = try await backend.applyOverlay(plan: plan, draft: draft, precondition: pre)
        }
        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "gate_check")) {
            _ = try await backend.runGateCheck(precondition: pre, thresholdKL: 0.05)
        }
        await #expect(throws: ProSurgeryError.researchToolsDisabled(tool: "overlay_undo")) {
            _ = try await backend.undoOverlay(precondition: pre)
        }
        #expect(await engine.appliedDeltas.isEmpty)
        #expect(await engine.gatedRequests.isEmpty)
        #expect(await engine.undoneIDs.isEmpty)
    }

    @Test("Direct backend dispatches apply, gate, undo and prunes externally removed overlays")
    func directBackendLifecycleAndExternalPrune() async throws {
        let (engine, _, backend) = try await Self.makeBackend(compareKL: 0.02)
        let initial = try await backend.liveEngineState()
        let plan = Self.makePlan(state: initial)
        let applyPre = Self.makePrecondition(state: initial, expectedOverlayID: nil)
        let draft = SurgeryDraft(kind: .weightsDelta, target: "model.norm.weight", scale: 0.5, note: "n")

        let entry = try await backend.applyOverlay(plan: plan, draft: draft, precondition: applyPre)
        #expect(entry.target == "model.norm.weight" && entry.gate.status == .pending)

        let afterApply = try await backend.liveEngineState()
        #expect(afterApply.currentOverlayID == entry.id && afterApply.activeOverlays.count == 1)

        let overlayPre = Self.makePrecondition(state: afterApply, expectedOverlayID: entry.id)
        let outcome = try await backend.runGateCheck(precondition: overlayPre, thresholdKL: 0.05)
        #expect(outcome.status == .passed)
        let afterGate = try await backend.liveEngineState()
        #expect(afterGate.activeOverlays.first?.gate.status == .passed)

        let afterUndo = try await backend.undoOverlay(precondition: overlayPre)
        #expect(afterUndo.currentOverlayID == nil && afterUndo.activeOverlays.isEmpty)
        #expect(await engine.undoneIDs == [OverlayID(rawValue: Int(entry.id))])

        let plan2 = Self.makePlan(state: afterUndo, planID: "plan-2")
        let entry2 = try await backend.applyOverlay(plan: plan2, draft: draft, precondition: Self.makePrecondition(state: afterUndo, expectedOverlayID: nil, planID: "plan-2"))
        #expect(entry2.id != entry.id)
        await engine.removeAllOverlaysExternally()
        let afterExternalRemoval = try await backend.liveEngineState()
        #expect(afterExternalRemoval.currentOverlayID == nil && afterExternalRemoval.activeOverlays.isEmpty)
    }

    @Test("Direct backend rejects nil overlay IDs on gate and undo and escalates negative overlay ID")
    func directBackendEdgeRejections() async throws {
        let (engine, _, backend) = try await Self.makeBackend()
        let state = try await backend.liveEngineState()
        let nilPre = Self.makePrecondition(state: state, expectedOverlayID: nil)

        await #expect(throws: ProSurgeryError.overlayMismatch(expected: nil, actual: nil)) {
            _ = try await backend.runGateCheck(precondition: nilPre, thresholdKL: 0.05)
        }
        await #expect(throws: ProSurgeryError.staleUndo(expected: nil, requested: 0)) {
            _ = try await backend.undoOverlay(precondition: nilPre)
        }

        await engine.setNextRawID(-5)
        let plan = Self.makePlan(state: state, planID: "plan-neg")
        let draft = SurgeryDraft(kind: .weightsDelta, target: "model.norm.weight", scale: 0.5)
        await #expect(throws: ProSurgeryError.uncertainReconcileRequired(planID: "plan-neg")) {
            _ = try await backend.applyOverlay(plan: plan, draft: draft, precondition: nilPre)
        }
    }
}

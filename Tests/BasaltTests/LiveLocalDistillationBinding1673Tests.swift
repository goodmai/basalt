@testable import BasaltCLI
import BasaltCore
import Foundation
import Testing

private struct Bind1673Dirs {
    let root: URL
    let corpora: URL
    let staging: URL

    init() throws {
        let base = FileManager.default.temporaryDirectory.appending(component: "distill-bind-1673-\(UUID().uuidString)")
        let corpora = base.appending(component: "corpora")
        let staging = base.appending(component: "staging")
        for dir in [corpora, staging] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        self.root = base
        self.corpora = corpora
        self.staging = staging
    }

    func cleanup() {
        try? FileManager.default.removeItem(at: root)
    }

    func writeCorpus(name: String, content: String) throws -> String {
        let data = Data(content.utf8)
        try data.write(to: corpora.appending(component: name))
        return CanonicalManifestDigest.sha256Hex(of: data)
    }

    func runLeaves() -> [String] {
        let dir = staging.appending(component: "local-exec")
        return (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
    }
}

private actor Bind1673FakeEngine: InferenceEngine, ModelLab {
    private var loaded = false
    private(set) var callCount = 0
    private var onTrainHook: (@Sendable () async -> Void)?

    func setOnTrainHook(_ hook: (@Sendable () async -> Void)?) {
        onTrainHook = hook
    }

    var isLoaded: Bool { loaded }
    var activeAdapter: String? { nil }
    func useAdapter(_ name: String?) async throws(BasaltError) {}
    func load(modelPath: String) async throws(BasaltError) { loaded = true }
    func unload() async { loaded = false }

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

    func anatomy() async throws(BasaltError) -> ModelAnatomy { throw .invalidRequestStructure(details: "unused") }
    func tensors(matching filter: String?) async throws(BasaltError) -> [TensorInfo] { [] }
    func tensor(_ request: TensorRequest) async throws(BasaltError) -> TensorReport { throw .invalidRequestStructure(details: "unused") }
    func promptCacheReport(namespace: String?) async -> PromptCacheReport { PromptCacheReport(budget: 0, bytes: 0, evictions: 0, namespaces: []) }
    func trace(_ request: TraceRequest) async throws(BasaltError) -> TraceReport { TraceReport(tokens: [], position: 0, layers: [], final: []) }
    func intervene(_ intervention: Intervention) async throws(BasaltError) -> OverlayInfo { throw .invalidRequestStructure(details: "unused") }
    func applyDelta(_ delta: WeightDelta) async throws(BasaltError) -> OverlayInfo { throw .invalidRequestStructure(details: "unused") }
    func overlays() async -> [OverlayInfo] { [] }
    func undo(_ overlay: OverlayID) async throws(BasaltError) { throw .invalidRequestStructure(details: "unused") }
    func compare(_ request: CompareRequest) async throws(BasaltError) -> CompareReport { CompareReport(rows: []) }

    func trainCorpus(_ request: CorpusTrainRequest, lease: StepLease?) async throws(BasaltError) -> CorpusTrainReport {
        callCount += 1
        if let onTrainHook {
            await onTrainHook()
        }
        guard let output = request.output else { throw .inferenceError("missing_output") }
        let header = Data("{\"lora_a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}".utf8)
        var length = UInt64(header.count).littleEndian
        var payload = Data(bytes: &length, count: 8)
        payload.append(header)
        payload.append(contentsOf: [0, 0, 128, 63])
        do {
            let dir = URL(fileURLWithPath: output)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try payload.write(to: dir.appending(component: "adapters.safetensors"))
        } catch {
            throw .inferenceError("write_failed")
        }
        var report = CorpusTrainReport()
        report.keptRows = 2
        report.heldOutRows = 1
        report.losses = [0.5, 0.3]
        report.adapterDirectory = output
        return report
    }
}

private actor SwappingOrchestratorWrapper: ModelOrchestrating {
    private let inner: any ModelOrchestrating
    private let onBeforeAdmission: (@Sendable () async -> Void)?
    private var didSwap = false

    let currentModelId: String
    let modelPath: String
    let modelEpoch: Int
    let modelInfo: String
    let readsDocuments = false

    init(
        inner: any ModelOrchestrating,
        initialBinding: ModelBindingSnapshot,
        onBeforeAdmission: (@Sendable () async -> Void)?
    ) {
        self.inner = inner
        self.currentModelId = initialBinding.modelId
        self.modelPath = initialBinding.modelId
        self.modelEpoch = initialBinding.epoch
        self.modelInfo = initialBinding.modelId
        self.onBeforeAdmission = onBeforeAdmission
    }

    nonisolated var gate: GenerationGate { inner.gate }
    nonisolated var sessionLog: SessionLogWriter? { inner.sessionLog }
    nonisolated var telemetry: TelemetryTracker { inner.telemetry }
    var isLoaded: Bool { get async { await inner.isLoaded } }
    var adapterNames: [String] { get async { await inner.adapterNames } }
    var dkeOverlayNames: [String] { get async { await inner.dkeOverlayNames } }
    var transcribesAudio: Bool { get async { await inner.transcribesAudio } }

    func activeModelBinding() -> ModelBindingSnapshot {
        ModelBindingSnapshot(modelId: currentModelId, epoch: modelEpoch)
    }

    func preemptibly<T: Sendable>(
        _ body: @Sendable (any ModelLab, StepLease) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T {
        try await inner.preemptibly(body)
    }

    func preemptibly<T: Sendable>(
        expectedBinding: ModelBindingSnapshot?,
        _ body: @Sendable (any ModelLab, StepLease) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T {
        if !didSwap, let onBeforeAdmission {
            didSwap = true
            await onBeforeAdmission()
        }
        return try await inner.preemptibly(expectedBinding: expectedBinding, body)
    }

    func configureCloudFallback(_ fallback: (any CloudFallback)?, arbiter: HybridArbiter, freeMemory: @escaping @Sendable () -> Int64) {}
    func setFreeMemoryProbe(_ probe: @escaping @Sendable () -> Int64) {}
    func setModelId(_ id: String) {}
    func setAdaptiveThinkingBudget(_ enabled: Bool) {}
    func setDocumentTranscriber(_ transcriber: (any DocumentTranscriber)?, imageFallback: Bool) {}
    func setSpeechFallback(_ fallback: (any AudioTranscriber)?) {}
    func loadModel(path: String) async throws(BasaltError) { try await inner.loadModel(path: path) }
    func unloadModel() async { await inner.unloadModel() }
    func switchModel(to modelId: String) async throws(BasaltError) { try await inner.switchModel(to: modelId) }
    func loadAdapters(_ directories: [String: URL]) async throws(BasaltError) { try await inner.loadAdapters(directories) }
    func loadDKEOverlays(calibrationURL: URL, overlays: [(name: String, url: URL)]) async throws(BasaltError) { try await inner.loadDKEOverlays(calibrationURL: calibrationURL, overlays: overlays) }
    func shutdown(deadline: Duration) async { await inner.shutdown(deadline: deadline) }
    func healthSnapshot(modelId: String?) async -> HealthResponse { await inner.healthSnapshot(modelId: modelId) }
    func telemetrySnapshot() async -> ServerTelemetrySnapshot { await inner.telemetrySnapshot() }
    func cachedModels() -> [CachedModelInfo] { [] }
    func admissionRefusal(for request: GenerationRequest) async -> BasaltError? { await inner.admissionRefusal(for: request) }
    func effectiveMaxTokens(for request: GenerationRequest) async -> Int { await inner.effectiveMaxTokens(for: request) }
    func coordinateMemory(with coordinator: MemoryCoordinator) async { await inner.coordinateMemory(with: coordinator) }
    func coordinateThermal(with source: @escaping @Sendable () -> ThermalLevel) async { await inner.coordinateThermal(with: source) }
    func generate(request: GenerationRequest, modelId: String?) async throws(BasaltError) -> GenerationResponse { try await inner.generate(request: request, modelId: modelId) }
    func generateStream(request: GenerationRequest, modelId: String?) async throws(BasaltError) -> AsyncStream<StreamChunk> { try await inner.generateStream(request: request, modelId: modelId) }
    @concurrent nonisolated func transcribingImages(in request: GenerationRequest, modelId: String?) async throws(BasaltError) -> (request: GenerationRequest, images: Int) { try await inner.transcribingImages(in: request, modelId: modelId) }
    @concurrent nonisolated func ocr(_ request: OCRRequest) async throws(BasaltError) -> OCRResult { try await inner.ocr(request) }
    func transcribe(_ request: TranscriptionRequest) async throws(BasaltError) -> Transcription { try await inner.transcribe(request) }
    func research<T: Sendable>(_ body: @Sendable (any ModelResearch) async throws(BasaltError) -> T) async throws(BasaltError) -> T { try await inner.research(body) }
    func exclusively<T: Sendable>(unloadingModel unloads: Bool, _ body: @escaping @Sendable () async throws(BasaltError) -> T) async throws(BasaltError) -> (value: T, swap: Duration) { try await inner.exclusively(unloadingModel: unloads, body) }
}

private func makeBindLaunch(corpusSHA: String, requestID: String) throws -> (DistillationLaunchRequest, DistillationValidationPreview) {
    let hex = { (label: String) in CanonicalManifestDigest.sha256Hex(of: Data(label.utf8)) }
    let spec = DistillationRunSpec(
        models: DistillationModelBinding(
            teacherID: "org/student", teacherRevision: "rev-1",
            studentID: "org/student", studentRevision: "rev-1",
            tokenizerCompatibilityDigest: hex("tok")
        ),
        schedule: DistillationSchedule(steps: 2, batchSize: 2, learningRate: 1e-4),
        corpus: DistillationCorpusBinding(
            corpusMixID: "bind-mix", corpusMixManifestSHA256: hex("mix"),
            selectedRowsFingerprintSHA256: hex("rows"), localCorpusContentSHA256: corpusSHA
        ),
        resourceEnvelope: DistillationResourceEnvelope(
            estimatedVRAMGiB: 8, estimatedTransferBytes: 0, estimatedDurationSeconds: 30, accelerator: "m4-pro"
        ),
        handoff: DistillationHandoffBinding(
            connectorID: "local-studio", connectorKind: .local,
            transferManifestDigest: hex("xfer"), destinationEndpoint: "local"
        )
    )
    let preview = try DistillationValidationPreview.make(spec: spec)
    let req = DistillationLaunchRequest(
        requestID: requestID, spec: preview.spec,
        launchConfirmDigest: preview.launchConfirmDigest, confirmLaunch: true
    )
    return (req, preview)
}

@Suite("LiveLocalDistillationExecutor #1673 atomic model binding")
struct LiveLocalDistillationBinding1673Tests {
    @Test("Model swap A to B between pre-check and admission aborts without training B or leaving artifacts")
    func rejectsModelSwapBeforeAdmission() async throws {
        let dirs = try Bind1673Dirs()
        defer { dirs.cleanup() }
        let sha = try dirs.writeCorpus(name: "bind-mix.jsonl", content: "{\"text\":\"a\"}\n{\"text\":\"b\"}\n")
        let engine = Bind1673FakeEngine()
        let inner = ModelOrchestratorActor(engine: engine)
        try await inner.loadModel(path: "org/student")
        await inner.setModelId("org/student")
        let wrapper = SwappingOrchestratorWrapper(inner: inner, initialBinding: await inner.activeModelBinding()) {
            try? await inner.loadModel(path: "org/other")
            await inner.setModelId("org/other")
        }
        let executor = LiveLocalDistillationExecutor.make(orchestrator: wrapper, corporaRoot: dirs.corpora, stagingRoot: dirs.staging)
        let (req, preview) = try makeBindLaunch(corpusSHA: sha, requestID: "req-bind-swap-ab")
        await #expect(throws: DistillationRunError.conflict("loaded_student_model_changed")) {
            _ = try await executor(req, preview) { _ in }
        }
        #expect(await engine.callCount == 0)
        #expect(dirs.runLeaves().isEmpty)
    }

    @Test("Same-ID reload bumping modelEpoch before admission rejects training and cleans staging")
    func rejectsSameIDReloadBeforeAdmission() async throws {
        let dirs = try Bind1673Dirs()
        defer { dirs.cleanup() }
        let sha = try dirs.writeCorpus(name: "bind-mix.jsonl", content: "{\"text\":\"a\"}\n{\"text\":\"b\"}\n")
        let engine = Bind1673FakeEngine()
        let inner = ModelOrchestratorActor(engine: engine)
        try await inner.loadModel(path: "org/student")
        await inner.setModelId("org/student")
        let wrapper = SwappingOrchestratorWrapper(inner: inner, initialBinding: await inner.activeModelBinding()) {
            try? await inner.loadModel(path: "org/student")
            await inner.setModelId("org/student")
        }
        let executor = LiveLocalDistillationExecutor.make(orchestrator: wrapper, corporaRoot: dirs.corpora, stagingRoot: dirs.staging)
        let (req, preview) = try makeBindLaunch(corpusSHA: sha, requestID: "req-bind-reload-pre")
        await #expect(throws: DistillationRunError.conflict("loaded_student_model_changed")) {
            _ = try await executor(req, preview) { _ in }
        }
        #expect(await engine.callCount == 0)
        #expect(dirs.runLeaves().isEmpty)
    }

    @Test("Same-ID reload mid-run before publication aborts commit and deletes staged run directory")
    func rejectsSameIDReloadBeforePublication() async throws {
        let dirs = try Bind1673Dirs()
        defer { dirs.cleanup() }
        let sha = try dirs.writeCorpus(name: "bind-mix.jsonl", content: "{\"text\":\"a\"}\n{\"text\":\"b\"}\n")
        let engine = Bind1673FakeEngine()
        let inner = ModelOrchestratorActor(engine: engine)
        try await inner.loadModel(path: "org/student")
        await inner.setModelId("org/student")
        await engine.setOnTrainHook {
            try? await inner.loadModel(path: "org/student")
            await inner.setModelId("org/student")
        }
        let executor = LiveLocalDistillationExecutor.make(orchestrator: inner, corporaRoot: dirs.corpora, stagingRoot: dirs.staging)
        let (req, preview) = try makeBindLaunch(corpusSHA: sha, requestID: "req-bind-reload-mid")
        await #expect(throws: DistillationRunError.conflict("loaded_student_model_changed")) {
            _ = try await executor(req, preview) { _ in }
        }
        #expect(await engine.callCount == 1)
        #expect(dirs.runLeaves().isEmpty)
    }
}

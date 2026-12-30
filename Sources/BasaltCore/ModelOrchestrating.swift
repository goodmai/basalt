import Foundation

public struct OrchestratorKVOptions: Sendable {
    let precision: KVPrecision?
    let adaptive: Bool
    let zones: KVZones?

    public init(precision: KVPrecision? = nil, adaptive: Bool = false, zones: KVZones? = nil) {
        self.precision = precision
        self.adaptive = adaptive
        self.zones = zones
    }
}

public struct ModelBindingSnapshot: Sendable, Equatable {
    public let modelId: String
    public let epoch: Int

    public init(modelId: String, epoch: Int) {
        self.modelId = modelId
        self.epoch = epoch
    }
}

public protocol ModelOrchestrating: Actor {
    nonisolated var gate: GenerationGate { get }
    nonisolated var sessionLog: SessionLogWriter? { get }
    nonisolated var telemetry: TelemetryTracker { get }
    var currentModelId: String { get }
    var modelPath: String { get }
    var modelEpoch: Int { get }
    var modelInfo: String { get }
    var isLoaded: Bool { get async }
    var adapterNames: [String] { get async }
    var dkeOverlayNames: [String] { get async }
    var ropeStatus: ModelRoPEStatus { get async }
    var controlTokenCatalog: ResolvedControlTokenCatalog { get async }
    var transcribesAudio: Bool { get async }
    var readsDocuments: Bool { get }

    func configureCloudFallback(
        _ fallback: (any CloudFallback)?, arbiter: HybridArbiter, freeMemory: @escaping @Sendable () -> Int64)
    func setFreeMemoryProbe(_ probe: @escaping @Sendable () -> Int64)
    func setModelId(_ id: String)
    func setAdaptiveThinkingBudget(_ enabled: Bool)
    func setReasoningMonitorPolicy(_ policy: ReasoningMonitorPolicy)
    func setDocumentTranscriber(_ transcriber: (any DocumentTranscriber)?, imageFallback: Bool)
    func setSpeechFallback(_ fallback: (any AudioTranscriber)?)
    func loadModel(path: String) async throws(BasaltError)
    func loadModel(path: String, deferProbe: Bool) async throws(BasaltError)
    func probeModel(adapterName: String?) async throws(BasaltError)
    func unloadModel() async
    func switchModel(to modelId: String) async throws(BasaltError)
    func loadAdapters(_ directories: [String: URL]) async throws(BasaltError)
    func loadDKEOverlays(calibrationURL: URL, overlays: [(name: String, url: URL)]) async throws(BasaltError)
    func shutdown(deadline: Duration) async
    func healthSnapshot(modelId: String?) async -> HealthResponse
    func telemetrySnapshot() async -> ServerTelemetrySnapshot
    func cachedModels() -> [CachedModelInfo]
    func admissionRefusal(for request: GenerationRequest) async -> BasaltError?
    func effectiveMaxTokens(for request: GenerationRequest) async -> Int
    func coordinateMemory(with coordinator: MemoryCoordinator) async
    func coordinateThermal(with source: @escaping @Sendable () -> ThermalLevel) async
    func generate(request: GenerationRequest, modelId: String?) async throws(BasaltError) -> GenerationResponse
    func generateStream(request: GenerationRequest, modelId: String?) async throws(BasaltError) -> AsyncStream<StreamChunk>
    @concurrent nonisolated func transcribingImages(
        in request: GenerationRequest, modelId: String?
    ) async throws(BasaltError) -> (request: GenerationRequest, images: Int)
    @concurrent nonisolated func ocr(_ request: OCRRequest) async throws(BasaltError) -> OCRResult
    func transcribe(_ request: TranscriptionRequest) async throws(BasaltError) -> Transcription
    var supportsResearchTools: Bool { get async }
    func research<T: Sendable>(
        _ body: @Sendable (any ModelResearch) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T
    func researchIfIdle<T: Sendable>(
        _ body: @Sendable (any ModelResearch) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T
    func activeModelBinding() -> ModelBindingSnapshot
    func preemptibly<T: Sendable>(
        _ body: @Sendable (any ModelLab, StepLease) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T
    func preemptibly<T: Sendable>(
        expectedBinding: ModelBindingSnapshot?,
        _ body: @Sendable (any ModelLab, StepLease) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T
    func exclusively<T: Sendable>(
        unloadingModel unloads: Bool, _ body: @escaping @Sendable () async throws(BasaltError) -> T
    ) async throws(BasaltError) -> (value: T, swap: Duration)
    func sharedImagePromptEmbedding(_ prompt: String, dimension: Int) async throws -> [Float]?
    func sleepModel() async throws(BasaltError) -> ModelSleepStatus
    func wakeModel() async throws(BasaltError) -> ModelSleepStatus
    func applyMemoryCap(bytes: Int64?, candidates: [CacheYieldCandidate]) async throws(BasaltError) -> MemoryCapStatus
    func memoryCapStatus() async -> MemoryCapStatus
    func setElasticVRAM(reserveMiB: Int?, device: Int?) async throws(BasaltError) -> ElasticVRAMStatus
    func beginVisionElasticBorrow(borrowMiB: Int?, nowNanos: UInt64) async throws(BasaltError) -> ElasticVRAMStatus
    func tickVisionElasticIdle(nowNanos: UInt64) async throws(BasaltError) -> ElasticVRAMStatus?
}

extension ModelOrchestrating {
    public var supportsResearchTools: Bool { false }
    public var modelEpoch: Int { 0 }

    public func loadModel(path: String, deferProbe: Bool) async throws(BasaltError) {
        _ = deferProbe
        try await loadModel(path: path)
    }

    public func probeModel(adapterName: String?) async throws(BasaltError) {
        _ = adapterName
    }

    public func activeModelBinding() -> ModelBindingSnapshot {
        ModelBindingSnapshot(modelId: currentModelId, epoch: modelEpoch)
    }

    public func preemptibly<T: Sendable>(
        expectedBinding: ModelBindingSnapshot?,
        _ body: @Sendable (any ModelLab, StepLease) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T {
        if let expectedBinding {
            let current = activeModelBinding()
            if current != expectedBinding {
                throw .modelSwitching(from: expectedBinding.modelId, to: current.modelId)
            }
        }
        return try await preemptibly(body)
    }

    public var ropeStatus: ModelRoPEStatus {
        get async { .empty }
    }

    public var controlTokenCatalog: ResolvedControlTokenCatalog {
        get async { .empty }
    }

    public func sharedImagePromptEmbedding(_ prompt: String, dimension: Int) async throws -> [Float]? {
        nil
    }

    public func sleepModel() async throws(BasaltError) -> ModelSleepStatus {
        ModelSleepStatus(status: "sleeping", sleeping: true, modelId: nil, releasedBytes: 0)
    }

    public func wakeModel() async throws(BasaltError) -> ModelSleepStatus {
        ModelSleepStatus(status: "awake", sleeping: false, modelId: currentModelId.isEmpty ? nil : currentModelId, releasedBytes: 0)
    }

    public func applyMemoryCap(bytes: Int64?, candidates: [CacheYieldCandidate]) async throws(BasaltError) -> MemoryCapStatus {
        let plan = bytes.map { MemoryYieldRanker.planToCap(candidates: candidates, currentBytes: 0, capBytes: $0) }
        return MemoryCapStatus(
            capBytes: bytes,
            isSleeping: false,
            sleepingModelId: nil,
            activeModelId: currentModelId.isEmpty ? nil : currentModelId,
            reclaimedBytes: plan?.reclaimedBytes ?? 0,
            yieldPlan: plan
        )
    }

    public func memoryCapStatus() async -> MemoryCapStatus {
        MemoryCapStatus(
            capBytes: nil,
            isSleeping: false,
            sleepingModelId: nil,
            activeModelId: currentModelId.isEmpty ? nil : currentModelId,
            reclaimedBytes: 0,
            yieldPlan: nil
        )
    }

    public func setElasticVRAM(reserveMiB: Int?, device: Int?) async throws(BasaltError) -> ElasticVRAMStatus {
        try ElasticVRAMConfig.validate(reserveMiB: reserveMiB, device: device)
        return ElasticVRAMStatus(
            status: "not loaded",
            reserveMiB: reserveMiB,
            note: "applied when the model loads"
        )
    }

    public func beginVisionElasticBorrow(borrowMiB: Int?, nowNanos: UInt64) async throws(BasaltError) -> ElasticVRAMStatus {
        _ = nowNanos
        return try await setElasticVRAM(reserveMiB: borrowMiB ?? ElasticVRAMConfig.defaultVisionBorrowMiB, device: nil)
    }

    public func tickVisionElasticIdle(nowNanos: UInt64) async throws(BasaltError) -> ElasticVRAMStatus? {
        _ = nowNanos
        return nil
    }

    public func researchIfIdle<T: Sendable>(
        _ body: @Sendable (any ModelResearch) async throws(BasaltError) -> T
    ) async throws(BasaltError) -> T {
        try await research(body)
    }
    public func setCloudFallback(
        _ fallback: (any CloudFallback)?, arbiter: HybridArbiter = HybridArbiter(),
        freeMemory: @escaping @Sendable () -> Int64 = { SystemProfiler.availableSystemMemory() }
    ) {
        configureCloudFallback(fallback, arbiter: arbiter, freeMemory: freeMemory)
    }

    public func setDocumentTranscriber(_ transcriber: (any DocumentTranscriber)?) {
        setDocumentTranscriber(transcriber, imageFallback: false)
    }

    public func setReasoningMonitorPolicy(_ policy: ReasoningMonitorPolicy) {}

    public func shutdown() async {
        await shutdown(deadline: .seconds(5))
    }

    public func coordinateThermal() async {
        await coordinateThermal(with: ThermalLevel.current)
    }

    public func generate(request: GenerationRequest) async throws(BasaltError) -> GenerationResponse {
        try await generate(request: request, modelId: nil)
    }

    public func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        try await generateStream(request: request, modelId: nil)
    }

    @concurrent
    public nonisolated func transcribingImages(
        in request: GenerationRequest
    ) async throws(BasaltError) -> (request: GenerationRequest, images: Int) {
        try await transcribingImages(in: request, modelId: nil)
    }
}

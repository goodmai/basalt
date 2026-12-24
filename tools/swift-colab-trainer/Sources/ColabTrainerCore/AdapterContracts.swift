import Foundation

public struct StepMetrics: Sendable, Codable, Equatable {
    public let step: Int
    public let loss: Double
    public let gradNorm: Double
    public let learningRate: Double
    public let tokensPerSecond: Double
    public let stepDurationMs: Double
    public let isFinite: Bool

    public init(
        step: Int,
        loss: Double,
        gradNorm: Double,
        learningRate: Double,
        tokensPerSecond: Double,
        stepDurationMs: Double
    ) {
        self.step = step
        self.loss = loss
        self.gradNorm = gradNorm
        self.learningRate = learningRate
        self.tokensPerSecond = tokensPerSecond
        self.stepDurationMs = stepDurationMs
        self.isFinite = loss.isFinite && gradNorm.isFinite && learningRate.isFinite
    }
}

public struct GPUResourceMetrics: Sendable, Codable, Equatable {
    public let name: String?
    public let utilPercent: Double?
    public let memUsedMB: Double?
    public let memTotalMB: Double?
    public let tempC: Double?

    public init(
        name: String? = nil,
        utilPercent: Double? = nil,
        memUsedMB: Double? = nil,
        memTotalMB: Double? = nil,
        tempC: Double? = nil
    ) {
        self.name = name
        self.utilPercent = utilPercent
        self.memUsedMB = memUsedMB
        self.memTotalMB = memTotalMB
        self.tempC = tempC
    }
}

public struct ResourceSnapshot: Sendable, Codable, Equatable {
    public let gpu: GPUResourceMetrics
    public let freeDiskGB: Double?
    public let rssMB: Double?

    public var gpuName: String? { gpu.name }
    public var gpuUtilPercent: Double? { gpu.utilPercent }
    public var gpuMemUsedMB: Double? { gpu.memUsedMB }
    public var gpuMemTotalMB: Double? { gpu.memTotalMB }
    public var gpuTempC: Double? { gpu.tempC }

    private enum CodingKeys: String, CodingKey {
        case gpuName, gpuUtilPercent, gpuMemUsedMB, gpuMemTotalMB, gpuTempC, freeDiskGB, rssMB
    }

    public init(gpu: GPUResourceMetrics = GPUResourceMetrics(), freeDiskGB: Double? = nil, rssMB: Double? = nil) {
        self.gpu = gpu
        self.freeDiskGB = freeDiskGB
        self.rssMB = rssMB
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let gpu = GPUResourceMetrics(
            name: try c.decodeIfPresent(String.self, forKey: .gpuName),
            utilPercent: try c.decodeIfPresent(Double.self, forKey: .gpuUtilPercent),
            memUsedMB: try c.decodeIfPresent(Double.self, forKey: .gpuMemUsedMB),
            memTotalMB: try c.decodeIfPresent(Double.self, forKey: .gpuMemTotalMB),
            tempC: try c.decodeIfPresent(Double.self, forKey: .gpuTempC)
        )
        self.init(
            gpu: gpu,
            freeDiskGB: try c.decodeIfPresent(Double.self, forKey: .freeDiskGB),
            rssMB: try c.decodeIfPresent(Double.self, forKey: .rssMB)
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(gpu.name, forKey: .gpuName)
        try c.encodeIfPresent(gpu.utilPercent, forKey: .gpuUtilPercent)
        try c.encodeIfPresent(gpu.memUsedMB, forKey: .gpuMemUsedMB)
        try c.encodeIfPresent(gpu.memTotalMB, forKey: .gpuMemTotalMB)
        try c.encodeIfPresent(gpu.tempC, forKey: .gpuTempC)
        try c.encodeIfPresent(freeDiskGB, forKey: .freeDiskGB)
        try c.encodeIfPresent(rssMB, forKey: .rssMB)
    }
}

public struct TelemetryIdentity: Sendable, Codable, Equatable, Hashable {
    public let runID: String
    public let generationID: String
    public let epoch: UInt64
    public let seq: UInt64

    public init(runID: String, generationID: String, epoch: UInt64, seq: UInt64) {
        self.runID = runID
        self.generationID = generationID
        self.epoch = epoch
        self.seq = seq
    }
}

public struct TelemetryPayload: Sendable, Codable, Equatable {
    public let kind: String
    public let metrics: StepMetrics?
    public let resources: ResourceSnapshot?
    public let message: String?

    public init(kind: String, metrics: StepMetrics? = nil, resources: ResourceSnapshot? = nil, message: String? = nil) {
        self.kind = kind
        self.metrics = metrics
        self.resources = resources
        self.message = message
    }
}

public struct TelemetryEnvelope: Sendable, Codable, Equatable {
    public let identity: TelemetryIdentity
    public let mode: TrainerMode
    public let timestampUnix: Double
    public let payload: TelemetryPayload

    public var runID: String { identity.runID }
    public var generationID: String { identity.generationID }
    public var epoch: UInt64 { identity.epoch }
    public var seq: UInt64 { identity.seq }
    public var kind: String { payload.kind }
    public var metrics: StepMetrics? { payload.metrics }
    public var resources: ResourceSnapshot? { payload.resources }
    public var message: String? { payload.message }

    private enum CodingKeys: String, CodingKey {
        case runID, generationID, epoch, seq, mode, timestampUnix, kind, metrics, resources, message
    }

    public init(identity: TelemetryIdentity, mode: TrainerMode, timestampUnix: Double, payload: TelemetryPayload) {
        self.identity = identity
        self.mode = mode
        self.timestampUnix = timestampUnix
        self.payload = payload
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let identity = TelemetryIdentity(
            runID: try c.decode(String.self, forKey: .runID),
            generationID: try c.decode(String.self, forKey: .generationID),
            epoch: try c.decode(UInt64.self, forKey: .epoch),
            seq: try c.decode(UInt64.self, forKey: .seq)
        )
        let payload = TelemetryPayload(
            kind: try c.decode(String.self, forKey: .kind),
            metrics: try c.decodeIfPresent(StepMetrics.self, forKey: .metrics),
            resources: try c.decodeIfPresent(ResourceSnapshot.self, forKey: .resources),
            message: try c.decodeIfPresent(String.self, forKey: .message)
        )
        self.init(
            identity: identity,
            mode: try c.decode(TrainerMode.self, forKey: .mode),
            timestampUnix: try c.decode(Double.self, forKey: .timestampUnix),
            payload: payload
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(identity.runID, forKey: .runID)
        try c.encode(identity.generationID, forKey: .generationID)
        try c.encode(identity.epoch, forKey: .epoch)
        try c.encode(identity.seq, forKey: .seq)
        try c.encode(mode, forKey: .mode)
        try c.encode(timestampUnix, forKey: .timestampUnix)
        try c.encode(payload.kind, forKey: .kind)
        try c.encodeIfPresent(payload.metrics, forKey: .metrics)
        try c.encodeIfPresent(payload.resources, forKey: .resources)
        try c.encodeIfPresent(payload.message, forKey: .message)
    }
}

public struct CheckpointProgress: Sendable, Codable, Equatable {
    public let step: Int
    public let epoch: UInt64
    public let loss: Double
    public let learningRate: Double
    public let lastTelemetrySeq: UInt64
    public let bestLoss: Double?

    public init(step: Int, epoch: UInt64, loss: Double, learningRate: Double, lastTelemetrySeq: UInt64 = 0, bestLoss: Double? = nil) {
        self.step = step
        self.epoch = epoch
        self.loss = loss
        self.learningRate = learningRate
        self.lastTelemetrySeq = lastTelemetrySeq
        self.bestLoss = bestLoss
    }
}

public struct CheckpointDigest: Sendable, Codable, Equatable {
    public let sha256Hex: String
    public let filename: String
    public let isChampion: Bool
    public let payloadBytes: Int

    public init(sha256Hex: String, filename: String, isChampion: Bool, payloadBytes: Int) {
        self.sha256Hex = sha256Hex
        self.filename = filename
        self.isChampion = isChampion
        self.payloadBytes = payloadBytes
    }
}

public struct CheckpointRecord: Sendable, Codable, Equatable {
    public let runID: String
    public let generationID: String
    public let progress: CheckpointProgress
    public let digest: CheckpointDigest

    public init(runID: String, generationID: String, progress: CheckpointProgress, digest: CheckpointDigest) {
        self.runID = runID
        self.generationID = generationID
        self.progress = progress
        self.digest = digest
    }
}

public struct RunMetricsSummary: Sendable, Codable, Equatable {
    public let completedSteps: Int
    public let lastLoss: Double?
    public let bestLoss: Double?
    public let meanTokensPerSecond: Double
    public let syntheticMetrics: Bool

    public init(
        completedSteps: Int,
        lastLoss: Double?,
        bestLoss: Double?,
        meanTokensPerSecond: Double,
        syntheticMetrics: Bool
    ) {
        self.completedSteps = completedSteps
        self.lastLoss = lastLoss
        self.bestLoss = bestLoss
        self.meanTokensPerSecond = meanTokensPerSecond
        self.syntheticMetrics = syntheticMetrics
    }
}

public struct RunFaultSummary: Sendable, Codable, Equatable {
    public let rollbacks: Int
    public let checkpointsSaved: Int
    public let telemetryEmitted: Int

    public init(rollbacks: Int, checkpointsSaved: Int, telemetryEmitted: Int) {
        self.rollbacks = rollbacks
        self.checkpointsSaved = checkpointsSaved
        self.telemetryEmitted = telemetryEmitted
    }
}

public struct RunSummary: Sendable, Codable, Equatable {
    public let runID: String
    public let mode: TrainerMode
    public let finalEpoch: UInt64
    public let status: String
    public let metrics: RunMetricsSummary
    public let faults: RunFaultSummary

    public init(
        runID: String,
        mode: TrainerMode,
        finalEpoch: UInt64,
        status: String,
        metrics: RunMetricsSummary,
        faults: RunFaultSummary
    ) {
        self.runID = runID
        self.mode = mode
        self.finalEpoch = finalEpoch
        self.status = status
        self.metrics = metrics
        self.faults = faults
    }
}

public struct BenchmarkReport: Sendable, Codable, Equatable {
    public let runID: String
    public let adapterName: String
    public let iterations: Int
    public let meanStepMs: Double
    public let p95StepMs: Double
    public let tokensPerSecond: Double

    public init(
        runID: String,
        adapterName: String,
        iterations: Int,
        meanStepMs: Double,
        p95StepMs: Double,
        tokensPerSecond: Double
    ) {
        self.runID = runID
        self.adapterName = adapterName
        self.iterations = iterations
        self.meanStepMs = meanStepMs
        self.p95StepMs = p95StepMs
        self.tokensPerSecond = tokensPerSecond
    }
}

public protocol ComputeBackendAdapter: Sendable {
    var name: String { get }
    var isSyntheticReference: Bool { get }
    func prepare(config: TrainerConfig, timeoutSeconds: Double) async throws
    func trainStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics
    func finetuneStep(step: Int, learningRate: Double, config: TrainerConfig, timeoutSeconds: Double) async throws -> StepMetrics
    func exportState(step: Int, loss: Double, learningRate: Double) async throws -> Data
    func restoreState(_ data: Data, expected: CheckpointProgress?, timeoutSeconds: Double) async throws
}

public protocol CheckpointStoreAdapter: Sendable {
    var name: String { get }
    func save(runID: String, generationID: String, progress: CheckpointProgress, payload: Data) async throws -> CheckpointRecord
    func loadLatest(runID: String) async throws -> (record: CheckpointRecord, payload: Data)?
}

public protocol TelemetryCollectorAdapter: Sendable {
    var name: String { get }
    func sample(directory: String) async -> ResourceSnapshot
}

public protocol HostTelemetrySinkAdapter: Sendable {
    var name: String { get }
    func emit(_ envelope: TelemetryEnvelope) async throws
    func flush(timeoutSeconds: Double) async throws
}

public struct TrainerDependencies: Sendable {
    public let backend: any ComputeBackendAdapter
    public let checkpointStore: any CheckpointStoreAdapter
    public let telemetryCollector: any TelemetryCollectorAdapter
    public let telemetrySink: any HostTelemetrySinkAdapter

    public init(
        backend: any ComputeBackendAdapter,
        checkpointStore: any CheckpointStoreAdapter,
        telemetryCollector: any TelemetryCollectorAdapter,
        telemetrySink: any HostTelemetrySinkAdapter
    ) {
        self.backend = backend
        self.checkpointStore = checkpointStore
        self.telemetryCollector = telemetryCollector
        self.telemetrySink = telemetrySink
    }
}

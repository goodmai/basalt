import Foundation

public enum TrainerMode: String, Sendable, Codable, CaseIterable, Equatable {
    case train
    case finetune
    case telemetry
    case bench
}

public enum ComputeAdapterKind: String, Sendable, Codable, CaseIterable, Equatable {
    case cpuNative = "cpu-native"
    case cudaSubprocess = "cuda-subprocess"
}

public enum CheckpointAdapterKind: String, Sendable, Codable, CaseIterable, Equatable {
    case atomicFS = "atomic-fs"
}

public enum TelemetryCollectorKind: String, Sendable, Codable, CaseIterable, Equatable {
    case nvidiaSMI = "nvidia-smi"
    case sysFallback = "sys-fallback"
}

public enum TelemetrySinkKind: String, Sendable, Codable, CaseIterable, Equatable {
    case jsonlSpool = "jsonl-spool"
    case httpPush = "http-push"
    case composite
}

public enum ColabTrainerError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidConfiguration(String)
    case adapterUnavailable(String)
    case hostNotAllowed(String)
    case numericalInstability(String)
    case checkpointCorrupted(String)
    case championRejected(String)
    case subprocessFailed(exitCode: Int32, detail: String)
    case transportFailed(String)
    case spoolLimitExceeded(String)
    case ioFailure(String)
    case cancelled(String)

    public var description: String {
        switch self {
        case .invalidConfiguration(let detail): "invalidConfiguration: \(detail)"
        case .adapterUnavailable(let detail): "adapterUnavailable: \(detail)"
        case .hostNotAllowed(let detail): "hostNotAllowed: \(detail)"
        case .numericalInstability(let detail): "numericalInstability: \(detail)"
        case .checkpointCorrupted(let detail): "checkpointCorrupted: \(detail)"
        case .championRejected(let detail): "championRejected: \(detail)"
        case .subprocessFailed(let code, let detail): "subprocessFailed(\(code)): \(detail)"
        case .transportFailed(let detail): "transportFailed: \(detail)"
        case .spoolLimitExceeded(let detail): "spoolLimitExceeded: \(detail)"
        case .ioFailure(let detail): "ioFailure: \(detail)"
        case .cancelled(let detail): "cancelled: \(detail)"
        }
    }
}

public struct AdapterSelection: Sendable, Codable, Equatable {
    public let compute: ComputeAdapterKind
    public let checkpoint: CheckpointAdapterKind
    public let collector: TelemetryCollectorKind
    public let sink: TelemetrySinkKind

    public init(
        compute: ComputeAdapterKind = .cpuNative,
        checkpoint: CheckpointAdapterKind = .atomicFS,
        collector: TelemetryCollectorKind = .sysFallback,
        sink: TelemetrySinkKind = .composite
    ) {
        self.compute = compute
        self.checkpoint = checkpoint
        self.collector = collector
        self.sink = sink
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let compute = try c.decodeIfPresent(ComputeAdapterKind.self, forKey: .compute) ?? .cpuNative
        let checkpoint = try c.decodeIfPresent(CheckpointAdapterKind.self, forKey: .checkpoint) ?? .atomicFS
        let collector = try c.decodeIfPresent(TelemetryCollectorKind.self, forKey: .collector) ?? .sysFallback
        let sink = try c.decodeIfPresent(TelemetrySinkKind.self, forKey: .sink) ?? .composite
        self.init(compute: compute, checkpoint: checkpoint, collector: collector, sink: sink)
    }
}

public struct TransportLimits: Sendable, Codable, Equatable {
    public static let maxAllowedBatchBytes = 1_048_576
    public static let maxAllowedSpoolBytes = 67_108_864
    public static let maxAllowedResponseBytes = 1_048_576

    public let maxBatchBytes: Int
    public let maxSpoolBytes: Int
    public let timeoutSeconds: Double
    public let maxResponseBytes: Int

    public init(
        maxBatchBytes: Int = 262_144,
        maxSpoolBytes: Int = 16_777_216,
        timeoutSeconds: Double = 5.0,
        maxResponseBytes: Int = 65_536
    ) throws(ColabTrainerError) {
        guard (1_024 ... Self.maxAllowedBatchBytes).contains(maxBatchBytes) else {
            throw .invalidConfiguration("maxBatchBytes out of range")
        }
        guard (maxBatchBytes ... Self.maxAllowedSpoolBytes).contains(maxSpoolBytes) else {
            throw .invalidConfiguration("maxSpoolBytes out of range")
        }
        guard timeoutSeconds.isFinite, (0.2 ... 60.0).contains(timeoutSeconds) else {
            throw .invalidConfiguration("timeoutSeconds must be in 0.2...60.0")
        }
        guard (256 ... Self.maxAllowedResponseBytes).contains(maxResponseBytes) else {
            throw .invalidConfiguration("maxResponseBytes out of range")
        }
        self.maxBatchBytes = maxBatchBytes
        self.maxSpoolBytes = maxSpoolBytes
        self.timeoutSeconds = timeoutSeconds
        self.maxResponseBytes = maxResponseBytes
    }
}

public struct HostTransportConfig: Sendable, Codable, Equatable {
    public static let defaultAllowedHosts: [String] = ["127.0.0.1", "localhost", "::1"]

    public let endpointURL: String?
    public let allowedHosts: [String]
    public let hmacSecretEnvName: String
    public let allowInsecureLoopbackHTTP: Bool
    public let limits: TransportLimits

    private enum CodingKeys: String, CodingKey {
        case endpointURL, allowedHosts, hmacSecretEnvName
        case maxBatchBytes, maxSpoolBytes, timeoutSeconds, maxResponseBytes
        case allowInsecureLoopbackHTTP
    }

    public init(
        endpointURL: String? = "http://127.0.0.1:8787/v1/telemetry",
        allowedHosts: [String] = HostTransportConfig.defaultAllowedHosts,
        hmacSecretEnvName: String = "BASALT_TELEMETRY_SECRET",
        allowInsecureLoopbackHTTP: Bool = true,
        limits: TransportLimits = try! TransportLimits()
    ) throws(ColabTrainerError) {
        guard !allowedHosts.isEmpty else {
            throw .invalidConfiguration("allowedHosts must not be empty")
        }
        guard !hmacSecretEnvName.isEmpty, Self.isValidASCIIIdentifier(hmacSecretEnvName) else {
            throw .invalidConfiguration("hmacSecretEnvName must be ASCII identifier")
        }
        if let endpointURL {
            try Self.validateEndpoint(endpointURL, allowedHosts: allowedHosts, allowLoopbackHTTP: allowInsecureLoopbackHTTP)
        }
        self.endpointURL = endpointURL
        self.allowedHosts = allowedHosts.map { $0.lowercased() }
        self.hmacSecretEnvName = hmacSecretEnvName
        self.allowInsecureLoopbackHTTP = allowInsecureLoopbackHTTP
        self.limits = limits
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let url = try c.decodeIfPresent(String.self, forKey: .endpointURL)
        let hosts = try c.decodeIfPresent([String].self, forKey: .allowedHosts) ?? Self.defaultAllowedHosts
        let secretEnv = try c.decodeIfPresent(String.self, forKey: .hmacSecretEnvName) ?? "BASALT_TELEMETRY_SECRET"
        let loopbackHTTP = try c.decodeIfPresent(Bool.self, forKey: .allowInsecureLoopbackHTTP) ?? true
        let limits = try TransportLimits(
            maxBatchBytes: try c.decodeIfPresent(Int.self, forKey: .maxBatchBytes) ?? 262_144,
            maxSpoolBytes: try c.decodeIfPresent(Int.self, forKey: .maxSpoolBytes) ?? 16_777_216,
            timeoutSeconds: try c.decodeIfPresent(Double.self, forKey: .timeoutSeconds) ?? 5.0,
            maxResponseBytes: try c.decodeIfPresent(Int.self, forKey: .maxResponseBytes) ?? 65_536
        )
        try self.init(
            endpointURL: url,
            allowedHosts: hosts,
            hmacSecretEnvName: secretEnv,
            allowInsecureLoopbackHTTP: loopbackHTTP,
            limits: limits
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(endpointURL, forKey: .endpointURL)
        try c.encode(allowedHosts, forKey: .allowedHosts)
        try c.encode(hmacSecretEnvName, forKey: .hmacSecretEnvName)
        try c.encode(allowInsecureLoopbackHTTP, forKey: .allowInsecureLoopbackHTTP)
        try c.encode(limits.maxBatchBytes, forKey: .maxBatchBytes)
        try c.encode(limits.maxSpoolBytes, forKey: .maxSpoolBytes)
        try c.encode(limits.timeoutSeconds, forKey: .timeoutSeconds)
        try c.encode(limits.maxResponseBytes, forKey: .maxResponseBytes)
    }

    public static func isLoopbackHost(_ host: String) -> Bool {
        let lower = host.lowercased()
        return lower == "127.0.0.1" || lower == "localhost" || lower == "::1"
    }

    public static func validateEndpoint(_ raw: String, allowedHosts: [String], allowLoopbackHTTP: Bool) throws(ColabTrainerError) {
        guard let url = URL(string: raw), let scheme = url.scheme?.lowercased(), let host = url.host?.lowercased() else {
            throw .invalidConfiguration("invalid endpointURL '\(raw)'")
        }
        let normalizedHosts = Set(allowedHosts.map { $0.lowercased() })
        guard normalizedHosts.contains(host) else {
            throw .hostNotAllowed("host '\(host)' is not in allowedHosts")
        }
        if scheme == "https" { return }
        if scheme == "http" && allowLoopbackHTTP && isLoopbackHost(host) { return }
        throw .invalidConfiguration("only https endpoints (or http loopback when enabled) are permitted")
    }

    private static func isValidASCIIIdentifier(_ value: String) -> Bool {
        value.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "_") }
    }
}

public struct WatchdogThresholds: Sendable, Codable, Equatable {
    public let maxLossSpikeRatio: Double
    public let maxGradNorm: Double
    public let maxTemperatureC: Double
    public let minFreeDiskGB: Double
    public let maxConsecutiveFailures: Int
    public let deadlineReserveSeconds: Double

    public init(
        maxLossSpikeRatio: Double = 4.0,
        maxGradNorm: Double = 100.0,
        maxTemperatureC: Double = 88.0,
        minFreeDiskGB: Double = 5.0,
        maxConsecutiveFailures: Int = 3,
        deadlineReserveSeconds: Double = 300.0
    ) throws(ColabTrainerError) {
        guard maxLossSpikeRatio.isFinite, maxLossSpikeRatio >= 1.1 else {
            throw .invalidConfiguration("maxLossSpikeRatio must be finite >= 1.1")
        }
        guard maxGradNorm.isFinite, maxGradNorm > 0.0 else {
            throw .invalidConfiguration("maxGradNorm must be positive finite")
        }
        guard maxTemperatureC.isFinite, (40.0 ... 110.0).contains(maxTemperatureC) else {
            throw .invalidConfiguration("maxTemperatureC must be in 40...110")
        }
        guard minFreeDiskGB.isFinite, minFreeDiskGB >= 0.5 else {
            throw .invalidConfiguration("minFreeDiskGB must be >= 0.5")
        }
        guard (1 ... 50).contains(maxConsecutiveFailures) else {
            throw .invalidConfiguration("maxConsecutiveFailures must be in 1...50")
        }
        guard deadlineReserveSeconds.isFinite, deadlineReserveSeconds >= 0.0 else {
            throw .invalidConfiguration("deadlineReserveSeconds must be >= 0")
        }
        self.maxLossSpikeRatio = maxLossSpikeRatio
        self.maxGradNorm = maxGradNorm
        self.maxTemperatureC = maxTemperatureC
        self.minFreeDiskGB = minFreeDiskGB
        self.maxConsecutiveFailures = maxConsecutiveFailures
        self.deadlineReserveSeconds = deadlineReserveSeconds
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            maxLossSpikeRatio: try c.decodeIfPresent(Double.self, forKey: .maxLossSpikeRatio) ?? 4.0,
            maxGradNorm: try c.decodeIfPresent(Double.self, forKey: .maxGradNorm) ?? 100.0,
            maxTemperatureC: try c.decodeIfPresent(Double.self, forKey: .maxTemperatureC) ?? 88.0,
            minFreeDiskGB: try c.decodeIfPresent(Double.self, forKey: .minFreeDiskGB) ?? 5.0,
            maxConsecutiveFailures: try c.decodeIfPresent(Int.self, forKey: .maxConsecutiveFailures) ?? 3,
            deadlineReserveSeconds: try c.decodeIfPresent(Double.self, forKey: .deadlineReserveSeconds) ?? 300.0
        )
    }
}

public struct TrainerPaths: Sendable, Codable, Equatable {
    public let checkpointDirectory: String
    public let spoolPath: String
    public let workerCommand: String?
    public let workerArguments: [String]

    public init(
        checkpointDirectory: String = "./checkpoints",
        spoolPath: String = "./telemetry_spool.jsonl",
        workerCommand: String? = nil,
        workerArguments: [String] = []
    ) throws(ColabTrainerError) {
        guard !checkpointDirectory.isEmpty, !spoolPath.isEmpty else {
            throw .invalidConfiguration("checkpointDirectory and spoolPath must be non-empty")
        }
        if let workerCommand, workerCommand.isEmpty {
            throw .invalidConfiguration("workerCommand must not be empty when specified")
        }
        self.checkpointDirectory = checkpointDirectory
        self.spoolPath = spoolPath
        self.workerCommand = workerCommand
        self.workerArguments = workerArguments
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let ckpt = try c.decodeIfPresent(String.self, forKey: .checkpointDirectory) ?? "./checkpoints"
        let spool = try c.decodeIfPresent(String.self, forKey: .spoolPath) ?? "./telemetry_spool.jsonl"
        let worker = try c.decodeIfPresent(String.self, forKey: .workerCommand)
        let args = try c.decodeIfPresent([String].self, forKey: .workerArguments) ?? []
        try self.init(checkpointDirectory: ckpt, spoolPath: spool, workerCommand: worker, workerArguments: args)
    }
}

public struct RunIdentityConfig: Sendable, Codable, Equatable {
    public let runID: String
    public let mode: TrainerMode
    public let seed: UInt64
    public let dryRun: Bool

    public init(runID: String, mode: TrainerMode, seed: UInt64 = 42, dryRun: Bool = false) throws(ColabTrainerError) {
        guard Self.isValidRunID(runID) else {
            throw .invalidConfiguration("runID must be 1...96 ASCII [A-Za-z0-9_-]")
        }
        self.runID = runID
        self.mode = mode
        self.seed = seed
        self.dryRun = dryRun
    }

    public static func isValidRunID(_ value: String) -> Bool {
        !value.isEmpty && value.count <= 96 && value.allSatisfy {
            $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_")
        }
    }
}

public struct TrainingHyperparameters: Sendable, Codable, Equatable {
    public let totalSteps: Int
    public let checkpointInterval: Int
    public let telemetryInterval: Int
    public let learningRate: Double
    public let batchSize: Int
    public let seqLength: Int

    public init(
        totalSteps: Int,
        checkpointInterval: Int,
        telemetryInterval: Int,
        learningRate: Double,
        batchSize: Int,
        seqLength: Int
    ) throws(ColabTrainerError) {
        guard (1 ... 10_000_000).contains(totalSteps) else {
            throw .invalidConfiguration("totalSteps out of range")
        }
        guard (1 ... totalSteps).contains(checkpointInterval) else {
            throw .invalidConfiguration("checkpointInterval out of range")
        }
        guard (1 ... totalSteps).contains(telemetryInterval) else {
            throw .invalidConfiguration("telemetryInterval out of range")
        }
        guard learningRate.isFinite, learningRate > 0.0, learningRate <= 1.0 else {
            throw .invalidConfiguration("learningRate must be in (0, 1]")
        }
        guard (1 ... 4_096).contains(batchSize), (1 ... 1_048_576).contains(seqLength) else {
            throw .invalidConfiguration("batchSize or seqLength out of range")
        }
        self.totalSteps = totalSteps
        self.checkpointInterval = checkpointInterval
        self.telemetryInterval = telemetryInterval
        self.learningRate = learningRate
        self.batchSize = batchSize
        self.seqLength = seqLength
    }
}

public struct TrainerConfig: Sendable, Codable, Equatable {
    public let identity: RunIdentityConfig
    public let hyperparameters: TrainingHyperparameters
    public let adapters: AdapterSelection
    public let transport: HostTransportConfig
    public let watchdog: WatchdogThresholds
    public let paths: TrainerPaths

    private enum CodingKeys: String, CodingKey {
        case runID, mode, totalSteps, checkpointInterval, telemetryInterval
        case learningRate, batchSize, seqLength, seed, dryRun
        case adapters, transport, watchdog, paths
    }

    public var runID: String { identity.runID }
    public var mode: TrainerMode { identity.mode }
    public var seed: UInt64 { identity.seed }
    public var dryRun: Bool { identity.dryRun }
    public var totalSteps: Int { hyperparameters.totalSteps }
    public var checkpointInterval: Int { hyperparameters.checkpointInterval }
    public var telemetryInterval: Int { hyperparameters.telemetryInterval }
    public var learningRate: Double { hyperparameters.learningRate }
    public var batchSize: Int { hyperparameters.batchSize }
    public var seqLength: Int { hyperparameters.seqLength }

    public init(
        identity: RunIdentityConfig,
        hyperparameters: TrainingHyperparameters,
        adapters: AdapterSelection = AdapterSelection(),
        transport: HostTransportConfig,
        watchdog: WatchdogThresholds,
        paths: TrainerPaths
    ) throws(ColabTrainerError) {
        if adapters.compute == .cudaSubprocess && paths.workerCommand == nil && !identity.dryRun {
            throw .invalidConfiguration("cuda-subprocess requires paths.workerCommand unless dryRun is true")
        }
        self.identity = identity
        self.hyperparameters = hyperparameters
        self.adapters = adapters
        self.transport = transport
        self.watchdog = watchdog
        self.paths = paths
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let totalSteps = try c.decode(Int.self, forKey: .totalSteps)
        let identity = try RunIdentityConfig(
            runID: try c.decode(String.self, forKey: .runID),
            mode: try c.decode(TrainerMode.self, forKey: .mode),
            seed: try c.decodeIfPresent(UInt64.self, forKey: .seed) ?? 42,
            dryRun: try c.decodeIfPresent(Bool.self, forKey: .dryRun) ?? false
        )
        let hyper = try TrainingHyperparameters(
            totalSteps: totalSteps,
            checkpointInterval: try c.decodeIfPresent(Int.self, forKey: .checkpointInterval) ?? max(1, min(10, totalSteps)),
            telemetryInterval: try c.decodeIfPresent(Int.self, forKey: .telemetryInterval) ?? 1,
            learningRate: try c.decodeIfPresent(Double.self, forKey: .learningRate) ?? 1e-4,
            batchSize: try c.decodeIfPresent(Int.self, forKey: .batchSize) ?? 4,
            seqLength: try c.decodeIfPresent(Int.self, forKey: .seqLength) ?? 512
        )
        let adapters = try c.decodeIfPresent(AdapterSelection.self, forKey: .adapters) ?? AdapterSelection()
        let transport = try c.decodeIfPresent(HostTransportConfig.self, forKey: .transport) ?? HostTransportConfig()
        let watchdog = try c.decodeIfPresent(WatchdogThresholds.self, forKey: .watchdog) ?? WatchdogThresholds()
        let paths = try c.decodeIfPresent(TrainerPaths.self, forKey: .paths) ?? TrainerPaths()
        try self.init(
            identity: identity,
            hyperparameters: hyper,
            adapters: adapters,
            transport: transport,
            watchdog: watchdog,
            paths: paths
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(identity.runID, forKey: .runID)
        try c.encode(identity.mode, forKey: .mode)
        try c.encode(identity.seed, forKey: .seed)
        try c.encode(identity.dryRun, forKey: .dryRun)
        try c.encode(hyperparameters.totalSteps, forKey: .totalSteps)
        try c.encode(hyperparameters.checkpointInterval, forKey: .checkpointInterval)
        try c.encode(hyperparameters.telemetryInterval, forKey: .telemetryInterval)
        try c.encode(hyperparameters.learningRate, forKey: .learningRate)
        try c.encode(hyperparameters.batchSize, forKey: .batchSize)
        try c.encode(hyperparameters.seqLength, forKey: .seqLength)
        try c.encode(adapters, forKey: .adapters)
        try c.encode(transport, forKey: .transport)
        try c.encode(watchdog, forKey: .watchdog)
        try c.encode(paths, forKey: .paths)
    }

    public func withDryRun(_ enabled: Bool) throws(ColabTrainerError) -> TrainerConfig {
        let nextIdentity = try RunIdentityConfig(runID: identity.runID, mode: identity.mode, seed: identity.seed, dryRun: enabled)
        return try TrainerConfig(identity: nextIdentity, hyperparameters: hyperparameters, adapters: adapters, transport: transport, watchdog: watchdog, paths: paths)
    }
}

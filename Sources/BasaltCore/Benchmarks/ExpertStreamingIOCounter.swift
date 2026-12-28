import Foundation

public enum ExpertStreamingCheckpointFamily: String, Sendable, Codable, Equatable, CaseIterable {
    case mistral5Nano95BA7B = "mistral5_nano_95b_a7b"
    case mistral422BFlashSSD = "mistral_422b_flash_ssd"
    case other = "other"
}

public enum ExpertStreamingIOError: Error, Sendable, Equatable, LocalizedError {
    case segregationError(
        expected: ExpertStreamingCheckpointFamily,
        actual: ExpertStreamingCheckpointFamily
    )
    case invalidMeasurement(String)

    public var errorDescription: String? {
        switch self {
        case .segregationError(let expected, let actual):
            return "Checkpoint family segregation violation: cannot merge '\(actual.rawValue)' into '\(expected.rawValue)' summary."
        case .invalidMeasurement(let reason):
            return "Invalid expert streaming I/O measurement: \(reason)"
        }
    }
}

public struct ExpertStreamingRouteSample: Sendable, Codable, Equatable {
    public let expertRequests: Int
    public let cacheHits: Int
    public let logicalRequestedBytes: Int64
    public let physicalDiskReadBytes: Int64
    public let residentCacheBytes: Int64

    enum CodingKeys: String, CodingKey {
        case expertRequests = "expert_requests"
        case cacheHits = "cache_hits"
        case logicalRequestedBytes = "logical_requested_bytes"
        case physicalDiskReadBytes = "physical_disk_read_bytes"
        case residentCacheBytes = "resident_cache_bytes"
    }

    public init(
        expertRequests: Int,
        cacheHits: Int,
        logicalRequestedBytes: Int64,
        physicalDiskReadBytes: Int64,
        residentCacheBytes: Int64
    ) {
        self.expertRequests = expertRequests
        self.cacheHits = cacheHits
        self.logicalRequestedBytes = logicalRequestedBytes
        self.physicalDiskReadBytes = physicalDiskReadBytes
        self.residentCacheBytes = residentCacheBytes
    }
}

public struct ExpertStreamingIOCounter: Sendable, Codable, Equatable {
    public let checkpointFamily: ExpertStreamingCheckpointFamily
    public let checkpointLabel: String?
    public private(set) var routeCount: Int
    public private(set) var totalExpertRequests: Int
    public private(set) var totalCacheHits: Int
    public private(set) var logicalRequestedBytes: Int64
    public private(set) var physicalDiskReadBytes: Int64
    public private(set) var currentCacheBytes: Int64
    public private(set) var peakCacheBytes: Int64

    enum CodingKeys: String, CodingKey {
        case checkpointFamily = "checkpoint_family"
        case checkpointLabel = "checkpoint_label"
        case routeCount = "route_count"
        case totalExpertRequests = "total_expert_requests"
        case totalCacheHits = "total_cache_hits"
        case logicalRequestedBytes = "logical_requested_bytes"
        case physicalDiskReadBytes = "physical_disk_read_bytes"
        case currentCacheBytes = "current_cache_bytes"
        case peakCacheBytes = "peak_cache_bytes"
    }

    public init(
        checkpointFamily: ExpertStreamingCheckpointFamily,
        checkpointLabel: String? = nil
    ) {
        self.checkpointFamily = checkpointFamily
        self.checkpointLabel = checkpointLabel
        self.routeCount = 0
        self.totalExpertRequests = 0
        self.totalCacheHits = 0
        self.logicalRequestedBytes = 0
        self.physicalDiskReadBytes = 0
        self.currentCacheBytes = 0
        self.peakCacheBytes = 0
    }

    public var totalCacheMisses: Int {
        totalExpertRequests - totalCacheHits
    }

    public var cacheHitRatio: Double {
        guard totalExpertRequests > 0 else { return 0.0 }
        return Double(totalCacheHits) / Double(totalExpertRequests)
    }

    public var savedBytes: Int64 {
        max(0, logicalRequestedBytes - physicalDiskReadBytes)
    }

    public var ioByteReductionRatio: Double {
        guard logicalRequestedBytes > 0 else { return 0.0 }
        return Double(logicalRequestedBytes - physicalDiskReadBytes) / Double(logicalRequestedBytes)
    }

    public var physicalToLogicalRatio: Double {
        guard logicalRequestedBytes > 0 else { return 0.0 }
        return Double(physicalDiskReadBytes) / Double(logicalRequestedBytes)
    }

    public mutating func recordRoute(
        _ sample: ExpertStreamingRouteSample
    ) throws(ExpertStreamingIOError) {
        try Self.validateSample(sample)
        let nextRoutes = try Self.checkedAdd(routeCount, 1, label: "routeCount")
        let nextRequests = try Self.checkedAdd(totalExpertRequests, sample.expertRequests, label: "totalExpertRequests")
        let nextHits = try Self.checkedAdd(totalCacheHits, sample.cacheHits, label: "totalCacheHits")
        let nextLogical = try Self.checkedAdd(logicalRequestedBytes, sample.logicalRequestedBytes, label: "logicalRequestedBytes")
        let nextPhysical = try Self.checkedAdd(physicalDiskReadBytes, sample.physicalDiskReadBytes, label: "physicalDiskReadBytes")
        routeCount = nextRoutes
        totalExpertRequests = nextRequests
        totalCacheHits = nextHits
        logicalRequestedBytes = nextLogical
        physicalDiskReadBytes = nextPhysical
        currentCacheBytes = sample.residentCacheBytes
        peakCacheBytes = max(peakCacheBytes, sample.residentCacheBytes)
    }

    public mutating func merge(
        _ other: ExpertStreamingIOCounter
    ) throws(ExpertStreamingIOError) {
        guard checkpointFamily == other.checkpointFamily else {
            throw .segregationError(expected: checkpointFamily, actual: other.checkpointFamily)
        }
        try Self.validateCounterState(other)
        let nextRoutes = try Self.checkedAdd(routeCount, other.routeCount, label: "routeCount")
        let nextRequests = try Self.checkedAdd(totalExpertRequests, other.totalExpertRequests, label: "totalExpertRequests")
        let nextHits = try Self.checkedAdd(totalCacheHits, other.totalCacheHits, label: "totalCacheHits")
        let nextLogical = try Self.checkedAdd(logicalRequestedBytes, other.logicalRequestedBytes, label: "logicalRequestedBytes")
        let nextPhysical = try Self.checkedAdd(physicalDiskReadBytes, other.physicalDiskReadBytes, label: "physicalDiskReadBytes")
        routeCount = nextRoutes
        totalExpertRequests = nextRequests
        totalCacheHits = nextHits
        logicalRequestedBytes = nextLogical
        physicalDiskReadBytes = nextPhysical
        if other.routeCount > 0 {
            currentCacheBytes = other.currentCacheBytes
        }
        peakCacheBytes = max(peakCacheBytes, other.peakCacheBytes)
    }

    public func merged(
        with other: ExpertStreamingIOCounter
    ) throws(ExpertStreamingIOError) -> ExpertStreamingIOCounter {
        var copy = self
        try copy.merge(other)
        return copy
    }

    public static func aggregate(
        _ counters: [ExpertStreamingIOCounter],
        expectedFamily: ExpertStreamingCheckpointFamily,
        checkpointLabel: String? = nil
    ) throws(ExpertStreamingIOError) -> ExpertStreamingIOCounter {
        var summary = ExpertStreamingIOCounter(
            checkpointFamily: expectedFamily,
            checkpointLabel: checkpointLabel
        )
        for counter in counters {
            try summary.merge(counter)
        }
        return summary
    }
}

private extension ExpertStreamingIOCounter {
    static func validateSample(
        _ sample: ExpertStreamingRouteSample
    ) throws(ExpertStreamingIOError) {
        try requireNonNegative(sample.expertRequests, label: "expertRequests")
        try requireNonNegative(sample.cacheHits, label: "cacheHits")
        guard sample.cacheHits <= sample.expertRequests else {
            throw .invalidMeasurement("cacheHits (\(sample.cacheHits)) exceeds expertRequests (\(sample.expertRequests))")
        }
        try requireNonNegative(sample.logicalRequestedBytes, label: "logicalRequestedBytes")
        try requireNonNegative(sample.physicalDiskReadBytes, label: "physicalDiskReadBytes")
        try requireNonNegative(sample.residentCacheBytes, label: "residentCacheBytes")
    }

    static func validateCounterState(
        _ counter: ExpertStreamingIOCounter
    ) throws(ExpertStreamingIOError) {
        try requireNonNegative(counter.routeCount, label: "routeCount")
        try requireNonNegative(counter.totalExpertRequests, label: "totalExpertRequests")
        try requireNonNegative(counter.totalCacheHits, label: "totalCacheHits")
        guard counter.totalCacheHits <= counter.totalExpertRequests else {
            throw .invalidMeasurement("totalCacheHits exceeds totalExpertRequests")
        }
        try requireNonNegative(counter.logicalRequestedBytes, label: "logicalRequestedBytes")
        try requireNonNegative(counter.physicalDiskReadBytes, label: "physicalDiskReadBytes")
        try requireNonNegative(counter.currentCacheBytes, label: "currentCacheBytes")
        try requireNonNegative(counter.peakCacheBytes, label: "peakCacheBytes")
    }

    static func requireNonNegative<T: SignedInteger>(
        _ value: T,
        label: String
    ) throws(ExpertStreamingIOError) {
        guard value >= 0 else {
            throw .invalidMeasurement("\(label) must be non-negative, got \(value)")
        }
    }

    static func checkedAdd<T: FixedWidthInteger>(
        _ lhs: T,
        _ rhs: T,
        label: String
    ) throws(ExpertStreamingIOError) -> T {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else {
            throw .invalidMeasurement("\(label) overflow")
        }
        return sum
    }
}

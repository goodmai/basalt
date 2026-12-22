import Foundation

public struct RibbonPartitionKey: Sendable, Codable, Equatable, Hashable {
    public let principalID: String
    public let sessionID: String
    public let modelID: String
    public let modelGeneration: UInt64

    public init(principalID: String, sessionID: String, modelID: String, modelGeneration: UInt64) {
        self.principalID = principalID
        self.sessionID = sessionID
        self.modelID = modelID
        self.modelGeneration = modelGeneration
    }
}

public struct RoutingSampleScope: Sendable, Codable, Equatable {
    public let sessionID: String
    public let intervalID: UInt64
    public let modelGeneration: UInt64
    public let timestampMs: Int64

    public init(sessionID: String, intervalID: UInt64, modelGeneration: UInt64, timestampMs: Int64) {
        self.sessionID = sessionID
        self.intervalID = intervalID
        self.modelGeneration = modelGeneration
        self.timestampMs = timestampMs
    }
}

public struct RoutingSampleLocation: Sendable, Codable, Equatable {
    public let step: Int
    public let layer: Int

    public init(step: Int, layer: Int) {
        self.step = max(0, step)
        self.layer = max(0, layer)
    }
}

public struct RedactedRoutingSample: Identifiable, Sendable, Codable, Equatable {
    public var id: String { "\(sessionID):\(intervalID):\(modelGeneration):\(step):\(layer)" }
    public let sessionID: String
    public let intervalID: UInt64
    public let modelGeneration: UInt64
    public let step: Int
    public let layer: Int
    public let activeExpertIDs: [Int]
    public let expertLoadBuckets: [Double]?
    public let counterAvailability: [String: Bool]
    public let timestampMs: Int64

    public init(
        scope: RoutingSampleScope,
        location: RoutingSampleLocation,
        activeExpertIDs: [Int],
        expertLoadBuckets: [Double]? = nil,
        counterAvailability: [String: Bool] = [:]
    ) {
        self.sessionID = scope.sessionID
        self.intervalID = scope.intervalID
        self.modelGeneration = scope.modelGeneration
        self.step = location.step
        self.layer = location.layer
        self.activeExpertIDs = Array(activeExpertIDs.prefix(TokenRoutingRibbonFeed.maxExpertsPerSample))
        self.expertLoadBuckets = Self.sanitizeBuckets(expertLoadBuckets)
        self.counterAvailability = counterAvailability
        self.timestampMs = scope.timestampMs
    }

    public func matchesEnvelope(of feed: TokenRoutingRibbonFeed) -> Bool {
        sessionID == feed.sessionID
            && intervalID == feed.intervalID
            && modelGeneration == feed.modelGeneration
    }

    private static func sanitizeBuckets(_ raw: [Double]?) -> [Double]? {
        guard let raw else { return nil }
        var out: [Double] = []
        out.reserveCapacity(min(raw.count, TokenRoutingRibbonFeed.maxExpertsPerSample))
        for value in raw.prefix(TokenRoutingRibbonFeed.maxExpertsPerSample) where value.isFinite {
            let clamped = min(max(value, 0.0), 1.0)
            out.append((clamped * 10.0).rounded() / 10.0)
        }
        return out
    }
}

public struct RibbonFeedHeader: Sendable, Codable, Equatable {
    public let sessionID: String
    public let intervalID: UInt64
    public let modelID: String
    public let modelGeneration: UInt64
    public let intervalMs: Int

    public init(
        sessionID: String,
        intervalID: UInt64,
        modelID: String,
        modelGeneration: UInt64,
        intervalMs: Int = 1000
    ) {
        self.sessionID = sessionID
        self.intervalID = intervalID
        self.modelID = modelID
        self.modelGeneration = modelGeneration
        self.intervalMs = max(1, intervalMs)
    }
}

public struct RibbonFeedAvailability: Sendable, Codable, Equatable {
    public let available: Bool
    public let unavailableReason: String?
    public let droppedOverflowCount: Int

    public init(available: Bool, unavailableReason: String? = nil, droppedOverflowCount: Int = 0) {
        self.available = available
        self.unavailableReason = available ? nil : (unavailableReason ?? "routing_telemetry_unavailable")
        self.droppedOverflowCount = max(0, droppedOverflowCount)
    }
}

public struct TokenRoutingRibbonFeed: Sendable, Codable, Equatable {
    public static let maxSamples = 256
    public static let maxExpertsPerSample = 16
    public static let maxSerializedBytes = 65_536

    public let principalID: String
    public let sessionID: String
    public let intervalID: UInt64
    public let modelID: String
    public let modelGeneration: UInt64
    public let intervalMs: Int
    public let available: Bool
    public let unavailableReason: String?
    public let droppedOverflowCount: Int
    public let samples: [RedactedRoutingSample]

    public init(
        header: RibbonFeedHeader,
        availability: RibbonFeedAvailability = RibbonFeedAvailability(available: true),
        samples: [RedactedRoutingSample] = [],
        principalID: String = ""
    ) {
        self.principalID = principalID
        self.sessionID = header.sessionID
        self.intervalID = header.intervalID
        self.modelID = header.modelID
        self.modelGeneration = header.modelGeneration
        self.intervalMs = header.intervalMs
        self.available = availability.available
        self.unavailableReason = availability.unavailableReason
        self.droppedOverflowCount = availability.droppedOverflowCount
        self.samples = samples
    }

    public init(
        principalID: String,
        header: RibbonFeedHeader,
        availability: RibbonFeedAvailability = RibbonFeedAvailability(available: true),
        samples: [RedactedRoutingSample] = []
    ) {
        self.init(header: header, availability: availability, samples: samples, principalID: principalID)
    }

    public func partitionKey(principalID: String) -> RibbonPartitionKey {
        RibbonPartitionKey(
            principalID: principalID,
            sessionID: sessionID,
            modelID: modelID,
            modelGeneration: modelGeneration
        )
    }

    public static func unavailable(
        header: RibbonFeedHeader,
        reason: String = "routing_telemetry_unavailable",
        principalID: String = ""
    ) -> TokenRoutingRibbonFeed {
        TokenRoutingRibbonFeed(
            principalID: principalID,
            header: header,
            availability: RibbonFeedAvailability(available: false, unavailableReason: reason, droppedOverflowCount: 0),
            samples: []
        )
    }
}

public struct TokenRoutingRibbonReducer: Sendable, Equatable {
    private static let oversizedReasonCode = "routing_reason_truncated"
    private static let maxUnavailableReasonBytes = 256

    public private(set) var activePartition: RibbonPartitionKey?
    public private(set) var activeSubscriptionEpoch: UInt64
    public private(set) var lastIntervalID: UInt64
    public private(set) var intervalMs: Int
    public private(set) var available: Bool
    public private(set) var unavailableReason: String?
    public private(set) var droppedOverflowCount: Int
    public private(set) var samples: [RedactedRoutingSample]
    private var seenIDs: Set<String>
    private var lastFeedIntervalID: UInt64?

    public init(intervalMs: Int = 1000) {
        self.activePartition = nil
        self.activeSubscriptionEpoch = 0
        self.lastIntervalID = 0
        self.intervalMs = max(1, intervalMs)
        self.available = false
        self.unavailableReason = "routing_telemetry_unavailable"
        self.droppedOverflowCount = 0
        self.samples = []
        self.seenIDs = []
        self.lastFeedIntervalID = nil
    }

    @discardableResult
    public mutating func activate(partition: RibbonPartitionKey) -> UInt64 {
        activeSubscriptionEpoch &+= 1
        let probe = TokenRoutingRibbonFeed(
            principalID: partition.principalID,
            header: RibbonFeedHeader(sessionID: partition.sessionID, intervalID: UInt64.max, modelID: partition.modelID, modelGeneration: partition.modelGeneration, intervalMs: intervalMs),
            availability: RibbonFeedAvailability(available: false, unavailableReason: "routing_telemetry_unavailable", droppedOverflowCount: Int.max)
        )
        let fits = Self.headerFits(probe)
        activePartition = fits ? partition : nil
        lastIntervalID = 0
        droppedOverflowCount = 0
        available = false
        unavailableReason = fits ? "routing_telemetry_unavailable" : Self.oversizedReasonCode
        samples.removeAll(keepingCapacity: true)
        seenIDs.removeAll(keepingCapacity: true)
        lastFeedIntervalID = nil
        return activeSubscriptionEpoch
    }

    @discardableResult
    public mutating func ingest(
        _ rawSample: RedactedRoutingSample,
        partition: RibbonPartitionKey,
        subscriptionEpoch: UInt64
    ) -> Bool {
        guard let active = activePartition,
              subscriptionEpoch == activeSubscriptionEpoch,
              partition == active,
              rawSample.sessionID == active.sessionID,
              rawSample.modelGeneration == active.modelGeneration,
              rawSample.intervalID >= lastIntervalID else {
            return false
        }
        let sample = Self.boundedSample(rawSample)
        guard seenIDs.insert(sample.id).inserted else { return false }
        lastIntervalID = max(lastIntervalID, sample.intervalID)
        available = true
        unavailableReason = nil
        samples.append(sample)
        trimToSampleCap()
        enforceSerializedByteCap()
        return samples.last?.id == sample.id || seenIDs.contains(sample.id)
    }

    @discardableResult
    public mutating func applyFeed(
        _ incoming: TokenRoutingRibbonFeed,
        principalID: String,
        subscriptionEpoch: UInt64
    ) -> Bool {
        guard let active = activePartition,
              subscriptionEpoch == activeSubscriptionEpoch,
              principalID == active.principalID,
              incoming.principalID == active.principalID,
              incoming.sessionID == active.sessionID,
              incoming.modelID == active.modelID,
              incoming.modelGeneration == active.modelGeneration,
              incoming.intervalID >= lastIntervalID,
              Self.headerFits(incoming) else {
            return false
        }
        for sample in incoming.samples where !sample.matchesEnvelope(of: incoming) {
            return false
        }
        intervalMs = max(1, incoming.intervalMs)
        lastIntervalID = max(lastIntervalID, incoming.intervalID)
        available = incoming.available
        unavailableReason = incoming.available ? nil : Self.boundedReason(incoming.unavailableReason)
        if lastFeedIntervalID != incoming.intervalID {
            lastFeedIntervalID = incoming.intervalID
            droppedOverflowCount = Self.saturatingAdd(droppedOverflowCount, incoming.droppedOverflowCount)
        }
        for rawSample in incoming.samples {
            let sample = Self.boundedSample(rawSample)
            guard seenIDs.insert(sample.id).inserted else { continue }
            samples.append(sample)
            trimToSampleCap()
        }
        enforceSerializedByteCap()
        return true
    }

    public mutating func markUnavailable(
        partition: RibbonPartitionKey,
        intervalID: UInt64,
        reason: String,
        subscriptionEpoch: UInt64
    ) {
        guard let active = activePartition,
              subscriptionEpoch == activeSubscriptionEpoch,
              partition == active,
              intervalID >= lastIntervalID else {
            return
        }
        lastIntervalID = max(lastIntervalID, intervalID)
        available = false
        unavailableReason = Self.boundedReason(reason)
        enforceSerializedByteCap()
    }

    public func feed() -> TokenRoutingRibbonFeed {
        let header = RibbonFeedHeader(
            sessionID: activePartition?.sessionID ?? "",
            intervalID: lastIntervalID,
            modelID: activePartition?.modelID ?? "",
            modelGeneration: activePartition?.modelGeneration ?? 0,
            intervalMs: intervalMs
        )
        let availability = RibbonFeedAvailability(
            available: available,
            unavailableReason: unavailableReason,
            droppedOverflowCount: droppedOverflowCount
        )
        return TokenRoutingRibbonFeed(
            principalID: activePartition?.principalID ?? "",
            header: header,
            availability: availability,
            samples: samples
        )
    }
}

extension TokenRoutingRibbonReducer {
    private static func saturatingAdd(_ lhs: Int, _ rhs: Int) -> Int {
        guard rhs > 0 else { return lhs }
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? Int.max : sum
    }

    private static func boundedReason(_ reason: String?) -> String {
        guard let reason, !reason.isEmpty else { return "routing_telemetry_unavailable" }
        return reason.utf8.count > maxUnavailableReasonBytes ? oversizedReasonCode : reason
    }

    private static func headerFits(_ incoming: TokenRoutingRibbonFeed) -> Bool {
        let header = RibbonFeedHeader(
            sessionID: incoming.sessionID,
            intervalID: incoming.intervalID,
            modelID: incoming.modelID,
            modelGeneration: incoming.modelGeneration,
            intervalMs: incoming.intervalMs
        )
        let availability = RibbonFeedAvailability(
            available: incoming.available,
            unavailableReason: incoming.available ? nil : "routing_telemetry_unavailable",
            droppedOverflowCount: incoming.droppedOverflowCount
        )
        let probe = TokenRoutingRibbonFeed(principalID: incoming.principalID, header: header, availability: availability)
        return encodedByteCount(of: probe) <= TokenRoutingRibbonFeed.maxSerializedBytes
    }

    private mutating func trimToSampleCap() {
        while samples.count > TokenRoutingRibbonFeed.maxSamples {
            let removed = samples.removeFirst()
            seenIDs.remove(removed.id)
            droppedOverflowCount = Self.saturatingAdd(droppedOverflowCount, 1)
        }
    }

    private mutating func enforceSerializedByteCap() {
        if !available, let reason = unavailableReason, reason.utf8.count > Self.maxUnavailableReasonBytes {
            unavailableReason = Self.oversizedReasonCode
        }
        while !samples.isEmpty, Self.encodedByteCount(of: feed()) > TokenRoutingRibbonFeed.maxSerializedBytes {
            let removed = samples.removeFirst()
            seenIDs.remove(removed.id)
            droppedOverflowCount = Self.saturatingAdd(droppedOverflowCount, 1)
        }
        if !available, Self.encodedByteCount(of: feed()) > TokenRoutingRibbonFeed.maxSerializedBytes {
            unavailableReason = Self.oversizedReasonCode
        }
    }

    private static func boundedSample(_ sample: RedactedRoutingSample) -> RedactedRoutingSample {
        RedactedRoutingSample(
            scope: RoutingSampleScope(
                sessionID: sample.sessionID,
                intervalID: sample.intervalID,
                modelGeneration: sample.modelGeneration,
                timestampMs: sample.timestampMs
            ),
            location: RoutingSampleLocation(step: sample.step, layer: sample.layer),
            activeExpertIDs: sample.activeExpertIDs,
            expertLoadBuckets: sample.expertLoadBuckets,
            counterAvailability: sample.counterAvailability
        )
    }

    public static func encodedByteCount(of feed: TokenRoutingRibbonFeed) -> Int {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        return (try? encoder.encode(feed).count) ?? (TokenRoutingRibbonFeed.maxSerializedBytes + 1)
    }
}

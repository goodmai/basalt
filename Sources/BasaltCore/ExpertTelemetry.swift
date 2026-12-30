import Foundation

public struct ExpertLayerRouting: Codable, Sendable, Equatable {
    public var layer: Int
    public var routed: Int
    public var distinct: Int
    public var top: [ExpertCount]
    public var topShare: Double
    public var loadBalance: MoELoadBalanceMetrics? = nil

    public struct ExpertCount: Codable, Sendable, Equatable {
        public var expert: Int
        public var count: Int
    }

    enum CodingKeys: String, CodingKey {
        case layer, routed, distinct, top
        case topShare = "top_share"
        case loadBalance = "load_balance"
    }
}

public struct ExpertRouting: Sendable, Equatable {
    public private(set) var counts: [Int: [Int: Int]] = [:]

    public init() {}

    public mutating func record(module: Int, _ experts: [Int]) {
        for expert in experts { counts[module, default: [:]][expert, default: 0] += 1 }
    }

    public func layers(top: Int = 8, expertCounts: [Int: Int] = [:]) -> [ExpertLayerRouting] {
        counts.keys.sorted().compactMap { layer in
            guard let experts = counts[layer] else { return nil }
            let routed = experts.values.reduce(0, +)
            let leaders = experts.sorted { ($0.value, -$0.key) > ($1.value, -$1.key) }.prefix(top)
            let share = routed > 0 ? Double(leaders.reduce(0) { $0 + $1.value }) / Double(routed) : 0
            let totalExperts = expertCounts[layer] ?? (experts.keys.max().map { $0 + 1 } ?? 0)
            let balance = totalExperts > 0
                ? MoELoadBalanceMath.evaluate(dispatchMap: experts, expertCount: totalExperts)
                : nil
            return ExpertLayerRouting(
                layer: layer, routed: routed, distinct: experts.count,
                top: leaders.map { .init(expert: $0.key, count: $0.value) },
                topShare: share, loadBalance: balance
            )
        }
    }
}

public struct ExpertRequestAttribution: Codable, Sendable, Equatable {
    public var reqBytesHidden: ByteCount
    public var reqBytesExposed: ByteCount
    public var reqCarryoverWasted: ByteCount
    public var hits: Int
    public var misses: Int
    public var prefetchHits: Int

    public init(
        reqBytesHidden: ByteCount = .zero,
        reqBytesExposed: ByteCount = .zero,
        reqCarryoverWasted: ByteCount = .zero,
        hits: Int = 0,
        misses: Int = 0,
        prefetchHits: Int = 0
    ) {
        self.reqBytesHidden = reqBytesHidden
        self.reqBytesExposed = reqBytesExposed
        self.reqCarryoverWasted = reqCarryoverWasted
        self.hits = hits
        self.misses = misses
        self.prefetchHits = prefetchHits
    }

    public var hiddenFraction: Double {
        let total = reqBytesHidden.rawValue + reqBytesExposed.rawValue
        return total > 0 ? Double(reqBytesHidden.rawValue) / Double(total) : 0
    }

    enum CodingKeys: String, CodingKey {
        case hits, misses
        case reqBytesHidden = "req_bytes_hidden"
        case reqBytesExposed = "req_bytes_exposed"
        case reqCarryoverWasted = "req_carryover_wasted"
        case prefetchHits = "prefetch_hits"
    }
}

public struct ExpertTelemetry: Codable, Sendable, Equatable {
    public var cache: ExpertCacheStats
    public var capacityBytes: Int64
    public var layers: [ExpertLayerRouting]
    public var placement: ExpertPlacementStats?
    public var budget: ExpertCacheBudgetPlan?
    public var evictionPolicy: ExpertEvictionPolicy?
    public var routingSteering: ExpertRouteSteering?
    public var routingSteeredSteps: Int?
    public var ramTierBytes: ByteCount?
    public var tokenTraces: [TokenExpertRoutingTrace]? = nil
    public var spatialFrames: [SpatialMoEFrame]? = nil
    public var reqBytesHidden: ByteCount? = nil
    public var reqBytesExposed: ByteCount? = nil
    public var reqCarryoverWasted: ByteCount? = nil

    public init(
        cache: ExpertCacheStats,
        capacityBytes: Int64,
        layers: [ExpertLayerRouting],
        placement: ExpertPlacementStats? = nil,
        budget: ExpertCacheBudgetPlan? = nil
    ) {
        self.cache = cache
        self.capacityBytes = capacityBytes
        self.layers = layers
        self.placement = placement
        self.budget = budget
        self.evictionPolicy = nil
        self.routingSteering = nil
        self.routingSteeredSteps = nil
        self.ramTierBytes = nil
    }

    enum CodingKeys: String, CodingKey {
        case cache, layers, placement, budget
        case capacityBytes = "capacity_bytes"
        case evictionPolicy = "eviction_policy"
        case routingSteering = "routing_steering"
        case routingSteeredSteps = "routing_steered_steps"
        case ramTierBytes = "ram_tier_bytes"
        case tokenTraces = "token_traces"
        case spatialFrames = "spatial_frames"
        case reqBytesHidden = "req_bytes_hidden"
        case reqBytesExposed = "req_bytes_exposed"
        case reqCarryoverWasted = "req_carryover_wasted"
    }
}

public struct FrontierTelemetryResponse: Sendable, Codable, Equatable {
    public var loaded: Bool
    public var modelId: String
    public var servingSLO: ServingSLOSnapshot?
    public var experts: ExpertTelemetry?
    public var stateHealth: RecurrentStateHealthSnapshot?
    public var reasoning: ReasoningTelemetrySnapshot?
    public var reasoningMonitor: ReasoningMonitorTelemetry?
    public var lastKVRetention: LastKVRetentionTelemetry?

    public init(
        loaded: Bool,
        modelId: String,
        servingSLO: ServingSLOSnapshot? = nil,
        experts: ExpertTelemetry? = nil,
        stateHealth: RecurrentStateHealthSnapshot? = nil,
        reasoning: ReasoningTelemetrySnapshot? = nil
    ) {
        self.loaded = loaded
        self.modelId = modelId
        self.servingSLO = servingSLO
        self.experts = experts
        self.stateHealth = stateHealth
        self.reasoning = reasoning
    }

    public func withReasoningMonitor(_ monitor: ReasoningMonitorTelemetry?) -> FrontierTelemetryResponse {
        var copy = self
        copy.reasoningMonitor = monitor
        return copy
    }

    public func withLastKVRetention(_ retention: LastKVRetentionTelemetry?) -> FrontierTelemetryResponse {
        var copy = self
        copy.lastKVRetention = retention
        return copy
    }
}


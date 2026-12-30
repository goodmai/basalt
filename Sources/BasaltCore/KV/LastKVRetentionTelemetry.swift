import Foundation

public struct LastKVRetentionTelemetrySnapshot: Sendable, Codable, Equatable, Hashable {
    public let compactionCount: Int
    public let evictedTokens: Int
    public let residentTokens: Int
    public let maxBudget: Int

    public var isActive: Bool { maxBudget > 0 }
    public var logicalTokens: Int { residentTokens + evictedTokens }

    public init(
        compactionCount: Int = 0,
        evictedTokens: Int = 0,
        residentTokens: Int = 0,
        maxBudget: Int = 0
    ) {
        self.compactionCount = max(0, compactionCount)
        self.evictedTokens = max(0, evictedTokens)
        self.residentTokens = max(0, residentTokens)
        self.maxBudget = max(0, maxBudget)
    }
}

public struct LastKVRetentionTelemetry: Sendable, Codable, Equatable, Hashable {
    public var requestsObserved: Int
    public var totalCompactions: Int
    public var totalEvictedTokens: Int
    public var lastCompactionCount: Int
    public var lastEvictedTokens: Int
    public var lastResidentTokens: Int
    public var maxBudget: Int

    public var isActive: Bool { maxBudget > 0 }
    public var lastLogicalTokens: Int { lastResidentTokens + lastEvictedTokens }

    public init() {
        self.requestsObserved = 0
        self.totalCompactions = 0
        self.totalEvictedTokens = 0
        self.lastCompactionCount = 0
        self.lastEvictedTokens = 0
        self.lastResidentTokens = 0
        self.maxBudget = 0
    }

    public init(snapshot: LastKVRetentionTelemetrySnapshot) {
        self.init()
        record(snapshot)
    }

    public mutating func record(_ snapshot: LastKVRetentionTelemetrySnapshot) {
        guard snapshot.isActive else { return }
        let compactions = max(0, snapshot.compactionCount)
        let evicted = max(0, snapshot.evictedTokens)
        let resident = max(0, snapshot.residentTokens)
        requestsObserved += 1
        totalCompactions += compactions
        totalEvictedTokens += evicted
        lastCompactionCount = compactions
        lastEvictedTokens = evicted
        lastResidentTokens = resident
        maxBudget = snapshot.maxBudget
    }

    enum CodingKeys: String, CodingKey {
        case requestsObserved = "requests_observed"
        case totalCompactions = "total_compactions"
        case totalEvictedTokens = "total_evicted_tokens"
        case lastCompactionCount = "last_compaction_count"
        case lastEvictedTokens = "last_evicted_tokens"
        case lastResidentTokens = "last_resident_tokens"
        case maxBudget = "max_budget"
    }
}

extension TelemetryExport {
    static func appendLastKVRetention(_ retention: LastKVRetentionTelemetry, into lines: inout [String]) {
        guard retention.isActive else { return }
        let entries: [(name: String, type: String, help: String, val: Double)] = [
            ("lastkv_retention_requests_total", "counter", "Generations completed with LastKV selective retention.", Double(retention.requestsObserved)),
            ("lastkv_retention_compactions_total", "counter", "Total LastKV selective retention compaction events.", Double(retention.totalCompactions)),
            ("lastkv_retention_evicted_tokens_total", "counter", "Total KV tokens evicted by LastKV selective retention.", Double(retention.totalEvictedTokens)),
            ("lastkv_retention_resident_tokens", "gauge", "Resident KV tokens after the most recent LastKV selective retention request.", Double(retention.lastResidentTokens)),
            ("lastkv_retention_max_budget_tokens", "gauge", "Configured resident KV token budget for LastKV selective retention.", Double(retention.maxBudget)),
        ]
        for entry in entries where entry.val.isFinite {
            lines += [
                "# TYPE basalt_\(entry.name) \(entry.type)",
                "# HELP basalt_\(entry.name) \(entry.help)",
                "basalt_\(entry.name) \(value(entry.val))",
            ]
        }
    }
}

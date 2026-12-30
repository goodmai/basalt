import Foundation

public struct DraughtsCorpusTierWeights: Sendable, Codable, Equatable {
    public var d1MasterPDN: Float
    public var d2Teacher: Float
    public var d3MultiCaptureHardTail: Float
    public var d4EndgameBitbase: Float
    public var d5PlayStrategyReplay: Float

    public static let `default` = DraughtsCorpusTierWeights()
    public static let uniform = DraughtsCorpusTierWeights(
        d1MasterPDN: 1.0,
        d2Teacher: 1.0,
        d3MultiCaptureHardTail: 1.0,
        d4EndgameBitbase: 1.0,
        d5PlayStrategyReplay: 1.0
    )

    public init(
        d1MasterPDN: Float = 1.0,
        d2Teacher: Float = 1.25,
        d3MultiCaptureHardTail: Float = 3.0,
        d4EndgameBitbase: Float = 2.0,
        d5PlayStrategyReplay: Float = 1.5
    ) {
        self.d1MasterPDN = d1MasterPDN
        self.d2Teacher = d2Teacher
        self.d3MultiCaptureHardTail = d3MultiCaptureHardTail
        self.d4EndgameBitbase = d4EndgameBitbase
        self.d5PlayStrategyReplay = d5PlayStrategyReplay
    }

    public func weight(for tier: DraughtsCorpusTier) -> Float {
        switch tier {
        case .d1MasterPDN: d1MasterPDN
        case .d2Teacher: d2Teacher
        case .d3MultiCaptureHardTail: d3MultiCaptureHardTail
        case .d4EndgameBitbase: d4EndgameBitbase
        case .d5PlayStrategyReplay: d5PlayStrategyReplay
        }
    }

    public func validate() throws(DraughtsCorpusError) {
        let pairs: [(String, Float)] = [
            ("D1", d1MasterPDN), ("D2", d2Teacher), ("D3", d3MultiCaptureHardTail),
            ("D4", d4EndgameBitbase), ("D5", d5PlayStrategyReplay),
        ]
        for (label, value) in pairs where !value.isFinite || value <= 0 {
            throw .invalidConfig("Tier weight \(label) must be finite and positive, got \(value)")
        }
    }
}

public struct DraughtsCorpusVariantSummary: Sendable, Codable, Equatable {
    public let variant: DraughtsBoardVariant
    public let totalCount: Int
    public let quietCount: Int
    public let tacticalCount: Int
    public let multiCaptureCount: Int
    public let endgameCount: Int
    public let tierCounts: [String: Int]

    enum CodingKeys: String, CodingKey {
        case variant
        case totalCount = "total_count"
        case quietCount = "quiet_count"
        case tacticalCount = "tactical_count"
        case multiCaptureCount = "multi_capture_count"
        case endgameCount = "endgame_count"
        case tierCounts = "tier_counts"
    }
}

extension DraughtsCorpusPipeline {
    public static func variantSummaries(
        for records: [DraughtsCorpusRecord]
    ) -> [DraughtsBoardVariant: DraughtsCorpusVariantSummary] {
        var out: [DraughtsBoardVariant: DraughtsCorpusVariantSummary] = [:]
        for variant in DraughtsBoardVariant.allCases {
            let group = records.filter { $0.variant == variant }
            guard !group.isEmpty else { continue }
            let endgameThreshold = variant == .draughts100 ? 10 : 8
            var quiet = 0
            var multi = 0
            var endgame = 0
            var tiers: [String: Int] = [:]
            for rec in group {
                if rec.isQuiet { quiet += 1 }
                if rec.isMultiCapture { multi += 1 }
                if rec.pieceCount <= endgameThreshold { endgame += 1 }
                tiers[rec.tier.rawValue, default: 0] += 1
            }
            out[variant] = DraughtsCorpusVariantSummary(
                variant: variant,
                totalCount: group.count,
                quietCount: quiet,
                tacticalCount: group.count - quiet,
                multiCaptureCount: multi,
                endgameCount: endgame,
                tierCounts: tiers
            )
        }
        return out
    }

    public static func balanceByVariantAndPly(
        _ records: [DraughtsCorpusRecord],
        config: DraughtsCorpusBalanceConfig,
        preservePureEndgameBuckets: Bool = true
    ) throws(DraughtsCorpusError) -> [DraughtsCorpusRecord] {
        try config.validate()
        var out: [DraughtsCorpusRecord] = []
        for variant in DraughtsBoardVariant.allCases {
            let subset = records.filter { $0.variant == variant }
            guard !subset.isEmpty else { continue }
            var buckets: [Int: [DraughtsCorpusRecord]] = [:]
            for record in subset {
                buckets[record.ply / config.bucketWidthPlies, default: []].append(record)
            }
            for key in buckets.keys.sorted() {
                if let items = buckets[key] {
                    out.append(contentsOf: selectStratifiedBucket(
                        items, config: config, preservePureEndgameBuckets: preservePureEndgameBuckets
                    ))
                }
            }
        }
        return out
    }

    public static func processStratifiedByVariant(
        _ records: [DraughtsCorpusRecord],
        config: DraughtsCorpusBalanceConfig = DraughtsCorpusBalanceConfig(),
        preservePureEndgameBuckets: Bool = true
    ) throws(DraughtsCorpusError) -> DraughtsCorpusBatchResult {
        try config.validate()
        for record in records { try validate(record) }
        let deduped = deduplicate(records)
        let filtered = try filter(deduped, config: config)
        let balanced = try balanceByVariantAndPly(
            filtered, config: config, preservePureEndgameBuckets: preservePureEndgameBuckets
        )
        return DraughtsCorpusBatchResult(
            records: balanced,
            stats: makeStats(
                totalInput: records.count,
                afterDedup: deduped.count,
                afterFilter: filtered.count,
                output: balanced,
                bucketWidth: config.bucketWidthPlies
            )
        )
    }

    private static func selectStratifiedBucket(
        _ items: [DraughtsCorpusRecord],
        config: DraughtsCorpusBalanceConfig,
        preservePureEndgameBuckets: Bool
    ) -> [DraughtsCorpusRecord] {
        let ordered = items.sorted { lhs, rhs in
            let leftRank = rank(record: lhs, seed: config.seed)
            let rightRank = rank(record: rhs, seed: config.seed)
            return leftRank != rightRank ? leftRank < rightRank : lhs.id < rhs.id
        }
        guard let cap = config.quietFractionCap, cap < 1.0 else {
            return Array(ordered.prefix(config.maxPerBucket))
        }
        let tactical = ordered.filter { !$0.isQuiet }
        let quiet = ordered.filter(\.isQuiet)
        if tactical.isEmpty, preservePureEndgameBuckets {
            let endgameQuiet = quiet.filter { $0.tier == .d4EndgameBitbase }
            if !endgameQuiet.isEmpty {
                return Array(endgameQuiet.prefix(config.maxPerBucket))
            }
        }
        let tacticalTake = min(tactical.count, config.maxPerBucket)
        let maxQuiet = max(0, config.maxPerBucket - tacticalTake)
        let quietTake: Int
        if cap <= 0.0 || maxQuiet == 0 {
            quietTake = 0
        } else {
            let raw = Double(tacticalTake) * cap / (1.0 - cap)
            let capped = raw.isFinite && raw < Double(maxQuiet) ? Int(floor(raw)) : maxQuiet
            quietTake = min(quiet.count, min(maxQuiet, max(0, capped)))
        }
        return Array(tactical.prefix(tacticalTake)) + Array(quiet.prefix(quietTake))
    }
}

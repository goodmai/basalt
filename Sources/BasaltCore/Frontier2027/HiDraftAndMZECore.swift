import Foundation

public enum UncertaintyMathError: Error, Sendable, Equatable, LocalizedError {
    case emptyLogits
    case nonFiniteLogits
    case invalidTemperature
    case invalidThreshold
    case invalidWindowSize
    case invalidPrior
    case invalidAcceptanceCounts

    public var errorDescription: String? {
        switch self {
        case .emptyLogits: "logits must not be empty"
        case .nonFiniteLogits: "logits must contain only finite values"
        case .invalidTemperature: "temperature must be finite and non-negative"
        case .invalidThreshold: "threshold must be finite and within [0, 1]"
        case .invalidWindowSize: "windowSize must be positive"
        case .invalidPrior: "Beta prior parameters alpha and beta must be finite and positive"
        case .invalidAcceptanceCounts: "acceptance counts must satisfy 0 <= accepted <= proposed without overflow"
        }
    }
}

public enum HiDraftPlannerError: Error, Sendable, Equatable, LocalizedError {
    case nonFiniteValue(entryID: UInt64)
    case invalidByteSize(entryID: UInt64)
    case invalidTierBudget(tierID: UInt32)
    case duplicateEntryID(UInt64)
    case duplicateTierID(UInt32)
    case invalidHysteresisEpsilon
    case integerOverflow

    public var errorDescription: String? {
        switch self {
        case .nonFiniteValue(let id): "entry \(id) has a non-finite importance or recency score"
        case .invalidByteSize(let id): "entry \(id) has a negative byte size"
        case .invalidTierBudget(let id): "tier \(id) has a negative byte budget"
        case .duplicateEntryID(let id): "duplicate HiDraft entryID \(id)"
        case .duplicateTierID(let id): "duplicate HiDraft tierID \(id)"
        case .invalidHysteresisEpsilon: "hysteresisEpsilon must be finite and non-negative"
        case .integerOverflow: "HiDraft byte accounting overflowed Int64"
        }
    }
}

public struct HiDraftKVEntry: Sendable, Equatable {
    public let entryID: UInt64
    public let importanceScore: Double
    public let recencyRank: Double
    public let byteSize: Int64
    public let currentTierID: UInt32?

    public init(entryID: UInt64, importanceScore: Double, recencyRank: Double, byteSize: Int64, currentTierID: UInt32? = nil) {
        self.entryID = entryID
        self.importanceScore = importanceScore
        self.recencyRank = recencyRank
        self.byteSize = byteSize
        self.currentTierID = currentTierID
    }
}

public struct HiDraftTierSpec: Sendable, Equatable {
    public let tierID: UInt32
    public let rank: Int
    public let budgetBytes: Int64

    public init(tierID: UInt32, rank: Int, budgetBytes: Int64) {
        self.tierID = tierID
        self.rank = rank
        self.budgetBytes = budgetBytes
    }
}

public struct HiDraftPlacement: Sendable, Equatable {
    public let entryID: UInt64
    public let assignedTierID: UInt32?
    public let retainedByHysteresis: Bool

    public init(entryID: UInt64, assignedTierID: UInt32?, retainedByHysteresis: Bool) {
        self.entryID = entryID
        self.assignedTierID = assignedTierID
        self.retainedByHysteresis = retainedByHysteresis
    }
}

public struct HiDraftTierPlan: Sendable, Equatable {
    public let placements: [HiDraftPlacement]
    public let tierUsedBytes: [UInt32: Int64]
    public let evictedEntryIDs: [UInt64]

    public init(placements: [HiDraftPlacement], tierUsedBytes: [UInt32: Int64], evictedEntryIDs: [UInt64]) {
        self.placements = placements
        self.tierUsedBytes = tierUsedBytes
        self.evictedEntryIDs = evictedEntryIDs
    }
}

public enum HiDraftTierPlanner: Sendable {
    public static func strictlyPrecedes(_ lhs: HiDraftKVEntry, _ rhs: HiDraftKVEntry) -> Bool {
        if lhs.importanceScore != rhs.importanceScore { return lhs.importanceScore > rhs.importanceScore }
        if lhs.recencyRank != rhs.recencyRank { return lhs.recencyRank > rhs.recencyRank }
        return lhs.entryID < rhs.entryID
    }

    public static func plan(
        entries: [HiDraftKVEntry],
        tiers: [HiDraftTierSpec],
        hysteresisEpsilon: Double = 0.0
    ) throws(HiDraftPlannerError) -> HiDraftTierPlan {
        guard hysteresisEpsilon.isFinite, hysteresisEpsilon >= 0 else { throw .invalidHysteresisEpsilon }
        try validateTiers(tiers)
        try validateEntries(entries)
        let sortedTiers = tiers.sorted { $0.rank != $1.rank ? $0.rank < $1.rank : $0.tierID < $1.tierID }
        let sortedEntries = entries.sorted(by: strictlyPrecedes)

        var assigned = Array(repeating: false, count: sortedEntries.count)
        var placementsByIndex: [HiDraftPlacement?] = Array(repeating: nil, count: sortedEntries.count)
        var tierUsedBytes: [UInt32: Int64] = [:]
        for tier in sortedTiers {
            tierUsedBytes[tier.tierID] = try assignTier(
                tier: tier,
                entries: sortedEntries,
                assigned: &assigned,
                placements: &placementsByIndex,
                hysteresisEpsilon: hysteresisEpsilon
            )
        }

        var placements: [HiDraftPlacement] = []
        placements.reserveCapacity(sortedEntries.count)
        var evicted: [UInt64] = []
        for idx in sortedEntries.indices {
            if let placement = placementsByIndex[idx] {
                placements.append(placement)
            } else {
                let id = sortedEntries[idx].entryID
                placements.append(HiDraftPlacement(entryID: id, assignedTierID: nil, retainedByHysteresis: false))
                evicted.append(id)
            }
        }
        return HiDraftTierPlan(placements: placements, tierUsedBytes: tierUsedBytes, evictedEntryIDs: evicted)
    }

    private static func validateTiers(_ tiers: [HiDraftTierSpec]) throws(HiDraftPlannerError) {
        var seen = Set<UInt32>()
        for tier in tiers {
            guard tier.budgetBytes >= 0 else { throw .invalidTierBudget(tierID: tier.tierID) }
            guard seen.insert(tier.tierID).inserted else { throw .duplicateTierID(tier.tierID) }
        }
    }

    private static func validateEntries(_ entries: [HiDraftKVEntry]) throws(HiDraftPlannerError) {
        var seen = Set<UInt64>()
        for entry in entries {
            guard entry.importanceScore.isFinite, entry.recencyRank.isFinite else {
                throw .nonFiniteValue(entryID: entry.entryID)
            }
            guard entry.byteSize >= 0 else { throw .invalidByteSize(entryID: entry.entryID) }
            guard seen.insert(entry.entryID).inserted else { throw .duplicateEntryID(entry.entryID) }
        }
    }

    private static func assignTier(
        tier: HiDraftTierSpec,
        entries: [HiDraftKVEntry],
        assigned: inout [Bool],
        placements: inout [HiDraftPlacement?],
        hysteresisEpsilon: Double
    ) throws(HiDraftPlannerError) -> Int64 {
        var used: Int64 = 0
        if hysteresisEpsilon > 0, let cutoff = greedyCutoffScore(tier: tier, entries: entries, assigned: assigned) {
            for idx in entries.indices where !assigned[idx] && entries[idx].currentTierID == tier.tierID {
                let entry = entries[idx]
                let gap = cutoff - entry.importanceScore
                guard entry.importanceScore >= cutoff || (gap.isFinite && gap <= hysteresisEpsilon) else { continue }
                let (nextUsed, overflow) = used.addingReportingOverflow(entry.byteSize)
                if overflow { throw .integerOverflow }
                guard nextUsed <= tier.budgetBytes else { continue }
                used = nextUsed
                assigned[idx] = true
                placements[idx] = HiDraftPlacement(entryID: entry.entryID, assignedTierID: tier.tierID, retainedByHysteresis: entry.importanceScore < cutoff)
            }
        }
        for idx in entries.indices where !assigned[idx] {
            let entry = entries[idx]
            let (nextUsed, overflow) = used.addingReportingOverflow(entry.byteSize)
            if overflow { throw .integerOverflow }
            guard nextUsed <= tier.budgetBytes else { continue }
            used = nextUsed
            assigned[idx] = true
            placements[idx] = HiDraftPlacement(entryID: entry.entryID, assignedTierID: tier.tierID, retainedByHysteresis: false)
        }
        return used
    }

    private static func greedyCutoffScore(tier: HiDraftTierSpec, entries: [HiDraftKVEntry], assigned: [Bool]) -> Double? {
        var used: Int64 = 0
        var lowestFit: Double?
        var anySkipped = false
        for idx in entries.indices where !assigned[idx] {
            let (nextUsed, overflow) = used.addingReportingOverflow(entries[idx].byteSize)
            if !overflow && nextUsed <= tier.budgetBytes {
                used = nextUsed
                lowestFit = entries[idx].importanceScore
            } else {
                anySkipped = true
            }
        }
        return anySkipped ? lowestFit : nil
    }
}

public struct MZEConfig: Sendable, Equatable {
    public let temperature: Double
    public let maxNormalizedEntropy: Double

    public init(temperature: Double = 1.0, maxNormalizedEntropy: Double = 0.35) {
        self.temperature = temperature
        self.maxNormalizedEntropy = maxNormalizedEntropy
    }
}

public struct MZEDecision: Sendable, Equatable {
    public let accepted: Bool
    public let entropy: Double
    public let normalizedEntropy: Double
    public let topTokenIndex: Int
    public let topProbability: Double

    public init(accepted: Bool, entropy: Double, normalizedEntropy: Double, topTokenIndex: Int, topProbability: Double) {
        self.accepted = accepted
        self.entropy = entropy
        self.normalizedEntropy = normalizedEntropy
        self.topTokenIndex = topTokenIndex
        self.topProbability = topProbability
    }
}

public enum MZEGate: Sendable {
    public static func evaluate(logits: [Double], config: MZEConfig = MZEConfig()) throws(UncertaintyMathError) -> MZEDecision {
        let (maxLogit, topIndex) = try validateAndFindMax(logits: logits, config: config)
        if logits.count == 1 || config.temperature == 0.0 {
            return MZEDecision(accepted: 0.0 <= config.maxNormalizedEntropy, entropy: 0.0, normalizedEntropy: 0.0, topTokenIndex: topIndex, topProbability: 1.0)
        }
        var sumExp = 0.0
        for value in logits {
            let weight = exp((value - maxLogit) / config.temperature)
            guard weight.isFinite else { throw .nonFiniteLogits }
            sumExp += weight
        }
        guard sumExp.isFinite, sumExp > 0.0 else { throw .nonFiniteLogits }

        var entropy = 0.0
        for value in logits {
            let prob = exp((value - maxLogit) / config.temperature) / sumExp
            guard prob.isFinite else { throw .nonFiniteLogits }
            if prob > 0.0 { entropy -= prob * log(prob) }
        }
        guard entropy.isFinite else { throw .nonFiniteLogits }
        let clampedEntropy = max(0.0, entropy)
        let normH = min(max(clampedEntropy / log(Double(logits.count)), 0.0), 1.0)
        return MZEDecision(accepted: normH <= config.maxNormalizedEntropy, entropy: clampedEntropy, normalizedEntropy: normH, topTokenIndex: topIndex, topProbability: 1.0 / sumExp)
    }

    public static func predictDraftWarmStart(decisions: [MZEDecision], config: HeadStartConfig = HeadStartConfig()) -> HeadStartPrediction {
        var confidences: [Float] = []
        confidences.reserveCapacity(decisions.count)
        for decision in decisions { confidences.append(decision.accepted ? Float(decision.topProbability) : 0.0) }
        return HeadStartScheduler.predictWarmStart(intermediateTokenConfidences: confidences, config: config)
    }

    private static func validateAndFindMax(logits: [Double], config: MZEConfig) throws(UncertaintyMathError) -> (maxLogit: Double, topIndex: Int) {
        guard !logits.isEmpty else { throw .emptyLogits }
        guard config.temperature.isFinite, config.temperature >= 0 else { throw .invalidTemperature }
        guard config.maxNormalizedEntropy.isFinite, config.maxNormalizedEntropy >= 0, config.maxNormalizedEntropy <= 1 else {
            throw .invalidThreshold
        }
        var maxLogit = -Double.infinity
        var topIndex = 0
        for idx in logits.indices {
            let value = logits[idx]
            guard value.isFinite else { throw .nonFiniteLogits }
            if value > maxLogit {
                maxLogit = value
                topIndex = idx
            }
        }
        return (maxLogit, topIndex)
    }
}

public struct DraftAcceptancePrior: Sendable, Equatable {
    public let alpha: Double
    public let beta: Double

    public init(alpha: Double = 1.0, beta: Double = 1.0) {
        self.alpha = alpha
        self.beta = beta
    }
}

public struct DraftAcceptanceSnapshot: Sendable, Equatable {
    public let windowCount: Int
    public let totalAccepted: Int
    public let totalProposed: Int
    public let empiricalAcceptRate: Double?
    public let posteriorMean: Double
    public let posteriorVariance: Double

    public init(windowCount: Int, totalAccepted: Int, totalProposed: Int, empiricalAcceptRate: Double?, posteriorMean: Double, posteriorVariance: Double) {
        self.windowCount = windowCount
        self.totalAccepted = totalAccepted
        self.totalProposed = totalProposed
        self.empiricalAcceptRate = empiricalAcceptRate
        self.posteriorMean = posteriorMean
        self.posteriorVariance = posteriorVariance
    }
}

public struct DraftAcceptanceTracker: Sendable, Equatable {
    private struct Sample: Sendable, Equatable {
        let accepted: Int
        let proposed: Int
    }

    public let windowSize: Int
    public let prior: DraftAcceptancePrior
    private var samples: [Sample]
    private var count: Int = 0
    private var nextIndex: Int = 0
    public private(set) var totalAccepted: Int = 0
    public private(set) var totalProposed: Int = 0

    public init(windowSize: Int = 64, prior: DraftAcceptancePrior = DraftAcceptancePrior()) throws(UncertaintyMathError) {
        guard windowSize > 0 else { throw .invalidWindowSize }
        guard prior.alpha.isFinite, prior.alpha > 0, prior.beta.isFinite, prior.beta > 0 else { throw .invalidPrior }
        self.windowSize = windowSize
        self.prior = prior
        self.samples = Array(repeating: Sample(accepted: 0, proposed: 0), count: windowSize)
    }

    public mutating func record(accepted: Int, proposed: Int) throws(UncertaintyMathError) {
        guard accepted >= 0, proposed >= 0, accepted <= proposed else { throw .invalidAcceptanceCounts }
        let evicted = count == windowSize ? samples[nextIndex] : Sample(accepted: 0, proposed: 0)
        let (nextAccepted, accOverflow) = (totalAccepted - evicted.accepted).addingReportingOverflow(accepted)
        let (nextProposed, propOverflow) = (totalProposed - evicted.proposed).addingReportingOverflow(proposed)
        guard !accOverflow, !propOverflow else { throw .invalidAcceptanceCounts }
        samples[nextIndex] = Sample(accepted: accepted, proposed: proposed)
        nextIndex = (nextIndex + 1) % windowSize
        if count < windowSize { count += 1 }
        totalAccepted = nextAccepted
        totalProposed = nextProposed
    }

    public func snapshot() -> DraftAcceptanceSnapshot {
        let empirical: Double? = totalProposed == 0 ? nil : Double(totalAccepted) / Double(totalProposed)
        let postAlpha = prior.alpha + Double(totalAccepted)
        let postBeta = prior.beta + Double(totalProposed - totalAccepted)
        let total = postAlpha + postBeta
        return DraftAcceptanceSnapshot(
            windowCount: count,
            totalAccepted: totalAccepted,
            totalProposed: totalProposed,
            empiricalAcceptRate: empirical,
            posteriorMean: postAlpha / total,
            posteriorVariance: (postAlpha / total) * (postBeta / total) / (total + 1.0)
        )
    }

    public mutating func reset() {
        samples = Array(repeating: Sample(accepted: 0, proposed: 0), count: windowSize)
        count = 0
        nextIndex = 0
        totalAccepted = 0
        totalProposed = 0
    }
}

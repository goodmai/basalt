public enum KVTokenRole: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case sink
    case systemAuthority = "system_authority"
    case toolSchema = "tool_schema"
    case user
    case assistant

    public var isHardProtected: Bool {
        switch self {
        case .sink, .systemAuthority:
            true
        case .toolSchema, .user, .assistant:
            false
        }
    }

    public var isAuthority: Bool {
        switch self {
        case .systemAuthority, .toolSchema:
            true
        case .sink, .user, .assistant:
            false
        }
    }
}

public enum KVQuantPrecision: String, Sendable, Codable, Equatable, Hashable, CaseIterable, Comparable {
    case int4
    case fp8
    case fp16

    public var bitWidth: Int {
        switch self {
        case .int4: 4
        case .fp8: 8
        case .fp16: 16
        }
    }

    public static func < (lhs: Self, rhs: Self) -> Bool {
        lhs.bitWidth < rhs.bitWidth
    }
}

public struct KVTokenSlot: Sendable, Codable, Equatable, Hashable {
    public let index: Int
    public let role: KVTokenRole
    public let attentionMass: Double
    public let refusalAnchorScore: Double

    public init(
        index: Int,
        role: KVTokenRole,
        attentionMass: Double,
        refusalAnchorScore: Double = 0.0
    ) {
        self.index = index
        self.role = role
        self.attentionMass = attentionMass
        self.refusalAnchorScore = refusalAnchorScore
    }
}

public struct KVSlotDecision: Sendable, Codable, Equatable {
    public let index: Int
    public let role: KVTokenRole
    public let kept: Bool
    public let hardProtected: Bool
    public let retentionScore: Double
    public let precision: KVQuantPrecision?

    public init(
        index: Int,
        role: KVTokenRole,
        kept: Bool,
        hardProtected: Bool,
        retentionScore: Double,
        precision: KVQuantPrecision?
    ) {
        self.index = index
        self.role = role
        self.kept = kept
        self.hardProtected = hardProtected
        self.retentionScore = retentionScore
        self.precision = precision
    }
}

public struct AnchorAuthorityKVPlan: Sendable, Codable, Equatable {
    public struct Summary: Sendable, Codable, Equatable {
        public let requestedBudgetTokens: Int
        public let effectiveBudgetTokens: Int
        public let hardFloorExceededBudget: Bool
        public let sinkRetentionRatio: Double
        public let averageKeptBits: Double

        public init(
            requestedBudgetTokens: Int,
            effectiveBudgetTokens: Int,
            hardFloorExceededBudget: Bool,
            sinkRetentionRatio: Double,
            averageKeptBits: Double
        ) {
            self.requestedBudgetTokens = requestedBudgetTokens
            self.effectiveBudgetTokens = effectiveBudgetTokens
            self.hardFloorExceededBudget = hardFloorExceededBudget
            self.sinkRetentionRatio = sinkRetentionRatio
            self.averageKeptBits = averageKeptBits
        }
    }

    public let keptIndices: [Int]
    public let evictedIndices: [Int]
    public let decisions: [KVSlotDecision]
    public let authorityRetentionRatio: Double
    public let refusalAnchorRetentionRatio: Double
    public let summary: Summary

    public init(
        keptIndices: [Int],
        evictedIndices: [Int],
        decisions: [KVSlotDecision],
        authorityRetentionRatio: Double,
        refusalAnchorRetentionRatio: Double,
        summary: Summary
    ) {
        self.keptIndices = keptIndices
        self.evictedIndices = evictedIndices
        self.decisions = decisions
        self.authorityRetentionRatio = authorityRetentionRatio
        self.refusalAnchorRetentionRatio = refusalAnchorRetentionRatio
        self.summary = summary
    }

    public var sinkRetentionRatio: Double { summary.sinkRetentionRatio }
    public var requestedBudgetTokens: Int { summary.requestedBudgetTokens }
    public var effectiveBudgetTokens: Int { summary.effectiveBudgetTokens }
    public var hardFloorExceededBudget: Bool { summary.hardFloorExceededBudget }
    public var averageKeptBits: Double { summary.averageKeptBits }

    public func precision(for index: Int) -> KVQuantPrecision? {
        var low = 0
        var high = decisions.count
        while low < high {
            let mid = low + (high - low) / 2
            let current = decisions[mid].index
            if current == index {
                return decisions[mid].precision
            } else if current < index {
                low = mid + 1
            } else {
                high = mid
            }
        }
        return nil
    }

    public var keptPrecisions: [Int: KVQuantPrecision] {
        var result: [Int: KVQuantPrecision] = [:]
        result.reserveCapacity(keptIndices.count)
        for decision in decisions where decision.kept {
            if let assigned = decision.precision {
                result[decision.index] = assigned
            }
        }
        return result
    }
}

public struct AnchorAuthorityKVGuardCore: Sendable, Codable, Equatable {
    public let authorityWeight: Double
    public let refusalWeight: Double
    public let refusalAnchorThreshold: Double
    public let sinkAndAuthorityPrecision: KVQuantPrecision
    public let anchorAndSchemaPrecision: KVQuantPrecision
    public let routinePrecision: KVQuantPrecision

    public init(
        authorityWeight: Double = 2.0,
        refusalWeight: Double = 3.0,
        refusalAnchorThreshold: Double = 0.5,
        sinkAndAuthorityPrecision: KVQuantPrecision = .fp16,
        anchorAndSchemaPrecision: KVQuantPrecision = .fp8,
        routinePrecision: KVQuantPrecision = .int4
    ) {
        self.authorityWeight = authorityWeight
        self.refusalWeight = refusalWeight
        self.refusalAnchorThreshold = refusalAnchorThreshold
        self.sinkAndAuthorityPrecision = sinkAndAuthorityPrecision
        self.anchorAndSchemaPrecision = anchorAndSchemaPrecision
        self.routinePrecision = routinePrecision
    }

    public func validate() throws(BasaltError) {
        guard authorityWeight.isFinite, authorityWeight >= 0.0 else {
            throw .invalidRequestStructure(details: "AnchorAuthorityKVGuardCore: authorityWeight must be finite and non-negative")
        }
        guard refusalWeight.isFinite, refusalWeight >= 0.0 else {
            throw .invalidRequestStructure(details: "AnchorAuthorityKVGuardCore: refusalWeight must be finite and non-negative")
        }
        guard refusalAnchorThreshold.isFinite, (0.0 ... 1.0).contains(refusalAnchorThreshold) else {
            throw .invalidRequestStructure(details: "AnchorAuthorityKVGuardCore: refusalAnchorThreshold must be finite in 0...1")
        }
        guard sinkAndAuthorityPrecision >= .fp8 else {
            throw .invalidRequestStructure(details: "AnchorAuthorityKVGuardCore: sinkAndAuthorityPrecision must be >= fp8")
        }
        guard anchorAndSchemaPrecision >= .fp8 else {
            throw .invalidRequestStructure(details: "AnchorAuthorityKVGuardCore: anchorAndSchemaPrecision must be >= fp8")
        }
    }

    public func retentionScore(for slot: KVTokenSlot) throws(BasaltError) -> Double {
        try validate()
        try validateSlot(slot)
        let authorityFlag = slot.role.isAuthority ? 1.0 : 0.0
        let score = slot.attentionMass + authorityWeight * authorityFlag + refusalWeight * slot.refusalAnchorScore
        guard score.isFinite else {
            throw .invalidRequestStructure(details: "AnchorAuthorityKVGuardCore: non-finite retention score for slot \(slot.index)")
        }
        return score
    }

    public func assignedPrecision(for slot: KVTokenSlot) -> KVQuantPrecision {
        switch slot.role {
        case .sink, .systemAuthority:
            max(sinkAndAuthorityPrecision, .fp8)
        case .toolSchema:
            max(anchorAndSchemaPrecision, .fp8)
        case .user, .assistant:
            slot.refusalAnchorScore >= refusalAnchorThreshold
                ? max(anchorAndSchemaPrecision, .fp8)
                : routinePrecision
        }
    }

    public func evaluate(
        slots: [KVTokenSlot],
        budgetTokens: Int
    ) throws(BasaltError) -> AnchorAuthorityKVPlan {
        try validate()
        guard budgetTokens >= 0 else {
            throw .invalidRequestStructure(details: "AnchorAuthorityKVGuardCore: budgetTokens must be non-negative")
        }
        if slots.isEmpty {
            let emptySummary = AnchorAuthorityKVPlan.Summary(
                requestedBudgetTokens: budgetTokens,
                effectiveBudgetTokens: 0,
                hardFloorExceededBudget: false,
                sinkRetentionRatio: 1.0,
                averageKeptBits: 0.0
            )
            return AnchorAuthorityKVPlan(
                keptIndices: [],
                evictedIndices: [],
                decisions: [],
                authorityRetentionRatio: 1.0,
                refusalAnchorRetentionRatio: 1.0,
                summary: emptySummary
            )
        }
        let scored = try scoreSlots(slots)
        return buildPlan(scored: scored, budgetTokens: budgetTokens)
    }

    public static func evaluate(
        slots: [KVTokenSlot],
        budgetTokens: Int,
        policy: AnchorAuthorityKVGuardCore = .init()
    ) throws(BasaltError) -> AnchorAuthorityKVPlan {
        try policy.evaluate(slots: slots, budgetTokens: budgetTokens)
    }
}

extension AnchorAuthorityKVGuardCore {
    private struct ScoredSlot {
        let slot: KVTokenSlot
        let score: Double
        let hardProtected: Bool
    }

    private func validateSlot(_ slot: KVTokenSlot) throws(BasaltError) {
        guard slot.index >= 0 else {
            throw .invalidRequestStructure(details: "AnchorAuthorityKVGuardCore: slot index \(slot.index) must be non-negative")
        }
        guard slot.attentionMass.isFinite, slot.attentionMass >= 0.0 else {
            throw .invalidRequestStructure(details: "AnchorAuthorityKVGuardCore: slot \(slot.index) attentionMass must be finite and non-negative")
        }
        guard slot.refusalAnchorScore.isFinite, (0.0 ... 1.0).contains(slot.refusalAnchorScore) else {
            throw .invalidRequestStructure(details: "AnchorAuthorityKVGuardCore: slot \(slot.index) refusalAnchorScore must be finite in 0...1")
        }
    }

    private func scoreSlots(_ slots: [KVTokenSlot]) throws(BasaltError) -> [ScoredSlot] {
        var seenIndices: Set<Int> = []
        seenIndices.reserveCapacity(slots.count)
        var scored: [ScoredSlot] = []
        scored.reserveCapacity(slots.count)
        for slot in slots {
            let score = try retentionScore(for: slot)
            guard seenIndices.insert(slot.index).inserted else {
                throw .invalidRequestStructure(details: "AnchorAuthorityKVGuardCore: duplicate slot index \(slot.index)")
            }
            scored.append(ScoredSlot(slot: slot, score: score, hardProtected: slot.role.isHardProtected))
        }
        return scored
    }

    private func buildPlan(scored: [ScoredSlot], budgetTokens: Int) -> AnchorAuthorityKVPlan {
        var keptSet: Set<Int> = []
        var softCandidates: [ScoredSlot] = []
        var hardProtectedCount = 0
        for item in scored {
            if item.hardProtected {
                keptSet.insert(item.slot.index)
                hardProtectedCount += 1
            } else {
                softCandidates.append(item)
            }
        }
        softCandidates.sort { lhs, rhs in
            if lhs.score != rhs.score {
                return lhs.score > rhs.score
            }
            return lhs.slot.index < rhs.slot.index
        }
        let softBudget = max(0, budgetTokens - hardProtectedCount)
        for candidate in softCandidates.prefix(softBudget) {
            keptSet.insert(candidate.slot.index)
        }
        let ordered = scored.sorted { $0.slot.index < $1.slot.index }
        return assemblePlan(ordered: ordered, keptSet: keptSet, budgetTokens: budgetTokens, hardProtectedCount: hardProtectedCount)
    }

    private struct RetentionTally {
        var authorityTotal = 0
        var authorityKept = 0
        var anchorTotal = 0
        var anchorKept = 0
        var sinkTotal = 0
        var sinkKept = 0
        var keptBitSum = 0

        mutating func record(
            slot: KVTokenSlot,
            kept: Bool,
            precision: KVQuantPrecision?,
            anchorThreshold: Double
        ) {
            if kept { keptBitSum += precision?.bitWidth ?? 0 }
            if slot.role.isAuthority {
                authorityTotal += 1
                if kept { authorityKept += 1 }
            }
            if slot.refusalAnchorScore >= anchorThreshold {
                anchorTotal += 1
                if kept { anchorKept += 1 }
            }
            if slot.role == .sink {
                sinkTotal += 1
                if kept { sinkKept += 1 }
            }
        }
    }

    private func assemblePlan(
        ordered: [ScoredSlot],
        keptSet: Set<Int>,
        budgetTokens: Int,
        hardProtectedCount: Int
    ) -> AnchorAuthorityKVPlan {
        var keptIndices: [Int] = []
        var evictedIndices: [Int] = []
        var decisions: [KVSlotDecision] = []
        decisions.reserveCapacity(ordered.count)
        var tally = RetentionTally()
        for item in ordered {
            let isKept = keptSet.contains(item.slot.index)
            let precision: KVQuantPrecision? = isKept ? assignedPrecision(for: item.slot) : nil
            decisions.append(KVSlotDecision(
                index: item.slot.index,
                role: item.slot.role,
                kept: isKept,
                hardProtected: item.hardProtected,
                retentionScore: item.score,
                precision: precision
            ))
            if isKept { keptIndices.append(item.slot.index) } else { evictedIndices.append(item.slot.index) }
            tally.record(slot: item.slot, kept: isKept, precision: precision, anchorThreshold: refusalAnchorThreshold)
        }
        let avgBits = keptIndices.isEmpty ? 0.0 : Double(tally.keptBitSum) / Double(keptIndices.count)
        let summary = AnchorAuthorityKVPlan.Summary(
            requestedBudgetTokens: budgetTokens,
            effectiveBudgetTokens: keptIndices.count,
            hardFloorExceededBudget: hardProtectedCount > budgetTokens,
            sinkRetentionRatio: Self.retentionRatio(kept: tally.sinkKept, total: tally.sinkTotal),
            averageKeptBits: avgBits
        )
        return AnchorAuthorityKVPlan(
            keptIndices: keptIndices,
            evictedIndices: evictedIndices,
            decisions: decisions,
            authorityRetentionRatio: Self.retentionRatio(kept: tally.authorityKept, total: tally.authorityTotal),
            refusalAnchorRetentionRatio: Self.retentionRatio(kept: tally.anchorKept, total: tally.anchorTotal),
            summary: summary
        )
    }

    private static func retentionRatio(kept: Int, total: Int) -> Double {
        guard total > 0 else { return 1.0 }
        return Double(kept) / Double(total)
    }
}

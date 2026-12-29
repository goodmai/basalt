import Foundation

public struct ComposeSelfEvolutionSpec: Sendable, Codable, Equatable {
    public static let validStrategies: Set<String> = ["selfwrite", "sia", "dgm", "metaskill_evolve", "r2_flow"]

    public var strategy: String
    public var maxWeightDeltaNorm: Double? = nil
    public var alternatingHarnessWeightRatio: Double? = nil
    public var archiveMaxLineages: Int? = nil
    public var visitCoolingExponent: Double? = nil
    public var canonicalizeSkillDag: Bool? = nil
    public var maxRounds: Int? = nil

    public init(strategy: String = "selfwrite", maxRounds: Int? = nil) {
        self.strategy = strategy
        self.maxRounds = maxRounds
    }

    public enum CodingKeys: String, CodingKey {
        case strategy
        case maxWeightDeltaNorm = "max_weight_delta_norm"
        case alternatingHarnessWeightRatio = "alternating_harness_weight_ratio"
        case archiveMaxLineages = "archive_max_lineages"
        case visitCoolingExponent = "visit_cooling_exponent"
        case canonicalizeSkillDag = "canonicalize_skill_dag"
        case maxRounds = "max_rounds"
    }

    public var issues: [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if !Self.validStrategies.contains(strategy) {
            out.append(ComposeSpec.Issue("self_evolution.strategy", "must be selfwrite, sia, dgm, metaskill_evolve or r2_flow"))
        }
        return out + numericBoundIssues + discreteBoundIssues
    }

    private var numericBoundIssues: [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if let norm = maxWeightDeltaNorm, !norm.isFinite || norm <= 0 {
            out.append(ComposeSpec.Issue("self_evolution.max_weight_delta_norm", "must be a finite number greater than 0"))
        }
        if let ratio = alternatingHarnessWeightRatio, !ratio.isFinite || ratio <= 0 || ratio > 1 {
            out.append(ComposeSpec.Issue("self_evolution.alternating_harness_weight_ratio", "must be a finite number in (0, 1]"))
        }
        if let exponent = visitCoolingExponent, !exponent.isFinite || exponent < 0 {
            out.append(ComposeSpec.Issue("self_evolution.visit_cooling_exponent", "must be a finite number >= 0"))
        }
        return out
    }

    private var discreteBoundIssues: [ComposeSpec.Issue] {
        var out: [ComposeSpec.Issue] = []
        if let cap = archiveMaxLineages, cap < 1 {
            out.append(ComposeSpec.Issue("self_evolution.archive_max_lineages", "must be at least 1"))
        }
        if let rounds = maxRounds, rounds < 1 {
            out.append(ComposeSpec.Issue("self_evolution.max_rounds", "must be at least 1"))
        }
        return out
    }
}

public struct SelfWriteRollbackReceipt: Sendable, Codable, Equatable {
    public enum Reason: String, Sendable, Codable, Equatable {
        case nonFiniteInput = "non_finite_input"
        case nonFiniteOutput = "non_finite_output"
        case shapeMismatch = "shape_mismatch"
        case invalidNormBound = "invalid_norm_bound"
        case normExceededClipped = "norm_exceeded_clipped"
    }

    public let reason: Reason
    public let originalWeights: [Double]
    public let proposedNorm: Double?
    public let maxNorm: Double?
    public let wasReverted: Bool

    public init(reason: Reason, originalWeights: [Double], proposedNorm: Double?, maxNorm: Double?, wasReverted: Bool) {
        (self.reason, self.originalWeights, self.proposedNorm, self.maxNorm, self.wasReverted) = (reason, originalWeights, proposedNorm, maxNorm, wasReverted)
    }

    public enum CodingKeys: String, CodingKey {
        case reason
        case originalWeights = "original_weights"
        case proposedNorm = "proposed_norm"
        case maxNorm = "max_norm"
        case wasReverted = "was_reverted"
    }
}

public struct SelfWriteResult: Sendable, Equatable {
    public let weights: [Double]
    public let appliedDelta: [Double]
    public let proposedNorm: Double
    public let appliedNorm: Double
    public let relativeNorm: Double
    public let rollbackReceipt: SelfWriteRollbackReceipt?

    public init(weights: [Double], appliedDelta: [Double], proposedNorm: Double, appliedNorm: Double, relativeNorm: Double, rollbackReceipt: SelfWriteRollbackReceipt?) {
        (self.weights, self.appliedDelta, self.proposedNorm, self.appliedNorm, self.relativeNorm, self.rollbackReceipt) = (weights, appliedDelta, proposedNorm, appliedNorm, relativeNorm, rollbackReceipt)
    }

    public var wasClipped: Bool { rollbackReceipt?.reason == .normExceededClipped }
    public var rolledBack: Bool { rollbackReceipt?.wasReverted == true }
    public var scaleFactor: Double {
        if rolledBack { return 0.0 }
        guard wasClipped, proposedNorm.isFinite, proposedNorm > 0 else { return 1.0 }
        return appliedNorm / proposedNorm
    }
}

public enum SIAPhase: String, Sendable, Codable, Equatable {
    case harness = "harness"
    case weightsAndHarness = "weights_and_harness"
}

public struct DGMLineage: Sendable, Codable, Equatable {
    public let id: String
    public let parentID: String?
    public let empiricalScore: Double
    public let childrenCount: Int
    public let verified: Bool
    public let novelFeatures: Double

    public init(id: String, parentID: String? = nil, empiricalScore: Double, childrenCount: Int = 0, verified: Bool = true, novelFeatures: Double = 0.0) {
        (self.id, self.parentID, self.empiricalScore, self.childrenCount, self.verified, self.novelFeatures) = (id, parentID, empiricalScore, childrenCount, verified, novelFeatures)
    }

    public enum CodingKeys: String, CodingKey {
        case id, verified
        case parentID = "parent_id"
        case empiricalScore = "empirical_score"
        case childrenCount = "children_count"
        case novelFeatures = "novel_features"
    }
}

public struct MetaSkillBranch: Sendable, Codable, Equatable {
    public let id: String
    public let meanReward: Double
    public let visits: Int
    public let metaProductivity: Double

    public init(id: String, meanReward: Double, visits: Int = 0, metaProductivity: Double = 0.0) {
        (self.id, self.meanReward, self.visits, self.metaProductivity) = (id, meanReward, visits, metaProductivity)
    }

    public enum CodingKeys: String, CodingKey {
        case id, visits
        case meanReward = "mean_reward"
        case metaProductivity = "meta_productivity"
    }
}

public enum RoleEntropyRegime: String, Sendable, Codable, Equatable {
    case empty = "empty"
    case collapsed = "collapsed"
    case organized = "organized"
    case unstructured = "unstructured"
}

public struct RoleEntropyReport: Sendable, Codable, Equatable {
    public let entropyBits: Double
    public let normalizedEntropy: Double
    public let distinctRoles: Int
    public let regime: RoleEntropyRegime
    public let passesInformationCondition: Bool

    public init(entropyBits: Double, normalizedEntropy: Double, distinctRoles: Int, regime: RoleEntropyRegime, passesInformationCondition: Bool) {
        (self.entropyBits, self.normalizedEntropy, self.distinctRoles, self.regime, self.passesInformationCondition) = (entropyBits, normalizedEntropy, distinctRoles, regime, passesInformationCondition)
    }

    public enum CodingKeys: String, CodingKey {
        case regime
        case entropyBits = "entropy_bits"
        case normalizedEntropy = "normalized_entropy"
        case distinctRoles = "distinct_roles"
        case passesInformationCondition = "passes_information_condition"
    }
}

public enum ComposeSelfEvolutionCore: Sendable {
    public static func applyBoundedSelfWrite(weights: [Double], proposedDelta: [Double], maxNorm: Double) -> SelfWriteResult {
        if let rejected = validateSelfWriteInputs(weights: weights, proposedDelta: proposedDelta, maxNorm: maxNorm) { return rejected }
        let baseNorm = frobeniusNorm(weights), deltaNorm = frobeniusNorm(proposedDelta)
        let clipped = deltaNorm > maxNorm
        let scale = clipped ? (maxNorm / deltaNorm) : 1.0
        guard let (appliedDelta, updated) = applyScaledDelta(weights: weights, delta: proposedDelta, scale: scale) else {
            return revertedSelfWrite(weights: weights, proposedNorm: deltaNorm, maxNorm: maxNorm, reason: .nonFiniteOutput)
        }
        let appliedNorm = frobeniusNorm(appliedDelta)
        let receipt = clipped ? SelfWriteRollbackReceipt(reason: .normExceededClipped, originalWeights: weights, proposedNorm: deltaNorm, maxNorm: maxNorm, wasReverted: false) : nil
        return SelfWriteResult(weights: updated, appliedDelta: appliedDelta, proposedNorm: deltaNorm, appliedNorm: appliedNorm, relativeNorm: appliedNorm / max(baseNorm, 1e-12), rollbackReceipt: receipt)
    }

    public static func planSIACycle(round: Int, ratio: Double) -> SIAPhase {
        guard ratio.isFinite, ratio > 0 else { return .weightsAndHarness }
        if ratio >= 1.0 { return .harness }
        let step = Double(max(0, round))
        let eps = min(1e-12, ratio * 1e-6)
        let previous = step == 0.0 ? 0.0 : Foundation.ceil(step * ratio - eps)
        let current = Foundation.ceil((step + 1.0) * ratio - eps)
        return current > previous ? .harness : .weightsAndHarness
    }

    private static func validateSelfWriteInputs(weights: [Double], proposedDelta: [Double], maxNorm: Double) -> SelfWriteResult? {
        if weights.count != proposedDelta.count {
            return revertedSelfWrite(weights: weights, proposedNorm: .nan, maxNorm: maxNorm, reason: .shapeMismatch)
        }
        let deltaNorm = frobeniusNorm(proposedDelta)
        if !maxNorm.isFinite || maxNorm <= 0 {
            return revertedSelfWrite(weights: weights, proposedNorm: deltaNorm, maxNorm: maxNorm, reason: .invalidNormBound)
        }
        if !frobeniusNorm(weights).isFinite || !deltaNorm.isFinite {
            return revertedSelfWrite(weights: weights, proposedNorm: deltaNorm, maxNorm: maxNorm, reason: .nonFiniteInput)
        }
        return nil
    }

    private static func applyScaledDelta(weights: [Double], delta: [Double], scale: Double) -> ([Double], [Double])? {
        var appliedDelta: [Double] = [], updated: [Double] = []
        appliedDelta.reserveCapacity(weights.count)
        updated.reserveCapacity(weights.count)
        for index in weights.indices {
            let step = delta[index] * scale, next = weights[index] + step
            if !step.isFinite || !next.isFinite { return nil }
            appliedDelta.append(step)
            updated.append(next)
        }
        return (appliedDelta, updated)
    }

    private static func revertedSelfWrite(weights: [Double], proposedNorm: Double, maxNorm: Double, reason: SelfWriteRollbackReceipt.Reason) -> SelfWriteResult {
        let receipt = SelfWriteRollbackReceipt(reason: reason, originalWeights: weights, proposedNorm: proposedNorm.isFinite ? proposedNorm : nil, maxNorm: maxNorm.isFinite ? maxNorm : nil, wasReverted: true)
        return SelfWriteResult(weights: weights, appliedDelta: Array(repeating: 0.0, count: weights.count), proposedNorm: proposedNorm, appliedNorm: 0.0, relativeNorm: 0.0, rollbackReceipt: receipt)
    }

    private static func frobeniusNorm(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0.0 }
        var maxAbs = 0.0
        for value in values {
            if !value.isFinite { return .nan }
            maxAbs = max(maxAbs, abs(value))
        }
        if maxAbs == 0.0 { return 0.0 }
        var sumSquares = 0.0
        for value in values {
            let scaled = value / maxAbs
            sumSquares += scaled * scaled
        }
        return maxAbs * sumSquares.squareRoot()
    }
}

extension ComposeSelfEvolutionCore {
    public static func dgmSelectionWeights(archive: [DGMLineage]) -> [Double] {
        let eligible = archive.indices.filter {
            let item = archive[$0]
            return item.verified && item.empiricalScore.isFinite && item.novelFeatures.isFinite
        }
        guard !eligible.isEmpty else { return Array(repeating: 0.0, count: archive.count) }
        let stats = scoreStats(archive: archive, indices: eligible)
        var raw = Array(repeating: 0.0, count: archive.count)
        var total = 0.0
        for index in eligible {
            let weight = lineageWeight(archive[index], mean: stats.mean, span: stats.span)
            raw[index] = weight
            total += weight
        }
        guard total > 0, total.isFinite else {
            var uniform = Array(repeating: 0.0, count: archive.count)
            let share = 1.0 / Double(eligible.count)
            for index in eligible { uniform[index] = share }
            return uniform
        }
        return raw.map { $0 / total }
    }

    public static func selectDGMArchiveParent(archive: [DGMLineage], seed: UInt64) -> DGMLineage? {
        let weights = dgmSelectionWeights(archive: archive)
        let target = splitMix64Unit(seed)
        var cumulative = 0.0
        var fallback: DGMLineage?
        for index in archive.indices where weights[index] > 0 {
            fallback = archive[index]
            cumulative += weights[index]
            if cumulative > target { return archive[index] }
        }
        return fallback
    }

    private static func scoreStats(archive: [DGMLineage], indices: [Int]) -> (mean: Double, span: Double) {
        var sum = 0.0, low = Double.infinity, high = -Double.infinity
        for index in indices {
            let score = archive[index].empiricalScore
            sum += score
            low = min(low, score)
            high = max(high, score)
        }
        return (sum / Double(indices.count), max(1.0, high - low))
    }

    private static func lineageWeight(_ lineage: DGMLineage, mean: Double, span: Double) -> Double {
        let normalized = (lineage.empiricalScore - mean) / span
        let scoreFactor = 1.0 / (1.0 + Foundation.exp(-4.0 * normalized))
        let diversityFactor = (1.0 + max(0.0, lineage.novelFeatures)) / (1.0 + Double(max(0, lineage.childrenCount)))
        return scoreFactor * diversityFactor
    }

    private static func splitMix64Unit(_ seed: UInt64) -> Double {
        var state = seed &+ 0x9E37_79B9_7F4A_7C15
        state = (state ^ (state >> 30)) &* 0xBF58_476D_1CE4_E5B9
        state = (state ^ (state >> 27)) &* 0x94D0_49BB_1331_11EB
        state ^= state >> 31
        return Double(state >> 11) / Double(UInt64(1) << 53)
    }
}

extension ComposeSelfEvolutionCore {
    public static func metaSkillBranchScore(_ branch: MetaSkillBranch, coolingExponent: Double = 1.0) -> Double? {
        guard coolingExponent.isFinite, coolingExponent >= 0, branch.meanReward.isFinite else { return nil }
        let denominator = Foundation.pow(Double(max(0, branch.visits)) + 1.0, coolingExponent)
        guard !denominator.isNaN, denominator > 0 else { return nil }
        let score = branch.meanReward / denominator
        return score.isFinite ? score : nil
    }

    public static func selectMetaSkillBranch(branches: [MetaSkillBranch], coolingExponent: Double = 1.0) -> Int? {
        guard coolingExponent.isFinite, coolingExponent >= 0 else { return nil }
        var bestIndex: Int?
        var bestScore = -Double.infinity
        var bestVisits = Int.max
        for index in branches.indices {
            guard let score = metaSkillBranchScore(branches[index], coolingExponent: coolingExponent) else { continue }
            let visits = max(0, branches[index].visits)
            if bestIndex == nil || score > bestScore || (score == bestScore && visits < bestVisits) {
                (bestIndex, bestScore, bestVisits) = (index, score, visits)
            }
        }
        return bestIndex
    }

    public static func canonicalizeR2FlowDAG(steps: [String], commutingPairs: [(String, String)]) -> [String] {
        guard steps.count > 1 else { return steps }
        let commuting = buildCommutingLookup(commutingPairs)
        guard !commuting.isEmpty else { return steps }
        let dag = buildPrecedenceDAG(steps: steps, commuting: commuting)
        var inDegree = dag.inDegree
        var available = steps.indices.filter { inDegree[$0] == 0 }
        var result: [String] = []
        result.reserveCapacity(steps.count)
        while !available.isEmpty {
            let node = available.remove(at: minLexicographicPosition(in: available, steps: steps))
            result.append(steps[node])
            for next in dag.outgoing[node] {
                inDegree[next] -= 1
                if inDegree[next] == 0 { available.append(next) }
            }
        }
        return result
    }

    public static func evaluateStochasticRoleEntropy(roleAssignments: [String], minNormalizedEntropy: Double = 0.25, maxNormalizedEntropy: Double = 0.95) -> RoleEntropyReport {
        guard !roleAssignments.isEmpty else {
            return RoleEntropyReport(entropyBits: 0.0, normalizedEntropy: 0.0, distinctRoles: 0, regime: .empty, passesInformationCondition: false)
        }
        var counts: [String: Int] = [:]
        for role in roleAssignments { counts[role, default: 0] += 1 }
        let total = Double(roleAssignments.count)
        var entropyBits = 0.0
        for count in counts.values {
            let probability = Double(count) / total
            entropyBits -= probability * Foundation.log2(probability)
        }
        let distinct = counts.count
        let maxBits = distinct > 1 ? Foundation.log2(Double(distinct)) : 0.0
        let normalized = maxBits > 0 ? min(1.0, max(0.0, entropyBits / maxBits)) : 0.0
        let classified = classifyRoleEntropy(distinctRoles: distinct, normalizedEntropy: normalized, minBound: minNormalizedEntropy, maxBound: maxNormalizedEntropy)
        return RoleEntropyReport(entropyBits: max(0.0, entropyBits), normalizedEntropy: normalized, distinctRoles: distinct, regime: classified.regime, passesInformationCondition: classified.passes)
    }

    private struct OrderedSkillPair: Hashable, Sendable {
        let first: String
        let second: String
        init(_ lhs: String, _ rhs: String) { (first, second) = lhs <= rhs ? (lhs, rhs) : (rhs, lhs) }
    }

    private static func buildCommutingLookup(_ pairs: [(String, String)]) -> Set<OrderedSkillPair> {
        var lookup: Set<OrderedSkillPair> = []
        lookup.reserveCapacity(pairs.count)
        for (lhs, rhs) in pairs where lhs != rhs { lookup.insert(OrderedSkillPair(lhs, rhs)) }
        return lookup
    }

    private static func buildPrecedenceDAG(steps: [String], commuting: Set<OrderedSkillPair>) -> (outgoing: [[Int]], inDegree: [Int]) {
        let count = steps.count
        var outgoing = Array(repeating: [Int](), count: count)
        var inDegree = Array(repeating: 0, count: count)
        for earlier in 0 ..< count {
            for later in (earlier + 1) ..< count where !commuting.contains(OrderedSkillPair(steps[earlier], steps[later])) {
                outgoing[earlier].append(later)
                inDegree[later] += 1
            }
        }
        return (outgoing, inDegree)
    }

    private static func minLexicographicPosition(in available: [Int], steps: [String]) -> Int {
        var bestPos = 0
        for pos in 1 ..< available.count {
            let candidate = available[pos], current = available[bestPos]
            if steps[candidate] < steps[current] || (steps[candidate] == steps[current] && candidate < current) { bestPos = pos }
        }
        return bestPos
    }

    private static func areEntropyBoundsValid(minBound: Double, maxBound: Double) -> Bool {
        minBound.isFinite && maxBound.isFinite && minBound >= 0.0 && maxBound <= 1.0 && minBound <= maxBound
    }

    private static func classifyRoleEntropy(distinctRoles: Int, normalizedEntropy: Double, minBound: Double, maxBound: Double) -> (regime: RoleEntropyRegime, passes: Bool) {
        if distinctRoles <= 1 { return (.collapsed, false) }
        guard areEntropyBoundsValid(minBound: minBound, maxBound: maxBound) else { return (.unstructured, false) }
        if normalizedEntropy < minBound { return (.collapsed, false) }
        if normalizedEntropy > maxBound { return (.unstructured, false) }
        return (.organized, true)
    }
}

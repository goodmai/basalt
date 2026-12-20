import Foundation

public struct PHOTONWeaverConfig: Codable, Sendable, Equatable, Hashable {
    public static let maximumNodes = DynamicTreeTopology.maximumNodes

    public var maxNodes: Int
    public var topKPerSlot: Int
    public var maxBranchingPerParent: Int
    public var maxDepth: Int?
    public var edgeTemperature: Float
    public var minEdgeLogProb: Float
    public var useMetalLinearizer: Bool
    public var prngSeed: UInt64?

    enum CodingKeys: String, CodingKey {
        case maxNodes = "max_nodes"
        case topKPerSlot = "top_k_per_slot"
        case maxBranchingPerParent = "max_branching_per_parent"
        case maxDepth = "max_depth"
        case edgeTemperature = "edge_temperature"
        case minEdgeLogProb = "min_edge_log_prob"
        case useMetalLinearizer = "use_metal_linearizer"
        case prngSeed = "prng_seed"
    }

    public init(
        maxNodes: Int = 16,
        topKPerSlot: Int = 4,
        maxBranchingPerParent: Int = 3,
        maxDepth: Int? = nil,
        edgeTemperature: Float = 1.0,
        minEdgeLogProb: Float = -12.0
    ) {
        self.maxNodes = maxNodes
        self.topKPerSlot = topKPerSlot
        self.maxBranchingPerParent = maxBranchingPerParent
        self.maxDepth = maxDepth
        self.edgeTemperature = edgeTemperature
        self.minEdgeLogProb = minEdgeLogProb
        self.useMetalLinearizer = true
        self.prngSeed = nil
    }

    public func validated() throws(BasaltError) -> PHOTONWeaverConfig {
        guard (1 ... Self.maximumNodes).contains(maxNodes) else {
            throw .modelConfigurationInvalid(
                path: "photon_weaver",
                reason: "max_nodes (\(maxNodes)) must be in 1...\(Self.maximumNodes)"
            )
        }
        guard (1 ... 16).contains(topKPerSlot) else {
            throw .modelConfigurationInvalid(
                path: "photon_weaver",
                reason: "top_k_per_slot (\(topKPerSlot)) must be in 1...16"
            )
        }
        guard (1 ... 8).contains(maxBranchingPerParent) else {
            throw .modelConfigurationInvalid(
                path: "photon_weaver",
                reason: "max_branching_per_parent (\(maxBranchingPerParent)) must be in 1...8"
            )
        }
        if let maxDepth, maxDepth < 0 {
            throw .modelConfigurationInvalid(
                path: "photon_weaver",
                reason: "max_depth (\(maxDepth)) must be >= 0"
            )
        }
        guard edgeTemperature.isFinite, edgeTemperature > 0 else {
            throw .modelConfigurationInvalid(
                path: "photon_weaver",
                reason: "edge_temperature (\(edgeTemperature)) must be finite and > 0"
            )
        }
        guard minEdgeLogProb.isFinite, minEdgeLogProb <= 0 else {
            throw .modelConfigurationInvalid(
                path: "photon_weaver",
                reason: "min_edge_log_prob (\(minEdgeLogProb)) must be finite and <= 0"
            )
        }
        return self
    }
}

public struct PHOTONWeaverMarginalCandidate: Sendable, Equatable, Hashable {
    public let tokenID: Int
    public let logProbability: Float
    public let rank: Int

    public init(tokenID: Int, logProbability: Float, rank: Int) {
        self.tokenID = tokenID
        self.logProbability = logProbability
        self.rank = rank
    }
}

public struct PHOTONWeaverCandidateSlot: Sendable, Equatable, Hashable {
    public let tokenID: Int
    public let parentSlot: Int
    public let depth: Int
    public let edgeLogProb: Float
    public let rank: Int
    public let valid: Bool

    public init(
        tokenID: Int,
        parentSlot: Int,
        depth: Int,
        edgeLogProb: Float,
        rank: Int = 0,
        valid: Bool = true
    ) {
        self.tokenID = tokenID
        self.parentSlot = parentSlot
        self.depth = depth
        self.edgeLogProb = edgeLogProb
        self.rank = rank
        self.valid = valid
    }
}

public struct PHOTONWeaverTreeBudget: Sendable, Equatable, Hashable {
    public let remainingCapacity: Int
    public let maxDepth: Int
    public let nodeBudget: Int
    public let maxBranching: Int

    public init(
        remainingCapacity: Int,
        maxDepth: Int,
        nodeBudget: Int,
        maxBranching: Int
    ) {
        self.remainingCapacity = remainingCapacity
        self.maxDepth = maxDepth
        self.nodeBudget = nodeBudget
        self.maxBranching = maxBranching
    }
}

public enum PHOTONWeaverCore {
    public static func computeBudget(
        config: PHOTONWeaverConfig,
        remainingCapacity: Int,
        availableSlots: Int
    ) -> PHOTONWeaverTreeBudget {
        let safeRemaining = Swift.max(1, remainingCapacity)
        let chunkMaxDepth = safeRemaining - 1
        let slotBoundedDepth = Swift.min(chunkMaxDepth, Swift.max(0, availableSlots))
        let resolvedMaxDepth = config.maxDepth.map { Swift.min(slotBoundedDepth, Swift.max(0, $0)) } ?? slotBoundedDepth
        let clampedNodes = Swift.min(Swift.max(1, config.maxNodes), PHOTONWeaverConfig.maximumNodes)
        let nodeBudget = resolvedMaxDepth == 0 ? 1 : clampedNodes
        let branching = Swift.min(Swift.max(1, config.maxBranchingPerParent), Swift.max(1, config.topKPerSlot))
        return PHOTONWeaverTreeBudget(
            remainingCapacity: safeRemaining,
            maxDepth: resolvedMaxDepth,
            nodeBudget: nodeBudget,
            maxBranching: branching
        )
    }

    public static func extractTopKMarginals(
        logitsRows: [[Float]],
        topK: Int,
        temperature: Float = 1.0
    ) -> [[PHOTONWeaverMarginalCandidate]] {
        logitsRows.map { row in
            topKMarginalRow(logits: row, topK: topK, temperature: temperature)
        }
    }

    public static func topKMarginalRow(
        logits: [Float],
        topK: Int,
        temperature: Float = 1.0
    ) -> [PHOTONWeaverMarginalCandidate] {
        guard !logits.isEmpty else { return [] }
        let safeTemp = temperature.isFinite && temperature > 0 ? temperature : 1.0
        let k = Swift.min(Swift.max(1, topK), logits.count)
        let scaled = logits.map { val -> Float in
            val.isFinite ? (val / safeTemp) : -Float.infinity
        }
        let maxVal = scaled.max() ?? 0
        guard maxVal.isFinite else {
            let uniformLP = -Foundation.log(Float(logits.count))
            return (0 ..< k).map { PHOTONWeaverMarginalCandidate(tokenID: $0, logProbability: uniformLP, rank: $0) }
        }
        var sumExp: Double = 0
        for value in scaled where value.isFinite {
            sumExp += Foundation.exp(Double(value - maxVal))
        }
        let logNorm = Float(Double(maxVal) + Foundation.log(Swift.max(sumExp, Double.leastNormalMagnitude)))
        var pairs: [(token: Int, lp: Float)] = []
        pairs.reserveCapacity(logits.count)
        for (idx, value) in scaled.enumerated() {
            let lp = value.isFinite ? (value - logNorm) : -1e9
            pairs.append((idx, lp))
        }
        pairs.sort { lhs, rhs in
            if lhs.lp != rhs.lp { return lhs.lp > rhs.lp }
            return lhs.token < rhs.token
        }
        return pairs.prefix(k).enumerated().map { rank, item in
            PHOTONWeaverMarginalCandidate(tokenID: item.token, logProbability: item.lp, rank: rank)
        }
    }
}

extension PHOTONWeaverCore {
    public static func buildCandidateSlots(
        rootToken: Int,
        stepCandidates: [[PHOTONWeaverMarginalCandidate]],
        budget: PHOTONWeaverTreeBudget,
        maxSlots: Int = 512
    ) -> [PHOTONWeaverCandidateSlot] {
        let clampedLimit = Swift.max(1, maxSlots)
        var slots: [PHOTONWeaverCandidateSlot] = [
            PHOTONWeaverCandidateSlot(tokenID: rootToken, parentSlot: -1, depth: 0, edgeLogProb: 0.0, rank: 0, valid: true),
        ]
        guard budget.maxDepth > 0, !stepCandidates.isEmpty else {
            return slots
        }
        var cumulativeScores: [Float] = [0.0]
        var frontier: [Int] = [0]
        let depthLimit = Swift.min(budget.maxDepth, stepCandidates.count)
        for depth in 1 ... depthLimit {
            let deduped = uniqueCandidates(stepCandidates[depth - 1], limit: budget.maxBranching)
            guard !deduped.isEmpty, !frontier.isEmpty else { break }
            var nextFrontier: [Int] = []
            for parent in frontier {
                for cand in deduped {
                    guard slots.count < clampedLimit else { break }
                    let slotIdx = slots.count
                    slots.append(PHOTONWeaverCandidateSlot(
                        tokenID: cand.tokenID,
                        parentSlot: parent,
                        depth: depth,
                        edgeLogProb: cand.logProbability,
                        rank: cand.rank,
                        valid: true
                    ))
                    cumulativeScores.append(cumulativeScores[parent] + cand.logProbability)
                    nextFrontier.append(slotIdx)
                }
                if slots.count >= clampedLimit { break }
            }
            nextFrontier.sort { lhs, rhs in
                if cumulativeScores[lhs] != cumulativeScores[rhs] {
                    return cumulativeScores[lhs] > cumulativeScores[rhs]
                }
                return lhs < rhs
            }
            frontier = Array(nextFrontier.prefix(budget.nodeBudget))
        }
        return slots
    }

    public static func normalizeSiblingEdgeLogProbs(
        slots: [PHOTONWeaverCandidateSlot],
        rawScores: [Float],
        edgeTemperature: Float = 1.0,
        minEdgeLogProb: Float = -12.0
    ) -> [Float] {
        guard !slots.isEmpty else { return [] }
        let safeTemp = edgeTemperature.isFinite && edgeTemperature > 0 ? edgeTemperature : 1.0
        let floorLP = minEdgeLogProb.isFinite && minEdgeLogProb <= 0 ? minEdgeLogProb : -12.0
        var out = Array(repeating: Float(0), count: slots.count)
        var childrenByParent: [Int: [Int]] = [:]
        for idx in 1 ..< slots.count where slots[idx].valid {
            childrenByParent[slots[idx].parentSlot, default: []].append(idx)
        }
        for (_, childIndices) in childrenByParent {
            let scaled = childIndices.map { idx -> Float in
                let raw = idx < rawScores.count ? rawScores[idx] : slots[idx].edgeLogProb
                return raw.isFinite ? (raw / safeTemp) : floorLP
            }
            let maxVal = scaled.max() ?? 0
            var sumExp: Double = 0
            for val in scaled {
                sumExp += Foundation.exp(Double(val - maxVal))
            }
            let logNorm = Float(Double(maxVal) + Foundation.log(Swift.max(sumExp, Double.leastNormalMagnitude)))
            for (offset, idx) in childIndices.enumerated() {
                let normalized = scaled[offset] - logNorm
                out[idx] = Swift.min(0, Swift.max(floorLP, normalized))
            }
        }
        return out
    }

    public static func calibratedNodeEdgeLogProbs(
        topology: DynamicTreeTopology,
        slots: [PHOTONWeaverCandidateSlot],
        calibratedScores: [Float]
    ) -> [Float] {
        var slotPaths: [[Int]: Float] = [:]
        slotPaths.reserveCapacity(slots.count)
        var cachedSlotPaths: [[Int]] = []
        cachedSlotPaths.reserveCapacity(slots.count)
        for idx in slots.indices {
            let parent = slots[idx].parentSlot
            let path = (parent >= 0 && parent < cachedSlotPaths.count)
                ? cachedSlotPaths[parent] + [slots[idx].tokenID]
                : [slots[idx].tokenID]
            cachedSlotPaths.append(path)
            let score = idx < calibratedScores.count ? calibratedScores[idx] : slots[idx].edgeLogProb
            slotPaths[path] = score
        }
        var nodePaths: [[Int]] = []
        nodePaths.reserveCapacity(topology.nodeCount)
        var result: [Float] = []
        result.reserveCapacity(topology.nodeCount)
        for node in 0 ..< topology.nodeCount {
            let parent = topology.parentOf[node]
            let path = (parent >= 0 && parent < nodePaths.count)
                ? nodePaths[parent] + [topology.tokens[node]]
                : [topology.tokens[node]]
            nodePaths.append(path)
            result.append(node == 0 ? 0.0 : (slotPaths[path] ?? -1.0))
        }
        return result
    }

    private static func uniqueCandidates(
        _ candidates: [PHOTONWeaverMarginalCandidate],
        limit: Int
    ) -> [PHOTONWeaverMarginalCandidate] {
        var seen = Set<Int>()
        var result: [PHOTONWeaverMarginalCandidate] = []
        result.reserveCapacity(limit)
        for cand in candidates {
            if seen.insert(cand.tokenID).inserted {
                result.append(cand)
                if result.count >= limit { break }
            }
        }
        return result
    }
}

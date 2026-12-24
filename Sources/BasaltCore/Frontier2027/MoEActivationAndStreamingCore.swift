import Foundation

public enum MoEActivationAndStreamingError: Error, Sendable, Equatable {
    case emptyLogits
    case raggedLogits
    case nonFiniteValue
    case invalidTopK
    case invalidBlockExpertCap
    case invalidScalingFactor
    case emptyCandidates
    case invalidRootNode
    case invalidNodeIndex
    case duplicateNodeID(Int)
    case missingParent(nodeID: Int, parentID: Int)
    case invalidMissBudget
    case invalidMaxNodes
    case topologyError(DynamicTreeTopologyError)
    case invalidExpertCount
    case invalidSlotBudget
    case negativeDispatchCount
    case dispatchOverflow
    case invalidSteering(String)
    case invalidBatchWidth
    case invalidDraftBudget
    case invalidWeight
    case duplicateRequestID(UInt64)
}

public struct PhaseMoEConfig: Sendable, Codable, Equatable {
    public let topK: Int
    public let maxBlockExperts: Int
    public let normalizeTopK: Bool
    public let routedScalingFactor: Float

    public init(
        topK: Int,
        maxBlockExperts: Int,
        normalizeTopK: Bool = true,
        routedScalingFactor: Float = 1.0
    ) {
        self.topK = topK
        self.maxBlockExperts = maxBlockExperts
        self.normalizeTopK = normalizeTopK
        self.routedScalingFactor = routedScalingFactor
    }

    public func validate() throws(MoEActivationAndStreamingError) {
        guard topK > 0 else { throw .invalidTopK }
        guard maxBlockExperts > 0 else { throw .invalidBlockExpertCap }
        guard routedScalingFactor.isFinite, routedScalingFactor > 0 else { throw .invalidScalingFactor }
    }
}

public struct PhaseMoEResult: Sendable, Equatable {
    public let allowedExperts: [Int]
    public let indices: [[Int]]
    public let weights: [[Float]]
    public let blockScores: [Float]

    public init(
        allowedExperts: [Int],
        indices: [[Int]],
        weights: [[Float]],
        blockScores: [Float]
    ) {
        self.allowedExperts = allowedExperts
        self.indices = indices
        self.weights = weights
        self.blockScores = blockScores
    }
}

public enum PhaseMoEBlockCap: Sendable {
    public static func route(
        logits: [[Float]],
        config: PhaseMoEConfig
    ) throws(MoEActivationAndStreamingError) -> PhaseMoEResult {
        try config.validate()
        let numExperts = try validateLogits(logits)
        let cap = min(config.maxBlockExperts, numExperts)
        let effectiveTopK = min(config.topK, cap)

        var blockScoresDouble = [Double](repeating: 0.0, count: numExperts)
        for row in logits {
            let probs = stableSoftmax(row)
            for expert in 0 ..< numExperts {
                blockScoresDouble[expert] += probs[expert]
            }
        }

        let allowedExperts = Array(rankedIndices(blockScoresDouble).prefix(cap))
        var allIndices: [[Int]] = []
        var allWeights: [[Float]] = []
        allIndices.reserveCapacity(logits.count)
        allWeights.reserveCapacity(logits.count)

        for row in logits {
            let (rowIdx, rowWeights) = routeRow(
                row: row,
                allowedExperts: allowedExperts,
                effectiveTopK: effectiveTopK,
                config: config
            )
            allIndices.append(rowIdx)
            allWeights.append(rowWeights)
        }

        return PhaseMoEResult(
            allowedExperts: allowedExperts,
            indices: allIndices,
            weights: allWeights,
            blockScores: blockScoresDouble.map { Float($0) }
        )
    }

    private static func validateLogits(_ logits: [[Float]]) throws(MoEActivationAndStreamingError) -> Int {
        guard let first = logits.first, !first.isEmpty else { throw .emptyLogits }
        let width = first.count
        for row in logits {
            guard row.count == width else { throw .raggedLogits }
            for value in row {
                guard value.isFinite else { throw .nonFiniteValue }
            }
        }
        return width
    }

    private static func stableSoftmax(_ values: [Float]) -> [Double] {
        var maxVal = -Double.infinity
        for value in values {
            let dv = Double(value)
            if dv > maxVal { maxVal = dv }
        }
        var exps = [Double](repeating: 0.0, count: values.count)
        var sum = 0.0
        for idx in 0 ..< values.count {
            let e = Foundation.exp(Double(values[idx]) - maxVal)
            exps[idx] = e
            sum += e
        }
        let inv = 1.0 / sum
        return exps.map { $0 * inv }
    }

    private static func routeRow(
        row: [Float],
        allowedExperts: [Int],
        effectiveTopK: Int,
        config: PhaseMoEConfig
    ) -> ([Int], [Float]) {
        let allowedLogits = allowedExperts.map { row[$0] }
        let maskedProbs = stableSoftmax(allowedLogits)
        let localRanked = Array(rankedIndices(maskedProbs).prefix(effectiveTopK))
        let globalIndices = localRanked.map { allowedExperts[$0] }
        var weights = localRanked.map { Float(maskedProbs[$0]) }
        if config.normalizeTopK {
            var sum: Float = 0
            for w in weights { sum += w }
            let inv = 1.0 / (sum + Float(1e-20))
            weights = weights.map { $0 * inv }
        }
        if config.routedScalingFactor != 1.0 {
            weights = weights.map { $0 * config.routedScalingFactor }
        }
        return (globalIndices, weights)
    }

    private static func rankedIndices(_ scores: [Double]) -> [Int] {
        Array(0 ..< scores.count).sorted { lhs, rhs in
            if scores[lhs] != scores[rhs] {
                return scores[lhs] > scores[rhs]
            }
            return lhs < rhs
        }
    }
}

public struct SpecMoECandidate: Sendable, Codable, Equatable {
    public let nodeID: Int
    public let parentID: Int
    public let token: Int
    public let logProbability: Float
    public let requiredExperts: [Int]

    public init(
        nodeID: Int,
        parentID: Int,
        token: Int,
        logProbability: Float,
        requiredExperts: [Int] = []
    ) {
        self.nodeID = nodeID
        self.parentID = parentID
        self.token = token
        self.logProbability = logProbability
        self.requiredExperts = requiredExperts
    }
}

public struct SpecMoEPruneConfig: Sendable, Codable, Equatable {
    public let maxNewExpertMisses: Int
    public let maxNodes: Int

    public init(
        maxNewExpertMisses: Int,
        maxNodes: Int = DynamicTreeTopology.maximumNodes
    ) {
        self.maxNewExpertMisses = maxNewExpertMisses
        self.maxNodes = maxNodes
    }
}

public struct SpecMoEPruneResult: Sendable, Equatable {
    public let topology: DynamicTreeTopology
    public let retainedNodeIDs: [Int]
    public let prunedNodeIDs: [Int]
    public let admittedNewExperts: [Int]

    public init(
        topology: DynamicTreeTopology,
        retainedNodeIDs: [Int],
        prunedNodeIDs: [Int],
        admittedNewExperts: [Int]
    ) {
        self.topology = topology
        self.retainedNodeIDs = retainedNodeIDs
        self.prunedNodeIDs = prunedNodeIDs
        self.admittedNewExperts = admittedNewExperts
    }
}

public enum SpecMoETreePruner: Sendable {
    public static func prune(
        candidates: [SpecMoECandidate],
        residentExperts: Set<Int>,
        config: SpecMoEPruneConfig
    ) throws(MoEActivationAndStreamingError) -> SpecMoEPruneResult {
        guard config.maxNewExpertMisses >= 0 else { throw .invalidMissBudget }
        guard (1 ... DynamicTreeTopology.maximumNodes).contains(config.maxNodes) else { throw .invalidMaxNodes }
        let byID = try indexAndValidate(candidates)
        guard let root = byID[0], root.parentID == -1 else { throw .invalidRootNode }
        try validateTreeLinks(byID)

        var retainedIDs = [0]
        var retainedSet: Set<Int> = [0]
        var covered = residentExperts.union(root.requiredExperts)
        var admittedNew: Set<Int> = []

        while retainedIDs.count < config.maxNodes {
            guard let picked = selectNextCandidate(
                byID: byID,
                retainedSet: retainedSet,
                covered: covered,
                remainingMissBudget: config.maxNewExpertMisses - admittedNew.count
            ) else {
                break
            }
            retainedIDs.append(picked.nodeID)
            retainedSet.insert(picked.nodeID)
            covered.formUnion(picked.newMisses)
            admittedNew.formUnion(picked.newMisses)
        }

        let topology = try buildTopology(retainedIDs: retainedIDs, byID: byID)
        let pruned = byID.keys.filter { !retainedSet.contains($0) }.sorted()
        return SpecMoEPruneResult(
            topology: topology,
            retainedNodeIDs: retainedIDs,
            prunedNodeIDs: pruned,
            admittedNewExperts: admittedNew.sorted()
        )
    }

    private static func indexAndValidate(
        _ candidates: [SpecMoECandidate]
    ) throws(MoEActivationAndStreamingError) -> [Int: SpecMoECandidate] {
        guard !candidates.isEmpty else { throw .emptyCandidates }
        var byID: [Int: SpecMoECandidate] = [:]
        byID.reserveCapacity(candidates.count)
        for candidate in candidates {
            guard candidate.nodeID >= 0 else { throw .invalidNodeIndex }
            guard candidate.logProbability.isFinite else { throw .nonFiniteValue }
            guard candidate.requiredExperts.allSatisfy({ $0 >= 0 }) else { throw .invalidExpertCount }
            guard byID[candidate.nodeID] == nil else { throw .duplicateNodeID(candidate.nodeID) }
            byID[candidate.nodeID] = candidate
        }
        return byID
    }

    private static func validateTreeLinks(
        _ byID: [Int: SpecMoECandidate]
    ) throws(MoEActivationAndStreamingError) {
        let maxSteps = byID.count
        for (id, candidate) in byID where id != 0 {
            guard candidate.parentID >= 0, candidate.parentID != id, byID[candidate.parentID] != nil else {
                throw .missingParent(nodeID: id, parentID: candidate.parentID)
            }
            var cursor = candidate.parentID
            var steps = 0
            while cursor != 0 {
                steps += 1
                guard steps <= maxSteps, let next = byID[cursor] else { throw .invalidRootNode }
                cursor = next.parentID
            }
        }
    }

    private static func selectNextCandidate(
        byID: [Int: SpecMoECandidate],
        retainedSet: Set<Int>,
        covered: Set<Int>,
        remainingMissBudget: Int
    ) -> (nodeID: Int, newMisses: Set<Int>)? {
        var best: (nodeID: Int, score: Float, misses: Set<Int>)?
        for (id, candidate) in byID where !retainedSet.contains(id) && retainedSet.contains(candidate.parentID) {
            let misses = Set(candidate.requiredExperts.filter { !covered.contains($0) })
            guard misses.count <= remainingMissBudget else { continue }
            guard let current = best else {
                best = (id, candidate.logProbability, misses)
                continue
            }
            if isStrictlyBetter(lhs: (id, candidate.logProbability, misses.count), rhs: (current.nodeID, current.score, current.misses.count)) {
                best = (id, candidate.logProbability, misses)
            }
        }
        return best.map { ($0.nodeID, $0.misses) }
    }

    private static func isStrictlyBetter(
        lhs: (nodeID: Int, score: Float, missCount: Int),
        rhs: (nodeID: Int, score: Float, missCount: Int)
    ) -> Bool {
        if lhs.score != rhs.score { return lhs.score > rhs.score }
        if lhs.missCount != rhs.missCount { return lhs.missCount < rhs.missCount }
        return lhs.nodeID < rhs.nodeID
    }

    private static func buildTopology(
        retainedIDs: [Int],
        byID: [Int: SpecMoECandidate]
    ) throws(MoEActivationAndStreamingError) -> DynamicTreeTopology {
        var oldToNew: [Int: Int] = [:]
        oldToNew.reserveCapacity(retainedIDs.count)
        for (newIdx, oldID) in retainedIDs.enumerated() {
            oldToNew[oldID] = newIdx
        }
        var parentOf: [Int] = []
        var tokens: [Int] = []
        parentOf.reserveCapacity(retainedIDs.count)
        tokens.reserveCapacity(retainedIDs.count)
        for (newIdx, oldID) in retainedIDs.enumerated() {
            guard let candidate = byID[oldID] else { throw .invalidNodeIndex }
            if newIdx == 0 {
                parentOf.append(-1)
            } else {
                guard let mappedParent = oldToNew[candidate.parentID] else {
                    throw .missingParent(nodeID: oldID, parentID: candidate.parentID)
                }
                parentOf.append(mappedParent)
            }
            tokens.append(candidate.token)
        }
        do {
            return try DynamicTreeTopology.compile(parentOf: parentOf, tokens: tokens)
        } catch {
            throw .topologyError(error)
        }
    }
}

public struct RouteSizerConfig: Sendable, Codable, Equatable {
    public let expertCount: Int
    public let bytesPerExpert: Int
    public let slotBudgetBytes: Int
    public let steering: ExpertRouteSteering

    public init(
        expertCount: Int,
        bytesPerExpert: Int,
        slotBudgetBytes: Int,
        steering: ExpertRouteSteering = ExpertRouteSteering()
    ) {
        self.expertCount = expertCount
        self.bytesPerExpert = bytesPerExpert
        self.slotBudgetBytes = slotBudgetBytes
        self.steering = steering
    }
}

public struct RouteSizerPlan: Sendable, Equatable {
    public let maxResidentExperts: Int
    public let residentExperts: [Int]
    public let streamedExperts: [Int]
    public let usedUniformFallback: Bool
    public let reservedBytes: Int
    public let loadMetrics: MoELoadBalanceMetrics

    public init(
        maxResidentExperts: Int,
        residentExperts: [Int],
        streamedExperts: [Int],
        usedUniformFallback: Bool,
        reservedBytes: Int,
        loadMetrics: MoELoadBalanceMetrics
    ) {
        self.maxResidentExperts = maxResidentExperts
        self.residentExperts = residentExperts
        self.streamedExperts = streamedExperts
        self.usedUniformFallback = usedUniformFallback
        self.reservedBytes = reservedBytes
        self.loadMetrics = loadMetrics
    }
}

public enum RouteSizerPlanner: Sendable {
    public static func plan(
        dispatchCounts: [Int],
        config: RouteSizerConfig
    ) throws(MoEActivationAndStreamingError) -> RouteSizerPlan {
        guard config.expertCount > 0, config.bytesPerExpert > 0 else { throw .invalidExpertCount }
        guard config.slotBudgetBytes >= 0 else { throw .invalidSlotBudget }
        do {
            try config.steering.validate()
        } catch {
            throw .invalidSteering(error.localizedDescription)
        }
        guard dispatchCounts.count == config.expertCount else { throw .invalidExpertCount }

        var totalDispatches = 0
        for count in dispatchCounts {
            guard count >= 0 else { throw .negativeDispatchCount }
            let (next, overflow) = totalDispatches.addingReportingOverflow(count)
            guard !overflow else { throw .dispatchOverflow }
            totalDispatches = next
        }

        let metrics = MoELoadBalanceMath.evaluate(counts: dispatchCounts)
        let maxResident = min(config.expertCount, config.slotBudgetBytes / config.bytesPerExpert)
        let (reservedBytes, mulOverflow) = maxResident.multipliedReportingOverflow(by: config.bytesPerExpert)
        guard !mulOverflow else { throw .dispatchOverflow }

        if maxResident == 0 {
            return RouteSizerPlan(
                maxResidentExperts: 0,
                residentExperts: [],
                streamedExperts: Array(0 ..< config.expertCount),
                usedUniformFallback: totalDispatches == 0,
                reservedBytes: 0,
                loadMetrics: metrics
            )
        }

        if totalDispatches == 0 {
            return RouteSizerPlan(
                maxResidentExperts: maxResident,
                residentExperts: Array(0 ..< maxResident),
                streamedExperts: Array(maxResident ..< config.expertCount),
                usedUniformFallback: true,
                reservedBytes: reservedBytes,
                loadMetrics: metrics
            )
        }

        let ranked = Array(0 ..< config.expertCount).sorted { lhs, rhs in
            if dispatchCounts[lhs] != dispatchCounts[rhs] {
                return dispatchCounts[lhs] > dispatchCounts[rhs]
            }
            return lhs < rhs
        }
        return RouteSizerPlan(
            maxResidentExperts: maxResident,
            residentExperts: Array(ranked.prefix(maxResident)),
            streamedExperts: ranked.dropFirst(maxResident).sorted(),
            usedUniformFallback: false,
            reservedBytes: reservedBytes,
            loadMetrics: metrics
        )
    }
}

public struct PaddingSlotRequest: Sendable, Codable, Equatable {
    public let requestID: UInt64; public let acceptanceRate: Double; public let maxDraftTokens: Int
    public init(requestID: UInt64, acceptanceRate: Double, maxDraftTokens: Int) {
        self.requestID = requestID; self.acceptanceRate = acceptanceRate; self.maxDraftTokens = maxDraftTokens
    }
}

public struct PaddingSlotAllocation: Sendable, Equatable {
    public let requestID: UInt64; public let draftBudget: Int
    public init(requestID: UInt64, draftBudget: Int) { self.requestID = requestID; self.draftBudget = draftBudget }
}

public struct PaddingSlotPlan: Sendable, Equatable {
    public let paddedBatchWidth: Int
    public let activeCount: Int
    public let totalPaddingSlots: Int
    public let allocatedDraftSlots: Int
    public let allocations: [PaddingSlotAllocation]

    public init(paddedBatchWidth: Int, activeCount: Int, totalPaddingSlots: Int, allocatedDraftSlots: Int, allocations: [PaddingSlotAllocation]) {
        self.paddedBatchWidth = paddedBatchWidth; self.activeCount = activeCount
        self.totalPaddingSlots = totalPaddingSlots; self.allocatedDraftSlots = allocatedDraftSlots
        self.allocations = allocations
    }
}

public enum PaddingSlotSpecScheduler: Sendable {
    public static let maxIterativeSlots = 65_536

    public static func schedule(
        requests: [PaddingSlotRequest],
        paddedBatchWidth: Int
    ) throws(MoEActivationAndStreamingError) -> PaddingSlotPlan {
        guard paddedBatchWidth >= 0, paddedBatchWidth >= requests.count else { throw .invalidBatchWidth }
        var seenIDs: Set<UInt64> = []
        for request in requests {
            guard request.acceptanceRate.isFinite, (0.0 ... 1.0).contains(request.acceptanceRate) else { throw .invalidWeight }
            guard request.maxDraftTokens >= 0 else { throw .invalidDraftBudget }
            guard seenIDs.insert(request.requestID).inserted else { throw .duplicateRequestID(request.requestID) }
        }
        let totalPadding = paddedBatchWidth - requests.count
        var budgets = [Int](repeating: 0, count: requests.count)
        let allocated = try allocateBudgets(requests: requests, totalPadding: totalPadding, budgets: &budgets)
        let allocations = requests.enumerated().map { PaddingSlotAllocation(requestID: $1.requestID, draftBudget: budgets[$0]) }
        return PaddingSlotPlan(paddedBatchWidth: paddedBatchWidth, activeCount: requests.count, totalPaddingSlots: totalPadding, allocatedDraftSlots: allocated, allocations: allocations)
    }

    private static func allocateBudgets(requests: [PaddingSlotRequest], totalPadding: Int, budgets: inout [Int]) throws(MoEActivationAndStreamingError) -> Int {
        guard !requests.isEmpty, totalPadding > 0 else { return 0 }
        var remaining = totalPadding
        let unitOrder = requests.indices.filter { requests[$0].acceptanceRate == 1.0 && requests[$0].maxDraftTokens > 0 }
        let unitAllocated = distributeUnitRate(unitOrder, requests: requests, remaining: &remaining, budgets: &budgets)
        guard remaining > 0 else { return unitAllocated }
        var totalFractionalCap = 0
        for idx in requests.indices where requests[idx].acceptanceRate > 0.0 && requests[idx].acceptanceRate < 1.0 && budgets[idx] < requests[idx].maxDraftTokens {
            let (next, ov) = totalFractionalCap.addingReportingOverflow(requests[idx].maxDraftTokens - budgets[idx])
            totalFractionalCap = ov ? Int.max : next
        }
        let iterations = min(remaining, totalFractionalCap)
        if iterations == 0 { return unitAllocated }
        let iterCap = min(maxIterativeSlots, 1_000_000 / max(1, requests.count))
        guard iterations <= iterCap else { throw .invalidBatchWidth }
        var fracAllocated = 0
        for _ in 0 ..< iterations {
            guard let chosen = pickBestRequest(requests: requests, budgets: budgets) else { break }
            budgets[chosen] += 1; fracAllocated += 1
        }
        return unitAllocated + fracAllocated
    }

    private static func distributeUnitRate(_ order: [Int], requests: [PaddingSlotRequest], remaining: inout Int, budgets: inout [Int]) -> Int {
        guard !order.isEmpty, remaining > 0 else { return 0 }
        let sorted = order.sorted {
            let (lCap, rCap) = (requests[$0].maxDraftTokens, requests[$1].maxDraftTokens)
            return lCap != rCap ? lCap < rCap : requests[$0].requestID < requests[$1].requestID
        }
        var level = 0; var total = 0; var idx = 0
        while idx < sorted.count, remaining > 0 {
            let active = sorted.count - idx
            let cap = requests[sorted[idx]].maxDraftTokens
            let room = cap - level
            let (need, ov) = room.multipliedReportingOverflow(by: active)
            if !ov && need <= remaining {
                level = cap; remaining -= need; total += need
                while idx < sorted.count && requests[sorted[idx]].maxDraftTokens == cap { budgets[sorted[idx]] = cap; idx += 1 }
                continue
            }
            let base = remaining / active; let extra = remaining % active
            let finalLevel = level + base; total += remaining; remaining = 0
            let tail = sorted[idx...].sorted { requests[$0].requestID < requests[$1].requestID }
            for (pos, rIdx) in tail.enumerated() { budgets[rIdx] = finalLevel + (pos < extra ? 1 : 0) }
            return total
        }
        if remaining == 0 {
            while idx < sorted.count { budgets[sorted[idx]] = level; idx += 1 }
        }
        return total
    }

    private static func pickBestRequest(requests: [PaddingSlotRequest], budgets: [Int]) -> Int? {
        var bestIdx: Int?; var bestGain = -1.0
        for idx in requests.indices where budgets[idx] < requests[idx].maxDraftTokens && requests[idx].acceptanceRate > 0.0 {
            let gain = Foundation.pow(requests[idx].acceptanceRate, Double(budgets[idx] + 1))
            if let cur = bestIdx, !isBetterSlot(gain: gain, budget: budgets[idx], id: requests[idx].requestID, bestGain: bestGain, bestBudget: budgets[cur], bestID: requests[cur].requestID) { continue }
            bestIdx = idx; bestGain = gain
        }
        return bestIdx
    }

    private static func isBetterSlot(gain: Double, budget: Int, id: UInt64, bestGain: Double, bestBudget: Int, bestID: UInt64) -> Bool {
        if gain != bestGain { return gain > bestGain }
        return budget != bestBudget ? budget < bestBudget : id < bestID
    }
}

import Foundation

public struct DynamicTreeCandidate: Sendable, Equatable {
    public let token: Int
    public let parentIndex: Int
    public let logProbability: Float

    public init(token: Int, parentIndex: Int, logProbability: Float) {
        self.token = token
        self.parentIndex = parentIndex
        self.logProbability = logProbability
    }
}

public enum DynamicTreeTopologyError: Error, Sendable, Equatable {
    case emptyTree
    case exceedsMaximumNodes(count: Int, maximum: Int)
    case invalidRootParent(parentIndex: Int)
    case invalidTopologicalParent(node: Int, parentIndex: Int)
    case tokenCountMismatch(expected: Int, actual: Int)
    case logitsCountMismatch(expected: Int, actual: Int)
    case emptyVocabulary
}

public struct DynamicTreeTopology: Sendable, Equatable {
    public static let maximumNodes = 32

    public let nodeCount: Int
    public let branchCount: Int
    public let maxDepth: Int
    public let maxOutDegree: Int
    public let parentOf: [Int]
    public let tokens: [Int]
    public let depths: [Int]
    public let children: [[Int]]
    public let ancestorMasks: [UInt32]
    public let rootToLeafPaths: [[Int]]
    public let paddedPathNodes: [[Int]]
    public let pathWriteMasks: [[Bool]]

    public static func compile(
        parentOf: [Int],
        tokens: [Int]
    ) throws(DynamicTreeTopologyError) -> DynamicTreeTopology {
        let count = parentOf.count
        guard count > 0 else {
            throw DynamicTreeTopologyError.emptyTree
        }
        guard count <= maximumNodes else {
            throw DynamicTreeTopologyError.exceedsMaximumNodes(count: count, maximum: maximumNodes)
        }
        guard tokens.count == count else {
            throw DynamicTreeTopologyError.tokenCountMismatch(expected: count, actual: tokens.count)
        }
        guard parentOf[0] == -1 else {
            throw DynamicTreeTopologyError.invalidRootParent(parentIndex: parentOf[0])
        }

        var children = Array(repeating: [Int](), count: count)
        var depths = Array(repeating: 0, count: count)
        var ancestorMasks = Array(repeating: UInt32(0), count: count)
        ancestorMasks[0] = 1

        for node in 1 ..< count {
            let parent = parentOf[node]
            guard parent >= 0, parent < node else {
                throw DynamicTreeTopologyError.invalidTopologicalParent(node: node, parentIndex: parent)
            }
            children[parent].append(node)
            depths[node] = depths[parent] + 1
            ancestorMasks[node] = ancestorMasks[parent] | (UInt32(1) << UInt32(node))
        }

        let rawPaths = buildRootToLeafPaths(parentOf: parentOf, children: children)
        let maxDepth = depths.max() ?? 0
        let maxLen = maxDepth + 1
        let (paddedPaths, writeMasks) = buildPathTables(rawPaths: rawPaths, maxLen: maxLen)
        let maxOutDegree = max(1, children.map(\.count).max() ?? 1)

        return DynamicTreeTopology(
            nodeCount: count,
            branchCount: rawPaths.count,
            maxDepth: maxDepth,
            maxOutDegree: maxOutDegree,
            parentOf: parentOf,
            tokens: tokens,
            depths: depths,
            children: children,
            ancestorMasks: ancestorMasks,
            rootToLeafPaths: rawPaths,
            paddedPathNodes: paddedPaths,
            pathWriteMasks: writeMasks
        )
    }

    public static func buildDynamicBeam(
        rootToken: Int,
        candidates: [DynamicTreeCandidate],
        maxNodes: Int = maximumNodes,
        maxChildrenPerNode: Int? = nil
    ) throws(DynamicTreeTopologyError) -> DynamicTreeTopology {
        let clampedLimit = min(max(1, maxNodes), maximumNodes)
        var treeParentOf = [-1]
        var treeTokens = [rootToken]
        var childCounts = [0]
        var poolToTree: [Int: Int] = [:]
        var usedPool = Array(repeating: false, count: candidates.count)

        while treeTokens.count < clampedLimit {
            guard let pick = nextBestCandidate(
                candidates: candidates,
                usedPool: usedPool,
                poolToTree: poolToTree,
                childCounts: childCounts,
                maxChildrenPerNode: maxChildrenPerNode
            ) else {
                break
            }
            usedPool[pick.poolIndex] = true
            let newNode = treeTokens.count
            poolToTree[pick.poolIndex] = newNode
            treeParentOf.append(pick.treeParent)
            treeTokens.append(candidates[pick.poolIndex].token)
            childCounts[pick.treeParent] += 1
            childCounts.append(0)
        }

        return try compile(parentOf: treeParentOf, tokens: treeTokens)
    }
}

extension DynamicTreeTopology {
    public func convAncestors(kernelSize: Int) -> [[Int]] {
        let stateLen = max(0, kernelSize - 1)
        guard stateLen > 0 else {
            return Array(repeating: [], count: nodeCount)
        }
        return (0 ..< nodeCount).map { node in
            var strictAncestors: [Int] = []
            var cursor = parentOf[node]
            while cursor >= 0 && strictAncestors.count < stateLen {
                strictAncestors.append(cursor)
                cursor = parentOf[cursor]
            }
            strictAncestors.reverse()
            var row: [Int] = []
            row.reserveCapacity(stateLen)
            for back in stride(from: stateLen, through: 1, by: -1) {
                if strictAncestors.count >= back {
                    row.append(strictAncestors[strictAncestors.count - back])
                } else {
                    row.append(-(back - strictAncestors.count))
                }
            }
            return row
        }
    }

    public func positionOffsets(baseOffset: Int) -> [Int] {
        depths.map { baseOffset + $0 }
    }

    public func causalTreeMask() -> [[Bool]] {
        (0 ..< nodeCount).map { query in
            let mask = ancestorMasks[query]
            return (0 ..< nodeCount).map { key in
                (mask & (UInt32(1) << UInt32(key))) != 0
            }
        }
    }

    public func causalFullAttentionBoolMask(
        prefixLength: Int,
        slidingWindow: Int? = nil,
        prefixStartOffset: Int = 0
    ) -> [Bool] {
        let safePrefix = max(0, prefixLength)
        let totalCols = safePrefix + nodeCount
        var flat = Array(repeating: false, count: nodeCount * totalCols)
        for query in 0 ..< nodeCount {
            let rowStart = query * totalCols
            let queryPos = prefixStartOffset + safePrefix + depths[query]
            for col in 0 ..< safePrefix {
                let keyPos = prefixStartOffset + col
                let inWindow = slidingWindow.map { queryPos - keyPos < $0 } ?? true
                flat[rowStart + col] = inWindow
            }
            let mask = ancestorMasks[query]
            for key in 0 ..< nodeCount {
                let isAnc = (mask & (UInt32(1) << UInt32(key))) != 0
                let inWindow = slidingWindow.map { depths[query] - depths[key] < $0 } ?? true
                flat[rowStart + safePrefix + key] = isAnc && inWindow
            }
        }
        return flat
    }

    public func causalFullAttentionAdditiveMask(
        prefixLength: Int,
        slidingWindow: Int? = nil,
        prefixStartOffset: Int = 0,
        maskFill: Float = -1e9
    ) -> [Float] {
        causalFullAttentionBoolMask(
            prefixLength: prefixLength,
            slidingWindow: slidingWindow,
            prefixStartOffset: prefixStartOffset
        ).map { $0 ? 0 : maskFill }
    }

    public func firstVisitCoordinates() -> [(branch: Int, step: Int)] {
        var coords = Array(repeating: (branch: 0, step: 0), count: nodeCount)
        for (branch, maskRow) in pathWriteMasks.enumerated() {
            for (step, writes) in maskRow.enumerated() where writes {
                let node = paddedPathNodes[branch][step]
                if node >= 0 && node < nodeCount {
                    coords[node] = (branch, step)
                }
            }
        }
        return coords
    }

    public func depthBuckets() -> [[Int]] {
        var buckets = Array(repeating: [Int](), count: maxDepth + 1)
        for node in 0 ..< nodeCount {
            buckets[depths[node]].append(node)
        }
        return buckets
    }
}

private extension DynamicTreeTopology {
    static func nextBestCandidate(
        candidates: [DynamicTreeCandidate],
        usedPool: [Bool],
        poolToTree: [Int: Int],
        childCounts: [Int],
        maxChildrenPerNode: Int?
    ) -> (poolIndex: Int, treeParent: Int)? {
        var bestIndex: Int?
        var bestParent = -1
        var bestScore = -Float.infinity

        for (index, candidate) in candidates.enumerated() where !usedPool[index] {
            let treeParent: Int
            if candidate.parentIndex == -1 {
                treeParent = 0
            } else if let mapped = poolToTree[candidate.parentIndex] {
                treeParent = mapped
            } else {
                continue
            }
            if let maxChildrenPerNode, childCounts[treeParent] >= maxChildrenPerNode {
                continue
            }
            if candidate.logProbability > bestScore {
                bestScore = candidate.logProbability
                bestIndex = index
                bestParent = treeParent
            }
        }
        guard let bestIndex else { return nil }
        return (bestIndex, bestParent)
    }

    static func buildRootToLeafPaths(parentOf: [Int], children: [[Int]]) -> [[Int]] {
        let leaves = (0 ..< parentOf.count).filter { children[$0].isEmpty }
        return leaves.map { leaf in
            var path: [Int] = []
            var cursor = leaf
            while cursor >= 0 {
                path.append(cursor)
                cursor = parentOf[cursor]
            }
            path.reverse()
            return path
        }
    }

    static func buildPathTables(rawPaths: [[Int]], maxLen: Int) -> ([[Int]], [[Bool]]) {
        var seen = Set<Int>()
        var paddedPaths: [[Int]] = []
        var writeMasks: [[Bool]] = []
        paddedPaths.reserveCapacity(rawPaths.count)
        writeMasks.reserveCapacity(rawPaths.count)
        for path in rawPaths {
            let padded = path + Array(repeating: -1, count: maxLen - path.count)
            var mask: [Bool] = []
            mask.reserveCapacity(maxLen)
            for node in padded {
                if node >= 0 && seen.insert(node).inserted {
                    mask.append(true)
                } else {
                    mask.append(false)
                }
            }
            paddedPaths.append(padded)
            writeMasks.append(mask)
        }
        return (paddedPaths, writeMasks)
    }
}

public struct DynamicTreeVerificationResult: Sendable, Equatable {
    public let acceptedNodePath: [Int]
    public let acceptedDraftTokens: [Int]
    public let bonusToken: Int
    public let emittedTokens: [Int]
    public let winningBranchIndex: Int

    public var acceptedDraftCount: Int {
        acceptedDraftTokens.count
    }

    public var committedNodeCount: Int {
        acceptedNodePath.count
    }

    public init(
        acceptedNodePath: [Int],
        acceptedDraftTokens: [Int],
        bonusToken: Int,
        winningBranchIndex: Int
    ) {
        self.acceptedNodePath = acceptedNodePath
        self.acceptedDraftTokens = acceptedDraftTokens
        self.bonusToken = bonusToken
        self.emittedTokens = acceptedDraftTokens + [bonusToken]
        self.winningBranchIndex = winningBranchIndex
    }

    public func kvGatherIndices(cacheBaseOffset: Int) -> [Int] {
        let prefix = Array(0 ..< max(0, cacheBaseOffset))
        let accepted = acceptedNodePath.map { max(0, cacheBaseOffset) + $0 }
        return prefix + accepted
    }

    public var kvTreeGatherIndices: [Int] {
        acceptedNodePath
    }
}

public enum DynamicTreeVerifierCore {
    public static func verifyGreedy(
        topology: DynamicTreeTopology,
        targetArgmaxTokens: [Int]
    ) throws(DynamicTreeTopologyError) -> DynamicTreeVerificationResult {
        guard targetArgmaxTokens.count == topology.nodeCount else {
            throw DynamicTreeTopologyError.logitsCountMismatch(
                expected: topology.nodeCount,
                actual: targetArgmaxTokens.count
            )
        }
        var path = [0]
        var acceptedDraft: [Int] = []
        var cursor = 0

        while true {
            let predicted = targetArgmaxTokens[cursor]
            if let matchedChild = topology.children[cursor].first(where: { topology.tokens[$0] == predicted }) {
                path.append(matchedChild)
                acceptedDraft.append(predicted)
                cursor = matchedChild
            } else {
                let branch = winningBranch(for: path, in: topology)
                return DynamicTreeVerificationResult(
                    acceptedNodePath: path,
                    acceptedDraftTokens: acceptedDraft,
                    bonusToken: predicted,
                    winningBranchIndex: branch
                )
            }
        }
    }

    public static func verifyStochastic(
        topology: DynamicTreeTopology,
        targetProbs: [[Float]],
        draftProbs: [Int: [Float]],
        rng: inout SplitMix64
    ) throws(DynamicTreeTopologyError) -> DynamicTreeVerificationResult {
        guard targetProbs.count == topology.nodeCount else {
            throw DynamicTreeTopologyError.logitsCountMismatch(
                expected: topology.nodeCount,
                actual: targetProbs.count
            )
        }
        guard let firstRow = targetProbs.first, !firstRow.isEmpty else {
            throw DynamicTreeTopologyError.emptyVocabulary
        }
        var path = [0]
        var acceptedDraft: [Int] = []
        var cursor = 0

        while true {
            var residual = normalizedProbabilities(targetProbs[cursor])
            var acceptedChild: Int?

            for child in topology.children[cursor] {
                let token = topology.tokens[child]
                let draftDist = draftProbs[child] ?? pointMassDistribution(token: token, vocabSize: residual.count)
                let pVal = (token >= 0 && token < residual.count) ? residual[token] : 0
                let qVal = (token >= 0 && token < draftDist.count) ? draftDist[token] : 0
                let uniform = uniformOpenInterval(&rng)

                if qVal > 0 && uniform * qVal < pVal {
                    acceptedChild = child
                    break
                }
                residual = subtractResidual(target: residual, draft: draftDist, fallback: targetProbs[cursor])
            }

            if let child = acceptedChild {
                path.append(child)
                acceptedDraft.append(topology.tokens[child])
                cursor = child
            } else {
                let bonus = sample(probabilities: residual, rng: &rng)
                let branch = winningBranch(for: path, in: topology)
                return DynamicTreeVerificationResult(
                    acceptedNodePath: path,
                    acceptedDraftTokens: acceptedDraft,
                    bonusToken: bonus,
                    winningBranchIndex: branch
                )
            }
        }
    }

    public static func verifyStochastic(
        topology: DynamicTreeTopology,
        targetProbs: [[Float]],
        childDraftProbs: [Float],
        rng: inout SplitMix64
    ) throws(DynamicTreeTopologyError) -> DynamicTreeVerificationResult {
        guard let vocabSize = targetProbs.first?.count, vocabSize > 0 else {
            throw DynamicTreeTopologyError.emptyVocabulary
        }
        var dists: [Int: [Float]] = [:]
        dists.reserveCapacity(topology.nodeCount)
        for node in 1 ..< topology.nodeCount where node < childDraftProbs.count {
            let prob = min(max(childDraftProbs[node], 0), 1)
            dists[node] = pointMassDistribution(token: topology.tokens[node], vocabSize: vocabSize, weight: prob)
        }
        return try verifyStochastic(topology: topology, targetProbs: targetProbs, draftProbs: dists, rng: &rng)
    }

    public static func softmax(_ logits: [Float], temperature: Float) -> [Float] {
        guard !logits.isEmpty else { return [] }
        let safeTemp = max(temperature, 1e-6)
        let maxLogit = logits.max() ?? 0
        var exps = [Float]()
        exps.reserveCapacity(logits.count)
        var sum: Double = 0
        for value in logits {
            let e = expf((value - maxLogit) / safeTemp)
            exps.append(e)
            sum += Double(e)
        }
        guard sum > 0, sum.isFinite else {
            let uniform = 1.0 / Float(logits.count)
            return Array(repeating: uniform, count: logits.count)
        }
        let inv = Float(1.0 / sum)
        return exps.map { $0 * inv }
    }

    public static func sample(probabilities: [Float], rng: inout SplitMix64) -> Int {
        guard !probabilities.isEmpty else { return 0 }
        let u = uniformOpenInterval(&rng)
        var cumulative: Float = 0
        var lastPositive = 0
        for (index, prob) in probabilities.enumerated() where prob > 0 {
            lastPositive = index
            cumulative += prob
            if u <= cumulative {
                return index
            }
        }
        return lastPositive
    }

    public static func uniformOpenInterval(_ rng: inout SplitMix64) -> Float {
        let mantissa = Double(rng.next() >> 11)
        let value = Float((mantissa + 0.5) / Double(1 << 53))
        return min(max(value, 1e-7), 1.0 - 1e-7)
    }
}

private extension DynamicTreeVerifierCore {
    static func winningBranch(for acceptedPath: [Int], in topology: DynamicTreeTopology) -> Int {
        let len = acceptedPath.count
        for (branchIndex, branchPath) in topology.rootToLeafPaths.enumerated() where branchPath.count >= len {
            if Array(branchPath.prefix(len)) == acceptedPath {
                return branchIndex
            }
        }
        return 0
    }

    static func normalizedProbabilities(_ raw: [Float]) -> [Float] {
        var sum: Double = 0
        for v in raw where v > 0 && v.isFinite {
            sum += Double(v)
        }
        guard sum > 0 else {
            let u = raw.isEmpty ? 0 : 1.0 / Float(raw.count)
            return Array(repeating: u, count: raw.count)
        }
        let inv = Float(1.0 / sum)
        return raw.map { ($0 > 0 && $0.isFinite) ? $0 * inv : 0 }
    }

    static func pointMassDistribution(token: Int, vocabSize: Int, weight: Float = 1.0) -> [Float] {
        var dist = Array(repeating: Float(0), count: vocabSize)
        if token >= 0 && token < vocabSize {
            dist[token] = weight
        }
        return dist
    }

    static func subtractResidual(target: [Float], draft: [Float], fallback: [Float]) -> [Float] {
        var diff = Array(repeating: Float(0), count: target.count)
        var sum: Double = 0
        for idx in 0 ..< target.count {
            let d = idx < draft.count ? draft[idx] : 0
            let v = max(0, target[idx] - d)
            diff[idx] = v
            sum += Double(v)
        }
        guard sum > 1e-12 else {
            return normalizedProbabilities(fallback)
        }
        let inv = Float(1.0 / sum)
        return diff.map { $0 * inv }
    }
}

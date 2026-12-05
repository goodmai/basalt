import BasaltEnvs
import Foundation

public enum ChessSearchHarnessMode: String, Sendable, Equatable {
    case baselineShallowPruned
    case upgradedZobristPNS
}

public struct ChessMateBenchmarkCase: Sendable, Equatable {
    public let id: String
    public let fen: String
    public let expectedMateIn: Int
    public let isZugzwang: Bool
    public let isChess960: Bool

    public init(
        id: String,
        fen: String,
        expectedMateIn: Int,
        isZugzwang: Bool = false,
        isChess960: Bool = false
    ) {
        self.id = id
        self.fen = fen
        self.expectedMateIn = expectedMateIn
        self.isZugzwang = isZugzwang
        self.isChess960 = isChess960
    }
}

public struct ChessMateSearchResult: Sendable, Equatable {
    public let caseId: String
    public let solved: Bool
    public let mateDistancePlies: Int?
    public let bestFirstAction: Int?
    public let nodesExpanded: Int
    public let cyclesDetected: Int
    public let zugzwangGuardsTriggered: Int
    public let ttHits: Int
}

public struct ChessMateHarnessSummary: Sendable, Equatable {
    public let mode: ChessSearchHarnessMode
    public let totalCases: Int
    public let solvedCount: Int
    public let solveRate: Double
    public let totalNodesExpanded: Int
    public let totalCyclesDetected: Int
    public let totalZugzwangGuards: Int
    public let results: [ChessMateSearchResult]
}

private struct PNNode {
    var position: Chess
    var actionFromParent: Int
    var parent: Int
    var depth: Int
    var cost: Int = 0
    var zobristHash: UInt64
    var proof: UInt32
    var disproof: UInt32
    var children: [Int] = []
    var expanded: Bool = false
    var isCycle: Bool = false
    var subtreeHasCycle: Bool = false
    var givesCheck: Bool = false
}

public enum ChessMateSearchHarness {
    private static let inf: UInt32 = 1_000_000_000

    public static func evaluateSuite(
        _ cases: [ChessMateBenchmarkCase],
        mode: ChessSearchHarnessMode,
        maxNodesPerCase: Int = 40_000
    ) throws(EnvError) -> ChessMateHarnessSummary {
        var results: [ChessMateSearchResult] = []
        results.reserveCapacity(cases.count)
        var solved = 0
        var nodesSum = 0
        var cyclesSum = 0
        var zugSum = 0
        for item in cases {
            let res = try solve(caseItem: item, mode: mode, maxNodes: maxNodesPerCase)
            results.append(res)
            if res.solved { solved += 1 }
            nodesSum += res.nodesExpanded
            cyclesSum += res.cyclesDetected
            zugSum += res.zugzwangGuardsTriggered
        }
        return ChessMateHarnessSummary(
            mode: mode,
            totalCases: cases.count,
            solvedCount: solved,
            solveRate: cases.isEmpty ? 0 : Double(solved) / Double(cases.count),
            totalNodesExpanded: nodesSum,
            totalCyclesDetected: cyclesSum,
            totalZugzwangGuards: zugSum,
            results: results
        )
    }

    public static func solve(
        caseItem: ChessMateBenchmarkCase,
        mode: ChessSearchHarnessMode,
        maxNodes: Int = 40_000
    ) throws(EnvError) -> ChessMateSearchResult {
        let start = try Chess(fen: caseItem.fen, isChess960: caseItem.isChess960 ? true : nil)
        let maxPlies = mode == .baselineShallowPruned ? min(10, 2 * caseItem.expectedMateIn) : min(100, 2 * caseItem.expectedMateIn)
        var search = PNState(
            nodes: [makeRootNode(position: start)],
            mode: mode,
            maxPlies: maxPlies,
            maxNodes: max(1, maxNodes)
        )
        search.run()
        let rootProven = search.nodes[0].proof == 0
        let mateInfo = rootProven ? search.extractMateLine(from: 0) : nil
        return ChessMateSearchResult(
            caseId: caseItem.id,
            solved: rootProven,
            mateDistancePlies: mateInfo?.plies,
            bestFirstAction: mateInfo?.firstAction,
            nodesExpanded: search.nodesExpanded,
            cyclesDetected: search.cyclesDetected,
            zugzwangGuardsTriggered: search.zugzwangGuards,
            ttHits: search.ttHits
        )
    }

    private static func makeRootNode(position: Chess) -> PNNode {
        let isWon = false
        let isLost = position.outcome == .sideToMoveLost || position.outcome == .draw
        return PNNode(
            position: position,
            actionFromParent: -1,
            parent: -1,
            depth: 0,
            zobristHash: position.zobristHash,
            proof: isWon ? 0 : (isLost ? inf : 1),
            disproof: isLost ? 0 : 1
        )
    }
}

private struct PNState {
    var nodes: [PNNode]
    let mode: ChessSearchHarnessMode
    let maxPlies: Int
    let maxNodes: Int
    var provenWinHashes: Set<UInt64> = []
    var disprovenRemainingPlies: [UInt64: Int] = [:]
    var minDepthByHash: [UInt64: Int] = [:]
    var nodesExpanded = 0
    var cyclesDetected = 0
    var zugzwangGuards = 0
    var ttHits = 0

    mutating func run() {
        while nodes[0].proof != 0 && nodes[0].proof < infValue && nodes.count < maxNodes {
            let leaf = selectMostProvingNode()
            if nodes[leaf].proof == 0 || nodes[leaf].proof >= infValue || nodes[leaf].expanded {
                break
            }
            expand(nodeIndex: leaf)
            updateAncestors(from: leaf)
        }
    }

    private var infValue: UInt32 { 1_000_000_000 }

    private func selectMostProvingNode() -> Int {
        var cur = 0
        while nodes[cur].expanded && !nodes[cur].children.isEmpty {
            let isOr = nodes[cur].depth % 2 == 0
            var bestChild = nodes[cur].children[0]
            var bestVal = isOr ? nodes[bestChild].proof : nodes[bestChild].disproof
            for child in nodes[cur].children.dropFirst() {
                let val = isOr ? nodes[child].proof : nodes[child].disproof
                if val < bestVal {
                    bestVal = val
                    bestChild = child
                }
            }
            cur = bestChild
        }
        return cur
    }
}

private struct PNMoveCandidate {
    let action: Int
    let next: Chess
    let givesCheck: Bool
    let isTactical: Bool
    let progressScore: Int
}

extension PNState {
    private mutating func expand(nodeIndex: Int) {
        nodes[nodeIndex].expanded = true
        nodesExpanded += 1
        let node = nodes[nodeIndex]
        guard node.position.outcome == .ongoing, node.depth < maxPlies else {
            nodes[nodeIndex].proof = infValue
            nodes[nodeIndex].disproof = 0
            return
        }
        let isOr = node.depth % 2 == 0
        let ancestors = mode == .upgradedZobristPNS ? ancestorHashes(from: nodeIndex) : []
        var candidates = collectCandidates(from: node.position, isOr: isOr, depth: node.depth)
        if candidates.isEmpty {
            nodes[nodeIndex].proof = isOr ? infValue : 0
            nodes[nodeIndex].disproof = isOr ? 0 : infValue
            return
        }
        if isOr {
            candidates.sort { lhs, rhs in
                if lhs.givesCheck != rhs.givesCheck { return lhs.givesCheck && !rhs.givesCheck }
                if lhs.isTactical != rhs.isTactical { return lhs.isTactical && !rhs.isTactical }
                if lhs.progressScore != rhs.progressScore { return lhs.progressScore > rhs.progressScore }
                return lhs.action < rhs.action
            }
        }
        var childIndices: [Int] = []
        childIndices.reserveCapacity(candidates.count)
        for cand in candidates {
            if nodes.count >= maxNodes { break }
            let child = buildChildNode(cand: cand, parent: nodeIndex, parentNode: node, ancestors: ancestors)
            let idx = nodes.count
            nodes.append(child)
            childIndices.append(idx)
        }
        nodes[nodeIndex].children = childIndices
    }

    private mutating func collectCandidates(from pos: Chess, isOr: Bool, depth: Int) -> [PNMoveCandidate] {
        var raw: [PNMoveCandidate] = []
        pos.legalMask.forEach { action in
            var next = pos
            guard (try? next.step(action)) != nil else { return }
            let givesCheck = next.isChecked
            let isTactical = pos.isTactical(action)
            let fromSq = action / 73
            let piece = pos.board[fromSq]
            let progress = piece == ChessPiece.pawn ? 2 : (piece == ChessPiece.king ? 1 : 0)
            raw.append(PNMoveCandidate(
                action: action, next: next, givesCheck: givesCheck, isTactical: isTactical, progressScore: progress))
        }
        if mode == .upgradedZobristPNS {
            if pos.isZugzwangProne { zugzwangGuards += 1 }
            return raw
        }
        if isOr && depth >= 2 && raw.count >= 3 {
            let forced = raw.filter { $0.givesCheck || $0.isTactical }
            if !forced.isEmpty { return forced }
        }
        return raw
    }

    private mutating func buildChildNode(
        cand: PNMoveCandidate,
        parent: Int,
        parentNode: PNNode,
        ancestors: Set<UInt64>
    ) -> PNNode {
        let depth = parentNode.depth + 1
        let isChildOr = depth % 2 == 0
        let childCost = parentNode.cost + moveStepCost(cand: cand, isChildOr: isChildOr)
        let hash = cand.next.zobristHash
        let isCycle = mode == .upgradedZobristPNS && ancestors.contains(hash)
        if isCycle { cyclesDetected += 1 }
        let isCutoff = mode == .upgradedZobristPNS && (minDepthByHash[hash].map { $0 <= depth } ?? false)
        let (p, d) = childProofPair(
            cand: cand, depth: depth, childCost: childCost,
            isChildOr: isChildOr, isCycle: isCycle, isCutoff: isCutoff)
        return PNNode(
            position: cand.next, actionFromParent: cand.action, parent: parent, depth: depth,
            cost: childCost, zobristHash: hash, proof: p, disproof: d,
            isCycle: isCycle, subtreeHasCycle: isCycle || isCutoff, givesCheck: cand.givesCheck)
    }

    private func moveStepCost(cand: PNMoveCandidate, isChildOr: Bool) -> Int {
        if isChildOr { return 0 }
        if cand.givesCheck || cand.isTactical || cand.progressScore == 2 { return 1 }
        return cand.progressScore == 1 ? 2 : 4
    }

    private mutating func childProofPair(
        cand: PNMoveCandidate,
        depth: Int,
        childCost: Int,
        isChildOr: Bool,
        isCycle: Bool,
        isCutoff: Bool
    ) -> (UInt32, UInt32) {
        let hash = cand.next.zobristHash
        if isCycle || cand.next.outcome == .draw { return (infValue, 0) }
        if cand.next.outcome == .sideToMoveLost { return isChildOr ? (infValue, 0) : (0, infValue) }
        if depth >= maxPlies { return (infValue, 0) }
        if mode == .upgradedZobristPNS && !isChildOr && provenWinHashes.contains(hash) {
            ttHits += 1
            return (0, infValue)
        }
        if mode == .upgradedZobristPNS, let disRem = disprovenRemainingPlies[hash], disRem >= (maxPlies - depth) {
            ttHits += 1
            return (infValue, 0)
        }
        if isCutoff {
            ttHits += 1
            return (infValue, 0)
        }
        if mode == .upgradedZobristPNS {
            minDepthByHash[hash] = min(minDepthByHash[hash] ?? depth, depth)
        }
        let legalCount = UInt32(max(1, cand.next.legalMask.count))
        return isChildOr ? (64 &+ UInt32(childCost), legalCount) : (legalCount &* 64 &+ UInt32(childCost), 1)
    }
}

extension PNState {
    private mutating func updateAncestors(from startIndex: Int) {
        var cur = startIndex
        while cur >= 0 {
            let children = nodes[cur].children
            if !children.isEmpty {
                let isOr = nodes[cur].depth % 2 == 0
                var newP: UInt32 = isOr ? infValue : 0
                var newD: UInt32 = isOr ? 0 : infValue
                var hasCycle = nodes[cur].isCycle
                for c in children {
                    if nodes[c].subtreeHasCycle { hasCycle = true }
                    if isOr {
                        newP = min(newP, nodes[c].proof)
                        newD = min(infValue, newD &+ nodes[c].disproof)
                    } else {
                        newP = min(infValue, newP &+ nodes[c].proof)
                        newD = min(newD, nodes[c].disproof)
                    }
                }
                nodes[cur].proof = newP
                nodes[cur].disproof = newD
                nodes[cur].subtreeHasCycle = hasCycle
                if mode == .upgradedZobristPNS && !hasCycle {
                    if newP == 0 && !isOr {
                        provenWinHashes.insert(nodes[cur].zobristHash)
                    } else if newP >= infValue {
                        let rem = maxPlies - nodes[cur].depth
                        let prev = disprovenRemainingPlies[nodes[cur].zobristHash] ?? -1
                        if rem > prev { disprovenRemainingPlies[nodes[cur].zobristHash] = rem }
                    }
                }
            }
            cur = nodes[cur].parent
        }
    }

    private func ancestorHashes(from index: Int) -> Set<UInt64> {
        var set: Set<UInt64> = []
        var cur = index
        while cur >= 0 {
            set.insert(nodes[cur].zobristHash)
            cur = nodes[cur].parent
        }
        return set
    }

    func extractMateLine(from index: Int) -> (plies: Int, firstAction: Int?)? {
        let node = nodes[index]
        guard node.proof == 0 else { return nil }
        if node.position.outcome == .sideToMoveLost && node.depth % 2 == 1 {
            return (0, nil)
        }
        let isOr = node.depth % 2 == 0
        if isOr {
            var bestPlies: Int?
            var bestAction: Int?
            for c in node.children where nodes[c].proof == 0 {
                if let sub = extractMateLine(from: c) {
                    let cand = 1 + sub.plies
                    if bestPlies.map({ cand < $0 }) ?? true {
                        bestPlies = cand
                        bestAction = nodes[c].actionFromParent
                    }
                }
            }
            if let p = bestPlies { return (p, bestAction) }
            return nil
        } else {
            var worstPlies = 0
            for c in node.children {
                guard let sub = extractMateLine(from: c) else { return nil }
                worstPlies = max(worstPlies, 1 + sub.plies)
            }
            return (worstPlies, nil)
        }
    }
}


import BasaltCore
import Foundation

public enum PromptCacheTailPlanner {
    public static func nearTailBoundary(
        totalTokens: Int,
        doneTokens: Int,
        chunkSize: Int,
        shortReadTokens: Int = 0
    ) -> Int? {
        guard chunkSize > 0, doneTokens > 0, totalTokens > doneTokens else { return nil }
        let remaining = totalTokens - doneTokens
        let minGap = max(1, shortReadTokens)
        return remaining > minGap && remaining <= chunkSize ? doneTokens : nil
    }

    public static func firstNearTailBoundary(
        totalTokens: Int,
        chunkBoundaries: [Int],
        chunkSize: Int,
        shortReadTokens: Int = 0
    ) -> Int? {
        for boundary in chunkBoundaries {
            if let hit = nearTailBoundary(
                totalTokens: totalTokens,
                doneTokens: boundary,
                chunkSize: chunkSize,
                shortReadTokens: shortReadTokens
            ) {
                return hit
            }
        }
        return nil
    }
}

public enum PromptCacheSpreadPolicy {
    public static func evictionVictim(
        stamps: [Int],
        capacity: Int,
        isTail: [Bool] = [],
        isPinned: [Bool] = []
    ) -> Int {
        let n = stamps.count
        guard n >= 2, capacity >= 2 else { return 0 }
        var newest = 0
        for i in 1 ..< n where stamps[i] > stamps[newest] {
            newest = i
        }
        for i in 1 ..< n {
            let tail = i < isTail.count && isTail[i]
            let pinned = i < isPinned.count && isPinned[i]
            if tail && !pinned && i != newest {
                return i
            }
        }
        var victim: Int?
        for i in 1 ..< n {
            let pinned = i < isPinned.count && isPinned[i]
            if !pinned && (victim.map { stamps[i] < stamps[$0] } ?? true) {
                victim = i
            }
        }
        if let victim { return victim }
        var oldestPinned = 1
        for i in 2 ..< n where stamps[i] < stamps[oldestPinned] {
            oldestPinned = i
        }
        return oldestPinned
    }

    public static func spreadVictim(
        lengths: [Int],
        stamps: [Int],
        capacity: Int,
        isTail: [Bool] = [],
        isPinned: [Bool] = []
    ) -> Int {
        let n = lengths.count
        guard n == stamps.count else { return 0 }
        if n >= 3 && capacity >= 2 {
            if let tailIdx = firstUnpinnedTail(count: n, isTail: isTail, isPinned: isPinned) {
                return tailIdx
            }
            if let bestIdx = smallestSpreadGapIndex(lengths: lengths, isPinned: isPinned) {
                return bestIdx
            }
        }
        return evictionVictim(stamps: stamps, capacity: capacity, isTail: isTail, isPinned: isPinned)
    }

    private static func firstUnpinnedTail(count: Int, isTail: [Bool], isPinned: [Bool]) -> Int? {
        for i in 1 ..< (count - 1) {
            let tail = i < isTail.count && isTail[i]
            let pinned = i < isPinned.count && isPinned[i]
            if tail && !pinned { return i }
        }
        return nil
    }

    private static func smallestSpreadGapIndex(lengths: [Int], isPinned: [Bool]) -> Int? {
        let n = lengths.count
        var bestIdx: Int?
        var bestGap = 0.0
        for i in 1 ..< (n - 1) {
            if i < isPinned.count && isPinned[i] { continue }
            let span = Double(lengths[n - 1] - lengths[i - 1])
            guard span > 0 else { continue }
            let gap = Double(lengths[i + 1] - lengths[i - 1]) / span
            if bestIdx == nil || gap < bestGap {
                bestIdx = i
                bestGap = gap
            }
        }
        return bestIdx
    }
}

public enum PromptCacheRewindKeep {
    public static func shouldSkipPark(
        liveTokens: [Int],
        promptTokens: [Int],
        resume: Int,
        maxSuffix: Int
    ) -> Bool {
        guard maxSuffix > 0, resume > 0 else { return false }
        let liveN = liveTokens.count
        guard liveN > resume, liveN - resume <= maxSuffix else { return false }
        guard resume * 2 >= liveN, promptTokens.count >= resume else { return false }
        return liveTokens.prefix(resume).elementsEqual(promptTokens.prefix(resume))
    }
}

extension PromptCacheTree {
    private struct EvictionCandidate {
        let node: PromptCacheNode
        let reach: Int
        let isLeaf: Bool
    }

    func stratumEvictionVictim(
        overBytes: Bool,
        overBudget: Bool,
        overSnapshots: Bool
    ) -> PromptCacheNode? {
        let collected = collectEvictionCandidates(
            overBytes: overBytes,
            overBudget: overBudget,
            overSnapshots: overSnapshots
        )
        let candidates = collected.candidates
        guard !candidates.isEmpty else { return nil }
        if tailEvictFirst, let tailVictim = oldestTailCandidate(in: candidates, maxClock: collected.maxClock) {
            return tailVictim
        }
        if spreadEviction, let spreadVictim = spreadCandidate(in: candidates) {
            return spreadVictim
        }
        return lruCandidate(in: candidates)
    }

    func markTailIfNeeded(_ leaf: PromptCacheNode, totalTokens: Int, matched: Int) {
        guard tailEvictFirst, matched > 0 else { return }
        if PromptCacheTailPlanner.nearTailBoundary(
            totalTokens: totalTokens, doneTokens: matched, chunkSize: 1024
        ) != nil {
            leaf.isTailCheckpoint = true
        }
    }

    func shouldSkipRewindStore(
        under path: [Step],
        incoming: [Int],
        matched: Int,
        maxSuffix: Int
    ) -> Bool {
        guard maxSuffix > 0, matched > 0, let parent = path.last?.node else { return false }
        let prefix = Array(incoming.prefix(matched))
        for child in parent.children.values where !child.tokens.isEmpty {
            let liveTokens = prefix + child.tokens
            if PromptCacheRewindKeep.shouldSkipPark(
                liveTokens: liveTokens, promptTokens: incoming, resume: matched, maxSuffix: maxSuffix
            ) {
                return true
            }
        }
        return false
    }

    private func collectEvictionCandidates(
        overBytes: Bool,
        overBudget: Bool,
        overSnapshots: Bool
    ) -> (candidates: [EvictionCandidate], maxClock: Int) {
        var candidates: [EvictionCandidate] = []
        var pending = roots.values.map { (node: $0, depth: 0) }
        var maxClock = Int.min
        while let (node, depth) = pending.popLast() {
            let reach = depth + node.tokens.count
            pending.append(contentsOf: node.children.values.map { ($0, reach) })
            let isLeaf = node.children.isEmpty
            guard node.pins == 0, !node.tokens.isEmpty else { continue }
            maxClock = max(maxClock, node.lastUse)
            let eligible = (overBudget && isLeaf) || ((overBytes || overSnapshots) && node.snapshot != nil)
            if eligible {
                candidates.append(EvictionCandidate(node: node, reach: reach, isLeaf: isLeaf))
            }
        }
        return (candidates, maxClock)
    }

    private func oldestTailCandidate(in candidates: [EvictionCandidate], maxClock: Int) -> PromptCacheNode? {
        candidates
            .filter { $0.node.isTailCheckpoint && $0.node.lastUse < maxClock }
            .min { $0.node.lastUse < $1.node.lastUse }?.node
    }

    private func spreadCandidate(in candidates: [EvictionCandidate]) -> PromptCacheNode? {
        guard candidates.count >= 3 else { return nil }
        let sorted = candidates.sorted { $0.reach < $1.reach }
        let idx = PromptCacheSpreadPolicy.spreadVictim(
            lengths: sorted.map(\.reach),
            stamps: sorted.map(\.node.lastUse),
            capacity: sorted.count,
            isTail: sorted.map(\.node.isTailCheckpoint)
        )
        guard idx >= 0 && idx < sorted.count else { return nil }
        return sorted[idx].node
    }

    private func lruCandidate(in candidates: [EvictionCandidate]) -> PromptCacheNode? {
        candidates.min { lhs, rhs in
            let lRank = (lhs.node.orphanOffset == nil ? 1 : 0, lhs.node.lastUse, lhs.isLeaf ? 1 : 0, lhs.reach)
            let rRank = (rhs.node.orphanOffset == nil ? 1 : 0, rhs.node.lastUse, rhs.isLeaf ? 1 : 0, rhs.reach)
            return lRank < rRank
        }?.node
    }
}

import Foundation
import MLX
import MLXLMCommon

public struct DFlashLineageEntry: Sendable {
    public let tokenHistory: [Int]
    public let highWaterPos: Int
    public let floor: Int
    public let fp16RowLog: MaterializedArray
    public let lastUsedTick: UInt64

    public init(
        tokenHistory: [Int],
        highWaterPos: Int,
        floor: Int,
        fp16RowLog: MaterializedArray,
        lastUsedTick: UInt64
    ) {
        self.tokenHistory = tokenHistory
        self.highWaterPos = highWaterPos
        self.floor = floor
        self.fp16RowLog = fp16RowLog
        self.lastUsedTick = lastUsedTick
    }
}

public struct DFlashLineageRestoreOutcome: Equatable, Sendable {
    public let rebuiltRows: Int
    public let activeFloor: Int
    public let restoredFromStash: Bool
    public let epoch: UInt64
}

public final class DFlash2LineageStash {
    public let stashMax: Int
    public private(set) var entries: [DFlashLineageEntry] = []
    public private(set) var currentHistory: [Int] = []
    public private(set) var highWaterPos: Int = 0
    public private(set) var epoch: UInt64 = 0
    private var tick: UInt64 = 0

    public init(stashMax: Int = 4) {
        self.stashMax = max(0, stashMax)
    }

    public func noteTokens(_ tokens: [Int], startPos: Int) {
        guard startPos >= 0 else { return }
        if currentHistory.count > startPos {
            currentHistory = Array(currentHistory.prefix(startPos))
        }
        guard currentHistory.count == startPos else { return }
        currentHistory.append(contentsOf: tokens)
    }

    public func noteContextUpdated(throughPos pos: Int) {
        highWaterPos = max(highWaterPos, pos)
    }

    public func beginRequest(
        tokenIDs: [Int],
        resume: Int,
        ringCache: DFlashRingKVCache,
        rebuildFromRowLog: (MLXArray, Int) -> Void
    ) -> DFlashLineageRestoreOutcome {
        let clampedResume = max(0, min(resume, tokenIDs.count))
        let lcp = longestCommonPrefix(currentHistory, tokenIDs, limit: clampedResume)
        let replacedUnresumed = clampedResume == 0 && highWaterPos > 0 && !currentHistory.isEmpty
            && (tokenIDs.count < highWaterPos || !currentHistory.prefix(highWaterPos).elementsEqual(tokenIDs.prefix(highWaterPos)))
        let stale = (highWaterPos > lcp && lcp < clampedResume)
            || (!currentHistory.isEmpty && lcp < clampedResume)
            || (currentHistory.isEmpty && !entries.isEmpty && clampedResume > 0)
            || replacedUnresumed
        var outcome = DFlashLineageRestoreOutcome(
            rebuiltRows: 0,
            activeFloor: ringCache.floor,
            restoredFromStash: false,
            epoch: epoch
        )
        if stale {
            outcome = handleStaleLineage(
                tokenIDs: tokenIDs,
                resume: clampedResume,
                ringCache: ringCache,
                rebuildFromRowLog: rebuildFromRowLog
            )
        } else {
            let newFloor = min(ringCache.floor, clampedResume)
            ringCache.floor = newFloor
            outcome = DFlashLineageRestoreOutcome(
                rebuiltRows: 0,
                activeFloor: newFloor,
                restoredFromStash: false,
                epoch: epoch
            )
        }
        currentHistory = tokenIDs
        return outcome
    }

    private func handleStaleLineage(
        tokenIDs: [Int],
        resume: Int,
        ringCache: DFlashRingKVCache,
        rebuildFromRowLog: (MLXArray, Int) -> Void
    ) -> DFlashLineageRestoreOutcome {
        stashCurrentIfNeeded(ringCache: ringCache)
        let lo = max(0, resume - (ringCache.window - 1))
        let requiresFull = !ringCache.fullAttentionLayers.isEmpty
        let matchIdx = bestMatchingStashIndex(
            tokenIDs: tokenIDs,
            resume: resume,
            lo: lo,
            ringSize: ringCache.ringSize,
            requiresFullCoverage: requiresFull
        )
        var restored: DFlashLineageEntry?
        if let idx = matchIdx {
            restored = entries.remove(at: idx)
        }
        evictOverflow()
        epoch += 1
        guard let match = restored else {
            return resetUnrestored(resume: resume, ringCache: ringCache)
        }
        let rEnd = min(resume, match.highWaterPos)
        let from = requiresFull ? match.floor : max(lo, match.floor)
        let earliestInLog = max(match.floor, match.highWaterPos - ringCache.ringSize)
        guard (!requiresFull || match.highWaterPos >= resume), from >= earliestInLog, from < rEnd else {
            return resetUnrestored(resume: resume, ringCache: ringCache)
        }
        let restoredLog = match.fp16RowLog[.ellipsis]
        ringCache.prepareForLineageRebuild(compactRowLog: restoredLog, floor: from)
        let count = rEnd - from
        let rows = ringCache.gatherRowLog(startPos: from, count: count)
        rebuildFromRowLog(rows, from)
        ringCache.resetForLineage(floor: from, position: rEnd)
        highWaterPos = rEnd
        return DFlashLineageRestoreOutcome(
            rebuiltRows: count,
            activeFloor: from,
            restoredFromStash: true,
            epoch: epoch
        )
    }

    private func resetUnrestored(resume: Int, ringCache: DFlashRingKVCache) -> DFlashLineageRestoreOutcome {
        ringCache.clearFastLinearState()
        ringCache.resetForLineage(floor: resume, position: resume)
        highWaterPos = 0
        return DFlashLineageRestoreOutcome(
            rebuiltRows: 0,
            activeFloor: resume,
            restoredFromStash: false,
            epoch: epoch
        )
    }

    private func stashCurrentIfNeeded(ringCache: DFlashRingKVCache) {
        guard stashMax > 0, highWaterPos > 0, !currentHistory.isEmpty else { return }
        ringCache.flushRowLogToRing()
        eval(ringCache.compactRowLog)
        tick += 1
        entries.append(DFlashLineageEntry(
            tokenHistory: currentHistory,
            highWaterPos: highWaterPos,
            floor: ringCache.floor,
            fp16RowLog: ringCache.compactRowLog.materialized(),
            lastUsedTick: tick
        ))
    }

    private func bestMatchingStashIndex(
        tokenIDs: [Int],
        resume: Int,
        lo: Int,
        ringSize: Int,
        requiresFullCoverage: Bool = false
    ) -> Int? {
        guard resume > 0 else { return nil }
        var bestIdx: Int?
        for (idx, entry) in entries.enumerated() {
            if requiresFullCoverage {
                if entry.highWaterPos < resume { continue }
                if entry.highWaterPos - ringSize > entry.floor { continue }
            } else {
                if entry.highWaterPos + 256 < resume { continue }
                if entry.highWaterPos - ringSize > lo { continue }
            }
            if entry.tokenHistory.count < resume { continue }
            let matched = longestCommonPrefix(entry.tokenHistory, tokenIDs, limit: resume)
            if matched < resume { continue }
            if let existing = bestIdx {
                if entry.lastUsedTick > entries[existing].lastUsedTick { bestIdx = idx }
            } else {
                bestIdx = idx
            }
        }
        return bestIdx
    }

    private func evictOverflow() {
        while entries.count > stashMax {
            guard let oldestIdx = entries.indices.min(by: { entries[$0].lastUsedTick < entries[$1].lastUsedTick }) else {
                break
            }
            entries.remove(at: oldestIdx)
        }
    }

    private func longestCommonPrefix(_ lhs: [Int], _ rhs: [Int], limit: Int) -> Int {
        let cap = min(limit, min(lhs.count, rhs.count))
        var count = 0
        while count < cap && lhs[count] == rhs[count] {
            count += 1
        }
        return count
    }
}

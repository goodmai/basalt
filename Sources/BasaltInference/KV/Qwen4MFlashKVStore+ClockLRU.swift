import BasaltCore
import Foundation

extension Qwen4MFlashKVStore {
    func assignWriteSlot(
        layer: Int,
        block: Int,
        pos0: Int,
        flushJobs: inout [MFlashIOJob]
    ) -> (index: Int, newlyAssigned: Bool) {
        let existing = Int(layers[layer].blkToSlot[block])
        if existing >= 0 {
            layers[layer].slotEpoch[existing] = layers[layer].epoch
            layers[layer].slotRef[existing] = 1
            layers[layer].slotDirty[existing] = 1
            return (existing, false)
        }
        let s = allocSlot(layer: layer, newBlock: block, flushJobs: &flushJobs)
        layers[layer].slotEpoch[s] = layers[layer].epoch
        layers[layer].slotRef[s] = 1
        layers[layer].slotDirty[s] = 1
        return (s, true)
    }

    func collectResolveMisses(
        layer: Int,
        tokenCount: Int,
        pos0: Int,
        qids: inout [Int32],
        budget: Int,
        initIdentityIfSmall: Bool
    ) -> [Int] {
        var misses: [Int] = []
        misses.reserveCapacity(256)
        for t in 0 ..< tokenCount {
            let nKV = pos0 + t + 1
            let width = min(nKV, budget)
            let rowBase = t * budget
            if initIdentityIfSmall && nKV <= budget {
                for c in 0 ..< width { qids[rowBase + c] = Int32(c) }
            }
            var prevB = -1
            for c in 0 ..< width {
                let cell = Int(qids[rowBase + c])
                if cell < 0 { continue }
                let b = cell / config.blockCells
                guard b >= 0, b < layers[layer].blkToSlot.count else { continue }
                if b == prevB { continue }
                prevB = b
                let s = Int(layers[layer].blkToSlot[b])
                if s >= 0 {
                    layers[layer].slotEpoch[s] = layers[layer].epoch
                    layers[layer].slotRef[s] = 1
                    stats.hits += 1
                } else if s == -1 {
                    layers[layer].blkToSlot[b] = -2
                    misses.append(b)
                }
            }
        }
        return misses
    }

    func fetchMissingBlocks(layer: Int, missBlocks: [Int]) throws(BasaltError) {
        defer { clearPendingMissSentinels(layer: layer, missBlocks: missBlocks) }
        guard missBlocks.count <= config.hotBlockCount else {
            throw .inferenceHardwareFailure(reason: "mflashkv: miss blocks (\(missBlocks.count)) exceed hot pool (\(config.hotBlockCount))")
        }
        let plan = prepareMissJobs(layer: layer, missBlocks: missBlocks)
        if !plan.flushJobs.isEmpty { try executeJobs(plan.flushJobs) }
        for s in plan.zeroSlots { pools[layer].zeroSlot(s, config: config) }
        if !plan.readJobs.isEmpty { try executeJobs(plan.readJobs) }
        stats.misses += UInt64(plan.readJobs.count)
    }

    func fetchMissingBlocksParallel(layer: Int, missBlocks: [Int]) async throws(BasaltError) {
        defer { clearPendingMissSentinels(layer: layer, missBlocks: missBlocks) }
        guard missBlocks.count <= config.hotBlockCount else {
            throw .inferenceHardwareFailure(reason: "mflashkv: miss blocks (\(missBlocks.count)) exceed hot pool (\(config.hotBlockCount))")
        }
        let plan = prepareMissJobs(layer: layer, missBlocks: missBlocks)
        if !plan.flushJobs.isEmpty { try await executeJobsParallel(plan.flushJobs) }
        for s in plan.zeroSlots { pools[layer].zeroSlot(s, config: config) }
        if !plan.readJobs.isEmpty { try await executeJobsParallel(plan.readJobs) }
        stats.misses += UInt64(plan.readJobs.count)
    }

    private func clearPendingMissSentinels(layer: Int, missBlocks: [Int]) {
        for b in missBlocks where b >= 0 && b < layers[layer].blkToSlot.count && layers[layer].blkToSlot[b] == -2 {
            layers[layer].blkToSlot[b] = -1
        }
    }

    private func prepareMissJobs(
        layer: Int,
        missBlocks: [Int]
    ) -> (flushJobs: [MFlashIOJob], readJobs: [MFlashIOJob], zeroSlots: [Int]) {
        var flushJobs: [MFlashIOJob] = []
        var readJobs: [MFlashIOJob] = []
        var zeroSlots: [Int] = []
        var batchSlots: Set<Int> = []
        for b in missBlocks.sorted() {
            layers[layer].blkToSlot[b] = -1
            let s = allocSlot(layer: layer, newBlock: b, flushJobs: &flushJobs, protectedSlots: batchSlots)
            batchSlots.insert(s)
            layers[layer].slotEpoch[s] = layers[layer].epoch
            layers[layer].slotRef[s] = 1
            layers[layer].slotDirty[s] = 0
            if layers[layer].blkOnDisk[b] != 0 {
                readJobs.append(MFlashIOJob(isWrite: false, layer: layer, block: b, slot: s))
            } else {
                zeroSlots.append(s)
            }
        }
        return (flushJobs, readJobs, zeroSlots)
    }
}

extension Qwen4MFlashKVStore {
    func rewriteQidsToPhysical(layer: Int, tokenCount: Int, pos0: Int, qids: inout [Int32], budget: Int) {
        for t in 0 ..< tokenCount {
            let width = min(pos0 + t + 1, budget)
            let rowBase = t * budget
            for c in 0 ..< width {
                let cell = Int(qids[rowBase + c])
                if cell < 0 { continue }
                let b = cell / config.blockCells
                guard b >= 0, b < layers[layer].blkToSlot.count else {
                    qids[rowBase + c] = -1
                    continue
                }
                let s = Int(layers[layer].blkToSlot[b])
                guard s >= 0 else {
                    qids[rowBase + c] = -1
                    continue
                }
                qids[rowBase + c] = Int32(s * config.blockCells + (cell % config.blockCells))
            }
        }
    }

    func dirtyJobs(forLayer layer: Int) -> [MFlashIOJob] {
        var jobs: [MFlashIOJob] = []
        for s in 0 ..< config.hotBlockCount {
            let blk = Int(layers[layer].slotToBlk[s])
            if layers[layer].slotDirty[s] != 0 && blk >= 0 {
                jobs.append(MFlashIOJob(isWrite: true, layer: layer, block: blk, slot: s))
                layers[layer].slotDirty[s] = 0
                layers[layer].blkOnDisk[blk] = 1
            }
        }
        return jobs
    }

    func allocSlot(
        layer: Int, newBlock: Int, flushJobs: inout [MFlashIOJob], protectedSlots: Set<Int> = []
    ) -> Int {
        let hot = config.hotBlockCount
        if layers[layer].usedSlots < hot {
            if let free = findLinearFreeSlot(layer: layer, newBlock: newBlock, hot: hot) {
                layers[layer].usedSlots += 1
                layers[layer].slotToBlk[free] = Int32(newBlock)
                layers[layer].blkToSlot[newBlock] = Int32(free)
                return free
            }
        }
        let victim = clockSweepVictim(layer: layer, hot: hot, protectedSlots: protectedSlots)
        let oldBlk = Int(layers[layer].slotToBlk[victim])
        if oldBlk >= 0 {
            if layers[layer].slotDirty[victim] != 0 {
                flushJobs.append(MFlashIOJob(isWrite: true, layer: layer, block: oldBlk, slot: victim))
                layers[layer].slotDirty[victim] = 0
                layers[layer].blkOnDisk[oldBlk] = 1
            }
            layers[layer].blkToSlot[oldBlk] = -1
            layers[layer].evictedAny = true
            stats.evicts += 1
        }
        layers[layer].slotToBlk[victim] = Int32(newBlock)
        layers[layer].blkToSlot[newBlock] = Int32(victim)
        return victim
    }

    private func findLinearFreeSlot(layer: Int, newBlock: Int, hot: Int) -> Int? {
        if newBlock < hot && layers[layer].slotToBlk[newBlock] < 0 {
            return newBlock
        }
        for i in 0 ..< hot {
            let cand = (layers[layer].clockHand + i) % hot
            if layers[layer].slotToBlk[cand] < 0 {
                layers[layer].clockHand = (cand + 1) % hot
                return cand
            }
        }
        return nil
    }

    private func clockSweepVictim(layer: Int, hot: Int, protectedSlots: Set<Int>) -> Int {
        for pass in 0 ..< 4 {
            let allowSinks = pass >= 2
            let allowEpoch = pass >= 3
            for _ in 0 ..< hot {
                let s = layers[layer].clockHand
                layers[layer].clockHand = (s + 1) % hot
                if protectedSlots.contains(s) { continue }
                if !allowEpoch && layers[layer].slotEpoch[s] == layers[layer].epoch { continue }
                let oldB = Int(layers[layer].slotToBlk[s])
                if !allowSinks && oldB >= 0 && oldB < config.sinkBlocks { continue }
                if pass == 0 && layers[layer].slotRef[s] != 0 {
                    layers[layer].slotRef[s] = 0
                    continue
                }
                return s
            }
        }
        let fallback = layers[layer].clockHand
        layers[layer].clockHand = (fallback + 1) % hot
        return fallback
    }
}

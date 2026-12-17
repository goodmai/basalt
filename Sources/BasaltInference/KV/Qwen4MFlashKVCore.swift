import BasaltCore
import Foundation

public struct MFlashKVLayout: Sendable, Equatable {
    public let blockCells: Int
    public let kRowBytes: Int
    public let vRowBytes: Int
    public let scRowBytes: Int

    public init(blockCells: Int = 4, kRowBytes: Int, vRowBytes: Int, scRowBytes: Int = 0) {
        self.blockCells = max(1, blockCells)
        self.kRowBytes = max(1, kRowBytes)
        self.vRowBytes = max(1, vRowBytes)
        self.scRowBytes = max(0, scRowBytes)
    }
}

public struct MFlashKVConfig: Sendable, Equatable {
    public let layerCount: Int
    public let maxCells: Int
    public let hotCellsRequested: Int
    public let blockCells: Int
    public let kRowBytes: Int
    public let vRowBytes: Int
    public let scRowBytes: Int
    public var sinkBlocks: Int = 128
    public var minimumHotBlocks: Int = 2048
    public var osCache: Bool = false

    public init(
        layerCount: Int,
        maxCells: Int,
        hotCellsRequested: Int,
        layout: MFlashKVLayout
    ) {
        self.layerCount = max(1, layerCount)
        self.blockCells = layout.blockCells
        self.maxCells = max(layout.blockCells, maxCells)
        self.hotCellsRequested = max(layout.blockCells, hotCellsRequested)
        self.kRowBytes = layout.kRowBytes
        self.vRowBytes = layout.vRowBytes
        self.scRowBytes = layout.scRowBytes
    }

    public var logicalBlockCount: Int {
        (maxCells + blockCells - 1) / blockCells
    }

    public var hotBlockCount: Int {
        let requested = max(minimumHotBlocks, (hotCellsRequested + blockCells - 1) / blockCells)
        return min(requested, logicalBlockCount)
    }

    public var hotCells: Int {
        hotBlockCount * blockCells
    }

    public var maxBatchBlocks: Int {
        if hotBlockCount >= 530 {
            return max(514, hotBlockCount - sinkBlocks - 16)
        }
        return max(1, hotBlockCount - min(sinkBlocks, hotBlockCount / 4) - 1)
    }

    public var lenK: Int { blockCells * kRowBytes }
    public var lenV: Int { blockCells * vRowBytes }
    public var lenSc: Int { blockCells * scRowBytes }
    public var offK: Int { 0 }
    public var offV: Int { lenK }
    public var offKs: Int { lenK + lenV }
    public var offVs: Int { lenK + lenV + lenSc }
    public var rawBlockBytes: Int { offVs + lenSc }
    public var diskBlockBytes: Int { (rawBlockBytes + 4095) & ~4095 }

    public func diskOffset(layer: Int, block: Int) -> Int64 {
        let idx = Int64(layer) * Int64(logicalBlockCount) + Int64(block)
        return idx * Int64(diskBlockBytes)
    }
}

public struct MFlashIOJob: Sendable, Equatable {
    public let isWrite: Bool
    public let layer: Int
    public let block: Int
    public let slot: Int
}

public struct MFlashIORun: Sendable, Equatable {
    public static let maxRunBlocks = 64
    public static let maxReadGap = 4

    public let isWrite: Bool
    public let layer: Int
    public let block0: Int
    public var span: Int
    public var blockOffsets: [Int]
    public var slots: [Int]

    public var count: Int { slots.count }

    public static func coalesce(_ jobs: [MFlashIOJob]) -> [MFlashIORun] {
        guard !jobs.isEmpty else { return [] }
        let sorted = jobs.sorted { lhs, rhs in
            if lhs.isWrite != rhs.isWrite { return !lhs.isWrite && rhs.isWrite }
            if lhs.layer != rhs.layer { return lhs.layer < rhs.layer }
            return lhs.block < rhs.block
        }
        var runs: [MFlashIORun] = []
        runs.reserveCapacity(sorted.count)
        for job in sorted {
            if let lastIndex = runs.indices.last, canMerge(runs[lastIndex], with: job) {
                let offset = job.block - runs[lastIndex].block0
                runs[lastIndex].blockOffsets.append(offset)
                runs[lastIndex].slots.append(job.slot)
                runs[lastIndex].span = offset + 1
                continue
            }
            runs.append(MFlashIORun(
                isWrite: job.isWrite,
                layer: job.layer,
                block0: job.block,
                span: 1,
                blockOffsets: [0],
                slots: [job.slot]
            ))
        }
        return runs
    }

    private static func canMerge(_ run: MFlashIORun, with job: MFlashIOJob) -> Bool {
        guard run.isWrite == job.isWrite, run.layer == job.layer else { return false }
        let newSpan = job.block - run.block0 + 1
        let gap = job.block - (run.block0 + run.span)
        guard run.count < maxRunBlocks, newSpan <= maxRunBlocks else { return false }
        return job.isWrite ? gap == 0 : (gap >= 0 && gap <= maxReadGap)
    }
}

public struct MFlashLayerState: Sendable {
    public var blkToSlot: [Int32]
    public var blkOnDisk: [UInt8]
    public var slotToBlk: [Int32]
    public var slotDirty: [UInt8]
    public var slotRef: [UInt8]
    public var slotEpoch: [UInt32]
    public var clockHand: Int = 0
    public var epoch: UInt32 = 1
    public var usedSlots: Int = 0
    public var evictedAny: Bool = false

    public init(logicalBlocks: Int, hotBlocks: Int) {
        self.blkToSlot = [Int32](repeating: -1, count: logicalBlocks)
        self.blkOnDisk = [UInt8](repeating: 0, count: logicalBlocks)
        self.slotToBlk = [Int32](repeating: -1, count: hotBlocks)
        self.slotDirty = [UInt8](repeating: 0, count: hotBlocks)
        self.slotRef = [UInt8](repeating: 0, count: hotBlocks)
        self.slotEpoch = [UInt32](repeating: 0, count: hotBlocks)
    }

    public mutating func reset(clearDiskFlags: Bool) {
        blkToSlot = [Int32](repeating: -1, count: blkToSlot.count)
        if clearDiskFlags {
            blkOnDisk = [UInt8](repeating: 0, count: blkOnDisk.count)
        }
        slotToBlk = [Int32](repeating: -1, count: slotToBlk.count)
        slotDirty = [UInt8](repeating: 0, count: slotDirty.count)
        slotRef = [UInt8](repeating: 0, count: slotRef.count)
        slotEpoch = [UInt32](repeating: 0, count: slotEpoch.count)
        clockHand = 0
        epoch = 1
        usedSlots = 0
        evictedAny = false
    }

    public mutating func bumpEpoch() {
        epoch &+= 1
        if epoch == 0 {
            slotEpoch = [UInt32](repeating: 0, count: slotEpoch.count)
            epoch = 1
        }
    }
}

public struct MFlashKVStats: Sendable, Equatable {
    public var hits: UInt64 = 0
    public var misses: UInt64 = 0
    public var evicts: UInt64 = 0
    public var flushes: UInt64 = 0
    public var readBytes: UInt64 = 0
    public var writeBytes: UInt64 = 0
}

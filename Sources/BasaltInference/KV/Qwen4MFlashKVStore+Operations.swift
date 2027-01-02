import BasaltCore
import Foundation
import MLX

public final class Qwen4MFlashKVStore {
    public let config: MFlashKVConfig
    var backingFile: MFlashUnlinkedFile?
    public internal(set) var layers: [MFlashLayerState]
    public internal(set) var pools: [MFlashHotPoolBuffers]
    public internal(set) var stats = MFlashKVStats()

    public init(config: MFlashKVConfig, directory: URL? = nil) throws(BasaltError) {
        self.config = config
        self.backingFile = try MFlashUnlinkedFile(directory: directory, osCache: config.osCache)
        let logBlks = config.logicalBlockCount
        let hotBlks = config.hotBlockCount
        self.layers = (0 ..< config.layerCount).map { _ in
            MFlashLayerState(logicalBlocks: logBlks, hotBlocks: hotBlks)
        }
        self.pools = (0 ..< config.layerCount).map { _ in
            MFlashHotPoolBuffers(config: config)
        }
    }

    public var isUnlinked: Bool { backingFile?.wasUnlinked ?? false }
    public var noCacheEnabled: Bool { backingFile?.noCacheApplied ?? false }
    public var readAheadDisabled: Bool { backingFile?.readAheadDisabled ?? false }

    public func hasEvicted(layer: Int) -> Bool {
        guard layer >= 0, layer < layers.count else { return false }
        return layers[layer].evictedAny
    }

    public func resetLayer(_ layer: Int, clearDiskFlags: Bool = false) {
        guard layer >= 0, layer < layers.count else { return }
        layers[layer].reset(clearDiskFlags: clearDiskFlags)
    }

    public func resetAll(clearDiskFlags: Bool = true) {
        for idx in layers.indices {
            layers[idx].reset(clearDiskFlags: clearDiskFlags)
        }
    }

    public func close() {
        backingFile?.close()
        backingFile = nil
    }

    public func prepareWrite(layer: Int, pos0: Int, count: Int) throws(BasaltError) -> [Int32] {
        guard layer >= 0, layer < layers.count, count > 0 else { return [] }
        guard pos0 >= 0, pos0 <= config.maxCells, count <= config.maxCells - pos0 else {
            throw .invalidRequestStructure(details: "mflashkv: write pos0=\(pos0) count=\(count) exceeds maxCells \(config.maxCells)")
        }
        let b0 = pos0 / config.blockCells
        let b1 = (pos0 + count - 1) / config.blockCells
        guard b1 - b0 + 1 <= config.hotBlockCount else {
            throw .invalidRequestStructure(details: "mflashkv: write spans \(b1 - b0 + 1) blocks, exceeding hot pool \(config.hotBlockCount)")
        }
        layers[layer].bumpEpoch()
        var flushJobs: [MFlashIOJob] = []
        var partialSlots: [Int] = []
        for b in b0 ... b1 {
            let slot = assignWriteSlot(layer: layer, block: b, pos0: pos0, flushJobs: &flushJobs)
            if pos0 > b * config.blockCells && layers[layer].blkOnDisk[b] != 0 && slot.newlyAssigned {
                partialSlots.append(slot.index)
            }
        }
        if !flushJobs.isEmpty { try executeJobs(flushJobs) }
        if !partialSlots.isEmpty {
            let rjobs = partialSlots.map { s in
                MFlashIOJob(isWrite: false, layer: layer, block: Int(layers[layer].slotToBlk[s]), slot: s)
            }
            try executeJobs(rjobs)
            stats.misses += UInt64(rjobs.count)
        }
        return (0 ..< count).map { t in
            let cell = pos0 + t
            let block = cell / config.blockCells
            let slot = Int(layers[layer].blkToSlot[block])
            return Int32(slot * config.blockCells + (cell % config.blockCells))
        }
    }

    public func resolveQids(
        _ options: MFlashResolveOptions,
        qids: inout [Int32]
    ) throws(BasaltError) {
        let layer = options.layer
        guard layer >= 0, layer < layers.count, options.tokenCount > 0 else { return }
        if options.newEpoch { layers[layer].bumpEpoch() }
        let missBlocks = collectResolveMisses(
            layer: layer, tokenCount: options.tokenCount, pos0: options.pos0,
            qids: &qids, budget: options.budget, initIdentityIfSmall: options.initIdentityIfSmall
        )
        if !missBlocks.isEmpty {
            try fetchMissingBlocks(layer: layer, missBlocks: missBlocks)
        }
        rewriteQidsToPhysical(layer: layer, tokenCount: options.tokenCount, pos0: options.pos0, qids: &qids, budget: options.budget)
    }

    public func resolveQidsParallel(
        _ options: MFlashResolveOptions,
        qids: inout [Int32]
    ) async throws(BasaltError) {
        let layer = options.layer
        guard layer >= 0, layer < layers.count, options.tokenCount > 0 else { return }
        if options.newEpoch { layers[layer].bumpEpoch() }
        let missBlocks = collectResolveMisses(
            layer: layer, tokenCount: options.tokenCount, pos0: options.pos0,
            qids: &qids, budget: options.budget, initIdentityIfSmall: options.initIdentityIfSmall
        )
        if !missBlocks.isEmpty {
            try await fetchMissingBlocksParallel(layer: layer, missBlocks: missBlocks)
        }
        rewriteQidsToPhysical(layer: layer, tokenCount: options.tokenCount, pos0: options.pos0, qids: &qids, budget: options.budget)
    }

    public func flushLayer(_ layer: Int) throws(BasaltError) {
        guard layer >= 0, layer < layers.count else { return }
        let jobs = dirtyJobs(forLayer: layer)
        if !jobs.isEmpty { try executeJobs(jobs) }
    }

    public func flushAll() throws(BasaltError) {
        var jobs: [MFlashIOJob] = []
        for layer in layers.indices {
            jobs.append(contentsOf: dirtyJobs(forLayer: layer))
        }
        if !jobs.isEmpty { try executeJobs(jobs) }
    }

    public func writeHotCells(layer: Int, wmap: [Int32], keys: MLXArray, values: MLXArray) {
        guard layer >= 0, layer < pools.count, !wmap.isEmpty else { return }
        let kFlat = keys.transposed(0, 2, 1, 3).reshaped(wmap.count, -1)
        let vFlat = values.transposed(0, 2, 1, 3).reshaped(wmap.count, -1)
        eval(kFlat, vFlat)
        let kBytes = kFlat.asData(access: .copy).data
        let vBytes = vFlat.asData(access: .copy).data
        let pool = pools[layer]
        let kr = config.kRowBytes
        let vr = config.vRowBytes
        for (idx, phys) in wmap.enumerated() {
            let slot = Int(phys) / config.blockCells
            let row = Int(phys) % config.blockCells
            let dstK = slot * config.lenK + row * kr
            let dstV = slot * config.lenV + row * vr
            let srcK = idx * kr
            let srcV = idx * vr
            pool.kq.replaceSubrange(dstK ..< (dstK + kr), with: kBytes[srcK ..< (srcK + kr)])
            pool.vq.replaceSubrange(dstV ..< (dstV + vr), with: vBytes[srcV ..< (srcV + vr)])
        }
    }

    public func gatherPhysicalKV(layer: Int, physicalIds: [Int32], kvHeads: Int, headDim: Int, dtype: DType) -> (keys: MLXArray, values: MLXArray) {
        let count = physicalIds.count
        let kr = config.kRowBytes
        let vr = config.vRowBytes
        var kBytes = [UInt8](repeating: 0, count: count * kr)
        var vBytes = [UInt8](repeating: 0, count: count * vr)
        let pool = pools[layer]
        for (idx, phys) in physicalIds.enumerated() {
            guard phys >= 0 else { continue }
            let slot = Int(phys) / config.blockCells
            let row = Int(phys) % config.blockCells
            let srcK = slot * config.lenK + row * kr
            let srcV = slot * config.lenV + row * vr
            kBytes.replaceSubrange((idx * kr) ..< ((idx + 1) * kr), with: pool.kq[srcK ..< (srcK + kr)])
            vBytes.replaceSubrange((idx * vr) ..< ((idx + 1) * vr), with: pool.vq[srcV ..< (srcV + vr)])
        }
        let kArr = MLXArray(Data(kBytes), [1, count, kvHeads, headDim], dtype: dtype).transposed(0, 2, 1, 3)
        let vArr = MLXArray(Data(vBytes), [1, count, kvHeads, headDim], dtype: dtype).transposed(0, 2, 1, 3)
        return (kArr, vArr)
    }

    public func cloneRange(srcLayer: Int, dstLayer: Int, pos0: Int, count: Int) throws(BasaltError) {
        guard count > 0, srcLayer != dstLayer,
              srcLayer >= 0, dstLayer >= 0,
              srcLayer < layers.count, dstLayer < layers.count,
              let fd = backingFile?.descriptor, fd >= 0
        else { return }
        let b0 = pos0 / config.blockCells
        let b1 = (pos0 + count - 1) / config.blockCells
        let totalBlocks = b1 - b0 + 1
        var slab: [UInt8] = []
        for offB in stride(from: 0, to: totalBlocks, by: 256) {
            let cnt = min(256, totalBlocks - offB)
            let bb = b0 + offB
            let slabBytes = cnt * config.diskBlockBytes
            if slab.count < slabBytes { slab = [UInt8](repeating: 0, count: slabBytes) }
            let anySrcDisk = (0 ..< cnt).contains { i in
                layers[srcLayer].blkToSlot[bb + i] < 0 && layers[srcLayer].blkOnDisk[bb + i] != 0
            }
            if anySrcDisk {
                try MFlashUnlinkedFile.preadAll(descriptor: fd, into: &slab, count: slabBytes, offset: config.diskOffset(layer: srcLayer, block: bb))
            } else {
                slab.replaceSubrange(0 ..< slabBytes, with: repeatElement(UInt8(0), count: slabBytes))
            }
            copyCloneBatch(srcLayer: srcLayer, dstLayer: dstLayer, baseBlock: bb, count: cnt, slab: &slab)
            try MFlashUnlinkedFile.pwriteAll(descriptor: fd, buffer: slab, count: slabBytes, offset: config.diskOffset(layer: dstLayer, block: bb))
        }
    }
}

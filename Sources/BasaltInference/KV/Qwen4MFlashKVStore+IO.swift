import BasaltCore
import Foundation

extension Qwen4MFlashKVStore {
    func executeJobs(_ jobs: [MFlashIOJob]) throws(BasaltError) {
        guard let fd = backingFile?.descriptor, fd >= 0 else {
            throw .inferenceHardwareFailure(reason: "mflashkv: backing file closed")
        }
        let runs = MFlashIORun.coalesce(jobs)
        var scratch: [UInt8] = []
        for run in runs {
            let delta = try Self.executeRun(run, fd: fd, config: config, pool: pools[run.layer], scratch: &scratch)
            stats.flushes += delta.flushes
            stats.readBytes += delta.readBytes
            stats.writeBytes += delta.writeBytes
        }
    }

    func executeJobsParallel(_ jobs: [MFlashIOJob]) async throws(BasaltError) {
        guard let fd = backingFile?.descriptor, fd >= 0 else {
            throw .inferenceHardwareFailure(reason: "mflashkv: backing file closed")
        }
        let runs = MFlashIORun.coalesce(jobs)
        if runs.count <= 2 {
            try executeJobs(jobs)
            return
        }
        let ioFd = Darwin.dup(fd)
        guard ioFd >= 0 else {
            throw .inferenceHardwareFailure(reason: "mflashkv: dup failed with errno \(errno)")
        }
        defer { Darwin.close(ioFd) }
        let prepped = runs.enumerated().map { idx, run in
            prepareParallelTask(index: idx, run: run)
        }
        let completed = try await Self.runParallelIO(tasks: prepped, workerCount: min(6, runs.count), fd: ioFd)
        for item in completed {
            let run = runs[item.index]
            if run.isWrite {
                stats.flushes += UInt64(run.count)
                stats.writeBytes += UInt64(item.bytes)
            } else {
                for i in 0 ..< run.count {
                    Self.copySlabToSlot(
                        slab: item.slab, diskBase: run.blockOffsets[i] * config.diskBlockBytes,
                        pool: pools[run.layer], slot: run.slots[i], config: config
                    )
                }
                stats.readBytes += UInt64(item.bytes)
            }
        }
    }

    fileprivate struct ParallelIOTask: Sendable {
        let index: Int
        let isWrite: Bool
        let offset: Int64
        let totalBytes: Int
        let writeSlab: [UInt8]
    }

    fileprivate struct ParallelIOResult: Sendable {
        let index: Int
        let bytes: Int
        let slab: [UInt8]
    }

    private func prepareParallelTask(index: Int, run: MFlashIORun) -> ParallelIOTask {
        let totalBytes = run.span * config.diskBlockBytes
        let offset = config.diskOffset(layer: run.layer, block: run.block0)
        if !run.isWrite {
            return ParallelIOTask(index: index, isWrite: false, offset: offset, totalBytes: totalBytes, writeSlab: [])
        }
        var slab = [UInt8](repeating: 0, count: totalBytes)
        let pool = pools[run.layer]
        for i in 0 ..< run.count {
            Self.copySlotToSlab(
                pool: pool, slot: run.slots[i], slab: &slab,
                diskBase: run.blockOffsets[i] * config.diskBlockBytes, config: config
            )
        }
        return ParallelIOTask(index: index, isWrite: true, offset: offset, totalBytes: totalBytes, writeSlab: slab)
    }
}

extension Qwen4MFlashKVStore {
    private static func runParallelIO(
        tasks: [ParallelIOTask],
        workerCount: Int,
        fd: Int32
    ) async throws(BasaltError) -> [ParallelIOResult] {
        do {
            return try await withThrowingTaskGroup(of: [ParallelIOResult].self) { group in
                for worker in 0 ..< workerCount {
                    group.addTask { @concurrent in
                        var batch: [ParallelIOResult] = []
                        var idx = worker
                        while idx < tasks.count {
                            let task = tasks[idx]
                            if task.isWrite {
                                try MFlashUnlinkedFile.pwriteAll(
                                    descriptor: fd, buffer: task.writeSlab, count: task.totalBytes, offset: task.offset
                                )
                                batch.append(ParallelIOResult(index: task.index, bytes: task.totalBytes, slab: []))
                            } else {
                                var slab = [UInt8](repeating: 0, count: task.totalBytes)
                                try MFlashUnlinkedFile.preadAll(
                                    descriptor: fd, into: &slab, count: task.totalBytes, offset: task.offset
                                )
                                batch.append(ParallelIOResult(index: task.index, bytes: task.totalBytes, slab: slab))
                            }
                            idx += workerCount
                        }
                        return batch
                    }
                }
                var all: [ParallelIOResult] = []
                for try await part in group { all.append(contentsOf: part) }
                return all
            }
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .inferenceHardwareFailure(reason: "mflashkv parallel io failed: \(error)")
        }
    }

    func copyCloneBatch(srcLayer: Int, dstLayer: Int, baseBlock: Int, count: Int, slab: inout [UInt8]) {
        let srcState = layers[srcLayer]
        let dstState = layers[dstLayer]
        let srcPool = pools[srcLayer]
        let dstPool = pools[dstLayer]
        for i in 0 ..< count {
            let b = baseBlock + i
            let diskBase = i * config.diskBlockBytes
            let ss = Int(srcState.blkToSlot[b])
            if ss >= 0 {
                Self.copySlotToSlab(pool: srcPool, slot: ss, slab: &slab, diskBase: diskBase, config: config)
            }
            let sd = Int(dstState.blkToSlot[b])
            if sd >= 0 {
                Self.copySlabToSlot(slab: slab, diskBase: diskBase, pool: dstPool, slot: sd, config: config)
                layers[dstLayer].slotDirty[sd] = 0
            }
            layers[dstLayer].blkOnDisk[b] = 1
        }
    }
}

extension Qwen4MFlashKVStore {
    private static func executeRun(
        _ run: MFlashIORun,
        fd: Int32,
        config: MFlashKVConfig,
        pool: MFlashHotPoolBuffers,
        scratch: inout [UInt8]
    ) throws(BasaltError) -> (flushes: UInt64, readBytes: UInt64, writeBytes: UInt64) {
        let totalBytes = run.span * config.diskBlockBytes
        let offset = config.diskOffset(layer: run.layer, block: run.block0)
        if scratch.count < totalBytes {
            scratch = [UInt8](repeating: 0, count: totalBytes)
        }
        if run.isWrite {
            if config.diskBlockBytes > config.rawBlockBytes {
                scratch.replaceSubrange(0 ..< totalBytes, with: repeatElement(UInt8(0), count: totalBytes))
            }
            for i in 0 ..< run.count {
                let diskBase = run.blockOffsets[i] * config.diskBlockBytes
                copySlotToSlab(pool: pool, slot: run.slots[i], slab: &scratch, diskBase: diskBase, config: config)
            }
            try MFlashUnlinkedFile.pwriteAll(descriptor: fd, buffer: scratch, count: totalBytes, offset: offset)
            return (UInt64(run.count), 0, UInt64(totalBytes))
        }
        try MFlashUnlinkedFile.preadAll(descriptor: fd, into: &scratch, count: totalBytes, offset: offset)
        for i in 0 ..< run.count {
            let diskBase = run.blockOffsets[i] * config.diskBlockBytes
            copySlabToSlot(slab: scratch, diskBase: diskBase, pool: pool, slot: run.slots[i], config: config)
        }
        return (0, UInt64(totalBytes), 0)
    }

    private static func copySlotToSlab(
        pool: MFlashHotPoolBuffers,
        slot: Int,
        slab: inout [UInt8],
        diskBase: Int,
        config: MFlashKVConfig
    ) {
        copyBytes(from: pool.kq, srcOff: slot * config.lenK, to: &slab, dstOff: diskBase + config.offK, count: config.lenK)
        copyBytes(from: pool.vq, srcOff: slot * config.lenV, to: &slab, dstOff: diskBase + config.offV, count: config.lenV)
        copyBytes(from: pool.ksc, srcOff: slot * config.lenSc, to: &slab, dstOff: diskBase + config.offKs, count: config.lenSc)
        copyBytes(from: pool.vsc, srcOff: slot * config.lenSc, to: &slab, dstOff: diskBase + config.offVs, count: config.lenSc)
    }

    private static func copySlabToSlot(
        slab: [UInt8],
        diskBase: Int,
        pool: MFlashHotPoolBuffers,
        slot: Int,
        config: MFlashKVConfig
    ) {
        copyBytes(from: slab, srcOff: diskBase + config.offK, to: &pool.kq, dstOff: slot * config.lenK, count: config.lenK)
        copyBytes(from: slab, srcOff: diskBase + config.offV, to: &pool.vq, dstOff: slot * config.lenV, count: config.lenV)
        copyBytes(from: slab, srcOff: diskBase + config.offKs, to: &pool.ksc, dstOff: slot * config.lenSc, count: config.lenSc)
        copyBytes(from: slab, srcOff: diskBase + config.offVs, to: &pool.vsc, dstOff: slot * config.lenSc, count: config.lenSc)
    }

    private static func copyBytes(
        from src: [UInt8],
        srcOff: Int,
        to dst: inout [UInt8],
        dstOff: Int,
        count: Int
    ) {
        guard count > 0, srcOff + count <= src.count, dstOff + count <= dst.count else { return }
        dst.replaceSubrange(dstOff ..< (dstOff + count), with: src[srcOff ..< (srcOff + count)])
    }
}

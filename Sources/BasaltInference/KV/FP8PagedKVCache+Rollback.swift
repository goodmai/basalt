import Foundation
import MLX
import MLXLMCommon

extension FP8PagedKVCache {
    struct FlushHistory {
        var startLens: [Int]
        var keys: MLXArray
        var values: MLXArray
    }

    var maxRollbackTokens: Int { max(flushThreshold * 4, 128) }

    func canonicalPoolLength(for totalLen: Int) -> Int {
        totalLen >= flushThreshold ? ((totalLen - retainTailFloor) / blockSize) * blockSize : 0
    }

    var isUniformBatch: Bool {
        !seqLens.isEmpty && seqLens.allSatisfy { $0 == seqLens[0] }
    }

    func exactMinTargetLength() -> Int? {
        if denseFallbackActive || seqLens.isEmpty { return 0 }
        guard isUniformBatch else { return nil }
        let prefixLen = seqLens[0]
        if prefixLen == 0 { return 0 }
        if let fh = flushHistory, fh.startLens.count == seqLens.count,
           fh.startLens.allSatisfy({ $0 == fh.startLens[0] }),
           fh.startLens[0] + fh.keys.dim(2) == prefixLen {
            return fh.startLens[0] == 0 ? 0 : fh.startLens[0] + retainTailFloor
        }
        return prefixLen + retainTailFloor
    }

    func canExactTrimAfter(positions: Int) -> Bool {
        guard positions >= 0 else { return false }
        if denseFallbackActive { return true }
        if positions == 0 { return isTrimmable }
        if !seqLens.isEmpty && !isUniformBatch { return false }
        let curOffset = offset
        let prefixLen = seqLens.first ?? 0
        let curCanonPool = canonicalPoolLength(for: curOffset)
        if prefixLen > curCanonPool { return false }
        let newPool = canonicalPoolLength(for: curOffset + positions)
        return newPool - curCanonPool <= maxRollbackTokens
    }

    func recordFlushedDenseRows(priorPrefixLens: [Int], flushedK: MLXArray, flushedV: MLXArray) {
        guard !priorPrefixLens.isEmpty, priorPrefixLens.allSatisfy({ $0 == priorPrefixLens[0] }) else {
            flushHistory = nil
            return
        }
        let priorLen = priorPrefixLens[0]
        let combinedK: MLXArray
        let combinedV: MLXArray
        let baseStart: Int
        if let fh = flushHistory, fh.startLens.count == priorPrefixLens.count,
           fh.startLens.allSatisfy({ $0 == fh.startLens[0] }),
           fh.startLens[0] + fh.keys.dim(2) == priorLen {
            combinedK = concatenated([fh.keys, flushedK], axis: 2)
            combinedV = concatenated([fh.values, flushedV], axis: 2)
            baseStart = fh.startLens[0]
        } else {
            combinedK = flushedK
            combinedV = flushedV
            baseStart = priorLen
        }
        let total = combinedK.dim(2)
        let cap = maxRollbackTokens
        let drop = total > cap ? ((total - cap + blockSize - 1) / blockSize) * blockSize : 0
        let keptK = drop == 0 ? combinedK : contiguous(combinedK[0..., 0..., drop ..< total, 0...])
        let keptV = drop == 0 ? combinedV : contiguous(combinedV[0..., 0..., drop ..< total, 0...])
        flushHistory = FlushHistory(startLens: priorPrefixLens.map { _ in baseStart + drop }, keys: keptK, values: keptV)
    }

    func trimExact(_ n: Int) -> Int {
        guard !seqLens.isEmpty else { return 0 }
        let curOffset = offset
        let trimmed = min(curOffset, max(0, n))
        guard trimmed > 0, isUniformBatch else { return 0 }
        let prefixLen = seqLens[0]
        let targetLen = curOffset - trimmed
        let canonPool = canonicalPoolLength(for: targetLen)
        if targetLen == 0 {
            rollbackPool(to: Array(repeating: 0, count: seqLens.count))
            tailKeys = nil
            tailValues = nil
            flushHistory = nil
            return trimmed
        }
        if canonPool == targetLen && canonPool <= prefixLen {
            rollbackPool(to: Array(repeating: canonPool, count: seqLens.count))
            tailKeys = nil
            tailValues = nil
            truncateFlushHistory(to: canonPool)
            return trimmed
        }
        if canonPool == prefixLen && targetLen >= prefixLen {
            let keep = targetLen - prefixLen
            tailKeys = keep == 0 ? nil : tailKeys?[0..., 0..., 0 ..< keep, 0...]
            tailValues = keep == 0 ? nil : tailValues?[0..., 0..., 0 ..< keep, 0...]
            return trimmed
        }
        return restoreFromFlushHistory(prefixLen: prefixLen, targetLen: targetLen, canonPool: canonPool) ? trimmed : 0
    }

    private func restoreFromFlushHistory(prefixLen: Int, targetLen: Int, canonPool: Int) -> Bool {
        guard canonPool < prefixLen,
              let fh = flushHistory, fh.startLens.count == seqLens.count,
              fh.startLens.allSatisfy({ $0 == fh.startLens[0] }),
              fh.startLens[0] + fh.keys.dim(2) == prefixLen,
              canonPool >= fh.startLens[0]
        else { return false }
        let fhStart = fh.startLens[0]
        let fhEnd = min(prefixLen, targetLen) - fhStart
        let restoredK = contiguous(fh.keys[0..., 0..., (canonPool - fhStart) ..< fhEnd, 0...])
        let restoredV = contiguous(fh.values[0..., 0..., (canonPool - fhStart) ..< fhEnd, 0...])
        if targetLen > prefixLen, let tk = tailKeys, let tv = tailValues {
            let extra = targetLen - prefixLen
            tailKeys = contiguous(concatenated([restoredK, tk[0..., 0..., 0 ..< extra, 0...]], axis: 2))
            tailValues = contiguous(concatenated([restoredV, tv[0..., 0..., 0 ..< extra, 0...]], axis: 2))
        } else {
            tailKeys = restoredK
            tailValues = restoredV
        }
        rollbackPool(to: Array(repeating: canonPool, count: seqLens.count))
        truncateFlushHistory(to: canonPool)
        return true
    }

    private func truncateFlushHistory(to poolLen: Int) {
        guard let fh = flushHistory, let fhStart = fh.startLens.first, poolLen > fhStart else {
            flushHistory = nil
            return
        }
        let keep = min(fh.keys.dim(2), poolLen - fhStart)
        flushHistory = keep <= 0 ? nil : FlushHistory(
            startLens: fh.startLens,
            keys: contiguous(fh.keys[0..., 0..., 0 ..< keep, 0...]),
            values: contiguous(fh.values[0..., 0..., 0 ..< keep, 0...])
        )
    }
}

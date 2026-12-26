import Foundation
import MLX
import MLXLMCommon

extension FP8PagedKVCache {
    struct FlushSegment {
        let startLen: Int
        let keys: MLXArray
        let values: MLXArray

        var count: Int { keys.dim(2) }
        var endLen: Int { startLen + count }
    }

    var maxRollbackTokens: Int { max(flushThreshold * 4, 128) }

    func canonicalPoolLength(for totalLen: Int) -> Int {
        totalLen >= flushThreshold ? ((totalLen - retainTailFloor) / blockSize) * blockSize : 0
    }

    var isUniformBatch: Bool {
        !seqLens.isEmpty && seqLens.allSatisfy { $0 == seqLens[0] }
    }

    var flushHistoryArrays: [MLXArray] {
        flushSegments.flatMap { [$0.keys, $0.values] }
    }

    private func historyCoversContiguously(upTo prefixLen: Int) -> Int? {
        guard let first = flushSegments.first, let last = flushSegments.last, last.endLen == prefixLen else {
            return nil
        }
        var cursor = first.startLen
        for seg in flushSegments {
            guard seg.startLen == cursor else { return nil }
            cursor = seg.endLen
        }
        return first.startLen
    }

    func exactMinTargetLength() -> Int? {
        if denseFallbackActive || seqLens.isEmpty { return 0 }
        guard isUniformBatch else { return nil }
        let prefixLen = seqLens[0]
        if prefixLen == 0 { return 0 }
        let curCanon = canonicalPoolLength(for: offset)
        guard prefixLen == curCanon, prefixLen % blockSize == 0 else { return nil }
        if let fhStart = historyCoversContiguously(upTo: prefixLen) {
            return fhStart == 0 ? 0 : fhStart + retainTailFloor
        }
        return prefixLen + retainTailFloor
    }

    func canExactTrimAfter(positions: Int) -> Bool {
        guard positions >= 0 else { return false }
        if denseFallbackActive { return true }
        if positions == 0 { return isTrimmable }
        if !seqLens.isEmpty && !isUniformBatch { return false }
        let curOffset = offset
        let (newTotal, overflow) = curOffset.addingReportingOverflow(positions)
        guard !overflow else { return false }
        let prefixLen = seqLens.first ?? 0
        let curCanonPool = canonicalPoolLength(for: curOffset)
        guard prefixLen == curCanonPool, prefixLen % blockSize == 0 else { return false }
        let newPool = canonicalPoolLength(for: newTotal)
        return newPool - curCanonPool <= maxRollbackTokens
    }

    func recordFlushedDenseRows(priorPrefixLens: [Int], flushedK: MLXArray, flushedV: MLXArray) {
        guard !priorPrefixLens.isEmpty, priorPrefixLens.allSatisfy({ $0 == priorPrefixLens[0] }) else {
            flushSegments.removeAll(keepingCapacity: false)
            return
        }
        let priorLen = priorPrefixLens[0]
        if let last = flushSegments.last, last.endLen != priorLen {
            flushSegments.removeAll(keepingCapacity: false)
        }
        let count = flushedK.dim(2)
        let cap = maxRollbackTokens
        let drop = count > cap ? ((count - cap + blockSize - 1) / blockSize) * blockSize : 0
        let segK = contiguous(drop == 0 ? flushedK : flushedK[0..., 0..., drop ..< count, 0...])
        let segV = contiguous(drop == 0 ? flushedV : flushedV[0..., 0..., drop ..< count, 0...])
        asyncEval(segK, segV)
        flushSegments.append(FlushSegment(startLen: priorLen + drop, keys: segK, values: segV))
        pruneFlushSegments(cap: cap)
    }
}

extension FP8PagedKVCache {
    private func pruneFlushSegments(cap: Int) {
        var total = flushSegments.reduce(0) { $0 + $1.count }
        while total > cap, let front = flushSegments.first {
            let excess = total - cap
            if front.count <= excess {
                flushSegments.removeFirst()
                total -= front.count
                continue
            }
            let drop = ((excess + blockSize - 1) / blockSize) * blockSize
            if drop >= front.count {
                flushSegments.removeFirst()
                total -= front.count
                continue
            }
            let trimmedK = contiguous(front.keys[0..., 0..., drop ..< front.count, 0...])
            let trimmedV = contiguous(front.values[0..., 0..., drop ..< front.count, 0...])
            asyncEval(trimmedK, trimmedV)
            flushSegments[0] = FlushSegment(startLen: front.startLen + drop, keys: trimmedK, values: trimmedV)
            total -= drop
        }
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
            flushSegments.removeAll(keepingCapacity: false)
            return trimmed
        }
        if canonPool == targetLen && canonPool <= prefixLen {
            rollbackPool(to: Array(repeating: canonPool, count: seqLens.count))
            tailKeys = nil
            tailValues = nil
            truncateFlushSegments(to: canonPool)
            return trimmed
        }
        if canonPool == prefixLen && targetLen >= prefixLen {
            let keep = targetLen - prefixLen
            tailKeys = keep == 0 ? nil : tailKeys?[0..., 0..., 0 ..< keep, 0...]
            tailValues = keep == 0 ? nil : tailValues?[0..., 0..., 0 ..< keep, 0...]
            return trimmed
        }
        return restoreFromFlushSegments(prefixLen: prefixLen, targetLen: targetLen, canonPool: canonPool) ? trimmed : 0
    }

    private func restoreFromFlushSegments(prefixLen: Int, targetLen: Int, canonPool: Int) -> Bool {
        guard canonPool < prefixLen,
              let fhStart = historyCoversContiguously(upTo: prefixLen),
              canonPool >= fhStart
        else { return false }
        let rangeEnd = min(prefixLen, targetLen)
        var kParts: [MLXArray] = []
        var vParts: [MLXArray] = []
        for seg in flushSegments {
            let lo = max(canonPool, seg.startLen)
            let hi = min(rangeEnd, seg.endLen)
            guard lo < hi else { continue }
            kParts.append(seg.keys[0..., 0..., (lo - seg.startLen) ..< (hi - seg.startLen), 0...])
            vParts.append(seg.values[0..., 0..., (lo - seg.startLen) ..< (hi - seg.startLen), 0...])
        }
        if targetLen > prefixLen, let tk = tailKeys, let tv = tailValues {
            let extra = targetLen - prefixLen
            kParts.append(tk[0..., 0..., 0 ..< extra, 0...])
            vParts.append(tv[0..., 0..., 0 ..< extra, 0...])
        }
        guard !kParts.isEmpty else { return false }
        tailKeys = contiguous(kParts.count == 1 ? kParts[0] : concatenated(kParts, axis: 2))
        tailValues = contiguous(vParts.count == 1 ? vParts[0] : concatenated(vParts, axis: 2))
        rollbackPool(to: Array(repeating: canonPool, count: seqLens.count))
        truncateFlushSegments(to: canonPool)
        return true
    }

    private func truncateFlushSegments(to poolLen: Int) {
        while let last = flushSegments.last, last.startLen >= poolLen {
            flushSegments.removeLast()
        }
        if let last = flushSegments.last, last.endLen > poolLen {
            let keep = poolLen - last.startLen
            let k = contiguous(last.keys[0..., 0..., 0 ..< keep, 0...])
            let v = contiguous(last.values[0..., 0..., 0 ..< keep, 0...])
            asyncEval(k, v)
            flushSegments[flushSegments.count - 1] = FlushSegment(startLen: last.startLen, keys: k, values: v)
        }
    }
}

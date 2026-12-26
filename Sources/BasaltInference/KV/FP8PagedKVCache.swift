import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension FP8KVFormat {
    package init(_ format: FP8Format) {
        self = format == .e5m2 ? .e5m2 : .e4m3fn
    }
}

extension FP8PagedKVMetaKernels {
    package static func quantizeToFP8(_ tensor: MLXArray, format: FP8KVFormat) -> (codes: MLXArray, scales: MLXArray) {
        precondition(tensor.ndim == 4, "quantizeToFP8 expects [B, H_kv, L, D]")
        if let fused = FP8PagedKVQuantKernel.quantize(tensor, format: format) {
            return fused
        }
        return quantizeToFP8Reference(tensor, format: format)
    }

    package static func quantizeToFP8Reference(_ tensor: MLXArray, format: FP8KVFormat) -> (codes: MLXArray, scales: MLXArray) {
        precondition(tensor.ndim == 4, "quantizeToFP8 expects [B, H_kv, L, D]")
        let x = contiguous(tensor.transposed(0, 2, 1, 3).asType(.float32))
        let (batch, seqLen, kvHeads, headDim) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        if batch == 0 || seqLen == 0 || kvHeads == 0 || headDim == 0 {
            return (
                MLXArray.zeros([batch, seqLen, kvHeads, headDim], dtype: .uint8),
                MLXArray.ones([batch, seqLen, kvHeads], dtype: .float32)
            )
        }
        let finiteMag = which(isFinite(x), abs(x), MLXArray(Float(0)))
        let maxAbs = finiteMag.max(axis: -1)
        let rawScale = maximum(maxAbs / format.maxFinite, MLXArray(Float.leastNormalMagnitude))
        let scale = which(maxAbs .> Float(0), rawScale, MLXArray(Float(1.0)))
        let scaled = x / scale.expandedDimensions(axis: -1)
        let codes = format == .e5m2 ? encodeE5M2GPU(scaled) : encodeE4M3FNGPU(scaled)
        return (codes, scale)
    }

    package static func dequantizeFromFP8(codes: MLXArray, scales: MLXArray, format: FP8KVFormat, dtype: DType) -> MLXArray {
        let contiguousCodes = contiguous(codes)
        let vals: MLXArray
        if format == .e5m2 {
            let shifted = leftShift(contiguousCodes.asType(.uint16), MLXArray(UInt16(8)))
            vals = shifted.view(dtype: .float16).asType(.float32)
        } else {
            vals = MLX.fromFP8(contiguousCodes, dtype: .float32)
        }
        return (vals * scales.asType(.float32).expandedDimensions(axis: -1)).transposed(0, 2, 1, 3).asType(dtype)
    }

    private static func encodeE4M3FNGPU(_ scaled: MLXArray) -> MLXArray {
        let clamped = which(isNaN(scaled), scaled, clip(scaled, min: Float(-448.0), max: Float(448.0)))
        return MLX.toFP8(clamped)
    }

    private static func encodeE5M2GPU(_ scaled: MLXArray) -> MLXArray {
        let rawBits = contiguous(scaled).view(dtype: .uint32)
        let sign8 = which(bitwiseAnd(rawBits, MLXArray(UInt32(0x8000_0000))) .!= UInt32(0), MLXArray(UInt32(0x80)), MLXArray(UInt32(0)))
        let absBits = bitwiseAnd(rawBits, MLXArray(UInt32(0x7FFF_FFFF)))
        let e5Exp0 = rightShift(absBits, MLXArray(UInt32(23))).asType(.int32) - Int32(112)
        let fMant = bitwiseAnd(absBits, MLXArray(UInt32(0x007F_FFFF)))
        let q0 = rightShift(fMant, MLXArray(UInt32(21)))
        let rem = bitwiseAnd(fMant, MLXArray(UInt32(0x001F_FFFF)))
        let isOdd = bitwiseAnd(q0, MLXArray(UInt32(1))) .== UInt32(1)
        let roundUp = ((rem .> UInt32(0x0010_0000)) .|| ((rem .== UInt32(0x0010_0000)) .&& isOdd)).asType(.uint32)
        let q1 = q0 + roundUp
        let qCarry = q1 .== UInt32(4)
        let e5Exp = e5Exp0 + qCarry.asType(.int32)
        let q = which(qCarry, MLXArray(UInt32(0)), q1)
        let packedNormal = bitwiseOr(leftShift(maximum(e5Exp, MLXArray(Int32(0))).asType(.uint32), MLXArray(UInt32(2))), q)
        let normalCode = which(e5Exp .>= Int32(31), MLXArray(UInt32(0x7B)), packedNormal)
        let subCode = minimum(round(abs(scaled) * Float(65_536.0)).asType(.uint32), MLXArray(UInt32(4)))
        let finiteCode = which(absBits .< UInt32(0x3880_0000), subCode, normalCode)
        let satCode = which(absBits .>= UInt32(0x4770_0000), MLXArray(UInt32(0x7B)), finiteCode)
        let infOrSat = which(absBits .== UInt32(0x7F80_0000), MLXArray(UInt32(0x7C)), satCode)
        let mag8 = which(absBits .> UInt32(0x7F80_0000), MLXArray(UInt32(0x7E)), infOrSat)
        return bitwiseOr(sign8, mag8).asType(.uint8)
    }
}

package final class FP8PagedKVCache: KVCacheAttentionProtocol {
    package static let defaultBlockSize = 16
    package static let maxBlockSize = 256
    package static let initialPoolBlocks = 8

    private struct FlushRollback {
        let prefixLens: [Int]
        let tailK: MLXArray
        let tailV: MLXArray
    }

    package let format: FP8KVFormat
    package let blockSize: Int
    package var requiresAttentionThroughCache: Bool { true }

    private var kPool: MLXArray?
    private var vPool: MLXArray?
    private var kScalePool: MLXArray?
    private var vScalePool: MLXArray?
    private var tailKeys: MLXArray?
    private var tailValues: MLXArray?
    private var lastFlushRollback: FlushRollback?
    private var sharesPool = false
    private var nextBlockID = 0
    private(set) var poolCapacity = 0
    private(set) var poolReallocationCount = 0
    private var freeBlocks: [Int32] = []
    private var sequenceBlockIDs: [[Int32]] = []
    private var cachedBlockTables: MLXArray?
    private var cachedSeqLensArray: MLXArray?
    private var seqLens: [Int] = []
    private var numKVHeads = 0
    private var headDim = 0
    private var lastDType: DType = .float32
    private var denseFallbackKeys: MLXArray?
    private var denseFallbackValues: MLXArray?
    private(set) var denseFallbackActive = false
    private(set) var shapeMismatchRejections = 0
    private(set) var fp8DecodeSteps = 0
    private(set) var metalDecodeSteps = 0
    private(set) var materializedForCaller = false

    private var flushThreshold: Int { blockSize >= 16 ? blockSize * 2 : blockSize }
    private var retainTailFloor: Int { blockSize >= 16 ? blockSize : 0 }
    private var tailLength: Int { tailKeys?.dim(2) ?? 0 }

    package init(format: FP8KVFormat = .e4m3fn, blockSize: Int = defaultBlockSize) {
        self.format = format
        self.blockSize = min(Self.maxBlockSize, max(1, blockSize))
    }

    package var offset: Int {
        denseFallbackActive ? (denseFallbackKeys?.dim(2) ?? 0) : ((seqLens.max() ?? 0) + tailLength)
    }
    package var maxSize: Int? { nil }
    package var isTrimmable: Bool { true }

    package func innerState() -> [MLXArray] {
        if denseFallbackActive { return [denseFallbackKeys, denseFallbackValues].compactMap { $0 } }
        return [tailKeys, tailValues, kPool, vPool, kScalePool, vScalePool].compactMap { $0 }
    }

    package var state: [MLXArray] {
        get {
            guard let pair = materializedKV() else { return [] }
            return [pair.0, pair.1]
        }
        set {
            reset()
            if newValue.count == 2 { append(keys: newValue[0], values: newValue[1]) }
        }
    }

    package var metaState: [String] {
        get { [format == .e5m2 ? "fp8_e5m2" : "fp8_e4m3", String(blockSize), String(offset)] }
        set {}
    }

    package func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 1 else { return .none }
        if returnArray || (windowSize.map { n > $0 } ?? false) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    package func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        guard appendAdmitting(keys: keys, values: values) else { return (keys, values) }
        return materializedKV() ?? (keys, values)
    }

    package func updateAndAttend(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        guard appendAdmitting(keys: keys, values: values) else {
            let localMask: MLXFast.ScaledDotProductAttentionMaskMode = queries.dim(2) > 1 ? .causal : .none
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: localMask)
        }
        if !denseFallbackActive, queries.dim(2) == 1, Self.isDecodeMask(mask) {
            if let out = decodeStep(queries: queries, scale: scale) {
                fp8DecodeSteps += 1
                if Device.defaultDevice() == .gpu { metalDecodeSteps += 1 }
                return out
            }
            if (seqLens.max() ?? 0) == 0, let tk = tailKeys, let tv = tailValues {
                fp8DecodeSteps += 1
                return MLXFast.scaledDotProductAttention(queries: queries, keys: tk, values: tv, scale: scale, mask: mask)
            }
        }
        guard let (fullK, fullV) = materializedKV() else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        return MLXFast.scaledDotProductAttention(queries: queries, keys: fullK, values: fullV, scale: scale, mask: mask)
    }

    @discardableResult
    package func trim(_ n: Int) -> Int {
        if denseFallbackActive {
            let trimmed = min(offset, max(0, n))
            guard trimmed > 0 else { return 0 }
            let keep = offset - trimmed
            if keep == 0 {
                denseFallbackKeys = nil
                denseFallbackValues = nil
            } else if let dk = denseFallbackKeys, let dv = denseFallbackValues {
                denseFallbackKeys = dk[0..., 0..., 0 ..< keep, 0...]
                denseFallbackValues = dv[0..., 0..., 0 ..< keep, 0...]
            }
            return trimmed
        }
        guard !seqLens.isEmpty else { return 0 }
        let curOffset = offset
        let trimmed = min(curOffset, max(0, n))
        guard trimmed > 0 else { return 0 }
        let targetLen = curOffset - trimmed
        if restoreFlushRollbackIfApplicable(targetLen: targetLen) {
            return trimmed
        }
        let tailLen = tailLength
        if trimmed <= tailLen {
            let keep = tailLen - trimmed
            tailKeys = keep == 0 ? nil : tailKeys?[0..., 0..., 0 ..< keep, 0...]
            tailValues = keep == 0 ? nil : tailValues?[0..., 0..., 0 ..< keep, 0...]
            return trimmed
        }
        tailKeys = nil
        tailValues = nil
        lastFlushRollback = nil
        let poolTrim = trimmed - tailLen
        let nextLens = seqLens.map { max(0, $0 - poolTrim) }
        rollbackPool(to: nextLens)
        return trimmed
    }

    package func copy() -> any KVCache {
        let copy = FP8PagedKVCache(format: format, blockSize: blockSize)
        sharesPool = true
        copy.sharesPool = true
        copy.kPool = kPool
        copy.vPool = vPool
        copy.kScalePool = kScalePool
        copy.vScalePool = vScalePool
        copy.tailKeys = tailKeys
        copy.tailValues = tailValues
        copy.lastFlushRollback = lastFlushRollback
        copy.nextBlockID = nextBlockID
        copy.poolCapacity = poolCapacity
        copy.poolReallocationCount = poolReallocationCount
        copy.freeBlocks = freeBlocks
        copy.sequenceBlockIDs = sequenceBlockIDs
        copy.cachedBlockTables = cachedBlockTables
        copy.cachedSeqLensArray = cachedSeqLensArray
        copy.seqLens = seqLens
        copy.numKVHeads = numKVHeads
        copy.headDim = headDim
        copy.lastDType = lastDType
        copy.denseFallbackKeys = denseFallbackKeys
        copy.denseFallbackValues = denseFallbackValues
        copy.denseFallbackActive = denseFallbackActive
        copy.shapeMismatchRejections = shapeMismatchRejections
        copy.fp8DecodeSteps = fp8DecodeSteps
        copy.metalDecodeSteps = metalDecodeSteps
        copy.materializedForCaller = materializedForCaller
        return copy
    }
}

extension FP8PagedKVCache {
    package func append(keys: MLXArray, values: MLXArray) {
        _ = appendAdmitting(keys: keys, values: values)
    }

    package func appendAdmitting(keys: MLXArray, values: MLXArray) -> Bool {
        guard keys.ndim == 4, values.ndim == 4, keys.dim(2) == values.dim(2), keys.dim(2) > 0 else { return false }
        let uniform = keys.shape == values.shape
        let matches = seqLens.isEmpty || (keys.dim(0) == seqLens.count && keys.dim(1) == numKVHeads && keys.dim(3) == headDim)
        if denseFallbackActive || !uniform || !matches {
            guard transitionToDenseFallback(keys: keys, values: values) else { return false }
            lastDType = keys.dtype
            return true
        }
        lastDType = keys.dtype
        if seqLens.isEmpty {
            numKVHeads = keys.dim(1)
            headDim = keys.dim(3)
            seqLens = Array(repeating: 0, count: keys.dim(0))
            sequenceBlockIDs = Array(repeating: [], count: keys.dim(0))
            cachedSeqLensArray = nil
        }
        let priorPrefixLens = seqLens
        let incomingLen = keys.dim(2)
        if let tk = tailKeys, let tv = tailValues {
            tailKeys = concatenated([tk, keys], axis: 2)
            tailValues = concatenated([tv, values], axis: 2)
        } else {
            tailKeys = keys
            tailValues = values
        }
        let curTail = tailLength
        if curTail >= flushThreshold {
            let flushCount = ((curTail - retainTailFloor) / blockSize) * blockSize
            if flushCount > 0 {
                captureFlushRollback(priorPrefixLens: priorPrefixLens, incomingLen: incomingLen, curTail: curTail)
                flushTailPrefix(count: flushCount, totalTail: curTail)
            }
        }
        return true
    }

    private func flushTailPrefix(count: Int, totalTail: Int) {
        guard count > 0, let tk = tailKeys, let tv = tailValues else { return }
        let headK = count == totalTail ? tk : tk[0..., 0..., 0 ..< count, 0...]
        let headV = count == totalTail ? tv : tv[0..., 0..., 0 ..< count, 0...]
        tailKeys = count == totalTail ? nil : contiguous(tk[0..., 0..., count ..< totalTail, 0...])
        tailValues = count == totalTail ? nil : contiguous(tv[0..., 0..., count ..< totalTail, 0...])
        let kQ = FP8PagedKVMetaKernels.quantizeToFP8(headK, format: format)
        let vQ = FP8PagedKVMetaKernels.quantizeToFP8(headV, format: format)
        for b in 0 ..< seqLens.count {
            writeSequence(batchIndex: b, incomingLen: count, kQ: kQ, vQ: vQ)
        }
        cachedSeqLensArray = nil
    }

    package func cacheView() -> FP8PagedKVCacheView? {
        if let tk = tailKeys, tk.dim(2) > 0 {
            lastFlushRollback = nil
            flushTailPrefix(count: tk.dim(2), totalTail: tk.dim(2))
        }
        return prefixCacheView()
    }

    private func prefixCacheView() -> FP8PagedKVCacheView? {
        let prefixLen = seqLens.max() ?? 0
        guard !denseFallbackActive, let kp = kPool, let vp = vPool, let ksp = kScalePool, let vsp = vScalePool,
              prefixLen > 0, !seqLens.isEmpty else { return nil }
        let table: MLXArray
        if let cachedBlockTables {
            table = cachedBlockTables
        } else {
            let maxBlocks = max(1, sequenceBlockIDs.map(\.count).max() ?? 1)
            let batch = seqLens.count
            var flatTable = [Int32](repeating: 0, count: batch * maxBlocks)
            for b in 0 ..< batch {
                for i in 0 ..< sequenceBlockIDs[b].count { flatTable[b * maxBlocks + i] = sequenceBlockIDs[b][i] }
            }
            table = MLXArray(flatTable, [batch, maxBlocks])
            cachedBlockTables = table
        }
        let seqArr: MLXArray
        if let cachedSeqLensArray {
            seqArr = cachedSeqLensArray
        } else {
            seqArr = MLXArray(seqLens.map(Int32.init), [seqLens.count])
            cachedSeqLensArray = seqArr
        }
        return FP8PagedKVCacheView(
            keys: FP8KVPlane(pool: kp, scales: ksp),
            values: FP8KVPlane(pool: vp, scales: vsp),
            blockTables: table,
            seqLens: seqArr,
            format: format
        )
    }

    package func decodeStep(queries: MLXArray, scale: Float) -> MLXArray? {
        guard queries.ndim == 4, queries.dim(2) == 1, let view = prefixCacheView() else { return nil }
        return FP8PagedKVMetaKernels.pagedDecodeSDPA(
            q: queries.squeezed(axis: 2), cache: view, scale: scale, tailK: tailKeys, tailV: tailValues
        )?.expandedDimensions(axis: 2)
    }
}

extension FP8PagedKVCache {
    private static func isDecodeMask(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        switch mask {
        case .none, .causal: true
        case .array, .arrays: false
        }
    }

    private func reset() {
        kPool = nil
        vPool = nil
        kScalePool = nil
        vScalePool = nil
        tailKeys = nil
        tailValues = nil
        lastFlushRollback = nil
        nextBlockID = 0
        sharesPool = false
        poolCapacity = 0
        poolReallocationCount = 0
        freeBlocks = []
        sequenceBlockIDs = []
        cachedBlockTables = nil
        cachedSeqLensArray = nil
        seqLens = []
        numKVHeads = 0
        headDim = 0
        denseFallbackKeys = nil
        denseFallbackValues = nil
        denseFallbackActive = false
        shapeMismatchRejections = 0
    }

    private func matchesShape(_ existing: (MLXArray, MLXArray), keys: MLXArray, values: MLXArray) -> Bool {
        existing.0.ndim == 4 && existing.1.ndim == 4
            && existing.0.dim(0) == keys.dim(0) && existing.0.dim(1) == keys.dim(1) && existing.0.dim(3) == keys.dim(3)
            && existing.1.dim(0) == values.dim(0) && existing.1.dim(1) == values.dim(1) && existing.1.dim(3) == values.dim(3)
    }

    private func transitionToDenseFallback(keys: MLXArray, values: MLXArray) -> Bool {
        let existing = denseFallbackActive
            ? (denseFallbackKeys.flatMap { dk in denseFallbackValues.map { (dk, $0) } })
            : materializedKV()
        if let existing, !matchesShape(existing, keys: keys, values: values) {
            shapeMismatchRejections += 1
            return false
        }
        kPool = nil
        vPool = nil
        kScalePool = nil
        vScalePool = nil
        tailKeys = nil
        tailValues = nil
        lastFlushRollback = nil
        freeBlocks = []
        sequenceBlockIDs = []
        cachedBlockTables = nil
        cachedSeqLensArray = nil
        seqLens = []
        nextBlockID = 0
        sharesPool = false
        poolCapacity = 0
        denseFallbackActive = true
        if let existing {
            denseFallbackKeys = concatenated([existing.0, keys], axis: 2)
            denseFallbackValues = concatenated([existing.1, values], axis: 2)
        } else {
            denseFallbackKeys = keys
            denseFallbackValues = values
        }
        return true
    }

    private func ensurePoolCapacity(for blockID: Int) {
        guard blockID >= poolCapacity else { return }
        let newCap = max(Self.initialPoolBlocks, max(poolCapacity * 2, blockID + 1))
        let add = newCap - poolCapacity
        let (zK, zV) = (MLXArray.zeros([add, blockSize, numKVHeads, headDim], dtype: .uint8), MLXArray.zeros([add, blockSize, numKVHeads, headDim], dtype: .uint8))
        let (zKS, zVS) = (MLXArray.ones([add, blockSize, numKVHeads], dtype: .float32), MLXArray.ones([add, blockSize, numKVHeads], dtype: .float32))
        kPool = kPool.map { concatenated([$0, zK], axis: 0) } ?? zK
        vPool = vPool.map { concatenated([$0, zV], axis: 0) } ?? zV
        kScalePool = kScalePool.map { concatenated([$0, zKS], axis: 0) } ?? zKS
        vScalePool = vScalePool.map { concatenated([$0, zVS], axis: 0) } ?? zVS
        sharesPool = false
        poolCapacity = newCap
        poolReallocationCount += 1
    }

    private func allocateBlock() -> Int {
        if let reused = freeBlocks.popLast() { return Int(reused) }
        let id = nextBlockID
        nextBlockID += 1
        ensurePoolCapacity(for: id)
        return id
    }
}

extension FP8PagedKVCache {
    private func rollbackPool(to targetLens: [Int]) {
        for b in 0 ..< min(seqLens.count, targetLens.count) {
            seqLens[b] = targetLens[b]
            let needed = (seqLens[b] + blockSize - 1) / blockSize
            while sequenceBlockIDs[b].count > needed {
                freeBlocks.append(sequenceBlockIDs[b].removeLast())
                cachedBlockTables = nil
            }
        }
        cachedSeqLensArray = nil
    }

    private func captureFlushRollback(priorPrefixLens: [Int], incomingLen: Int, curTail: Int) {
        guard let tk = tailKeys, let tv = tailValues else { return }
        let keepWindow = flushThreshold * 2
        let drop = (incomingLen > 256 && curTail > keepWindow) ? ((curTail - keepWindow) / blockSize) * blockSize : 0
        let rbK = drop == 0 ? tk : contiguous(tk[0..., 0..., drop ..< curTail, 0...])
        let rbV = drop == 0 ? tv : contiguous(tv[0..., 0..., drop ..< curTail, 0...])
        lastFlushRollback = FlushRollback(prefixLens: priorPrefixLens.map { $0 + drop }, tailK: rbK, tailV: rbV)
    }

    private func restoreFlushRollbackIfApplicable(targetLen: Int) -> Bool {
        guard let rb = lastFlushRollback, rb.prefixLens.count == seqLens.count,
              let rbPrefix = rb.prefixLens.max(), rb.prefixLens.allSatisfy({ $0 == rbPrefix }),
              targetLen >= rbPrefix, targetLen <= rbPrefix + rb.tailK.dim(2)
        else { return false }
        let keepTotal = targetLen - rbPrefix
        let canonicalFlush = keepTotal >= flushThreshold ? ((keepTotal - retainTailFloor) / blockSize) * blockSize : 0
        let targetPoolLens = rb.prefixLens.map { $0 + canonicalFlush }
        guard zip(seqLens, targetPoolLens).allSatisfy({ $0 >= $1 }) else { return false }
        rollbackPool(to: targetPoolLens)
        let tailCount = keepTotal - canonicalFlush
        tailKeys = tailCount == 0 ? nil : contiguous(rb.tailK[0..., 0..., canonicalFlush ..< keepTotal, 0...])
        tailValues = tailCount == 0 ? nil : contiguous(rb.tailV[0..., 0..., canonicalFlush ..< keepTotal, 0...])
        lastFlushRollback = canonicalFlush == 0 ? nil : FlushRollback(
            prefixLens: rb.prefixLens, tailK: contiguous(rb.tailK[0..., 0..., 0 ..< keepTotal, 0...]),
            tailV: contiguous(rb.tailV[0..., 0..., 0 ..< keepTotal, 0...]))
        return true
    }

    private func writeSequence(
        batchIndex b: Int,
        incomingLen: Int,
        kQ: (codes: MLXArray, scales: MLXArray),
        vQ: (codes: MLXArray, scales: MLXArray)
    ) {
        var pos = 0
        while pos < incomingLen {
            let tokenIdx = seqLens[b] + pos
            let logical = tokenIdx / blockSize
            let slot = tokenIdx % blockSize
            while sequenceBlockIDs[b].count <= logical {
                sequenceBlockIDs[b].append(Int32(allocateBlock()))
                cachedBlockTables = nil
            }
            let phys = Int(sequenceBlockIDs[b][logical])
            let take = min(blockSize - slot, incomingLen - pos)
            if sharesPool {
                kPool = kPool.map { $0 + 0 }
                vPool = vPool.map { $0 + 0 }
                kScalePool = kScalePool.map { $0 + 0 }
                vScalePool = vScalePool.map { $0 + 0 }
                sharesPool = false
            }
            kPool?[phys, slot ..< (slot + take), 0..., 0...] = kQ.codes[b, pos ..< (pos + take), 0..., 0...]
            vPool?[phys, slot ..< (slot + take), 0..., 0...] = vQ.codes[b, pos ..< (pos + take), 0..., 0...]
            kScalePool?[phys, slot ..< (slot + take), 0...] = kQ.scales[b, pos ..< (pos + take), 0...]
            vScalePool?[phys, slot ..< (slot + take), 0...] = vQ.scales[b, pos ..< (pos + take), 0...]
            pos += take
        }
        seqLens[b] += incomingLen
    }

    private func materializedKV() -> (MLXArray, MLXArray)? {
        if denseFallbackActive {
            guard let dk = denseFallbackKeys, let dv = denseFallbackValues else { return nil }
            return (dk, dv)
        }
        let prefixLen = seqLens.max() ?? 0
        if prefixLen == 0 || kPool == nil || vPool == nil || kScalePool == nil || vScalePool == nil {
            guard let tk = tailKeys, let tv = tailValues else { return nil }
            return (tk, tv)
        }
        guard !seqLens.isEmpty, let kp = kPool, let vp = vPool, let ksp = kScalePool, let vsp = vScalePool else { return nil }
        var kSeqs: [MLXArray] = []
        var vSeqs: [MLXArray] = []
        for b in 0 ..< seqLens.count {
            let len = seqLens[b]
            let ids = MLXArray(Array(sequenceBlockIDs[b].prefix((len + blockSize - 1) / blockSize)))
            let kC = kp.take(ids, axis: 0).reshaped([-1, numKVHeads, headDim])[0 ..< len].expandedDimensions(axis: 0)
            let vC = vp.take(ids, axis: 0).reshaped([-1, numKVHeads, headDim])[0 ..< len].expandedDimensions(axis: 0)
            let kS = ksp.take(ids, axis: 0).reshaped([-1, numKVHeads])[0 ..< len].expandedDimensions(axis: 0)
            let vS = vsp.take(ids, axis: 0).reshaped([-1, numKVHeads])[0 ..< len].expandedDimensions(axis: 0)
            kSeqs.append(FP8PagedKVMetaKernels.dequantizeFromFP8(codes: kC, scales: kS, format: format, dtype: lastDType))
            vSeqs.append(FP8PagedKVMetaKernels.dequantizeFromFP8(codes: vC, scales: vS, format: format, dtype: lastDType))
        }
        let prefixK = concatenated(kSeqs, axis: 0)
        let prefixV = concatenated(vSeqs, axis: 0)
        if let tk = tailKeys, let tv = tailValues {
            return (concatenated([prefixK, tk], axis: 2), concatenated([prefixV, tv], axis: 2))
        }
        return (prefixK, prefixV)
    }
}

extension FP8PagedKVCache {
    package static func replacingFullAttention(
        _ caches: [any KVCache],
        format: FP8KVFormat,
        blockSize: Int = defaultBlockSize
    ) -> [any KVCache] {
        caches.map { type(of: $0) == KVCacheSimple.self ? FP8PagedKVCache(format: format, blockSize: blockSize) : $0 }
    }

    package static func modelAttendsThroughCache(_ model: any LanguageModel, format: FP8KVFormat) throws -> Bool {
        let caches = replacingFullAttention(try model.newCache(parameters: nil), format: format)
        let probes = caches.compactMap { $0 as? FP8PagedKVCache }
        guard !probes.isEmpty, !model.usesLatentMLACache, LeJEPABackbone.ownsAllLayerCaches(model, caches: caches) else { return false }
        _ = model(LMInput.Text(tokens: MLXArray([Int32(0)]).reshaped(1, 1)), cache: caches, state: nil)
        return probes.allSatisfy { !$0.materializedForCaller && !$0.denseFallbackActive }
    }
}

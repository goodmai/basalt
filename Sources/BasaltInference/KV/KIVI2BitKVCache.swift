import BasaltCore
import Foundation
import MLX
import MLXLMCommon

private struct KIVI2BitEncodedPlane {
    let packed: MLXArray
    let mins: MLXArray
    let scales: MLXArray
    let finite: MLXArray
}

private struct KIVI2BitFastEncoded {
    let packed: MLXArray
    let mins: MLXArray
    let scales: MLXArray
    let finite: MLXArray?
}

private enum KIVI2BitGPUCodec {
    static func encodeFast(
        _ slice: MLXArray,
        perChannel: Bool,
        precision: KIVIScalePrecision
    ) -> KIVI2BitFastEncoded {
        if perChannel, let fused = KIVI2BitQuantKernel.encodeKeys(slice, precision: precision) {
            return KIVI2BitFastEncoded(packed: fused.packed, mins: fused.mins, scales: fused.scales, finite: nil)
        }
        if !perChannel, let fused = KIVI2BitQuantKernel.encodeValues(slice, precision: precision) {
            return KIVI2BitFastEncoded(packed: fused.packed, mins: fused.mins, scales: fused.scales, finite: nil)
        }
        let ref = encodeReference(slice, perChannel: perChannel, precision: precision)
        return KIVI2BitFastEncoded(packed: ref.packed, mins: ref.mins, scales: ref.scales, finite: ref.finite)
    }

    static func encodeReference(
        _ slice: MLXArray,
        perChannel: Bool,
        precision: KIVIScalePrecision
    ) -> KIVI2BitEncodedPlane {
        let x = slice.asType(.float32)
        let (batch, heads, tokens, dim) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let axis = perChannel ? 2 : 3
        let lo = x.min(axis: axis, keepDims: true)
        let hi = x.max(axis: axis, keepDims: true)
        let rawScale = (hi - lo) / Float(3.0)
        let minStored = precision == .fp16 ? lo.asType(.float16) : lo
        let scaleStored = precision == .fp16 ? rawScale.asType(.float16) : rawScale
        let minF32 = minStored.asType(.float32)
        let scaleF32 = scaleStored.asType(.float32)
        let safeScale = which(scaleF32 .> Float(0), scaleF32, MLXArray(Float(1.0)))
        let scaled = (x - minF32) / safeScale
        let finite = all(isFinite(x)) .&& all(isFinite(minF32)) .&& all(isFinite(scaleF32)) .&& all(isFinite(scaled))
        let qInt = (scaled .>= Float(0.5)).asType(.uint8)
            + (scaled .>= Float(1.5)).asType(.uint8)
            + (scaled .>= Float(2.5)).asType(.uint8)
        let codes = which(scaleF32 .> Float(0), qInt, MLXArray(UInt8(0)))
        let rem = dim % 4
        let padded = rem == 0
            ? codes
            : concatenated([codes, MLXArray.zeros([batch, heads, tokens, 4 - rem], dtype: .uint8)], axis: 3)
        let packedCols = padded.dim(3) / 4
        let grouped = padded.reshaped([batch, heads, tokens, packedCols, 4])
        let c0 = grouped[0..., 0..., 0..., 0..., 0]
        let c1 = leftShift(grouped[0..., 0..., 0..., 0..., 1], MLXArray(UInt8(2)))
        let c2 = leftShift(grouped[0..., 0..., 0..., 0..., 2], MLXArray(UInt8(4)))
        let c3 = leftShift(grouped[0..., 0..., 0..., 0..., 3], MLXArray(UInt8(6)))
        let packed = bitwiseOr(bitwiseOr(c0, c1), bitwiseOr(c2, c3))
        let mins = perChannel ? minStored : minStored.squeezed(axis: 3)
        let scales = perChannel ? scaleStored : scaleStored.squeezed(axis: 3)
        return KIVI2BitEncodedPlane(packed: packed, mins: mins, scales: scales, finite: finite)
    }

    static func unpack(_ packed: MLXArray, headDim: Int) -> MLXArray {
        let (batch, heads, tokens, packedCols) = (packed.dim(0), packed.dim(1), packed.dim(2), packed.dim(3))
        let mask = MLXArray(UInt8(0x03))
        let u0 = bitwiseAnd(packed, mask)
        let u1 = bitwiseAnd(rightShift(packed, MLXArray(UInt8(2))), mask)
        let u2 = bitwiseAnd(rightShift(packed, MLXArray(UInt8(4))), mask)
        let u3 = bitwiseAnd(rightShift(packed, MLXArray(UInt8(6))), mask)
        let unpacked = stacked([u0, u1, u2, u3], axis: 4).reshaped([batch, heads, tokens, packedCols * 4])
        return unpacked[0..., 0..., 0..., 0 ..< headDim].asType(.float32)
    }
}

package final class KIVI2BitKVCache: KVCacheAttentionProtocol {
    package static let defaultResidualWindow = 32
    package static let defaultFlushChunk = 32
    private static let initialTokenCapacity = 128
    private static let initialChunkCapacity = 16

    package let residualWindowSize: Int
    package let flushChunkSize: Int
    package let precision: KIVIScalePrecision
    package var requiresAttentionThroughCache: Bool { true }

    private var kPacked: MLXArray?
    private var kMins: MLXArray?
    private var kScales: MLXArray?
    private var vPacked: MLXArray?
    private var vMins: MLXArray?
    private var vScales: MLXArray?
    private var tokenChunkIds: MLXArray?
    private var tailKeysBuf: MLXArray?
    private var tailValuesBuf: MLXArray?
    private var tailLen = 0
    private var tailCapacity = 0
    private var tokenCapacity = 0
    private var chunkCapacity = 0
    private var chunkCount = 0
    private var sharesTail = false
    private var sharesPool = false
    private var sharesChunks = false
    private var denseKeys: MLXArray?
    private var denseValues: MLXArray?
    private var dummyTailBuf: MLXArray?
    private(set) var quantizedTokenCount = 0
    private(set) var denseFallbackActive = false
    private(set) var flushFailureCount = 0
    private(set) var shapeMismatchRejections = 0
    private(set) var metalDecodeSteps = 0
    private(set) var materializedKVCount = 0
    private var batchSize = 0
    private var numKVHeads = 0
    private var headDim = 0
    private var lastDType: DType = .float32

    package init(
        residualWindowSize: Int = defaultResidualWindow,
        flushChunkSize: Int = defaultFlushChunk,
        precision: KIVIScalePrecision = .fp16
    ) {
        self.residualWindowSize = max(0, residualWindowSize)
        self.flushChunkSize = max(1, flushChunkSize)
        self.precision = precision
    }

    package var residualTokenCount: Int {
        denseFallbackActive ? (denseKeys?.dim(2) ?? 0) : tailLen
    }

    package var offset: Int { quantizedTokenCount + residualTokenCount }
    package var maxSize: Int? { nil }
    package var isTrimmable: Bool { true }

    package func innerState() -> [MLXArray] {
        if denseFallbackActive {
            return [denseKeys, denseValues].compactMap { $0 }
        }
        return [tailKeysBuf, tailValuesBuf, kPacked, kMins, kScales, vPacked, vMins, vScales, tokenChunkIds].compactMap { $0 }
    }

    package var state: [MLXArray] {
        get {
            guard let pair = materializedKV() else { return [] }
            return [pair.0, pair.1]
        }
        set {
            reset()
            if newValue.count == 2 { appendAndFlush(keys: newValue[0], values: newValue[1], syncFiniteCheck: true) }
        }
    }

    package var metaState: [String] {
        get { ["kivi2", String(residualWindowSize), String(offset)] }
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
        guard appendAndFlush(keys: keys, values: values, syncFiniteCheck: true) else { return (keys, values) }
        return materializedKV() ?? (keys, values)
    }

    package func updateAndAttend(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        guard appendAndFlush(keys: keys, values: values, syncFiniteCheck: false) else {
            let localMask: MLXFast.ScaledDotProductAttentionMaskMode = queries.dim(2) > 1 ? .causal : .none
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: localMask)
        }
        if !denseFallbackActive, queries.dim(2) == 1, Self.isDecodeMask(mask) {
            if quantizedTokenCount > 0, let out = fusedDecode(queries: queries, scale: scale) {
                metalDecodeSteps += 1
                return out
            }
            if quantizedTokenCount == 0, let (tk, tv) = activeTailSlice() {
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
        let trimmed = min(offset, max(0, n))
        guard trimmed > 0 else { return 0 }
        if denseFallbackActive {
            let keep = offset - trimmed
            if keep == 0 {
                denseKeys = nil
                denseValues = nil
            } else if let dk = denseKeys, let dv = denseValues {
                denseKeys = dk[0..., 0..., 0 ..< keep, 0...]
                denseValues = dv[0..., 0..., 0 ..< keep, 0...]
            }
            return trimmed
        }
        if trimmed <= tailLen {
            tailLen -= trimmed
            return trimmed
        }
        let target = offset - trimmed
        guard target > 0, let full = materializedKV() else {
            reset()
            return trimmed
        }
        let (retB, retH, retD, retDT) = (full.0.dim(0), full.0.dim(1), full.0.dim(3), full.0.dtype)
        reset()
        (batchSize, numKVHeads, headDim, lastDType) = (retB, retH, retD, retDT)
        appendToTail(keys: full.0[0..., 0..., 0 ..< target, 0...], values: full.1[0..., 0..., 0 ..< target, 0...])
        return trimmed
    }

    package func copy() -> any KVCache {
        let copy = KIVI2BitKVCache(residualWindowSize: residualWindowSize, flushChunkSize: flushChunkSize, precision: precision)
        (sharesTail, sharesPool, sharesChunks) = (true, true, true)
        (copy.sharesTail, copy.sharesPool, copy.sharesChunks) = (true, true, true)
        copy.kPacked = kPacked
        copy.kMins = kMins
        copy.kScales = kScales
        copy.vPacked = vPacked
        copy.vMins = vMins
        copy.vScales = vScales
        copy.tokenChunkIds = tokenChunkIds
        copy.tailKeysBuf = tailKeysBuf
        copy.tailValuesBuf = tailValuesBuf
        copy.tailLen = tailLen
        copy.tailCapacity = tailCapacity
        copy.tokenCapacity = tokenCapacity
        copy.chunkCapacity = chunkCapacity
        copy.chunkCount = chunkCount
        copy.denseKeys = denseKeys
        copy.denseValues = denseValues
        copy.quantizedTokenCount = quantizedTokenCount
        copy.denseFallbackActive = denseFallbackActive
        copy.flushFailureCount = flushFailureCount
        copy.shapeMismatchRejections = shapeMismatchRejections
        copy.metalDecodeSteps = metalDecodeSteps
        copy.batchSize = batchSize
        copy.numKVHeads = numKVHeads
        copy.headDim = headDim
        copy.lastDType = lastDType
        return copy
    }
}

extension KIVI2BitKVCache {
    package static func replacingFullAttention(
        _ caches: [any KVCache],
        residualWindowSize: Int = defaultResidualWindow,
        precision: KIVIScalePrecision = .fp16
    ) -> [any KVCache] {
        caches.map {
            type(of: $0) == KVCacheSimple.self
                ? KIVI2BitKVCache(residualWindowSize: residualWindowSize, precision: precision)
                : $0
        }
    }

    private static func isDecodeMask(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        switch mask {
        case .none, .causal: true
        case .array, .arrays: false
        }
    }

    private func clearQuantizedStorage() {
        kPacked = nil
        kMins = nil
        kScales = nil
        vPacked = nil
        vMins = nil
        vScales = nil
        tokenChunkIds = nil
        quantizedTokenCount = 0
        tokenCapacity = 0
        chunkCapacity = 0
        chunkCount = 0
    }

    private func reset() {
        clearQuantizedStorage()
        tailKeysBuf = nil
        tailValuesBuf = nil
        tailLen = 0
        tailCapacity = 0
        denseKeys = nil
        denseValues = nil
        dummyTailBuf = nil
        (sharesTail, sharesPool, sharesChunks) = (false, false, false)
        denseFallbackActive = false
        flushFailureCount = 0
        shapeMismatchRejections = 0
        batchSize = 0
        numKVHeads = 0
        headDim = 0
    }

    private func activeTailSlice() -> (MLXArray, MLXArray)? {
        guard tailLen > 0, let tk = tailKeysBuf, let tv = tailValuesBuf else { return nil }
        return (tk[0..., 0..., 0 ..< tailLen, 0...], tv[0..., 0..., 0 ..< tailLen, 0...])
    }

    private func detachTailIfShared() {
        guard sharesTail else { return }
        tailKeysBuf = tailKeysBuf.map { ($0 + 0).asType($0.dtype) }
        tailValuesBuf = tailValuesBuf.map { ($0 + 0).asType($0.dtype) }
        sharesTail = false
    }

    private func detachPoolIfShared() {
        guard sharesPool else { return }
        kPacked = kPacked.map { ($0 + 0).asType($0.dtype) }
        vPacked = vPacked.map { ($0 + 0).asType($0.dtype) }
        vMins = vMins.map { ($0 + 0).asType($0.dtype) }
        vScales = vScales.map { ($0 + 0).asType($0.dtype) }
        tokenChunkIds = tokenChunkIds.map { ($0 + 0).asType($0.dtype) }
        sharesPool = false
    }

    private func detachChunksIfShared() {
        guard sharesChunks else { return }
        kMins = kMins.map { ($0 + 0).asType($0.dtype) }
        kScales = kScales.map { ($0 + 0).asType($0.dtype) }
        sharesChunks = false
    }

    private func matchesShape(_ existing: (MLXArray, MLXArray), keys: MLXArray, values: MLXArray) -> Bool {
        existing.0.ndim == 4 && existing.1.ndim == 4
            && existing.0.dim(0) == keys.dim(0) && existing.0.dim(1) == keys.dim(1) && existing.0.dim(3) == keys.dim(3)
            && existing.1.dim(0) == values.dim(0) && existing.1.dim(1) == values.dim(1) && existing.1.dim(3) == values.dim(3)
    }

    private func transitionToDenseFallback(keys: MLXArray, values: MLXArray) -> Bool {
        let existing = materializedKV()
        if let existing, !matchesShape(existing, keys: keys, values: values) {
            shapeMismatchRejections += 1
            return false
        }
        clearQuantizedStorage()
        tailKeysBuf = nil
        tailValuesBuf = nil
        tailLen = 0
        tailCapacity = 0
        (sharesTail, sharesPool, sharesChunks) = (false, false, false)
        denseFallbackActive = true
        if let existing {
            denseKeys = concatenated([existing.0, keys], axis: 2)
            denseValues = concatenated([existing.1, values], axis: 2)
        } else {
            denseKeys = keys
            denseValues = values
            (batchSize, numKVHeads, headDim) = (keys.dim(0), keys.dim(1), keys.dim(3))
        }
        return true
    }
}

extension KIVI2BitKVCache {
    private func appendToTail(keys: MLXArray, values: MLXArray) {
        let incoming = keys.dim(2)
        let needed = tailLen + incoming
        let dtypeChanged = (tailKeysBuf.map { $0.dtype != keys.dtype } ?? false)
            || (tailValuesBuf.map { $0.dtype != values.dtype } ?? false)
        if tailKeysBuf == nil || needed > tailCapacity || dtypeChanged {
            let minCap = max(residualWindowSize + flushChunkSize, Self.defaultResidualWindow + Self.defaultFlushChunk)
            let newCap = max(minCap, max(tailCapacity * 2, needed))
            let newK = MLXArray.zeros([batchSize, numKVHeads, newCap, headDim], dtype: keys.dtype)
            let newV = MLXArray.zeros([batchSize, numKVHeads, newCap, headDim], dtype: values.dtype)
            if tailLen > 0, let oldK = tailKeysBuf, let oldV = tailValuesBuf {
                newK[0..., 0..., 0 ..< tailLen, 0...] = oldK[0..., 0..., 0 ..< tailLen, 0...].asType(keys.dtype)
                newV[0..., 0..., 0 ..< tailLen, 0...] = oldV[0..., 0..., 0 ..< tailLen, 0...].asType(values.dtype)
            }
            tailKeysBuf = newK
            tailValuesBuf = newV
            tailCapacity = newCap
            sharesTail = false
        } else {
            detachTailIfShared()
        }
        tailKeysBuf?[0..., 0..., tailLen ..< needed, 0...] = keys
        tailValuesBuf?[0..., 0..., tailLen ..< needed, 0...] = values
        tailLen = needed
    }

    @discardableResult
    private func appendAndFlush(keys: MLXArray, values: MLXArray, syncFiniteCheck: Bool) -> Bool {
        guard keys.ndim == 4, values.ndim == 4,
              keys.dim(0) > 0, keys.dim(1) > 0, keys.dim(2) > 0, keys.dim(3) > 0,
              values.dim(0) > 0, values.dim(1) > 0, values.dim(2) == keys.dim(2), values.dim(3) > 0 else { return false }
        let uniformShape = keys.shape == values.shape
        let matchesExisting = (batchSize == 0) || (
            keys.dim(0) == batchSize && keys.dim(1) == numKVHeads && keys.dim(3) == headDim
        )
        if denseFallbackActive || !uniformShape || !matchesExisting {
            guard transitionToDenseFallback(keys: keys, values: values) else { return false }
            lastDType = keys.dtype
            return true
        }
        lastDType = keys.dtype
        if numKVHeads == 0 {
            (batchSize, numKVHeads, headDim) = (keys.dim(0), keys.dim(1), keys.dim(3))
        }
        appendToTail(keys: keys, values: values)
        flushIfNeeded(syncFiniteCheck: syncFiniteCheck)
        return true
    }

    private func ensureQuantizedPoolCapacity(neededTokens: Int, neededChunks: Int, scaleDType: DType) {
        let packedCols = (headDim + 3) / 4
        if kPacked == nil || neededTokens > tokenCapacity {
            let newCap = max(Self.initialTokenCapacity, max(tokenCapacity * 2, neededTokens))
            let add = newCap - tokenCapacity
            let zP = MLXArray.zeros([batchSize, numKVHeads, add, packedCols], dtype: .uint8)
            let zV = MLXArray.zeros([batchSize, numKVHeads, add], dtype: scaleDType)
            let zC = MLXArray.zeros([add], dtype: .int32)
            kPacked = kPacked.map { concatenated([$0, zP], axis: 2) } ?? zP
            vPacked = vPacked.map { concatenated([$0, zP], axis: 2) } ?? MLXArray.zeros([batchSize, numKVHeads, add, packedCols], dtype: .uint8)
            vMins = vMins.map { concatenated([$0, zV], axis: 2) } ?? zV
            vScales = vScales.map { concatenated([$0, zV], axis: 2) } ?? MLXArray.zeros([batchSize, numKVHeads, add], dtype: scaleDType)
            tokenChunkIds = tokenChunkIds.map { concatenated([$0, zC], axis: 0) } ?? zC
            tokenCapacity = newCap
            sharesPool = false
        } else {
            detachPoolIfShared()
        }
        if kMins == nil || neededChunks > chunkCapacity {
            let newCap = max(Self.initialChunkCapacity, max(chunkCapacity * 2, neededChunks))
            let add = newCap - chunkCapacity
            let zM = MLXArray.zeros([batchSize, numKVHeads, add, headDim], dtype: scaleDType)
            kMins = kMins.map { concatenated([$0, zM], axis: 2) } ?? zM
            kScales = kScales.map { concatenated([$0, zM], axis: 2) } ?? MLXArray.zeros([batchSize, numKVHeads, add, headDim], dtype: scaleDType)
            chunkCapacity = newCap
            sharesChunks = false
        } else {
            detachChunksIfShared()
        }
    }

    private func flushIfNeeded(syncFiniteCheck: Bool) {
        guard !denseFallbackActive, let tk = tailKeysBuf, let tv = tailValuesBuf else { return }
        guard tailLen >= residualWindowSize + flushChunkSize else { return }
        let flushTokens = tailLen - residualWindowSize
        let sliceK = tk[0..., 0..., 0 ..< flushTokens, 0...]
        let sliceV = tv[0..., 0..., 0 ..< flushTokens, 0...]
        let kEncoded = KIVI2BitGPUCodec.encodeFast(sliceK, perChannel: true, precision: precision)
        let vEncoded = KIVI2BitGPUCodec.encodeFast(sliceV, perChannel: false, precision: precision)
        if syncFiniteCheck {
            let kOk = kEncoded.finite ?? (all(isFinite(kEncoded.mins)) .&& all(isFinite(kEncoded.scales)))
            let vOk = vEncoded.finite ?? (all(isFinite(vEncoded.mins)) .&& all(isFinite(vEncoded.scales)))
            if !(kOk .&& vOk).item(Bool.self) {
                fallbackFromNonFiniteFlush()
                return
            }
        }
        let qStart = quantizedTokenCount
        let qEnd = qStart + flushTokens
        let cIdx = chunkCount
        ensureQuantizedPoolCapacity(neededTokens: qEnd, neededChunks: cIdx + 1, scaleDType: kEncoded.mins.dtype)
        kPacked?[0..., 0..., qStart ..< qEnd, 0...] = kEncoded.packed
        vPacked?[0..., 0..., qStart ..< qEnd, 0...] = vEncoded.packed
        kMins?[0..., 0..., cIdx ..< (cIdx + 1), 0...] = kEncoded.mins
        kScales?[0..., 0..., cIdx ..< (cIdx + 1), 0...] = kEncoded.scales
        vMins?[0..., 0..., qStart ..< qEnd] = vEncoded.mins
        vScales?[0..., 0..., qStart ..< qEnd] = vEncoded.scales
        tokenChunkIds?[qStart ..< qEnd] = MLXArray(Array(repeating: Int32(cIdx), count: flushTokens), [flushTokens])
        quantizedTokenCount = qEnd
        chunkCount = cIdx + 1
        if residualWindowSize > 0, let curTK = tailKeysBuf, let curTV = tailValuesBuf {
            detachTailIfShared()
            let keepK = contiguous(curTK[0..., 0..., flushTokens ..< tailLen, 0...])
            let keepV = contiguous(curTV[0..., 0..., flushTokens ..< tailLen, 0...])
            tailKeysBuf?[0..., 0..., 0 ..< residualWindowSize, 0...] = keepK
            tailValuesBuf?[0..., 0..., 0 ..< residualWindowSize, 0...] = keepV
            tailLen = residualWindowSize
        } else {
            tailLen = 0
        }
    }

    private func fallbackFromNonFiniteFlush() {
        flushFailureCount += 1
        if let existing = materializedKV() {
            (denseKeys, denseValues) = existing
        }
        clearQuantizedStorage()
        tailKeysBuf = nil
        tailValuesBuf = nil
        tailLen = 0
        tailCapacity = 0
        (sharesTail, sharesPool, sharesChunks) = (false, false, false)
        denseFallbackActive = true
    }
}

extension KIVI2BitKVCache {
    private func resolveDummyTail(dtype: DType) -> MLXArray {
        if let buf = dummyTailBuf, buf.dtype == dtype,
           buf.dim(0) == batchSize, buf.dim(1) == numKVHeads, buf.dim(3) == headDim
        {
            return buf
        }
        let buf = MLXArray.zeros([batchSize, numKVHeads, 1, headDim], dtype: dtype)
        dummyTailBuf = buf
        return buf
    }

    private func fusedDecode(queries: MLXArray, scale: Float) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              lastDType == queries.dtype,
              (tailKeysBuf?.dtype ?? queries.dtype) == queries.dtype,
              (tailValuesBuf?.dtype ?? queries.dtype) == queries.dtype,
              let kp = kPacked, let km = kMins, let ks = kScales,
              let vp = vPacked, let vm = vMins, let vs = vScales,
              let cids = tokenChunkIds else { return nil }
        let tk = tailKeysBuf ?? resolveDummyTail(dtype: queries.dtype)
        let tv = tailValuesBuf ?? resolveDummyTail(dtype: queries.dtype)
        let view = KIVI2BitFlashDecodeView(
            kPacked: kp, kMins: km, kScales: ks,
            vPacked: vp, vMins: vm, vScales: vs,
            tokenChunkIds: cids,
            tailK: tk, tailV: tv,
            headDim: headDim,
            quantizedTokens: quantizedTokenCount,
            tailTokens: tailLen,
            activeChunks: chunkCount
        )
        return KIVI2BitFlashDecodeKernel.decodeSDPA(
            q: queries.squeezed(axis: 2), view: view, scale: scale
        )?.expandedDimensions(axis: 2)
    }

    private func materializedKV() -> (MLXArray, MLXArray)? {
        materializedKVCount += 1
        if denseFallbackActive {
            guard let dk = denseKeys, let dv = denseValues else { return nil }
            return (dk, dv)
        }
        guard quantizedTokenCount > 0,
              let kp = kPacked, let km = kMins, let ks = kScales,
              let vp = vPacked, let vm = vMins, let vs = vScales,
              let cids = tokenChunkIds else {
            return activeTailSlice()
        }
        let activeCids = cids[0 ..< quantizedTokenCount]
        let activeKP = kp[0..., 0..., 0 ..< quantizedTokenCount, 0...]
        let activeVP = vp[0..., 0..., 0 ..< quantizedTokenCount, 0...]
        let activeKM = km[0..., 0..., 0 ..< chunkCount, 0...]
        let activeKS = ks[0..., 0..., 0 ..< chunkCount, 0...]
        let activeVM = vm[0..., 0..., 0 ..< quantizedTokenCount]
        let activeVS = vs[0..., 0..., 0 ..< quantizedTokenCount]
        let kLo = activeKM.take(activeCids, axis: 2).asType(.float32)
        let kSc = activeKS.take(activeCids, axis: 2).asType(.float32)
        let prefixK = (KIVI2BitGPUCodec.unpack(activeKP, headDim: headDim) * kSc + kLo).asType(lastDType)
        let vLo = activeVM.expandedDimensions(axis: 3).asType(.float32)
        let vSc = activeVS.expandedDimensions(axis: 3).asType(.float32)
        let prefixV = (KIVI2BitGPUCodec.unpack(activeVP, headDim: headDim) * vSc + vLo).asType(lastDType)
        guard let (tk, tv) = activeTailSlice() else { return (prefixK, prefixV) }
        return (concatenated([prefixK, tk], axis: 2), concatenated([prefixV, tv], axis: 2))
    }
}

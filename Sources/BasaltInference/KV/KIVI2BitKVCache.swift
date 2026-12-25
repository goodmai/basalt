import BasaltCore
import Foundation
import MLX
import MLXLMCommon

private struct KIVI2BitGPUChunk {
    let packed: MLXArray
    let mins: MLXArray
    let scales: MLXArray
    let headDim: Int
}

private enum KIVI2BitGPUCodec {
    static func encode(
        _ slice: MLXArray,
        perChannel: Bool,
        precision: KIVIScalePrecision
    ) -> (chunk: KIVI2BitGPUChunk, finite: MLXArray) {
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
        let chunk = KIVI2BitGPUChunk(packed: packed, mins: minStored, scales: scaleStored, headDim: dim)
        return (chunk, finite)
    }

    static func decode(_ chunk: KIVI2BitGPUChunk) -> MLXArray {
        let p = chunk.packed
        let (batch, heads, tokens, packedCols) = (p.dim(0), p.dim(1), p.dim(2), p.dim(3))
        let mask = MLXArray(UInt8(0x03))
        let u0 = bitwiseAnd(p, mask)
        let u1 = bitwiseAnd(rightShift(p, MLXArray(UInt8(2))), mask)
        let u2 = bitwiseAnd(rightShift(p, MLXArray(UInt8(4))), mask)
        let u3 = bitwiseAnd(rightShift(p, MLXArray(UInt8(6))), mask)
        let unpacked = stacked([u0, u1, u2, u3], axis: 4).reshaped([batch, heads, tokens, packedCols * 4])
        let trimmed = unpacked[0..., 0..., 0..., 0 ..< chunk.headDim].asType(.float32)
        return chunk.mins.asType(.float32) + trimmed * chunk.scales.asType(.float32)
    }
}

package final class KIVI2BitKVCache: KVCache {
    package static let defaultResidualWindow = 32
    package static let defaultFlushChunk = 32

    package let residualWindowSize: Int
    package let flushChunkSize: Int
    package let precision: KIVIScalePrecision

    private var keyChunks: [KIVI2BitGPUChunk] = []
    private var valueChunks: [KIVI2BitGPUChunk] = []
    private var tailKeys: MLXArray?
    private var tailValues: MLXArray?
    private(set) var quantizedTokenCount = 0
    private(set) var denseFallbackActive = false
    private(set) var flushFailureCount = 0
    private(set) var shapeMismatchRejections = 0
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

    package var residualTokenCount: Int { tailKeys?.dim(2) ?? 0 }
    package var offset: Int { quantizedTokenCount + residualTokenCount }
    package var maxSize: Int? { nil }
    package var isTrimmable: Bool { true }

    package func innerState() -> [MLXArray] {
        var arrays = [tailKeys, tailValues].compactMap { $0 }
        for chunk in keyChunks { arrays.append(contentsOf: [chunk.packed, chunk.mins, chunk.scales]) }
        for chunk in valueChunks { arrays.append(contentsOf: [chunk.packed, chunk.mins, chunk.scales]) }
        return arrays
    }

    package var state: [MLXArray] {
        get {
            guard let pair = materializedKV() else { return [] }
            return [pair.0, pair.1]
        }
        set {
            reset()
            if newValue.count == 2 { appendAndFlush(keys: newValue[0], values: newValue[1]) }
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
        guard appendAndFlush(keys: keys, values: values) else { return (keys, values) }
        return materializedKV() ?? (keys, values)
    }

    @discardableResult
    package func trim(_ n: Int) -> Int {
        let trimmed = min(offset, max(0, n))
        guard trimmed > 0 else { return 0 }
        let tailLen = residualTokenCount
        if trimmed <= tailLen {
            let keep = tailLen - trimmed
            if keep == 0 {
                tailKeys = nil
                tailValues = nil
            } else if let tk = tailKeys, let tv = tailValues {
                tailKeys = tk[0..., 0..., 0 ..< keep, 0...]
                tailValues = tv[0..., 0..., 0 ..< keep, 0...]
            }
            return trimmed
        }
        let target = offset - trimmed
        guard target > 0, let full = materializedKV() else {
            reset()
            return trimmed
        }
        let (retB, retH, retD, retDT) = (full.0.dim(0), full.0.dim(1), full.0.dim(3), full.0.dtype)
        reset()
        tailKeys = full.0[0..., 0..., 0 ..< target, 0...]
        tailValues = full.1[0..., 0..., 0 ..< target, 0...]
        (batchSize, numKVHeads, headDim, lastDType) = (retB, retH, retD, retDT)
        return trimmed
    }

    package func copy() -> any KVCache {
        let copy = KIVI2BitKVCache(
            residualWindowSize: residualWindowSize,
            flushChunkSize: flushChunkSize,
            precision: precision
        )
        copy.keyChunks = keyChunks
        copy.valueChunks = valueChunks
        copy.tailKeys = tailKeys
        copy.tailValues = tailValues
        copy.quantizedTokenCount = quantizedTokenCount
        copy.denseFallbackActive = denseFallbackActive
        copy.flushFailureCount = flushFailureCount
        copy.shapeMismatchRejections = shapeMismatchRejections
        copy.batchSize = batchSize
        copy.numKVHeads = numKVHeads
        copy.headDim = headDim
        copy.lastDType = lastDType
        return copy
    }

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
}

extension KIVI2BitKVCache {
    private func reset() {
        keyChunks = []
        valueChunks = []
        tailKeys = nil
        tailValues = nil
        quantizedTokenCount = 0
        denseFallbackActive = false
        flushFailureCount = 0
        shapeMismatchRejections = 0
        batchSize = 0
        numKVHeads = 0
        headDim = 0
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
        keyChunks = []
        valueChunks = []
        quantizedTokenCount = 0
        denseFallbackActive = true
        if let existing {
            tailKeys = concatenated([existing.0, keys], axis: 2)
            tailValues = concatenated([existing.1, values], axis: 2)
        } else {
            tailKeys = keys
            tailValues = values
            (batchSize, numKVHeads, headDim) = (keys.dim(0), keys.dim(1), keys.dim(3))
        }
        return true
    }

    @discardableResult
    private func appendAndFlush(keys: MLXArray, values: MLXArray) -> Bool {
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
        if let tk = tailKeys, let tv = tailValues {
            tailKeys = concatenated([tk, keys], axis: 2)
            tailValues = concatenated([tv, values], axis: 2)
        } else {
            tailKeys = keys
            tailValues = values
        }
        flushIfNeeded()
        return true
    }

    private func flushIfNeeded() {
        guard !denseFallbackActive, let tk = tailKeys, let tv = tailValues else { return }
        let total = tk.dim(2)
        guard total >= residualWindowSize + flushChunkSize else { return }
        let flushTokens = total - residualWindowSize
        let kSlice = tk[0..., 0..., 0 ..< flushTokens, 0...]
        let vSlice = tv[0..., 0..., 0 ..< flushTokens, 0...]
        let kEncoded = KIVI2BitGPUCodec.encode(kSlice, perChannel: true, precision: precision)
        let vEncoded = KIVI2BitGPUCodec.encode(vSlice, perChannel: false, precision: precision)
        let finiteOK = (kEncoded.finite .&& vEncoded.finite).item(Bool.self)
        guard finiteOK else {
            flushFailureCount += 1
            if quantizedTokenCount > 0, let existing = materializedKV() {
                (tailKeys, tailValues) = existing
                keyChunks = []
                valueChunks = []
                quantizedTokenCount = 0
            }
            denseFallbackActive = true
            return
        }
        keyChunks.append(kEncoded.chunk)
        valueChunks.append(vEncoded.chunk)
        quantizedTokenCount += flushTokens
        tailKeys = residualWindowSize > 0 ? tk[0..., 0..., flushTokens..., 0...] : nil
        tailValues = residualWindowSize > 0 ? tv[0..., 0..., flushTokens..., 0...] : nil
    }

    private func materializedKV() -> (MLXArray, MLXArray)? {
        guard quantizedTokenCount > 0 else {
            guard let tk = tailKeys, let tv = tailValues else { return nil }
            return (tk, tv)
        }
        let prefixK = decodePlane(chunks: keyChunks)
        let prefixV = decodePlane(chunks: valueChunks)
        guard let tk = tailKeys, let tv = tailValues else { return (prefixK, prefixV) }
        return (concatenated([prefixK, tk], axis: 2), concatenated([prefixV, tv], axis: 2))
    }

    private func decodePlane(chunks: [KIVI2BitGPUChunk]) -> MLXArray {
        let decoded = chunks.map(KIVI2BitGPUCodec.decode)
        let joined = decoded.count == 1 ? decoded[0] : concatenated(decoded, axis: 2)
        return joined.asType(lastDType)
    }
}

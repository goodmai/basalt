import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package final class KIVI2BitKVCache: KVCache {
    package static let defaultResidualWindow = 32
    package static let defaultFlushChunk = 32

    package let residualWindowSize: Int
    package let flushChunkSize: Int
    package let precision: KIVIScalePrecision

    private var compressedKeys: [[KIVIQuantizedTensor]] = []
    private var compressedValues: [[KIVIQuantizedTensor]] = []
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

    package func innerState() -> [MLXArray] { [tailKeys, tailValues].compactMap { $0 } }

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
        let retainedBatch = full.0.dim(0)
        let retainedHeads = full.0.dim(1)
        let retainedHeadDim = full.0.dim(3)
        let retainedDType = full.0.dtype
        reset()
        tailKeys = full.0[0..., 0..., 0 ..< target, 0...]
        tailValues = full.1[0..., 0..., 0 ..< target, 0...]
        batchSize = retainedBatch
        numKVHeads = retainedHeads
        headDim = retainedHeadDim
        lastDType = retainedDType
        return trimmed
    }

    package func copy() -> any KVCache {
        let copy = KIVI2BitKVCache(
            residualWindowSize: residualWindowSize,
            flushChunkSize: flushChunkSize,
            precision: precision
        )
        copy.compressedKeys = compressedKeys
        copy.compressedValues = compressedValues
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
        compressedKeys = []
        compressedValues = []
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
        compressedKeys = []
        compressedValues = []
        quantizedTokenCount = 0
        denseFallbackActive = true
        if let existing {
            tailKeys = concatenated([existing.0, keys], axis: 2)
            tailValues = concatenated([existing.1, values], axis: 2)
        } else {
            tailKeys = keys
            tailValues = values
            batchSize = keys.dim(0)
            numKVHeads = keys.dim(1)
            headDim = keys.dim(3)
        }
        return true
    }

    @discardableResult
    private func appendAndFlush(keys: MLXArray, values: MLXArray) -> Bool {
        guard keys.ndim == 4, values.ndim == 4, keys.dim(2) == values.dim(2), keys.dim(2) > 0 else { return false }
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
            batchSize = keys.dim(0)
            numKVHeads = keys.dim(1)
            headDim = keys.dim(3)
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
        let kHost = contiguous(tk[0..., 0..., 0 ..< flushTokens, 0...].asType(.float32)).asArray(Float.self)
        let vHost = contiguous(tv[0..., 0..., 0 ..< flushTokens, 0...].asType(.float32)).asArray(Float.self)
        let cfg = KIVI2BitConfig(precision: precision, residualWindowSize: 0)
        let planeSize = flushTokens * headDim
        var pendingK: [[KIVIQuantizedTensor]] = []
        var pendingV: [[KIVIQuantizedTensor]] = []
        do {
            for b in 0 ..< batchSize {
                var kRow: [KIVIQuantizedTensor] = []
                var vRow: [KIVIQuantizedTensor] = []
                kRow.reserveCapacity(numKVHeads)
                vRow.reserveCapacity(numKVHeads)
                for h in 0 ..< numKVHeads {
                    let start = (b * numKVHeads + h) * planeSize
                    kRow.append(try KIVI2BitKVCodec.encodeKeys(Array(kHost[start ..< (start + planeSize)]), seqLen: flushTokens, headDim: headDim, config: cfg))
                    vRow.append(try KIVI2BitKVCodec.encodeValues(Array(vHost[start ..< (start + planeSize)]), seqLen: flushTokens, headDim: headDim, config: cfg))
                }
                pendingK.append(kRow)
                pendingV.append(vRow)
            }
        } catch {
            flushFailureCount += 1
            denseFallbackActive = true
            return
        }
        compressedKeys.append(contentsOf: pendingK)
        compressedValues.append(contentsOf: pendingV)
        quantizedTokenCount += flushTokens
        if residualWindowSize > 0 {
            tailKeys = tk[0..., 0..., flushTokens..., 0...]
            tailValues = tv[0..., 0..., flushTokens..., 0...]
        } else {
            tailKeys = nil
            tailValues = nil
        }
    }

    private func materializedKV() -> (MLXArray, MLXArray)? {
        guard quantizedTokenCount > 0 else {
            guard let tk = tailKeys, let tv = tailValues else { return nil }
            return (tk, tv)
        }
        let prefixK = decodePlane(chunks: compressedKeys, isKey: true)
        let prefixV = decodePlane(chunks: compressedValues, isKey: false)
        guard let tk = tailKeys, let tv = tailValues else { return (prefixK, prefixV) }
        return (concatenated([prefixK, tk], axis: 2), concatenated([prefixV, tv], axis: 2))
    }

    private func decodePlane(chunks: [[KIVIQuantizedTensor]], isKey: Bool) -> MLXArray {
        let numChunks = chunks.count / max(1, batchSize)
        var out = [Float]()
        out.reserveCapacity(batchSize * numKVHeads * quantizedTokenCount * headDim)
        for b in 0 ..< batchSize {
            for h in 0 ..< numKVHeads {
                for c in 0 ..< numChunks {
                    let tensor = chunks[c * batchSize + b][h]
                    out.append(contentsOf: isKey ? KIVI2BitKVCodec.decodeKeys(tensor) : KIVI2BitKVCodec.decodeValues(tensor))
                }
            }
        }
        return MLXArray(out, [batchSize, numKVHeads, quantizedTokenCount, headDim]).asType(lastDType)
    }
}

import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public final class K2V1TwoTierKVCache: KVCacheAttentionProtocol {
    public let config: K2V1Config
    public let tempDirectory: URL?
    public let requiresAttentionThroughCache = true

    private var k2Codes: MLXArray?
    private var k2Scales: MLXArray?
    private var v1Codes: MLXArray?
    private var v1Scales: MLXArray?
    private var q8KCodes: MLXArray?
    private var q8KScales: MLXArray?
    private var q8VCodes: MLXArray?
    private var q8VScales: MLXArray?
    private var fallbackKeys: MLXArray?
    private var fallbackValues: MLXArray?
    private var diskSlot: K2V1DiskSlot?
    private var tokenCount = 0
    private var capacity = 0
    private var kvHeads = 0
    private var headDim = 0
    private var storedDType: DType = .float16
    public private(set) var twoTierSteps = 0
    public private(set) var materializedForCaller = false

    public init(config: K2V1Config = .defaultUnified, tempDirectory: URL? = nil) {
        self.config = config
        self.tempDirectory = tempDirectory
    }

    public static func replacingFullAttention(
        _ caches: [any KVCache],
        config: K2V1Config = .defaultUnified,
        tempDirectory: URL? = nil
    ) -> [any KVCache] {
        caches.map { cache in
            type(of: cache) == KVCacheSimple.self
                ? K2V1TwoTierKVCache(config: config, tempDirectory: tempDirectory)
                : cache
        }
    }

    public static func modelAttendsThroughCache(
        _ model: any LanguageModel,
        config: K2V1Config = .defaultUnified
    ) throws -> Bool {
        let caches = replacingFullAttention(try model.newCache(parameters: nil), config: config)
        let probes = caches.compactMap { $0 as? K2V1TwoTierKVCache }
        guard !probes.isEmpty, !model.usesLatentMLACache, LeJEPABackbone.ownsAllLayerCaches(model, caches: caches) else {
            return false
        }
        _ = model(LMInput.Text(tokens: MLXArray([Int32(0)]).reshaped(1, 1)), cache: caches, state: nil)
        return probes.allSatisfy { !$0.materializedForCaller }
    }

    public var offset: Int { tokenCount }
    public var maxSize: Int? { nil }
    public var isTrimmable: Bool { true }
    public var diskBytes: Int64 { diskSlot?.diskBytes ?? 0 }
    public var ramLRUBytes: Int64 { diskSlot?.ramBytes ?? 0 }
    public var lruUsedSlots: Int { diskSlot?.core.usedCount ?? 0 }

    public var compressedBuffer: K2V1CompressedTensor? {
        guard tokenCount > 0, let k2Codes, let k2Scales, let v1Codes, let v1Scales else { return nil }
        return K2V1CompressedTensor(
            k2Codes: k2Codes[0..., 0..., 0 ..< tokenCount, 0...],
            k2Scales: k2Scales[0..., 0..., 0 ..< tokenCount],
            v1Codes: v1Codes[0..., 0..., 0 ..< tokenCount, 0...],
            v1Scales: v1Scales[0..., 0..., 0 ..< tokenCount]
        )
    }

    public func innerState() -> [MLXArray] {
        [k2Codes, k2Scales, v1Codes, v1Scales, q8KCodes, q8KScales, q8VCodes, q8VScales, fallbackKeys, fallbackValues]
            .compactMap { $0 }
    }

    public var state: [MLXArray] {
        get {
            guard let (k, v) = materializedKV(dtype: storedDType) else { return [] }
            return [k, v]
        }
        set { preconditionFailure("K2V1TwoTierKVCache is never restored from a serialized prompt cache") }
    }

    public var metaState: [String] {
        get { [config.mode.rawValue, String(offset)] }
        set { preconditionFailure("K2V1TwoTierKVCache is never restored from a serialized prompt cache") }
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        guard n > 0, tokenCount > 0 else { return 0 }
        let removed = min(n, tokenCount)
        tokenCount -= removed
        diskSlot?.rollback(newLength: tokenCount)
        if let fk = fallbackKeys, let fv = fallbackValues {
            fallbackKeys = tokenCount == 0 ? nil : fk[0..., 0..., 0 ..< tokenCount, 0...]
            fallbackValues = tokenCount == 0 ? nil : fv[0..., 0..., 0 ..< tokenCount, 0...]
        }
        return removed
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 1 else { return .none }
        if returnArray || (windowSize.map { n > $0 } ?? false) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    public func close() {
        diskSlot?.close()
        diskSlot = nil
    }

    public func copy() -> any KVCache {
        let copied = K2V1TwoTierKVCache(config: config, tempDirectory: tempDirectory)
        if tokenCount > 0, k2Codes != nil {
            let n = tokenCount
            copied.k2Codes = k2Codes.map { stopGradient(contiguous($0[0..., 0..., 0 ..< n, 0...])) }
            copied.k2Scales = k2Scales.map { stopGradient(contiguous($0[0..., 0..., 0 ..< n])) }
            copied.v1Codes = v1Codes.map { stopGradient(contiguous($0[0..., 0..., 0 ..< n, 0...])) }
            copied.v1Scales = v1Scales.map { stopGradient(contiguous($0[0..., 0..., 0 ..< n])) }
            copied.q8KCodes = q8KCodes.map { stopGradient(contiguous($0[0..., 0..., 0 ..< n, 0...])) }
            copied.q8KScales = q8KScales.map { stopGradient(contiguous($0[0..., 0..., 0 ..< n, 0...])) }
            copied.q8VCodes = q8VCodes.map { stopGradient(contiguous($0[0..., 0..., 0 ..< n, 0...])) }
            copied.q8VScales = q8VScales.map { stopGradient(contiguous($0[0..., 0..., 0 ..< n, 0...])) }
            copied.capacity = n
        }
        copied.fallbackKeys = fallbackKeys.map { stopGradient(contiguous($0)) }
        copied.fallbackValues = fallbackValues.map { stopGradient(contiguous($0)) }
        copied.diskSlot = try? diskSlot?.clone()
        copied.tokenCount = tokenCount
        copied.kvHeads = kvHeads
        copied.headDim = headDim
        copied.storedDType = storedDType
        copied.twoTierSteps = twoTierSteps
        copied.materializedForCaller = materializedForCaller
        return copied
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        appendTokens(keys: keys, values: values)
        return materializedKV(dtype: keys.dtype) ?? (keys, values)
    }

    public func updateAndAttend(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        appendTokens(keys: keys, values: values)
        if let fk = fallbackKeys, let fv = fallbackValues {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: fk, values: fv, scale: scale, mask: mask)
        }
        let qLen = queries.dim(2)
        let isArrayMask: Bool = if case .array = mask { true } else { false }
        let causal: Bool = if case .causal = mask { true } else { qLen > 1 }
        guard !isArrayMask,
              queries.dim(0) == 1,
              qLen <= K2V1MetalKernels.maxQueryRows,
              let compressed = currentRawCompressed()
        else {
            let (fullK, fullV) = materializedKV(dtype: queries.dtype) ?? (keys, values)
            return MLXFast.scaledDotProductAttention(queries: queries, keys: fullK, values: fullV, scale: scale, mask: mask)
        }
        twoTierSteps += 1
        return attendCompressed(queries: queries, compressed: compressed, scale: scale, causal: causal)
    }
}

extension K2V1TwoTierKVCache {
    private func appendTokens(keys: MLXArray, values: MLXArray) {
        let added = keys.dim(2)
        guard added > 0 else { return }
        storedDType = keys.dtype
        let d = keys.dim(3)
        guard keys.dim(0) == 1, d > 0, d.isMultiple(of: 32), d <= K2V1MetalKernels.maxHeadDim else {
            appendFallback(keys: keys, values: values)
            return
        }
        kvHeads = keys.dim(1)
        headDim = d
        let start = tokenCount
        let needed = start + added
        ensureCapacity(needed)
        let comp = K2V1MetalKernels.quantizeK2V1(keys: keys, values: values)
        let q8K = K2V1MetalKernels.q8Quantize(keys)
        let q8V = K2V1MetalKernels.q8Quantize(values)
        writeK2V1Slice(comp, start: start, end: needed)
        switch config.mode {
        case .unifiedMemory:
            writeQ8Slice(q8K: q8K, q8V: q8V, start: start, end: needed)
        case .diskSpill:
            appendToDiskSlot(q8K: q8K, q8V: q8V, start: start)
        }
        tokenCount = needed
    }

    private func appendFallback(keys: MLXArray, values: MLXArray) {
        if let fk = fallbackKeys, let fv = fallbackValues {
            fallbackKeys = concatenated([fk, keys], axis: 2)
            fallbackValues = concatenated([fv, values], axis: 2)
        } else {
            fallbackKeys = keys
            fallbackValues = values
        }
        tokenCount += keys.dim(2)
    }

    private func ensureCapacity(_ needed: Int) {
        guard needed > capacity else { return }
        let nextCap = max(needed, max(256, capacity * 2))
        let blocks = headDim / 32
        k2Codes = growArray(k2Codes, shape: [1, kvHeads, nextCap, blocks * 2], dtype: .uint32)
        k2Scales = growArray(k2Scales, shape: [1, kvHeads, nextCap], dtype: .float16)
        v1Codes = growArray(v1Codes, shape: [1, kvHeads, nextCap, blocks], dtype: .uint32)
        v1Scales = growArray(v1Scales, shape: [1, kvHeads, nextCap], dtype: .float16)
        if config.mode == .unifiedMemory {
            q8KCodes = growArray(q8KCodes, shape: [1, kvHeads, nextCap, headDim], dtype: .int8)
            q8KScales = growArray(q8KScales, shape: [1, kvHeads, nextCap, blocks], dtype: .float16)
            q8VCodes = growArray(q8VCodes, shape: [1, kvHeads, nextCap, headDim], dtype: .int8)
            q8VScales = growArray(q8VScales, shape: [1, kvHeads, nextCap, blocks], dtype: .float16)
        }
        capacity = nextCap
    }

    private func growArray(_ existing: MLXArray?, shape: [Int], dtype: DType) -> MLXArray {
        let fresh = MLXArray.zeros(shape, dtype: dtype)
        guard let existing, tokenCount > 0 else { return fresh }
        if shape.count == 3 {
            fresh[0..., 0..., 0 ..< tokenCount] = existing[0..., 0..., 0 ..< tokenCount]
        } else {
            fresh[0..., 0..., 0 ..< tokenCount, 0...] = existing[0..., 0..., 0 ..< tokenCount, 0...]
        }
        return fresh
    }

    private func writeK2V1Slice(_ comp: K2V1CompressedTensor, start: Int, end: Int) {
        k2Codes?[0..., 0..., start ..< end, 0...] = comp.k2Codes
        k2Scales?[0..., 0..., start ..< end] = comp.k2Scales
        v1Codes?[0..., 0..., start ..< end, 0...] = comp.v1Codes
        v1Scales?[0..., 0..., start ..< end] = comp.v1Scales
    }

    private func writeQ8Slice(q8K: K2V1Q8Tensor, q8V: K2V1Q8Tensor, start: Int, end: Int) {
        q8KCodes?[0..., 0..., start ..< end, 0...] = q8K.codes
        q8KScales?[0..., 0..., start ..< end, 0...] = q8K.scales
        q8VCodes?[0..., 0..., start ..< end, 0...] = q8V.codes
        q8VScales?[0..., 0..., start ..< end, 0...] = q8V.scales
    }

    private func appendToDiskSlot(q8K: K2V1Q8Tensor, q8V: K2V1Q8Tensor, start: Int) {
        if diskSlot == nil {
            let layout = K2V1TokenRecordLayout(kvHeads: kvHeads, headDim: headDim)
            diskSlot = try? K2V1DiskSlot(layout: layout, config: config, tempDirectory: tempDirectory)
        }
        try? diskSlot?.appendChunk(startPos: start, q8Keys: q8K, q8Values: q8V, commit: true)
    }
}

extension K2V1TwoTierKVCache {
    private func currentRawCompressed() -> K2V1CompressedTensor? {
        guard let k2Codes, let k2Scales, let v1Codes, let v1Scales else { return nil }
        return K2V1CompressedTensor(k2Codes: k2Codes, k2Scales: k2Scales, v1Codes: v1Codes, v1Scales: v1Scales)
    }

    private func attendCompressed(
        queries: MLXArray,
        compressed: K2V1CompressedTensor,
        scale: Float,
        causal: Bool
    ) -> MLXArray {
        let options = K2V1AttentionOptions(kvLength: tokenCount, kvCapacity: capacity, scale: scale, causal: causal)
        switch config.mode {
        case .unifiedMemory:
            guard let q8KCodes, let q8KScales, let q8VCodes, let q8VScales else {
                return MLXArray.zeros(queries.shape, dtype: queries.dtype)
            }
            return K2V1MetalKernels.twoTierAttend(
                K2V1TwoTierAttendRequest(
                    queries: queries,
                    compressed: compressed,
                    q8Keys: K2V1Q8Tensor(codes: q8KCodes, scales: q8KScales),
                    q8Values: K2V1Q8Tensor(codes: q8VCodes, scales: q8VScales),
                    options: options,
                    config: config
                )
            )
        case .diskSpill:
            guard let diskSlot else { return MLXArray.zeros(queries.shape, dtype: queries.dtype) }
            if tokenCount > diskSlot.core.lruSlots {
                let topPos = K2V1MetalKernels.k2LookaheadTopPositions(
                    queries: queries,
                    compressed: compressed,
                    options: options,
                    topK: min(config.prefetchTopK, tokenCount)
                )
                try? diskSlot.loadMissingSync(positions: topPos, currentLength: tokenCount)
            }
            return K2V1MetalKernels.attendWithLRU(
                K2V1LRUAttentionRequest(
                    queries: queries,
                    compressed: compressed,
                    lru: diskSlot.mlxLRUBuffers(),
                    options: options
                )
            )
        }
    }

    private func materializedKV(dtype: DType) -> (MLXArray, MLXArray)? {
        guard tokenCount > 0 else { return nil }
        if let fk = fallbackKeys, let fv = fallbackValues { return (fk.asType(dtype), fv.asType(dtype)) }
        switch config.mode {
        case .unifiedMemory:
            guard let q8KCodes, let q8KScales, let q8VCodes, let q8VScales else { return nil }
            let k = K2V1MetalKernels.q8Dequantize(
                K2V1Q8Tensor(codes: q8KCodes[0..., 0..., 0 ..< tokenCount, 0...], scales: q8KScales[0..., 0..., 0 ..< tokenCount, 0...]),
                dtype: dtype
            )
            let v = K2V1MetalKernels.q8Dequantize(
                K2V1Q8Tensor(codes: q8VCodes[0..., 0..., 0 ..< tokenCount, 0...], scales: q8VScales[0..., 0..., 0 ..< tokenCount, 0...]),
                dtype: dtype
            )
            return (k, v)
        case .diskSpill:
            guard let diskSlot, let slab = try? diskSlot.readSlab(start: 0, length: tokenCount) else { return nil }
            return (
                K2V1MetalKernels.q8Dequantize(slab.keys, dtype: dtype),
                K2V1MetalKernels.q8Dequantize(slab.values, dtype: dtype)
            )
        }
    }
}

public enum K2V1LookaheadCoordinator {
    public static func scheduleLookaheadPrefetch(
        afterLayer currentLayer: Int,
        caches: [any KVCache],
        approxQueries: MLXArray,
        stores: [Int: K2V1DiskStore],
        scale: Float,
        config: K2V1Config = .defaultDisk
    ) async throws(BasaltError) {
        let isFull = caches.map { $0 is K2V1TwoTierKVCache }
        guard let targetLayer = K2V1LookaheadPlanner.targetLayer(
            after: currentLayer,
            lookaheadLayers: config.lookaheadLayers,
            isFullAttention: isFull
        ) else { return }
        guard let targetCache = caches[targetLayer] as? K2V1TwoTierKVCache,
              targetCache.config.mode == .diskSpill,
              let compressed = targetCache.compressedBuffer,
              let store = stores[targetLayer]
        else { return }
        let kvLen = targetCache.offset
        let topPositions = K2V1MetalKernels.k2LookaheadTopPositions(
            queries: approxQueries,
            compressed: compressed,
            options: K2V1AttentionOptions(kvLength: kvLen, kvCapacity: kvLen, scale: scale, causal: false),
            topK: config.prefetchTopK
        )
        try await store.startPrefetch(candidatePositions: topPositions, currentLength: kvLen)
    }
}

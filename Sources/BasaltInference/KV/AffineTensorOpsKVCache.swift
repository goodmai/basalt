import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct AffineTensorOpsKVConfig: Sendable, Equatable, Codable {
    public var bits: AffineKVBits
    public var groupSize: Int
    public var sinkTokens: Int
    public var quantizeChunkSize: Int
    public var maxQueryRows: Int

    public init(
        bits: AffineKVBits = .affine4,
        groupSize: Int = 64,
        sinkTokens: Int = 4,
        quantizeChunkSize: Int = 16,
        maxQueryRows: Int = AffineTensorOpsKVMetal.maxQueryRows
    ) {
        self.bits = bits
        self.groupSize = max(8, groupSize)
        self.sinkTokens = max(0, sinkTokens)
        self.quantizeChunkSize = max(1, quantizeChunkSize)
        self.maxQueryRows = min(max(1, maxQueryRows), AffineTensorOpsKVMetal.maxQueryRows)
    }

    public static let affine4Default = AffineTensorOpsKVConfig(bits: .affine4, groupSize: 64, sinkTokens: 4)
    public static let affine8Default = AffineTensorOpsKVConfig(bits: .affine8, groupSize: 64, sinkTokens: 4)
}

public final class AffineTensorOpsKVCache: KVCacheAttentionProtocol {
    public let config: AffineTensorOpsKVConfig
    public let requiresAttentionThroughCache = true

    private var sinkKeys: MLXArray?
    private var sinkValues: MLXArray?
    private var quantKeys: AffineKVQuantizedBuffer?
    private var quantValues: AffineKVQuantizedBuffer?
    private var tailKeys: MLXArray?
    private var tailValues: MLXArray?
    private(set) var rolledOutCount = 0
    private(set) var kernelSteps = 0
    private(set) var materializedForCaller = false

    public init(config: AffineTensorOpsKVConfig = .affine4Default) {
        self.config = config
    }

    public static func replacingFullAttention(
        _ caches: [any KVCache],
        config: AffineTensorOpsKVConfig
    ) -> [any KVCache] {
        caches.map { layer in
            type(of: layer) == KVCacheSimple.self ? AffineTensorOpsKVCache(config: config) : layer
        }
    }

    public var sinkCount: Int { sinkKeys?.dim(2) ?? 0 }
    public var quantizedCount: Int { quantKeys?.tokenCount ?? 0 }
    public var tailCount: Int { tailKeys?.dim(2) ?? 0 }
    public var storedCount: Int { sinkCount + quantizedCount + tailCount }
    public var offset: Int { storedCount + rolledOutCount }
    public var maxSize: Int? { nil }
    public var isTrimmable: Bool { rolledOutCount == 0 }

    public func innerState() -> [MLXArray] {
        var arrays: [MLXArray] = []
        if let sinkKeys { arrays.append(sinkKeys) }
        if let sinkValues { arrays.append(sinkValues) }
        if let quantKeys { arrays.append(contentsOf: quantKeys.arrays) }
        if let quantValues { arrays.append(contentsOf: quantValues.arrays) }
        if let tailKeys { arrays.append(tailKeys) }
        if let tailValues { arrays.append(tailValues) }
        return arrays
    }

    public var state: [MLXArray] {
        get {
            guard let (k, v) = materializedKV(dtype: sinkKeys?.dtype ?? tailKeys?.dtype ?? .float32) else { return [] }
            return [k, v]
        }
        set {
            sinkKeys = nil
            sinkValues = nil
            quantKeys = nil
            quantValues = nil
            tailKeys = nil
            tailValues = nil
            rolledOutCount = 0
            if newValue.count == 2, newValue[0].dim(2) > 0 {
                appendTokens(keys: newValue[0], values: newValue[1])
            }
        }
    }

    public var metaState: [String] {
        get {
            [
                "affine\(config.bits.rawValue)",
                String(config.groupSize),
                String(config.sinkTokens),
                String(offset),
                String(rolledOutCount),
            ]
        }
        set {
            if newValue.count >= 5, let rolled = Int(newValue[4]) {
                rolledOutCount = max(0, rolled)
            }
        }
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
        let qLen = queries.dim(2)
        let isArrayMask: Bool = if case .array = mask { true } else { false }
        let causal: Bool = if case .causal = mask { true } else { qLen > 1 }
        if !isArrayMask, qLen <= config.maxQueryRows, quantKeys != nil {
            kernelSteps += 1
            var attendInputs = AffineTensorOpsKVMetal.AttendInputs(
                queries: queries,
                quantKeys: quantKeys,
                quantValues: quantValues,
                scale: scale,
                causal: causal
            )
            attendInputs.sinkKeys = sinkKeys
            attendInputs.sinkValues = sinkValues
            attendInputs.tailKeys = tailKeys
            attendInputs.tailValues = tailValues
            return AffineTensorOpsKVMetal.attend(attendInputs)
        }
        let (fullK, fullV) = materializedKV(dtype: queries.dtype) ?? (keys, values)
        return MLXFast.scaledDotProductAttention(
            queries: queries,
            keys: fullK,
            values: fullV,
            scale: scale,
            mask: mask
        )
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 1 else { return .none }
        if returnArray || (windowSize.map { n > $0 } ?? false) {
            return .array(createCausalMask(n: n, offset: storedCount, windowSize: windowSize))
        }
        return .causal
    }

    public func copy() -> any KVCache {
        let copied = AffineTensorOpsKVCache(config: config)
        copied.sinkKeys = sinkKeys
        copied.sinkValues = sinkValues
        copied.quantKeys = quantKeys
        copied.quantValues = quantValues
        copied.tailKeys = tailKeys
        copied.tailValues = tailValues
        copied.rolledOutCount = rolledOutCount
        copied.kernelSteps = kernelSteps
        copied.materializedForCaller = materializedForCaller
        return copied
    }
}

extension AffineTensorOpsKVCache {
    @discardableResult
    public func trim(_ n: Int) -> Int {
        guard n > 0 else { return 0 }
        var remaining = min(n, storedCount)
        let removedTotal = remaining
        remaining -= trimTail(remaining)
        remaining -= trimQuantized(remaining)
        _ = trimSink(remaining)
        return removedTotal
    }

    @discardableResult
    public func kvRoll(keepPrefix: Int, dropCount: Int) -> Int {
        guard dropCount > 0 else { return 0 }
        let safePrefix = max(sinkCount, min(keepPrefix, storedCount))
        var dropped = dropQuantizedRange(safePrefix: safePrefix, maxDrop: dropCount)
        dropped += dropTailRange(safePrefix: safePrefix, maxDrop: dropCount - dropped)
        rolledOutCount += dropped
        return dropped
    }

    private func trimTail(_ count: Int) -> Int {
        guard count > 0, let tk = tailKeys, let tv = tailValues else { return 0 }
        let cut = min(count, tk.dim(2))
        let keep = tk.dim(2) - cut
        tailKeys = keep == 0 ? nil : tk[.ellipsis, ..<keep, 0...]
        tailValues = keep == 0 ? nil : tv[.ellipsis, ..<keep, 0...]
        return cut
    }

    private func trimQuantized(_ count: Int) -> Int {
        guard count > 0, let qk = quantKeys, let qv = quantValues else { return 0 }
        let cut = min(count, qk.tokenCount)
        let keep = qk.tokenCount - cut
        quantKeys = keep == 0 ? nil : qk.sliced(0 ..< keep)
        quantValues = keep == 0 ? nil : qv.sliced(0 ..< keep)
        return cut
    }

    private func trimSink(_ count: Int) -> Int {
        guard count > 0, let sk = sinkKeys, let sv = sinkValues else { return 0 }
        let cut = min(count, sk.dim(2))
        let keep = sk.dim(2) - cut
        sinkKeys = keep == 0 ? nil : sk[.ellipsis, ..<keep, 0...]
        sinkValues = keep == 0 ? nil : sv[.ellipsis, ..<keep, 0...]
        return cut
    }

    private func dropQuantizedRange(safePrefix: Int, maxDrop: Int) -> Int {
        guard maxDrop > 0, let qk = quantKeys, let qv = quantValues else { return 0 }
        let localStart = max(0, safePrefix - sinkCount)
        guard localStart < qk.tokenCount else { return 0 }
        let localEnd = min(qk.tokenCount, localStart + maxDrop)
        let actual = localEnd - localStart
        guard actual > 0 else { return 0 }
        if localStart == 0, localEnd == qk.tokenCount {
            (quantKeys, quantValues) = (nil, nil)
        } else if localStart == 0 {
            quantKeys = qk.sliced(localEnd ..< qk.tokenCount)
            quantValues = qv.sliced(localEnd ..< qv.tokenCount)
        } else if localEnd == qk.tokenCount {
            quantKeys = qk.sliced(0 ..< localStart)
            quantValues = qv.sliced(0 ..< localStart)
        } else {
            quantKeys = qk.sliced(0 ..< localStart).appending(qk.sliced(localEnd ..< qk.tokenCount))
            quantValues = qv.sliced(0 ..< localStart).appending(qv.sliced(localEnd ..< qv.tokenCount))
        }
        return actual
    }

    private func dropTailRange(safePrefix: Int, maxDrop: Int) -> Int {
        guard maxDrop > 0, let tk = tailKeys, let tv = tailValues else { return 0 }
        let tailStart = max(0, safePrefix - sinkCount - quantizedCount)
        guard tailStart < tk.dim(2) else { return 0 }
        let tailEnd = min(tk.dim(2), tailStart + maxDrop)
        let actual = tailEnd - tailStart
        guard actual > 0 else { return 0 }
        if tailStart == 0, tailEnd == tk.dim(2) {
            (tailKeys, tailValues) = (nil, nil)
        } else if tailStart == 0 {
            tailKeys = tk[.ellipsis, tailEnd..., 0...]
            tailValues = tv[.ellipsis, tailEnd..., 0...]
        } else {
            tailKeys = concatenated([tk[.ellipsis, ..<tailStart, 0...], tk[.ellipsis, tailEnd..., 0...]], axis: 2)
            tailValues = concatenated([tv[.ellipsis, ..<tailStart, 0...], tv[.ellipsis, tailEnd..., 0...]], axis: 2)
        }
        return actual
    }
}

extension AffineTensorOpsKVCache {
    public func materializedKV(dtype: DType = .float32) -> (MLXArray, MLXArray)? {
        var ks: [MLXArray] = []
        var vs: [MLXArray] = []
        if let sinkKeys, let sinkValues, sinkKeys.dim(2) > 0 {
            ks.append(sinkKeys.asType(dtype))
            vs.append(sinkValues.asType(dtype))
        }
        if let quantKeys, let quantValues, quantKeys.tokenCount > 0 {
            ks.append(AffineTensorOpsKVMetal.dequantize(quantKeys, dtype: dtype))
            vs.append(AffineTensorOpsKVMetal.dequantize(quantValues, dtype: dtype))
        }
        if let tailKeys, let tailValues, tailKeys.dim(2) > 0 {
            ks.append(tailKeys.asType(dtype))
            vs.append(tailValues.asType(dtype))
        }
        guard !ks.isEmpty else { return nil }
        return (
            ks.count == 1 ? ks[0] : concatenated(ks, axis: 2),
            vs.count == 1 ? vs[0] : concatenated(vs, axis: 2)
        )
    }

    private func appendTokens(keys: MLXArray, values: MLXArray) {
        var remK = keys
        var remV = values
        let sinkNeed = max(0, config.sinkTokens - sinkCount)
        if sinkNeed > 0, remK.dim(2) > 0 {
            let take = min(sinkNeed, remK.dim(2))
            let addK = remK[.ellipsis, ..<take, 0...]
            let addV = remV[.ellipsis, ..<take, 0...]
            sinkKeys = sinkKeys.map { concatenated([$0, addK], axis: 2) } ?? addK
            sinkValues = sinkValues.map { concatenated([$0, addV], axis: 2) } ?? addV
            if take == remK.dim(2) { return }
            remK = remK[.ellipsis, take..., 0...]
            remV = remV[.ellipsis, take..., 0...]
        }
        if let tk = tailKeys, let tv = tailValues {
            tailKeys = concatenated([tk, remK], axis: 2)
            tailValues = concatenated([tv, remV], axis: 2)
        } else {
            tailKeys = remK
            tailValues = remV
        }
        flushTailToQuantizedIfNeeded()
    }

    private func flushTailToQuantizedIfNeeded() {
        guard let tk = tailKeys, let tv = tailValues else { return }
        let count = tk.dim(2)
        guard count >= config.quantizeChunkSize else { return }
        let flushCount = (count / config.quantizeChunkSize) * config.quantizeChunkSize
        guard flushCount > 0 else { return }
        let qkChunk = AffineTensorOpsKVMetal.quantize(
            tk[.ellipsis, ..<flushCount, 0...],
            bits: config.bits,
            groupSize: config.groupSize
        )
        let qvChunk = AffineTensorOpsKVMetal.quantize(
            tv[.ellipsis, ..<flushCount, 0...],
            bits: config.bits,
            groupSize: config.groupSize
        )
        quantKeys = quantKeys.map { $0.appending(qkChunk) } ?? qkChunk
        quantValues = quantValues.map { $0.appending(qvChunk) } ?? qvChunk
        if flushCount == count {
            tailKeys = nil
            tailValues = nil
        } else {
            tailKeys = tk[.ellipsis, flushCount..., 0...]
            tailValues = tv[.ellipsis, flushCount..., 0...]
        }
    }
}

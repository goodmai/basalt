import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import Synchronization

package struct MuseGlimmerGQAAttentionSpec: Sendable, Equatable {
    package let scale: Float
    package let windowSize: Int?

    package init(scale: Float, windowSize: Int?) {
        self.scale = scale
        self.windowSize = windowSize
    }
}

package struct MuseGlimmerGQAPositions {
    package let queryPositions: MLXArray
    package let keyPositions: MLXArray
    package let validKeyLengths: MLXArray
    package let splitKeyCount: Int?

    package init(queryPositions: MLXArray, keyPositions: MLXArray, validKeyLengths: MLXArray, splitKeyCount: Int? = nil) {
        self.queryPositions = queryPositions
        self.keyPositions = keyPositions
        self.validKeyLengths = validKeyLengths
        self.splitKeyCount = splitKeyCount
    }
}

package struct MuseGlimmerAttentionKernelStatus: Sendable, Equatable {
    package var splitKVHits: Int
    package var fallbackHits: Int

    package init(splitKVHits: Int = 0, fallbackHits: Int = 0) {
        self.splitKVHits = splitKVHits
        self.fallbackHits = fallbackHits
    }
}

package enum MuseGlimmerGQAAttentionKernel {
    package static let requiredGQARatio = 16
    private static let headsPerThreadgroup = 4
    private static let simdGroupsPerThreadgroup = 4
    private static let targetThreadgroups = 160
    private static let maxSplits = 32
    private static let minTokensPerSplit = 32
    private static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    private static let supportedHeadDims: Set<Int> = [64, 128]

    private final class TelemetryBox: Sendable {
        let mutex = Mutex<MuseGlimmerAttentionKernelStatus>(MuseGlimmerAttentionKernelStatus())
        let registry: NativeKernelStatusRegistry

        init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) {
            self.registry = registry
        }
    }

    private static let globalTelemetry = TelemetryBox(registry: .shared)
    @TaskLocal private static var scopedTelemetry: TelemetryBox?

    package static func withTelemetryScope<T>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> T
    ) rethrows -> (result: T, status: MuseGlimmerAttentionKernelStatus) {
        let box = TelemetryBox(registry: registry)
        let result = try $scopedTelemetry.withValue(box) { try body() }
        return (result, box.mutex.withLock { $0 })
    }

    package static func currentStatus() -> MuseGlimmerAttentionKernelStatus {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { $0 }
    }

    package static func decode16to1(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        positions: MuseGlimmerGQAPositions,
        spec: MuseGlimmerGQAAttentionSpec
    ) -> MLXArray? {
        guard let plan = makePlan(
            queries: queries, keys: keys, values: values, positions: positions, spec: spec
        ) else {
            recordFallback()
            return nil
        }
        let result = dispatchSplitKV(
            queries: queries, keys: keys, values: values, positions: positions, plan: plan
        )
        recordSplitKVHit()
        return result
    }

    package static func attendWithCacheUpdate(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        cache: KVCache?,
        spec: MuseGlimmerGQAAttentionSpec,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        guard let cache else {
            recordFallback()
            recordFusedSDPAHit()
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: spec.scale, mask: mask
            )
        }
        if let swa = cache as? MuseGlimmerSWACache {
            return attendSWA(queries: queries, keys: keys, values: values, cache: swa, spec: spec, mask: mask)
        }
        if type(of: cache) == KVCacheSimple.self, let simple = cache as? KVCacheSimple {
            return attendSimple(queries: queries, keys: keys, values: values, cache: simple, spec: spec, mask: mask)
        }
        recordFallback()
        return MLXLMCommon.attentionWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: cache, scale: spec.scale, mask: mask
        )
    }
}

extension MuseGlimmerGQAAttentionKernel {
    private struct DispatchPlan {
        let batch, numHeads, numKVHeads, keyLen, headDim, splits, totalGroups, keyPosStride: Int
        let windowArg: Int32
        let scale: Float
    }

    private static func recordSplitKVHit() {
        let box = scopedTelemetry ?? globalTelemetry
        box.mutex.withLock { $0.splitKVHits += 1 }
        box.registry.recordKernelHit("mg_split_kv_16to1", category: "attention", uses64BitOffsets: true)
        box.registry.recordFusedSDPAHit()
    }

    private static func recordFusedSDPAHit() {
        (scopedTelemetry ?? globalTelemetry).registry.recordFusedSDPAHit()
    }

    private static func recordFallback() {
        (scopedTelemetry ?? globalTelemetry).mutex.withLock { $0.fallbackHits += 1 }
    }

    private static func isDecodeMask(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        switch mask {
        case .none, .causal: true
        case .array, .arrays: false
        }
    }

    private static func computeSplits(batch: Int, totalGroups: Int, keyLen: Int) -> Int {
        let baseTGs = max(1, batch * totalGroups)
        let ideal = max(1, (targetThreadgroups + baseTGs - 1) / baseTGs)
        let byTokens = max(1, (keyLen + minTokensPerSplit - 1) / minTokensPerSplit)
        let safeCap = min(maxSplits, max(1, Int(Int32.max) / max(1, batch)))
        return min(safeCap, max(1, min(ideal, byTokens)))
    }

    private static func hasValidRanksAndDTypes(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float
    ) -> Bool {
        Device.defaultDevice() == .gpu
            && scale.isFinite
            && queries.ndim == 4 && keys.ndim == 4 && values.ndim == 4
            && supportedDTypes.contains(queries.dtype)
            && keys.dtype == queries.dtype && values.dtype == queries.dtype
    }

    private static func hasValidGeometry(queries: MLXArray, keys: MLXArray, values: MLXArray) -> Bool {
        let (batch, numHeads, queryLen, headDim) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        let (numKVHeads, keyLen) = (keys.dim(1), keys.dim(2))
        let limit = Int(Int32.max)
        let dimsOK = queryLen == 1 && batch > 0 && batch <= limit && numKVHeads > 0
            && numHeads == numKVHeads * requiredGQARatio && numHeads <= limit
        return dimsOK && keyLen > 0 && keyLen <= limit && supportedHeadDims.contains(headDim)
            && keys.dim(0) == batch && keys.dim(3) == headDim && values.shape == keys.shape
    }

    private static func resolveWindowArg(_ windowSize: Int?) -> Int32? {
        guard let window = windowSize else { return -1 }
        guard window >= 0 else { return nil }
        return window > Int(Int32.max) ? -1 : Int32(window)
    }

    private static func validatePositions(_ positions: MuseGlimmerGQAPositions, batch: Int, keyLen: Int) -> Int? {
        let dtypesOK = positions.queryPositions.dtype == .int32
            && positions.keyPositions.dtype == .int32
            && positions.validKeyLengths.dtype == .int32
        guard dtypesOK else { return nil }
        let qPos = positions.queryPositions
        let qValid = (qPos.ndim == 1 && qPos.dim(0) == batch)
            || (qPos.ndim == 2 && qPos.dim(0) == batch && qPos.dim(1) == 1)
        let validOK = positions.validKeyLengths.ndim == 1 && positions.validKeyLengths.dim(0) == batch
        guard qValid, validOK else { return nil }
        let kPos = positions.keyPositions
        if kPos.ndim == 1 && kPos.dim(0) == keyLen { return 0 }
        if kPos.ndim == 2 && kPos.dim(0) == batch && kPos.dim(1) == keyLen { return keyLen }
        return nil
    }

    private static func makePlan(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        positions: MuseGlimmerGQAPositions, spec: MuseGlimmerGQAAttentionSpec
    ) -> DispatchPlan? {
        guard hasValidRanksAndDTypes(queries: queries, keys: keys, values: values, scale: spec.scale),
              hasValidGeometry(queries: queries, keys: keys, values: values),
              let windowArg = resolveWindowArg(spec.windowSize) else { return nil }
        let (batch, numHeads, headDim) = (queries.dim(0), queries.dim(1), queries.dim(3))
        let (numKVHeads, keyLen) = (keys.dim(1), keys.dim(2))
        guard let kpStride = validatePositions(positions, batch: batch, keyLen: keyLen) else { return nil }
        let totalGroups = numKVHeads * (requiredGQARatio / headsPerThreadgroup)
        let splitKeyCount = positions.splitKeyCount ?? keyLen
        guard splitKeyCount > 0, splitKeyCount <= Int(Int32.max) else { return nil }
        let splits = computeSplits(batch: batch, totalGroups: totalGroups, keyLen: splitKeyCount)
        guard batch <= Int(Int32.max) / max(1, splits) else { return nil }
        return DispatchPlan(
            batch: batch, numHeads: numHeads, numKVHeads: numKVHeads, keyLen: keyLen,
            headDim: headDim, splits: splits, totalGroups: totalGroups,
            keyPosStride: kpStride, windowArg: windowArg, scale: spec.scale
        )
    }

    private static func dispatchSplitKV(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        positions: MuseGlimmerGQAPositions, plan: DispatchPlan
    ) -> MLXArray {
        let qPos = positions.queryPositions.ndim == 2 ? positions.queryPositions.reshaped(plan.batch) : positions.queryPositions
        let shapes = MLXArray([
            Int32(plan.batch), Int32(plan.numHeads), Int32(plan.numKVHeads), Int32(plan.keyLen),
            Int32(plan.splits), Int32(plan.keyPosStride), plan.windowArg, Int32(positions.splitKeyCount ?? plan.keyLen),
        ])
        let params = MLXArray([plan.scale, 0, 0, 0, 0, 0, 0, 0])
        let tg = simdGroupsPerThreadgroup * 32
        let parts = splitKVPass1Kernel(
            [queries, keys, values, qPos, positions.keyPositions, positions.validKeyLengths, shapes, params],
            template: [
                ("T", queries.dtype), ("HEAD_DIM", plan.headDim),
                ("G_TG", headsPerThreadgroup), ("NSG", simdGroupsPerThreadgroup),
            ],
            grid: (tg, plan.totalGroups, plan.batch * plan.splits),
            threadGroup: (tg, 1, 1),
            outputShapes: [
                [plan.batch, plan.numHeads, plan.splits],
                [plan.batch, plan.numHeads, plan.splits],
                [plan.batch, plan.numHeads, plan.splits, plan.headDim],
            ],
            outputDTypes: [.float32, .float32, .float32]
        )
        return splitKVPass2Kernel(
            [parts[0], parts[1], parts[2], shapes],
            template: [("T", queries.dtype), ("HEAD_DIM", plan.headDim)],
            grid: (32, plan.numHeads, plan.batch),
            threadGroup: (32, 1, 1),
            outputShapes: [[plan.batch, plan.numHeads, 1, plan.headDim]],
            outputDTypes: [queries.dtype]
        )[0]
    }
}

extension MuseGlimmerGQAAttentionKernel {
    private static func attendSWA(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        cache: MuseGlimmerSWACache, spec: MuseGlimmerGQAAttentionSpec,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        if queries.dim(2) == 1 && keys.dim(2) == 1 && isDecodeMask(mask) {
            guard let view = cache.appendForDecode(keys: keys, values: values) else {
                recordFallback()
                recordFusedSDPAHit()
                return MLXFast.scaledDotProductAttention(
                    queries: queries, keys: keys, values: values, scale: spec.scale, mask: .none
                )
            }
            let effectiveWindow = spec.windowSize.map { min($0, cache.window) } ?? cache.window
            let effectiveSpec = MuseGlimmerGQAAttentionSpec(scale: spec.scale, windowSize: effectiveWindow)
            if let fast = decode16to1(
                queries: queries, keys: view.keys, values: view.values,
                positions: view.positions, spec: effectiveSpec
            ) {
                cache.recordFastDecodeHit()
                return fast
            }
            let (windowK, windowV) = cache.chronologicalWindowKV() ?? (keys, values)
            return decodeFallback(
                queries: queries, keys: windowK, values: windowV, spec: effectiveSpec, mask: mask
            )
        }
        recordFallback()
        let (cachedK, cachedV) = cache.update(keys: keys, values: values)
        recordFusedSDPAHit()
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: cachedK, values: cachedV, scale: spec.scale, mask: mask
        )
    }

    private static func attendSimple(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        cache: KVCacheSimple, spec: MuseGlimmerGQAAttentionSpec,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let (cachedK, cachedV) = cache.update(keys: keys, values: values)
        if queries.dim(2) == 1 && keys.dim(2) == 1 && isDecodeMask(mask) {
            let batch = queries.dim(0)
            let seqLen = cachedK.dim(2)
            let startPos = Int32(max(0, cache.offset - seqLen))
            let positions = MuseGlimmerGQAPositions(
                queryPositions: MLXArray(Array(repeating: Int32(max(0, cache.offset - 1)), count: batch)),
                keyPositions: MLXArray(startPos ..< (startPos + Int32(seqLen))),
                validKeyLengths: MLXArray(Array(repeating: Int32(seqLen), count: batch))
            )
            if let fast = decode16to1(
                queries: queries, keys: cachedK, values: cachedV, positions: positions, spec: spec
            ) {
                return fast
            }
            return decodeFallback(queries: queries, keys: cachedK, values: cachedV, spec: spec, mask: mask)
        }
        recordFallback()
        recordFusedSDPAHit()
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: cachedK, values: cachedV, scale: spec.scale, mask: mask
        )
    }

    private static func decodeFallback(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        spec: MuseGlimmerGQAAttentionSpec, mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        if spec.windowSize == 0 { return MLXArray.zeros(like: queries) }
        recordFusedSDPAHit()
        if let window = spec.windowSize, window > 0, keys.dim(2) > window {
            let start = keys.dim(2) - window
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys[0..., 0..., start..., 0...],
                values: values[0..., 0..., start..., 0...], scale: spec.scale, mask: mask
            )
        }
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values, scale: spec.scale, mask: mask
        )
    }
}

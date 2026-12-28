import BasaltCore
import MLX
import Synchronization

public struct LastKVSharedVKernelStatus: Sendable, Equatable {
    public var prevChunkBlendHits: Int
    public var scaleDeepValuesHits: Int
    public var splitSoftmaxCombineHits: Int
    public var fallbackHits: Int

    public var totalMetalHits: Int {
        prevChunkBlendHits + scaleDeepValuesHits + splitSoftmaxCombineHits
    }

    public init(
        prevChunkBlendHits: Int = 0,
        scaleDeepValuesHits: Int = 0,
        splitSoftmaxCombineHits: Int = 0,
        fallbackHits: Int = 0
    ) {
        self.prevChunkBlendHits = prevChunkBlendHits
        self.scaleDeepValuesHits = scaleDeepValuesHits
        self.splitSoftmaxCombineHits = splitSoftmaxCombineHits
        self.fallbackHits = fallbackHits
    }
}

public enum LastKVSharedVKernelTelemetry {
    private final class CounterBox: Sendable {
        let mutex = Synchronization::Mutex<LastKVSharedVKernelStatus>(LastKVSharedVKernelStatus())
        let registry: NativeKernelStatusRegistry
        init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) { self.registry = registry }
    }

    private static let globalBox = CounterBox(registry: .shared)
    @TaskLocal private static var scopedBox: CounterBox?

    public static func withScope<T>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> T
    ) rethrows -> (result: T, status: LastKVSharedVKernelStatus) {
        let local = CounterBox(registry: registry)
        let result = try $scopedBox.withValue(local) { try body() }
        return (result, local.mutex.withLock { $0 })
    }

    public static func withScope<T>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () async throws -> T
    ) async rethrows -> (result: T, status: LastKVSharedVKernelStatus) {
        let local = CounterBox(registry: registry)
        let result = try await $scopedBox.withValue(local) { try await body() }
        return (result, local.mutex.withLock { $0 })
    }

    public static func currentStatus() -> LastKVSharedVKernelStatus {
        (scopedBox ?? globalBox).mutex.withLock { $0 }
    }

    static func recordNativeHit(_ name: String, _ update: (inout LastKVSharedVKernelStatus) -> Void) {
        let box = scopedBox ?? globalBox
        box.mutex.withLock { update(&$0) }
        box.registry.recordKernelHit(name, category: "lastkv_shared_v", uses64BitOffsets: true)
    }

    static func recordFallback(_ name: String, reason: String) {
        let box = scopedBox ?? globalBox
        box.mutex.withLock { $0.fallbackHits += 1 }
        box.registry.recordKernelFallback(name, category: "lastkv_shared_v", reason: reason)
    }
}

public enum LastKVSharedVMetalKernel {
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    public static let prevChunkBlendKernelName = "lastkv_prev_chunk_blend"
    public static let scaleDeepValuesKernelName = "lastkv_scale_deep_values"
    public static let splitSoftmaxCombineKernelName = "lastkv_split_softmax_combine"
    private static let maxGridX = 65_536 * 256

    public static func prevChunkBlend(
        deepKeys: MLXArray,
        deepValues: MLXArray,
        localKeys: MLXArray,
        localValues: MLXArray,
        alphas: MLXArray,
        deepVScale: MLXArray
    ) -> (keys: MLXArray, values: MLXArray) {
        if deepKeys.size == 0, deepKeys.shape == deepValues.shape,
           deepKeys.shape == localKeys.shape, deepKeys.shape == localValues.shape {
            return (deepKeys, deepValues)
        }
        guard let plan = resolvePrevChunkBlendPlan(
            deepKeys: deepKeys, deepValues: deepValues, localKeys: localKeys,
            localValues: localValues, alphas: alphas, deepVScale: deepVScale
        ), let alphasF32 = plan.alphasF32 else {
            LastKVSharedVKernelTelemetry.recordFallback(prevChunkBlendKernelName, reason: fallbackReason())
            return referencePrevChunkBlend(
                deepKeys: deepKeys, deepValues: deepValues, localKeys: localKeys,
                localValues: localValues, alphas: alphas, deepVScale: deepVScale
            )
        }
        let outs = LastKVSharedVMetalMSL.prevChunkBlendKernel(
            [deepKeys, deepValues, localKeys, localValues, alphasF32, plan.scaleF32, plan.meta],
            template: [("T", plan.dtype)],
            grid: (plan.gridX, plan.heads, plan.batch),
            threadGroup: (plan.tgX, 1, 1),
            outputShapes: [plan.shape, plan.shape],
            outputDTypes: [plan.dtype, plan.dtype]
        )
        LastKVSharedVKernelTelemetry.recordNativeHit(prevChunkBlendKernelName) { $0.prevChunkBlendHits += 1 }
        return (outs[0], outs[1])
    }

    public static func scaleDeepValues(deepValues: MLXArray, deepVScale: MLXArray) -> MLXArray {
        if deepValues.size == 0 { return deepValues }
        guard let plan = resolveScaleDeepValuesPlan(deepValues: deepValues, deepVScale: deepVScale) else {
            LastKVSharedVKernelTelemetry.recordFallback(scaleDeepValuesKernelName, reason: fallbackReason())
            return referenceScaleDeepValues(deepValues: deepValues, deepVScale: deepVScale)
        }
        let out = LastKVSharedVMetalMSL.scaleDeepValuesKernel(
            [deepValues, plan.scaleF32, plan.meta],
            template: [("T", plan.dtype)],
            grid: (plan.gridX, plan.heads, plan.batch),
            threadGroup: (plan.tgX, 1, 1),
            outputShapes: [plan.shape],
            outputDTypes: [plan.dtype]
        )[0]
        LastKVSharedVKernelTelemetry.recordNativeHit(scaleDeepValuesKernelName) { $0.scaleDeepValuesHits += 1 }
        return out
    }

    public static func splitSoftmaxCombine(
        oldOut: MLXArray,
        oldLSE: MLXArray,
        recentOut: MLXArray,
        recentLSE: MLXArray,
        deepVScale: MLXArray
    ) -> MLXArray {
        if oldOut.size == 0, oldOut.shape == recentOut.shape { return oldOut }
        guard let plan = resolveSplitCombinePlan(
            oldOut: oldOut, oldLSE: oldLSE, recentOut: recentOut, recentLSE: recentLSE, deepVScale: deepVScale
        ) else {
            LastKVSharedVKernelTelemetry.recordFallback(splitSoftmaxCombineKernelName, reason: fallbackReason())
            return referenceSplitSoftmaxCombine(
                oldOut: oldOut, oldLSE: oldLSE, recentOut: recentOut, recentLSE: recentLSE, deepVScale: deepVScale
            )
        }
        let meta = MLXArray([
            UInt32(plan.batch), UInt32(plan.qHeads), UInt32(plan.qLen),
            UInt32(plan.headDim), UInt32(plan.groupSize), UInt32(plan.gridX), 0, 0,
        ])
        let out = LastKVSharedVMetalMSL.splitSoftmaxCombineKernel(
            [oldOut, plan.oldLSEF32, recentOut, plan.recentLSEF32, plan.scaleF32, meta],
            template: [("T", plan.dtype)],
            grid: (plan.gridX, plan.qLen, plan.bh),
            threadGroup: (plan.tgX, 1, 1),
            outputShapes: [plan.shape],
            outputDTypes: [plan.dtype]
        )[0]
        LastKVSharedVKernelTelemetry.recordNativeHit(splitSoftmaxCombineKernelName) { $0.splitSoftmaxCombineHits += 1 }
        return out
    }
}

extension LastKVSharedVMetalKernel {
    public static func referencePrevChunkBlend(
        deepKeys: MLXArray,
        deepValues: MLXArray,
        localKeys: MLXArray,
        localValues: MLXArray,
        alphas: MLXArray,
        deepVScale: MLXArray
    ) -> (keys: MLXArray, values: MLXArray) {
        guard deepKeys.size > 0 else { return (deepKeys, deepValues) }
        let aBroad = broadcastPerHead(alphas, targetShape: deepKeys.shape)
        let sBroad = broadcastPerHead(deepVScale, targetShape: deepValues.shape)
        let aClamped = clip(aBroad, min: Float(-80.0), max: Float(80.0))
        let aFinite = MLX.where(
            aBroad .<= Float(-80.0),
            MLXArray(Float(0)),
            MLX.where(aBroad .>= Float(80.0), MLXArray(Float(1)), sigmoid(aClamped))
        )
        let a = MLX.where(isNaN(aBroad), MLXArray(Float.nan), aFinite)
        let oneMinusA = Float(1.0) - a
        let blendedK = a * deepKeys.asType(.float32) + oneMinusA * localKeys.asType(.float32)
        let blendedV = a * (sBroad * deepValues.asType(.float32)) + oneMinusA * localValues.asType(.float32)
        return (narrowToDType(blendedK, dtype: deepKeys.dtype), narrowToDType(blendedV, dtype: deepValues.dtype))
    }

    public static func referenceScaleDeepValues(deepValues: MLXArray, deepVScale: MLXArray) -> MLXArray {
        guard deepValues.size > 0 else { return deepValues }
        let sBroad = broadcastPerHead(deepVScale, targetShape: deepValues.shape)
        return narrowToDType(sBroad * deepValues.asType(.float32), dtype: deepValues.dtype)
    }

    public static func referenceSplitSoftmaxCombine(
        oldOut: MLXArray,
        oldLSE: MLXArray,
        recentOut: MLXArray,
        recentLSE: MLXArray,
        deepVScale: MLXArray
    ) -> MLXArray {
        guard oldOut.size > 0 else { return oldOut }
        let l1 = normalizeLSE(oldLSE, targetRank: oldOut.ndim)
        let l2 = normalizeLSE(recentLSE, targetRank: oldOut.ndim)
        let sBroad = broadcastSplitScale(deepVScale, outShape: oldOut.shape)
        let weights = splitSoftmaxWeights(l1: l1, l2: l2)
        let term1 = MLX.where(weights.p1 .== Float(0), MLXArray(Float(0)), weights.p1 * (sBroad * oldOut.asType(.float32)))
        let term2 = MLX.where(weights.p2 .== Float(0), MLXArray(Float(0)), weights.p2 * recentOut.asType(.float32))
        let combined = MLX.where(isNaN(weights.p1), MLXArray(Float.nan), term1 + term2)
        return narrowToDType(combined, dtype: oldOut.dtype)
    }
}

private extension LastKVSharedVMetalKernel {
    struct SlicePlan {
        let batch, heads, length, headDim, gridX, tgX: Int
        let shape: [Int]
        let dtype: DType
        let alphasF32: MLXArray?
        let scaleF32: MLXArray

        var meta: MLXArray {
            MLXArray([UInt32(batch), UInt32(heads), UInt32(length), UInt32(headDim), UInt32(gridX), 0, 0, 0])
        }
    }

    struct SplitCombinePlan {
        let batch, qHeads, qLen, headDim, bh, groupSize, gridX, tgX: Int
        let shape: [Int]
        let dtype: DType
        let oldLSEF32, recentLSEF32, scaleF32: MLXArray
    }

    static func fallbackReason() -> String {
        Device.defaultDevice() == .gpu ? "ineligible_layout_or_dtype" : "cpu_device"
    }

    static func gridLayout(elements: Int) -> (gridX: Int, tgX: Int) {
        let tgX = min(256, max(1, elements))
        if elements >= maxGridX { return (maxGridX, 256) }
        return (((elements + tgX - 1) / tgX) * tgX, tgX)
    }

    static func valid4DShape(_ array: MLXArray) -> (b: Int, h: Int, t: Int, d: Int)? {
        guard array.ndim == 4, supportedDTypes.contains(array.dtype) else { return nil }
        let (b, h, t, d) = (array.dim(0), array.dim(1), array.dim(2), array.dim(3))
        let limit = Int(UInt32.max)
        guard b > 0, h > 0, t > 0, d > 0, b <= limit, h <= limit, t <= limit, d <= limit else { return nil }
        return (b, h, t, d)
    }

    static func extractKVHeadCount(_ array: MLXArray) -> Int? {
        let shape = array.shape
        let heads: Int
        switch shape.count {
        case 1: heads = shape[0]
        case 3 where shape[1] == 1 && shape[2] == 1: heads = shape[0]
        case 4 where shape[0] == 1 && shape[2] == 1 && shape[3] == 1: heads = shape[1]
        default: return nil
        }
        return heads > 0 ? heads : nil
    }

    static func flattenPerHead(_ array: MLXArray, heads: Int) -> MLXArray? {
        guard supportedDTypes.contains(array.dtype), extractKVHeadCount(array) == heads else { return nil }
        return array.reshaped(heads).asType(.float32)
    }

    static func flattenSplitScale(_ array: MLXArray, qHeads: Int) -> (scale: MLXArray, groupSize: Int)? {
        guard supportedDTypes.contains(array.dtype), qHeads > 0 else { return nil }
        let kvHeads = (array.shape.isEmpty && array.size == 1) ? 1 : (extractKVHeadCount(array) ?? 0)
        guard kvHeads > 0, qHeads.isMultiple(of: kvHeads) else { return nil }
        return (array.reshaped(kvHeads).asType(.float32), qHeads / kvHeads)
    }

    static func resolvePrevChunkBlendPlan(
        deepKeys: MLXArray,
        deepValues: MLXArray,
        localKeys: MLXArray,
        localValues: MLXArray,
        alphas: MLXArray,
        deepVScale: MLXArray
    ) -> SlicePlan? {
        guard Device.defaultDevice() == .gpu, let dims = valid4DShape(deepKeys),
              deepValues.shape == deepKeys.shape, localKeys.shape == deepKeys.shape, localValues.shape == deepKeys.shape,
              deepValues.dtype == deepKeys.dtype, localKeys.dtype == deepKeys.dtype, localValues.dtype == deepKeys.dtype
        else { return nil }
        let (td, tdOverflow) = dims.t.multipliedReportingOverflow(by: dims.d)
        guard !tdOverflow, td > 0,
              let aF32 = flattenPerHead(alphas, heads: dims.h),
              let sF32 = flattenPerHead(deepVScale, heads: dims.h)
        else { return nil }
        let layout = gridLayout(elements: td)
        return SlicePlan(
            batch: dims.b, heads: dims.h, length: dims.t, headDim: dims.d,
            gridX: layout.gridX, tgX: layout.tgX, shape: deepKeys.shape,
            dtype: deepKeys.dtype, alphasF32: aF32, scaleF32: sF32
        )
    }

    static func resolveScaleDeepValuesPlan(deepValues: MLXArray, deepVScale: MLXArray) -> SlicePlan? {
        guard Device.defaultDevice() == .gpu, let dims = valid4DShape(deepValues) else { return nil }
        let (td, tdOverflow) = dims.t.multipliedReportingOverflow(by: dims.d)
        guard !tdOverflow, td > 0, let sF32 = flattenPerHead(deepVScale, heads: dims.h) else { return nil }
        let layout = gridLayout(elements: td)
        return SlicePlan(
            batch: dims.b, heads: dims.h, length: dims.t, headDim: dims.d,
            gridX: layout.gridX, tgX: layout.tgX, shape: deepValues.shape,
            dtype: deepValues.dtype, alphasF32: nil, scaleF32: sF32
        )
    }

    static func validLSE(_ lse: MLXArray, b: Int, hq: Int, q: Int) -> Bool {
        supportedDTypes.contains(lse.dtype) && (lse.shape == [b, hq, q, 1] || lse.shape == [b, hq, q])
    }

    static func resolveSplitCombinePlan(
        oldOut: MLXArray,
        oldLSE: MLXArray,
        recentOut: MLXArray,
        recentLSE: MLXArray,
        deepVScale: MLXArray
    ) -> SplitCombinePlan? {
        guard Device.defaultDevice() == .gpu, let dims = valid4DShape(oldOut),
              recentOut.shape == oldOut.shape, recentOut.dtype == oldOut.dtype,
              validLSE(oldLSE, b: dims.b, hq: dims.h, q: dims.t),
              validLSE(recentLSE, b: dims.b, hq: dims.h, q: dims.t)
        else { return nil }
        let (bh, bhOverflow) = dims.b.multipliedReportingOverflow(by: dims.h)
        guard !bhOverflow, bh > 0, bh <= Int(UInt32.max),
              let scaleInfo = flattenSplitScale(deepVScale, qHeads: dims.h)
        else { return nil }
        let layout = gridLayout(elements: dims.d)
        return SplitCombinePlan(
            batch: dims.b, qHeads: dims.h, qLen: dims.t, headDim: dims.d,
            bh: bh, groupSize: scaleInfo.groupSize, gridX: layout.gridX, tgX: layout.tgX,
            shape: oldOut.shape, dtype: oldOut.dtype,
            oldLSEF32: oldLSE.asType(.float32).reshaped(bh, dims.t),
            recentLSEF32: recentLSE.asType(.float32).reshaped(bh, dims.t),
            scaleF32: scaleInfo.scale
        )
    }
}

private extension LastKVSharedVMetalKernel {
    static func narrowToDType(_ value: MLXArray, dtype: DType) -> MLXArray {
        guard dtype == .float16 else { return value.asType(dtype) }
        let clamped = clip(value, min: Float(-65504.0), max: Float(65504.0))
        return MLX.where(isNaN(value), value, clamped).asType(.float16)
    }

    static func broadcastPerHead(_ vector: MLXArray, targetShape: [Int]) -> MLXArray {
        let f = vector.asType(.float32)
        if targetShape.count == 4, extractKVHeadCount(f) == targetShape[1] { return f.reshaped(1, targetShape[1], 1, 1) }
        if targetShape.count == 3, extractKVHeadCount(f) == targetShape[0] { return f.reshaped(targetShape[0], 1, 1) }
        return f
    }

    static func broadcastSplitScale(_ deepVScale: MLXArray, outShape: [Int]) -> MLXArray {
        let f = deepVScale.asType(.float32)
        guard outShape.count == 4 || outShape.count == 3 else { return f }
        let hq = outShape.count == 4 ? outShape[1] : outShape[0]
        let kvHeads = (f.shape.isEmpty && f.size == 1) ? 1 : (extractKVHeadCount(f) ?? 0)
        guard kvHeads > 0, hq > 0, hq.isMultiple(of: kvHeads) else { return f }
        let flat = f.reshaped(kvHeads)
        let groupSize = hq / kvHeads
        let expanded = groupSize > 1 ? MLX.repeated(flat, count: groupSize, axis: 0) : flat
        return outShape.count == 4 ? expanded.reshaped(1, hq, 1, 1) : expanded.reshaped(hq, 1, 1)
    }

    static func normalizeLSE(_ lse: MLXArray, targetRank: Int) -> MLXArray {
        let f = lse.asType(.float32)
        return f.ndim == targetRank - 1 ? f.expandedDimensions(axis: -1) : f
    }

    static func splitSoftmaxWeights(l1: MLXArray, l2: MLXArray) -> (p1: MLXArray, p2: MLXArray) {
        let (f1, f2) = (isFinite(l1), isFinite(l2))
        let bothFinite = f1 .&& f2
        let (negInf1, negInf2) = (l1 .== MLXArray(-Float.infinity), l2 .== MLXArray(-Float.infinity))
        let (posInf1, posInf2) = (l1 .== MLXArray(Float.infinity), l2 .== MLXArray(Float.infinity))
        let invalid = isNaN(l1) .|| isNaN(l2) .|| (posInf1 .&& posInf2)
        let takeOne = (f1 .&& negInf2) .|| (posInf1 .&& (f2 .|| negInf2))
        let takeTwo = (f2 .&& negInf1) .|| (posInf2 .&& (f1 .|| negInf1))
        let safeL1 = MLX.where(bothFinite, l1, MLXArray(Float(0)))
        let safeL2 = MLX.where(bothFinite, l2, MLXArray(Float(0)))
        let m = maximum(safeL1, safeL2)
        let (d1, d2) = (safeL1 - m, safeL2 - m)
        let w1 = MLX.where(d1 .< Float(-88.0), MLXArray(Float(0)), exp(clip(d1, min: Float(-88.0), max: Float(0.0))))
        let w2 = MLX.where(d2 .< Float(-88.0), MLXArray(Float(0)), exp(clip(d2, min: Float(-88.0), max: Float(0.0))))
        let denom = w1 + w2
        let p1 = MLX.where(
            invalid, MLXArray(Float.nan),
            MLX.where(bothFinite, w1 / denom, MLX.where(takeOne, MLXArray(Float(1)), MLXArray(Float(0))))
        )
        let p2 = MLX.where(
            invalid, MLXArray(Float.nan),
            MLX.where(bothFinite, w2 / denom, MLX.where(takeTwo, MLXArray(Float(1)), MLXArray(Float(0))))
        )
        return (p1, p2)
    }
}

private enum LastKVSharedVMetalMSL {
    static let prevChunkBlendKernel = MLXFast.metalKernel(
        name: LastKVSharedVMetalKernel.prevChunkBlendKernelName,
        inputNames: ["deep_k", "deep_v", "local_k", "local_v", "alphas", "deep_v_scale", "meta"],
        outputNames: ["out_k", "out_v"],
        source: prevChunkBlendSource, header: header, ensureRowContiguous: true
    )

    static let scaleDeepValuesKernel = MLXFast.metalKernel(
        name: LastKVSharedVMetalKernel.scaleDeepValuesKernelName,
        inputNames: ["deep_v", "deep_v_scale", "meta"],
        outputNames: ["out_v"],
        source: scaleDeepValuesSource, header: header, ensureRowContiguous: true
    )

    static let splitSoftmaxCombineKernel = MLXFast.metalKernel(
        name: LastKVSharedVMetalKernel.splitSoftmaxCombineKernelName,
        inputNames: ["old_out", "old_lse", "recent_out", "recent_lse", "deep_v_scale", "meta"],
        outputNames: ["out"],
        source: splitSoftmaxCombineSource, header: header, ensureRowContiguous: true
    )

    static let header = """
        #include <metal_stdlib>
        #include <metal_math>
        using namespace metal;
        template <typename P> inline float lkv_load_f32(P ptr, ulong idx) { return float(ptr[idx]); }
        template <typename P> inline uint lkv_load_u32(P ptr, ulong idx) { return uint(ptr[idx]); }
        inline bool lkv_is_nan(float x) {
            const uint bits = as_type<uint>(x);
            return ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
        }
        inline bool lkv_is_finite(float x) { return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u; }
        inline bool lkv_is_neg_inf(float x) { return as_type<uint>(x) == 0xFF800000u; }
        template <typename T> inline T lkv_narrow(float v) { return static_cast<T>(v); }
        template <> inline half lkv_narrow<half>(float v) {
            return lkv_is_nan(v) ? static_cast<half>(v) : static_cast<half>(metal::clamp(v, -65504.0f, 65504.0f));
        }
        inline float lkv_sigmoid(float x) {
            if (lkv_is_nan(x)) { return NAN; }
            if (x >= 80.0f) { return 1.0f; }
            if (x <= -80.0f) { return 0.0f; }
            return metal::precise::divide(1.0f, 1.0f + metal::precise::exp(metal::clamp(-x, -80.0f, 80.0f)));
        }
        inline void lkv_split_weights(float lse1, float lse2, thread float& p1, thread float& p2) {
            if (lkv_is_nan(lse1) || lkv_is_nan(lse2)) { p1 = NAN; p2 = NAN; return; }
            const bool f1 = lkv_is_finite(lse1);
            const bool f2 = lkv_is_finite(lse2);
            if (f1 && f2) {
                const float m = metal::max(lse1, lse2);
                const float d1 = lse1 - m;
                const float d2 = lse2 - m;
                const float w1 = (d1 < -88.0f) ? 0.0f : metal::precise::exp(d1);
                const float w2 = (d2 < -88.0f) ? 0.0f : metal::precise::exp(d2);
                const float denom = w1 + w2;
                p1 = metal::precise::divide(w1, denom);
                p2 = metal::precise::divide(w2, denom);
            } else if (lkv_is_neg_inf(lse1) && lkv_is_neg_inf(lse2)) {
                p1 = 0.0f; p2 = 0.0f;
            } else if (lkv_is_neg_inf(lse2)) {
                p1 = 1.0f; p2 = 0.0f;
            } else if (lkv_is_neg_inf(lse1)) {
                p1 = 0.0f; p2 = 1.0f;
            } else if (f1) {
                p1 = 0.0f; p2 = 1.0f;
            } else if (f2) {
                p1 = 1.0f; p2 = 0.0f;
            } else {
                p1 = NAN; p2 = NAN;
            }
        }
        """

    static let prevChunkBlendSource = """
        const ulong b = ulong(thread_position_in_grid.z);
        const ulong h = ulong(thread_position_in_grid.y);
        const ulong b_len = ulong(lkv_load_u32(meta, 0ul));
        const ulong h_len = ulong(lkv_load_u32(meta, 1ul));
        const ulong t_len = ulong(lkv_load_u32(meta, 2ul));
        const ulong d_len = ulong(lkv_load_u32(meta, 3ul));
        const ulong stride = ulong(lkv_load_u32(meta, 4ul));
        if (b >= b_len || h >= h_len) { return; }
        const ulong td = t_len * d_len;
        const ulong slice_base = (b * h_len + h) * td;
        const float a = lkv_sigmoid(lkv_load_f32(alphas, h));
        const float one_minus_a = 1.0f - a;
        const float s = lkv_load_f32(deep_v_scale, h);
        for (ulong elem = ulong(thread_position_in_grid.x); elem < td; elem += stride) {
            const ulong idx = slice_base + elem;
            const float dk = lkv_load_f32(deep_k, idx);
            const float lk = lkv_load_f32(local_k, idx);
            const float dv = lkv_load_f32(deep_v, idx);
            const float lv = lkv_load_f32(local_v, idx);
            out_k[idx] = lkv_narrow<T>(fma(a, dk, one_minus_a * lk));
            out_v[idx] = lkv_narrow<T>(fma(a, s * dv, one_minus_a * lv));
        }
        """

    static let scaleDeepValuesSource = """
        const ulong b = ulong(thread_position_in_grid.z);
        const ulong h = ulong(thread_position_in_grid.y);
        const ulong b_len = ulong(lkv_load_u32(meta, 0ul));
        const ulong h_len = ulong(lkv_load_u32(meta, 1ul));
        const ulong t_len = ulong(lkv_load_u32(meta, 2ul));
        const ulong d_len = ulong(lkv_load_u32(meta, 3ul));
        const ulong stride = ulong(lkv_load_u32(meta, 4ul));
        if (b >= b_len || h >= h_len) { return; }
        const ulong td = t_len * d_len;
        const ulong slice_base = (b * h_len + h) * td;
        const float s = lkv_load_f32(deep_v_scale, h);
        for (ulong elem = ulong(thread_position_in_grid.x); elem < td; elem += stride) {
            const ulong idx = slice_base + elem;
            out_v[idx] = lkv_narrow<T>(s * lkv_load_f32(deep_v, idx));
        }
        """

    static let splitSoftmaxCombineSource = """
        const ulong b_len = ulong(lkv_load_u32(meta, 0ul));
        const ulong hq_len = ulong(lkv_load_u32(meta, 1ul));
        const ulong q_len = ulong(lkv_load_u32(meta, 2ul));
        const ulong d_len = ulong(lkv_load_u32(meta, 3ul));
        const ulong group_size = ulong(lkv_load_u32(meta, 4ul));
        const ulong stride = ulong(lkv_load_u32(meta, 5ul));
        const ulong bh = ulong(thread_position_in_grid.z);
        const ulong q_idx = ulong(thread_position_in_grid.y);
        if (bh >= b_len * hq_len || q_idx >= q_len) { return; }
        const ulong hkv = (bh % hq_len) / group_size;
        const ulong lse_idx = bh * q_len + q_idx;
        const ulong row_base = lse_idx * d_len;
        const float lse1 = lkv_load_f32(old_lse, lse_idx);
        const float lse2 = lkv_load_f32(recent_lse, lse_idx);
        const float s = lkv_load_f32(deep_v_scale, hkv);
        float p1 = 0.0f;
        float p2 = 0.0f;
        lkv_split_weights(lse1, lse2, p1, p2);
        const bool is_invalid = lkv_is_nan(p1);
        for (ulong d = ulong(thread_position_in_grid.x); d < d_len; d += stride) {
            const ulong idx = row_base + d;
            if (is_invalid) { out[idx] = lkv_narrow<T>(NAN); continue; }
            float acc = 0.0f;
            if (p1 != 0.0f) { acc = fma(p1, s * lkv_load_f32(old_out, idx), acc); }
            if (p2 != 0.0f) { acc = fma(p2, lkv_load_f32(recent_out, idx), acc); }
            out[idx] = lkv_narrow<T>(acc);
        }
        """
}

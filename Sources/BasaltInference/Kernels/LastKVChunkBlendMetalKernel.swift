import BasaltCore
import MLX
import Synchronization

public struct LastKVChunkBlendKernelStats: Sendable, Equatable {
    public let blendHits: Int
    public let blendFallbacks: Int
    public let qkNormHits: Int
    public let qkNormFallbacks: Int

    public var totalHits: Int { blendHits + qkNormHits }
    public var totalFallbacks: Int { blendFallbacks + qkNormFallbacks }

    public init(
        blendHits: Int = 0,
        blendFallbacks: Int = 0,
        qkNormHits: Int = 0,
        qkNormFallbacks: Int = 0
    ) {
        self.blendHits = blendHits
        self.blendFallbacks = blendFallbacks
        self.qkNormHits = qkNormHits
        self.qkNormFallbacks = qkNormFallbacks
    }
}

public enum LastKVChunkBlendMetalKernel {
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    public static let maxFusedHeadDim = 256
    public static let blendKernelName = "lastkv_chunk_blend_kv"
    public static let qkNormKernelName = "lastkv_post_rope_qk_rmsnorm"
    private static let telemetryCategory = "lastkv_chunk_blend"
    private static let maxGridX = 65_536 * 256

    private final class AtomicCounters: Sendable {
        let blendHits = Synchronization::Atomic<Int>(0)
        let blendFallbacks = Synchronization::Atomic<Int>(0)
        let qkNormHits = Synchronization::Atomic<Int>(0)
        let qkNormFallbacks = Synchronization::Atomic<Int>(0)
        let registry: NativeKernelStatusRegistry

        init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) {
            self.registry = registry
        }

        func snapshot() -> LastKVChunkBlendKernelStats {
            LastKVChunkBlendKernelStats(
                blendHits: blendHits.load(ordering: .relaxed),
                blendFallbacks: blendFallbacks.load(ordering: .relaxed),
                qkNormHits: qkNormHits.load(ordering: .relaxed),
                qkNormFallbacks: qkNormFallbacks.load(ordering: .relaxed)
            )
        }

        func reset() {
            blendHits.store(0, ordering: .relaxed)
            blendFallbacks.store(0, ordering: .relaxed)
            qkNormHits.store(0, ordering: .relaxed)
            qkNormFallbacks.store(0, ordering: .relaxed)
        }
    }

    private static let globalCounters = AtomicCounters(registry: .shared)
    @TaskLocal private static var scopedCounters: AtomicCounters?

    public static func telemetrySnapshot() -> LastKVChunkBlendKernelStats {
        (scopedCounters ?? globalCounters).snapshot()
    }

    public static func resetTelemetry() {
        (scopedCounters ?? globalCounters).reset()
    }

    public static func withTelemetryScope<T>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> T
    ) rethrows -> (result: T, stats: LastKVChunkBlendKernelStats) {
        let local = AtomicCounters(registry: registry)
        let result = try $scopedCounters.withValue(local) { try body() }
        return (result, local.snapshot())
    }

    public static func withTelemetryScope<T>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () async throws -> T
    ) async rethrows -> (result: T, stats: LastKVChunkBlendKernelStats) {
        let local = AtomicCounters(registry: registry)
        let result = try await $scopedCounters.withValue(local) { try await body() }
        return (result, local.snapshot())
    }

    public static func blendPreviousChunkKV(
        deepK: MLXArray,
        deepV: MLXArray,
        prevK: MLXArray,
        prevV: MLXArray,
        alpha: MLXArray,
        deepVScale: MLXArray
    ) -> (keys: MLXArray, values: MLXArray) {
        if isEmptyValidBlend(
            deepK: deepK, deepV: deepV, prevK: prevK, prevV: prevV, alpha: alpha, deepVScale: deepVScale
        ) {
            return (keys: deepK, values: deepV)
        }
        guard let plan = resolveBlendPlan(
            deepK: deepK, deepV: deepV, prevK: prevK, prevV: prevV, alpha: alpha, deepVScale: deepVScale
        ) else {
            recordBlendFallback()
            return referenceBlendPreviousChunkKV(
                deepK: deepK, deepV: deepV, prevK: prevK, prevV: prevV, alpha: alpha, deepVScale: deepVScale
            )
        }
        let outputs = LastKVChunkBlendMetalMSL.blendKernel(
            [deepK, deepV, prevK, prevV, plan.alphaVec, plan.scaleVec, plan.meta],
            template: [("T", plan.dtype)],
            grid: (plan.gridX, plan.heads, plan.batch),
            threadGroup: (plan.tgX, 1, 1),
            outputShapes: [plan.shape, plan.shape],
            outputDTypes: [plan.dtype, plan.dtype]
        )
        recordBlendHit()
        return (keys: outputs[0], values: outputs[1])
    }

    public static func fusedPostRoPEQKNorm(
        x: MLXArray,
        weight: MLXArray,
        eps: Float = 1e-5
    ) -> MLXArray {
        if isEmptyValidQKNorm(x: x, weight: weight, eps: eps) {
            return x
        }
        guard let plan = resolveQKNormPlan(x: x, weight: weight, eps: eps) else {
            recordQKNormFallback()
            return referencePostRoPEQKNorm(x: x, weight: weight, eps: eps)
        }
        let output = LastKVChunkBlendMetalMSL.postRoPEQKNormKernel(
            [x, weight, plan.params, plan.meta],
            template: [("T", plan.dtype)],
            grid: (plan.tgX, plan.length, plan.bh),
            threadGroup: (plan.tgX, 1, 1),
            outputShapes: [plan.shape],
            outputDTypes: [plan.dtype]
        )[0]
        recordQKNormHit()
        return output
    }
}

extension LastKVChunkBlendMetalKernel {
    public static func referenceBlendPreviousChunkKV(
        deepK: MLXArray,
        deepV: MLXArray,
        prevK: MLXArray,
        prevV: MLXArray,
        alpha: MLXArray,
        deepVScale: MLXArray
    ) -> (keys: MLXArray, values: MLXArray) {
        guard deepK.size > 0 else { return (keys: deepK, values: deepV) }
        let aBroad = broadcastPerHead(alpha, targetShape: deepK.shape)
        let sBroad = broadcastPerHead(deepVScale, targetShape: deepV.shape)
        let aClamped = clip(aBroad, min: Float(-80.0), max: Float(80.0))
        let aFinite = MLX.where(
            aBroad .<= MLXArray(Float(-80.0)),
            MLXArray(Float(0)),
            MLX.where(aBroad .>= MLXArray(Float(80.0)), MLXArray(Float(1)), sigmoid(aClamped))
        )
        let a = MLX.where(isNaN(aBroad), MLXArray(Float.nan), aFinite)
        let oneMinusA = Float(1.0) - a
        let blendedK = a * deepK.asType(.float32) + oneMinusA * prevK.asType(.float32)
        let blendedV = a * (sBroad * deepV.asType(.float32)) + oneMinusA * prevV.asType(.float32)
        return (
            keys: narrowToDType(blendedK, dtype: deepK.dtype),
            values: narrowToDType(blendedV, dtype: deepV.dtype)
        )
    }

    public static func referencePostRoPEQKNorm(
        x: MLXArray,
        weight: MLXArray,
        eps: Float = 1e-5
    ) -> MLXArray {
        guard x.size > 0 else { return x }
        let xf = x.asType(.float32)
        let denom = mean(xf * xf, axis: -1, keepDims: true) + eps
        let positive = denom .> MLXArray(Float(0))
        let safeDenom = MLX.where(positive, denom, MLXArray(Float(1)))
        let invRms = MLX.where(
            isNaN(denom),
            MLXArray(Float.nan),
            MLX.where(positive, rsqrt(safeDenom), MLXArray(Float(0)))
        )
        let normed = xf * invRms * weight.asType(.float32)
        return narrowToDType(normed, dtype: x.dtype)
    }
}

private extension LastKVChunkBlendMetalKernel {
    struct BlendPlan {
        let batch, heads, length, headDim, gridX, tgX: Int
        let shape: [Int]
        let dtype: DType
        let alphaVec: MLXArray
        let scaleVec: MLXArray

        var meta: MLXArray {
            MLXArray([UInt32(batch), UInt32(heads), UInt32(length), UInt32(headDim), UInt32(gridX), 0, 0, 0])
        }
    }

    struct QKNormPlan {
        let batch, heads, length, headDim, bh, nsg, tgX: Int
        let shape: [Int]
        let dtype: DType
        let eps: Float

        var params: MLXArray {
            MLXArray([eps, 0, 0, 0, 0, 0, 0, 0])
        }

        var meta: MLXArray {
            MLXArray([UInt32(batch), UInt32(heads), UInt32(length), UInt32(headDim), UInt32(nsg), 0, 0, 0])
        }
    }

    static func recordBlendHit() {
        let box = scopedCounters ?? globalCounters
        _ = box.blendHits.wrappingAdd(1, ordering: .relaxed)
        box.registry.recordKernelHit(blendKernelName, category: telemetryCategory, uses64BitOffsets: true)
    }

    static func recordBlendFallback() {
        let box = scopedCounters ?? globalCounters
        _ = box.blendFallbacks.wrappingAdd(1, ordering: .relaxed)
        box.registry.recordKernelFallback(blendKernelName, category: telemetryCategory, reason: fallbackReason())
    }

    static func recordQKNormHit() {
        let box = scopedCounters ?? globalCounters
        _ = box.qkNormHits.wrappingAdd(1, ordering: .relaxed)
        box.registry.recordKernelHit(qkNormKernelName, category: telemetryCategory, uses64BitOffsets: true)
    }

    static func recordQKNormFallback() {
        let box = scopedCounters ?? globalCounters
        _ = box.qkNormFallbacks.wrappingAdd(1, ordering: .relaxed)
        box.registry.recordKernelFallback(qkNormKernelName, category: telemetryCategory, reason: fallbackReason())
    }

    static func fallbackReason() -> String {
        Device.defaultDevice() == .gpu ? "ineligible_layout_or_dtype" : "cpu_device"
    }

    static func resolveBlendPlan(
        deepK: MLXArray,
        deepV: MLXArray,
        prevK: MLXArray,
        prevV: MLXArray,
        alpha: MLXArray,
        deepVScale: MLXArray
    ) -> BlendPlan? {
        guard Device.defaultDevice() == .gpu,
              let dims = valid4DShape(deepK),
              matchingKVInputs(deepK: deepK, deepV: deepV, prevK: prevK, prevV: prevV),
              let alphaVec = flattenPerHead(alpha, heads: dims.h),
              let scaleVec = flattenPerHead(deepVScale, heads: dims.h)
        else { return nil }
        let (td, tdOverflow) = dims.t.multipliedReportingOverflow(by: dims.d)
        let (bh, bhOverflow) = dims.b.multipliedReportingOverflow(by: dims.h)
        let (_, totalOverflow) = bh.multipliedReportingOverflow(by: td)
        guard !tdOverflow, !bhOverflow, !totalOverflow, td > 0, bh > 0 else { return nil }
        let layout = gridLayout(elements: td)
        return BlendPlan(
            batch: dims.b, heads: dims.h, length: dims.t, headDim: dims.d,
            gridX: layout.gridX, tgX: layout.tgX, shape: deepK.shape,
            dtype: deepK.dtype, alphaVec: alphaVec, scaleVec: scaleVec
        )
    }

    static func resolveQKNormPlan(x: MLXArray, weight: MLXArray, eps: Float) -> QKNormPlan? {
        guard Device.defaultDevice() == .gpu,
              let dims = valid4DShape(x),
              dims.d <= maxFusedHeadDim,
              weight.ndim == 1, weight.dim(0) == dims.d,
              supportedDTypes.contains(weight.dtype),
              eps.isFinite, eps >= 0
        else { return nil }
        let (bh, bhOverflow) = dims.b.multipliedReportingOverflow(by: dims.h)
        let (bht, bhtOverflow) = bh.multipliedReportingOverflow(by: dims.t)
        let (_, totalOverflow) = bht.multipliedReportingOverflow(by: dims.d)
        guard !bhOverflow, !bhtOverflow, !totalOverflow, bh > 0, bh <= Int(UInt32.max) else { return nil }
        let nsg = (dims.d + 31) / 32
        return QKNormPlan(
            batch: dims.b, heads: dims.h, length: dims.t, headDim: dims.d,
            bh: bh, nsg: nsg, tgX: nsg * 32, shape: x.shape, dtype: x.dtype, eps: eps
        )
    }
}

private extension LastKVChunkBlendMetalKernel {
    static func gridLayout(elements: Int) -> (gridX: Int, tgX: Int) {
        let tgX = min(256, max(1, elements))
        if elements >= maxGridX { return (maxGridX, 256) }
        return (((elements + tgX - 1) / tgX) * tgX, tgX)
    }

    static func valid4DShape(_ array: MLXArray) -> (b: Int, h: Int, t: Int, d: Int)? {
        guard array.ndim == 4, supportedDTypes.contains(array.dtype) else { return nil }
        let dims = (array.dim(0), array.dim(1), array.dim(2), array.dim(3))
        let limit = Int(UInt32.max)
        let positive = dims.0 > 0 && dims.1 > 0 && dims.2 > 0 && dims.3 > 0
        let bounded = dims.0 <= limit && dims.1 <= limit && dims.2 <= limit && dims.3 <= limit
        return (positive && bounded) ? dims : nil
    }

    static func extractKVHeadCount(_ array: MLXArray) -> Int? {
        let shape = array.shape
        switch shape.count {
        case 1 where shape[0] > 0: return shape[0]
        case 3 where shape[0] > 0 && shape[1] == 1 && shape[2] == 1: return shape[0]
        case 4 where shape[0] == 1 && shape[1] > 0 && shape[2] == 1 && shape[3] == 1: return shape[1]
        default: return nil
        }
    }

    static func flattenPerHead(_ array: MLXArray, heads: Int) -> MLXArray? {
        guard supportedDTypes.contains(array.dtype), extractKVHeadCount(array) == heads else { return nil }
        return array.reshaped(heads)
    }

    static func matchingKVInputs(
        deepK: MLXArray,
        deepV: MLXArray,
        prevK: MLXArray,
        prevV: MLXArray
    ) -> Bool {
        let sameShape = deepV.shape == deepK.shape && prevK.shape == deepK.shape && prevV.shape == deepK.shape
        let sameDType = deepV.dtype == deepK.dtype && prevK.dtype == deepK.dtype && prevV.dtype == deepK.dtype
        return sameShape && sameDType
    }

    static func isEmptyValidBlend(
        deepK: MLXArray,
        deepV: MLXArray,
        prevK: MLXArray,
        prevV: MLXArray,
        alpha: MLXArray,
        deepVScale: MLXArray
    ) -> Bool {
        guard deepK.size == 0, deepK.ndim == 4, supportedDTypes.contains(deepK.dtype),
              matchingKVInputs(deepK: deepK, deepV: deepV, prevK: prevK, prevV: prevV)
        else { return false }
        let heads = deepK.dim(1)
        return flattenPerHead(alpha, heads: heads) != nil && flattenPerHead(deepVScale, heads: heads) != nil
    }

    static func isEmptyValidQKNorm(x: MLXArray, weight: MLXArray, eps: Float) -> Bool {
        guard x.size == 0, x.ndim == 4, supportedDTypes.contains(x.dtype),
              weight.ndim == 1, weight.dim(0) == x.dim(3), supportedDTypes.contains(weight.dtype)
        else { return false }
        return eps.isFinite && eps >= 0
    }

    static func narrowToDType(_ value: MLXArray, dtype: DType) -> MLXArray {
        guard dtype == .float16 else { return value.asType(dtype) }
        let clamped = clip(value, min: Float(-65504.0), max: Float(65504.0))
        return MLX.where(isNaN(value), value, clamped).asType(.float16)
    }

    static func broadcastPerHead(_ vector: MLXArray, targetShape: [Int]) -> MLXArray {
        let f = vector.asType(.float32)
        if targetShape.count == 4, extractKVHeadCount(f) == targetShape[1] {
            return f.reshaped(1, targetShape[1], 1, 1)
        }
        if targetShape.count == 3, extractKVHeadCount(f) == targetShape[0] {
            return f.reshaped(targetShape[0], 1, 1)
        }
        return f
    }
}

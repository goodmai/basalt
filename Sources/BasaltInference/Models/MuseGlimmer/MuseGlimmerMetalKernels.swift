import BasaltCore
import Foundation
import MLX
import MLXNN
import Synchronization

package struct MuseGlimmerQKNormRoPEConfig: Sendable, Equatable {
    package let eps: Float
    package let qkScaleFactor: Float
    package let ropeBase: Float

    package init(eps: Float, qkScaleFactor: Float, ropeBase: Float) {
        self.eps = eps
        self.qkScaleFactor = qkScaleFactor
        self.ropeBase = ropeBase
    }
}

package struct MuseGlimmerKernelStatus: Sendable, Equatable {
    package var centeredNormHits: Int = 0
    package var residualPostNormHits: Int = 0
    package var residualPostPreNormHits: Int = 0
    package var qkNormRoPEHits: Int = 0
    package var gatedOutputHits: Int = 0
    package var softcapHits: Int = 0
    package var bitplaneArgMaxHits: Int = 0
    package var q4KMatrixRowsHits: Int = 0
    package var fallbackHits: Int = 0

    package var totalMetalHits: Int {
        centeredNormHits
            + residualPostNormHits
            + residualPostPreNormHits
            + qkNormRoPEHits
            + gatedOutputHits
            + softcapHits
            + bitplaneArgMaxHits
            + q4KMatrixRowsHits
    }

    package init() {}
}

package enum MuseGlimmerKernelTelemetry {
    private final class CounterBox: Sendable {
        let mutex = Synchronization::Mutex<MuseGlimmerKernelStatus>(MuseGlimmerKernelStatus())
        let registry: NativeKernelStatusRegistry

        init(registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry()) {
            self.registry = registry
        }
    }

    private static let globalBox = CounterBox(registry: .shared)
    @TaskLocal private static var scopedBox: CounterBox?

    package static func withScope<T>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () throws -> T
    ) rethrows -> (result: T, status: MuseGlimmerKernelStatus) {
        let local = CounterBox(registry: registry)
        let result = try $scopedBox.withValue(local) { try body() }
        return (result, local.mutex.withLock { $0 })
    }

    package static func withScope<T>(
        registry: NativeKernelStatusRegistry = NativeKernelStatusRegistry(),
        _ body: () async throws -> T
    ) async rethrows -> (result: T, status: MuseGlimmerKernelStatus) {
        let local = CounterBox(registry: registry)
        let result = try await $scopedBox.withValue(local) { try await body() }
        return (result, local.mutex.withLock { $0 })
    }

    package static func currentStatus() -> MuseGlimmerKernelStatus {
        (scopedBox ?? globalBox).mutex.withLock { $0 }
    }

    static func record(_ update: (inout MuseGlimmerKernelStatus) -> Void) {
        (scopedBox ?? globalBox).mutex.withLock { update(&$0) }
    }

    static func recordNativeHit(_ name: String, _ update: (inout MuseGlimmerKernelStatus) -> Void) {
        let box = scopedBox ?? globalBox
        box.mutex.withLock { update(&$0) }
        box.registry.recordKernelHit(name, category: "muse_glimmer", uses64BitOffsets: true)
    }

    static func recordCompiledDecodeLayerHit() {
        (scopedBox ?? globalBox).registry.recordKernelHit(
            "mg_compiled_decode_layer", category: "muse_glimmer", uses64BitOffsets: true
        )
    }
}

package enum MuseGlimmerMetalKernels {
    package static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    package static func centeredRMSNorm(
        _ x: MLXArray,
        weight: MLXArray,
        eps: Float
    ) -> MLXArray {
        guard let shape = normRowsAndCols(x, weight: weight, eps: eps) else {
            MuseGlimmerKernelTelemetry.record { $0.fallbackHits += 1 }
            return referenceCenteredRMSNorm(x, weight: weight, eps: eps)
        }
        let params = MLXArray([eps])
        let dims = MLXArray([UInt32(shape.rows), UInt32(shape.cols)])
        let out = centeredNormKernel(
            [x.reshaped(shape.rows, shape.cols), weight, params, dims],
            template: [("T", x.dtype)],
            grid: (256, shape.rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[shape.rows, shape.cols]],
            outputDTypes: [x.dtype]
        )[0]
        MuseGlimmerKernelTelemetry.recordNativeHit("mg_centered_rms_norm") { $0.centeredNormHits += 1 }
        return out.reshaped(x.shape)
    }

    package static func residualAddPostNorm(
        _ residual: MLXArray,
        sublayerOutput: MLXArray,
        postWeight: MLXArray,
        postEps: Float
    ) -> MLXArray {
        guard residual.shape == sublayerOutput.shape,
              residual.dtype == sublayerOutput.dtype,
              let shape = normRowsAndCols(sublayerOutput, weight: postWeight, eps: postEps)
        else {
            MuseGlimmerKernelTelemetry.record { $0.fallbackHits += 1 }
            return referenceResidualAddPostNorm(
                residual, sublayerOutput: sublayerOutput, postWeight: postWeight, postEps: postEps
            )
        }
        let params = MLXArray([postEps])
        let dims = MLXArray([UInt32(shape.rows), UInt32(shape.cols)])
        let out = residualPostNormKernel(
            [
                residual.reshaped(shape.rows, shape.cols),
                sublayerOutput.reshaped(shape.rows, shape.cols),
                postWeight,
                params,
                dims,
            ],
            template: [("T", residual.dtype)],
            grid: (256, shape.rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[shape.rows, shape.cols]],
            outputDTypes: [residual.dtype]
        )[0]
        MuseGlimmerKernelTelemetry.recordNativeHit("mg_residual_add_post_norm") { $0.residualPostNormHits += 1 }
        return out.reshaped(residual.shape)
    }

    package static func residualAddPostAndPreNorm(
        _ residual: MLXArray,
        sublayerOutput: MLXArray,
        postWeight: MLXArray,
        postEps: Float,
        preWeight: MLXArray,
        preEps: Float
    ) -> (added: MLXArray, normed: MLXArray) {
        guard residual.shape == sublayerOutput.shape,
              residual.dtype == sublayerOutput.dtype,
              let shape = normRowsAndCols(sublayerOutput, weight: postWeight, eps: postEps),
              validWeightAndEps(preWeight, cols: shape.cols, eps: preEps)
        else {
            MuseGlimmerKernelTelemetry.record { $0.fallbackHits += 1 }
            return referenceResidualAddPostAndPreNorm(
                residual,
                sublayerOutput: sublayerOutput,
                postWeight: postWeight,
                postEps: postEps,
                preWeight: preWeight,
                preEps: preEps
            )
        }
        let params = MLXArray([postEps, preEps])
        let dims = MLXArray([UInt32(shape.rows), UInt32(shape.cols)])
        let out = residualPostPreNormKernel(
            [
                residual.reshaped(shape.rows, shape.cols),
                sublayerOutput.reshaped(shape.rows, shape.cols),
                postWeight,
                preWeight,
                params,
                dims,
            ],
            template: [("T", residual.dtype)],
            grid: (256, shape.rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[shape.rows, shape.cols], [shape.rows, shape.cols]],
            outputDTypes: [residual.dtype, residual.dtype]
        )
        MuseGlimmerKernelTelemetry.recordNativeHit("mg_residual_add_post_pre_norm") { $0.residualPostPreNormHits += 1 }
        return (out[0].reshaped(residual.shape), out[1].reshaped(residual.shape))
    }
}

extension MuseGlimmerMetalKernels {
    package static func qkNormScaleAndRoPE(
        queries: MLXArray,
        keys: MLXArray,
        positions: MLXArray,
        config: MuseGlimmerQKNormRoPEConfig
    ) -> (queries: MLXArray, keys: MLXArray) {
        guard let meta = resolveQKLayout(queries: queries, keys: keys, positions: positions, config: config) else {
            MuseGlimmerKernelTelemetry.record { $0.fallbackHits += 1 }
            return referenceQKNormScaleAndRoPE(queries: queries, keys: keys, positions: positions, config: config)
        }
        let useRope = config.ropeBase > 0 && meta.d >= 2
        let lnBase: Float = useRope ? Float(Foundation.log(Double(config.ropeBase))) : 0.0
        let params = MLXArray([config.eps, config.qkScaleFactor, lnBase])
        let dims = MLXArray([
            UInt32(meta.b), UInt32(meta.t), UInt32(meta.hq),
            UInt32(meta.hkv), UInt32(meta.d), UInt32(meta.posMode),
        ])
        let out = qkNormRoPEKernel(
            [queries, keys, meta.posFlat, params, dims],
            template: [("T", queries.dtype), ("USE_ROPE", useRope)],
            grid: (32, meta.b * meta.t, meta.hq + meta.hkv),
            threadGroup: (32, 1, 1),
            outputShapes: [[meta.b, meta.hq, meta.t, meta.d], [meta.b, meta.hkv, meta.t, meta.d]],
            outputDTypes: [queries.dtype, keys.dtype]
        )
        MuseGlimmerKernelTelemetry.recordNativeHit("mg_qk_norm_scale_rope") { $0.qkNormRoPEHits += 1 }
        return (out[0], out[1])
    }

    package static func gatedOutput(_ attended: MLXArray, gate: MLXArray) -> MLXArray {
        guard let meta = resolveGatedLayout(attended: attended, gate: gate) else {
            MuseGlimmerKernelTelemetry.record { $0.fallbackHits += 1 }
            return referenceGatedOutput(attended, gate: gate)
        }
        let hd = meta.h * meta.d
        let tgX = min(256, max(1, hd))
        let gridX = ((hd + tgX - 1) / tgX) * tgX
        let dims = MLXArray([UInt32(meta.b), UInt32(meta.t), UInt32(meta.h), UInt32(meta.d)])
        let out = gatedOutputKernel(
            [attended, gate, dims],
            template: [("T", attended.dtype), ("IS_4D", meta.is4D)],
            grid: (gridX, meta.b * meta.t, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[meta.b, meta.t, hd]],
            outputDTypes: [attended.dtype]
        )[0]
        MuseGlimmerKernelTelemetry.recordNativeHit("mg_gated_output") { $0.gatedOutputHits += 1 }
        return out
    }

    package static func scaleAndSoftcapLogits(
        _ logits: MLXArray,
        multiplier: Float,
        softcap: Float
    ) -> MLXArray {
        guard Device.defaultDevice() == .gpu,
              logits.ndim >= 1, logits.size > 0,
              supportedDTypes.contains(logits.dtype),
              multiplier.isFinite, softcap.isFinite
        else {
            MuseGlimmerKernelTelemetry.record { $0.fallbackHits += 1 }
            return referenceScaleAndSoftcap(logits, multiplier: multiplier, softcap: softcap)
        }
        let cols = logits.dim(-1)
        let rows = logits.size / cols
        guard rows > 0, cols > 0, rows <= Int(UInt32.max), cols <= Int(UInt32.max) else {
            MuseGlimmerKernelTelemetry.record { $0.fallbackHits += 1 }
            return referenceScaleAndSoftcap(logits, multiplier: multiplier, softcap: softcap)
        }
        let tgX = min(256, max(1, cols))
        let gridX = ((cols + tgX - 1) / tgX) * tgX
        let params = MLXArray([multiplier, softcap])
        let dims = MLXArray([UInt32(rows), UInt32(cols)])
        let out = softcapKernel(
            [logits.reshaped(rows, cols), params, dims],
            template: [("T", logits.dtype), ("HAS_SOFTCAP", softcap > 0)],
            grid: (gridX, rows, 1),
            threadGroup: (tgX, 1, 1),
            outputShapes: [[rows, cols]],
            outputDTypes: [logits.dtype]
        )[0]
        MuseGlimmerKernelTelemetry.recordNativeHit("mg_scale_softcap_logits") { $0.softcapHits += 1 }
        return out.reshaped(logits.shape)
    }

    package static func greedyBitplaneArgMax(
        hidden: MLXArray,
        head: Linear,
        multiplier: Float,
        softcap: Float
    ) -> MLXArray? {
        guard let meta = resolveBitplaneMeta(hidden: hidden, head: head, multiplier: multiplier, softcap: softcap) else {
            MuseGlimmerKernelTelemetry.record { $0.fallbackHits += 1 }
            return nil
        }
        let numGroups = min(128, max(1, (meta.v + 7) / 8))
        let params = MLXArray([multiplier, softcap])
        let dims = MLXArray([UInt32(meta.b), UInt32(meta.v), UInt32(meta.d), UInt32(numGroups)])
        let stage = bitplaneStage1Kernel(
            [hidden.reshaped(meta.b, meta.d), head.weight, params, dims],
            template: [("T", hidden.dtype), ("HAS_SOFTCAP", softcap > 0)],
            grid: (numGroups * 256, meta.b, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[meta.b, numGroups], [meta.b, numGroups]],
            outputDTypes: [.uint32, .uint32]
        )
        let winner: MLXArray
        if numGroups == 1 {
            winner = stage[1]
        } else {
            let finishDims = MLXArray([UInt32(meta.b), UInt32(numGroups)])
            winner = bitplaneFinishKernel(
                [stage[0], stage[1], finishDims],
                template: [],
                grid: (32, meta.b, 1),
                threadGroup: (32, 1, 1),
                outputShapes: [[meta.b, 1]],
                outputDTypes: [.uint32]
            )[0]
        }
        MuseGlimmerKernelTelemetry.recordNativeHit("mg_bitplane_argmax") { $0.bitplaneArgMaxHits += 1 }
        return winner
    }
}

private extension MuseGlimmerMetalKernels {
    struct QKLayoutMeta {
        let b, t, hq, hkv, d, posMode: Int
        let posFlat: MLXArray
    }

    struct GatedLayoutMeta {
        let b, t, h, d: Int
        let is4D: Bool
    }

    struct BitplaneMeta {
        let b, v, d: Int
    }

    static func validWeightAndEps(_ weight: MLXArray, cols: Int, eps: Float) -> Bool {
        weight.ndim == 1
            && weight.dim(0) == cols
            && supportedDTypes.contains(weight.dtype)
            && eps.isFinite
            && eps >= 0
    }

    static func normRowsAndCols(_ x: MLXArray, weight: MLXArray, eps: Float) -> (rows: Int, cols: Int)? {
        guard Device.defaultDevice() == .gpu, x.ndim >= 1, x.size > 0, supportedDTypes.contains(x.dtype) else {
            return nil
        }
        let cols = x.dim(-1)
        let rows = cols > 0 ? x.size / cols : 0
        guard rows > 0, cols > 0, rows <= Int(UInt32.max), cols <= Int(UInt32.max),
              validWeightAndEps(weight, cols: cols, eps: eps)
        else { return nil }
        return (rows, cols)
    }

    static func resolvePositionMode(_ positions: MLXArray, batch b: Int, length t: Int) -> (mode: Int, flat: MLXArray)? {
        guard positions.dtype.isInteger, positions.size > 0 else { return nil }
        let p32 = positions.dtype == .int32 ? positions : positions.asType(.int32)
        switch p32.shape {
        case [], [1]: return (0, p32.reshaped(1))
        case [b]: return (1, p32.reshaped(b))
        case [t], [1, t]: return (3, p32.reshaped(t))
        case [b, t]: return (2, p32.reshaped(b * t))
        default: return nil
        }
    }

    static func resolveQKLayout(
        queries: MLXArray,
        keys: MLXArray,
        positions: MLXArray,
        config: MuseGlimmerQKNormRoPEConfig
    ) -> QKLayoutMeta? {
        guard Device.defaultDevice() == .gpu, queries.ndim == 4, keys.ndim == 4 else { return nil }
        let (b, t, hq, d) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        let hkv = keys.dim(2)
        guard b > 0, t > 0, hq > 0, hkv > 0, d > 0,
              keys.dim(0) == b, keys.dim(1) == t, keys.dim(3) == d,
              queries.dtype == keys.dtype, supportedDTypes.contains(queries.dtype)
        else { return nil }
        guard config.eps.isFinite, config.eps >= 0,
              config.qkScaleFactor.isFinite,
              config.ropeBase.isFinite, config.ropeBase >= 0,
              let pos = resolvePositionMode(positions, batch: b, length: t)
        else { return nil }
        return QKLayoutMeta(b: b, t: t, hq: hq, hkv: hkv, d: d, posMode: pos.mode, posFlat: pos.flat)
    }

    static func resolveGatedLayout(attended: MLXArray, gate: MLXArray) -> GatedLayoutMeta? {
        guard Device.defaultDevice() == .gpu, gate.ndim == 3, gate.size > 0,
              attended.dtype == gate.dtype, supportedDTypes.contains(attended.dtype)
        else { return nil }
        let (b, t, hd) = (gate.dim(0), gate.dim(1), gate.dim(2))
        guard b > 0, t > 0, hd > 0 else { return nil }
        if attended.ndim == 3 && attended.shape == [b, t, hd] {
            return GatedLayoutMeta(b: b, t: t, h: 1, d: hd, is4D: false)
        }
        if attended.ndim == 4,
           attended.dim(0) == b, attended.dim(2) == t,
           attended.dim(1) > 0, attended.dim(3) > 0,
           attended.dim(1) * attended.dim(3) == hd {
            return GatedLayoutMeta(b: b, t: t, h: attended.dim(1), d: attended.dim(3), is4D: true)
        }
        return nil
    }

    static func resolveBitplaneMeta(
        hidden: MLXArray,
        head: Linear,
        multiplier: Float,
        softcap: Float
    ) -> BitplaneMeta? {
        guard Device.defaultDevice() == .gpu,
              type(of: head) == Linear.self,
              head.bias == nil,
              hidden.ndim == 3, hidden.dim(0) > 0, hidden.dim(1) == 1, hidden.dim(2) > 0
        else { return nil }
        let (b, d) = (hidden.dim(0), hidden.dim(2))
        guard head.weight.ndim == 2,
              head.weight.dim(0) > 0, head.weight.dim(0) <= Int(Int32.max),
              head.weight.dim(1) == d,
              hidden.dtype == head.weight.dtype,
              supportedDTypes.contains(hidden.dtype),
              multiplier.isFinite, softcap.isFinite
        else { return nil }
        return BitplaneMeta(b: b, v: head.weight.dim(0), d: d)
    }
}

private extension MuseGlimmerMetalKernels {
    static func narrowToDType(_ value: MLXArray, dtype: DType) -> MLXArray {
        if dtype == .float16 {
            return clip(value, min: Float(-65504.0), max: Float(65504.0)).asType(.float16)
        }
        return value.asType(dtype)
    }

    static func referenceCenteredRMSNorm(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        guard x.size > 0 else { return x }
        let f = x.asType(.float32)
        let denom = mean(f * f, axis: -1, keepDims: true) + eps
        let inv = MLX.where(denom .> 0, rsqrt(denom), MLXArray(Float(0)))
        return narrowToDType(f * inv * (1.0 + weight.asType(.float32)), dtype: x.dtype)
    }

    static func referenceResidualAddPostNorm(
        _ residual: MLXArray,
        sublayerOutput: MLXArray,
        postWeight: MLXArray,
        postEps: Float
    ) -> MLXArray {
        let post = referenceCenteredRMSNorm(sublayerOutput, weight: postWeight, eps: postEps)
        return narrowToDType(residual.asType(.float32) + post.asType(.float32), dtype: residual.dtype)
    }

    static func referenceResidualAddPostAndPreNorm(
        _ residual: MLXArray,
        sublayerOutput: MLXArray,
        postWeight: MLXArray,
        postEps: Float,
        preWeight: MLXArray,
        preEps: Float
    ) -> (added: MLXArray, normed: MLXArray) {
        let added = referenceResidualAddPostNorm(
            residual, sublayerOutput: sublayerOutput, postWeight: postWeight, postEps: postEps
        )
        let normed = referenceCenteredRMSNorm(added, weight: preWeight, eps: preEps)
        return (added, normed)
    }

    static func referenceScalelessRMSNormF32(_ x: MLXArray, eps: Float, scale: Float) -> MLXArray {
        let f = x.asType(.float32)
        let denom = mean(f * f, axis: -1, keepDims: true) + eps
        let inv = MLX.where(denom .> 0, rsqrt(denom), MLXArray(Float(0)))
        return f * (inv * scale)
    }

    static func expandedClampedPositions(_ positions: MLXArray, batch b: Int, length t: Int) -> MLXArray {
        let seq = MLXArray(0 ..< t).asType(.int32).reshaped(1, t)
        let p32 = positions.asType(.int32)
        let raw: MLXArray
        switch p32.shape {
        case [b, t], [1, t]: raw = p32
        case [], [1]: raw = p32.reshaped(1, 1) + seq
        case [b]: raw = p32.reshaped(b, 1) + seq
        case [t]: raw = p32.reshaped(1, t)
        default: raw = p32.reshaped(1, 1) + seq
        }
        return maximum(raw, MLXArray(Int32(0))).asType(.float32)
    }

    static func applySplitHalfRoPEF32(
        _ x: MLXArray,
        cosVals: MLXArray,
        sinVals: MLXArray,
        halfD: Int,
        outputDType: DType
    ) -> MLXArray {
        let d = x.dim(-1)
        let rotD = halfD * 2
        let x1 = x[.ellipsis, 0 ..< halfD]
        let x2 = x[.ellipsis, halfD ..< rotD]
        let rx1 = x1 * cosVals - x2 * sinVals
        let rx2 = x1 * sinVals + x2 * cosVals
        var parts = [rx1, rx2]
        if rotD < d {
            parts.append(x[.ellipsis, rotD ..< d])
        }
        return narrowToDType(concatenated(parts, axis: -1), dtype: outputDType)
    }

    static func referenceQKNormScaleAndRoPE(
        queries: MLXArray,
        keys: MLXArray,
        positions: MLXArray,
        config: MuseGlimmerQKNormRoPEConfig
    ) -> (queries: MLXArray, keys: MLXArray) {
        let qF32 = referenceScalelessRMSNormF32(queries, eps: config.eps, scale: config.qkScaleFactor)
            .transposed(0, 2, 1, 3)
        let kF32 = referenceScalelessRMSNormF32(keys, eps: config.eps, scale: 1.0)
            .transposed(0, 2, 1, 3)
        let d = queries.dim(3)
        let halfD = d / 2
        guard config.ropeBase > 0, config.ropeBase.isFinite, halfD > 0 else {
            return (narrowToDType(qF32, dtype: queries.dtype), narrowToDType(kF32, dtype: keys.dtype))
        }
        let pos = expandedClampedPositions(positions, batch: queries.dim(0), length: queries.dim(1))
        let lnBase = Float(Foundation.log(Double(config.ropeBase)))
        let exponent = clip(
            MLXArray(0 ..< halfD).asType(.float32) * (-lnBase / Float(halfD)),
            min: Float(-80.0),
            max: Float(80.0)
        )
        let angles = pos.expandedDimensions(axes: [1, 3]) * exp(exponent).reshaped(1, 1, 1, halfD)
        let cosVals = cos(angles)
        let sinVals = sin(angles)
        return (
            applySplitHalfRoPEF32(qF32, cosVals: cosVals, sinVals: sinVals, halfD: halfD, outputDType: queries.dtype),
            applySplitHalfRoPEF32(kF32, cosVals: cosVals, sinVals: sinVals, halfD: halfD, outputDType: keys.dtype)
        )
    }

    static func referenceGatedOutput(_ attended: MLXArray, gate: MLXArray) -> MLXArray {
        let merged: MLXArray
        if attended.ndim == 4 {
            merged = attended.transposed(0, 2, 1, 3).reshaped(attended.dim(0), attended.dim(2), -1)
        } else {
            merged = attended
        }
        let clampedGate = clip(gate.asType(.float32), min: Float(-80.0), max: Float(80.0))
        return narrowToDType(merged.asType(.float32) * sigmoid(clampedGate), dtype: merged.dtype)
    }

    static func referenceScaleAndSoftcap(_ logits: MLXArray, multiplier: Float, softcap: Float) -> MLXArray {
        guard logits.size > 0 else { return logits }
        let scaled = logits.asType(.float32) * multiplier
        let out: MLXArray
        if softcap > 0 {
            out = tanh(clip(scaled / softcap, min: Float(-20.0), max: Float(20.0))) * softcap
        } else {
            out = scaled
        }
        return narrowToDType(out, dtype: logits.dtype)
    }
}

import BasaltCore
import Foundation
import MLX
import Testing
@testable import BasaltInference

private enum LastKVSharedVTestData {
    static func deterministicTensor(_ shape: [Int], dtype: DType, seed: Int = 1, scale: Float = 0.35) -> MLXArray {
        let count = shape.reduce(1, *)
        let values = (0 ..< count).map { idx -> Float in
            let mixed = ((idx &* 37 &+ seed &* 131) % 97) - 48
            return Float(mixed) * scale / 48.0
        }
        return MLXArray(values, shape).asType(dtype)
    }

    static func nonMonotonicScales(count: Int, dtype: DType = .float32) -> MLXArray {
        let base: [Float] = [0.38, 1.47, 0.72, 1.84, 0.21, 1.19, -0.63, 1.62]
        let values = (0 ..< count).map { idx in base[idx % base.count] + Float(idx / base.count) * 0.13 }
        return MLXArray(values, [count]).asType(dtype)
    }

    static func mixedSignAlphas(count: Int, dtype: DType = .float32) -> MLXArray {
        let base: [Float] = [-4.25, 2.75, 0.0, -1.35, 3.60, -0.45, 5.10, -2.90]
        let values = (0 ..< count).map { idx in base[idx % base.count] }
        return MLXArray(values, [count]).asType(dtype)
    }

    static func blendTolerance(for dtype: DType) -> Float {
        switch dtype {
        case .float32: 1e-5
        case .float16: 2e-3
        case .bfloat16: 5e-3
        default: 5e-3
        }
    }

    static func attentionTolerance(for dtype: DType) -> Float {
        switch dtype {
        case .float32: 1e-4
        case .float16: 5e-3
        case .bfloat16: 5e-3
        default: 5e-3
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        abs(lhs.asType(.float32) - rhs.asType(.float32)).max().item(Float.self)
    }

    static func allFinite(_ array: MLXArray) -> Bool {
        array.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
    }

    static func repeatKVHeads(_ tensor: MLXArray, qHeads: Int) -> MLXArray {
        let kvHeads = tensor.dim(1)
        let groupSize = qHeads / kvHeads
        return groupSize > 1 ? MLX.repeated(tensor, count: groupSize, axis: 1) : tensor
    }

    static func causalSuffixMask(qLen: Int, prefixLen: Int) -> MLXArray {
        let rows = MLXArray(Int32(prefixLen) ..< Int32(prefixLen + qLen)).reshaped(1, 1, qLen, 1)
        let cols = MLXArray(Int32(0) ..< Int32(prefixLen + qLen)).reshaped(1, 1, 1, prefixLen + qLen)
        return MLX.where(rows .>= cols, MLXArray(Float(0)), MLXArray(-Float.infinity))
    }

    static func eagerPartialAttention(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        scale: Float,
        mask: MLXArray? = nil,
        outputDType: DType
    ) -> (out: MLXArray, lse: MLXArray) {
        let qHeads = queries.dim(1)
        let qF32 = queries.asType(.float32)
        let kRep = repeatKVHeads(keys.asType(.float32), qHeads: qHeads)
        let vRep = repeatKVHeads(values.asType(.float32), qHeads: qHeads)
        var scores = matmul(qF32 * scale, kRep.swappedAxes(-1, -2))
        if let mask { scores = scores + mask }
        let lse = MLX.logSumExp(scores, axis: -1, keepDims: true)
        let probs = MLX.softmax(scores, axis: -1)
        let out = matmul(probs, vRep).asType(outputDType)
        return (out, lse)
    }

    static func eagerConcatenatedAttention(
        queries: MLXArray,
        oldKeys: MLXArray,
        oldValues: MLXArray,
        recentKeys: MLXArray,
        recentValues: MLXArray,
        deepVScale: MLXArray
    ) -> MLXArray {
        let scale = 1.0 / Float(queries.dim(3)).squareRoot()
        let hkv = oldValues.dim(1)
        let scaledOldV = oldValues.asType(.float32) * deepVScale.asType(.float32).reshaped(1, hkv, 1, 1)
        let fullK = concatenated([oldKeys.asType(.float32), recentKeys.asType(.float32)], axis: 2)
        let fullV = concatenated([scaledOldV, recentValues.asType(.float32)], axis: 2)
        return eagerPartialAttention(
            queries: queries, keys: fullK, values: fullV, scale: scale, outputDType: .float32
        ).out
    }
}

@Suite("LastKV Shared-V previous-chunk blend and value scaling Metal kernels (#1788)", .serialized)
struct LastKVPrevChunkBlendKernelTests {
    @Test("prevChunkBlend matches stock MLX across dtypes, mixed alphas, non-monotonic scales, odd T/D and small head counts")
    func prevChunkBlendParityMatrix() {
        let dtypes: [DType] = [.float32, .float16, .bfloat16]
        let shapes: [(b: Int, h: Int, t: Int, d: Int)] = [
            (1, 1, 1, 1),
            (1, 3, 7, 17),
            (2, 7, 33, 65),
            (2, 8, 65, 128),
            (1, 8, 129, 33),
        ]

        for dtype in dtypes {
            let tol = LastKVSharedVTestData.blendTolerance(for: dtype)
            for s in shapes {
                let deepK = LastKVSharedVTestData.deterministicTensor([s.b, s.h, s.t, s.d], dtype: dtype, seed: 3 + s.t, scale: 0.9)
                let deepV = LastKVSharedVTestData.deterministicTensor([s.b, s.h, s.t, s.d], dtype: dtype, seed: 7 + s.d, scale: 0.9)
                let localK = LastKVSharedVTestData.deterministicTensor([s.b, s.h, s.t, s.d], dtype: dtype, seed: 11 + s.h, scale: 0.9)
                let localV = LastKVSharedVTestData.deterministicTensor([s.b, s.h, s.t, s.d], dtype: dtype, seed: 19 + s.b, scale: 0.9)
                let alphas = LastKVSharedVTestData.mixedSignAlphas(count: s.h, dtype: dtype)
                let scales = LastKVSharedVTestData.nonMonotonicScales(count: s.h, dtype: dtype)

                let got = LastKVSharedVMetalKernel.prevChunkBlend(
                    deepKeys: deepK, deepValues: deepV,
                    localKeys: localK, localValues: localV,
                    alphas: alphas, deepVScale: scales
                )
                let ref = LastKVSharedVMetalKernel.referencePrevChunkBlend(
                    deepKeys: deepK, deepValues: deepV,
                    localKeys: localK, localValues: localV,
                    alphas: alphas, deepVScale: scales
                )
                #expect(got.keys.shape == deepK.shape && got.keys.dtype == dtype)
                #expect(got.values.shape == deepV.shape && got.values.dtype == dtype)
                #expect(LastKVSharedVTestData.maxAbsDiff(got.keys, ref.keys) <= tol)
                #expect(LastKVSharedVTestData.maxAbsDiff(got.values, ref.values) <= tol)
            }
        }
    }

    @Test("prevChunkBlend handles FP32 parameter vectors on BF16/FP16 KV, non-contiguous slices, empty chunks and FP16 extremes")
    func prevChunkBlendEdgeCasesAndExtremes() {
        let baseK = LastKVSharedVTestData.deterministicTensor([2, 8, 20, 64], dtype: .bfloat16, seed: 5, scale: 0.8)
        let baseV = LastKVSharedVTestData.deterministicTensor([2, 8, 20, 64], dtype: .bfloat16, seed: 9, scale: 0.8)
        let slicedDeepK = baseK[0..., 0..., 2 ..< 15, 0...]
        let slicedDeepV = baseV[0..., 0..., 2 ..< 15, 0...]
        let slicedLocalK = baseK[0..., 0..., 5 ..< 18, 0...]
        let slicedLocalV = baseV[0..., 0..., 5 ..< 18, 0...]
        let fp32Alphas = MLXArray([-120.0, -4.0, 0.0, 4.0, 120.0, -80.0, 80.0, 0.75] as [Float]).reshaped(1, 8, 1, 1)
        let fp32Scales = LastKVSharedVTestData.nonMonotonicScales(count: 8, dtype: .float32).reshaped(1, 8, 1, 1)

        let gotSliced = LastKVSharedVMetalKernel.prevChunkBlend(
            deepKeys: slicedDeepK, deepValues: slicedDeepV,
            localKeys: slicedLocalK, localValues: slicedLocalV,
            alphas: fp32Alphas, deepVScale: fp32Scales
        )
        let refSliced = LastKVSharedVMetalKernel.referencePrevChunkBlend(
            deepKeys: slicedDeepK, deepValues: slicedDeepV,
            localKeys: slicedLocalK, localValues: slicedLocalV,
            alphas: fp32Alphas, deepVScale: fp32Scales
        )
        #expect(LastKVSharedVTestData.maxAbsDiff(gotSliced.keys, refSliced.keys) <= 5e-3)
        #expect(LastKVSharedVTestData.maxAbsDiff(gotSliced.values, refSliced.values) <= 5e-3)

        let extreme = MLXArray([Float](repeating: 65504.0, count: 2 * 4 * 5 * 8), [2, 4, 5, 8]).asType(.float16)
        let negExtreme = MLXArray([Float](repeating: -65504.0, count: 2 * 4 * 5 * 8), [2, 4, 5, 8]).asType(.float16)
        let extAlphas = MLXArray([Float(100.0), Float(-100.0), Float(0.0), Float(2.0)])
        let extScales = MLXArray([Float(2.5), Float(-2.5), Float(0.0), Float(1.5)])
        let extOut = LastKVSharedVMetalKernel.prevChunkBlend(
            deepKeys: extreme, deepValues: extreme,
            localKeys: negExtreme, localValues: negExtreme,
            alphas: extAlphas, deepVScale: extScales
        )
        #expect(LastKVSharedVTestData.allFinite(extOut.keys))
        #expect(LastKVSharedVTestData.allFinite(extOut.values))

        let empty = MLXArray.zeros([1, 8, 0, 64], dtype: .float16)
        let emptyOut = LastKVSharedVMetalKernel.prevChunkBlend(
            deepKeys: empty, deepValues: empty, localKeys: empty, localValues: empty,
            alphas: LastKVSharedVTestData.mixedSignAlphas(count: 8),
            deepVScale: LastKVSharedVTestData.nonMonotonicScales(count: 8)
        )
        #expect(emptyOut.keys.shape == [1, 8, 0, 64] && emptyOut.values.shape == [1, 8, 0, 64])
    }

    @Test("scaleDeepValues matches stock MLX across dtypes, odd dimensions, negative/zero scales and FP16 overflow")
    func scaleDeepValuesParityAndExtremes() {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let tol = LastKVSharedVTestData.blendTolerance(for: dtype)
            for (h, t, d) in [(1, 1, 1), (3, 7, 17), (7, 33, 65), (8, 65, 128)] {
                let deepV = LastKVSharedVTestData.deterministicTensor([2, h, t, d], dtype: dtype, seed: h + t + d, scale: 1.2)
                let scales = LastKVSharedVTestData.nonMonotonicScales(count: h, dtype: .float32)
                let got = LastKVSharedVMetalKernel.scaleDeepValues(deepValues: deepV, deepVScale: scales)
                let ref = LastKVSharedVMetalKernel.referenceScaleDeepValues(deepValues: deepV, deepVScale: scales)
                #expect(got.shape == deepV.shape && got.dtype == dtype)
                #expect(LastKVSharedVTestData.maxAbsDiff(got, ref) <= tol)
            }
        }

        let extreme = MLXArray([Float](repeating: 65504.0, count: 1 * 3 * 5 * 7), [1, 3, 5, 7]).asType(.float16)
        let scales = MLXArray([Float(3.0), Float(0.0), Float(-3.0)])
        let clamped = LastKVSharedVMetalKernel.scaleDeepValues(deepValues: extreme, deepVScale: scales)
        #expect(LastKVSharedVTestData.allFinite(clamped))
        let refClamped = LastKVSharedVMetalKernel.referenceScaleDeepValues(deepValues: extreme, deepVScale: scales)
        #expect(LastKVSharedVTestData.maxAbsDiff(clamped, refClamped) == 0.0)
    }
}

@Suite("LastKV Shared-V split-softmax LSE combine Metal kernel (#1788)", .serialized)
struct LastKVSplitSoftmaxCombineKernelTests {
    @Test("splitSoftmaxCombine equals concatenated-KV eager attention across GQA/MHA, dtypes, odd lengths and 3D/4D LSE")
    func splitSoftmaxCombineMatchesConcatenatedEagerAttention() {
        let configs: [(b: Int, hq: Int, hkv: Int, q: Int, tOld: Int, tRec: Int, d: Int)] = [
            (1, 4, 4, 1, 7, 5, 32),
            (2, 8, 2, 7, 17, 13, 64),
            (1, 32, 8, 3, 33, 19, 128),
            (2, 6, 3, 5, 11, 9, 33),
        ]

        for dtype in [DType.float32, .float16, .bfloat16] {
            let tol = LastKVSharedVTestData.attentionTolerance(for: dtype)
            for cfg in configs {
                let scale = 1.0 / Float(cfg.d).squareRoot()
                let queries = LastKVSharedVTestData.deterministicTensor([cfg.b, cfg.hq, cfg.q, cfg.d], dtype: dtype, seed: 2 + cfg.q, scale: 0.35)
                let oldK = LastKVSharedVTestData.deterministicTensor([cfg.b, cfg.hkv, cfg.tOld, cfg.d], dtype: dtype, seed: 5 + cfg.tOld, scale: 0.35)
                let oldV = LastKVSharedVTestData.deterministicTensor([cfg.b, cfg.hkv, cfg.tOld, cfg.d], dtype: dtype, seed: 8 + cfg.tOld, scale: 0.35)
                let recK = LastKVSharedVTestData.deterministicTensor([cfg.b, cfg.hkv, cfg.tRec, cfg.d], dtype: dtype, seed: 13 + cfg.tRec, scale: 0.35)
                let recV = LastKVSharedVTestData.deterministicTensor([cfg.b, cfg.hkv, cfg.tRec, cfg.d], dtype: dtype, seed: 21 + cfg.tRec, scale: 0.35)
                let deepVScale = LastKVSharedVTestData.nonMonotonicScales(count: cfg.hkv, dtype: .float32)

                let oldPartial = LastKVSharedVTestData.eagerPartialAttention(
                    queries: queries, keys: oldK, values: oldV, scale: scale, outputDType: dtype
                )
                let recPartial = LastKVSharedVTestData.eagerPartialAttention(
                    queries: queries, keys: recK, values: recV, scale: scale, outputDType: dtype
                )
                let combined4D = LastKVSharedVMetalKernel.splitSoftmaxCombine(
                    oldOut: oldPartial.out, oldLSE: oldPartial.lse,
                    recentOut: recPartial.out, recentLSE: recPartial.lse,
                    deepVScale: deepVScale
                )
                let combined3D = LastKVSharedVMetalKernel.splitSoftmaxCombine(
                    oldOut: oldPartial.out, oldLSE: oldPartial.lse.reshaped(cfg.b, cfg.hq, cfg.q),
                    recentOut: recPartial.out, recentLSE: recPartial.lse.reshaped(cfg.b, cfg.hq, cfg.q),
                    deepVScale: deepVScale
                )
                let expected = LastKVSharedVTestData.eagerConcatenatedAttention(
                    queries: queries, oldKeys: oldK, oldValues: oldV,
                    recentKeys: recK, recentValues: recV, deepVScale: deepVScale
                )

                #expect(combined4D.shape == queries.shape && combined4D.dtype == dtype)
                #expect(LastKVSharedVTestData.maxAbsDiff(combined4D, expected) <= tol)
                #expect(LastKVSharedVTestData.maxAbsDiff(combined3D, combined4D) == 0.0)
            }
        }
    }

    @Test("End-to-end prevChunkBlend plus causal splitSoftmaxCombine matches materialized LastKV eager attention")
    func endToEndLastKVZeroCopySharedVAttentionParity() {
        let (b, hq, hkv, qLen, tOld, tPrev, d) = (1, 16, 4, 5, 19, 11, 64)
        let scale = 1.0 / Float(d).squareRoot()
        let queries = LastKVSharedVTestData.deterministicTensor([b, hq, qLen, d], dtype: .float32, seed: 31, scale: 0.4)
        let oldK = LastKVSharedVTestData.deterministicTensor([b, hkv, tOld, d], dtype: .float32, seed: 37, scale: 0.4)
        let oldV = LastKVSharedVTestData.deterministicTensor([b, hkv, tOld, d], dtype: .float32, seed: 41, scale: 0.4)
        let prevDeepK = LastKVSharedVTestData.deterministicTensor([b, hkv, tPrev, d], dtype: .float32, seed: 43, scale: 0.4)
        let prevDeepV = LastKVSharedVTestData.deterministicTensor([b, hkv, tPrev, d], dtype: .float32, seed: 47, scale: 0.4)
        let prevLocalK = LastKVSharedVTestData.deterministicTensor([b, hkv, tPrev, d], dtype: .float32, seed: 53, scale: 0.4)
        let prevLocalV = LastKVSharedVTestData.deterministicTensor([b, hkv, tPrev, d], dtype: .float32, seed: 59, scale: 0.4)
        let curK = LastKVSharedVTestData.deterministicTensor([b, hkv, qLen, d], dtype: .float32, seed: 61, scale: 0.4)
        let curV = LastKVSharedVTestData.deterministicTensor([b, hkv, qLen, d], dtype: .float32, seed: 67, scale: 0.4)
        let alphas = LastKVSharedVTestData.mixedSignAlphas(count: hkv, dtype: .float32)
        let deepVScale = LastKVSharedVTestData.nonMonotonicScales(count: hkv, dtype: .float32)

        let prevBlended = LastKVSharedVMetalKernel.prevChunkBlend(
            deepKeys: prevDeepK, deepValues: prevDeepV,
            localKeys: prevLocalK, localValues: prevLocalV,
            alphas: alphas, deepVScale: deepVScale
        )
        let recentK = concatenated([prevBlended.keys, curK], axis: 2)
        let recentV = concatenated([prevBlended.values, curV], axis: 2)
        let recentMask = LastKVSharedVTestData.causalSuffixMask(qLen: qLen, prefixLen: tPrev)
        let oldPart = LastKVSharedVTestData.eagerPartialAttention(
            queries: queries, keys: oldK, values: oldV, scale: scale, outputDType: .float32
        )
        let recPart = LastKVSharedVTestData.eagerPartialAttention(
            queries: queries, keys: recentK, values: recentV, scale: scale, mask: recentMask, outputDType: .float32
        )
        let zeroCopyOut = LastKVSharedVMetalKernel.splitSoftmaxCombine(
            oldOut: oldPart.out, oldLSE: oldPart.lse,
            recentOut: recPart.out, recentLSE: recPart.lse,
            deepVScale: deepVScale
        )

        let refPrev = LastKVSharedVMetalKernel.referencePrevChunkBlend(
            deepKeys: prevDeepK, deepValues: prevDeepV,
            localKeys: prevLocalK, localValues: prevLocalV,
            alphas: alphas, deepVScale: deepVScale
        )
        let scaledOldV = LastKVSharedVMetalKernel.referenceScaleDeepValues(deepValues: oldV, deepVScale: deepVScale)
        let fullK = concatenated([oldK, refPrev.keys, curK], axis: 2)
        let fullV = concatenated([scaledOldV, refPrev.values, curV], axis: 2)
        let fullMask = LastKVSharedVTestData.causalSuffixMask(qLen: qLen, prefixLen: tOld + tPrev)
        let expectedOut = LastKVSharedVTestData.eagerPartialAttention(
            queries: queries, keys: fullK, values: fullV, scale: scale, mask: fullMask, outputDType: .float32
        ).out

        #expect(LastKVSharedVTestData.maxAbsDiff(zeroCopyOut, expectedOut) < 1e-4)
    }

    @Test("splitSoftmaxCombine handles all-masked -inf LSE, extreme gaps, FP16 extremes and NaN propagation without spurious NaN")
    func splitSoftmaxCombineAdversarialNumerics() {
        let (b, hq, q, d) = (1, 4, 4, 17)
        let oldOut = LastKVSharedVTestData.deterministicTensor([b, hq, q, d], dtype: .float32, seed: 10, scale: 1.0)
        let recentOut = LastKVSharedVTestData.deterministicTensor([b, hq, q, d], dtype: .float32, seed: 20, scale: 1.0)
        let scales = MLXArray([Float(1.5), Float(-0.75)])

        let oldLSE = MLXArray([
            -Float.infinity, 2.5, -Float.infinity, 200.0,
            -Float.infinity, 2.5, -Float.infinity, -200.0,
            -Float.infinity, 2.5, -Float.infinity, 1.0,
            -Float.infinity, 2.5, -Float.infinity, 1.0,
        ], [b, hq, q, 1])
        let recLSE = MLXArray([
            3.0, -Float.infinity, -Float.infinity, -200.0,
            3.0, -Float.infinity, -Float.infinity, 200.0,
            3.0, -Float.infinity, -Float.infinity, 1.0,
            3.0, -Float.infinity, -Float.infinity, 1.0,
        ], [b, hq, q, 1])

        let got = LastKVSharedVMetalKernel.splitSoftmaxCombine(
            oldOut: oldOut, oldLSE: oldLSE, recentOut: recentOut, recentLSE: recLSE, deepVScale: scales
        )
        let ref = LastKVSharedVMetalKernel.referenceSplitSoftmaxCombine(
            oldOut: oldOut, oldLSE: oldLSE, recentOut: recentOut, recentLSE: recLSE, deepVScale: scales
        )
        #expect(LastKVSharedVTestData.allFinite(got))
        #expect(LastKVSharedVTestData.maxAbsDiff(got, ref) < 1e-5)

        let maskedRow = got[0, 0, 2, 0...].asArray(Float.self)
        #expect(maskedRow.allSatisfy { $0 == 0.0 })

        let nanOld = MLXArray([Float](repeating: .nan, count: 17), [1, 1, 1, 17])
        let cleanRec = LastKVSharedVTestData.deterministicTensor([1, 1, 1, 17], dtype: .float32, seed: 23, scale: 1.0)
        let ignoredOld = LastKVSharedVMetalKernel.splitSoftmaxCombine(
            oldOut: nanOld, oldLSE: MLXArray([-Float.infinity], [1, 1, 1, 1]),
            recentOut: cleanRec, recentLSE: MLXArray([Float(1.5)], [1, 1, 1, 1]),
            deepVScale: MLXArray([Float(1.25)])
        )
        #expect(LastKVSharedVTestData.allFinite(ignoredOld))
        #expect(LastKVSharedVTestData.maxAbsDiff(ignoredOld, cleanRec) < 1e-6)

        let nanLSE = MLXArray([Float.nan, 1.0, 1.0, 1.0], [1, 4, 1, 1])
        let finiteLSE = MLXArray([Float(1.0), 1.0, 1.0, 1.0], [1, 4, 1, 1])
        let singleOld = oldOut[0..., 0..., 0 ..< 1, 0...]
        let singleRec = recentOut[0..., 0..., 0 ..< 1, 0...]
        let nanOut = LastKVSharedVMetalKernel.splitSoftmaxCombine(
            oldOut: singleOld, oldLSE: nanLSE, recentOut: singleRec, recentLSE: finiteLSE, deepVScale: scales
        )
        #expect(nanOut[0, 0, 0, 0].item(Float.self).isNaN)
        #expect(LastKVSharedVTestData.allFinite(nanOut[0, 1..., 0, 0...]))

        let fp16Ext = MLXArray([Float](repeating: 65504.0, count: 1 * 2 * 2 * 8), [1, 2, 2, 8]).asType(.float16)
        let fp16LSE = MLXArray([Float](repeating: 0.0, count: 4), [1, 2, 2, 1])
        let fp16Out = LastKVSharedVMetalKernel.splitSoftmaxCombine(
            oldOut: fp16Ext, oldLSE: fp16LSE, recentOut: fp16Ext, recentLSE: fp16LSE,
            deepVScale: MLXArray([Float(3.0)])
        )
        #expect(LastKVSharedVTestData.allFinite(fp16Out))
    }
}

@Suite("LastKV Shared-V Metal kernel telemetry and CPU/shape fallbacks (#1788)", .serialized)
struct LastKVSharedVTelemetryAndFallbackTests {
    @Test("TaskLocal telemetry isolates hit counters and NativeKernelStatusRegistry entries across warm replay")
    func taskLocalTelemetryIsolationAndRegistryHits() {
        let rounds = 3
        let registry = NativeKernelStatusRegistry()
        let (_, statusA) = LastKVSharedVKernelTelemetry.withScope(registry: registry) {
            for step in 0 ..< rounds {
                let dk = LastKVSharedVTestData.deterministicTensor([1, 4, 7, 32], dtype: .bfloat16, seed: 10 + step)
                let dv = LastKVSharedVTestData.deterministicTensor([1, 4, 7, 32], dtype: .bfloat16, seed: 20 + step)
                let lk = LastKVSharedVTestData.deterministicTensor([1, 4, 7, 32], dtype: .bfloat16, seed: 30 + step)
                let lv = LastKVSharedVTestData.deterministicTensor([1, 4, 7, 32], dtype: .bfloat16, seed: 40 + step)
                let alphas = LastKVSharedVTestData.mixedSignAlphas(count: 4)
                let scales = LastKVSharedVTestData.nonMonotonicScales(count: 4)
                let blended = LastKVSharedVMetalKernel.prevChunkBlend(
                    deepKeys: dk, deepValues: dv, localKeys: lk, localValues: lv, alphas: alphas, deepVScale: scales
                )
                let scaled = LastKVSharedVMetalKernel.scaleDeepValues(deepValues: dv, deepVScale: scales)
                let oldOut = LastKVSharedVTestData.deterministicTensor([1, 8, 3, 32], dtype: .bfloat16, seed: 50 + step)
                let recOut = LastKVSharedVTestData.deterministicTensor([1, 8, 3, 32], dtype: .bfloat16, seed: 60 + step)
                let lse1 = MLXArray([Float](repeating: 1.2, count: 24), [1, 8, 3, 1])
                let lse2 = MLXArray([Float](repeating: 0.8, count: 24), [1, 8, 3, 1])
                let combined = LastKVSharedVMetalKernel.splitSoftmaxCombine(
                    oldOut: oldOut, oldLSE: lse1, recentOut: recOut, recentLSE: lse2, deepVScale: scales
                )
                eval(blended.keys, blended.values, scaled, combined)
            }
        }
        #expect(statusA.prevChunkBlendHits == rounds)
        #expect(statusA.scaleDeepValuesHits == rounds)
        #expect(statusA.splitSoftmaxCombineHits == rounds)
        #expect(statusA.fallbackHits == 0)
        #expect(statusA.totalMetalHits == rounds * 3)

        let snap = registry.snapshot()
        #expect(snap.customKernelHits == UInt64(rounds * 3))
        #expect(snap.customKernelFallbacks == 0)
        #expect(snap.kernels.allSatisfy { $0.uses64BitOffsets && $0.category == "lastkv_shared_v" })

        let (_, statusB) = LastKVSharedVKernelTelemetry.withScope {
            LastKVSharedVKernelTelemetry.currentStatus()
        }
        #expect(statusB == LastKVSharedVKernelStatus())
    }

    @Test("Child tasks inherit telemetry and nested scopes start with their own counters")
    func asyncTaskLocalTelemetryScope() async {
        let (children, status) = await LastKVSharedVKernelTelemetry.withScope {
            let dk = LastKVSharedVTestData.deterministicTensor([1, 2, 5, 16], dtype: .float32, seed: 71)
            let scales = LastKVSharedVTestData.nonMonotonicScales(count: 2)
            eval(LastKVSharedVMetalKernel.scaleDeepValues(deepValues: dk, deepVScale: scales))
            async let inherited = LastKVSharedVKernelTelemetry.currentStatus()
            async let isolated = LastKVSharedVKernelTelemetry.withScope {
                LastKVSharedVKernelTelemetry.currentStatus()
            }
            return await (inherited, isolated.result)
        }
        #expect(children.0 == status)
        #expect(children.1 == LastKVSharedVKernelStatus())
        #expect(status.scaleDeepValuesHits == 1)
        #expect(status.fallbackHits == 0)
    }

    @Test("CPU device falls back cleanly to stock MLX with parity and fallback telemetry")
    func cpuDeviceFallbackMatchesGPUWithTelemetry() {
        let dk = LastKVSharedVTestData.deterministicTensor([1, 4, 9, 33], dtype: .float32, seed: 1)
        let dv = LastKVSharedVTestData.deterministicTensor([1, 4, 9, 33], dtype: .float32, seed: 2)
        let lk = LastKVSharedVTestData.deterministicTensor([1, 4, 9, 33], dtype: .float32, seed: 3)
        let lv = LastKVSharedVTestData.deterministicTensor([1, 4, 9, 33], dtype: .float32, seed: 4)
        let alphas = LastKVSharedVTestData.mixedSignAlphas(count: 4)
        let scales = LastKVSharedVTestData.nonMonotonicScales(count: 4)
        let oldOut = LastKVSharedVTestData.deterministicTensor([1, 8, 3, 33], dtype: .float32, seed: 5)
        let recOut = LastKVSharedVTestData.deterministicTensor([1, 8, 3, 33], dtype: .float32, seed: 6)
        let lse1 = MLXArray([Float](repeating: 1.7, count: 24), [1, 8, 3, 1])
        let lse2 = MLXArray([Float](repeating: 0.4, count: 24), [1, 8, 3, 1])

        let gpuBlend = LastKVSharedVMetalKernel.prevChunkBlend(
            deepKeys: dk, deepValues: dv, localKeys: lk, localValues: lv, alphas: alphas, deepVScale: scales
        )
        let gpuScaled = LastKVSharedVMetalKernel.scaleDeepValues(deepValues: dv, deepVScale: scales)
        let gpuCombined = LastKVSharedVMetalKernel.splitSoftmaxCombine(
            oldOut: oldOut, oldLSE: lse1, recentOut: recOut, recentLSE: lse2, deepVScale: scales
        )

        let registry = NativeKernelStatusRegistry()
        let (cpuResults, status) = LastKVSharedVKernelTelemetry.withScope(registry: registry) {
            Device.withDefaultDevice(.cpu) {
                let b = LastKVSharedVMetalKernel.prevChunkBlend(
                    deepKeys: dk, deepValues: dv, localKeys: lk, localValues: lv, alphas: alphas, deepVScale: scales
                )
                let s = LastKVSharedVMetalKernel.scaleDeepValues(deepValues: dv, deepVScale: scales)
                let c = LastKVSharedVMetalKernel.splitSoftmaxCombine(
                    oldOut: oldOut, oldLSE: lse1, recentOut: recOut, recentLSE: lse2, deepVScale: scales
                )
                eval(b.keys, b.values, s, c)
                return (b, s, c)
            }
        }

        #expect(status.totalMetalHits == 0)
        #expect(status.fallbackHits == 3)
        let snap = registry.snapshot()
        #expect(snap.customKernelFallbacks == 3)
        #expect(snap.silentFallbackDetected)
        #expect(LastKVSharedVTestData.maxAbsDiff(gpuBlend.keys, cpuResults.0.keys) < 1e-4)
        #expect(LastKVSharedVTestData.maxAbsDiff(gpuBlend.values, cpuResults.0.values) < 1e-4)
        #expect(LastKVSharedVTestData.maxAbsDiff(gpuScaled, cpuResults.1) < 1e-4)
        #expect(LastKVSharedVTestData.maxAbsDiff(gpuCombined, cpuResults.2) < 1e-4)
    }

    @Test("Invalid 3D shapes and mismatched dtypes trigger clean stock MLX fallback with telemetry")
    func invalidShapeAndDTypeFallback() {
        let dk3D = LastKVSharedVTestData.deterministicTensor([4, 7, 16], dtype: .float32, seed: 7)
        let dv3D = LastKVSharedVTestData.deterministicTensor([4, 7, 16], dtype: .float32, seed: 8)
        let lk3D = LastKVSharedVTestData.deterministicTensor([4, 7, 16], dtype: .float32, seed: 9)
        let lv3D = LastKVSharedVTestData.deterministicTensor([4, 7, 16], dtype: .float32, seed: 10)
        let alphas = LastKVSharedVTestData.mixedSignAlphas(count: 4)
        let scales = LastKVSharedVTestData.nonMonotonicScales(count: 4)

        let oldF32 = LastKVSharedVTestData.deterministicTensor([1, 4, 3, 16], dtype: .float32, seed: 11)
        let recF16 = LastKVSharedVTestData.deterministicTensor([1, 4, 3, 16], dtype: .float16, seed: 12)
        let lse = MLXArray([Float](repeating: 0.5, count: 12), [1, 4, 3, 1])

        let registry = NativeKernelStatusRegistry()
        let (outputs, status) = LastKVSharedVKernelTelemetry.withScope(registry: registry) {
            let b3 = LastKVSharedVMetalKernel.prevChunkBlend(
                deepKeys: dk3D, deepValues: dv3D, localKeys: lk3D, localValues: lv3D,
                alphas: alphas, deepVScale: scales
            )
            let s3 = LastKVSharedVMetalKernel.scaleDeepValues(deepValues: dv3D, deepVScale: scales)
            let cMix = LastKVSharedVMetalKernel.splitSoftmaxCombine(
                oldOut: oldF32, oldLSE: lse, recentOut: recF16, recentLSE: lse, deepVScale: scales
            )
            eval(b3.keys, b3.values, s3, cMix)
            return (b3, s3, cMix)
        }

        let refB3 = LastKVSharedVMetalKernel.referencePrevChunkBlend(
            deepKeys: dk3D, deepValues: dv3D, localKeys: lk3D, localValues: lv3D,
            alphas: alphas, deepVScale: scales
        )
        let refS3 = LastKVSharedVMetalKernel.referenceScaleDeepValues(deepValues: dv3D, deepVScale: scales)
        let refCMix = LastKVSharedVMetalKernel.referenceSplitSoftmaxCombine(
            oldOut: oldF32, oldLSE: lse, recentOut: recF16, recentLSE: lse, deepVScale: scales
        )

        #expect(status.totalMetalHits == 0)
        #expect(status.fallbackHits == 3)
        #expect(registry.snapshot().customKernelFallbacks == 3)
        #expect(LastKVSharedVTestData.maxAbsDiff(outputs.0.keys, refB3.keys) == 0.0)
        #expect(LastKVSharedVTestData.maxAbsDiff(outputs.0.values, refB3.values) == 0.0)
        #expect(LastKVSharedVTestData.maxAbsDiff(outputs.1, refS3) == 0.0)
        #expect(LastKVSharedVTestData.maxAbsDiff(outputs.2, refCMix) == 0.0)
    }
}

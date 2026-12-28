import BasaltCore
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private enum LastKVChunkBlendTestSupport {
    static func kvTensor(_ shape: [Int], dtype: DType, seed: Int, scale: Float = 0.16) -> MLXArray {
        let count = shape.reduce(1, *)
        let values = (0 ..< count).map { idx -> Float in
            let mixed = ((idx &* 41 &+ seed &* 137) % 97) - 48
            return Float(mixed) * scale / 48.0
        }
        return MLXArray(values, shape).asType(dtype)
    }

    static func boundedNormInput(_ shape: [Int], dtype: DType, seed: Int) -> MLXArray {
        let count = shape.reduce(1, *)
        let values = (0 ..< count).map { idx -> Float in
            let bucket = (idx &* 37 &+ seed &* 131) % 97
            let mag = 0.35 + 0.35 * Float(bucket) / 96.0
            return ((idx &+ seed) % 2 == 0) ? mag : -mag
        }
        return MLXArray(values, shape).asType(dtype)
    }

    static func boundedNormWeight(_ dim: Int, dtype: DType, seed: Int = 1) -> MLXArray {
        let values = (0 ..< dim).map { idx -> Float in
            let step = (idx &* 29 &+ seed &* 19) % 41
            return 0.10 + 0.12 * Float(step) / 40.0
        }
        return MLXArray(values, [dim]).asType(dtype)
    }

    static func unitNormWeight(_ dim: Int, dtype: DType) -> MLXArray {
        let values = (0 ..< dim).map { idx -> Float in
            0.60 + 0.90 * Float(idx % 17) / 16.0
        }
        return MLXArray(values, [dim]).asType(dtype)
    }

    static func mixedAlphas(count: Int, dtype: DType = .float32) -> MLXArray {
        let base: [Float] = [-20.0, -3.25, -0.5, 0.0, 0.75, 4.5, 20.0, -1.75]
        let values = (0 ..< count).map { idx in base[idx % base.count] }
        return MLXArray(values, [count]).asType(dtype)
    }

    static func signedDeepVScales(count: Int, dtype: DType = .float32) -> MLXArray {
        let base: [Float] = [-2.25, -0.65, 0.0, 0.45, 1.35, 2.25, -1.40, 0.90]
        let values = (0 ..< count).map { idx in base[idx % base.count] }
        return MLXArray(values, [count]).asType(dtype)
    }

    static func tolerance(for dtype: DType) -> Float {
        dtype == .float32 ? 1e-4 : 2e-3
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        abs(lhs.asType(.float32) - rhs.asType(.float32)).max().item(Float.self)
    }

    static func allFinite(_ array: MLXArray) -> Bool {
        array.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
    }

    static func fusedAttentionForward(
        _ attn: LastKVAttention,
        hidden: MLXArray,
        offset: Int,
        cache: LastKVSequenceCache,
        eps: Float
    ) throws -> MLXArray {
        let batch = hidden.dim(0)
        let length = hidden.dim(1)
        let rawQ = attn.qProj(hidden).reshaped(batch, length, attn.numHeads, attn.headDim).transposed(0, 2, 1, 3)
        let rawK = attn.kProj(hidden).reshaped(batch, length, attn.numKeyValueHeads, attn.headDim).transposed(0, 2, 1, 3)
        let values = attn.vProj(hidden).reshaped(batch, length, attn.numKeyValueHeads, attn.headDim).transposed(0, 2, 1, 3)
        let ropeOffset: RoPEOffset = .scalar(offset)
        let q = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(
            x: applyRotaryPosition(attn.rope, to: rawQ, offset: ropeOffset),
            weight: attn.qNorm.weight,
            eps: eps
        )
        let k = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(
            x: applyRotaryPosition(attn.rope, to: rawK, offset: ropeOffset),
            weight: attn.kNorm.weight,
            eps: eps
        )
        let (fullK, fullV) = try assembleFusedKV(attn: attn, keys: k, values: values, cache: cache)
        let mask = LastKVAttention.attentionMask(queryLength: length, keyLength: fullK.dim(2))
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: fullK, values: fullV, scale: attn.scale, mask: mask
        )
        return attn.oProj(attended.transposed(0, 2, 1, 3).reshaped(batch, length, attn.numHeads * attn.headDim))
    }

    private static func assembleFusedKV(
        attn: LastKVAttention,
        keys: MLXArray,
        values: MLXArray,
        cache: LastKVSequenceCache
    ) throws -> (MLXArray, MLXArray) {
        let current = try cache.appendCurrent(layerIndex: attn.layerIdx, keys: keys, values: values)
        var allK: [MLXArray] = []
        var allV: [MLXArray] = []
        if let older = try cache.olderDeepSlice(), older.keys.dim(2) > 0 {
            allK.append(older.keys)
            allV.append(older.values * attn.deepVScale.asType(values.dtype).reshaped(1, -1, 1, 1))
        }
        if let prevDeep = try cache.previousDeepSlice(), prevDeep.keys.dim(2) > 0 {
            let prevK = try #require(cache.previousKeys[attn.layerIdx])
            let prevV = try #require(cache.previousValues[attn.layerIdx])
            let blended = LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
                deepK: prevDeep.keys, deepV: prevDeep.values,
                prevK: prevK, prevV: prevV,
                alpha: attn.prevChunkAlphas, deepVScale: attn.deepVScale
            )
            allK.append(blended.keys)
            allV.append(blended.values)
        }
        allK.append(current.keys)
        allV.append(current.values)
        if allK.count == 1 { return (allK[0], allV[0]) }
        return (concatenated(allK, axis: 2), concatenated(allV, axis: 2))
    }

    static func fusedModelForward(model: LastKVModel, inputIds: MLXArray) throws -> MLXArray {
        let cache = LastKVSequenceCache(configuration: model.config)
        let length = inputIds.dim(1)
        let slices = try LastKVChunkPlanCore(model.config).slices(seenTokens: 0, incomingLength: length)
        let hidden = model.model.embedTokens(inputIds)
        var outputs: [MLXArray] = []
        for slice in slices {
            var chunk = (slice.start == 0 && slice.take == length)
                ? hidden
                : hidden[0..., slice.start ..< (slice.start + slice.take), 0...]
            for layer in model.model.layers {
                let attnOut = try fusedAttentionForward(
                    layer.selfAttn,
                    hidden: layer.inputLayerNorm(chunk),
                    offset: slice.absoluteStart,
                    cache: cache,
                    eps: model.config.rmsNormEps
                )
                let residual = chunk + attnOut
                chunk = residual + layer.mlp(layer.postAttentionLayerNorm(residual))
            }
            outputs.append(chunk)
            _ = try cache.advanceAndCommitIfBoundary(tokens: slice.take)
        }
        let joined = outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 1)
        return model.lmHead(model.model.norm(joined))
    }
}

@Suite("LastKVChunkBlendMetalKernel previous-chunk blend parity (#1788)", .serialized)
struct LastKVChunkBlendParityTests {
    @Test("blendPreviousChunkKV matches stock MLX across geometries, dtypes, T=1, odd dims and signed scales")
    func blendParityAcrossGeometriesAndDTypes() {
        let dtypes: [DType] = [.float32, .float16, .bfloat16]
        let shapes: [(b: Int, h: Int, t: Int, d: Int)] = [
            (1, 1, 1, 1),
            (1, 2, 1, 64),
            (1, 3, 7, 17),
            (2, 4, 16, 64),
            (2, 7, 33, 128),
            (1, 8, 64, 128),
            (1, 4, 9, 256),
        ]
        for dtype in dtypes {
            let tol = LastKVChunkBlendTestSupport.tolerance(for: dtype)
            for s in shapes {
                let deepK = LastKVChunkBlendTestSupport.kvTensor([s.b, s.h, s.t, s.d], dtype: dtype, seed: 3 + s.t)
                let deepV = LastKVChunkBlendTestSupport.kvTensor([s.b, s.h, s.t, s.d], dtype: dtype, seed: 7 + s.d)
                let prevK = LastKVChunkBlendTestSupport.kvTensor([s.b, s.h, s.t, s.d], dtype: dtype, seed: 11 + s.h)
                let prevV = LastKVChunkBlendTestSupport.kvTensor([s.b, s.h, s.t, s.d], dtype: dtype, seed: 19 + s.b)
                let alpha = LastKVChunkBlendTestSupport.mixedAlphas(count: s.h, dtype: dtype)
                let scale = LastKVChunkBlendTestSupport.signedDeepVScales(count: s.h, dtype: dtype)

                let got = LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
                    deepK: deepK, deepV: deepV, prevK: prevK, prevV: prevV, alpha: alpha, deepVScale: scale
                )
                let ref = LastKVChunkBlendMetalKernel.referenceBlendPreviousChunkKV(
                    deepK: deepK, deepV: deepV, prevK: prevK, prevV: prevV, alpha: alpha, deepVScale: scale
                )
                #expect(got.keys.shape == deepK.shape && got.keys.dtype == dtype)
                #expect(got.values.shape == deepV.shape && got.values.dtype == dtype)
                #expect(LastKVChunkBlendTestSupport.maxAbsDiff(got.keys, ref.keys) <= tol)
                #expect(LastKVChunkBlendTestSupport.maxAbsDiff(got.values, ref.values) <= tol)
            }
        }
    }

    @Test("blendPreviousChunkKV satisfies exact algebraic limits for extreme alpha (-20, 0, +20) and negative/positive deep_v_scale")
    func blendExtremeAlphaAndSignedDeepVScale() {
        let shape = [2, 6, 8, 128]
        let alphas = MLXArray([Float(-20.0), -20.0, 0.0, 0.0, 20.0, 20.0])
        let scales = MLXArray([Float(-1.75), 1.50, -1.25, 1.75, -2.0, 1.25])
        for dtype in [DType.float32, .float16, .bfloat16] {
            let tol = LastKVChunkBlendTestSupport.tolerance(for: dtype)
            let deepK = LastKVChunkBlendTestSupport.kvTensor(shape, dtype: dtype, seed: 101)
            let deepV = LastKVChunkBlendTestSupport.kvTensor(shape, dtype: dtype, seed: 202)
            let prevK = LastKVChunkBlendTestSupport.kvTensor(shape, dtype: dtype, seed: 303)
            let prevV = LastKVChunkBlendTestSupport.kvTensor(shape, dtype: dtype, seed: 404)

            let got = LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
                deepK: deepK, deepV: deepV, prevK: prevK, prevV: prevV, alpha: alphas, deepVScale: scales
            )
            let ref = LastKVChunkBlendMetalKernel.referenceBlendPreviousChunkKV(
                deepK: deepK, deepV: deepV, prevK: prevK, prevV: prevV, alpha: alphas, deepVScale: scales
            )
            #expect(LastKVChunkBlendTestSupport.maxAbsDiff(got.keys, ref.keys) <= tol)
            #expect(LastKVChunkBlendTestSupport.maxAbsDiff(got.values, ref.values) <= tol)

            #expect(LastKVChunkBlendTestSupport.maxAbsDiff(got.keys[0..., 0 ..< 2, 0..., 0...], prevK[0..., 0 ..< 2, 0..., 0...]) <= tol)
            #expect(LastKVChunkBlendTestSupport.maxAbsDiff(got.values[0..., 0 ..< 2, 0..., 0...], prevV[0..., 0 ..< 2, 0..., 0...]) <= tol)
            #expect(LastKVChunkBlendTestSupport.maxAbsDiff(got.keys[0..., 4 ..< 6, 0..., 0...], deepK[0..., 4 ..< 6, 0..., 0...]) <= tol)
            let expectedNegDeepV = (deepV[0..., 4 ..< 5, 0..., 0...].asType(.float32) * Float(-2.0)).asType(dtype)
            #expect(LastKVChunkBlendTestSupport.maxAbsDiff(got.values[0..., 4 ..< 5, 0..., 0...], expectedNegDeepV) <= tol)
        }
    }

    @Test("blendPreviousChunkKV handles T=0 empty chunks, non-contiguous slices, FP32 params on BF16 and FP16 overflow clamping")
    func blendEdgeT0SlicesAndFP16Extremes() {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let empty = MLXArray.zeros([2, 8, 0, 128], dtype: dtype)
            let alpha = LastKVChunkBlendTestSupport.mixedAlphas(count: 8)
            let scale = LastKVChunkBlendTestSupport.signedDeepVScales(count: 8)
            let out = LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
                deepK: empty, deepV: empty, prevK: empty, prevV: empty, alpha: alpha, deepVScale: scale
            )
            #expect(out.keys.shape == [2, 8, 0, 128] && out.keys.dtype == dtype)
            #expect(out.values.shape == [2, 8, 0, 128] && out.values.dtype == dtype)
        }

        let fullK = LastKVChunkBlendTestSupport.kvTensor([2, 8, 24, 64], dtype: .bfloat16, seed: 41)
        let fullV = LastKVChunkBlendTestSupport.kvTensor([2, 8, 24, 64], dtype: .bfloat16, seed: 43)
        let deepSliceK = fullK[0..., 0..., 12 ..< 24, 0...]
        let deepSliceV = fullV[0..., 0..., 12 ..< 24, 0...]
        let prevSliceK = fullK[0..., 0..., 0 ..< 12, 0...]
        let prevSliceV = fullV[0..., 0..., 0 ..< 12, 0...]
        let alpha4D = LastKVChunkBlendTestSupport.mixedAlphas(count: 8, dtype: .float32).reshaped(1, 8, 1, 1)
        let scale4D = LastKVChunkBlendTestSupport.signedDeepVScales(count: 8, dtype: .float32).reshaped(1, 8, 1, 1)

        let sliced = LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
            deepK: deepSliceK, deepV: deepSliceV, prevK: prevSliceK, prevV: prevSliceV,
            alpha: alpha4D, deepVScale: scale4D
        )
        let slicedRef = LastKVChunkBlendMetalKernel.referenceBlendPreviousChunkKV(
            deepK: deepSliceK, deepV: deepSliceV, prevK: prevSliceK, prevV: prevSliceV,
            alpha: alpha4D, deepVScale: scale4D
        )
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(sliced.keys, slicedRef.keys) <= 2e-3)
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(sliced.values, slicedRef.values) <= 2e-3)

        let extPos = MLXArray([Float](repeating: 65504.0, count: 2 * 4 * 3 * 16), [2, 4, 3, 16]).asType(.float16)
        let extNeg = MLXArray([Float](repeating: -65504.0, count: 2 * 4 * 3 * 16), [2, 4, 3, 16]).asType(.float16)
        let extOut = LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
            deepK: extPos, deepV: extPos, prevK: extNeg, prevV: extNeg,
            alpha: MLXArray([Float(120.0), -120.0, 0.0, 20.0]),
            deepVScale: MLXArray([Float(3.0), -3.0, 2.0, -2.0])
        )
        #expect(LastKVChunkBlendTestSupport.allFinite(extOut.keys))
        #expect(LastKVChunkBlendTestSupport.allFinite(extOut.values))
    }
}

@Suite("LastKVChunkBlendMetalKernel post-RoPE QK-RMSNorm parity (#1788)", .serialized)
struct LastKVChunkBlendPostRoPEQKNormTests {
    @Test("fusedPostRoPEQKNorm matches stock MLX across D=64/128/256, odd/small dims, T=1 and FP32/FP16/BF16")
    func postRoPEQKNormParityAcrossHeadDimsAndDTypes() {
        let dtypes: [DType] = [.float32, .float16, .bfloat16]
        let shapes: [(b: Int, h: Int, t: Int, d: Int)] = [
            (1, 1, 1, 7),
            (1, 4, 1, 8),
            (1, 8, 1, 64),
            (2, 32, 1, 128),
            (1, 8, 17, 64),
            (2, 8, 13, 128),
            (1, 4, 9, 256),
            (1, 3, 7, 33),
        ]
        for dtype in dtypes {
            let tol = LastKVChunkBlendTestSupport.tolerance(for: dtype)
            for s in shapes {
                let x = LastKVChunkBlendTestSupport.boundedNormInput([s.b, s.h, s.t, s.d], dtype: dtype, seed: s.d + s.t)
                let w = LastKVChunkBlendTestSupport.boundedNormWeight(s.d, dtype: dtype, seed: s.h)
                let got = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: x, weight: w, eps: 1e-5)
                let ref = LastKVChunkBlendMetalKernel.referencePostRoPEQKNorm(x: x, weight: w, eps: 1e-5)
                let mlxFastRef = MLXFast.rmsNorm(x, weight: w, eps: 1e-5)
                #expect(got.shape == x.shape && got.dtype == dtype)
                #expect(LastKVChunkBlendTestSupport.maxAbsDiff(got, ref) <= tol)
                #expect(LastKVChunkBlendTestSupport.maxAbsDiff(got, mlxFastRef) <= tol)
            }
        }
    }

    @Test("fusedPostRoPEQKNorm handles T=0, transposed non-contiguous Q/K, FP32 weights on BF16, zero rows and FP16 extremes")
    func postRoPEQKNormEdgesAndAdversarialNumerics() {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let empty = MLXArray.zeros([1, 8, 0, 128], dtype: dtype)
            let w = LastKVChunkBlendTestSupport.unitNormWeight(128, dtype: dtype)
            let out = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: empty, weight: w, eps: 1e-5)
            #expect(out.shape == [1, 8, 0, 128] && out.dtype == dtype)
        }

        let raw = LastKVChunkBlendTestSupport.boundedNormInput([2, 11, 8, 128], dtype: .bfloat16, seed: 77)
        let transposed = raw.transposed(0, 2, 1, 3)
        let fp32Weight = LastKVChunkBlendTestSupport.boundedNormWeight(128, dtype: .float32, seed: 5)
        let gotTransposed = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: transposed, weight: fp32Weight, eps: 1e-6)
        let refTransposed = LastKVChunkBlendMetalKernel.referencePostRoPEQKNorm(x: transposed, weight: fp32Weight, eps: 1e-6)
        #expect(gotTransposed.shape == transposed.shape && gotTransposed.dtype == .bfloat16)
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(gotTransposed, refTransposed) <= 2e-3)

        let zeros = MLXArray.zeros([1, 4, 3, 64], dtype: .float32)
        let unitW = LastKVChunkBlendTestSupport.unitNormWeight(64, dtype: .float32)
        let zeroEpsPos = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: zeros, weight: unitW, eps: 1e-5)
        let zeroEpsZero = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: zeros, weight: unitW, eps: 0.0)
        #expect(LastKVChunkBlendTestSupport.allFinite(zeroEpsPos))
        #expect(LastKVChunkBlendTestSupport.allFinite(zeroEpsZero))
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(zeroEpsPos, zeros) == 0.0)
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(zeroEpsZero, zeros) == 0.0)

        let fp16Extreme = MLXArray([Float](repeating: 65504.0, count: 1 * 2 * 2 * 64), [1, 2, 2, 64]).asType(.float16)
        let largeW = MLXArray([Float](repeating: 100_000.0, count: 64)).asType(.float32)
        let extNorm = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: fp16Extreme, weight: largeW, eps: 1e-5)
        #expect(LastKVChunkBlendTestSupport.allFinite(extNorm))
    }
}

@Suite("LastKVChunkBlendMetalKernel TinyModel parity, telemetry and fallbacks (#1788)", .serialized)
struct LastKVChunkBlendTelemetryAndTinyModelTests {
    @Test("TinyModel LastKV forward using fused previous-chunk blend and post-RoPE QK-RMSNorm matches stock logits and greedy tokens")
    func tinyModelEndToEndParityMatchesStockGraph() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178891)
        model.train(false)
        let length = 2 * model.config.chunkSize + 3
        let tokenValues = (0 ..< length).map { Int32(($0 * 17 + 5) % model.vocabularySize) }
        let inputIds = MLXArray(tokenValues, [1, length])

        let stockLogits = try model.forward(inputIds: inputIds, cache: nil)
        let registry = NativeKernelStatusRegistry()
        let (fusedLogits, stats) = try LastKVChunkBlendMetalKernel.withTelemetryScope(registry: registry) {
            try LastKVChunkBlendTestSupport.fusedModelForward(model: model, inputIds: inputIds)
        }
        eval(stockLogits, fusedLogits)

        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(fusedLogits, stockLogits) <= 1e-4)
        let stockTokens = argMax(stockLogits, axis: -1).asArray(Int32.self)
        let fusedTokens = argMax(fusedLogits, axis: -1).asArray(Int32.self)
        #expect(fusedTokens == stockTokens)
        #expect(stats.blendHits == 2 * model.config.numHiddenLayers)
        #expect(stats.qkNormHits == 6 * model.config.numHiddenLayers)
        #expect(stats.totalFallbacks == 0)
        #expect(registry.snapshot().customKernelFallbacks == 0)
        let all64Bit = registry.snapshot().kernels.allSatisfy(\.uses64BitOffsets)
        #expect(all64Bit)
    }

    @Test("Atomic telemetry tracks Metal hits, resets cleanly and isolates TaskLocal scopes")
    func atomicTelemetryHitsAndReset() {
        let registry = NativeKernelStatusRegistry()
        let (_, stats) = LastKVChunkBlendMetalKernel.withTelemetryScope(registry: registry) {
            let dk = LastKVChunkBlendTestSupport.kvTensor([1, 4, 8, 64], dtype: .bfloat16, seed: 1)
            let dv = LastKVChunkBlendTestSupport.kvTensor([1, 4, 8, 64], dtype: .bfloat16, seed: 2)
            let pk = LastKVChunkBlendTestSupport.kvTensor([1, 4, 8, 64], dtype: .bfloat16, seed: 3)
            let pv = LastKVChunkBlendTestSupport.kvTensor([1, 4, 8, 64], dtype: .bfloat16, seed: 4)
            let alpha = LastKVChunkBlendTestSupport.mixedAlphas(count: 4)
            let scale = LastKVChunkBlendTestSupport.signedDeepVScales(count: 4)
            let w = LastKVChunkBlendTestSupport.boundedNormWeight(64, dtype: .bfloat16)

            let blended = LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
                deepK: dk, deepV: dv, prevK: pk, prevV: pv, alpha: alpha, deepVScale: scale
            )
            let qNorm = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: dk, weight: w, eps: 1e-5)
            let kNorm = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: pk, weight: w, eps: 1e-5)
            eval(blended.keys, blended.values, qNorm, kNorm)
            let mid = LastKVChunkBlendMetalKernel.telemetrySnapshot()
            #expect(mid.blendHits == 1 && mid.qkNormHits == 2 && mid.totalFallbacks == 0)
        }
        #expect(stats.blendHits == 1)
        #expect(stats.qkNormHits == 2)
        #expect(stats.totalHits == 3)
        #expect(stats.totalFallbacks == 0)
        #expect(registry.snapshot().customKernelHits == 3)
        #expect(registry.snapshot().customKernelFallbacks == 0)

        let (_, emptyScope) = LastKVChunkBlendMetalKernel.withTelemetryScope {
            LastKVChunkBlendMetalKernel.resetTelemetry()
            return LastKVChunkBlendMetalKernel.telemetrySnapshot()
        }
        #expect(emptyScope == LastKVChunkBlendKernelStats())
    }

    @Test("CPU device falls back cleanly to stock MLX with GPU parity and atomic fallback counters")
    func cpuDeviceFallbackMatchesGPU() {
        let dk = LastKVChunkBlendTestSupport.kvTensor([1, 4, 6, 64], dtype: .float32, seed: 11)
        let dv = LastKVChunkBlendTestSupport.kvTensor([1, 4, 6, 64], dtype: .float32, seed: 12)
        let pk = LastKVChunkBlendTestSupport.kvTensor([1, 4, 6, 64], dtype: .float32, seed: 13)
        let pv = LastKVChunkBlendTestSupport.kvTensor([1, 4, 6, 64], dtype: .float32, seed: 14)
        let alpha = LastKVChunkBlendTestSupport.mixedAlphas(count: 4)
        let scale = LastKVChunkBlendTestSupport.signedDeepVScales(count: 4)
        let w64 = LastKVChunkBlendTestSupport.unitNormWeight(64, dtype: .float32)

        let gpuBlend = LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
            deepK: dk, deepV: dv, prevK: pk, prevV: pv, alpha: alpha, deepVScale: scale
        )
        let gpuNorm = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: dk, weight: w64, eps: 1e-5)

        let cpuRegistry = NativeKernelStatusRegistry()
        let (cpuResult, cpuStats) = LastKVChunkBlendMetalKernel.withTelemetryScope(registry: cpuRegistry) {
            Device.withDefaultDevice(.cpu) {
                let b = LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
                    deepK: dk, deepV: dv, prevK: pk, prevV: pv, alpha: alpha, deepVScale: scale
                )
                let n = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: dk, weight: w64, eps: 1e-5)
                eval(b.keys, b.values, n)
                return (b, n)
            }
        }
        #expect(cpuStats.totalHits == 0 && cpuStats.blendFallbacks == 1 && cpuStats.qkNormFallbacks == 1)
        #expect(cpuRegistry.snapshot().customKernelFallbacks == 2)
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(gpuBlend.keys, cpuResult.0.keys) <= 1e-4)
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(gpuBlend.values, cpuResult.0.values) <= 1e-4)
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(gpuNorm, cpuResult.1) <= 1e-4)
    }

    @Test("Unadmitted shapes, mismatched dtypes and negative eps fall back cleanly to stock MLX with telemetry")
    func unadmittedShapeAndDTypeFallbacks() {
        let dk = LastKVChunkBlendTestSupport.kvTensor([1, 4, 6, 64], dtype: .float32, seed: 11)
        let dv = LastKVChunkBlendTestSupport.kvTensor([1, 4, 6, 64], dtype: .float32, seed: 12)
        let pk = LastKVChunkBlendTestSupport.kvTensor([1, 4, 6, 64], dtype: .float32, seed: 13)
        let pv = LastKVChunkBlendTestSupport.kvTensor([1, 4, 6, 64], dtype: .float32, seed: 14)
        let alpha = LastKVChunkBlendTestSupport.mixedAlphas(count: 4)
        let scale = LastKVChunkBlendTestSupport.signedDeepVScales(count: 4)
        let w64 = LastKVChunkBlendTestSupport.unitNormWeight(64, dtype: .float32)

        let dk3D = LastKVChunkBlendTestSupport.kvTensor([4, 6, 32], dtype: .float32, seed: 21)
        let dv3D = LastKVChunkBlendTestSupport.kvTensor([4, 6, 32], dtype: .float32, seed: 22)
        let pk3D = LastKVChunkBlendTestSupport.kvTensor([4, 6, 32], dtype: .float32, seed: 23)
        let pv3D = LastKVChunkBlendTestSupport.kvTensor([4, 6, 32], dtype: .float32, seed: 24)
        let xD512 = LastKVChunkBlendTestSupport.boundedNormInput([1, 2, 3, 512], dtype: .float32, seed: 25)
        let w512 = LastKVChunkBlendTestSupport.unitNormWeight(512, dtype: .float32)

        let badRegistry = NativeKernelStatusRegistry()
        let (badResult, badStats) = LastKVChunkBlendMetalKernel.withTelemetryScope(registry: badRegistry) {
            let b3 = LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
                deepK: dk3D, deepV: dv3D, prevK: pk3D, prevV: pv3D, alpha: alpha, deepVScale: scale
            )
            let bMix = LastKVChunkBlendMetalKernel.blendPreviousChunkKV(
                deepK: dk, deepV: dv, prevK: pk.asType(.float16), prevV: pv, alpha: alpha, deepVScale: scale
            )
            let n512 = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: xD512, weight: w512, eps: 1e-5)
            let nNegEps = LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: dk, weight: w64, eps: -1e-5)
            eval(b3.keys, b3.values, bMix.keys, bMix.values, n512, nNegEps)
            return (b3, bMix, n512, nNegEps)
        }
        let refB3 = LastKVChunkBlendMetalKernel.referenceBlendPreviousChunkKV(
            deepK: dk3D, deepV: dv3D, prevK: pk3D, prevV: pv3D, alpha: alpha, deepVScale: scale
        )
        let refBMix = LastKVChunkBlendMetalKernel.referenceBlendPreviousChunkKV(
            deepK: dk, deepV: dv, prevK: pk.asType(.float16), prevV: pv, alpha: alpha, deepVScale: scale
        )
        let refN512 = LastKVChunkBlendMetalKernel.referencePostRoPEQKNorm(x: xD512, weight: w512, eps: 1e-5)
        #expect(badStats.totalHits == 0 && badStats.blendFallbacks == 2 && badStats.qkNormFallbacks == 2)
        #expect(badRegistry.snapshot().customKernelFallbacks == 4)
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(badResult.0.keys, refB3.keys) == 0.0)
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(badResult.0.values, refB3.values) == 0.0)
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(badResult.1.keys, refBMix.keys) == 0.0)
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(badResult.1.values, refBMix.values) == 0.0)
        #expect(LastKVChunkBlendTestSupport.maxAbsDiff(badResult.2, refN512) == 0.0)
        #expect(badResult.3.shape == dk.shape && badResult.3.dtype == dk.dtype)
    }
}

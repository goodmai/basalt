import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private func mgDeterministicTensor(shape: [Int], seedOffset: Int, dtype: DType = .float32) -> MLXArray {
    let count = shape.reduce(1, *)
    let values: [Float] = (0 ..< count).map { idx in
        let phase = Float((idx + seedOffset * 19) % 101) - 50.0
        return sinf(phase * 0.11) * 0.65 + cosf(Float(idx) * 0.05) * 0.25
    }
    return MLXArray(values, shape).asType(dtype)
}

private func mgMaxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
    let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
    eval(diff)
    return diff.item(Float.self)
}

private func mgReferenceGQA16to1FP32(
    queries: MLXArray,
    keys: MLXArray,
    values: MLXArray,
    positions: MuseGlimmerGQAPositions,
    spec: MuseGlimmerGQAAttentionSpec
) -> MLXArray {
    let (batch, numHeads, headDim) = (queries.dim(0), queries.dim(1), queries.dim(3))
    let (numKVHeads, keyLen) = (keys.dim(1), keys.dim(2))
    let gqa = numHeads / numKVHeads
    let qf = queries.asType(.float32).reshaped([batch, numKVHeads, gqa, 1, headDim])
    let kf = keys.asType(.float32).reshaped([batch, numKVHeads, 1, keyLen, headDim])
    let vf = values.asType(.float32).reshaped([batch, numKVHeads, 1, keyLen, headDim])

    let qPos = positions.queryPositions.reshaped([batch, 1])
    let kPos = positions.keyPositions.ndim == 1
        ? broadcast(positions.keyPositions.reshaped([1, keyLen]), to: [batch, keyLen])
        : positions.keyPositions
    let validLens = positions.validKeyLengths.reshaped([batch, 1])
    let slotIdx = MLXArray(Int32(0) ..< Int32(keyLen)).reshaped([1, keyLen])

    var visible = (slotIdx .< validLens) .&& (qPos .>= Int32(0)) .&& (kPos .>= Int32(0)) .&& (kPos .<= qPos)
    if let win = spec.windowSize {
        visible = visible .&& ((qPos - kPos) .< Int32(win))
    }
    let vis5 = visible.reshaped([batch, 1, 1, 1, keyLen])
    let safeK = which(visible.reshaped([batch, 1, 1, keyLen, 1]), kf, MLXArray(Float(0)))
    let safeV = which(visible.reshaped([batch, 1, 1, keyLen, 1]), vf, MLXArray(Float(0)))
    let scores = matmul(qf, safeK.transposed(0, 1, 2, 4, 3)) * spec.scale
    let maskedScores = which(vis5, scores, MLXArray(-Float.infinity))
    let anyVisible = vis5.any(axis: -1, keepDims: true)
    let safeSoftmaxIn = which(anyVisible, maskedScores, MLXArray(Float(0)))
    let weights = which(anyVisible, softmax(safeSoftmaxIn, axis: -1), MLXArray(Float(0)))
    return matmul(weights, safeV).reshaped([batch, numHeads, 1, headDim])
}

@Suite("Muse Glimmer 16:1 GQA Split-KV Metal decode kernel parity and adversarial edge cases (#1780)", .serialized)
struct MuseGlimmerAttentionKernelTests {
    @Test(
        "16:1 (32Q/2KV, D=128) Split-KV Metal parity vs FP32 reference across odd KV lengths and SWA windows",
        arguments: [1, 7, 33, 129, 513, 2063]
    )
    func splitKVParityAcrossOddLengthsAndSWA(kvLen: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (batch, qHeads, kvHeads, headDim) = (1, 32, 2, 128)
        let scale = pow(Float(headDim), -0.5)
        let q = mgDeterministicTensor(shape: [batch, qHeads, 1, headDim], seedOffset: kvLen + 1, dtype: .float16)
        let k = mgDeterministicTensor(shape: [batch, kvHeads, kvLen, headDim], seedOffset: kvLen + 2, dtype: .float16)
        let v = mgDeterministicTensor(shape: [batch, kvHeads, kvLen, headDim], seedOffset: kvLen + 3, dtype: .float16)
        let basePos = 500
        let rotated = (0 ..< kvLen).map { idx -> Int32 in
            Int32(basePos + ((idx + kvLen / 3) % kvLen))
        }
        let positions = MuseGlimmerGQAPositions(
            queryPositions: MLXArray([Int32(basePos + kvLen - 1)]),
            keyPositions: MLXArray(rotated),
            validKeyLengths: MLXArray([Int32(kvLen)])
        )
        let windows: [Int?] = [nil, min(kvLen, 8), 2048]
        for window in windows {
            let spec = MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: window)
            let (maybeOut, status) = MuseGlimmerGQAAttentionKernel.withTelemetryScope {
                MuseGlimmerGQAAttentionKernel.decode16to1(
                    queries: q, keys: k, values: v, positions: positions, spec: spec
                )
            }
            let actual = try #require(maybeOut)
            let expected = mgReferenceGQA16to1FP32(queries: q, keys: k, values: v, positions: positions, spec: spec)
            eval(actual, expected)
            #expect(status.splitKVHits == 1 && status.fallbackHits == 0)
            #expect(actual.shape == [batch, qHeads, 1, headDim] && actual.dtype == .float16)
            #expect(!isNaN(actual).any().item(Bool.self) && !isInf(actual).any().item(Bool.self))
            #expect(mgMaxAbsDiff(actual, expected) < 3e-3)
        }
    }

    @Test(
        "All 6 Metal PSO template combinations (D=64/128 x FP16/BF16/FP32) and B=2 ragged keyPositions match FP32 reference",
        arguments: [
            (64, DType.float16), (64, DType.bfloat16), (64, DType.float32),
            (128, DType.float16), (128, DType.bfloat16), (128, DType.float32),
        ]
    )
    func allTemplatesAndBatchedRaggedPositionsMatchReference(headDim: Int, dtype: DType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (batch, qHeads, kvHeads, kvLen) = (2, 32, 2, 37)
        let scale = pow(Float(headDim), -0.5)
        let q = mgDeterministicTensor(shape: [batch, qHeads, 1, headDim], seedOffset: headDim + 11, dtype: dtype)
        let k = mgDeterministicTensor(shape: [batch, kvHeads, kvLen, headDim], seedOffset: headDim + 13, dtype: dtype)
        let v = mgDeterministicTensor(shape: [batch, kvHeads, kvLen, headDim], seedOffset: headDim + 17, dtype: dtype)
        let row0Pos: [Int32] = (0 ..< kvLen).map { $0 < 20 ? Int32(10 + $0) : Int32(-1) }
        let row1Pos: [Int32] = (0 ..< kvLen).map { Int32(50 + $0) }
        let positions = MuseGlimmerGQAPositions(
            queryPositions: MLXArray([Int32(29), Int32(86)]).reshaped([2, 1]),
            keyPositions: MLXArray(row0Pos + row1Pos, [2, kvLen]),
            validKeyLengths: MLXArray([Int32(25), Int32(kvLen)])
        )
        let spec = MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: 16)
        let (maybeOut, status) = MuseGlimmerGQAAttentionKernel.withTelemetryScope {
            MuseGlimmerGQAAttentionKernel.decode16to1(
                queries: q, keys: k, values: v, positions: positions, spec: spec
            )
        }
        let actual = try #require(maybeOut)
        let expected = mgReferenceGQA16to1FP32(queries: q, keys: k, values: v, positions: positions, spec: spec)
        eval(actual, expected)
        let tol: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 3e-3 : 1.5e-2)
        #expect(status.splitKVHits == 1 && status.fallbackHits == 0)
        #expect(actual.dtype == dtype && mgMaxAbsDiff(actual, expected) < tol)
    }

    @Test("All-masked -inf rows, negative keys with NaN KV, <8-elem buffers (DJ-12), and +/-65504 FP16 extremes")
    func adversarialMaskedSmallBuffersAndFP16Extremes() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (qHeads, kvHeads, headDim) = (16, 1, 128)
        let scale = pow(Float(headDim), -0.5)
        let q = mgDeterministicTensor(shape: [1, qHeads, 1, headDim], seedOffset: 41, dtype: .float16)
        let kSmall = mgDeterministicTensor(shape: [1, kvHeads, 5, headDim], seedOffset: 42, dtype: .float16)
        let vSmall = mgDeterministicTensor(shape: [1, kvHeads, 5, headDim], seedOffset: 43, dtype: .float16)

        let maskedCases: [(MuseGlimmerGQAPositions, Int?)] = [
            (MuseGlimmerGQAPositions(queryPositions: MLXArray([Int32(4)]), keyPositions: MLXArray([Int32(0), 1, 2, 3, 4]), validKeyLengths: MLXArray([Int32(0)])), nil),
            (MuseGlimmerGQAPositions(queryPositions: MLXArray([Int32(4)]), keyPositions: MLXArray([Int32(-1), -2, -3, -4, -5]), validKeyLengths: MLXArray([Int32(5)])), 8),
            (MuseGlimmerGQAPositions(queryPositions: MLXArray([Int32(20)]), keyPositions: MLXArray([Int32(0), 1, 2, 3, 4]), validKeyLengths: MLXArray([Int32(5)])), 8),
            (MuseGlimmerGQAPositions(queryPositions: MLXArray([Int32(1)]), keyPositions: MLXArray([Int32(5), 6, 7, 8, 9]), validKeyLengths: MLXArray([Int32(5)])), nil),
            (MuseGlimmerGQAPositions(queryPositions: MLXArray([Int32(4)]), keyPositions: MLXArray([Int32(0), 1, 2, 3, 4]), validKeyLengths: MLXArray([Int32(5)])), 0),
        ]
        for (pos, win) in maskedCases {
            let out = try #require(MuseGlimmerGQAAttentionKernel.decode16to1(
                queries: q, keys: kSmall, values: vSmall, positions: pos,
                spec: MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: win)
            ))
            eval(out)
            #expect(!isNaN(out).any().item(Bool.self) && !isInf(out).any().item(Bool.self))
            #expect(abs(out.asType(.float32)).max().item(Float.self) == 0.0)
        }

        let nanSlot = MLXArray.full([1, kvHeads, 1, headDim], values: MLXArray(Float.nan)).asType(.float16)
        let poisonedK = concatenated([nanSlot, kSmall[0..., 0..., 1 ..< 5, 0...]], axis: 2)
        let poisonedV = concatenated([nanSlot, vSmall[0..., 0..., 1 ..< 5, 0...]], axis: 2)
        let maskedPos = MuseGlimmerGQAPositions(
            queryPositions: MLXArray([Int32(4)]),
            keyPositions: MLXArray([Int32(-1), 1, 2, 3, 4]),
            validKeyLengths: MLXArray([Int32(5)])
        )
        let cleanOut = try #require(MuseGlimmerGQAAttentionKernel.decode16to1(
            queries: q, keys: poisonedK, values: poisonedV, positions: maskedPos,
            spec: MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: 8)
        ))
        let cleanRef = mgReferenceGQA16to1FP32(
            queries: q, keys: poisonedK, values: poisonedV, positions: maskedPos,
            spec: MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: 8)
        )
        eval(cleanOut, cleanRef)
        #expect(!isNaN(cleanOut).any().item(Bool.self) && mgMaxAbsDiff(cleanOut, cleanRef) < 3e-3)

        let extQ = MLXArray.full([1, qHeads, 1, headDim], values: MLXArray(Float(65_504.0))).asType(.float16)
        let extKPos = MLXArray.full([1, kvHeads, 1, headDim], values: MLXArray(Float(65_504.0))).asType(.float16)
        let extKNeg = MLXArray.full([1, kvHeads, 1, headDim], values: MLXArray(Float(-65_504.0))).asType(.float16)
        let extK = concatenated([extKPos, extKNeg], axis: 2)
        let extV = concatenated([extKPos, extKNeg], axis: 2)
        let extPos = MuseGlimmerGQAPositions(
            queryPositions: MLXArray([Int32(1)]),
            keyPositions: MLXArray([Int32(0), 1]),
            validKeyLengths: MLXArray([Int32(2)])
        )
        let extOut = try #require(MuseGlimmerGQAAttentionKernel.decode16to1(
            queries: extQ, keys: extK, values: extV, positions: extPos,
            spec: MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: nil)
        ))
        eval(extOut)
        #expect(!isNaN(extOut).any().item(Bool.self) && !isInf(extOut).any().item(Bool.self))
        #expect(abs(extOut.asType(.float32) - Float(65_504.0)).max().item(Float.self) < 1.0)
    }
}

extension MuseGlimmerAttentionKernelTests {
    @Test("CPU fallback, unsupported shapes/non-16:1 GQA/T>1, and TaskLocal telemetry isolation")
    func cpuFallbackUnsupportedShapesAndTaskLocalTelemetry() throws {
        let q = mgDeterministicTensor(shape: [1, 32, 1, 128], seedOffset: 71, dtype: .float16)
        let k = mgDeterministicTensor(shape: [1, 2, 7, 128], seedOffset: 72, dtype: .float16)
        let v = mgDeterministicTensor(shape: [1, 2, 7, 128], seedOffset: 73, dtype: .float16)
        let pos = MuseGlimmerGQAPositions(
            queryPositions: MLXArray([Int32(6)]),
            keyPositions: MLXArray(Int32(0) ..< Int32(7)),
            validKeyLengths: MLXArray([Int32(7)])
        )
        let spec = MuseGlimmerGQAAttentionSpec(scale: pow(Float(128), -0.5), windowSize: nil)

        let (cpuResult, cpuStatus) = MuseGlimmerGQAAttentionKernel.withTelemetryScope {
            Device.withDefaultDevice(.cpu) {
                MuseGlimmerGQAAttentionKernel.decode16to1(queries: q, keys: k, values: v, positions: pos, spec: spec)
            }
        }
        #expect(cpuResult == nil && cpuStatus.splitKVHits == 0 && cpuStatus.fallbackHits == 1)

        let (_, outerStatus) = MuseGlimmerGQAAttentionKernel.withTelemetryScope {
            let non16 = MuseGlimmerGQAAttentionKernel.decode16to1(
                queries: mgDeterministicTensor(shape: [1, 4, 1, 128], seedOffset: 1, dtype: .float16),
                keys: k, values: v, positions: pos, spec: spec
            )
            let multiT = MuseGlimmerGQAAttentionKernel.decode16to1(
                queries: mgDeterministicTensor(shape: [1, 32, 2, 128], seedOffset: 2, dtype: .float16),
                keys: k, values: v, positions: pos, spec: spec
            )
            let badDim = MuseGlimmerGQAAttentionKernel.decode16to1(
                queries: mgDeterministicTensor(shape: [1, 32, 1, 16], seedOffset: 3, dtype: .float16),
                keys: mgDeterministicTensor(shape: [1, 2, 7, 16], seedOffset: 4, dtype: .float16),
                values: mgDeterministicTensor(shape: [1, 2, 7, 16], seedOffset: 5, dtype: .float16),
                positions: pos, spec: spec
            )
            let badWin = MuseGlimmerGQAAttentionKernel.decode16to1(
                queries: q, keys: k, values: v, positions: pos,
                spec: MuseGlimmerGQAAttentionSpec(scale: spec.scale, windowSize: -1)
            )
            let (_, innerStatus) = MuseGlimmerGQAAttentionKernel.withTelemetryScope {
                _ = MuseGlimmerGQAAttentionKernel.decode16to1(queries: q, keys: k, values: v, positions: pos, spec: spec)
            }
            #expect(non16 == nil && multiT == nil && badDim == nil && badWin == nil)
            if Device.defaultDevice() == .gpu {
                #expect(innerStatus.splitKVHits == 1 && innerStatus.fallbackHits == 0)
            } else {
                #expect(innerStatus.splitKVHits == 0 && innerStatus.fallbackHits == 1)
            }
        }
        #expect(outerStatus.splitKVHits == 0 && outerStatus.fallbackHits == 4)
    }

    @Test("attendWithCacheUpdate drives single-append 16:1 Split-KV decode on MuseGlimmerSWACache and KVCacheSimple")
    func attendWithCacheUpdateSingleAppendParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (qHeads, kvHeads, headDim, window) = (32, 2, 128, 8)
        let scale = pow(Float(headDim), -0.5)
        let swa = MuseGlimmerSWACache(window: window, maxVerifyTokens: 4)
        let simple = KVCacheSimple()
        var allK: [MLXArray] = []
        var allV: [MLXArray] = []
        let (_, status) = MuseGlimmerGQAAttentionKernel.withTelemetryScope {
            for step in 0 ..< 16 {
                let q = mgDeterministicTensor(shape: [1, qHeads, 1, headDim], seedOffset: step * 3 + 1, dtype: .float16)
                let k = mgDeterministicTensor(shape: [1, kvHeads, 1, headDim], seedOffset: step * 3 + 2, dtype: .float16)
                let v = mgDeterministicTensor(shape: [1, kvHeads, 1, headDim], seedOffset: step * 3 + 3, dtype: .float16)
                allK.append(k)
                allV.append(v)
                let catK = concatenated(allK, axis: 2)
                let catV = concatenated(allV, axis: 2)
                let refPos = MuseGlimmerGQAPositions(
                    queryPositions: MLXArray([Int32(step)]),
                    keyPositions: MLXArray(Int32(0) ..< Int32(step + 1)),
                    validKeyLengths: MLXArray([Int32(step + 1)])
                )
                let swaOut = MuseGlimmerGQAAttentionKernel.attendWithCacheUpdate(
                    queries: q, keys: k, values: v, cache: swa,
                    spec: MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: window), mask: .none
                )
                let swaRef = mgReferenceGQA16to1FP32(
                    queries: q, keys: catK, values: catV, positions: refPos,
                    spec: MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: window)
                )
                let fullOut = MuseGlimmerGQAAttentionKernel.attendWithCacheUpdate(
                    queries: q, keys: k, values: v, cache: simple,
                    spec: MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: nil), mask: .none
                )
                let fullRef = mgReferenceGQA16to1FP32(
                    queries: q, keys: catK, values: catV, positions: refPos,
                    spec: MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: nil)
                )
                eval(swaOut, swaRef, fullOut, fullRef)
                #expect(swa.offset == step + 1 && simple.offset == step + 1)
                #expect(mgMaxAbsDiff(swaOut, swaRef) < 3e-3)
                #expect(mgMaxAbsDiff(fullOut, fullRef) < 3e-3)
            }
        }
        #expect(swa.fastDecodeHits == 16 && status.splitKVHits == 32 && status.fallbackHits == 0)
    }
}

@Suite("Muse Glimmer SWA union verify, quantized KV factory, DJ-25 restore, and DJ-21 isolation (#1780)", .serialized)
struct MuseGlimmerSWACacheTests {
    private static func makeD64Config() throws -> MuseGlimmerTextConfiguration {
        let json = """
            {"model_type":"muse_glimmer_text","hidden_size":128,"num_hidden_layers":2,"intermediate_size":256,
             "num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"vocab_size":256,
             "sliding_window":8,"qk_scale_factor":3.87,"output_multiplier":0.19611613,
             "final_logit_softcapping":20.0,"rms_norm_eps":1e-5,"post_norm_eps":1e-8,
             "layer_types":["sliding_attention","full_attention"],
             "layer_rope_theta":[500000.0,0.0],"tie_word_embeddings":false}
            """
        return try MuseGlimmerTextConfiguration.decodeFlexible(from: Data(json.utf8))
    }

    private static func makeMixedMuseCaches(
        config: MuseGlimmerTextConfiguration, maxVerifyTokens: Int
    ) -> [any KVCache] {
        config.layerTypes.map { layerType -> any KVCache in
            if layerType == "sliding_attention" {
                return MuseGlimmerSWACache(window: config.slidingWindow, maxVerifyTokens: maxVerifyTokens)
            }
            return KVCacheSimple()
        }
    }

    private static func assertMixedCachesAndLogitsMatch(
        model: MuseGlimmerTextModel,
        actualCaches: [any KVCache],
        refCaches: [any KVCache],
        nextToken: MLXArray
    ) throws {
        for (lhs, rhs) in zip(actualCaches, refCaches) {
            #expect(lhs.offset == rhs.offset)
            if let lSWA = lhs as? MuseGlimmerSWACache, let rSWA = rhs as? MuseGlimmerSWACache {
                let (lk, lv) = try #require(lSWA.chronologicalWindowKV())
                let (rk, rv) = try #require(rSWA.chronologicalWindowKV())
                eval(lk, lv, rk, rv)
                #expect(lk.shape == rk.shape && lv.shape == rv.shape)
                #expect(mgMaxAbsDiff(lk, rk) <= 1e-5 && mgMaxAbsDiff(lv, rv) <= 1e-5)
            } else {
                #expect(lhs.state.count == rhs.state.count)
                for (la, ra) in zip(lhs.state, rhs.state) {
                    eval(la, ra)
                    #expect(la.shape == ra.shape && mgMaxAbsDiff(la, ra) <= 1e-5)
                }
            }
        }
        let actualNext = model(nextToken, cache: actualCaches)
        let refNext = model(nextToken, cache: refCaches)
        eval(actualNext, refNext)
        #expect(mgMaxAbsDiff(actualNext, refNext) <= 1e-4)
        #expect(argMax(actualNext, axis: -1).asArray(Int.self) == argMax(refNext, axis: -1).asArray(Int.self))
    }

    @Test("SWA ring wrap-around (W=8, T=4 -> union 11) with full and partial speculative reject matches sequential logits and KV")
    func swaRingWrapUnionElevenAndSpeculativeRejectParity() throws {
        let model = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        model.train(false)
        let directSWA = MuseGlimmerSWACache(window: 8, maxVerifyTokens: 4)
        for step in 0 ..< 12 {
            let kv = mgDeterministicTensor(shape: [1, 2, 1, 16], seedOffset: step + 1, dtype: .float32)
            _ = directSWA.update(keys: kv, values: kv)
        }
        #expect(directSWA.beginVerify(maxTokens: 4))
        let draftKV = mgDeterministicTensor(shape: [1, 2, 4, 16], seedOffset: 99, dtype: .float32)
        let (unionK, unionV) = directSWA.update(keys: draftKV, values: draftKV)
        eval(unionK, unionV)
        #expect(unionK.dim(2) == 11 && unionV.dim(2) == 11)
        #expect(directSWA.rollbackVerify() && directSWA.offset == 12)

        let prompt = MLXArray((0 ..< 12).map { Int32(3 + $0 * 5) }, [1, 12])
        let verifyChunk = MLXArray([Int32(91), 92, 93, 94], [1, 4])
        let nextToken = MLXArray([Int32(107)], [1, 1])
        for retain in [0, 1, 2, 3, 4] {
            let staged = Self.makeMixedMuseCaches(config: model.configuration, maxVerifyTokens: 4)
            eval(model(prompt, cache: staged))
            let storage = KVCacheStorage(staged)
            let round = try #require(storage.beginRound(maximumPositions: 4))
            eval(model(verifyChunk, cache: round.caches))
            if retain == 0 {
                _ = storage.rollback(round)
            } else {
                _ = storage.commit(round, retaining: retain)
            }
            let sequential = Self.makeMixedMuseCaches(config: model.configuration, maxVerifyTokens: 4)
            eval(model(prompt, cache: sequential))
            for i in 0 ..< retain {
                eval(model(verifyChunk[0..., i ..< (i + 1)], cache: sequential))
            }
            try Self.assertMixedCachesAndLogitsMatch(
                model: model, actualCaches: staged, refCaches: sequential, nextToken: nextToken
            )
        }
    }

    @Test("MuseGlimmerKVCacheFactory routes FP8, KIVI-2, Affine 4/8-bit with live flush, copy() isolation, and DJ-25 dual-order restore")
    func factoryQuantizedFlushIndependentCopyAndDualOrderRestore() throws {
        let cfg = try Self.makeD64Config()
        let model = withRandomState(MLXRandom.RandomState(seed: 1780)) { MuseGlimmerTextModel(cfg) }
        try model.prepare()
        model.train(false)
        eval(model)

        let defaultCaches = try MuseGlimmerKVCacheFactory.makeCaches(configuration: cfg, parameters: nil)
        #expect(defaultCaches[0] is MuseGlimmerSWACache && type(of: defaultCaches[1]) == KVCacheSimple.self)

        let fp8E4 = try MuseGlimmerKVCacheFactory.makeCaches(configuration: cfg, parameters: GenerateParameters(kvScheme: "fp8_e4m3"))
        let fp8E5 = try MuseGlimmerKVCacheFactory.makeCaches(configuration: cfg, parameters: GenerateParameters(kvScheme: "fp8_e5m2"))
        let kivi = try MuseGlimmerKVCacheFactory.makeCaches(configuration: cfg, parameters: GenerateParameters(kvScheme: "kivi2"))
        let aff4 = try MuseGlimmerKVCacheFactory.makeCaches(configuration: cfg, parameters: GenerateParameters(kvBits: 4))
        let aff8 = try MuseGlimmerKVCacheFactory.makeCaches(
            configuration: cfg, parameters: GenerateParameters(kvCache: KVCacheConfiguration(strategy: .affine(.eightBit)))
        )
        let capped = try MuseGlimmerKVCacheFactory.makeCaches(configuration: cfg, parameters: GenerateParameters(maxKVSize: 16))
        #expect((fp8E4[1] as? FP8PagedKVCache)?.format == .e4m3fn)
        #expect((fp8E5[1] as? FP8PagedKVCache)?.format == .e5m2)
        #expect(kivi[1] is KIVI2BitKVCache)
        #expect((aff4[1] as? QuantizedKVCache)?.bits == 4)
        #expect((aff8[1] as? QuantizedKVCache)?.bits == 8)
        #expect(capped.allSatisfy { $0 is RotatingKVCache })

        let prefill = MLXArray((0 ..< 64).map { Int32(1 + ($0 * 7) % 250) }, [1, 64])
        let step = MLXArray([Int32(19)], [1, 1])
        for caches in [fp8E4, fp8E5, kivi, aff4, aff8] {
            eval(model(prefill, cache: caches))
            let logits = model(step, cache: caches)
            eval(logits)
            #expect(caches[0].offset == 65 && caches[1].offset == 65)
            #expect(!isNaN(logits).any().item(Bool.self) && !isInf(logits).any().item(Bool.self))
        }
        #expect(((try #require(fp8E4[1] as? FP8PagedKVCache)).seqLens.first ?? 0) > 0)
        #expect((try #require(kivi[1] as? KIVI2BitKVCache)).quantizedTokenCount > 0)
        #expect(throws: KVCacheConfigurationError.self) {
            _ = try MuseGlimmerKVCacheFactory.makeCaches(configuration: cfg, parameters: GenerateParameters(maxKVSize: 0))
        }
        try Self.verifyCopyAndDualOrderRestore()
    }
}

extension MuseGlimmerSWACacheTests {
    private static func verifyCopyAndDualOrderRestore() throws {
        let src = MuseGlimmerSWACache(window: 8, maxVerifyTokens: 4)
        for step in 0 ..< 15 {
            let k = mgDeterministicTensor(shape: [1, 2, 1, 16], seedOffset: step + 101, dtype: .float32)
            let v = mgDeterministicTensor(shape: [1, 2, 1, 16], seedOffset: step + 201, dtype: .float32)
            _ = src.update(keys: k, values: v)
        }
        let origState = src.state.map { contiguous($0) }
        let origMeta = src.metaState
        let origPos = src.keyPositions.asArray(Int32.self)
        eval(origState)

        let copy = try #require(src.copy() as? MuseGlimmerSWACache)
        let extra = mgDeterministicTensor(shape: [1, 2, 2, 16], seedOffset: 333, dtype: .float32)
        _ = copy.update(keys: extra, values: extra)
        #expect(copy.offset == 17 && src.offset == 15)
        #expect(src.keyPositions.asArray(Int32.self) == origPos)
        #expect(mgMaxAbsDiff(src.state[0], origState[0]) == 0 && mgMaxAbsDiff(src.state[1], origState[1]) == 0)

        let orderA = MuseGlimmerSWACache(window: 8, maxVerifyTokens: 4)
        orderA.state = origState
        orderA.metaState = origMeta

        let orderB = MuseGlimmerSWACache(window: 8, maxVerifyTokens: 4)
        orderB.metaState = origMeta
        orderB.state = origState

        for restored in [orderA, orderB] {
            #expect(restored.offset == 15 && restored.retainedKeyCount == 12)
            #expect(restored.keyPositions.asArray(Int32.self) == Array(Int32(3) ..< Int32(15)))
            #expect(mgMaxAbsDiff(restored.state[0], origState[0]) == 0 && mgMaxAbsDiff(restored.state[1], origState[1]) == 0)
        }

        let badMeta = ["muse_glimmer_swa_v1", "8", "4", "15", "5"]
        let beforeReject = orderA.rejectedMutationCount
        orderA.metaState = badMeta
        orderA.state = origState
        #expect(orderA.offset == 15 && orderA.rejectedMutationCount > beforeReject)
        #expect(mgMaxAbsDiff(orderA.state[0], origState[0]) == 0)

        let exactCap = MuseGlimmerSWACache(window: 8, maxVerifyTokens: 4)
        exactCap.state = origState
        exactCap.metaState = ["muse_glimmer_swa_v1", "8", "4", "12", "12"]
        let oneStep = mgDeterministicTensor(shape: [1, 2, 1, 16], seedOffset: 444, dtype: .float32)
        _ = exactCap.update(keys: oneStep, values: oneStep)
        #expect(exactCap.trim(4) == 4 && exactCap.activeScanLength == 12 && exactCap.offset == 9)

        let emptySrc = MuseGlimmerSWACache(window: 8, maxVerifyTokens: 4)
        let emptyA = MuseGlimmerSWACache(window: 8, maxVerifyTokens: 4)
        emptyA.state = emptySrc.state
        emptyA.metaState = emptySrc.metaState
        let emptyB = MuseGlimmerSWACache(window: 8, maxVerifyTokens: 4)
        emptyB.metaState = emptySrc.metaState
        emptyB.state = emptySrc.state
        #expect(emptyA.offset == 0 && emptyA.state.isEmpty && emptyB.offset == 0 && emptyB.state.isEmpty)
    }

    @Test("Pre-mutation rejection leaves state untouched whenever rollback is unavailable or bounds are exceeded")
    func preMutationRejectionWhenRollbackUnavailable() throws {
        let noSlack = MuseGlimmerSWACache(window: 8, maxVerifyTokens: 0)
        for step in 0 ..< 10 {
            let kv = mgDeterministicTensor(shape: [1, 2, 1, 16], seedOffset: step + 50, dtype: .float32)
            _ = noSlack.update(keys: kv, values: kv)
        }
        let snapK = contiguous(noSlack.state[0])
        let snapV = contiguous(noSlack.state[1])
        let snapPos = noSlack.keyPositions.asArray(Int32.self)
        eval(snapK, snapV)

        #expect(!noSlack.isTrimmable && !noSlack.isTrimmable(after: 1) && !noSlack.canBeginVerify(maxTokens: 1))
        #expect(KVCacheStorage([noSlack]).beginRound(maximumPositions: 1) == nil)
        #expect(!noSlack.beginVerify(maxTokens: 1))
        #expect(noSlack.trim(1) == 0)
        #expect(noSlack.offset == 10 && noSlack.keyPositions.asArray(Int32.self) == snapPos)
        #expect(mgMaxAbsDiff(noSlack.state[0], snapK) == 0 && mgMaxAbsDiff(noSlack.state[1], snapV) == 0)
        #expect(noSlack.rejectedMutationCount >= 2)

        let bounded = MuseGlimmerSWACache(window: 8, maxVerifyTokens: 4)
        for step in 0 ..< 12 {
            let kv = mgDeterministicTensor(shape: [1, 2, 1, 16], seedOffset: step + 80, dtype: .float32)
            _ = bounded.update(keys: kv, values: kv)
        }
        let bK = contiguous(bounded.state[0])
        eval(bK)
        #expect(KVCacheStorage([bounded]).beginRound(maximumPositions: 5) == nil)
        #expect(!bounded.beginVerify(maxTokens: 5) && bounded.trim(13) == 0)
        #expect(bounded.offset == 12 && mgMaxAbsDiff(bounded.state[0], bK) == 0)

        #expect(bounded.beginVerify(maxTokens: 2))
        #expect(!bounded.beginVerify(maxTokens: 1))
        let tooWide = mgDeterministicTensor(shape: [1, 2, 3, 16], seedOffset: 900, dtype: .float32)
        _ = bounded.update(keys: tooWide, values: tooWide)
        #expect(bounded.offset == 12 && bounded.verifyWrittenTokens == 0)
        #expect(!bounded.commitVerify(retaining: 1))
        #expect(bounded.rollbackVerify() && !bounded.isVerifying && bounded.offset == 12)
        #expect(!bounded.rollbackVerify())

        let wrongBatch = mgDeterministicTensor(shape: [2, 2, 1, 16], seedOffset: 901, dtype: .float32)
        _ = bounded.update(keys: wrongBatch, values: wrongBatch)
        #expect(bounded.offset == 12 && mgMaxAbsDiff(bounded.state[0], bK) == 0)
    }
}

extension MuseGlimmerSWACacheTests {
    @Test("Combined PrefixCache + Speculative + ThinkingBudget + 2-secret cross-prompt isolation (DJ-21, zero bleed)")
    func combinedPrefixCacheSpeculativeThinkingBudgetAndTwoSecretIsolation() throws {
        let model = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        model.train(false)
        let tokenizer = ThinkTokenizer()
        let reasoning = QwenReasoningProtocol.tagged
        let budget = try ThinkingBudgetConfiguration(
            maximumTokenCount: 3,
            minimumAnswerTokenCount: 4,
            transitionOverride: ReasoningBudgetTransition(beforeEndDelimiter: "\n")
        )
        let components = try GenerationComponents()
            .applyingThinkingBudget(budget, reasoning: reasoning, tokenizer: tokenizer)
        let params = GenerateParameters(maxTokens: 20, temperature: 0)

        let shared = [10, 20, 30, 40, 50, 60]
        let prefixA = shared + [101, 102, 103, 104]
        let prefixB = shared + [201, 202, 203, 204]
        let promptA = prefixA + [70, 80, ThinkTokenizer.open]
        let promptB = prefixB + [71, 81, ThinkTokenizer.open]

        func makeStockCaches() throws -> [any KVCache] {
            try model.configuration.layerTypes.map {
                try makeHybridAttentionKVCache(
                    parameters: nil, slidingWindow: model.configuration.slidingWindow, usesSlidingWindow: $0 == "sliding_attention"
                )
            }
        }

        var tree = PromptCacheTree(byteBudget: ByteCount(32 * 1024 * 1024))
        for (ns, prefix) in [("secret-a", prefixA), ("secret-b", prefixB)] {
            let warm = try makeStockCaches()
            _ = model(LMInput.Text(tokens: MLXArray(prefix.map(Int32.init))[.newAxis, 0...]), cache: warm, state: nil)
            eval(warm.flatMap { $0.innerState() })
            tree.store(ns, tokens: prefix, cache: PromptCache(warm))
        }

        if let _ = tree.lease("secret-a", for: promptB) {
            Issue.record("Expected no cross-prompt lease for secret-a on promptB")
        }
        if let _ = tree.lease("secret-b", for: promptA) {
            Issue.record("Expected no cross-prompt lease for secret-b on promptA")
        }

        var coldOutputs: [[Int]] = []
        for (ns, prompt, expectedReuse) in [("secret-a", promptA, prefixA.count), ("secret-b", promptB, prefixB.count)] {
            let coldIter = try ProbedTokenIterator(
                input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
                model: model, cache: try makeStockCaches(), parameters: params, components: components
            )
            let coldTokens = Array(coldIter)
            coldOutputs.append(coldTokens)

            guard let lease = tree.lease(ns, for: prompt) else {
                Issue.record("Expected prompt cache lease for \(ns)")
                return
            }
            #expect(lease.reusedTokens == expectedReuse)
            let suffix = Array(prompt[lease.reusedTokens...])
            let anchored = components.logitProcessor(parameters: params).map {
                PromptAnchoredProcessor(base: $0, prompt: MLXArray(prompt.map(Int32.init)))
            }
            let specIter = try PromptLookupTokenIterator(
                prompt: PromptLookupTokenIterator.Prompt(
                    input: LMInput(tokens: MLXArray(suffix.map(Int32.init))), history: prompt
                ),
                model: model, cache: lease.cache.layers, state: lease.cache.state,
                decoding: DecodingSettings(processor: anchored, parameters: params),
                lookup: LookupOptions(speculative: true)
            )
            let warmSpecTokens = Array(specIter)
            #expect(warmSpecTokens == coldTokens)
            #expect(warmSpecTokens.contains(ThinkTokenizer.close))
            let closeIdx = try #require(warmSpecTokens.firstIndex(of: ThinkTokenizer.close))
            #expect(closeIdx <= 12)
        }
        #expect(coldOutputs[0] != coldOutputs[1])
        try Self.verifySWABranchIsolation(model: model, shared: shared, promptA: promptA, promptB: promptB)
    }

    private static func verifySWABranchIsolation(
        model: MuseGlimmerTextModel, shared: [Int], promptA: [Int], promptB: [Int]
    ) throws {
        let base = makeMixedMuseCaches(config: model.configuration, maxVerifyTokens: 4)
        eval(model(MLXArray(shared.map(Int32.init), [1, shared.count]), cache: base))
        let branchA = base.map { $0.copy() }
        let branchB = base.map { $0.copy() }

        let suffixA = Array(promptA.dropFirst(shared.count))
        let suffixB = Array(promptB.dropFirst(shared.count))
        eval(model(MLXArray(suffixA.map(Int32.init), [1, suffixA.count]), cache: branchA))
        let storageA = KVCacheStorage(branchA)
        let roundA = try #require(storageA.beginRound(maximumPositions: 4))
        eval(model(MLXArray([Int32(150), 151, 152, 153], [1, 4]), cache: roundA.caches))
        _ = storageA.rollback(roundA)

        eval(model(MLXArray(suffixB.map(Int32.init), [1, suffixB.count]), cache: branchB))
        let coldB = makeMixedMuseCaches(config: model.configuration, maxVerifyTokens: 4)
        eval(model(MLXArray(promptB.map(Int32.init), [1, promptB.count]), cache: coldB))
        let probe = MLXArray([Int32(42)], [1, 1])
        try assertMixedCachesAndLogitsMatch(model: model, actualCaches: branchB, refCaches: coldB, nextToken: probe)
    }
}

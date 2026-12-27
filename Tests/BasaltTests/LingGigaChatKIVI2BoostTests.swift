import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Ling-3.0 (BailingHybrid) compiled decode, fused router, and DJ-13 invalidation (#228)", .serialized)
struct BailingHybridBoostTests {
    struct RouterCase: Sendable {
        let experts, nGroup, topkGroup, topK, rows: Int
        let normProb, useBias: Bool
        let scale: Float
        let dtype: DType
    }

    static let routerCases: [RouterCase] = [
        RouterCase(experts: 128, nGroup: 8, topkGroup: 4, topK: 8, rows: 1, normProb: true, useBias: true, scale: 2.5, dtype: .float32),
        RouterCase(experts: 128, nGroup: 8, topkGroup: 4, topK: 8, rows: 7, normProb: true, useBias: true, scale: 2.5, dtype: .bfloat16),
        RouterCase(experts: 8, nGroup: 4, topkGroup: 2, topK: 2, rows: 3, normProb: true, useBias: true, scale: 2.5, dtype: .float32),
        RouterCase(experts: 4, nGroup: 2, topkGroup: 1, topK: 2, rows: 1, normProb: true, useBias: false, scale: 1.0, dtype: .float32),
        RouterCase(experts: 16, nGroup: 1, topkGroup: 1, topK: 4, rows: 2, normProb: false, useBias: true, scale: 1.5, dtype: .float16),
    ]

    @Test("BailingHybridMoERouterKernel matches routeOps across Ling-3.0 128-expert 8-group, small E<8, ties, and NaN",
          arguments: routerCases)
    func bailingRouterKernelParity(spec: RouterCase) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let cfg = BailingHybridRouter.Config(
            topK: spec.topK, nGroup: spec.nGroup, topkGroup: spec.topkGroup,
            normTopkProb: spec.normProb, routedScalingFactor: spec.scale, enableExpertBias: spec.useBias
        )
        let (logits, bias) = withRandomState(MLXRandom.RandomState(seed: 2903)) {
            (
                MLXRandom.normal([1, spec.rows, spec.experts]).asType(spec.dtype),
                spec.useBias ? (MLXRandom.normal([spec.experts]) * 0.25).asType(spec.dtype) : nil as MLXArray?
            )
        }
        #expect(BailingHybridMoERouterKernel.canUse(logits: logits, expertBias: bias, config: cfg, expertMask: nil))
        let got = BailingHybridMoERouterKernel.run(logits: logits, expertBias: bias, config: cfg)
        let ref = BailingHybridRouter.routeOps(logits: logits, expertBias: bias, config: cfg)
        eval(got.indices, got.weights, ref.indices, ref.weights)
        #expect(got.indices.asArray(Int32.self) == ref.indices.asArray(Int32.self))
        let wGap = abs(got.weights - ref.weights).max().item(Float.self)
        #expect(wGap < 1e-4, "spec=\(spec) wGap=\(wGap)")
    }

    @Test("BailingHybridMoERouterKernel aligns grouped tie-breaking with routeOps, never reselects dropped groups on partial NaN, and guards extreme values (H6)")
    func bailingRouterTiesAndNaNGuard() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let cfg = BailingHybridRouter.Config(
            topK: 3, nGroup: 2, topkGroup: 1, normTopkProb: true, routedScalingFactor: 2.0, enableExpertBias: false
        )
        let tied = MLXArray([Float](repeating: 0.5, count: 8), [1, 1, 8])
        let tiedFast = BailingHybridMoERouterKernel.run(logits: tied, expertBias: nil, config: cfg)
        let tiedRef = BailingHybridRouter.routeOps(logits: tied, expertBias: nil, config: cfg)
        eval(tiedFast.indices, tiedFast.weights, tiedRef.indices, tiedRef.weights)
        #expect(tiedFast.indices.asArray(Int32.self) == [0, 1, 2])
        #expect(tiedRef.indices.asArray(Int32.self) == [0, 1, 2])
        #expect(abs(tiedFast.weights - tiedRef.weights).max().item(Float.self) < 1e-5)

        let partialNaN = MLXArray([Float(-1.0), -1.0, -1.0, -1.0, 4.0, 3.0, .nan, .nan], [1, 1, 8])
        let partialOut = BailingHybridMoERouterKernel.run(logits: partialNaN, expertBias: nil, config: cfg)
        eval(partialOut.indices, partialOut.weights)
        let partialIdxs = partialOut.indices.asArray(Int32.self)
        let partialWeights = partialOut.weights.asArray(Float.self)
        #expect(partialIdxs == [4, 5, 6])
        try #require(partialWeights.count == 3)
        #expect(partialWeights.allSatisfy { $0.isFinite })
        #expect(partialWeights[2] == 0)

        let allNaN = MLXArray([Float](repeating: .nan, count: 8), [1, 1, 8])
        let nanOut = BailingHybridMoERouterKernel.run(logits: allNaN, expertBias: nil, config: cfg)
        eval(nanOut.indices, nanOut.weights)
        let idxs = nanOut.indices.asArray(Int32.self)
        #expect(idxs.count == 3 && idxs.allSatisfy { $0 >= 0 && $0 < 8 })

        let extreme = MLXArray([Float(65504), -65504, .infinity, -.infinity, 100, -100, 0, 1], [1, 1, 8])
        let extOut = BailingHybridMoERouterKernel.run(logits: extreme, expertBias: nil, config: cfg)
        eval(extOut.indices, extOut.weights)
        #expect(extOut.weights.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test("Quantized TinyModel bailingHybrid prepared compiled decode matches independent unfused reference and invalidates on updates (M4, DJ-13)")
    func bailingHybridCompiledDecodeAndInvalidation() throws {
        let fast = try BailingHybridIntegrationTests.makePackedTinyModel()
        let ref = try BailingHybridIntegrationTests.makePackedTinyModel()
        let refWeights = Dictionary(uniqueKeysWithValues: fast.parameters().flattened())
        try ref.update(parameters: ModuleParameters.unflattened(refWeights), verify: .all)
        fast.train(false)
        ref.train(true)
        try fast.prepare()
        eval(fast, ref)

        let tokens = BailingHybridIntegrationTests.sequenceTokens
        let refFull = ref(MLXArray(tokens)[.newAxis], cache: nil).asType(.float32)

        let caches = try fast.newCache(parameters: nil)
        let prefillLen = 8
        var parts: [MLXArray] = [fast(MLXArray(Array(tokens.prefix(prefillLen)))[.newAxis], cache: caches).asType(.float32)]
        for idx in prefillLen ..< tokens.count {
            parts.append(fast(MLXArray([tokens[idx]])[.newAxis], cache: caches).asType(.float32))
        }
        let stepped = concatenated(parts, axis: 1)
        eval(refFull, stepped)
        let compiledCount = fast.model.layers.reduce(0) { $0 + $1.compiledDecodeExecutions }
        #expect(compiledCount >= fast.model.layers.count * (tokens.count - prefillLen))
        let gap = abs(stepped - refFull).max().item(Float.self)
        #expect(gap < 1e-2, "fast compiled vs unfused ref gap \(gap)")
        #expect(argMax(stepped, axis: -1).asArray(Int32.self) == argMax(refFull, axis: -1).asArray(Int32.self))

        let prompt = MLXArray(Array(tokens.prefix(6)))[.newAxis]
        let tok = MLXArray([Int32(9)])[.newAxis]
        let cacheBefore = try fast.newCache(parameters: nil)
        _ = fast(prompt, cache: cacheBefore)
        let logitsBefore = fast(tok, cache: cacheBefore).asType(.float32)
        eval(logitsBefore)

        let gateWeight = try #require(
            Dictionary(fast.parameters().flattened(), uniquingKeysWith: { first, _ in first })["model.layers.1.mlp.gate.weight"]
        )
        let bumped = gateWeight + MLXArray(Float(0.5), dtype: gateWeight.dtype)
        try fast.update(
            parameters: ModuleParameters.unflattened([("model.layers.1.mlp.gate.weight", bumped)]),
            verify: .noUnusedKeys
        )
        let cacheAfter = try fast.newCache(parameters: nil)
        _ = fast(prompt, cache: cacheAfter)
        let logitsAfter = fast(tok, cache: cacheAfter).asType(.float32)
        eval(logitsAfter)
        #expect(abs(logitsAfter - logitsBefore).max().item(Float.self) > 1e-3)
    }
}

@Suite("GigaChat3.1 (BasaltDeepseekV3) switch gate-up fusion and DJ-13 invalidation (#228)", .serialized)
struct GigaChat31BoostTests {
    private static func makeQuantizedPair() throws -> (fast: BasaltDeepseekV3Model, unfused: BasaltDeepseekV3Model) {
        let configData = try LatentMLA.config(.quantizedPerHead)
        let stock = try LatentMLA.model(.quantizedPerHead)
        let cfg = try JSONDecoder.json5().decode(BasaltDeepseekV3Configuration.self, from: configData)
        let fast = BasaltDeepseekV3Model(cfg)
        let unfused = BasaltDeepseekV3Model(cfg)
        let weights = Dictionary(uniqueKeysWithValues: stock.parameters().flattened())
        let sanitized = fast.sanitize(weights: weights)
        _ = unfused.sanitize(weights: weights)
        for m in [fast, unfused] {
            quantize(model: m, groupSize: 32, bits: 4, mode: .affine) { path, _ in
                sanitized["\(path).scales"] != nil
            }
            try m.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
            for layer in m.model.layers {
                if let moe = layer.mlp as? BasaltDeepseekV3MoE {
                    quantize(model: moe.switchMLP, groupSize: 32, bits: 4, mode: .affine) { _, module in
                        module is SwitchLinear && !(module is QuantizedSwitchLinear)
                    }
                }
            }
        }
        let sharedWeights = Dictionary(uniqueKeysWithValues: fast.parameters().flattened())
        try unfused.update(parameters: ModuleParameters.unflattened(sharedWeights), verify: .all)
        fast.train(false)
        unfused.train(true)
        try fast.prepare()
        eval(fast, unfused)
        return (fast, unfused)
    }

    @Test("BasaltDeepseekV3Model fuses quantized switch_mlp gate_up_proj, matches independent unfused reference, and invalidates on update (M4, DJ-13)")
    func switchGateUpFusionAndInvalidation() throws {
        let (fast, unfused) = try Self.makeQuantizedPair()

        let moeLayerIdx = try #require((0 ..< fast.model.layers.count).first { fast.model.layers[$0].mlp is BasaltDeepseekV3MoE })
        let moe = try #require(fast.model.layers[moeLayerIdx].mlp as? BasaltDeepseekV3MoE)
        #expect(!moe.switchMLP.fusedTraceState.isEmpty)
        #expect(fast.model.layers[moeLayerIdx].prepareFusedPacks() == false)

        let tokens = LatentMLA.prompt(14)
        let refFull = unfused(MLXArray(tokens)[.newAxis], cache: nil).asType(.float32)
        let parityCache = try fast.newCache(parameters: nil)
        var parts: [MLXArray] = [fast(MLXArray(Array(tokens.prefix(8)))[.newAxis], cache: parityCache).asType(.float32)]
        for idx in 8 ..< tokens.count {
            parts.append(fast(MLXArray([tokens[idx]])[.newAxis], cache: parityCache).asType(.float32))
        }
        let stepped = concatenated(parts, axis: 1)
        eval(refFull, stepped)
        let compiledCount = fast.model.layers.reduce(0) { $0 + $1.compiledDecodeExecutions }
        #expect(compiledCount >= fast.model.layers.count * (tokens.count - 8))
        #expect(abs(stepped - refFull).max().item(Float.self) < 1e-2)
        #expect(argMax(stepped, axis: -1).asArray(Int32.self) == argMax(refFull, axis: -1).asArray(Int32.self))

        let prompt = MLXArray(LatentMLA.prompt(10))[.newAxis]
        let tok = MLXArray([Int32(7)])[.newAxis]
        let cacheA = try fast.newCache(parameters: nil)
        _ = fast(prompt, cache: cacheA)
        let before = fast(tok, cache: cacheA).asType(.float32)
        eval(before)

        let key = "model.layers.\(moeLayerIdx).mlp.switch_mlp.gate_proj.scales"
        let origScales = try #require(
            Dictionary(fast.parameters().flattened(), uniquingKeysWith: { first, _ in first })[key]
        )
        let bumped = origScales * MLXArray(Float(2.0), dtype: origScales.dtype)
        try fast.update(parameters: ModuleParameters.unflattened([(key, bumped)]), verify: .noUnusedKeys)

        let cacheB = try fast.newCache(parameters: nil)
        _ = fast(prompt, cache: cacheB)
        let after = fast(tok, cache: cacheB).asType(.float32)
        eval(after)
        #expect(abs(after - before).max().item(Float.self) > 1e-3)
    }
}

@Suite("KIVI-2 Metal quantize kernel, GQA vec4 Split-KV decode, and CoW pool parity (#228, DJ-25)", .serialized)
struct KIVI2BoostTests {
    private static func relError(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = a.asType(.float32) - b.asType(.float32)
        let denom = sqrt(sum(b.asType(.float32) * b.asType(.float32)).item(Float.self)) + 1e-6
        return sqrt(sum(diff * diff).item(Float.self)) / denom
    }

    @Test("KIVI2BitQuantKernel matches CPU KIVI2BitKVCodec across aligned/odd dims and fp16/fp32, marking NaN in scales",
          arguments: [(13, KIVIScalePrecision.fp16), (128, .fp16), (256, .fp32)])
    func kivi2QuantKernelMatchesCPUReference(spec: (Int, KIVIScalePrecision)) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (headDim, precision) = spec
        let tokens = 16
        let count = 1 * 2 * tokens * headDim
        let kVals = (0 ..< count).map { Float(sin(Double($0) * 0.27) * 1.9) }
        let vVals = (0 ..< count).map { Float(cos(Double($0) * 0.21) * 1.4) }
        let kEnc = try #require(KIVI2BitQuantKernel.encodeKeys(MLXArray(kVals, [1, 2, tokens, headDim]), precision: precision))
        let vEnc = try #require(KIVI2BitQuantKernel.encodeValues(MLXArray(vVals, [1, 2, tokens, headDim]), precision: precision))
        eval(kEnc.packed, kEnc.mins, kEnc.scales, vEnc.packed, vEnc.mins, vEnc.scales)

        let cfg = KIVI2BitConfig(precision: precision, residualWindowSize: 0)
        let packedCols = (headDim + 3) / 4
        let kPackedArr = contiguous(kEnc.packed).asArray(UInt8.self)
        let vPackedArr = contiguous(vEnc.packed).asArray(UInt8.self)
        let kMinArr = contiguous(kEnc.mins.asType(.float32)).asArray(Float.self)
        let kScArr = contiguous(kEnc.scales.asType(.float32)).asArray(Float.self)
        let vMinArr = contiguous(vEnc.mins.asType(.float32)).asArray(Float.self)
        let vScArr = contiguous(vEnc.scales.asType(.float32)).asArray(Float.self)
        let plane = tokens * headDim
        for h in 0 ..< 2 {
            let start = h * plane
            let refK = try KIVI2BitKVCodec.encodeKeys(Array(kVals[start ..< (start + plane)]), seqLen: tokens, headDim: headDim, config: cfg)
            let refV = try KIVI2BitKVCodec.encodeValues(Array(vVals[start ..< (start + plane)]), seqLen: tokens, headDim: headDim, config: cfg)
            let decKRef = KIVI2BitKVCodec.decodeKeys(refK)
            let decVRef = KIVI2BitKVCodec.decodeValues(refV)
            let pBase = h * tokens * packedCols
            for t in 0 ..< tokens {
                let vLo = vMinArr[h * tokens + t]
                let vSc = vScArr[h * tokens + t]
                #expect(abs(vLo - refV.mins[t]) < 1e-5 && abs(vSc - refV.scales[t]) < 1e-5)
                for d in 0 ..< headDim {
                    let kCode = Float((kPackedArr[pBase + t * packedCols + (d >> 2)] >> ((d & 3) * 2)) & 3)
                    let vCode = Float((vPackedArr[pBase + t * packedCols + (d >> 2)] >> ((d & 3) * 2)) & 3)
                    let kRec = kMinArr[h * headDim + d] + kCode * kScArr[h * headDim + d]
                    let vRec = vLo + vCode * vSc
                    #expect(abs(kRec - decKRef[t * headDim + d]) < 1e-5)
                    #expect(abs(vRec - decVRef[t * headDim + d]) < 1e-5)
                }
            }
        }

        var bad = kVals
        bad[3] = .nan
        let badK = try #require(KIVI2BitQuantKernel.encodeKeys(MLXArray(bad, [1, 2, tokens, headDim]), precision: precision))
        eval(badK.mins)
        #expect(!all(isFinite(badK.mins)).item(Bool.self))
    }

    @Test("KIVI2BitFlashDecodeKernel GQA vec4 single-pass and Split-KV match materialized SDPA for Qwen3-0.6B/Qwen3.5-4B shapes",
          arguments: [
              (16, 8, 128, 64, 17, DType.bfloat16),
              (16, 4, 256, 96, 12, DType.bfloat16),
              (16, 8, 128, 576, 19, DType.float16),
              (16, 4, 256, 544, 7, DType.float32),
              (4, 2, 65, 544, 5, DType.float32),
          ])
    func kivi2GQAVec4AndSplitKVParity(spec: (Int, Int, Int, Int, Int, DType)) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (heads, kvHeads, dim, qLen, tailLen, dtype) = spec
        let cache = KIVI2BitKVCache(residualWindowSize: tailLen, flushChunkSize: 32, precision: .fp16)
        let total = qLen + tailLen
        let (preK, preV, stepK, stepV, q) = withRandomState(MLXRandom.RandomState(seed: 2905)) {
            (
                (MLXRandom.normal([1, kvHeads, total, dim]) * 0.35).asType(dtype),
                (MLXRandom.normal([1, kvHeads, total, dim]) * 0.35).asType(dtype),
                (MLXRandom.normal([1, kvHeads, 1, dim]) * 0.35).asType(dtype),
                (MLXRandom.normal([1, kvHeads, 1, dim]) * 0.35).asType(dtype),
                (MLXRandom.normal([1, heads, 1, dim]) * 0.35).asType(dtype)
            )
        }
        _ = cache.updateAndAttend(queries: MLXRandom.normal([1, heads, total, dim]).asType(dtype), keys: preK, values: preV, scale: 1.0 / sqrt(Float(dim)), mask: .causal)
        let clone = try #require(cache.copy() as? KIVI2BitKVCache)
        let scale = Float(1.0 / Double(dim).squareRoot())
        let got = cache.updateAndAttend(queries: q, keys: stepK, values: stepV, scale: scale, mask: .none)
        let (refK, refV) = clone.update(keys: stepK, values: stepV)
        let expected = MLXFast.scaledDotProductAttention(queries: q, keys: refK, values: refV, scale: scale, mask: .none)
        eval(got, expected)
        #expect(cache.metalDecodeSteps == 1)
        let tol: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 5e-3 : 2e-2)
        #expect(Self.relError(got, expected) < tol, "spec=\(spec)")
    }

    @Test("KIVI2BitKVCache multi-flush decode via updateAndAttend preserves CoW copy independence and matches stock KVCacheSimple (DJ-25)")
    func kivi2MultiFlushAndIndependentCopyParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
        let cachesA = KIVI2BitKVCache.replacingFullAttention(try model.newCache(parameters: nil), residualWindowSize: 8, precision: .fp16)
        let prompt = MLXArray((0 ..< 44).map { Int32($0 % 256) }, [1, 44])
        _ = model(prompt, cache: cachesA)
        for step in 0 ..< 40 {
            _ = model(MLXArray([Int32((step * 7 + 3) % 256)], [1, 1]), cache: cachesA)
        }
        let layersA = cachesA.compactMap { $0 as? KIVI2BitKVCache }
        try #require(!layersA.isEmpty)
        #expect(layersA.allSatisfy { $0.offset == 84 && $0.quantizedTokenCount >= 64 && $0.metalDecodeSteps > 0 })

        let cachesB = cachesA.map { $0.copy() }
        let snapB = cachesB.map { $0.state }
        eval(snapB.flatMap { $0 })
        for step in 0 ..< 36 {
            _ = model(MLXArray([Int32((step * 5 + 11) % 256)], [1, 1]), cache: cachesA)
        }
        let logitsB = model(MLXArray([Int32(29)], [1, 1]), cache: cachesB)
        let logitsA = model(MLXArray([Int32(29)], [1, 1]), cache: cachesA)
        eval(logitsA, logitsB)
        #expect(abs(logitsA.asType(.float32) - logitsB.asType(.float32)).max().item(Float.self) > 1e-3)
        for i in 0 ..< cachesB.count {
            let afterSnap = cachesB[i].state
            try #require(afterSnap.count == 2 && snapB[i].count == 2)
            #expect(abs(afterSnap[0][0..., 0..., 0 ..< 84, 0...].asType(.float32) - snapB[i][0].asType(.float32)).max().item(Float.self) < 1e-5)
        }

        let stockRef = try model.newCache(parameters: nil)
        try #require(stockRef.count == cachesA.count)
        for i in 0 ..< stockRef.count {
            let st = cachesA[i].state
            try #require(st.count == 2)
            let simple = try #require(stockRef[i] as? KVCacheSimple)
            simple.state = [st[0], st[1]]
        }
        let nextTok = MLXArray([Int32(41)], [1, 1])
        let kiviNext = model(nextTok, cache: cachesA)
        let refNext = model(nextTok, cache: stockRef)
        eval(kiviNext, refNext)
        #expect(Self.relError(kiviNext, refNext) < 5e-3)
        #expect(argMax(kiviNext, axis: -1).item(Int32.self) == argMax(refNext, axis: -1).item(Int32.self))
    }

    @Test("KIVI2BitKVCache updateAndAttend falls back cleanly to dense on late FP16-overflowing FP32 K channel without NaN (H3)")
    func kivi2UpdateAndAttendLateNonFiniteFallback() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let scale = Float(1.0 / Double(32).squareRoot())
        for (window, lateLen, lateVal) in [(0, 4, Float(70_000.0)), (2, 4, Float(210_000.0))] {
            let cache = KIVI2BitKVCache(residualWindowSize: window, flushChunkSize: 4, precision: .fp16)
            let k1 = MLXRandom.normal([1, 2, 4 + window, 32], key: MLXRandom.key(29310)).asType(.float32)
            let v1 = MLXRandom.normal([1, 2, 4 + window, 32], key: MLXRandom.key(29311)).asType(.float32)
            _ = cache.updateAndAttend(queries: MLXRandom.normal([1, 2, 4 + window, 32]), keys: k1, values: v1, scale: scale, mask: .causal)
            #expect(!cache.denseFallbackActive && cache.quantizedTokenCount == 4)

            let prefixBefore = cache.state
            try #require(prefixBefore.count == 2)
            let kLate = MLXArray.full([1, 2, lateLen, 32], values: MLXArray(lateVal))
            let vLate = MLXRandom.normal([1, 2, lateLen, 32], key: MLXRandom.key(29312)).asType(.float32)
            let q = MLXRandom.normal([1, 2, 1, 32], key: MLXRandom.key(29313)).asType(.float32)
            let outLate = cache.updateAndAttend(queries: MLXRandom.normal([1, 2, lateLen, 32]), keys: kLate, values: vLate, scale: scale, mask: .causal)
            #expect(cache.denseFallbackActive && cache.flushFailureCount == 1)

            let kStep = MLXRandom.normal([1, 2, 1, 32], key: MLXRandom.key(29314)).asType(.float32)
            let vStep = MLXRandom.normal([1, 2, 1, 32], key: MLXRandom.key(29315)).asType(.float32)
            let got = cache.updateAndAttend(queries: q, keys: kStep, values: vStep, scale: scale, mask: .none)
            let denseK = concatenated([prefixBefore[0], kLate, kStep], axis: 2)
            let denseV = concatenated([prefixBefore[1], vLate, vStep], axis: 2)
            let expected = MLXFast.scaledDotProductAttention(queries: q, keys: denseK, values: denseV, scale: scale, mask: .none)
            eval(outLate, got, expected)
            #expect(got.asArray(Float.self).allSatisfy { $0.isFinite })
            #expect(abs(got - expected).max().item(Float.self) < 1e-4)
        }
    }

    @Test("ProbedTokenIterator decodes through KIVI2BitKVCache using innerState without ever calling materializedKV")
    func probedIteratorNeverMaterializesKIVI2Cache() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
        model.train(false)
        let kiviCaches = KIVI2BitKVCache.replacingFullAttention(
            try model.newCache(parameters: nil), residualWindowSize: 8, precision: .fp16
        )
        let promptTokens = (0 ..< 44).map { Int32(($0 * 7 + 5) % 256) }
        let params = GenerateParameters(maxTokens: 24, temperature: 0)
        var iter = try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(promptTokens)),
            model: model,
            cache: kiviCaches,
            decoding: DecodingSettings(processor: nil, parameters: params)
        )
        let layers = kiviCaches.compactMap { $0 as? KIVI2BitKVCache }
        #expect(!layers.isEmpty)
        let afterPrefill = layers.map(\.materializedKVCount)
        var emitted: [Int] = []
        while let tok = iter.next() { emitted.append(tok) }
        #expect(emitted.count == 24)
        #expect(layers.map(\.materializedKVCount) == afterPrefill)
        #expect(layers.allSatisfy { $0.metalDecodeSteps >= 20 })
    }
}

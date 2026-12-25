@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@Suite("Wave 26 KV cache and PTQ recipe wiring (#1760)", .serialized)
struct Wave26KVAndPTQWiringTests {
    private static func relError(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = a.asType(.float32) - b.asType(.float32)
        let denom = sqrt(sum(b.asType(.float32) * b.asType(.float32)).item(Float.self)) + 1e-6
        return sqrt(sum(diff * diff).item(Float.self)) / denom
    }

    @Test("KVPrecision parses kivi2, fp8_e4m3, fp8_e5m2, polar4, and turbo4 with proper flags and conflict checks")
    func kvPrecisionParsingAndFlags() {
        let kivi = KVPrecision(argument: "kivi2")
        let e4m3 = KVPrecision(argument: "fp8_e4m3")
        let e5m2 = KVPrecision(argument: "fp8_e5m2")
        #expect(kivi == .kivi2 && kivi?.isKIVI2 == true && kivi?.isFP8 == false && kivi?.isUniformAffine == false)
        #expect(e4m3 == .fp8E4M3 && e4m3?.isFP8 == true && e4m3?.fp8Format == .e4m3fn)
        #expect(e5m2 == .fp8E5M2 && e5m2?.isFP8 == true && e5m2?.fp8Format == .e5m2)
        #expect(KVPrecision(argument: "polar4") == .polar4 && KVPrecision(argument: "turbo4") == .turbo4)
        #expect(KVPrecision.flagConflict(kvBitsSet: true, fixed: .kivi2, zones: true) != nil)
        #expect(KVPrecision.flagConflict(kvBitsSet: true, fixed: .fp8E4M3, zones: true) != nil)
        let geom = KVCacheGeometry(parameterProxy: 4.0)
        #expect(geom.bytesPerToken(.kivi2) < geom.bytesPerToken(.fp8E4M3) && geom.bytesPerToken(.fp8E4M3) < geom.bytesPerToken(nil))
    }

    @Test("ServeCommand paged KV validation accepts fp8_e4m3 and fp8_e5m2 and rejects kivi2, affine, auto, and zones")
    func serveCommandPagedKVValidation() throws {
        #expect(throws: Never.self) { try ServeCommand.parse(["--experimental-paged-kv", "--kv-bits", "fp8_e4m3"]).validatePagedKV() }
        #expect(throws: Never.self) { try ServeCommand.parse(["--experimental-paged-kv", "--kv-bits", "fp8_e5m2"]).validatePagedKV() }
        for rejected in ["kivi2", "4", "8", "auto", "turbo4"] {
            #expect(throws: (any Error).self) { try ServeCommand.parse(["--experimental-paged-kv", "--kv-bits", rejected]).validatePagedKV() }
        }
        #expect(throws: (any Error).self) { try ServeCommand.parse(["--experimental-paged-kv", "--kv-bits", "fp8_e4m3", "--kv-zones"]).validatePagedKV() }
    }

    @Test("GenerationPlan and FreshCache route kivi2, fp8_e4m3, and fp8_e5m2 to dedicated live caches")
    func generationPlanAndFreshCacheRouting() {
        var settings = GenerationPlan.Settings()
        settings.kvPrecision = .kivi2
        #expect(GenerationPlan.cache(precision: .kivi2, settings).kvPrecision == .kivi2)
        #expect(FreshCache.plan(options: LaunchOptions(params: GenerateParameters(), kvPrecision: .kivi2)) == .kivi2(residualWindow: KIVI2BitKVCache.defaultResidualWindow))
        #expect(FreshCache.plan(options: LaunchOptions(params: GenerateParameters(), kvPrecision: .fp8E4M3)) == .fp8Paged(.e4m3fn))
        #expect(FreshCache.plan(options: LaunchOptions(params: GenerateParameters(), kvPrecision: .fp8E5M2)) == .fp8Paged(.e5m2))
    }

    @Test("KIVI2BitKVCache matches stock KVCacheSimple with identical quantized KV, handles NaN/unequal dims safely, and achieves >6dB SNR")
    func kivi2BitKVCacheLiveDecodeAndGuards() throws {
        let model = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
        let kiviCaches = KIVI2BitKVCache.replacingFullAttention(try model.newCache(parameters: nil))
        let denseCaches = try model.newCache(parameters: nil)
        let kiviLayers = kiviCaches.compactMap { $0 as? KIVI2BitKVCache }
        let prompt = MLXArray((0 ..< 68).map { Int32($0 % 256) }, [1, 68])
        _ = model(prompt, cache: kiviCaches)
        _ = model(prompt, cache: denseCaches)
        #expect(kiviLayers.allSatisfy { $0.quantizedTokenCount == 36 && $0.residualTokenCount == 32 })

        let stockQuantRef = try model.newCache(parameters: nil)
        for i in 0 ..< stockQuantRef.count {
            let st = kiviLayers[i].state
            (stockQuantRef[i] as? KVCacheSimple)?.state = [st[0], st[1]]
        }
        let stepToken = MLXArray([Int32(7)], [1, 1])
        let kiviLogits = model(stepToken, cache: kiviCaches)
        let refLogits = model(stepToken, cache: stockQuantRef)
        eval(kiviLogits, refLogits)
        #expect(Self.relError(kiviLogits, refLogits) < 1e-4)
        #expect(argMax(kiviLogits, axis: -1).item(Int32.self) == argMax(refLogits, axis: -1).item(Int32.self))

        let kRef = contiguous(denseCaches[0].state[0][0..., 0..., 0 ..< 36, 0...].asType(.float32)).asArray(Float.self)
        let vRef = contiguous(denseCaches[0].state[1][0..., 0..., 0 ..< 36, 0...].asType(.float32)).asArray(Float.self)
        let kRec = contiguous(kiviLayers[0].state[0][0..., 0..., 0 ..< 36, 0...].asType(.float32)).asArray(Float.self)
        let vRec = contiguous(kiviLayers[0].state[1][0..., 0..., 0 ..< 36, 0...].asType(.float32)).asArray(Float.self)
        #expect(KIVI2BitKVCodec.computeSNRDB(original: kRef, reconstructed: kRec) > 6.0)
        #expect(KIVI2BitKVCodec.computeSNRDB(original: vRef, reconstructed: vRec) > 6.0)

        var badLane = [Float](repeating: 0.5, count: 64)
        badLane[5] = .nan
        #expect(throws: BasaltError.self) { _ = try KIVI2BitKVCodec.encodeKeys(badLane, seqLen: 8, headDim: 8, config: KIVI2BitConfig(residualWindowSize: 0)) }
        let nanCache = KIVI2BitKVCache(residualWindowSize: 0, flushChunkSize: 4)
        _ = nanCache.update(keys: MLXArray(badLane, [1, 1, 8, 8]), values: MLXArray([Float](repeating: 0.5, count: 64), [1, 1, 8, 8]))
        #expect(nanCache.denseFallbackActive && nanCache.flushFailureCount == 1 && nanCache.offset == 8)

        let asym = KIVI2BitKVCache()
        _ = asym.update(keys: MLXArray.zeros([1, 2, 4, 8]), values: MLXArray.zeros([1, 2, 4, 16]))
        #expect(asym.denseFallbackActive && asym.offset == 4)

        #expect(kiviLayers[0].trim(34) == 34)
        #expect(kiviLayers[0].offset == 35 && kiviLayers[0].quantizedTokenCount == 0 && kiviLayers[0].residualTokenCount == 35)
        let badAppend = kiviLayers[0].update(keys: MLXArray.ones([2, 2, 1, 16]), values: MLXArray.ones([2, 2, 1, 16]))
        eval(badAppend.0, badAppend.1)
        #expect(kiviLayers[0].offset == 35 && kiviLayers[0].shapeMismatchRejections == 1 && !kiviLayers[0].denseFallbackActive)
        let okAppend = kiviLayers[0].update(keys: MLXArray.ones([1, 2, 1, 16]), values: MLXArray.ones([1, 2, 1, 16]))
        eval(okAppend.0, okAppend.1)
        #expect(kiviLayers[0].offset == 36 && !kiviLayers[0].denseFallbackActive)
    }

    @Test("FP8PagedKVCache matches stock TinyModel reference on Metal GPU, avoids pool growth on trim/reuse, and guards unequal shapes")
    func fp8PagedKVCacheLiveParityAndPool() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try #require(TinyModel.make(.ergo) as? ErgoModel)
        for format in FP8KVFormat.allCases {
            #expect(try FP8PagedKVCache.modelAttendsThroughCache(model, format: format), "FP8 \(format) must attend through cache")
            let pagedCaches = FP8PagedKVCache.replacingFullAttention(try model.newCache(parameters: nil), format: format, blockSize: 8)
            let pagedLayers = pagedCaches.compactMap { $0 as? FP8PagedKVCache }
            #expect(!pagedLayers.isEmpty)
            let prompt = MLXArray((0 ..< 20).map { Int32(($0 * 3 + 1) % 256) }, [1, 20])
            _ = model(prompt, cache: pagedCaches)
            var stockRef = try model.newCache(parameters: nil)
            for i in 0 ..< stockRef.count {
                let st = pagedCaches[i].state
                if let simple = stockRef[i] as? KVCacheSimple {
                    simple.state = [st[0], st[1]]
                } else {
                    stockRef[i].state = st
                    stockRef[i].metaState = pagedCaches[i].metaState
                }
                #expect(stockRef[i].offset == pagedCaches[i].offset)
            }
            let step = MLXArray([Int32(9)], [1, 1])
            let metalBefore = pagedLayers.map(\.metalDecodeSteps)
            let pagedLogits = model(step, cache: pagedCaches)
            let refLogits = model(step, cache: stockRef)
            eval(pagedLogits, refLogits)
            for (idx, layer) in pagedLayers.enumerated() {
                #expect(!layer.materializedForCaller && !layer.denseFallbackActive, "FP8 \(format) layer \(idx) must stay paged")
                #expect(layer.metalDecodeSteps > metalBefore[idx], "FP8 \(format) layer \(idx) must run Metal paged decode")
            }
            #expect(Self.relError(pagedLogits, refLogits) < 5e-3, "FP8 \(format) relErr")
            #expect(argMax(pagedLogits, axis: -1).item(Int32.self) == argMax(refLogits, axis: -1).item(Int32.self))

            let poolCache = FP8PagedKVCache(format: format, blockSize: 8)
            poolCache.append(keys: MLXArray.zeros([1, 2, 32, 16]), values: MLXArray.zeros([1, 2, 32, 16]))
            let capAfter = poolCache.poolCapacity
            let reallocsAfter = poolCache.poolReallocationCount
            #expect(poolCache.trim(24) == 24)
            poolCache.append(keys: MLXArray.zeros([1, 2, 24, 16]), values: MLXArray.zeros([1, 2, 24, 16]))
            #expect(poolCache.poolCapacity == capAfter && poolCache.poolReallocationCount == reallocsAfter)
            poolCache.append(keys: MLXArray.zeros([2, 2, 4, 16]), values: MLXArray.zeros([2, 2, 4, 16]))
            #expect(!poolCache.denseFallbackActive && poolCache.offset == 32 && poolCache.shapeMismatchRejections == 1)
            poolCache.state = []
            poolCache.append(keys: MLXArray.zeros([2, 2, 4, 16]), values: MLXArray.zeros([2, 2, 4, 16]))
            #expect(!poolCache.denseFallbackActive && poolCache.offset == 4 && poolCache.shapeMismatchRejections == 0)
        }
        let direct = FP8PagedKVCache(format: .e4m3fn, blockSize: 8)
        direct.append(keys: MLXArray.ones([1, 2, 8, 16]), values: MLXArray.ones([1, 2, 8, 16]))
        let directOut = direct.updateAndAttend(queries: MLXArray.ones([1, 2, 1, 16]), keys: MLXArray.ones([1, 2, 1, 16]), values: MLXArray.ones([1, 2, 1, 16]), scale: 0.25, mask: .none)
        eval(directOut)
        #expect(direct.metalDecodeSteps == 1 && directOut.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
        let mismatchOut = direct.updateAndAttend(queries: MLXArray.ones([1, 2, 1, 32]), keys: MLXArray.ones([1, 2, 1, 32]), values: MLXArray.ones([1, 2, 1, 32]), scale: 0.25, mask: .none)
        eval(mismatchOut)
        #expect(mismatchOut.shape == [1, 2, 1, 32] && direct.offset == 9 && direct.shapeMismatchRejections == 1)
        let staleMask = MLXArray.zeros([1, 1, 2, 11])
        let mismatchMaskOut = direct.updateAndAttend(queries: MLXArray.ones([1, 2, 2, 32]), keys: MLXArray.ones([1, 2, 2, 32]), values: MLXArray.ones([1, 2, 2, 32]), scale: 0.25, mask: .array(staleMask))
        eval(mismatchMaskOut)
        #expect(mismatchMaskOut.shape == [1, 2, 2, 32] && direct.offset == 9 && direct.shapeMismatchRejections == 2)
    }
}

@Suite("Wave 26 PTQ recipe wiring (#1760)", .serialized)
struct Wave26PTQRecipeWiringTests {
    @Test("QuantizationRecipe supports AutoRound, OmniQuant, and SpinQuant across affine/4-bit targets and UI draft")
    func ptqRecipeSupportMatrixAndDraft() {
        let ptqRecipes: [QuantizationRecipe] = [.autoRound, .omniQuant, .spinQuant]
        let okTargets: [QuantizationTarget] = [.affine(bits: 4, groupSize: 64), .mixed(lowBits: 4, highBits: 8, groupSize: 64), .mxfp4, .nvfp4, .nf4(groupSize: 64)]
        let badTargets: [QuantizationTarget] = [.denseBF16, .mxfp8, .fp8(format: .e4m3fn, granularity: .perChannel), .d4s4, .hiFloat4, .tfq(rateX2: 6)]
        for recipe in ptqRecipes {
            #expect(recipe.isPTQRecipe && !recipe.emitsInitialAdapter)
            for t in okTargets { #expect(recipe.supports(target: t)) }
            for t in badTargets { #expect(!recipe.supports(target: t)) }
        }
        var draft = ConversionDraft(sourceId: "org/test", sourceBytes: 1024)
        draft.family = .affine
        for recipe in ptqRecipes { #expect(draft.supportedRecipes.contains(recipe)) }
    }

    @Test("UniversalModelConverter applies autoround, omniquant, and spinquant to both rank-2 and rank-3 stacked expert weights")
    func universalConverterPTQRecipesEndToEnd() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-w26-ptq-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3","torch_dtype":"bfloat16","hidden_size":64,"num_hidden_layers":1}"#.utf8)
            .write(to: src.appending(component: "config.json"))
        let keys = MLXRandom.split(key: MLXRandom.key(2604), into: 3)
        let embed = (MLXRandom.normal([32, 64], key: keys[0]) * Float(0.2)).asType(.bfloat16)
        let proj = (MLXRandom.normal([64, 64], key: keys[1]) * Float(0.2)).asType(.bfloat16)
        let experts = (MLXRandom.normal([4, 64, 64], key: keys[2]) * Float(0.2)).asType(.bfloat16)
        try save(arrays: [
            "model.embed_tokens.weight": embed,
            "model.layers.0.self_attn.q_proj.weight": proj,
            "model.layers.0.mlp.switch_mlp.gate_proj.weight": experts,
            "model.layers.0.input_layernorm.weight": MLXArray.ones([64], dtype: .bfloat16),
        ], url: src.appending(component: "model.safetensors"))

        let (rtnW, rtnS, rtnB) = quantized(experts, groupSize: 64, bits: 4, mode: .affine)
        let rtnDQ = dequantized(rtnW, scales: rtnS, biases: rtnB, groupSize: 64, bits: 4, mode: .affine).asType(.float32)
        eval(rtnDQ)
        for recipe in [QuantizationRecipe.autoRound, .omniQuant, .spinQuant] {
            let dst = root.appending(component: "out-\(recipe.rawValue)")
            let req = ModelConversionRequest(source: src.path, outputId: "local/ptq-\(recipe.rawValue)", target: .affine(bits: 4, groupSize: 64), recipe: recipe.rawValue, pvTune: false, stream: false)
            _ = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: src, outputURL: dst) { _ in }
            let cfg = try #require(ModelCache.config(at: dst))
            #expect(cfg["basalt_ptq_recipe"] as? String == recipe.rawValue)
            let arrays = try loadArrays(url: dst.appending(component: try #require(UniversalSourceReader.shardNames(in: dst).first)))
            let ewq = try #require(arrays["model.layers.0.mlp.switch_mlp.gate_proj.weight"])
            let esc = try #require(arrays["model.layers.0.mlp.switch_mlp.gate_proj.scales"])
            let ebi = try #require(arrays["model.layers.0.mlp.switch_mlp.gate_proj.biases"])
            let dq = dequantized(ewq, scales: esc, biases: ebi, groupSize: 64, bits: 4, mode: .affine).asType(.float32)
            let refSlices = try (0 ..< experts.dim(0)).map { idx in
                try PTQWeightPreprocessor.apply(weight: experts[idx], recipe: recipe, bits: 4, groupSize: 64)
            }
            let (refW, refS, refB) = quantized(stacked(refSlices, axis: 0), groupSize: 64, bits: 4, mode: .affine)
            let refDQ = dequantized(refW, scales: refS, biases: refB, groupSize: 64, bits: 4, mode: .affine).asType(.float32)
            eval(dq, refDQ)
            #expect(dq.shape == [4, 64, 64] && contiguous(dq).asArray(Float.self).allSatisfy { $0.isFinite })
            let diff = dq - refDQ
            let refNorm = sqrt(sum(refDQ * refDQ).item(Float.self)) + 1e-6
            #expect(sqrt(sum(diff * diff).item(Float.self)) / refNorm < 1e-5, "\(recipe.rawValue) must match per-expert PTQ reference")
            let rtnDiff = dq - rtnDQ
            #expect(sqrt(sum(rtnDiff * rtnDiff).item(Float.self)) / refNorm > 1e-4, "\(recipe.rawValue) must differ from plain RTN")
        }
    }
}

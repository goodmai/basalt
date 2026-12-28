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
                let reference = try PTQWeightPreprocessor.process(
                    contiguous(experts[idx].asType(.float32)).asArray(Float.self), rows: 64, cols: 64,
                    recipe: recipe, params: PTQGroupParams(bits: 4, groupSize: 64, iterations: 24))
                return MLXArray(reference, [64, 64]).asType(.bfloat16)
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

extension Wave26KVAndPTQWiringTests {
    @Test("GPU FP8 E4M3FN and E5M2 quantize/dequantize match CPU scalar reference across boundaries, subnormals, Inf, and NaN")
    func gpuFP8MatchesCPUReference() throws {
        let samples: [Float] = [
            0.0, -0.0, 1e-7, -1e-7, 1.0 / 512.0, -1.0 / 512.0, 1.0 / 64.0, -0.5, 1.0,
            1.5, 12.25, -37.5, 448.0, -448.0, 1024.0, -1024.0, 57_344.0, -57_344.0,
            100_000.0, -100_000.0, .infinity, -.infinity, .nan, 0.25,
            57_344.0, Float(1.125).nextUp, Float(1.125).nextDown, Float(1.375),
            Float(1.375).nextUp, Float(1.375).nextDown, Float(0.0000152587890625), Float(0.000030517578125),
            Float(0.00000762939453125), Float(0.00002288818359375), Float(0.00006103515625).nextDown, 0.0,
        ]
        let tensor = MLXArray(samples, [1, 1, 3, 12])
        for format in FP8KVFormat.allCases {
            let gpuQ = FP8PagedKVMetaKernels.quantizeToFP8(tensor, format: format)
            eval(gpuQ.codes, gpuQ.scales)
            let gpuCodes = contiguous(gpuQ.codes).asArray(UInt8.self)
            let gpuScales = contiguous(gpuQ.scales).asArray(Float.self)
            let transposed = samples
            for tok in 0 ..< 3 {
                let slice = Array(transposed[(tok * 12) ..< ((tok + 1) * 12)])
                let maxAbs = slice.filter(\.isFinite).map(abs).max() ?? 0
                let refScale = maxAbs > 0 ? maxAbs / format.maxFinite : 1.0
                #expect(abs(gpuScales[tok] - refScale) <= 1e-5 * max(1.0, refScale))
                for d in 0 ..< 12 {
                    let refCode = FP8PagedKVMetaKernels.encodeFP8(slice[d] / refScale, format: format)
                    let gotCode = gpuCodes[tok * 12 + d]
                    if slice[d].isNaN {
                        #expect(FP8PagedKVMetaKernels.decodeFP8(gotCode, format: format).isNaN)
                    } else if format == .e5m2 {
                        #expect(gotCode == refCode, "e5m2 tok=\(tok) d=\(d) val=\(slice[d]) got=\(gotCode) ref=\(refCode)")
                    } else {
                        let gotVal = FP8PagedKVMetaKernels.decodeFP8(gotCode, format: format)
                        let refVal = FP8PagedKVMetaKernels.decodeFP8(refCode, format: format)
                        #expect(abs(gotVal - refVal) <= 1e-5 * max(1.0, abs(refVal)))
                    }
                }
            }

            let allBytes = (0 ..< 256).map(UInt8.init)
            let byteArr = MLXArray(allBytes, [1, 1, 1, 256])
            let unitScales = MLXArray.ones([1, 1, 1], dtype: .float32)
            let gpuDQ = contiguous(FP8PagedKVMetaKernels.dequantizeFromFP8(codes: byteArr, scales: unitScales, format: format, dtype: .float32)).asArray(Float.self)
            for b in 0 ..< 256 {
                let ref = FP8PagedKVMetaKernels.decodeFP8(UInt8(b), format: format)
                let got = gpuDQ[b]
                if ref.isNaN {
                    #expect(got.isNaN)
                } else if ref.isInfinite {
                    #expect(got == ref)
                } else {
                    #expect(abs(got - ref) <= 1e-6 * max(1.0, abs(ref)))
                }
            }
        }
    }

    @Test("GPU KIVI2BitKVCache matches CPU KIVI2BitKVCodec for aligned and odd headDim across fp16/fp32 and preserves prefix on late NaN")
    func gpuKIVI2MatchesCPUAndPreservesPrefix() throws {
        for precision in [KIVIScalePrecision.fp16, .fp32] {
            for headDim in [16, 13] {
                let count = 1 * 2 * 8 * headDim
                let kVals = (0 ..< count).map { Float(sin(Double($0) * 0.37) * 2.5) }
                let vVals = (0 ..< count).map { Float(cos(Double($0) * 0.29) * 1.75) }
                let cache = KIVI2BitKVCache(residualWindowSize: 0, flushChunkSize: 8, precision: precision)
                let out = cache.update(keys: MLXArray(kVals, [1, 2, 8, headDim]), values: MLXArray(vVals, [1, 2, 8, headDim]))
                eval(out.0, out.1)
                #expect(cache.quantizedTokenCount == 8 && !cache.denseFallbackActive)
                let gotK = contiguous(out.0.asType(.float32)).asArray(Float.self)
                let gotV = contiguous(out.1.asType(.float32)).asArray(Float.self)
                let cfg = KIVI2BitConfig(precision: precision, residualWindowSize: 0)
                let plane = 8 * headDim
                for h in 0 ..< 2 {
                    let start = h * plane
                    let refK = KIVI2BitKVCodec.decodeKeys(try KIVI2BitKVCodec.encodeKeys(Array(kVals[start ..< (start + plane)]), seqLen: 8, headDim: headDim, config: cfg))
                    let refV = KIVI2BitKVCodec.decodeValues(try KIVI2BitKVCodec.encodeValues(Array(vVals[start ..< (start + plane)]), seqLen: 8, headDim: headDim, config: cfg))
                    for i in 0 ..< plane {
                        #expect(abs(gotK[start + i] - refK[i]) < 1e-4, "K mismatch p=\(precision) d=\(headDim) h=\(h) i=\(i)")
                        #expect(abs(gotV[start + i] - refV[i]) < 1e-4, "V mismatch p=\(precision) d=\(headDim) h=\(h) i=\(i)")
                    }
                }
            }
        }
        let lateNaN = KIVI2BitKVCache(residualWindowSize: 0, flushChunkSize: 4, precision: .fp16)
        let kPreVals = (0 ..< 32).map { Float(0.5) + Float($0) * Float(0.01) }
        let vPreVals = (0 ..< 32).map { Float(-0.25) - Float($0) * Float(0.02) }
        let first = lateNaN.update(keys: MLXArray(kPreVals, [1, 1, 4, 8]), values: MLXArray(vPreVals, [1, 1, 4, 8]))
        eval(first.0, first.1)
        let prefixK = contiguous(first.0.asType(.float32)).asArray(Float.self)
        let prefixV = contiguous(first.1.asType(.float32)).asArray(Float.self)
        #expect(lateNaN.quantizedTokenCount == 4 && !lateNaN.denseFallbackActive)
        var badK = (0 ..< 32).map { Float(1.0) + Float($0) * Float(0.03) }
        badK[3] = .nan
        let vSufVals = (0 ..< 32).map { Float(0.125) + Float($0) * Float(0.05) }
        let after = lateNaN.update(keys: MLXArray(badK, [1, 1, 4, 8]), values: MLXArray(vSufVals, [1, 1, 4, 8]))
        eval(after.0, after.1)
        let st = lateNaN.state
        eval(st[0], st[1])
        #expect(lateNaN.denseFallbackActive && lateNaN.flushFailureCount == 1 && lateNaN.quantizedTokenCount == 0 && lateNaN.offset == 8)
        for pair in [(after.0, after.1), (st[0], st[1])] {
            let gotK = contiguous(pair.0.asType(.float32)).asArray(Float.self)
            let gotV = contiguous(pair.1.asType(.float32)).asArray(Float.self)
            #expect(Array(gotK[0 ..< 32]) == prefixK && Array(gotV[0 ..< 32]) == prefixV)
            #expect(gotK[35].isNaN && Array(gotV[32 ..< 64]) == vSufVals)
        }
        let nextK = (0 ..< 16).map { Float(2.0) + Float($0) * Float(0.04) }
        let nextV = (0 ..< 16).map { Float(-1.0) - Float($0) * Float(0.04) }
        let third = lateNaN.update(keys: MLXArray(nextK, [1, 1, 2, 8]), values: MLXArray(nextV, [1, 1, 2, 8]))
        eval(third.0, third.1)
        let thirdK = contiguous(third.0.asType(.float32)).asArray(Float.self)
        let thirdV = contiguous(third.1.asType(.float32)).asArray(Float.self)
        #expect(lateNaN.denseFallbackActive && lateNaN.offset == 10 && thirdK[35].isNaN)
        #expect(Array(thirdK[0 ..< 32]) == prefixK && Array(thirdV[0 ..< 32]) == prefixV)
        #expect(Array(thirdV[32 ..< 64]) == vSufVals && Array(thirdK[64 ..< 80]) == nextK && Array(thirdV[64 ..< 80]) == nextV)
    }
}

extension Wave26KVAndPTQWiringTests {
    @Test("GPU KIVI2BitKVCache matches CPU ties-away-from-zero rounding for K and V across fp16/fp32 and rejects zero-width appends")
    func gpuKIVI2TiesAwayAndZeroWidthGuard() throws {
        let lane0: [Float] = [0, 0.5, 2.5, 3]
        let lane1: [Float] = [0, 1.5, 2.5, 3]
        let vVals = lane0 + lane1 + lane0 + lane1
        var kVals = [Float](repeating: 0, count: 16)
        for t in 0 ..< 4 {
            kVals[t * 4 + 0] = lane0[t]
            kVals[t * 4 + 1] = lane1[t]
            kVals[t * 4 + 2] = lane0[t]
            kVals[t * 4 + 3] = lane1[t]
        }
        let expected0: [Float] = [0, 1, 3, 3]
        let expected1: [Float] = [0, 2, 3, 3]
        for precision in [KIVIScalePrecision.fp16, .fp32] {
            let cache = KIVI2BitKVCache(residualWindowSize: 0, flushChunkSize: 4, precision: precision)
            let out = cache.update(keys: MLXArray(kVals, [1, 1, 4, 4]), values: MLXArray(vVals, [1, 1, 4, 4]))
            eval(out.0, out.1)
            let gotK = contiguous(out.0.asType(.float32)).asArray(Float.self)
            let gotV = contiguous(out.1.asType(.float32)).asArray(Float.self)
            let cfg = KIVI2BitConfig(precision: precision, residualWindowSize: 0)
            let refK = KIVI2BitKVCodec.decodeKeys(try KIVI2BitKVCodec.encodeKeys(kVals, seqLen: 4, headDim: 4, config: cfg))
            let refV = KIVI2BitKVCodec.decodeValues(try KIVI2BitKVCodec.encodeValues(vVals, seqLen: 4, headDim: 4, config: cfg))
            #expect(gotK == refK && gotV == refV)
            #expect(Array(gotV[0 ..< 4]) == expected0 && Array(gotV[4 ..< 8]) == expected1)
            for t in 0 ..< 4 {
                #expect(gotK[t * 4 + 0] == expected0[t] && gotK[t * 4 + 1] == expected1[t])
            }
        }
        let emptyGuard = KIVI2BitKVCache(residualWindowSize: 0, flushChunkSize: 4, precision: .fp16)
        let emptyZeroOut = emptyGuard.update(keys: MLXArray.zeros([1, 1, 4, 0], dtype: .float32), values: MLXArray.zeros([1, 1, 4, 0], dtype: .float32))
        eval(emptyZeroOut.0, emptyZeroOut.1)
        #expect(emptyGuard.offset == 0 && emptyGuard.state.isEmpty && emptyGuard.quantizedTokenCount == 0 && !emptyGuard.denseFallbackActive)
        let recovered = emptyGuard.update(keys: MLXArray(kVals, [1, 1, 4, 4]), values: MLXArray(vVals, [1, 1, 4, 4]))
        eval(recovered.0, recovered.1)
        #expect(emptyGuard.offset == 4 && emptyGuard.quantizedTokenCount == 4 && !emptyGuard.denseFallbackActive)
        let guardCache = KIVI2BitKVCache(residualWindowSize: 0, flushChunkSize: 4, precision: .fp16)
        let valid = guardCache.update(keys: MLXArray(kVals, [1, 1, 4, 4]), values: MLXArray(vVals, [1, 1, 4, 4]))
        eval(valid.0, valid.1)
        let savedK = contiguous(valid.0.asType(.float32)).asArray(Float.self)
        let savedV = contiguous(valid.1.asType(.float32)).asArray(Float.self)
        #expect(contiguous(recovered.0.asType(.float32)).asArray(Float.self) == savedK && contiguous(recovered.1.asType(.float32)).asArray(Float.self) == savedV)
        let zeroOut = guardCache.update(keys: MLXArray.zeros([1, 1, 4, 0], dtype: .float32), values: MLXArray.zeros([1, 1, 4, 0], dtype: .float32))
        eval(zeroOut.0, zeroOut.1)
        let st = guardCache.state
        eval(st[0], st[1])
        #expect(guardCache.offset == 4 && guardCache.quantizedTokenCount == 4 && !guardCache.denseFallbackActive)
        #expect(contiguous(st[0].asType(.float32)).asArray(Float.self) == savedK)
        #expect(contiguous(st[1].asType(.float32)).asArray(Float.self) == savedV)
    }
}

extension Wave26KVAndPTQWiringTests {
    @Test("FP8 paged FlashDecoding NSG=8 matches CPU reference across seqLens, NaN propagation, and block-table cache invalidation")
    func fp8PagedFlashDecodingParityAndBlockTableCache() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let blockSize = 8
        for format in FP8KVFormat.allCases {
            for seqLen in [1, 5, 37, 257] {
                let cache = FP8PagedKVCache(format: format, blockSize: blockSize)
                let count = 1 * 2 * seqLen * 32
                let kVals = (0 ..< count).map { Float(sin(Double($0) * 0.13) * 1.5) }
                let vVals = (0 ..< count).map { Float(cos(Double($0) * 0.17) * 1.2) }
                cache.append(keys: MLXArray(kVals, [1, 2, seqLen, 32]), values: MLXArray(vVals, [1, 2, seqLen, 32]))
                let qVals = (0 ..< (1 * 4 * 32)).map { Float(sin(Double($0) * 0.29) * 0.8) }
                let q = MLXArray(qVals, [1, 4, 32])
                guard let view = cache.cacheView(),
                      let gpuOut = FP8PagedKVMetaKernels.pagedDecodeSDPA(q: q, cache: view, scale: 0.1767767) else {
                    Issue.record("Missing view/output for \(format) seqLen=\(seqLen)")
                    return
                }
                let refOut = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(q: q, cache: view, scale: 0.1767767)
                eval(gpuOut, refOut)
                #expect(Self.relError(gpuOut, refOut) < 1e-4, "\(format) seqLen=\(seqLen)")
            }
        }
        let cache = FP8PagedKVCache(format: .e4m3fn, blockSize: 4)
        cache.append(keys: MLXArray.ones([1, 1, 8, 32]), values: MLXArray.ones([1, 1, 8, 32]))
        let cloned = cache.copy() as? FP8PagedKVCache
        #expect(cache.cacheView()?.blockTables.shape == [1, 2])
        #expect(cache.trim(4) == 4)
        #expect(cache.cacheView()?.blockTables.shape == [1, 1])
        cache.append(keys: MLXArray.ones([1, 1, 8, 32]) * Float(2.0), values: MLXArray.ones([1, 1, 8, 32]) * Float(2.0))
        #expect(cache.cacheView()?.blockTables.shape == [1, 3])
        #expect(cloned?.cacheView()?.blockTables.shape == [1, 2])
    }

    @Test("FP8 paged FlashDecoding propagates NaN under zero weight and handles Int32.max clamped seqLen safely")
    func fp8PagedFlashDecodingNaNAndBoundary() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let cache = FP8PagedKVCache(format: .e4m3fn, blockSize: 4)
        cache.append(keys: MLXArray.ones([1, 1, 4, 32]), values: MLXArray.ones([1, 1, 4, 32]))
        var nanQ = [Float](repeating: 0.5, count: 32)
        nanQ[0] = .nan
        let qView = try #require(cache.cacheView())
        let nanOut = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: MLXArray(nanQ, [1, 1, 32]), cache: qView, scale: 0.25))
        eval(nanOut)
        let allNaN = contiguous(nanOut.asType(.float32)).asArray(Float.self).allSatisfy(\.isNaN)
        #expect(allNaN)

        for format in FP8KVFormat.allCases {
            let nanPoolCache = FP8PagedKVCache(format: format, blockSize: 4)
            let kPair = [Float](repeating: 1.0, count: 32) + [Float](repeating: -1.0, count: 32)
            var vPair = [Float](repeating: 1.0, count: 64)
            vPair[32 + 5] = .nan
            nanPoolCache.append(keys: MLXArray(kPair, [1, 1, 2, 32]), values: MLXArray(vPair, [1, 1, 2, 32]))
            let vView = try #require(nanPoolCache.cacheView())
            let nanVOut = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: MLXArray.ones([1, 1, 32]), cache: vView, scale: 2.0))
            eval(nanVOut)
            let arr = contiguous(nanVOut.asType(.float32)).asArray(Float.self)
            #expect(arr[5].isNaN && arr[0].isFinite, "\(format) must propagate NaN V even when w underflows to 0")
        }

        let wideQ = MLXArray.ones([1, 1, 32])
        let tinyPool = MLXArray.ones([1, 1, 1, 32], dtype: .uint8)
        let tinyScales = MLXArray.ones([1, 1, 1], dtype: .float32)
        let clampedView = FP8PagedKVCacheView(
            keys: FP8KVPlane(pool: tinyPool, scales: tinyScales),
            values: FP8KVPlane(pool: tinyPool, scales: tinyScales),
            blockTables: MLXArray.zeros([1, 2], dtype: .int32),
            seqLens: MLXArray([Int32.max], [1]),
            format: .e4m3fn
        )
        let clampedGPU = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: wideQ, cache: clampedView, scale: 0.25))
        let clampedRef = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(q: wideQ, cache: clampedView, scale: 0.25)
        eval(clampedGPU, clampedRef)
        #expect(Self.relError(clampedGPU, clampedRef) < 1e-4)
        #expect(UInt64(Int32.max - 1) + 8 > UInt64(Int32.max))
    }
}

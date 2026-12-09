import CoreGraphics
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Granite Docling V2: configuration, tiled vision + pixel-shuffle, cross-layer fusion, KV parity, MACaQ+PV protection and DocLang (#1190)", .serialized)
struct GraniteDoclingModelTests {
    static let logitTolerance: Float = 1e-4

    static func makeTinyModel(seed: UInt64 = 1190, extraFusion: Bool = true) throws -> GraniteDoclingModel {
        let json = extraFusion
            ? GraniteDoclingModel.tinyFixtureConfig
            : GraniteDoclingModel.tinyFixtureConfig.replacingOccurrences(of: "\"0\": 1, \"1\": 3", with: "")
        return try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = try GraniteDoclingModel(configurationData: Data(json.utf8))
            eval(model)
            return model
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let delta = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(delta)
        return delta.item(Float.self)
    }

    static func makeTestCIImage(width: Int, height: Int) -> CIImage {
        CIImage(color: CIColor(red: 0.2, green: 0.5, blue: 0.8)).cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
    }

    static func makeImageInput(tokens: [Int], tileCount: Int = 4, includeGlobal: Bool = true) -> LMInput {
        let framesCount = tileCount + (includeGlobal ? 1 : 0)
        let pixels = withRandomState(MLXRandom.RandomState(seed: 77)) {
            MLXRandom.normal([framesCount, 16, 16, 3])
        }
        let frames = (0 ..< framesCount).map { _ in THW(1, 4, 4) }
        return LMInput(
            text: LMInput.Text(tokens: MLXArray(tokens.map { Int32($0) })[.newAxis]),
            image: LMInput.ProcessedImage(pixels: pixels, frames: frames)
        )
    }

    static func teacherBatch(model: GraniteDoclingModel, tokens: [Int32], topK: Int = 16) -> PVTeacherBatch {
        let logits = model(LMInput.Text(tokens: MLXArray(tokens)[.newAxis]), cache: nil, state: nil).logits[0].asType(.float32)
        let lse = logSumExp(logits, axis: -1, keepDims: true)
        let topIdx = argPartition(-logits, kth: topK - 1, axis: -1)[0..., 0 ..< topK]
        let topVal = takeAlong(logits, topIdx, axis: -1) - lse
        eval(topIdx, topVal)
        return PVTeacherBatch(
            tokens: tokens, topIDs: topIdx.asArray(Int32.self), topLogprobs: topVal.asArray(Float.self),
            seqLen: tokens.count, topK: topK
        )
    }

    @Test("2B and 500M configurations round-trip Codable, decode HF aliases and fail closed on invalid bounds")
    func configurationValidation2BAnd500M() throws {
        let preset2B = try GraniteDoclingConfiguration.preset(.v2_2B).validated()
        let preset500M = try GraniteDoclingConfiguration.preset(.v500M).validated()
        #expect(preset2B.textConfig.hiddenSize == 2048)
        #expect(preset2B.textConfig.numHiddenLayers == 40)
        #expect(preset2B.visionConfig.imageSize == 512)
        #expect(preset2B.visionConfig.tileSize == 512)
        #expect(preset2B.intermediateFusionLayers == [6: 8, 12: 16, 18: 24, 24: 32])
        #expect(preset500M.textConfig.hiddenSize == 1024)
        #expect(preset500M.textConfig.numHiddenLayers == 24)
        #expect(preset500M.visionConfig.numHiddenLayers == 12)
        #expect(preset500M.intermediateFusionLayers == [3: 6, 6: 12, 9: 18])

        let encoded2B = try JSONEncoder().encode(preset2B)
        let decoded2B = try JSONDecoder().decode(GraniteDoclingConfiguration.self, from: encoded2B).validated()
        #expect(decoded2B == preset2B)

        let aliasJSON = """
            {"model_type": "granite-docling", "pixel_shuffle_factor": 2, "image_token_index": 120,
             "intermediate_fusion_layers": [2, 3],
             "vision_config": {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 4,
              "num_attention_heads": 4, "image_size": 16, "patch_size": 4},
             "text_config": {"vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
              "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2,
              "head_dim": 16, "rope_parameters": {"rope_theta": 50000.0},
              "embedding_multiplier": 6.0, "logits_scaling": 4.0, "residual_multiplier": 0.25}}
            """
        let aliasCfg = try JSONDecoder.json5().decode(GraniteDoclingConfiguration.self, from: Data(aliasJSON.utf8)).validated()
        #expect(aliasCfg.scaleFactor == 2)
        #expect(aliasCfg.imageTokenId == 120)
        #expect(aliasCfg.textConfig.ropeTheta == 50_000.0)
        #expect(aliasCfg.intermediateFusionLayers == [0: 2, 1: 3])

        var badModelType = preset500M
        badModelType.modelType = "llama"
        #expect(throws: BasaltError.self) { _ = try badModelType.validated() }
        var badScale = preset500M
        badScale.scaleFactor = 3
        #expect(throws: BasaltError.self) { _ = try badScale.validated() }
        var badKV = preset500M
        badKV.textConfig.numKeyValueHeads = 5
        #expect(throws: BasaltError.self) { _ = try badKV.validated() }
        var badMultiplier = preset500M
        badMultiplier.textConfig.logitsScaling = 0
        #expect(throws: BasaltError.self) { _ = try badMultiplier.validated() }
        var badFusionVision = preset500M
        badFusionVision.intermediateFusionLayers = [99: 1]
        #expect(throws: BasaltError.self) { _ = try badFusionVision.validated() }
        var badFusionText = preset500M
        badFusionText.intermediateFusionLayers = [0: 99]
        #expect(throws: BasaltError.self) { _ = try badFusionText.validated() }
        var badToken = preset500M
        badToken.imageTokenId = preset500M.textConfig.vocabSize
        #expect(throws: BasaltError.self) { _ = try badToken.validated() }
    }

    @Test("Tiled 512x512 + global thumbnail and pixel-shuffle connector produce exact vision, tap and connector shapes")
    func tiledVisionAndPixelShuffleShapes() async throws {
        let procCfg = GraniteDoclingProcessorConfiguration {
            $0.tileSize = 512
            $0.imageSize = 512
            $0.patchSize = 16
            $0.scaleFactor = 2
            $0.maxTiles = 16
            $0.useGlobalThumbnail = true
        }
        let grid = GraniteDoclingImageTiler.tileGrid(width: 1200, height: 900, tileSize: 512, maxTiles: 16)
        #expect(grid.columns == 3 && grid.rows == 2)
        let tiled = try GraniteDoclingImageTiler.prepareTiles(Self.makeTestCIImage(width: 1200, height: 900), config: procCfg)
        #expect(tiled.pixels.shape == [7, 512, 512, 3])
        #expect(tiled.frames.count == 7)

        let processor = GraniteDoclingProcessor(procCfg, tokenizer: ByteTokenizer())
        let userInput = UserInput(chat: [.user("Parse page", images: [.ciImage(Self.makeTestCIImage(width: 1200, height: 900))])])
        let lmInput = try await processor.prepare(input: userInput)
        let lmTokens = lmInput.text.tokens.asArray(Int.self)
        let placeholderCount = lmTokens.count { $0 == procCfg.imageTokenId }
        #expect(placeholderCount == 7 * 256)

        let model = try Self.makeTinyModel(seed: 1191, extraFusion: true)
        let batchPixels = MLXRandom.normal([5, 16, 16, 3], key: MLXRandom.key(2))
        let visionOut = model.visionModel(batchPixels, tapLayers: model.visionFusion.tapLayers)
        let connected = model.visionConnector(visionOut.finalStates)
        let fused = model.visionFusion.project(intermediateStates: visionOut.intermediateStates, dtype: connected.dtype)
        eval(connected)
        #expect(visionOut.finalStates.shape == [5, 16, 32])
        #expect(visionOut.intermediateStates[0]?.shape == [5, 16, 32])
        #expect(visionOut.intermediateStates[1]?.shape == [5, 16, 32])
        #expect(connected.shape == [5, 4, 64])
        #expect(fused[1]?.shape == [20, 64])
        #expect(fused[3]?.shape == [20, 64])
    }

    @Test("Intermediate cross-layer vision fusion modifies downstream Granite decoder hidden states and image logits while leaving text-only forward invariant")
    func intermediateCrossLayerFusionChangesHiddenStates() throws {
        let fused = try Self.makeTinyModel(seed: 1192, extraFusion: true)
        let unfused = try Self.makeTinyModel(seed: 1192, extraFusion: false)
        let fusedParams = Dictionary(uniqueKeysWithValues: fused.parameters().flattened())
        let unfusedKeys = Set(unfused.parameters().flattened().map(\.0))
        let shared = fusedParams.filter { unfusedKeys.contains($0.key) }
        try unfused.update(parameters: ModuleParameters.unflattened(shared), verify: [.all])
        eval(fused, unfused)

        let textOnly = MLXArray([Int32(4), 9, 15, 23, 31]).reshaped(1, 5)
        let textDiff = Self.maxAbsDiff(fused(textOnly, cache: nil), unfused(textOnly, cache: nil))
        #expect(textDiff < 1e-6)

        let prompt = [1, 2] + Array(repeating: 250, count: 20) + [5, 9, 13]
        let input = Self.makeImageInput(tokens: prompt, tileCount: 4, includeGlobal: true)
        let prefillParams = PrefillParameters()
        guard case .logits(let fusedOut) = try fused.prepare(input, cache: try fused.newCache(parameters: nil), state: nil, prefill: prefillParams),
              case .logits(let unfusedOut) = try unfused.prepare(input, cache: try unfused.newCache(parameters: nil), state: nil, prefill: prefillParams) else {
            Issue.record("image prepare must return logits")
            return
        }
        let imageDiff = Self.maxAbsDiff(fusedOut.logits, unfusedOut.logits)
        #expect(imageDiff > 1e-3)
    }

    @Test("Single-shot prefill and cached token-by-token generation match within 1e-4 on both text and image prompts")
    func singleShotVsCachedGenerationParity() throws {
        let model = try Self.makeTinyModel(seed: 1193, extraFusion: true)
        let textPrompt = [3, 12, 27, 45, 61, 78]
        let textTokens = try Array(TokenIterator(
            input: LMInput(tokens: MLXArray(textPrompt.map { Int32($0) })),
            model: model, processor: nil, sampler: ArgMaxSampler(), maxTokens: 8
        ))
        #expect(textTokens.count == 8)
        let fullSeq = textPrompt + textTokens
        let singleShot = model(MLXArray(fullSeq.map { Int32($0) }).reshaped(1, -1), cache: try model.newCache(parameters: nil))
        let uncachedTokens = argMax(singleShot[0, (textPrompt.count - 1) ..< (fullSeq.count - 1)], axis: -1)
            .asArray(Int32.self).map { Int($0) }
        #expect(uncachedTokens == textTokens)

        let imagePrompt = [1, 2] + Array(repeating: 250, count: 20) + [7, 11, 19]
        let imageInput = Self.makeImageInput(tokens: imagePrompt, tileCount: 4, includeGlobal: true)
        let cachedIter = try TokenIterator(input: imageInput, model: model, processor: nil, sampler: ArgMaxSampler(), maxTokens: 6)
        let cachedTokens = Array(cachedIter)
        #expect(cachedTokens.count == 6)

        let stepCache = try model.newCache(parameters: nil)
        let prefillParams = PrefillParameters()
        guard case .logits(let initial) = try model.prepare(imageInput, cache: stepCache, state: nil, prefill: prefillParams) else {
            Issue.record("image prepare must yield logits")
            return
        }
        var cachedLogitSlices = [initial.logits[0, -1].asType(.float32)]
        for idx in 0 ..< (cachedTokens.count - 1) {
            let nextTok = MLXArray([Int32(cachedTokens[idx])]).reshaped(1, 1)
            let stepOut = model(LMInput.Text(tokens: nextTok), cache: stepCache, state: initial.state)
            cachedLogitSlices.append(stepOut.logits[0, -1].asType(.float32))
        }
        try Self.verifyFreshImageParity(model: model, imagePrompt: imagePrompt, cachedTokens: cachedTokens, cachedSlices: cachedLogitSlices)

        let qParams = GenerateParameters(kvBits: 8, kvGroupSize: 16, quantizedKVStart: 0)
        var qCache = try model.newCache(parameters: qParams)
        _ = model(MLXArray(textPrompt.map { Int32($0) }).reshaped(1, -1), cache: qCache)
        maybeQuantizeKVCache(cache: &qCache, kvBits: 8, kvGroupSize: 16, quantizedKVStart: 0)
        let qNext = model(MLXArray([Int32(15)]).reshaped(1, 1), cache: qCache)
        eval(qNext)
        #expect(!any(isNaN(qNext)).item(Bool.self))
    }

    static func verifyFreshImageParity(
        model: GraniteDoclingModel,
        imagePrompt: [Int],
        cachedTokens: [Int],
        cachedSlices: [MLXArray]
    ) throws {
        for step in 0 ..< cachedTokens.count {
            let freshInput = Self.makeImageInput(tokens: imagePrompt + cachedTokens[..<step], tileCount: 4, includeGlobal: true)
            guard case .logits(let freshOut) = try model.prepare(freshInput, cache: try model.newCache(parameters: nil), state: nil, prefill: PrefillParameters()) else {
                Issue.record("fresh image prepare must yield logits")
                return
            }
            let diff = Self.maxAbsDiff(freshOut.logits[0, -1], cachedSlices[step])
            #expect(diff < Self.logitTolerance)
            let freshArgmax = argMax(freshOut.logits[0, -1], axis: -1).item(Int.self)
            #expect(freshArgmax == cachedTokens[step])
        }
    }
}

@Suite("Granite Docling V2: HF sanitization, MACaQ+PV protection and DocLang (#1190)", .serialized)
struct GraniteDoclingQuantAndDocLangTests {
    @Test("Weight sanitization remaps HF/Idefics/Granite keys and transposes Conv2d to exact parity")
    func weightSanitizationRemapsHFKeys() throws {
        let ref = try GraniteDoclingModelTests.makeTinyModel(seed: 1194, extraFusion: true)
        var hfWeights: [String: MLXArray] = [:]
        for (key, value) in Dictionary(uniqueKeysWithValues: ref.parameters().flattened()) {
            if key.hasPrefix("vision_model.") {
                let tail = String(key.dropFirst("vision_model.".count))
                hfWeights["model.vision_tower." + tail] = key.hasSuffix("patch_embedding.weight") ? value.transposed(0, 3, 1, 2) : value
            } else if key.hasPrefix("vision_connector.modality_projection.proj.") {
                hfWeights["model.connector.proj." + String(key.dropFirst("vision_connector.modality_projection.proj.".count))] = value
            } else if key.hasPrefix("vision_fusion.projectors.") {
                hfWeights["model.intermediate_fusion." + String(key.dropFirst("vision_fusion.projectors.".count))] = value
            } else if key.hasPrefix("language_model.model.") {
                hfWeights["model.text_model." + String(key.dropFirst("language_model.model.".count))] = value
            } else {
                hfWeights[key] = value
            }
        }
        hfWeights["language_model.model.layers.0.self_attn.rotary_emb.inv_freq"] = MLXArray.ones([8])
        hfWeights["vision_model.embeddings.position_ids"] = MLXArray.zeros([1, 16], dtype: .int32)

        let restored = try GraniteDoclingModel(configurationData: Data(GraniteDoclingModel.tinyFixtureConfig.utf8))
        let sanitized = restored.sanitize(weights: hfWeights)
        try restored.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(restored)
        let probeTokens = MLXArray([Int32(2), 8, 17, 34]).reshaped(1, 4)
        #expect(GraniteDoclingModelTests.maxAbsDiff(ref(probeTokens, cache: nil), restored(probeTokens, cache: nil)) < 1e-5)
    }

    @Test("4-bit quantized decoder loads strictly and fusion/connector layers stay protected under MACaQ+PV")
    func quantizedForwardAndMACaQProtection() throws {
        let probeTokens = MLXArray([Int32(2), 8, 17, 34]).reshaped(1, 4)
        let qRef = try GraniteDoclingModelTests.makeTinyModel(seed: 1195, extraFusion: true)
        MLXNN.quantize(model: qRef, groupSize: 64, bits: 4, mode: .affine) { path, _ in
            !GraniteDoclingModel.isProtectedFromQuantization(path)
        }
        eval(qRef)
        let qLoaded = try GraniteDoclingModel(configurationData: Data(GraniteDoclingModel.tinyFixtureConfig.utf8))
        let qSanitized = qLoaded.sanitize(weights: Dictionary(uniqueKeysWithValues: qRef.parameters().flattened()))
        try qLoaded.update(parameters: ModuleParameters.unflattened(qSanitized), verify: [.all])
        eval(qLoaded)

        let qModules = (qLoaded as Module).namedModules()
        #expect(qModules.contains { $0.0.hasPrefix("language_model.model.layers.") && $0.1 is QuantizedLinear })
        #expect(!qModules.contains { $0.0.hasPrefix("vision_connector.") && $0.1 is QuantizedLinear })
        #expect(!qModules.contains { $0.0.hasPrefix("vision_fusion.") && $0.1 is QuantizedLinear })
        #expect(GraniteDoclingModelTests.maxAbsDiff(qRef(probeTokens, cache: nil), qLoaded(probeTokens, cache: nil)) < 1e-5)

        #expect(!WeightConverter.isLinearPath("vision_connector.modality_projection.proj.weight"))
        #expect(!WeightConverter.isLinearPath("vision_fusion.projectors.0.proj.weight"))
        #expect(!WeightConverter.isLinearPath("vision_model.layers.0.self_attn.q_proj.weight"))
        #expect(WeightConverter.isLinearPath("language_model.model.layers.0.self_attn.q_proj.weight"))
        #expect(PVTuner.textBlockIndex("vision_connector.modality_projection.proj") == nil)
        #expect(PVTuner.textBlockIndex("vision_fusion.projectors.0.proj") == nil)
        #expect(PVTuner.textBlockIndex("language_model.model.layers.2.self_attn.q_proj") == 2)

        try Self.runMACaQAndPVVerification()
    }

    static func runMACaQAndPVVerification() throws {
        let teacher = try GraniteDoclingModelTests.makeTinyModel(seed: 1196, extraFusion: true)
        let student = try GraniteDoclingModelTests.makeTinyModel(seed: 1196, extraFusion: true)
        var cal: [[Int32]] = []
        var train: [PVTeacherBatch] = []
        for b in 0 ..< 4 {
            let toks = (0 ..< 16).map { Int32((b * 23 + $0 * 7 + 5) % 240) }
            cal.append(toks)
            train.append(GraniteDoclingModelTests.teacherBatch(model: teacher, tokens: toks))
        }
        let val = [GraniteDoclingModelTests.teacherBatch(model: teacher, tokens: (0 ..< 16).map { Int32(($0 * 11 + 19) % 240) })]

        var macCfg = MACaQConfig()
        macCfg.hadamardBlock = 64
        macCfg.maxFlipIterations = 2
        _ = try MACaQRefiner.quantizeModel(
            student, targetMode: .affine(bits: 4, groupSize: 64), calibrationTokenBatches: cal, config: macCfg
        )
        let mods = (student as Module).namedModules()
        #expect(mods.contains { $0.0.hasPrefix("language_model.model.layers.") && $0.1 is MACaQQuantizedLinear })
        #expect(!mods.contains { $0.0.hasPrefix("vision_connector.") && $0.1 is MACaQQuantizedLinear })
        #expect(!mods.contains { $0.0.hasPrefix("vision_fusion.") && $0.1 is MACaQQuantizedLinear })

        var pvCfg = PVTuneConfig()
        pvCfg.globalContinuousSteps = 4
        pvCfg.continuousStepsPerGroup = 2
        pvCfg.batchesPerDiscreteStep = 2
        pvCfg.continuousLR = 1e-3
        pvCfg.discreteFractions = [0.01, 0.002]
        pvCfg.groupSizeBlocks = 2

        let pvSummary = try PVTuner.tune(student, train: train, val: val, config: pvCfg)
        #expect(pvSummary.valKLAfter <= pvSummary.valKLBefore + 1e-5)

        let imgPrompt = [1, 2] + Array(repeating: 250, count: 20) + [9, 14]
        let imgInput = GraniteDoclingModelTests.makeImageInput(tokens: imgPrompt, tileCount: 4, includeGlobal: true)
        guard case .logits(let out) = try student.prepare(imgInput, cache: try student.newCache(parameters: nil), state: nil, prefill: PrefillParameters()) else {
            Issue.record("MACaQ+PV student must prefill image prompts cleanly")
            return
        }
        eval(out.logits)
        #expect(isFinite(out.logits).all().item(Bool.self))
    }

    @Test("DocLang extraction parses tags, OTSL tables, reading-order boxes and cleans noisy LaTeX")
    func docLangFormattingAndValidation() {
        let raw = """
            <doctag>
            <text><loc_10><loc_220><loc_400><loc_280>Second paragraph body</text>
            <title><loc_10><loc_20><loc_300><loc_60>Quarterly Report</title>
            <section_header_level_2><loc_10><loc_80><loc_260><loc_110>Financial Summary</section_header_level_2>
            <otsl><loc_10><loc_300><loc_480><loc_420><fcel>Metric<fcel>Q1<nl><fcel>Revenue<fcel>120M<nl></otsl>
            <formula><loc_10><loc_440><loc_300><loc_480>\\[ E = \\frac{ m c^2 }{ \\sqrt{ 1 - v^2 } \\]</formula>
            <list_item><loc_10><loc_500><loc_300><loc_530>Audited result</list_item>
            </doctag>
            """
        let doc = GraniteDoclingModel.extractDocLang(raw, sortByReadingOrder: true)
        #expect(doc.blocks.count == 6)
        #expect(doc.blocks[0].kind == .title && doc.blocks[0].content == "Quarterly Report")
        #expect(doc.blocks[1].kind == .sectionHeader && doc.blocks[1].level == 2)
        #expect(doc.blocks[2].kind == .text && doc.blocks[2].content == "Second paragraph body")
        #expect(doc.tables.count == 1)
        #expect(doc.tables[0].contains("| Metric | Q1 |"))
        #expect(doc.tables[0].contains("| Revenue | 120M |"))
        #expect(doc.formulas.count == 1)
        #expect(doc.formulas[0] == "E = \\frac{m c^2}{\\sqrt{1 - v^2}}")
        #expect(doc.markdown.contains("# Quarterly Report"))
        #expect(doc.markdown.contains("## Financial Summary"))
        #expect(doc.markdown.contains("- Audited result"))
        #expect(doc.markdown.contains("$$\nE = \\frac{m c^2}{\\sqrt{1 - v^2}}\n$$"))
        let html = GraniteDocLang.otslToHTML("<fcel>A<fcel>B<nl><fcel>1<fcel>2<nl>")
        #expect(html == "<table><tr><td>A</td><td>B</td></tr><tr><td>1</td><td>2</td></tr></table>")
    }
}

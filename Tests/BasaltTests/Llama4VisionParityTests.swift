import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum Llama4VisionTestHelpers {
    static func allFinite(_ array: MLXArray) -> Bool {
        let bad = (isNaN(array) .|| isInf(array)).any()
        eval(bad)
        return !bad.item(Bool.self)
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyTokens(_ logits: MLXArray) -> [Int32] {
        let ids = argMax(logits, axis: -1).asType(.int32).reshaped(-1)
        eval(ids)
        return ids.asArray(Int32.self)
    }

    static func makeTinyLlama4(seed: UInt64 = 129_701) throws -> Llama4Model {
        let model = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            try Llama4Model(configurationData: Data(Llama4Model.tinyConfigJSON.utf8))
        }
        eval(model)
        return model
    }

    static func saveTinyLlama4Directory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("llama4-vlm-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(Llama4Model.tinyConfigJSON.utf8).write(to: dir.appendingPathComponent("config.json"))
        let model = try TinyModel.make(.llama4)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: dir.appendingPathComponent("model.safetensors"))
        return dir
    }

    static func hfAliasedWeights(from model: Llama4Model) throws -> [String: MLXArray] {
        let vision = try #require(model.configuration.visionConfig)
        var raw: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            if key.hasPrefix("model.") {
                raw["language_model." + key] = value
            } else if key.hasPrefix("lm_head.") {
                raw["language_model." + key] = value
            } else if key == "vision_model.patch_embedding.linear.weight" {
                raw["vision_model.patch_embedding.weight"] = value.reshaped(
                    vision.hiddenSize, vision.numChannels, vision.patchSize, vision.patchSize
                )
            } else if key == "vision_model.class_embedding" {
                raw[key] = value.reshaped(1, 1, vision.hiddenSize)
            } else if key == "vision_model.positional_embedding_vlm" {
                raw["vision_model.positional_embedding"] = value.expandedDimensions(axis: 0)
            } else if key.hasPrefix("vision_model.model.layers.") {
                raw["vision_model.encoder.layers." + key.dropFirst("vision_model.model.layers.".count)] = value
            } else if key.hasPrefix("vision_model.vision_adapter.mlp.") {
                raw["vision_model.vision_adapter." + key.dropFirst("vision_model.vision_adapter.mlp.".count)] = value
            } else if key == "multi_modal_projector.linear_1.weight" {
                raw["multi_modal_projector.linear.weight"] = value
            } else {
                raw[key] = value
            }
        }
        return raw
    }

    static func runMultimodalContainer(
        _ container: ModelContainer,
        pixelData: [Float],
        promptIds: [Int32],
        decodeIds: [Int32]
    ) async throws -> (logits: [Float], tokens: [Int32]) {
        try await container.perform { context in
            let model = try #require(context.model as? Llama4Model)
            let pixels = MLXArray(pixelData, [1, 3, 28, 28])
            let input = LMInput(
                text: LMInput.Text(tokens: MLXArray(promptIds)[.newAxis]),
                image: LMInput.ProcessedImage(pixels: pixels)
            )
            let cache = try model.newCache(parameters: nil)
            let prep = try model.prepare(input, cache: cache, state: nil, prefill: PrefillParameters(stepSize: 4))
            guard case .logits(let out) = prep else {
                throw BasaltError.inferenceError("expected .logits from Llama4Model.prepare")
            }
            var steps: [MLXArray] = [out.logits.asType(.float32)]
            var state = out.state
            for tok in decodeIds {
                let next = model(LMInput.Text(tokens: MLXArray([tok])[.newAxis]), cache: cache, state: state)
                state = next.state
                steps.append(next.logits.asType(.float32))
            }
            let combined = concatenated(steps, axis: 1)
            eval(combined)
            return (combined.flattened().asArray(Float.self), greedyTokens(combined))
        }
    }
}

@Suite("Llama 4 Native Vision Tower, VLM Splicing, Block-FP8 & Streaming Parity (#228, #1297)", .serialized)
struct Llama4VisionParityTests {
    @Test("Vision encoder, 2D RoPE, PixelShuffle MLP, and multimodal projector match shapes, NCHW/NHWC, dynamic resize, and determinism")
    func visionEncoderPixelShuffleAndProjectorParity() throws {
        let model = try Llama4VisionTestHelpers.makeTinyLlama4()
        let vision = try #require(model.visionModel)
        let projector = try #require(model.multiModalProjector)
        let vCfg = try #require(model.configuration.visionConfig)

        let nchw = withRandomState(MLXRandom.RandomState(seed: 42)) {
            MLXRandom.normal([1, 3, 28, 28], dtype: .float32) * Float(0.5)
        }
        let nhwc = nchw.transposed(0, 2, 3, 1)
        let visA = vision(nchw)
        let visB = vision(nchw)
        let visNHWC = vision(nhwc)
        let projA = projector(visA)
        let projViaHelper = try model.encodeVision(nchw)
        eval(visA, visB, visNHWC, projA, projViaHelper)

        #expect(visA.shape == [1, 1, vCfg.projectorOutputDim])
        #expect(projA.shape == [1, 1, model.configuration.hiddenSize])
        #expect(Llama4VisionTestHelpers.allFinite(visA))
        #expect(Llama4VisionTestHelpers.allFinite(projA))
        #expect(Llama4VisionTestHelpers.maxAbsDiff(visA, visB) == 0)
        #expect(Llama4VisionTestHelpers.maxAbsDiff(visA, visNHWC) <= 1e-5)
        #expect(Llama4VisionTestHelpers.maxAbsDiff(projA, projViaHelper) == 0)

        let twoTiles = concatenated([nchw, nchw * Float(-0.75)], axis: 0)
        let tileOut = try model.encodeVision(twoTiles)
        let hiRes = withRandomState(MLXRandom.RandomState(seed: 43)) {
            MLXRandom.normal([1, 3, 56, 56], dtype: .float32) * Float(0.5)
        }
        let hiResOut = try model.encodeVision(hiRes)
        eval(tileOut, hiResOut)
        #expect(tileOut.shape == [2, 1, model.configuration.hiddenSize])
        #expect(hiResOut.shape == [1, 4, model.configuration.hiddenSize])
        #expect(Llama4VisionTestHelpers.allFinite(tileOut) && Llama4VisionTestHelpers.allFinite(hiResOut))

        let gridPatches = MLXArray((0 ..< 4 * vCfg.hiddenSize).map(Float.init), [1, 4, vCfg.hiddenSize])
        let shuffled = vision.visionAdapter.pixelShuffle(gridPatches, gridH: 2, gridW: 2)
        eval(shuffled)
        #expect(shuffled.shape == [1, 1, 4 * vCfg.hiddenSize])
        #expect(Llama4VisionTestHelpers.maxAbsDiff(shuffled, gridPatches.reshaped(1, 1, 4 * vCfg.hiddenSize)) == 0)

        var textOnlyCfg = model.configuration
        textOnlyCfg.visionConfig = nil
        let textOnly = Llama4Model(textOnlyCfg)
        #expect(textOnly.visionModel == nil && textOnly.multiModalProjector == nil)
    }

    @Test("VLMModel prepare splices projected vision tokens, changes logits vs zeroed image, and matches uncached full forward on cached decode")
    func multimodalPrepareSpliceAndCachedDecodeParity() throws {
        let model = try #require(try TinyModel.make(.llama4) as? Llama4Model)
        let imgId = Int32(model.configuration.imageTokenIndex)
        let promptIds: [Int32] = [3, 19, imgId, imgId, imgId, imgId, 42, 7]
        let decodeIds: [Int32] = [13, 64, 21]
        let pixels = withRandomState(MLXRandom.RandomState(seed: 77)) {
            MLXRandom.normal([1, 3, 56, 56], dtype: .float32) * Float(0.8)
        }
        let zeroPixels = MLXArray.zeros([1, 3, 56, 56], dtype: .float32)

        let projected = try model.encodeVision(pixels).reshaped(-1, model.configuration.hiddenSize)
        let idsArray = MLXArray(promptIds)[.newAxis]
        let spliced = try model.spliceImageEmbeddings(textIds: idsArray, imageEmbeddings: projected)
        eval(projected, spliced)
        #expect(spliced.shape == [1, promptIds.count, model.configuration.hiddenSize])
        #expect(Llama4VisionTestHelpers.maxAbsDiff(spliced[0, 2 ..< 6, 0...], projected) <= 1e-5)

        let cache = try model.newCache(parameters: nil)
        let lmInput = LMInput(text: LMInput.Text(tokens: idsArray), image: LMInput.ProcessedImage(pixels: pixels))
        let prep = try model.prepare(lmInput, cache: cache, state: nil, prefill: PrefillParameters(stepSize: 4))
        guard case .logits(let prepOut) = prep else {
            Issue.record("Expected .logits prepare result for multimodal Llama4 input")
            return
        }
        #expect(prepOut.logits.shape == [1, 1, model.vocabularySize])
        #expect(Llama4VisionTestHelpers.allFinite(prepOut.logits))

        let zeroInput = LMInput(text: LMInput.Text(tokens: idsArray), image: LMInput.ProcessedImage(pixels: zeroPixels))
        let zeroPrep = try model.prepare(zeroInput, cache: try model.newCache(parameters: nil), state: nil, prefill: PrefillParameters(stepSize: 4))
        guard case .logits(let zeroOut) = zeroPrep else {
            Issue.record("Expected .logits prepare result for zeroed image")
            return
        }
        #expect(Llama4VisionTestHelpers.maxAbsDiff(prepOut.logits, zeroOut.logits) > 1e-4)

        var stepLogits: [MLXArray] = [prepOut.logits.asType(.float32)]
        var state = prepOut.state
        for tok in decodeIds {
            let out = model(LMInput.Text(tokens: MLXArray([tok])[.newAxis]), cache: cache, state: state)
            state = out.state
            stepLogits.append(out.logits.asType(.float32))
        }
        let cachedTail = concatenated(stepLogits, axis: 1)

        let fullEmbeds = concatenated([spliced, model.model.embedTokens(MLXArray(decodeIds)[.newAxis])], axis: 1)
        let fullLogits = model(MLXArray.zeros([1, fullEmbeds.dim(1)], dtype: .int32), cache: nil, inputEmbeddings: fullEmbeds).asType(.float32)
        let expectedTail = fullLogits[0..., (promptIds.count - 1)..., 0...]
        eval(cachedTail, expectedTail)

        #expect(Llama4VisionTestHelpers.greedyTokens(cachedTail) == Llama4VisionTestHelpers.greedyTokens(expectedTail))
        #expect(Llama4VisionTestHelpers.maxAbsDiff(cachedTail, expectedTail) <= 1e-3)

        let badIds = MLXArray([Int32(3), imgId, Int32(7)])[.newAxis]
        #expect(throws: BasaltError.self) {
            _ = try model.spliceImageEmbeddings(textIds: badIds, imageEmbeddings: projected)
        }
        let textOnlyPrep = try model.prepare(
            LMInput(text: LMInput.Text(tokens: MLXArray([Int32(3), 19, 42]))),
            cache: try model.newCache(parameters: nil), state: nil, prefill: PrefillParameters(stepSize: 8)
        )
        guard case .tokens = textOnlyPrep else {
            Issue.record("Expected .tokens prepare result for text-only Llama4 input")
            return
        }
    }
}

extension Llama4VisionParityTests {
    @Test("Block-FP8 weight_scale_inv sanitization matches UniversalSourceReader.dequantizeHFMXFP8 across text, MoE, vision, and projector")
    func blockFP8SanitizeParity() throws {
        let rawConfig = """
        {"model_type":"llama4","image_token_index":254,
         "quantization_config":{"bits":8,"quant_method":"fp8","weight_block_size":[32,32]},
         "text_config":{"model_type":"llama4_text","vocab_size":256,"hidden_size":64,"intermediate_size":32,
          "intermediate_size_mlp":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
          "head_dim":16,"num_local_experts":4,"num_experts_per_tok":1,"interleave_moe_layer_step":2,"tie_word_embeddings":false},
         "vision_config":{"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,
          "image_size":28,"patch_size":14,"pixel_shuffle_ratio":0.5,"projector_output_dim":64}}
        """
        let cfg = try JSONDecoder.json5().decode(Llama4Configuration.self, from: Data(rawConfig.utf8)).validated()
        let blockSize = try #require(cfg.quantization?.resolvedBlockSize)
        #expect(blockSize.0 == 32 && blockSize.1 == 32 && cfg.imageTokenIndex == 254)

        let textFP8 = MLXArray((0 ..< 64 * 64).map { UInt8(($0 % 63) + 1) }, [64, 64])
        let textScale = MLXArray([UInt8](repeating: 125, count: 4), [2, 2])
        let visFP8 = MLXArray((0 ..< 32 * 32).map { UInt8(($0 % 47) + 2) }, [32, 32])
        let visScale = MLXArray([Float(0.25)], [1, 1])
        let moeFP8 = MLXArray((0 ..< 4 * 64 * 64).map { UInt8(($0 % 59) + 1) }, [4, 64, 64])
        let moeScale = MLXArray([UInt8](repeating: 126, count: 4 * 2 * 2), [4, 2, 2])

        let expText = try UniversalSourceReader.dequantizeHFMXFP8(textFP8, scaleInv: textScale, blockSize: (32, 32), dtype: .bfloat16)
        let expVis = try UniversalSourceReader.dequantizeHFMXFP8(visFP8, scaleInv: visScale, blockSize: (32, 32), dtype: .bfloat16)
        let expMoE = try UniversalSourceReader.dequantizeHFMXFP8(moeFP8, scaleInv: moeScale, blockSize: (32, 32), dtype: .bfloat16)
        let (expGate, expUp) = DeepseekV4Checkpoint.splitGateUp(expMoE.swappedAxes(-1, -2), part: "weight")

        let sanitized = Llama4Checkpoint.sanitize([
            "language_model.model.embed_tokens.weight": MLXArray.zeros([256, 64], dtype: .bfloat16),
            "language_model.model.layers.0.self_attn.q_proj.weight": textFP8,
            "language_model.model.layers.0.self_attn.q_proj.weight_scale_inv": textScale,
            "language_model.model.layers.1.feed_forward.experts.gate_up_proj": moeFP8,
            "language_model.model.layers.1.feed_forward.experts.gate_up_proj_scale_inv": moeScale,
            "vision_model.encoder.layers.0.self_attn.q_proj.weight": visFP8,
            "vision_model.encoder.layers.0.self_attn.q_proj.weight_scale_inv": visScale,
            "multi_modal_projector.linear_1.weight": textFP8,
            "multi_modal_projector.linear_1.weight_scale_inv": textScale,
        ], config: cfg)

        #expect(sanitized.keys.allSatisfy { !$0.hasSuffix("_scale_inv") })
        let gotText = try #require(sanitized["model.layers.0.self_attn.q_proj.weight"])
        let gotVis = try #require(sanitized["vision_model.model.layers.0.self_attn.q_proj.weight"])
        let gotProj = try #require(sanitized["multi_modal_projector.linear_1.weight"])
        let gotGate = try #require(sanitized["model.layers.1.mlp.switch_mlp.gate_proj.weight"])
        let gotUp = try #require(sanitized["model.layers.1.mlp.switch_mlp.up_proj.weight"])
        eval(gotText, gotVis, gotProj, gotGate, gotUp, expText, expVis, expGate, expUp)

        #expect(gotText.dtype == .bfloat16 && gotVis.dtype == .bfloat16 && gotProj.dtype == .bfloat16)
        #expect(Llama4VisionTestHelpers.maxAbsDiff(gotText, expText) <= 1e-4)
        #expect(Llama4VisionTestHelpers.maxAbsDiff(gotVis, expVis) <= 1e-4)
        #expect(Llama4VisionTestHelpers.maxAbsDiff(gotProj, expText) <= 1e-4)
        #expect(Llama4VisionTestHelpers.maxAbsDiff(gotGate, expGate) <= 1e-4)
        #expect(Llama4VisionTestHelpers.maxAbsDiff(gotUp, expUp) <= 1e-4)
    }

    @Test("HF vision and projector checkpoint aliases round-trip cleanly into Llama4Model while text-only configs strip vision keys")
    func visionCheckpointRoundTripAndTextOnlyStrip() throws {
        let base = try Llama4VisionTestHelpers.makeTinyLlama4(seed: 129_702)
        let aliased = try Llama4VisionTestHelpers.hfAliasedWeights(from: base)
        let reloaded = try Llama4Model(configurationData: Data(Llama4Model.tinyConfigJSON.utf8))
        let mapped = reloaded.sanitize(weights: aliased)
        try reloaded.update(parameters: ModuleParameters.unflattened(mapped), verify: .all)
        eval(reloaded)

        let imgVals: [Float] = (0 ..< 3 * 28 * 28).map { Float(($0 * 11 + 5) % 23) / 23.0 - 0.5 }
        let img = MLXArray(imgVals, [1, 3, 28, 28])
        let toks = MLXArray([Int32(3), 19, 42, 7])[.newAxis]
        #expect(Llama4VisionTestHelpers.maxAbsDiff(base(toks, cache: nil), reloaded(toks, cache: nil)) <= 1e-5)
        #expect(Llama4VisionTestHelpers.maxAbsDiff(try base.encodeVision(img), try reloaded.encodeVision(img)) <= 1e-5)

        var noVision = base.configuration
        noVision.visionConfig = nil
        let stripped = Llama4Checkpoint.sanitize(aliased, config: noVision)
        #expect(stripped.keys.allSatisfy { !$0.hasPrefix("vision_model.") && !$0.hasPrefix("multi_modal_projector.") })
    }

    @Test("Resident vs ExpertStreamingLoader streamed MoE greedy token, logit, and multimodal parity on safetensors directory")
    func residentVsExpertStreamingMoEParity() async throws {
        await MLXInferenceEngine.registerAliases()
        let dir = try Llama4VisionTestHelpers.saveTinyLlama4Directory()
        defer { try? FileManager.default.removeItem(at: dir) }

        let residentContainer = try await loadModelContainer(from: dir, using: ByteTokenizerLoader())
        let resident = try await ExpertStreamingParityTests.outputs(residentContainer)
        let fullStreamed = try await ExpertStreamingParityTests.streamed(dir, cache: ByteCount(1 << 30))
        let total = try #require(await fullStreamed.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })

        var halfStreamed: ModelContainer?
        for budget in [ByteCount(1 << 30), max(ByteCount(1), total / 2)] {
            let container = budget == ByteCount(1 << 30)
                ? fullStreamed
                : try await ExpertStreamingParityTests.streamed(dir, cache: budget)
            if budget != ByteCount(1 << 30) { halfStreamed = container }
            let streamed = try await ExpertStreamingParityTests.outputs(container)
            let gap = zip(streamed.logits, resident.logits).map { abs($0 - $1) }.max() ?? 1
            let stats = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
            #expect(gap <= 1e-4, "budget=\(budget) gap=\(gap) hits=\(stats.hits) misses=\(stats.misses)")
            #expect(streamed.tokens == resident.tokens)
            #expect(stats.misses > 0)
        }

        let constrained = try #require(halfStreamed)
        let pixelData: [Float] = (0 ..< 3 * 28 * 28).map { Float(($0 * 17 + 3) % 29) / 29.0 - 0.5 }
        let promptIds: [Int32] = [3, 19, 254, 42, 7]
        let decodeIds: [Int32] = [13, 64]
        let resMM = try await Llama4VisionTestHelpers.runMultimodalContainer(
            residentContainer, pixelData: pixelData, promptIds: promptIds, decodeIds: decodeIds
        )
        let strMM = try await Llama4VisionTestHelpers.runMultimodalContainer(
            constrained, pixelData: pixelData, promptIds: promptIds, decodeIds: decodeIds
        )
        let mmGap = zip(resMM.logits, strMM.logits).map { abs($0 - $1) }.max() ?? 1
        #expect(strMM.tokens == resMM.tokens)
        #expect(mmGap <= 1e-4)
    }
}

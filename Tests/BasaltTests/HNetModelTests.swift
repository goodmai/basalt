import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("H-Net configuration, detection, byte tokenizer, and routing core (#1592)")
struct HNetCoreTests {
    @Test("Validates 1-stage and 2-stage configs, modalities, nested arch_layout, and rejects invalid bounds")
    func configurationValidationAndDecoding() throws {
        let cfg1 = try HNetConfiguration(
            stages: 1,
            dModel: [32, 64],
            dIntermediate: [64, 128],
            archLayout: ["m2", "T2", "m2"],
            vocabSize: 256,
            modality: .text1D
        ).validated()
        #expect(cfg1.stages == 1)
        #expect(cfg1.encoderLayout(at: 0) == [HNetLayerSpec(isSSM: true, count: 2)])
        #expect(cfg1.trunkLayout() == [HNetLayerSpec(isSSM: false, count: 2)])
        #expect(cfg1.decoderLayout(at: 0) == [HNetLayerSpec(isSSM: true, count: 2)])

        let nestedJSON = """
        {
            "model_type": "cartesia_hnet",
            "d_model": [32, 64, 96],
            "d_intermediate": [64, 128, 192],
            "arch_layout": ["m1", ["m1", ["T2"], "m1"], "m1"],
            "num_heads": [4, 4, 6],
            "num_key_value_heads": [2, 2, 3],
            "target_ratios": [4.0, 2.0],
            "vocab_size": 256,
            "modality": "video_3d"
        }
        """
        let decoded = try JSONDecoder.json5().decode(HNetConfiguration.self, from: Data(nestedJSON.utf8)).validated()
        #expect(decoded.stages == 2)
        #expect(decoded.modality == .video3D)
        #expect(decoded.archLayout == ["m1", "m1", "T2", "m1", "m1"])

        let imgJSON = """
        {"model_type": "hnet", "d_model": [16, 32], "num_heads": [2, 4], "arch_layout": ["m1", "T1", "m1"], "modality": "2d"}
        """
        let imgCfg = try JSONDecoder.json5().decode(HNetConfiguration.self, from: Data(imgJSON.utf8)).validated()
        #expect(imgCfg.modality == .image2D)

        var badStages = cfg1
        badStages.stages = 3
        #expect(throws: BasaltError.self) { try badStages.validated() }

        var badRatio = cfg1
        badRatio.targetRatios = [1.0]
        #expect(throws: BasaltError.self) { try badRatio.validated() }

        var badDim = cfg1
        badDim.dModel = [32]
        #expect(throws: BasaltError.self) { try badDim.validated() }

        var badVocab = cfg1
        badVocab.vocabSize = 0
        #expect(throws: BasaltError.self) { try badVocab.validated() }
    }

    @Test("Detects H-Net via model_type, arch_layout, or hnet_*.pt checkpoints")
    func detectionCoreRecognizesCartesiaArtifacts() {
        let byType = Data("{\"model_type\": \"hnet\"}".utf8)
        let byLayout = Data("{\"arch_layout\": [\"m4\", [\"T22\"], \"m4\"], \"d_model\": [1024, 1536]}".utf8)
        let unrelated = Data("{\"model_type\": \"llama\", \"hidden_size\": 4096}".utf8)

        #expect(HNetDetectionCore.isHNetConfig(data: byType))
        #expect(HNetDetectionCore.isHNetConfig(data: byLayout))
        #expect(!HNetDetectionCore.isHNetConfig(data: unrelated))
        #expect(HNetDetectionCore.isHNetDirectory(fileNames: ["hnet_1stage_L.pt", "README.md"]))
        #expect(HNetDetectionCore.isHNetDirectory(fileNames: ["hnet_2stage_L.pt"]))
        #expect(!HNetDetectionCore.isHNetDirectory(fileNames: ["model.safetensors"], configData: unrelated))
    }

    @Test("Byte tokenizer round-trips ASCII, Cyrillic, CJK, and emoji with BOS/EOS")
    func byteTokenizerRoundTrip() {
        let tokenizer = HNetByteTokenizer()
        let samples = [
            "Cartesia H-Net 1D/2D/3D",
            "Привет, мир! Иерархическая модель.",
            "动态分块层次序列模型",
            "🚀🧪🔥👩‍🔬",
            "",
        ]
        for text in samples {
            let ids = tokenizer.encode(text, addBOS: true, addEOS: true)
            #expect(ids.first == tokenizer.bosTokenID)
            #expect(ids.last == tokenizer.eosTokenID)
            #expect(ids.allSatisfy { $0 >= 0 && $0 < Int32(tokenizer.vocabSize) })
            #expect(tokenizer.decode(ids) == text)
        }
    }

    @Test("Ratio-Loss reaches exact global minimum 1.0 at F = G = 1/N across target ratios")
    func ratioLossMinimumAtTargetCompression() {
        for n in [2.0, 4.0, 8.0] {
            let stepCount = Int(n) * 4
            let invN = Float(1.0 / n)
            let optProbs = Array(repeating: invN, count: stepCount)
            let optMask = (0 ..< stepCount).map { $0.isMultiple(of: Int(n)) }
            let optLoss = HNetRoutingCore.computeRatioLoss(
                probabilities: optProbs,
                hardMask: optMask,
                targetRatio: n
            )
            #expect(abs(optLoss - 1.0) < 1e-6)

            let allBoundaries = HNetRoutingCore.computeRatioLoss(
                probabilities: Array(repeating: Float(1.0), count: stepCount),
                hardMask: Array(repeating: true, count: stepCount),
                targetRatio: n
            )
            let noBoundaries = HNetRoutingCore.computeRatioLoss(
                probabilities: Array(repeating: Float(0.0), count: stepCount),
                hardMask: Array(repeating: false, count: stepCount),
                targetRatio: n
            )
            #expect(allBoundaries > optLoss)
            #expect(noBoundaries > optLoss)
        }

        let decision = HNetRoutingCore.computeBoundaryDecision(
            cosineSimilarities: [0.8, 1.0, 0.0, -1.0],
            forceFirstBoundary: true
        )
        #expect(decision.probabilities == [1.0, 0.0, 0.5, 1.0])
        #expect(decision.hardMask == [true, false, true, true])
        #expect(decision.chunkIndices == [0, 2, 3])
    }

    @Test("Maps Cartesia PyTorch keys and protects H-Net routing/SSM gate weights")
    func weightKeyMappingAndProtection() {
        let expected: [(String, String?)] = [
            ("embeddings.weight", "embeddings.weight"),
            ("lm_head.weight", "lm_head.weight"),
            ("backbone.norm_f.weight", "norm_f.weight"),
            ("backbone.routing_module.q_proj_layer.weight", "stages.0.routing_module.q_proj_layer.weight"),
            ("backbone.routing_module.k_proj_layer.weight", "stages.0.routing_module.k_proj_layer.weight"),
            ("backbone.residual_proj.weight", "stages.0.dechunk.residual_proj.weight"),
            ("backbone.pad_dimension", "stages.0.pad_dimension"),
            ("backbone.encoder.layers.0.mixer.in_proj_ba.weight", "stages.0.encoder.layers.0.ssm.in_proj_ba.weight"),
            ("backbone.encoder.layers.0.mixer.dt_proj.weight", "stages.0.encoder.layers.0.ssm.dt_proj.weight"),
            ("backbone.encoder.layers.0.mixer.conv1d.weight", "stages.0.encoder.layers.0.ssm.conv_weight"),
            ("backbone.encoder.layers.0.mixer.out_proj.weight", "stages.0.encoder.layers.0.ssm.out_proj.weight"),
            ("backbone.main_network.layers.0.mixer.out_proj.weight", "trunk.layers.0.attn.o_proj.weight"),
            ("backbone.main_network.routing_module.q_proj_layer.weight", "stages.1.routing_module.q_proj_layer.weight"),
            ("backbone.main_network.main_network.layers.1.mlp.fc2.weight", "trunk.layers.1.attn.down_proj.weight"),
            ("backbone.main_network.layers.0.rotary_emb.inv_freq", nil),
        ]
        for (raw, mapped) in expected {
            #expect(HNetModel.mapCartesiaPyTorchWeightKey(raw) == mapped)
        }

        #expect(HNetRoutingCore.isProtectedHNetWeightKey("stages.0.routing_module.q_proj_layer.weight"))
        #expect(HNetRoutingCore.isProtectedHNetWeightKey("stages.1.dechunk.residual_proj.weight"))
        #expect(HNetRoutingCore.isProtectedHNetWeightKey("stages.0.encoder.layers.0.ssm.in_proj_ba.weight"))
        #expect(HNetRoutingCore.isProtectedHNetWeightKey("stages.0.decoder.layers.0.ssm.dt_proj.weight"))
        #expect(!HNetRoutingCore.isProtectedHNetWeightKey("trunk.layers.0.attn.down_proj.weight"))
    }
}

@Suite("H-Net 1-stage and 2-stage inference, streaming parity, and atomic rollback (#1592)", .serialized)
struct HNetInferenceTests {
    static func makeTinyConfig(stages: Int) throws -> HNetConfiguration {
        var cfg: HNetConfiguration
        if stages == 1 {
            cfg = HNetConfiguration(
                stages: 1,
                dModel: [16, 24],
                dIntermediate: [32, 48],
                archLayout: ["m1", "T1", "m1"],
                vocabSize: 256
            )
            cfg.numHeads = [2, 2]
            cfg.numKVHeads = [2, 2]
            cfg.targetRatios = [2.0]
        } else {
            cfg = HNetConfiguration(
                stages: 2,
                dModel: [16, 24, 32],
                dIntermediate: [32, 48, 64],
                archLayout: ["m1", "m1", "T1", "m1", "m1"],
                vocabSize: 256
            )
            cfg.numHeads = [2, 2, 4]
            cfg.numKVHeads = [2, 2, 2]
            cfg.targetRatios = [2.0, 2.0]
        }
        return try cfg.validated()
    }

    @Test("1-stage and 2-stage H-Net forward produces finite logits and valid routing metrics", arguments: [1, 2])
    func forwardShapeAndFiniteness(stages: Int) throws {
        let cfg = try Self.makeTinyConfig(stages: stages)
        let model = try HNetModel(cfg)
        let tokens = MLXArray(HNetByteTokenizer().encode("Hello H-Net!"))
        let res = model.forwardWithRoutingMetrics(tokens, cache: nil)
        eval(res.logits, res.ratioLoss)
        #expect(res.logits.shape == [1, tokens.dim(0), cfg.vocabSize])
        let logitsAllFinite = res.logits.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(logitsAllFinite)
        #expect(res.ratioLoss.item(Float.self).isFinite)
        #expect(res.boundaryRate > 0.0 && res.boundaryRate <= 1.0)
        #expect(!model.kvHeads.isEmpty)
        #expect(!model.loraLayers.isEmpty)
    }

    @Test("Token-by-token streaming matches uncached prefill for 1-stage and 2-stage H-Net", arguments: [1, 2])
    func streamingMatchesUncachedPrefill(stages: Int) throws {
        let cfg = try Self.makeTinyConfig(stages: stages)
        let model = try HNetModel(cfg)
        let tokenIDs = HNetByteTokenizer().encode("abcXYZ12")
        let fullTokens = MLXArray(tokenIDs).reshaped(1, tokenIDs.count)

        let uncached = model(fullTokens, cache: nil)
        eval(uncached)
        let expectedValues = uncached.asArray(Float.self)

        let cache = try model.newCache(parameters: nil)
        var streamedSteps: [MLXArray] = []
        for tokenID in tokenIDs {
            let step = MLXArray([tokenID]).reshaped(1, 1)
            let stepLogits = model(step, cache: cache)
            streamedSteps.append(stepLogits)
        }
        let streamed = concatenated(streamedSteps, axis: 1)
        eval(streamed)
        let actualValues = streamed.asArray(Float.self)

        #expect(actualValues.count == expectedValues.count)
        let maxDiff = zip(expectedValues, actualValues).reduce(Float(0)) { acc, pair in
            Swift.max(acc, abs(pair.0 - pair.1))
        }
        #expect(maxDiff < 1e-4)
        #expect(argMax(uncached, axis: -1).asArray(Int32.self) == argMax(streamed, axis: -1).asArray(Int32.self))
        #expect(cache.hnetCache?.offset == tokenIDs.count)
    }

    @Test("HNetCache snapshot and atomic rollback restore bit-exact logits across speculative steps")
    func cacheSnapshotAndAtomicRollback() throws {
        let cfg = try Self.makeTinyConfig(stages: 2)
        let model = try HNetModel(cfg)
        let cache = try model.newCache(parameters: nil)
        let hnetCache = try #require(cache.hnetCache)

        let prefixIDs: [Int32] = [254, 72, 101, 108]
        _ = model(MLXArray(prefixIDs).reshaped(1, prefixIDs.count), cache: cache)
        eval(cache)
        #expect(hnetCache.offset == prefixIDs.count)

        let speculativeIDs: [Int32] = [108, 111, 33]
        var firstPass: [MLXArray] = []
        for tid in speculativeIDs {
            firstPass.append(model(MLXArray([tid]).reshaped(1, 1), cache: cache))
        }
        let firstCat = concatenated(firstPass, axis: 1)
        eval(firstCat)
        let expected = firstCat.asArray(Float.self)
        #expect(hnetCache.offset == prefixIDs.count + speculativeIDs.count)

        #expect(!hnetCache.rollback(toOffset: 999))
        #expect(hnetCache.offset == prefixIDs.count + speculativeIDs.count)

        #expect(hnetCache.rollback(toOffset: prefixIDs.count))
        #expect(hnetCache.offset == prefixIDs.count)

        var secondPass: [MLXArray] = []
        for tid in speculativeIDs {
            secondPass.append(model(MLXArray([tid]).reshaped(1, 1), cache: cache))
        }
        let secondCat = concatenated(secondPass, axis: 1)
        eval(secondCat)
        let replayed = secondCat.asArray(Float.self)

        #expect(replayed.count == expected.count)
        let maxDiff = zip(expected, replayed).reduce(Float(0)) { acc, pair in
            Swift.max(acc, abs(pair.0 - pair.1))
        }
        #expect(maxDiff == 0.0)

        let trimmed = hnetCache.trim(speculativeIDs.count)
        #expect(trimmed == speculativeIDs.count)
        #expect(hnetCache.offset == prefixIDs.count)

        #expect(hnetCache.rollback(toOffset: 0))
        #expect(hnetCache.offset == 0)
        #expect(hnetCache.innerState().isEmpty)
    }

    @Test("HNetCache marks snapshot-only, refuses mid-batch trim, invalidates stale history on restore, and matches fresh 5-token replay")
    func cacheSnapshotOnlyAndMidBatchSpeculativeReplay() throws {
        let cfg = try Self.makeTinyConfig(stages: 2)
        let model = try HNetModel(cfg)
        let cache = try model.newCache(parameters: nil)
        let hnetCache = try #require(cache.hnetCache)
        #expect(hnetCache.isTrimmable == false)
        #expect(hnetCache.isTrimmable(after: 1) == false)
        #expect(hnetCache.isSnapshotOnly == true)

        let prefix4: [Int32] = [254, 72, 101, 108]
        let batch3: [Int32] = [108, 111, 33]
        let probe: [Int32] = [63]
        _ = model(MLXArray(prefix4).reshaped(1, 4), cache: cache)
        eval(cache)
        let snap4 = hnetCache.captureSnapshot()
        #expect(hnetCache.offset == 4)

        _ = model(MLXArray(batch3).reshaped(1, 3), cache: cache)
        eval(cache)
        #expect(hnetCache.offset == 7)
        #expect(hnetCache.trim(2) == 0)
        #expect(hnetCache.offset == 7)

        hnetCache.restore(from: snap4)
        #expect(hnetCache.offset == 4)
        #expect(hnetCache.rollbackPointCount == 0)
        _ = model(MLXArray([batch3[0]]).reshaped(1, 1), cache: cache)
        let nextAfterReplay = model(MLXArray(probe).reshaped(1, 1), cache: cache)
        eval(nextAfterReplay)
        #expect(hnetCache.offset == 6)

        let freshCache = try model.newCache(parameters: nil)
        let fiveTokens = prefix4 + [batch3[0]]
        _ = model(MLXArray(fiveTokens).reshaped(1, 5), cache: freshCache)
        let freshNext = model(MLXArray(probe).reshaped(1, 1), cache: freshCache)
        eval(freshNext)
        #expect(freshCache.hnetCache?.offset == 6)

        let diff = abs(nextAfterReplay - freshNext).max().item(Float.self)
        #expect(diff < 1e-4)
    }

    @Test("Sanitize transposes PyTorch conv1d weights and drops rotary buffers")
    func sanitizeCartesiaWeights() throws {
        let cfg = try Self.makeTinyConfig(stages: 1)
        let model = try HNetModel(cfg)
        let rawWeights: [String: MLXArray] = [
            "backbone.encoder.layers.0.mixer.conv1d.weight": MLXArray.zeros([16, 1, 4]),
            "backbone.main_network.layers.0.rotary_emb.inv_freq": MLXArray.ones([4]),
            "backbone.routing_module.q_proj_layer.weight": MLXArray.ones([16, 16]),
        ]
        let sanitized = model.sanitize(weights: rawWeights)
        #expect(sanitized["stages.0.encoder.layers.0.ssm.conv_weight"]?.shape == [4, 16])
        #expect(sanitized["stages.0.routing_module.q_proj_layer.weight"]?.shape == [16, 16])
        #expect(sanitized.count == 2)
    }
}

extension HNetInferenceTests {
    @Test("Dechunk EMA advances only at boundaries in prefill and cached steps", arguments: [1, 2])
    func dechunkEMAAtBoundaries(stages: Int) throws {
        let model: HNetModel
        if stages == 1 {
            model = try #require(TinyModel.make(.hnet) as? HNetModel)
        } else {
            model = try HNetModel(Self.makeTinyConfig(stages: stages))
        }
        try #require(model.stageModules.count == stages)
        let expected: [Float] = [0, 3, 3, 7.9995]
        for stage in model.stageModules {
            let full = dechunk(stage, [0, 4, 99, 8], probabilities: [1, 0.75, 0.25, 1])
            let error = MLX.abs(full.output - MLXArray(expected).reshaped(1, 4, 1)).max()
            #expect(error.item(Float.self) < 1e-5)
            let prefix = dechunk(stage, [0, 4], probabilities: [1, 0.75])
            let held = dechunk(stage, [99], probabilities: [0.25], state: prefix.nextState)
            let ema = try #require(held.nextState.emaState)
            let selected = try #require(held.nextState.selectedOutput)
            #expect(MLX.abs(held.output - Float(3)).max().item(Float.self) == 0)
            #expect(MLX.abs(ema - Float(3)).max().item(Float.self) == 0)
            #expect(MLX.abs(selected - Float(4)).max().item(Float.self) == 0)
            let next = dechunk(stage, [8], probabilities: [1], state: held.nextState)
            #expect(MLX.abs(next.output - expected[3]).max().item(Float.self) < 1e-5)
        }
    }

    private func dechunk(
        _ stage: HNetStageModule,
        _ values: [Float],
        probabilities: [Float],
        state: HNetDeChunkState = .init()
    ) -> HNetDeChunkResult {
        let shape = [1, values.count, stage.outerDim]
        let hidden = broadcast(MLXArray(values).reshaped(1, values.count, 1), to: shape)
        let p = MLXArray(probabilities).reshaped(1, values.count)
        let mask = p .>= Float(0.5)
        let routing = HNetRoutingOutput(
            boundaryProbabilities: p,
            hardMask: mask,
            lastKey: MLXArray.zeros([1, 1, stage.outerDim]),
            ratioLoss: MLXArray(Float(0)),
            boundaryFraction: mask.asType(.float32).mean()
        )
        let chunked = stage.chunkLayer(hidden, routing: routing)
        return stage.dechunk(
            chunkOutputs: chunked.selectedHidden,
            chunked: chunked,
            routing: routing,
            residual: MLXArray.zeros(shape),
            state: state
        )
    }
}

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("NVIDIA Nemotron-Labs-Cascade-3-30B-A3B: config normalization, 128-expert stacking, DFlash2/EAGLE-3 taps and MambaCache rollback (#1685)", .serialized)
struct NemotronCascade3Tests {
    @Test("Cascade-3 config normalization preserves BF16 over float32 dtype, handles scalar and array eos_token_id, and retains MoE routing metadata")
    func cascade3ConfigNormalization() throws {
        let liveLikeJSON = """
            {"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h",
             "dtype": "float32", "torch_dtype": "bfloat16", "eos_token_id": 11,
             "vocab_size": 131072, "hidden_size": 2688, "num_hidden_layers": 52,
             "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
             "mamba_num_heads": 64, "mamba_head_dim": 64, "ssm_state_size": 128,
             "conv_kernel": 4, "n_groups": 8, "intermediate_size": 1856,
             "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712,
             "n_routed_experts": 128, "num_experts_per_tok": 6, "n_shared_experts": 1,
             "n_group": 1, "topk_group": 1, "norm_topk_prob": true, "routed_scaling_factor": 2.5,
             "mlp_hidden_act": "relu2", "rescale_prenorm_residual": true,
             "max_position_embeddings": 1048576,
             "hybrid_override_pattern": "\(TinyModel.cascade3Pattern)"}
            """
        let normalizedScalar = try NemotronLightningModel.normalizeConfigurationData(Data(liveLikeJSON.utf8))
        let scalarObj = try #require(JSONSerialization.jsonObject(with: normalizedScalar.data) as? [String: Any])
        #expect(scalarObj["dtype"] as? String == "bfloat16")
        #expect(scalarObj["torch_dtype"] as? String == "bfloat16")
        #expect(normalizedScalar.metadata.effectiveDType == "bfloat16")
        #expect(normalizedScalar.metadata.eosTokenIds == [11])
        #expect(normalizedScalar.metadata.nGroups == 8)
        #expect(normalizedScalar.metadata.nGroup == 1)
        #expect(normalizedScalar.metadata.topkGroup == 1)
        #expect(normalizedScalar.metadata.routedScalingFactor == 2.5)
        #expect(normalizedScalar.metadata.rescalePrenormResidual == true)
        #expect(normalizedScalar.metadata.mlpHiddenAct == "relu2")
        #expect(normalizedScalar.metadata.maxPositionEmbeddings == 1_048_576)

        let decoded = try JSONDecoder.json5().decode(NemotronHConfiguration.self, from: normalizedScalar.data)
        #expect(decoded.numHiddenLayers == 52)
        #expect(decoded.hybridOverridePattern.count == 52)
        #expect(decoded.nRoutedExperts == 128)
        #expect(decoded.numExpertsPerTok == 6)
        #expect(decoded.nGroups == 8)
        #expect(decoded.nGroup == 1)
        #expect(decoded.routedScalingFactor == 2.5)

        let arrayJSON = liveLikeJSON.replacingOccurrences(of: "\"eos_token_id\": 11", with: "\"eos_token_id\": [2, 11, 11]")
        let normalizedArray = try NemotronLightningModel.normalizeConfigurationData(Data(arrayJSON.utf8))
        #expect(normalizedArray.metadata.eosTokenIds == [2, 11])
        #expect(NemotronLightningMetadata.parseEOSTokenIDs(true).isEmpty)
        #expect(NemotronLightningMetadata.resolveEffectiveDType(dtype: "bfloat16", torchDType: "float32") == "bfloat16")
    }

    @Test("NemotronLightningModel stacks all 128 routed experts into switch_mlp fc1/fc2 keys and matches TinyModel cascade3 forward shapes")
    func stacks128ExpertsAndUpdatesModel() throws {
        let cfg = """
            {"model_type": "nemotron_h", "dtype": "float32", "torch_dtype": "bfloat16", "eos_token_id": [2, 11],
             "vocab_size": 64, "hidden_size": 16, "num_hidden_layers": 1,
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
             "mamba_num_heads": 8, "mamba_head_dim": 8, "ssm_state_size": 8,
             "conv_kernel": 4, "n_groups": 8, "intermediate_size": 16,
             "moe_intermediate_size": 8, "moe_shared_expert_intermediate_size": 16,
             "n_routed_experts": 128, "num_experts_per_tok": 6, "n_shared_experts": 1,
             "n_group": 1, "topk_group": 1, "norm_topk_prob": true, "routed_scaling_factor": 2.5,
             "hybrid_override_pattern": "E", "tie_word_embeddings": true}
            """
        let model = try withRandomState(MLXRandom.RandomState(seed: 16851)) {
            try NemotronLightningModel(configurationData: Data(cfg.utf8))
        }
        eval(model)
        var raw = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        for (src, dst) in [("up_proj", "fc1"), ("down_proj", "fc2")] {
            let removed = raw.removeValue(forKey: "backbone.layers.0.mixer.switch_mlp.\(dst).weight")
            let stacked = try #require(removed)
            #expect(stacked.dim(0) == 128)
            for idx in 0 ..< 128 {
                raw["backbone.layers.0.mixer.experts.\(idx).\(src).weight"] = stacked[idx]
            }
        }
        let sanitized = model.sanitize(weights: raw)
        #expect(sanitized["backbone.layers.0.mixer.switch_mlp.fc1.weight"]?.shape == [128, 8, 16])
        #expect(sanitized["backbone.layers.0.mixer.switch_mlp.fc2.weight"]?.shape == [128, 16, 8])
        #expect(!sanitized.keys.contains { $0.contains(".experts.") })
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        let logits = model(MLXArray([Int32(1), 5, 9]).reshaped(1, 3), cache: try model.newCache(parameters: nil))
        eval(logits)
        #expect(logits.shape == [1, 3, 64])
    }

    @Test("NemotronMambaCache rewind and HybridCacheCheckpoint rollback preserve exact recurrent state and logits across all rejection depths (#228)")
    func mambaCacheRollbackParity() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16852)
        let prompt = MLXArray([Int32(2), 5, 9, 13]).reshaped(1, 4)
        let verifyTokens = [Int32(17), 21, 25, 29, 33]
        let continuation = MLXArray([Int32(41)]).reshaped(1, 1)
        var emit = LMOutput.State()
        emit[mtpEmitFlagKey] = true

        #expect((model as any SpeculativeCacheRewindModel).maximumNativeTargetCacheRewind == 16)
        let baseCache = try model.newCache(parameters: nil)
        #expect(baseCache.contains { $0 is NemotronMambaCache })
        #expect(!baseCache.contains { $0 is MambaCache })
        if let sampleMamba = baseCache.first(where: { $0 is NemotronMambaCache }) as? NemotronMambaCache {
            #expect(sampleMamba.copy() is NemotronMambaCache)
        }
        _ = model(prompt, cache: baseCache)
        let baseSnapshot = model.snapshotCache(baseCache)

        for rejected in 1 ... 4 {
            let specCache = try model.newCache(parameters: nil)
            model.restoreCache(baseSnapshot, into: specCache)
            NemotronLightningModel.armRewind(in: specCache)
            let verifyOut = model(
                LMInput.Text(tokens: MLXArray(verifyTokens).reshaped(1, verifyTokens.count)),
                cache: specCache,
                state: emit
            )
            eval(verifyOut.logits)
            #expect(verifyOut.logits.shape == [1, verifyTokens.count, 256])
            #expect(specCache.allSatisfy { $0.isTrimmable })
            #expect(trimPromptCache(specCache, numTokens: rejected) == rejected)
            NemotronLightningModel.disarmRewind(in: specCache)
            #expect(specCache.compactMap { $0 as? NemotronMambaCache }.allSatisfy { $0.checkpointCount == 0 && !$0.isRewindArmed })

            let refCache = try model.newCache(parameters: nil)
            model.restoreCache(baseSnapshot, into: refCache)
            let keptCount = verifyTokens.count - rejected
            let kept = MLXArray(Array(verifyTokens.prefix(keptCount))).reshaped(1, keptCount)
            _ = model(kept, cache: refCache)

            let specNext = model(continuation, cache: specCache)
            let refNext = model(continuation, cache: refCache)
            eval(specNext, refNext)
            let diff = abs(specNext.asType(.float32) - refNext.asType(.float32)).max().item(Float.self)
            #expect(diff <= 1e-4)
            #expect(argMax(specNext, axis: -1).asArray(Int.self) == argMax(refNext, axis: -1).asArray(Int.self))

            for (lhs, rhs) in zip(specCache, refCache) {
                if let lm = lhs as? NemotronMambaCache, let rm = rhs as? NemotronMambaCache {
                    let l0 = try #require(lm[0])
                    let r0 = try #require(rm[0])
                    let l1 = try #require(lm[1])
                    let r1 = try #require(rm[1])
                    eval(l0, r0, l1, r1)
                    #expect(abs(l0.asType(.float32) - r0.asType(.float32)).max().item(Float.self) <= 1e-5)
                    #expect(abs(l1.asType(.float32) - r1.asType(.float32)).max().item(Float.self) <= 1e-5)
                } else {
                    #expect(lhs.offset == rhs.offset)
                }
            }
        }
    }

    @Test("KVCacheStorage staged rollback and rewindLastRound preserve exact NemotronMambaCache state and logits (#228)")
    func mambaCacheStagedRoundRollbackParity() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16852)
        let prompt = MLXArray([Int32(2), 5, 9, 13]).reshaped(1, 4)
        let stagedTokens = [Int32(17), 21, 25, 29]
        let continuation = MLXArray([Int32(41)]).reshaped(1, 1)
        var emit = LMOutput.State()
        emit[mtpEmitFlagKey] = true

        let baseCache = try model.newCache(parameters: nil)
        _ = model(prompt, cache: baseCache)
        let baseSnapshot = model.snapshotCache(baseCache)

        let stagedCache = try model.newCache(parameters: nil)
        model.restoreCache(baseSnapshot, into: stagedCache)
        let storage = KVCacheStorage(stagedCache)
        #expect(storage.beginRound(maximumPositions: 4) == nil)
        NemotronLightningModel.armRewind(in: stagedCache)
        let probe = try #require(storage.beginRound(maximumPositions: 4))
        _ = model(LMInput.Text(tokens: MLXArray(stagedTokens).reshaped(1, 4)), cache: probe.caches, state: emit)
        _ = storage.rollback(probe)
        #expect(storage.processedTokenCount == prompt.dim(1))
        #expect(stagedCache.allSatisfy { $0.offset == prompt.dim(1) })

        let round = try #require(storage.beginRound(maximumPositions: 4))
        _ = model(LMInput.Text(tokens: MLXArray(stagedTokens).reshaped(1, 4)), cache: round.caches, state: emit)
        _ = storage.commit(round, retaining: 3)
        #expect(storage.rewindLastRound(2) == 2)
        #expect(storage.processedTokenCount == prompt.dim(1) + 1)
        #expect(stagedCache.allSatisfy { $0.offset == prompt.dim(1) + 1 })
        NemotronLightningModel.disarmRewind(in: stagedCache)

        let stagedRef = try model.newCache(parameters: nil)
        model.restoreCache(baseSnapshot, into: stagedRef)
        _ = model(MLXArray([stagedTokens[0]]).reshaped(1, 1), cache: stagedRef)
        let stagedNext = model(continuation, cache: stagedCache)
        let stagedRefNext = model(continuation, cache: stagedRef)
        eval(stagedNext, stagedRefNext)
        #expect(abs(stagedNext.asType(.float32) - stagedRefNext.asType(.float32)).max().item(Float.self) <= 1e-4)
        #expect(argMax(stagedNext, axis: -1).asArray(Int.self) == argMax(stagedRefNext, axis: -1).asArray(Int.self))
    }
}

extension NemotronCascade3Tests {
    @Test("DFlash2AuxHiddenProbe preset and scaled layer taps match across direct, wrapped, rewind and missing-layer paths (#228)")
    func dflash2AuxHiddenProbeParity() throws {
        let preset = NemotronLightningModel.makeCascade3DFlash2Config()
        #expect(preset.targetLayerIds == [20, 27, 34, 43, 49])
        #expect(preset.targetHiddenSize == 2688)

        let model = try TinyModel.makeNemotronCascade3(seed: 16853)
        let tokens = MLXArray([Int32(3), 7, 11, 15, 19]).reshaped(1, 5)
        var dflashCfg = DFlash2Config(
            hiddenSize: 64,
            numHiddenLayers: 1,
            numAttentionHeads: 2,
            blockSize: 4,
            maskTokenId: 1,
            targetLayerIds: [0, 1, 2, 3]
        )
        dflashCfg.targetHiddenSize = 64
        let wrapped = DFlashAuxTargetModel(inner: model, config: dflashCfg)
        var emit = LMOutput.State()
        emit[mtpEmitFlagKey] = true

        let directTaps = model.captureAuxLayerTaps(tokens, cache: try model.newCache(parameters: nil), targetLayerIds: [0, 1, 2, 3])
        let wrappedOut = wrapped(LMInput.Text(tokens: tokens), cache: try wrapped.newCache(parameters: nil), state: emit)
        let aux = try #require(wrappedOut.state?[mtpLastHiddenStatesKey])
        eval(directTaps.logits, wrappedOut.logits, aux)
        #expect(aux.shape == [1, 5, 256])
        #expect(abs(wrappedOut.logits.asType(.float32) - directTaps.logits.asType(.float32)).max().item(Float.self) <= 1e-4)
        for (slot, layerID) in [0, 1, 2, 3].enumerated() {
            let expected = try #require(directTaps.layers[layerID])
            let slice = aux[0..., 0..., (slot * 64) ..< ((slot + 1) * 64)]
            eval(expected, slice)
            #expect(abs(slice.asType(.float32) - expected.asType(.float32)).max().item(Float.self) <= 1e-4)
        }

        let singleTok = MLXArray([Int32(7)]).reshaped(1, 1)
        let singleOut = wrapped(LMInput.Text(tokens: singleTok), cache: try wrapped.newCache(parameters: nil), state: emit)
        let singleAux = try #require(singleOut.state?[mtpLastHiddenStatesKey])
        eval(singleAux)
        #expect(singleAux.shape == [1, 1, 256])

        var missingCfg = dflashCfg
        missingCfg.targetLayerIds = [0, 99]
        let missingWrapped = DFlashAuxTargetModel(inner: model, config: missingCfg)
        let missingOut = missingWrapped(LMInput.Text(tokens: tokens), cache: try missingWrapped.newCache(parameters: nil), state: emit)
        #expect(missingOut.state?[mtpLastHiddenStatesKey] == nil)

        let dummyDraft = DFlash2DraftModel(dflashCfg)
        let adapter = DFlashSidecarAdapter(draftModel: dummyDraft, targetHiddenSize: 64)
        #expect(DFlashAuxTargetModel.wrapIfNeeded(model, drafter: adapter) is DFlashAuxTargetModel)
        model.dflashTargetLayerIds = [0, 1, 2, 3]
        #expect(!(DFlashAuxTargetModel.wrapIfNeeded(model, drafter: adapter) is DFlashAuxTargetModel))
    }

    @Test("EAGLE-3 presets expose Cascade2 and Nano-30B layer taps and produce exact fused features on TinyModel cascade3")
    func eagle3AuxLayerTapParity() throws {
        #expect(EAGLE3LayerTapConfig.cascade2Eagle3.layerIds == [2, 26, 48])
        #expect(EAGLE3LayerTapConfig.nano30BEagle3.layerIds == [5, 26, 42])

        let model = try TinyModel.makeNemotronCascade3(seed: 16854)
        let tapCfg = EAGLE3LayerTapConfig(lowLayer: 0, midLayer: 2, highLayer: 3)
        let tokens = MLXArray([Int32(4), 8, 12, 16]).reshaped(1, 4)
        let features = try #require(model.captureEagle3Features(tokens, cache: try model.newCache(parameters: nil), tapConfig: tapCfg))
        eval(features.logits, features.low, features.mid, features.high)
        #expect(features.low.shape == [1, 4, 64])
        #expect(features.mid.shape == [1, 4, 64])
        #expect(features.high.shape == [1, 4, 64])

        model.eagle3TapConfig = tapCfg
        var emit = LMOutput.State()
        emit[mtpEmitFlagKey] = true
        let emitOut = model(LMInput.Text(tokens: tokens), cache: try model.newCache(parameters: nil), state: emit)
        let fused = try #require(emitOut.state?[mtpLastHiddenStatesKey])
        eval(fused)
        #expect(fused.shape == [1, 4, 192])
        #expect(abs(fused[0..., 0..., 0 ..< 64].asType(.float32) - features.low.asType(.float32)).max().item(Float.self) <= 1e-4)
        #expect(abs(fused[0..., 0..., 64 ..< 128].asType(.float32) - features.mid.asType(.float32)).max().item(Float.self) <= 1e-4)
        #expect(abs(fused[0..., 0..., 128 ..< 192].asType(.float32) - features.high.asType(.float32)).max().item(Float.self) <= 1e-4)
        let missingEagle = model.captureEagle3Features(tokens, cache: nil, tapConfig: EAGLE3LayerTapConfig(lowLayer: 0, midLayer: 2, highLayer: 99))
        #expect(missingEagle == nil)
    }

    @Test("NemotronTokenizerAlignment fails closed on vocab size mismatch, missing SHA256, and SHA256 mismatch")
    func tokenizerAlignmentFailsClosed() throws {
        try NemotronTokenizerAlignment.validate(
            expectedVocabSize: 131_072,
            actualVocabSize: 131_072,
            expectedSHA256: "ABCD",
            actualSHA256: "abcd"
        )
        #expect(throws: NemotronTokenizerAlignmentError.vocabSizeMismatch(expected: 131_072, actual: 128_256)) {
            try NemotronTokenizerAlignment.validate(expectedVocabSize: 131_072, actualVocabSize: 128_256)
        }
        #expect(throws: NemotronTokenizerAlignmentError.missingTokenizerSHA256(expected: "deadbeef")) {
            try NemotronTokenizerAlignment.validate(
                expectedVocabSize: 131_072,
                actualVocabSize: 131_072,
                expectedSHA256: "deadbeef",
                actualSHA256: nil
            )
        }
        #expect(throws: NemotronTokenizerAlignmentError.sha256Mismatch(expected: "deadbeef", actual: "cafebabe")) {
            try NemotronTokenizerAlignment.validate(
                expectedVocabSize: 131_072,
                actualVocabSize: 131_072,
                expectedSHA256: "deadbeef",
                actualSHA256: "cafebabe"
            )
        }

        let dir = FileManager.default.temporaryDirectory.appending(path: "nemotron-tok-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data("{}".utf8).write(to: dir.appending(component: "tokenizer.json"))
        let actualSHA = try #require(QualityReference.tokenizerSha(modelDirectory: dir))
        try NemotronTokenizerAlignment.validateSHA256(
            in: dir,
            expectedVocabSize: 131_072,
            actualVocabSize: 131_072,
            expectedSHA256: actualSHA
        )
        #expect(throws: NemotronTokenizerAlignmentError.sha256Mismatch(expected: "0000", actual: actualSHA)) {
            try NemotronTokenizerAlignment.validateSHA256(
                in: dir,
                expectedVocabSize: 131_072,
                actualVocabSize: 131_072,
                expectedSHA256: "0000"
            )
        }
    }
}

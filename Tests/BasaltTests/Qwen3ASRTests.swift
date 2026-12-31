import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum Qwen3ASRTestJSON {
    static let asr06BHF = """
        {"model_type":"qwen3_asr","architectures":["Qwen3ASRForConditionalGeneration"],
         "audio_token_id":151676,"audio_start_token_id":151669,"audio_end_token_id":151670,"timestamp_token_id":151705,
         "audio_config":{"model_type":"qwen3_asr_encoder","num_mel_bins":128,"downsample_hidden_size":480,
          "d_model":896,"encoder_layers":18,"encoder_attention_heads":14,"encoder_ffn_dim":3584,"output_dim":1024,
          "n_window":50,"n_window_infer":800,"conv_chunksize":500,"activation_function":"gelu"},
         "text_config":{"model_type":"qwen3","vocab_size":151936,"hidden_size":1024,"intermediate_size":3072,
          "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,
          "rms_norm_eps":1e-6,"rope_theta":1000000.0,"max_position_embeddings":65536,"tie_word_embeddings":true}}
        """

    static let asr17BHF = """
        {"model_type":"qwen3_asr","architectures":["Qwen3ASRForConditionalGeneration"],
         "audio_token_id":151676,"timestamp_token_id":151705,
         "audio_config":{"model_type":"qwen3_asr_encoder","num_mel_bins":128,"downsample_hidden_size":480,
          "d_model":1024,"encoder_layers":24,"encoder_attention_heads":16,"encoder_ffn_dim":4096,"output_dim":2048,
          "n_window":50,"n_window_infer":800,"conv_chunksize":500,"activation_function":"gelu"},
         "text_config":{"model_type":"qwen3","vocab_size":151936,"hidden_size":2048,"intermediate_size":6144,
          "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,
          "rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":1000000.0},"tie_word_embeddings":true,"eos_token_id":[151645,151643]}}
        """

    static let asr06BNativeThinker = """
        {"model_type":"qwen3_asr","support_languages":["Chinese","English","Japanese"],"timestamp_token_id":151705,
         "thinker_config":{"audio_token_id":151676,"audio_start_token_id":151669,"audio_end_token_id":151670,
          "audio_config":{"model_type":"qwen3_asr_audio_encoder","num_mel_bins":128,"downsample_hidden_size":480,
           "d_model":896,"encoder_layers":18,"encoder_attention_heads":14,"encoder_ffn_dim":3584,"output_dim":1024,
           "n_window":50,"n_window_infer":800,"conv_chunksize":500,"activation_function":"gelu"},
          "text_config":{"model_type":"qwen3","vocab_size":151936,"hidden_size":1024,"intermediate_size":3072,
           "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,
           "rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true}}}
        """

    static let forcedAligner06BHF = """
        {"model_type":"qwen3_asr","architectures":["Qwen3ASRForTokenClassification"],
         "audio_token_id":151676,"timestamp_token_id":151705,"timestamp_segment_time":80,"classify_num":5000,
         "audio_config":{"model_type":"qwen3_asr_encoder","num_mel_bins":128,"downsample_hidden_size":480,
          "d_model":1024,"encoder_layers":24,"encoder_attention_heads":16,"encoder_ffn_dim":4096,"output_dim":1024,
          "n_window":50,"n_window_infer":800,"conv_chunksize":500,"activation_function":"gelu"},
         "text_config":{"model_type":"qwen3","vocab_size":151936,"hidden_size":1024,"intermediate_size":3072,
          "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,
          "rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":false}}
        """

    static let forcedAligner06BNative = """
        {"model_type":"qwen3_asr","timestamp_segment_time":80,"timestamp_token_id":151705,
         "support_languages":["Chinese","English"],
         "thinker_config":{"audio_token_id":151676,"classify_num":5000,
          "audio_config":{"model_type":"qwen3_asr_audio_encoder","num_mel_bins":128,"downsample_hidden_size":480,
           "d_model":1024,"encoder_layers":24,"encoder_attention_heads":16,"encoder_ffn_dim":4096,"output_dim":1024,
           "n_window":50,"n_window_infer":800,"conv_chunksize":500,"activation_function":"gelu"},
          "text_config":{"model_type":"qwen3","vocab_size":151936,"hidden_size":1024,"intermediate_size":3072,
           "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,
           "rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":false}}}
        """

    static let qwen3Omni30BA3B = """
        {"model_type":"qwen3_omni_moe",
         "thinker_config":{"audio_token_id":151675,
          "audio_config":{"model_type":"qwen3_omni_moe_audio_encoder","num_mel_bins":128,"downsample_hidden_size":480,
           "d_model":1280,"encoder_layers":32,"encoder_attention_heads":20,"encoder_ffn_dim":5120,"output_dim":2048,
           "n_window":50,"n_window_infer":800,"conv_chunksize":500,"activation_function":"gelu"}}}
        """

    static func toPyTorchWeights(
        _ mlxWeights: [String: MLXArray],
        layout: String,
        taskMode: Qwen3ASRTaskMode
    ) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (key, value) in mlxWeights {
            let exportedValue = (key == "audio_tower.conv2d1.weight"
                || key == "audio_tower.conv2d2.weight"
                || key == "audio_tower.conv2d3.weight")
                ? value.transposed(0, 3, 1, 2)
                : value
            let exportedKey: String
            if layout == "hf" {
                if key.hasPrefix("audio_tower.projector.") {
                    exportedKey = "model.multi_modal_projector." + key.dropFirst("audio_tower.projector.".count)
                } else if key.hasPrefix("audio_tower.") {
                    exportedKey = "model." + key
                } else if key.hasPrefix("language_model.") {
                    exportedKey = "model." + key
                } else {
                    exportedKey = key
                }
            } else {
                if key.hasPrefix("audio_tower.projector.linear_1.") {
                    exportedKey = "thinker.audio_tower.proj1." + key.dropFirst("audio_tower.projector.linear_1.".count)
                } else if key.hasPrefix("audio_tower.projector.linear_2.") {
                    exportedKey = "thinker.audio_tower.proj2." + key.dropFirst("audio_tower.projector.linear_2.".count)
                } else if key.hasPrefix("audio_tower.") {
                    exportedKey = "thinker." + key
                } else if key.hasPrefix("language_model.") {
                    exportedKey = "thinker.model." + key.dropFirst("language_model.".count)
                } else if key == "score.weight" && taskMode == .forcedAlign {
                    exportedKey = "thinker.lm_head.weight"
                } else {
                    exportedKey = "thinker." + key
                }
            }
            out[exportedKey] = exportedValue
        }
        return out
    }
}

@Suite("Qwen3ASRTests", .serialized)
struct Qwen3ASRTests {
    @Test("Decodes official Qwen3-ASR 0.6B-hf, 1.7B-hf, native thinker_config, ForcedAligner, and Qwen3-Omni-30B-A3B audio tower configs")
    func decodesOfficialHFAndThinkerConfigs() throws {
        let decoder = JSONDecoder.json5()
        let asr06 = try decoder.decode(Qwen3ASRConfiguration.self, from: Data(Qwen3ASRTestJSON.asr06BHF.utf8)).validated()
        #expect(asr06.taskMode == .transcribe)
        #expect(asr06.audioConfig.dModel == 896 && asr06.audioConfig.encoderLayers == 18 && asr06.audioConfig.encoderAttentionHeads == 14)
        #expect(asr06.audioConfig.convOutInputDim == 7680 && asr06.audioConfig.windowTokenLength == 104)
        #expect(asr06.audioConfig.outputTokenCount(forMelFrames: 100) == 13)
        #expect(asr06.audioConfig.outputTokenCount(forMelFrames: 250) == 33)
        #expect(asr06.textConfig.hiddenSize == 1024 && asr06.textConfig.headDim == 128 && asr06.audioTokenId == 151_676)

        let asr17 = try decoder.decode(Qwen3ASRConfiguration.self, from: Data(Qwen3ASRTestJSON.asr17BHF.utf8)).validated()
        #expect(asr17.taskMode == .transcribe && asr17.audioConfig.dModel == 1024 && asr17.audioConfig.encoderLayers == 24)
        #expect(asr17.audioConfig.outputDim == 2048 && asr17.textConfig.hiddenSize == 2048 && asr17.textConfig.eosTokenIds == [151_645, 151_643])

        let thinker06 = try decoder.decode(Qwen3ASRConfiguration.self, from: Data(Qwen3ASRTestJSON.asr06BNativeThinker.utf8)).validated()
        #expect(thinker06.taskMode == .transcribe && thinker06.audioConfig.modelType == "qwen3_asr_audio_encoder")
        #expect(thinker06.supportLanguages == ["Chinese", "English", "Japanese"])
        #expect(thinker06.audioStartTokenId == 151_669 && thinker06.audioEndTokenId == 151_670)

        let alignerHF = try decoder.decode(Qwen3ASRConfiguration.self, from: Data(Qwen3ASRTestJSON.forcedAligner06BHF.utf8)).validated()
        #expect(alignerHF.taskMode == .forcedAlign && alignerHF.classifyNum == 5000 && alignerHF.timestampSegmentTimeMs == 80.0)
        #expect(alignerHF.timestampTokenId == 151_705 && alignerHF.audioConfig.dModel == 1024 && alignerHF.audioConfig.outputDim == 1024)

        let alignerNative = try decoder.decode(Qwen3ASRConfiguration.self, from: Data(Qwen3ASRTestJSON.forcedAligner06BNative.utf8)).validated()
        #expect(alignerNative.taskMode == .forcedAlign && alignerNative.classifyNum == 5000 && alignerNative.timestampSegmentTimeMs == 80.0)

        let omniAudio = try Qwen3ASRAudioConfig.decodeFromModelConfig(data: Data(Qwen3ASRTestJSON.qwen3Omni30BA3B.utf8))
        #expect(omniAudio.modelType == "qwen3_omni_moe_audio_encoder")
        #expect(omniAudio.dModel == 1280 && omniAudio.encoderLayers == 32 && omniAudio.encoderAttentionHeads == 20)
        #expect(omniAudio.encoderFfnDim == 5120 && omniAudio.outputDim == 2048 && omniAudio.convOutInputDim == 7680)
    }

    @Test("Validation fails closed on invalid mel bins, zero layers, bad ratios, bad segment ms, and mismatched dimensions")
    func validationFailsClosed() throws {
        let base = TinyModel.Family.qwen3ForcedAlignerConfig
        let mutated: [String] = [
            base.replacingOccurrences(of: #""num_mel_bins":16"#, with: #""num_mel_bins":4"#),
            base.replacingOccurrences(of: #""encoder_layers":2"#, with: #""encoder_layers":0"#),
            base.replacingOccurrences(of: #""d_model":32"#, with: #""d_model":31"#),
            base.replacingOccurrences(of: #""encoder_attention_heads":4"#, with: #""encoder_attention_heads":3"#),
            base.replacingOccurrences(of: #""n_window_infer":16"#, with: #""n_window_infer":12"#),
            base.replacingOccurrences(of: #""activation_function":"gelu""#, with: #""activation_function":"invalid_act""#),
            base.replacingOccurrences(of: #""output_dim":64"#, with: #""output_dim":32"#),
            base.replacingOccurrences(of: #""timestamp_segment_time":80"#, with: #""timestamp_segment_time":0"#),
            base.replacingOccurrences(of: #""classify_num":32"#, with: #""classify_num":0"#),
            base.replacingOccurrences(of: #""audio_token_id":250"#, with: #""audio_token_id":512"#),
        ]
        let decoder = JSONDecoder.json5()
        for raw in mutated {
            let decoded = try decoder.decode(Qwen3ASRConfiguration.self, from: Data(raw.utf8))
            #expect(throws: BasaltError.self) {
                _ = try decoded.validated()
            }
        }
    }

    @Test("Weight key mapper canonicalizes both -hf and native thinker layouts and detects Conv2d OIHW weights")
    func weightKeyCanonicalizationAndConv2dDetection() throws {
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("model.audio_tower.conv2d1.weight") == "audio_tower.conv2d1.weight")
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("model.multi_modal_projector.linear_1.weight") == "audio_tower.projector.linear_1.weight")
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("model.multi_modal_projector.linear_2.bias") == "audio_tower.projector.linear_2.bias")
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("model.language_model.layers.0.self_attn.q_norm.weight") == "language_model.layers.0.self_attn.q_norm.weight")
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("thinker.audio_tower.conv2d2.weight") == "audio_tower.conv2d2.weight")
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("thinker.audio_tower.proj1.weight") == "audio_tower.projector.linear_1.weight")
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("thinker.audio_tower.proj2.bias") == "audio_tower.projector.linear_2.bias")
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("thinker.model.embed_tokens.weight") == "language_model.embed_tokens.weight")
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("lm_head.weight", taskMode: .transcribe, tieWordEmbeddings: true) == nil)
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("thinker.lm_head.weight", taskMode: .transcribe, tieWordEmbeddings: false) == "lm_head.weight")
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("score.weight", taskMode: .forcedAlign, tieWordEmbeddings: false) == "score.weight")
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("thinker.lm_head.weight", taskMode: .forcedAlign, tieWordEmbeddings: false) == "score.weight")
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("talker.model.embed_tokens.weight") == nil)
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("thinker.visual.blocks.0.attn.qkv.weight") == nil)
        #expect(Qwen3ASRWeightKeyMapper.canonicalize("model.audio_tower.positional_embedding") == nil)

        let audioCfg = Qwen3ASRAudioConfig { $0.downsampleHiddenSize = 480 }
        #expect(Qwen3ASRWeightKeyMapper.needsConv2dOIHWToOHWITranspose(canonicalKey: "audio_tower.conv2d1.weight", tensorShape: [480, 1, 3, 3], audioConfig: audioCfg))
        #expect(!Qwen3ASRWeightKeyMapper.needsConv2dOIHWToOHWITranspose(canonicalKey: "audio_tower.conv2d1.weight", tensorShape: [480, 3, 3, 1], audioConfig: audioCfg))
        #expect(Qwen3ASRWeightKeyMapper.needsConv2dOIHWToOHWITranspose(canonicalKey: "audio_tower.conv2d2.weight", tensorShape: [480, 480, 3, 3], audioConfig: audioCfg))
        #expect(!Qwen3ASRWeightKeyMapper.needsConv2dOIHWToOHWITranspose(canonicalKey: "audio_tower.conv2d2.weight", tensorShape: [480, 3, 3, 480], audioConfig: audioCfg))
    }
}

extension Qwen3ASRTests {
    @Test("Sanitizing PyTorch -hf and native thinker checkpoints reproduces exact TinyModel outputs and supports optional ln_post")
    func sanitizeParityForHFAndThinkerCheckpoints() throws {
        let reference = try #require(try TinyModel.make(.qwen3ASR) as? Qwen3ASRModel)
        let mlxWeights = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())
        let mel = MLXRandom.normal([1, 16, 24], key: MLXRandom.key(186401))
        let ids = MLXArray([Int32(10), 250, 250, 250, 20, 30]).reshaped(1, 6)
        let refLogits = try reference.forwardLogits(inputIds: ids, melFeatures: mel)
        eval(refLogits)

        for layout in ["hf", "thinker"] {
            var ptWeights = Qwen3ASRTestJSON.toPyTorchWeights(mlxWeights, layout: layout, taskMode: .transcribe)
            ptWeights["thinker.visual.blocks.0.weight"] = MLXArray.zeros([4, 4])
            ptWeights["talker.codec_head.weight"] = MLXArray.zeros([4, 4])
            let reloaded = try Qwen3ASRModel(configurationData: Data(TinyModel.Family.qwen3ASRConfig.utf8))
            let sanitized = reloaded.sanitize(weights: ptWeights)
            try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
            eval(reloaded)
            let actual = try reloaded.forwardLogits(inputIds: ids, melFeatures: mel)
            eval(actual)
            #expect(MLX.abs(actual - refLogits).max().item(Float.self) == 0, "layout \(layout)")
        }

        var withoutLnPost = Qwen3ASRTestJSON.toPyTorchWeights(mlxWeights, layout: "hf", taskMode: .transcribe)
        withoutLnPost.removeValue(forKey: "model.audio_tower.ln_post.weight")
        withoutLnPost.removeValue(forKey: "model.audio_tower.ln_post.bias")
        let noLnPostModel = try Qwen3ASRModel(configurationData: Data(TinyModel.Family.qwen3ASRConfig.utf8))
        let sanitizedNoLn = noLnPostModel.sanitize(weights: withoutLnPost)
        #expect(!noLnPostModel.audioTower.hasPostLayerNorm)
        try noLnPostModel.update(parameters: ModuleParameters.unflattened(sanitizedNoLn), verify: [.all])
        eval(noLnPostModel)
        let out = try noLnPostModel.forwardLogits(inputIds: ids, melFeatures: mel)
        eval(out)
        #expect(out.shape == [1, 6, 256])
        #expect(isNaN(out).sum().item(Int.self) == 0)
    }

    @Test("Audio tower handles multi-chunk conv sub-batching, windowed attention, Qwen3-Omni config, and causal audio injection")
    func audioTowerWindowingOmniAndInjection() throws {
        let model = try #require(try TinyModel.make(.qwen3ASR) as? Qwen3ASRModel)
        let mel36 = MLXRandom.normal([1, 16, 36], key: MLXRandom.key(186402))
        let encoded = model.encodeAudio(mel36)
        let transposedMel = model.encodeAudio(mel36.transposed(0, 2, 1))
        eval(encoded, transposedMel)
        #expect(encoded.shape == [1, model.configuration.audioConfig.outputTokenCount(forMelFrames: 36), 64])
        #expect(encoded.dim(1) == 5)
        #expect(MLX.abs(encoded - transposedMel).max().item(Float.self) == 0)

        let melAlt = MLXRandom.normal([1, 16, 36], key: MLXRandom.key(186403))
        let ids = MLXArray([Int32(5), 7, 250, 250, 250, 250, 250, 11, 13]).reshaped(1, 9)
        let logitsA = try model.forwardLogits(inputIds: ids, melFeatures: mel36)
        let logitsB = try model.forwardLogits(inputIds: ids, melFeatures: melAlt)
        eval(logitsA, logitsB)
        #expect(MLX.abs(logitsA[0, ..<2] - logitsB[0, ..<2]).max().item(Float.self) == 0)
        #expect(MLX.abs(logitsA[0, 2...] - logitsB[0, 2...]).max().item(Float.self) > 1e-4)

        let wrongIds = MLXArray([Int32(5), 250, 250, 11]).reshaped(1, 4)
        #expect(throws: BasaltError.self) {
            _ = try model.forwardLogits(inputIds: wrongIds, melFeatures: mel36)
        }

        let tinyOmniAudio = try Qwen3ASRAudioConfig {
            $0.modelType = "qwen3_omni_moe_audio_encoder"
            $0.numMelBins = 16
            $0.downsampleHiddenSize = 8
            $0.dModel = 40
            $0.encoderLayers = 2
            $0.encoderAttentionHeads = 4
            $0.encoderFfnDim = 80
            $0.outputDim = 48
            $0.nWindow = 4
            $0.nWindowInfer = 16
            $0.convChunksize = 2
        }.validated()
        let omniTower = withRandomState(MLXRandom.RandomState(seed: 186404)) { Qwen3ASRAudioTower(tinyOmniAudio) }
        eval(omniTower)
        let omniOut = omniTower(mel36)
        eval(omniOut)
        #expect(omniOut.shape == [1, 5, 48])
        #expect(isNaN(omniOut).sum().item(Int.self) == 0)

        let rawOmniWeights = Dictionary(uniqueKeysWithValues: omniTower.parameters().flattened().map { key, val in
            let ptVal = Qwen4AuTGGUFKeyMapper.isConv2dWeightKey(key)
                ? val.transposed(0, 3, 1, 2)
                : val
            let mappedKey = key.hasPrefix("projector.linear_1.")
                ? "thinker.audio_tower.proj1." + key.dropFirst("projector.linear_1.".count)
                : key.hasPrefix("projector.linear_2.")
                    ? "thinker.audio_tower.proj2." + key.dropFirst("projector.linear_2.".count)
                    : "thinker.audio_tower." + key
            return (mappedKey, ptVal)
        })
        let reloadedTower = Qwen3ASRAudioTower(tinyOmniAudio)
        let sanitizedTower = Qwen3ASRAudioTower.sanitizeAudioTowerWeights(rawOmniWeights, config: tinyOmniAudio)
        try reloadedTower.update(parameters: ModuleParameters.unflattened(sanitizedTower), verify: [.all])
        eval(reloadedTower)
        let omniOut2 = reloadedTower(mel36)
        eval(omniOut2)
        #expect(MLX.abs(omniOut - omniOut2).max().item(Float.self) == 0)
    }
}

extension Qwen3ASRTests {
    @Test("Multimodal prepare and cached autoregressive decode match single-pass multimodal forward exactly")
    func multimodalPrefillAndCachedDecodeParity() throws {
        let model = try #require(try TinyModel.make(.qwen3ASR) as? Qwen3ASRModel)
        let mel = MLXRandom.normal([1, 16, 24], key: MLXRandom.key(186405))
        let promptTokens: [Int32] = [12, 248, 250, 250, 250, 249, 19]
        let ids = MLXArray(promptTokens).reshaped(1, promptTokens.count)

        let cache = try model.newCache(parameters: nil)
        let lmInput = LMInput(text: LMInput.Text(tokens: ids), audio: LMInput.ProcessedAudio(features: mel))
        let prepared = try model.prepare(lmInput, cache: cache, state: nil, prefill: PrefillParameters(stepSize: 4))
        guard case .logits(let initialOut) = prepared else {
            Issue.record("Expected .logits from multimodal prepare")
            return
        }
        let continuation: [Int32] = [31, 32, 33, 34, 35]
        var cachedSteps = [initialOut.logits[0, -1].asType(.float32)]
        for token in continuation {
            let nextLogits = model(MLXArray([token]).reshaped(1, 1), cache: cache)[0, -1].asType(.float32)
            cachedSteps.append(nextLogits)
        }

        let fullSeq = promptTokens + continuation
        let uncached = try model.forwardLogits(inputIds: MLXArray(fullSeq).reshaped(1, fullSeq.count), melFeatures: mel)
        eval(uncached)
        let startIdx = promptTokens.count - 1
        for step in 0 ..< cachedSteps.count {
            let refStep = uncached[0, startIdx + step].asType(.float32)
            #expect(MLX.abs(cachedSteps[step] - refStep).max().item(Float.self) < 1e-4, "step \(step)")
            #expect(argMax(refStep).item(Int32.self) == argMax(cachedSteps[step]).item(Int32.self))
        }

        let pcm = (0 ..< 1_600).map { Float(sin(Double($0) * 0.05)) * 0.2 }
        let transcript = try model.transcribe(audio: pcm, tokenizer: ByteTokenizer(), temperature: 0, language: "en", maxTokens: 6)
        #expect(!transcript.isEmpty)
    }

    @Test("ForcedAligner predicts class logits, decodes monotonic 80ms word timestamps, and enforces fail-closed bounds")
    func forcedAlignerAndTimestampCore() throws {
        let words = ["hello", "qwen", "world"]
        let repaired = try Qwen3ForcedAlignmentCore.decodeWordTimestamps(
            classIndices: [1, 2, 10, 4, 5, 6],
            words: words,
            segmentTimeMs: 80.0,
            maxDurationMs: 450.0,
            classifyNum: 32
        )
        #expect(repaired.count == 3)
        #expect(repaired.map(\.startClassIndex) == [1, 3, 5])
        #expect(repaired.map(\.endClassIndex) == [2, 4, 6])
        #expect(repaired[0].startMs == 80.0 && repaired[0].endMs == 160.0)
        #expect(repaired[1].startMs == 240.0 && repaired[1].endMs == 320.0)
        #expect(repaired[2].startMs == 400.0 && repaired[2].endMs == 450.0)

        #expect(Qwen3ForcedAlignmentCore.repairMonotonic([20, 2, 4, 6]) == [2, 2, 4, 6])
        #expect(Qwen3ForcedAlignmentCore.repairMonotonic([1, 2, 4, 0]) == [1, 2, 4, 4])
        #expect(Qwen3ForcedAlignmentCore.repairMonotonic([2, 99, 88, 8]) == [2, 4, 6, 8])

        #expect(throws: BasaltError.self) {
            _ = try Qwen3ForcedAlignmentCore.decodeWordTimestamps(classIndices: [1, 2, 3], words: ["a", "b"])
        }
        #expect(throws: BasaltError.self) {
            _ = try Qwen3ForcedAlignmentCore.decodeWordTimestamps(classIndices: [-1, 2], words: ["a"])
        }
        #expect(throws: BasaltError.self) {
            _ = try Qwen3ForcedAlignmentCore.decodeWordTimestamps(classIndices: [1, 2], words: ["a"], segmentTimeMs: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try Qwen3ForcedAlignmentCore.decodeWordTimestamps(classIndices: [1, 2], words: ["a"], maxDurationMs: -10)
        }
        #expect(throws: BasaltError.self) {
            _ = try Qwen3ForcedAlignmentCore.decodeWordTimestamps(classIndices: [1, 40], words: ["a"], classifyNum: 32)
        }

        let aligner = try #require(try TinyModel.make(.qwen3ForcedAligner) as? Qwen3ASRModel)
        let mel = MLXRandom.normal([1, 16, 24], key: MLXRandom.key(186406))
        let alignIds = MLXArray([Int32(248), 250, 250, 250, 249, 40, 251, 251, 41, 251, 251]).reshaped(1, 11)
        let result = try aligner.predictTimestamps(inputIds: alignIds, melFeatures: mel, words: ["hello", "world"], maxDurationMs: 2400.0)
        eval(result.logits)
        #expect(result.logits.shape == [1, 11, 32])
        #expect(result.timestamps.count == 2)
        #expect(result.timestamps[0].startMs <= result.timestamps[0].endMs)
        #expect(result.timestamps[0].endMs <= result.timestamps[1].startMs)
        #expect(result.timestamps[1].endMs <= 2400.0)

        let ptThinker = Qwen3ASRTestJSON.toPyTorchWeights(
            Dictionary(uniqueKeysWithValues: aligner.parameters().flattened()),
            layout: "thinker",
            taskMode: .forcedAlign
        )
        let alignerReloaded = try Qwen3ASRModel(configurationData: Data(TinyModel.Family.qwen3ForcedAlignerConfig.utf8))
        let sanitizedAligner = alignerReloaded.sanitize(weights: ptThinker)
        try alignerReloaded.update(parameters: ModuleParameters.unflattened(sanitizedAligner), verify: [.all])
        eval(alignerReloaded)
        let result2 = try alignerReloaded.predictTimestamps(inputIds: alignIds, melFeatures: mel, words: ["hello", "world"])
        eval(result2.logits)
        #expect(MLX.abs(result.logits - result2.logits).max().item(Float.self) == 0)

        let asr = try #require(try TinyModel.make(.qwen3ASR) as? Qwen3ASRModel)
        #expect(throws: BasaltError.self) {
            _ = try asr.predictTimestamps(inputIds: alignIds, melFeatures: mel, words: ["hello", "world"])
        }
        #expect(throws: BasaltError.self) {
            _ = try aligner.transcribe(audio: [0.1, -0.1, 0.2], tokenizer: ByteTokenizer(), temperature: 0, language: nil, maxTokens: 4)
        }
    }

    @Test("qwen3_asr is registered across LLMTypeRegistry, SpeechRecognitionModel, ModelCapabilities, and HFCoverage")
    func registryCapabilitiesAndHFCoverage() async throws {
        await MLXInferenceEngine.registerAliases()
        #expect(await LLMTypeRegistry.shared.contains(Qwen3ASRModel.modelType))
        #expect(MLXInferenceEngine.transcribesAudio(modelType: Qwen3ASRModel.modelType))
        #expect(MLXInferenceEngine.speechModelType(config: ["model_type": "qwen3_asr"]) == "qwen3_asr")
        let created = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(TinyModel.Family.qwen3ASRConfig.utf8),
            modelType: Qwen3ASRModel.modelType
        )
        #expect(created is Qwen3ASRModel)

        let caps = try #require(ModelCapabilities.of(modelType: Qwen3ASRModel.modelType))
        #expect(caps.allows(.promptCacheReuse))
        #expect(throws: BasaltError.self) {
            try ModelCapabilities.refuseUnverifiedKVBits(.q4, modelType: Qwen3ASRModel.modelType, path: "qwen3_asr")
        }
        #expect(HFSupportedModalities.classify(pipelineTag: nil, modelType: "qwen3_asr") == .automaticSpeechRecognition)
        let entry = HFRepoSnapshotEntry(
            id: "Qwen/Qwen3-ASR-0.6B-hf",
            downloads: 50_000,
            metadata: HFRepoMetadata(pipelineTag: "automatic-speech-recognition", modelType: "qwen3_asr", tags: ["safetensors"]),
            readiness: .blocked(reason: "pending")
        )
        #expect(HFReadinessClassifier.classify(entry: entry, loadableModelTypes: ["qwen3_asr"]) == .go)
    }
}

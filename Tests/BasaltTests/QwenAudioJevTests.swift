import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("QwenAudioJevTests", .serialized)
struct QwenAudioJevTests {
    @Test("Real HF Qwen-Audio-3.1-Jev-Tiny and Full config.json payloads decode and validate with exact audio strides and layer schedules")
    func hfTinyAndFullConfigurationsValidate() throws {
        let tiny = try QwenAudioJevConfiguration.decode(from: Data(TinyModel.Family.hfQwenAudioJevTinyConfig.utf8))
        #expect(tiny.modelType == "qwen_audio_jev")
        #expect(tiny.architectures == ["JevForAudioDecision"])
        #expect(tiny.hiddenSize == 1024 && tiny.maxChoiceOptions == 64 && tiny.maxScoreLevels == 10)
        #expect(tiny.arHeadRemoved && tiny.isTinyVariant)
        #expect(tiny.audioConfig.resolvedConvDim == 1280 && tiny.audioConfig.encoderDim == 1536)
        #expect(tiny.audioConfig.resolvedKVHeads == 8 && tiny.audioConfig.resolvedHeadDim == 128)
        #expect(tiny.audioConfig.blockCausalSize == 4 && tiny.audioConfig.adaptorNumLayers == 0)
        #expect(QwenAudioJevDecisionCore.audioFrameStride(config: tiny.audioConfig) == 16)
        #expect((0 ..< 24).filter { tiny.textConfig.isLinearLayer(at: $0) }.count == 18)
        #expect((0 ..< 24).filter { !tiny.textConfig.isLinearLayer(at: $0) }.count == 6)

        let full = try QwenAudioJevConfiguration.decode(from: Data(TinyModel.Family.hfQwenAudioJevFullConfig.utf8))
        #expect(full.hiddenSize == 2048 && !full.isTinyVariant)
        #expect(full.audioConfig.resolvedConvDim == 1280 && full.audioConfig.resolvedKVHeads == 20)
        #expect(full.audioConfig.resolvedHeadDim == 64 && full.audioConfig.adaptorNumLayers == 2)
        #expect(full.audioConfig.resolvedAdaptorAttentionHeads == 8)
        #expect(QwenAudioJevDecisionCore.audioFrameStride(config: full.audioConfig) == 8)
        #expect(full.textConfig.rotaryDim == 64)
    }

    @Test("Malformed Qwen-Audio-3.1-Jev configurations fail closed with modelConfigurationInvalid")
    func malformedConfigurationsFailClosed() throws {
        let base = TinyModel.Family.hfQwenAudioJevTinyConfig
        let badPayloads: [String] = [
            base.replacingOccurrences(of: "\"model_type\":\"qwen_audio_jev\"", with: "\"model_type\":\"unknown_audio\""),
            base.replacingOccurrences(of: "\"hidden_size\":1024,\"max_choice_options\"", with: "\"hidden_size\":2048,\"max_choice_options\""),
            base.replacingOccurrences(of: "\"kv_heads\":8", with: "\"kv_heads\":5"),
            base.replacingOccurrences(of: "\"head_dim\":128", with: "\"head_dim\":127"),
            base.replacingOccurrences(of: "\"max_choice_options\":64", with: "\"max_choice_options\":1"),
            base.replacingOccurrences(of: "\"max_score_levels\":10", with: "\"max_score_levels\":1"),
            base.replacingOccurrences(of: "\"partial_rotary_factor\":0.25", with: "\"partial_rotary_factor\":0.0"),
            base.replacingOccurrences(of: "\"variant\":\"tiny\"", with: "\"variant\":\"   \""),
            base.replacingOccurrences(of: "\"adaptor_downsample_rate\":4", with: "\"adaptor_downsample_rate\":0"),
        ]
        for payload in badPayloads {
            #expect(throws: BasaltError.self) {
                _ = try QwenAudioJevConfiguration.decode(from: Data(payload.utf8))
            }
        }
        var mismatchedLayers = try QwenAudioJevConfiguration.decode(from: Data(base.utf8))
        mismatchedLayers.textConfig.layerTypes = ["linear_attention", "full_attention"]
        #expect(throws: BasaltError.self) {
            _ = try mismatchedLayers.validated()
        }
    }

    @Test("Decision core computes exact choice softmax, noul sigmoid, and mapped score expectations")
    func decisionCoreMathAndDecoding() throws {
        let config = try QwenAudioJevConfiguration.decode(from: Data(TinyModel.Family.hfQwenAudioJevTinyConfig.utf8))
        var sixtyFourLogits = Array(repeating: -10.0, count: 64)
        sixtyFourLogits[0] = 0.0
        sixtyFourLogits[1] = 2.0
        sixtyFourLogits[2] = 0.0
        let choice = try QwenAudioJevDecisionCore.decodeChoice(
            logits: sixtyFourLogits,
            options: ["speech", "music", "silence"],
            maxChoiceOptions: config.maxChoiceOptions,
            audioFrameCount: 5
        )
        #expect(choice.mode == .choice && choice.selectedIndex == 1 && choice.selectedOption == "music")
        #expect(choice.logits.count == 3 && choice.audioFrameCount == 5)
        #expect(abs(choice.probabilities.reduce(0, +) - 1.0) < 1e-12)
        let expectedTop = exp(2.0) / (2.0 + exp(2.0))
        #expect(abs(choice.probability - expectedTop) < 1e-12)
        #expect(abs((choice.optionProbabilities["music"] ?? 0) - expectedTop) < 1e-12)

        let noulTrue = try QwenAudioJevDecisionCore.decodeNoul(logit: 1.5, audioFrameCount: 3)
        #expect(noulTrue.verdict == true && abs(noulTrue.probability - (1.0 / (1.0 + exp(-1.5)))) < 1e-12)
        let noulZero = try QwenAudioJevDecisionCore.decodeNoul(logit: 0.0)
        #expect(noulZero.verdict == true && abs(noulZero.probability - 0.5) < 1e-12)
        let noulExtreme = try QwenAudioJevDecisionCore.decodeNoul(logit: -500.0)
        #expect(noulExtreme.verdict == false && noulExtreme.probability.isFinite && noulExtreme.probability >= 0.0)

        let score5 = try QwenAudioJevDecisionCore.decodeScore(
            logits: [0.0, 0.0, 0.0, 10.0, 0.0, 99.0, 99.0, 99.0, 99.0, 99.0],
            levels: 5,
            minValue: 1.0,
            maxValue: 5.0,
            maxScoreLevels: config.maxScoreLevels
        )
        #expect(score5.mode == .score && score5.selectedIndex == 3)
        #expect(abs((score5.expectedScore ?? 0) - 4.0) < 1e-3)

        let uniform10 = try QwenAudioJevDecisionCore.decodeScore(
            logits: Array(repeating: 0.0, count: 10),
            levels: 10,
            minValue: 1.0,
            maxValue: 10.0,
            maxScoreLevels: 10
        )
        #expect(abs((uniform10.expectedScore ?? 0) - 5.5) < 1e-12)
    }

    @Test("Decision core rejects out-of-range choice counts, duplicate or blank choices, invalid score ranges, and non-finite logits")
    func decisionCoreRejectsInvalidInputs() throws {
        let config = try QwenAudioJevConfiguration.decode(from: Data(TinyModel.Family.hfQwenAudioJevTinyConfig.utf8))
        let invalidQuestions: [QwenAudioJevQuestionKind] = [
            .choice(options: ["only_one"]),
            .choice(options: (0 ..< 65).map { "opt_\($0)" }),
            .choice(options: ["a", "   "]),
            .choice(options: ["dup", "dup"]),
            .score(levels: 1, minValue: 1.0, maxValue: 5.0),
            .score(levels: 11, minValue: 1.0, maxValue: 5.0),
            .score(levels: 5, minValue: 5.0, maxValue: 1.0),
        ]
        for question in invalidQuestions {
            #expect(throws: BasaltError.self) {
                try QwenAudioJevDecisionCore.validate(question: question, config: config)
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try QwenAudioJevDecisionCore.decodeChoice(logits: [0.1, .nan], options: ["a", "b"], maxChoiceOptions: 64)
        }
        #expect(throws: BasaltError.self) {
            _ = try QwenAudioJevDecisionCore.decodeNoul(logit: .infinity)
        }
        #expect(throws: BasaltError.self) {
            _ = try QwenAudioJevDecisionCore.decodeScore(logits: [0.0, -.infinity], levels: 2, minValue: 1.0, maxValue: 5.0, maxScoreLevels: 10)
        }
    }

    @Test("Slaney mel filterbank and audio frame stride math match live encoder+adaptor output lengths")
    func slaneyMelFilterbankAndFrameStrideMatchLiveEncoder() throws {
        let weights = try QwenAudioJevDecisionCore.slaneyMelFilterbank(numMelBins: 128, fftSize: 400, sampleRate: 16_000)
        #expect(weights.count == 128 * 201)
        #expect(weights.allSatisfy { $0.isFinite && $0 >= 0 })
        #expect((weights.max() ?? 0) > 0)
        #expect(throws: BasaltError.self) {
            _ = try QwenAudioJevDecisionCore.slaneyMelFilterbank(numMelBins: 0, fftSize: 400, sampleRate: 16_000)
        }

        let model = try TinyModel.makeQwenAudioJev()
        for melFrames in [1, 8, 9, 16, 17, 24, 33] {
            let expectedTokens = try QwenAudioJevDecisionCore.downsampledFrameCount(
                melFrames: melFrames,
                config: model.configuration.audioConfig
            )
            let mel = TinyModel.makeQwenAudioJevMel(
                frames: melFrames,
                bins: model.configuration.audioConfig.inputSize,
                seed: UInt64(melFrames)
            )
            let encoded = try model.encodeAudio(mel)
            eval(encoded)
            #expect(encoded.shape == [1, expectedTokens, model.configuration.hiddenSize])
        }
    }
}

extension QwenAudioJevTests {
    @Test("Weight sanitization maps exact HF keys, transposes PyTorch conv layouts, shifts raw Qwen3.5 text norms once, and loads with strict verification")
    func weightSanitizationMatchesExactHFKeyLayout() throws {
        let model = try TinyModel.makeQwenAudioJev()
        let baseParams = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        for key in Self.requiredHFKeys {
            #expect(baseParams[key] != nil)
        }
        #expect(baseParams["jev_decision_head.choice.weight"]?.shape == [64, 64])
        #expect(baseParams["jev_decision_head.noul.weight"]?.shape == [1, 64])
        #expect(baseParams["jev_decision_head.score.weight"]?.shape == [10, 64])

        var rawHF = Self.makeRawPyTorchCheckpoint(from: baseParams)
        rawHF["lm_head.weight"] = MLXArray.zeros([256, 64])
        rawHF["language_model.layers.3.self_attn.rotary_emb.inv_freq"] = MLXArray.zeros([4])
        rawHF["mtp.layers.0.weight"] = MLXArray.zeros([4])

        let sanitized = model.sanitize(weights: rawHF)
        #expect(sanitized["lm_head.weight"] == nil)
        #expect(sanitized["language_model.layers.3.self_attn.rotary_emb.inv_freq"] == nil)
        #expect(sanitized["mtp.layers.0.weight"] == nil)
        #expect(sanitized["audio_encoder.conv1.conv.weight"]?.shape == baseParams["audio_encoder.conv1.conv.weight"]?.shape)
        #expect(sanitized["audio_encoder.conv2.conv.weight"]?.shape == baseParams["audio_encoder.conv2.conv.weight"]?.shape)
        #expect(sanitized["language_model.layers.0.linear_attn.conv1d.weight"]?.shape == baseParams["language_model.layers.0.linear_attn.conv1d.weight"]?.shape)

        let audioNormDiff = try abs(#require(sanitized["audio_encoder.norm.weight"]) - #require(baseParams["audio_encoder.norm.weight"])).max().item(Float.self)
        let textNormDiff = try abs(#require(sanitized["language_model.norm.weight"]) - #require(baseParams["language_model.norm.weight"])).max().item(Float.self)
        let gdnNormDiff = try abs(#require(sanitized["language_model.layers.0.linear_attn.norm.weight"]) - #require(baseParams["language_model.layers.0.linear_attn.norm.weight"])).max().item(Float.self)
        #expect(audioNormDiff < 1e-6 && textNormDiff < 1e-6 && gdnNormDiff < 1e-6)

        let resanitized = model.sanitize(weights: sanitized)
        let secondPassDiff = try abs(#require(resanitized["language_model.norm.weight"]) - #require(sanitized["language_model.norm.weight"])).max().item(Float.self)
        #expect(secondPassDiff < 1e-6)

        let reloaded = try QwenAudioJevModel(configurationData: Data(TinyModel.Family.qwenAudioJevConfig.utf8))
        try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
        eval(reloaded)
    }

    @Test("TinyModel.make(.qwenAudioJev) executes single-pass audio+text decisions across choice, noul, and score deterministically and responds to audio changes (#228)")
    func tinyModelEndToEndAllThreeDecisionModesAndParity() throws {
        let modelA = try TinyModel.makeQwenAudioJev()
        let modelB = try TinyModel.makeQwenAudioJev()
        let melA = TinyModel.makeQwenAudioJevMel(frames: 24, bins: 16, seed: 101)
        let melB = TinyModel.makeQwenAudioJevMel(frames: 24, bins: 16, seed: 202)
        let ids = TinyModel.makeQwenAudioJevInputIds(length: 12, audioStart: 2, audioCount: 3)

        let choiceQuestion = QwenAudioJevQuestionKind.choice(options: ["happy", "sad", "angry", "neutral"])
        let choiceA = try modelA.decide(inputIds: ids, melFeatures: melA, audioSpanStart: 2, question: choiceQuestion)
        let choiceB = try modelB.decide(inputIds: ids, melFeatures: melA, audioSpanStart: 2, question: choiceQuestion)
        let choiceDiff = try modelA.decide(inputIds: ids, melFeatures: melB, audioSpanStart: 2, question: choiceQuestion)
        #expect(choiceA.mode == .choice && choiceA.audioFrameCount == 3)
        #expect(choiceA.selectedIndex == choiceB.selectedIndex && choiceA.selectedOption == choiceB.selectedOption)
        #expect(Self.maxAbsDiff(choiceA.logits, choiceB.logits) < 1e-6)
        #expect(Self.maxAbsDiff(choiceA.logits, choiceDiff.logits) > 1e-4)
        #expect(abs(choiceA.probabilities.reduce(0, +) - 1.0) < 1e-9)

        let noulA = try modelA.decide(inputIds: ids, melFeatures: melA, audioSpanStart: 2, question: .noul)
        let noulB = try modelB.decide(inputIds: ids, melFeatures: melA, audioSpanStart: 2, question: .noul)
        #expect(noulA.mode == .noul && noulA.verdict == noulB.verdict)
        #expect(noulA.probability.isFinite && (0.0 ... 1.0).contains(noulA.probability))
        #expect(Self.maxAbsDiff(noulA.logits, noulB.logits) < 1e-6)

        let scoreQuestion = QwenAudioJevQuestionKind.score(levels: 5, minValue: 1.0, maxValue: 5.0)
        let scoreA = try modelA.decide(inputIds: ids, melFeatures: melA, audioSpanStart: 2, question: scoreQuestion)
        let scoreB = try modelB.decide(inputIds: ids, melFeatures: melA, audioSpanStart: 2, question: scoreQuestion)
        let expectedScore = try #require(scoreA.expectedScore)
        #expect(scoreA.mode == .score && expectedScore.isFinite && (1.0 ... 5.0).contains(expectedScore))
        #expect(Self.maxAbsDiff(scoreA.logits, scoreB.logits) < 1e-6)

        let (refHidden, refAudioFrames) = try modelA.forwardMultimodalHidden(inputIds: ids, melFeatures: melA, audioSpanStart: 2)
        let refChoice = modelA.jevDecisionHead.choice(refHidden[0, 11, 0...].expandedDimensions(axis: 0)).asType(.float32).reshaped(-1)
        eval(refChoice)
        let refSlice = Array(refChoice.asArray(Float.self).map(Double.init).prefix(4))
        #expect(refAudioFrames == 3 && Self.maxAbsDiff(choiceA.logits, refSlice) < 1e-5)
    }

    @Test("Full-variant Qwen-Audio-3.1-Jev with adaptor transformer layers and PCM-to-mel pipeline runs end-to-end cleanly")
    func fullVariantWithAdaptorLayersAndPCMPipeline() throws {
        let fullModel = try TinyModel.makeQwenAudioJevFullVariant()
        #expect(fullModel.audioAdaptor.layers?.count == 2)
        let pcm = (0 ..< 3200).map { idx in Float(sin(2.0 * Double.pi * 440.0 * Double(idx) / 16_000.0)) * 0.25 }
        let mel = try QwenAudioJevAudioEncoder.logMelSpectrogram(pcm, numMelBins: fullModel.configuration.audioConfig.inputSize)
        eval(mel)
        let expectedAudio = try QwenAudioJevDecisionCore.downsampledFrameCount(
            melFrames: mel.dim(1),
            config: fullModel.configuration.audioConfig
        )
        let ids = TinyModel.makeQwenAudioJevInputIds(length: expectedAudio + 4, audioStart: 1, audioCount: expectedAudio)
        let result = try fullModel.decide(
            inputIds: ids,
            melFeatures: mel,
            audioSpanStart: 1,
            decisionPosition: expectedAudio + 3,
            question: .score(levels: 5, minValue: 1.0, maxValue: 5.0)
        )
        #expect(result.audioFrameCount == expectedAudio)
        #expect((result.expectedScore ?? 0).isFinite)
        #expect(result.probabilities.allSatisfy { $0.isFinite && $0 >= 0 })
    }

    @Test("Model registry, capabilities, probe skip, and LanguageModel AR-removal contract are wired cleanly")
    func registryCapabilitiesAndLanguageModelContract() async throws {
        await MLXInferenceEngine.registerAliases()
        for alias in QwenAudioJevModel.supportedModelTypes {
            #expect(await LLMTypeRegistry.shared.contains(alias))
            #expect(await VLMTypeRegistry.shared.contains(alias))
            let caps = try #require(ModelCapabilities.of(modelType: alias))
            #expect(caps.verified.isEmpty)
        }
        let created = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(TinyModel.Family.qwenAudioJevConfig.utf8),
            modelType: QwenAudioJevModel.modelType
        )
        let jevModel = try #require(created as? QwenAudioJevModel)
        #expect(MLXInferenceEngine.skipsTeacherForcedProbe(jevModel))
        #expect(!TinyModel.Family.qwenAudioJev.decodesTokenByToken)

        let ids = TinyModel.makeQwenAudioJevInputIds(length: 6, audioStart: 0, audioCount: 0)
        let lmLogits = jevModel(ids, cache: nil)
        eval(lmLogits)
        #expect(lmLogits.shape == [1, 6, 64] && MLX.isFinite(lmLogits).all().item(Bool.self))

        let cache = try jevModel.newCache(parameters: nil)
        #expect(cache.count == 4 && cache[0] is MambaCache && !(cache[3] is MambaCache))

        let lmInput = LMInput(tokens: ids.reshaped(-1))
        #expect(throws: BasaltError.self) {
            _ = try jevModel.prepare(lmInput, cache: cache, state: nil, prefill: .init())
        }
    }
}

extension QwenAudioJevTests {
    private static let requiredHFKeys: [String] = [
        "audio_encoder.conv1.conv.weight",
        "audio_encoder.conv1.conv.bias",
        "audio_encoder.conv2.conv.weight",
        "audio_encoder.conv2.conv.bias",
        "audio_encoder.layers.0.input_layernorm.weight",
        "audio_encoder.layers.0.post_attention_layernorm.weight",
        "audio_encoder.layers.0.self_attn.q_proj.weight",
        "audio_encoder.layers.0.self_attn.k_proj.weight",
        "audio_encoder.layers.0.self_attn.v_proj.weight",
        "audio_encoder.layers.0.self_attn.o_proj.weight",
        "audio_encoder.layers.0.mlp.gate_proj.weight",
        "audio_encoder.layers.0.mlp.up_proj.weight",
        "audio_encoder.layers.0.mlp.down_proj.weight",
        "audio_encoder.norm.weight",
        "audio_adaptor.linear1.weight",
        "audio_adaptor.linear1.bias",
        "audio_adaptor.linear2.weight",
        "audio_adaptor.linear2.bias",
        "language_model.embed_tokens.weight",
        "language_model.layers.0.linear_attn.conv1d.weight",
        "language_model.layers.3.self_attn.q_proj.weight",
        "language_model.norm.weight",
        "jev_decision_head.choice.weight",
        "jev_decision_head.choice.bias",
        "jev_decision_head.noul.weight",
        "jev_decision_head.noul.bias",
        "jev_decision_head.score.weight",
        "jev_decision_head.score.bias",
    ]

    private static func makeRawPyTorchCheckpoint(from base: [String: MLXArray]) -> [String: MLXArray] {
        let textNormSuffixes = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "language_model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        ]
        var raw: [String: MLXArray] = [:]
        raw.reserveCapacity(base.count + 3)
        for (key, value) in base {
            if key.hasPrefix("audio_encoder.conv"), key.hasSuffix(".conv.weight"), value.ndim == 3 {
                raw[key] = value.transposed(0, 2, 1)
            } else if key.hasPrefix("language_model."), key.contains("conv1d.weight"), value.ndim == 3 {
                raw[key] = value.movedAxis(source: 1, destination: 2)
            } else if key.hasPrefix("language_model."), value.ndim == 1,
                      textNormSuffixes.contains(where: { key.hasSuffix($0) }) {
                raw[key] = value - MLXArray(1, dtype: value.dtype)
            } else {
                raw[key] = value
            }
        }
        return raw
    }

    private static func maxAbsDiff(_ lhs: [Double], _ rhs: [Double]) -> Double {
        guard lhs.count == rhs.count else { return .infinity }
        return zip(lhs, rhs).map { abs($0 - $1) }.max() ?? 0.0
    }
}

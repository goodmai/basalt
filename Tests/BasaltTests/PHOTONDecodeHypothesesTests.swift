@testable import BasaltCLI
import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("PHOTON 3-Hypothesis Decode Speedup & Parity (#1351, #1419, #1400, #1392)")
struct PHOTONDecodeHypothesesTests {
    private static func makeTinyPHOTON(
        decodingMode: PHOTONDecodingMode = .recGen,
        tieEmbeddings: Bool = true
    ) throws -> PHOTONModel {
        let json = """
        {
          "model_type": "photon",
          "vocab_size": 128,
          "levels": 2,
          "chunk_factors": [4, 2],
          "conditioning_lengths": [2, 1],
          "hidden_dim": 64,
          "encoder_embed_dim": 64,
          "intermediate_dim": 128,
          "num_layers": 2,
          "num_heads": 4,
          "num_kv_heads": 2,
          "num_global_key_value_heads": 1,
          "head_dim": 16,
          "global_head_dim": 32,
          "attention_k_eq_v": true,
          "sliding_window": 8,
          "hidden_activation": "gelu_pytorch_tanh",
          "final_logit_softcapping": 30.0,
          "rms_norm_eps": 1e-6,
          "rope_theta": 10000.0,
          "full_rope_theta": 1000000.0,
          "full_partial_rotary_factor": 0.25,
          "tie_word_embeddings": \(tieEmbeddings ? "true" : "false"),
          "chunker_type": "linear",
          "converter_type": "conv1d",
          "decoding_mode": "\(decodingMode.rawValue)",
          "qk_norm": true,
          "v_norm": true,
          "layer_scalar": true,
          "four_norm_block": true,
          "donor_architecture": "gemma4_unified_text",
          "use_encoder_bos_latent": true,
          "level_specs": [
            {
              "encoder_layer_types": ["sliding_attention"],
              "decoder_layer_types": ["sliding_attention", "full_attention"]
            },
            {
              "encoder_layer_types": ["sliding_attention", "full_attention"],
              "decoder_layer_types": ["sliding_attention"]
            }
          ]
        }
        """
        return try PHOTONModel(configurationData: Data(json.utf8))
    }

    private static func runIterator<T: TokenIteratorProtocol>(_ iterator: inout T, count: Int) -> [Int] {
        var out: [Int] = []
        for _ in 0 ..< count {
            guard let tok = iterator.next() else { break }
            out.append(tok)
        }
        return out
    }

    @Test("H1 shortlist slices tied/untied/quantized heads with 1/8 OOV auto-fallback and matches sliced full logits")
    func shortlistSlicingFallbackAndLogits() throws {
        for (tieEmbeddings, quantizeModel) in [(true, false), (false, false), (true, true)] {
            let model = try Self.makeTinyPHOTON(tieEmbeddings: tieEmbeddings)
            if quantizeModel {
                MLXNN.quantize(model: model, groupSize: 64, bits: 4)
            }
            try model.installDecodeBoost(PHOTONDecodeBoostOptions(lmHeadShortlistSize: 64))
            let runtime = try #require(model.decodeBoostRuntime)
            #expect(runtime.shortlist?.shortlistVocabSize == 64)

            #expect(runtime.prepareRequest(promptTokens: [0, 1, 2, 3, 4, 5, 6, 70], hasLogitProcessor: false))
            #expect(!runtime.prepareRequest(promptTokens: [0, 1, 2, 3, 4, 5, 70, 71], hasLogitProcessor: false))
            #expect(!runtime.prepareRequest(promptTokens: [0, 1, 2, 3], hasLogitProcessor: true))

            let hidden = MLXRandom.normal([1, 2, 64]) * 0.25
            let shortlistLogits = model.projectBoostedLogits(hidden, useShortlist: true)
            let fullLogits = model.projectLogits(hidden)
            eval(shortlistLogits, fullLogits)
            #expect(shortlistLogits.shape == [1, 2, 64])
            #expect(fullLogits.shape == [1, 2, 128])
            let maxDiff = abs(shortlistLogits - fullLogits[0..., 0..., 0 ..< 64]).max().item(Float.self)
            #expect(maxDiff < 1e-4)
        }
    }

    @Test("H2 parallel-l0 verify mode matches sequential greedy decode token-for-token in rec_gen and hier_gen")
    func parallelL0VerifyExactGreedyParity() throws {
        for mode in [PHOTONDecodingMode.recGen, .hierGen] {
            let model = try Self.makeTinyPHOTON(decodingMode: mode)
            let params = GenerateParameters(maxTokens: 20, temperature: 0)
            let prompt = LMInput(tokens: MLXArray([Int32(1), 5, 9, 13, 17, 21, 25]))

            var baseline = try ProbedTokenIterator(input: prompt, model: model, parameters: params)
            let expected = Self.runIterator(&baseline, count: 20)

            try model.installDecodeBoost(PHOTONDecodeBoostOptions(parallelL0: .verify))
            var parallel = try PHOTONDecodeBoostTokenIterator(input: prompt, model: model, parameters: params)
            let actual = Self.runIterator(&parallel, count: 20)

            #expect(actual == expected)
            let telemetry = try #require(model.decodeBoostRuntime?.telemetrySnapshot())
            #expect(telemetry.parallelMode == .verify)
            #expect(telemetry.parallelChunksAttempted > 0)
            #expect(telemetry.parallelDraftedTokens > 0)
            #expect(telemetry.parallelAcceptedTokens > 0)
        }
    }

    @Test("H2 parallel-l0 direct mode advances L0 chunks cleanly across boundaries with finite tokens")
    func parallelL0DirectUpperBound() throws {
        let model = try Self.makeTinyPHOTON(decodingMode: .recGen)
        let params = GenerateParameters(maxTokens: 16, temperature: 0)
        let prompt = LMInput(tokens: MLXArray([Int32(2), 4, 6, 8, 10, 12, 14, 16]))

        try model.installDecodeBoost(PHOTONDecodeBoostOptions(parallelL0: .direct))
        var iterator = try PHOTONDecodeBoostTokenIterator(input: prompt, model: model, parameters: params)
        let generated = Self.runIterator(&iterator, count: 16)

        #expect(generated.count == 16)
        let allValid = generated.allSatisfy { $0 >= 0 && $0 < 128 }
        #expect(allValid)
        let telemetry = try #require(model.decodeBoostRuntime?.telemetrySnapshot())
        #expect(telemetry.parallelMode == .direct)
        #expect(telemetry.parallelVerifyPasses == 0)
        #expect(telemetry.parallelChunksAttempted >= 3)
        #expect(telemetry.parallelAcceptedTokens == telemetry.parallelDraftedTokens)
    }

    @Test("H3 trunk-quant lamq:rtr2 replaces only levels.last encoder and decoder linears while keeping L0 and embeddings intact")
    func trunkQuantizationScopeAndForward() throws {
        for quantizeFirst in [false, true] {
            let model = try Self.makeTinyPHOTON(decodingMode: .recGen)
            if quantizeFirst {
                MLXNN.quantize(model: model, groupSize: 64, bits: 4)
            }
            try model.installDecodeBoost(PHOTONDecodeBoostOptions(trunkQuant: .lamqRTR2))

            let telemetry = try #require(model.decodeBoostRuntime?.telemetrySnapshot())
            #expect(telemetry.trunkQuantMode == .lamqRTR2)
            #expect(telemetry.trunkLayersReplaced > 0)
            #expect(telemetry.trunkBytesBefore > 0)
            #expect(telemetry.trunkBytesAfter > 0)
            if !quantizeFirst {
                #expect(telemetry.trunkBytesBefore > telemetry.trunkBytesAfter)
            }

            let topEncoderTrellis = model.levels[1].encoder.leafModules().flattened().filter { $0.1 is LAMQTrellisLinear }.count
            let topDecoderTrellis = model.levels[1].decoder.leafModules().flattened().filter { $0.1 is LAMQTrellisLinear }.count
            let lowerDecoderTrellis = model.levels[0].decoder.leafModules().flattened().filter { $0.1 is LAMQTrellisLinear }.count
            let converterTrellis = model.levels[1].converter.leafModules().flattened().filter { $0.1 is LAMQTrellisLinear }.count
            #expect(topEncoderTrellis > 0)
            #expect(topDecoderTrellis > 0)
            #expect(lowerDecoderTrellis == 0)
            #expect(converterTrellis == 0)

            let caches = try model.newCache(parameters: nil)
            let logits = model.forward(MLXArray([Int32(1), 2, 3, 4, 5]).reshaped(1, 5), cache: caches, mode: .recGen)
            eval(logits)
            #expect(logits.shape == [1, 5, 128])
            let logitsFinite = logits.asArray(Float.self).allSatisfy(\.isFinite)
            #expect(logitsFinite)
        }

        let macaqModel = try Self.makeTinyPHOTON(decodingMode: .recGen)
        let macaqSpec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        let firstEncMLP = try #require(macaqModel.levels[1].encoder.layers[0].mlp as? PHOTONMLP)
        let firstEncReplacement = MACaQQuantizedLinear(replacing: firstEncMLP.up, spec: macaqSpec)
        firstEncMLP.update(modules: ModuleChildren.unflattened([("up_proj", firstEncReplacement)]))
        try macaqModel.installDecodeBoost(PHOTONDecodeBoostOptions(trunkQuant: .lamqRTR2))
        let replacedLayer = try #require(macaqModel.levels[1].encoder.layers[0].mlp as? PHOTONMLP).up
        #expect(replacedLayer is LAMQTrellisLinear)
    }

    @Test("Combined H1 shortlist + H2 parallel-l0 verify + H3 trunk lamq:rtr2 runs end-to-end")
    func combinedHypothesesEndToEnd() throws {
        let model = try Self.makeTinyPHOTON(decodingMode: .recGen)
        let options = PHOTONDecodeBoostOptions(lmHeadShortlistSize: 64, parallelL0: .verify, trunkQuant: .lamqRTR2)
        try model.installDecodeBoost(options)

        let prompt = LMInput(tokens: MLXArray([Int32(1), 3, 5, 7, 9, 11]))
        let params = GenerateParameters(maxTokens: 16, temperature: 0)
        var iterator = try PHOTONDecodeBoostTokenIterator(input: prompt, model: model, parameters: params)
        let generated = Self.runIterator(&iterator, count: 16)

        #expect(generated.count == 16)
        let allValid = generated.allSatisfy { $0 >= 0 && $0 < 128 }
        #expect(allValid)
        let telemetry = try #require(model.decodeBoostRuntime?.telemetrySnapshot())
        #expect(telemetry.shortlistActiveSize == 64)
        #expect(telemetry.trunkLayersReplaced > 0)
        #expect(telemetry.parallelChunksAttempted > 0)
    }

    @Test("CLI ServeCommand parses all 3 PHOTON hypothesis flags and rejects invalid shortlist")
    func cliFlagsValidation() throws {
        let defaults = try ServeCommand.parse([])
        #expect(defaults.experimental.photonLMHeadShortlist == nil)
        #expect(defaults.experimental.photonParallelL0 == .off)
        #expect(defaults.experimental.photonTrunkQuant == .none)

        let parsed = try ServeCommand.parse([
            "--photon-lm-head-shortlist", "65536",
            "--photon-parallel-l0", "verify",
            "--photon-trunk-quant", "lamq:rtr2",
        ])
        #expect(parsed.experimental.photonLMHeadShortlist == 65536)
        #expect(parsed.experimental.photonParallelL0 == .verify)
        #expect(parsed.experimental.photonTrunkQuant == .lamqRTR2)

        #expect(throws: (any Error).self) {
            _ = try ServeCommand.parse(["--photon-lm-head-shortlist", "0"])
        }
    }

    @Test("Split-prefix HybridPrefixSnapshot preserves lower encoder chunk state and matches uncached logits")
    func splitPrefixPrefillMatchesUncached() throws {
        let model = try Self.makeTinyPHOTON(decodingMode: .recGen)
        let promptTokens: [Int32] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        let prompt = MLXArray(promptTokens).reshaped(1, -1)

        let uncachedCaches = try model.newCache(parameters: nil)
        let uncachedPrepared = try model.prepare(
            LMInput(tokens: prompt[0, 0...]), cache: uncachedCaches, state: nil, prefill: PrefillParameters())
        let uncachedLogits: MLXArray
        switch uncachedPrepared {
        case .logits(let out): uncachedLogits = out.logits
        case .tokens(let rest): uncachedLogits = model(rest.batchedForForward, cache: uncachedCaches, state: nil).logits
        }
        eval(uncachedLogits)

        let splitCaches = try model.newCache(parameters: nil)
        let promptCache = PromptCache(splitCaches)
        let boundary = 8
        let plan = CachedPrompt(reuse: nil, cuts: [boundary], boundary: boundary)
        let head = try HybridPrefixSnapshot.prefillHead(
            prompt[0, 0...], into: promptCache, plan: plan, model: model, prefill: PrefillParameters())
        let keptLevels = try #require(head.kept).layers.compactMap { $0 as? PHOTONLevelCache }
        #expect(keptLevels.first?.encoderReleased == false)
        #expect(keptLevels.first?.offset == boundary)

        let tailInput = LMInput(tokens: prompt[0..., boundary...])
        let tailPrepared = try model.prepare(
            tailInput, cache: promptCache.layers, state: head.state, prefill: PrefillParameters())
        let splitLogits: MLXArray
        switch tailPrepared {
        case .logits(let out): splitLogits = out.logits
        case .tokens(let rest): splitLogits = model(rest.batchedForForward, cache: promptCache.layers, state: head.state).logits
        }
        eval(splitLogits)

        let uLast = uncachedLogits[0, -1, 0...].asType(.float32)
        let sLast = splitLogits[0, -1, 0...].asType(.float32)
        eval(uLast, sLast)
        let diff = MLX.max(MLX.abs(uLast - sLast)).item(Float.self)
        #expect(diff < 1e-4)

        let frontier = RecurrentStateInspector.inspect(promptCache.layers)
        #expect(frontier.saturatedLayerCount == 0)
        #expect(frontier.totalNonFiniteCount == 0)
        #expect(frontier.recurrentLayerCount == 0)
    }
}

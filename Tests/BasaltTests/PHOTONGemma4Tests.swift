import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("PHOTON Gemma-4 Unified Text Config, Streaming, and Quantization (#1348)")
struct PHOTONGemma4Tests {
    private static func makeGemma412B16xJSON() -> String {
        let l1Enc = (0 ..< 48).map { ($0 % 6 == 5) ? "full_attention" : "sliding_attention" }
        let encJSON = l1Enc.map { "\"\($0)\"" }.joined(separator: ",")
        return """
        {
          "model_type": "photon",
          "vocab_size": 262144,
          "levels": 2,
          "chunk_factors": [4, 4],
          "conditioning_lengths": [2, 2],
          "hidden_dim": 3840,
          "encoder_embed_dim": 3840,
          "intermediate_dim": 15360,
          "num_layers": 48,
          "num_heads": 16,
          "num_kv_heads": 8,
          "num_global_key_value_heads": 1,
          "head_dim": 256,
          "global_head_dim": 512,
          "attention_k_eq_v": true,
          "sliding_window": 1024,
          "hidden_activation": "gelu_pytorch_tanh",
          "final_logit_softcapping": 30.0,
          "rms_norm_eps": 1e-6,
          "rope_theta": 10000.0,
          "full_rope_theta": 1000000.0,
          "full_partial_rotary_factor": 0.25,
          "tie_word_embeddings": true,
          "chunker_type": "linear",
          "converter_type": "conv1d",
          "decoding_mode": "rec_gen",
          "qk_norm": true,
          "v_norm": true,
          "layer_scalar": true,
          "four_norm_block": true,
          "donor_architecture": "gemma4_unified_text",
          "use_encoder_bos_latent": true,
          "level_specs": [
            {
              "encoder_layer_types": ["sliding_attention", "sliding_attention"],
              "decoder_layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
            },
            {
              "encoder_layer_types": [\(encJSON)],
              "decoder_layer_types": ["sliding_attention", "sliding_attention"]
            }
          ]
        }
        """
    }

    @Test("PHOTONConfiguration decodes Gemma-4 12B-16x heterogeneous level_specs schema cleanly")
    func decodesGemma4ConfigSchema() throws {
        let json = Self.makeGemma412B16xJSON()
        let cfg = try JSONDecoder().decode(PHOTONConfiguration.self, from: Data(json.utf8)).validated()
        #expect(cfg.isGemma4Donor)
        #expect(cfg.encoderLayerCount(at: 0) == 2)
        #expect(cfg.decoderLayerCount(at: 0) == 4)
        #expect(cfg.encoderLayerCount(at: 1) == 48)
        #expect(cfg.decoderLayerCount(at: 1) == 2)
        #expect(cfg.gemma4.attentionKEqV)
        #expect(cfg.gemma4.vNorm)
        #expect(cfg.gemma4.layerScalar)
        #expect(cfg.gemma4.fourNormBlock)
        #expect(cfg.gemma4.useEncoderBOSLatent)
        #expect(cfg.gemma4.finalLogitSoftcapping == 30.0)
    }

    private static func makeTinyGemma4Model() throws -> PHOTONModel {
        let json = """
        {
          "model_type": "photon",
          "vocab_size": 128,
          "levels": 2,
          "chunk_factors": [2, 2],
          "conditioning_lengths": [1, 1],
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
          "sliding_window": 4,
          "hidden_activation": "gelu_pytorch_tanh",
          "final_logit_softcapping": 30.0,
          "rms_norm_eps": 1e-6,
          "rope_theta": 10000.0,
          "full_rope_theta": 1000000.0,
          "full_partial_rotary_factor": 0.25,
          "tie_word_embeddings": true,
          "chunker_type": "linear",
          "converter_type": "conv1d",
          "decoding_mode": "rec_gen",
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

    @Test("Tiny Gemma-4 PHOTON supports heterogeneous layers, k_eq_v, bos_latent, streaming prepare, and 4-bit quantization")
    func tinyGemma4PhotonForwardPrepareAndQuantize() throws {
        let model = try Self.makeTinyGemma4Model()
        let keys = Set(model.parameters().flattened().map(\.0))
        #expect(keys.contains("levels.0.bos_latent"))
        #expect(keys.contains("levels.1.bos_latent"))
        #expect(keys.contains("levels.1.encoder.layers.0.pre_feedforward_layernorm.weight"))
        #expect(keys.contains("levels.1.encoder.layers.0.layer_scalar"))
        #expect(keys.contains("levels.1.encoder.layers.0.self_attn.v_proj.weight"))
        #expect(!keys.contains("levels.1.encoder.layers.1.self_attn.v_proj.weight"))
        #expect(model.kvHeads == [2, 2, 1, 2, 1, 2])

        let caches = try model.newCache(parameters: nil)
        let prompt = MLXArray(Int32(1) ..< Int32(8))
        let prep = try model.prepare(.init(text: .init(tokens: prompt)), cache: caches, state: nil, prefill: .init(stepSize: 4))
        guard case .logits(let prefillOut) = prep else {
            Issue.record("Expected .logits from rec_gen prepare")
            return
        }
        eval(prefillOut.logits)
        #expect(prefillOut.logits.shape == [1, 1, 128])
        let nextOut = model(LMInput.Text(tokens: MLXArray([Int32(9)])), cache: caches, state: prefillOut.state)
        eval(nextOut.logits)
        #expect(nextOut.logits.shape == [1, 1, 128])
        let logitsFinite = nextOut.logits.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(logitsFinite)

        MLXNN.quantize(model: model, groupSize: 64, bits: 4)
        let qCaches = try model.newCache(parameters: nil)
        let qLogits = model.forward(MLXArray([Int32(2), 3, 4, 5, 6]).reshaped(1, 5), cache: qCaches, mode: .hierGen)
        eval(qLogits)
        #expect(qLogits.shape == [1, 5, 128])
        let qLogitsFinite = qLogits.asArray(Float.self).allSatisfy(\.isFinite)
        #expect(qLogitsFinite)
        #expect(!WeightConverter.isLinearLike("levels.0.converter.conv.weight", MLXArray.zeros([16, 1, 64], dtype: .bfloat16)))
        #expect(WeightConverter.isLinearLike("levels.0.chunker.proj.weight", MLXArray.zeros([16, 64], dtype: .bfloat16)))
    }

    @Test("MACaQHessianBox buffered accumulation matches matmul and groupedBlockKeys separates hierarchy blocks")
    func macaqHessianBufferedAndGroupedBlockKeys() throws {
        let box = MACaQHessianBox(inFeatures: 32)
        var allChunks: [MLXArray] = []
        for idx in 0 ..< 12 {
            let values = (0 ..< 64).map { Float((idx * 64 + $0) % 17 - 8) * 0.125 }
            let chunk = MLXArray(values, [2, 32])
            allChunks.append(chunk)
            box.record(chunk)
        }
        let fullX = concatenated(allChunks, axis: 0)
        let expected = matmul(fullX.T, fullX) * (Float(1.0) / Float(24))
        let actual = try #require(box.meanHessian())
        eval(expected, actual)
        let maxDiff = abs(actual - expected).max().item(Float.self)
        #expect(maxDiff < 1e-4)
        box.reset()
        #expect(box.tokenCount == 24)

        let model = try Self.makeTinyGemma4Model()
        let flatKeys = Set(MACaQRefiner.groupedBlockKeys(in: model, stepSize: 2).flatMap { $0 })
        #expect(flatKeys.contains("levels.0.encoder.layers.0"))
        #expect(flatKeys.contains("levels.0.decoder.layers.0"))
        #expect(flatKeys.contains("levels.1.encoder.layers.0"))
        #expect(flatKeys.contains("levels.1.decoder.layers.0"))
        #expect(flatKeys.contains("levels.1.encoder.layers.1"))
    }

    @Test("Vectorized PHOTON prefill and parallel uncached forward match streaming logit-for-logit")
    func vectorizedPrefillAndParallelForwardMatchStreaming() throws {
        let model = try Self.makeTinyGemma4Model()
        let ids16 = MLXArray((0 ..< 16).map { Int32(($0 * 7 + 3) % 120 + 1) }).reshaped(1, 16)
        let parallelOut = model.forward(ids16, cache: nil, mode: .hierGen)
        let streamCaches = try model.newCache(parameters: nil)
        let streamOut = model.forward(ids16, cache: streamCaches, mode: .hierGen)
        eval(parallelOut, streamOut)
        #expect(parallelOut.shape == [1, 16, 128])
        let parallelDiff = abs(parallelOut - streamOut).max().item(Float.self)
        #expect(parallelDiff < 1e-4)
        let parallelArgmaxMatch = (parallelOut.argMax(axis: -1) .== streamOut.argMax(axis: -1)).all().item(Bool.self)
        #expect(parallelArgmaxMatch)

        let ids35 = MLXArray((0 ..< 35).map { Int32(($0 * 5 + 2) % 120 + 1) })
        let vecCaches = try model.newCache(parameters: nil)
        let prep = try model.prepare(.init(text: .init(tokens: ids35)), cache: vecCaches, state: nil, prefill: .init(stepSize: 4))
        guard case .logits(let vecOut) = prep else {
            Issue.record("Expected .logits from vectorized prepare")
            return
        }
        let refCaches = try model.newCache(parameters: nil)
        let refAll = model.forward(ids35.reshaped(1, -1), cache: refCaches, mode: .hierGen)
        model.releaseLowerEncoderCaches(in: refCaches)
        let refLast = refAll[0..., 34 ..< 35, 0...]
        eval(vecOut.logits, refLast)
        let prefillDiff = abs(vecOut.logits - refLast).max().item(Float.self)
        #expect(prefillDiff < 1e-4)
        let nextTok = LMInput.Text(tokens: MLXArray([Int32(42)]))
        let vecNext = model(nextTok, cache: vecCaches, state: vecOut.state)
        let refNext = model(nextTok, cache: refCaches, state: nil)
        eval(vecNext.logits, refNext.logits)
        let nextDiff = abs(vecNext.logits - refNext.logits).max().item(Float.self)
        #expect(nextDiff < 1e-4)
    }
}

extension PHOTONGemma4Tests {
    @Test("PHOTON chunker matrices remain linear while protected refinements stay excluded", arguments: PHOTONConfiguration.supportedLevels)
    func chunkerProjectionPolicy(levelCount: Int) {
        let key = "levels.\(levelCount - 1).chunker.proj.weight"
        let matrix = MLXArray.zeros([16, 64], dtype: .bfloat16)
        #expect(WeightConverter.isLinearPath(key))
        #expect(WeightConverter.isLinearLike(key, matrix))
        #expect(WeightConverter.takesNF4(key, matrix, packed: nil, sourceQuantized: false, groupSize: 64))
        #expect(!WeightConverter.isLinearLike(key, MLXArray.zeros([16, 64], dtype: .int32)))
        #expect(!WeightConverter.isLinearLike(key, MLXArray.zeros([2, 16, 64], dtype: .bfloat16)))
        #expect(MACaQRefiner.isExcludedTargetPath(key))
        #expect(PVMACaQProtectedBridgeSpec().isProtectedTensorKey(key))
        #expect(!HNetQuantizationPolicy.shouldQuantizeTensor(name: key, shape: [16, 64], groupSize: 64))
    }

    @Test("A chunker name alone cannot admit protected or malformed weights", arguments: [
        "levels.0.converter.conv.weight", "stages.0.chunker.proj.weight", "levels.0.chunker.router.weight",
        "vision.levels.0.chunker.proj.weight", "levels.4.chunker.proj.weight", "levels..0.chunker.proj.weight",
        "levels.00.chunker.proj.weight", "levels.0.chunker.proj.bias", "levels.0.dechunker.proj.weight",
    ])
    func protectedChunkerPaths(key: String) {
        #expect(!WeightConverter.isLinearPath(key))
    }

    @Test("LAMQ plans include only floating PHOTON matrices and keep eligible stacked experts")
    func lamqChunkerRank() throws {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let shard = "model.safetensors"
        let stacked = MLXArray.ones([2, 16, 64], dtype: .bfloat16)
        let weights = [
            "levels.0.chunker.proj.weight": MLXArray.ones([16, 64], dtype: .bfloat16),
            "levels.1.chunker.proj.weight": stacked,
            "levels.2.chunker.proj.weight": MLXArray.ones([16, 64], dtype: .uint32),
            "layers.0.experts.down_proj.weight": stacked,
        ]
        try save(arrays: weights, url: directory.appending(component: shard))
        let spec = LAMQUniversalConverter.TargetSpec(
            targetString: "lamq:rtr2", method: "rtr", bits: 2, allowedBits: [2, 3, 4])
        let plan = try LAMQPlanner.buildPlan(sourceURL: directory, shards: [shard], spec: spec, options: .init())
        #expect(Set(plan.layers.keys) == ["levels.0.chunker.proj", "layers.0.experts.down_proj"])
    }

    @Test("Packing metadata cannot turn a 3D PHOTON chunker into a linear projection")
    func nvfp4ChunkerRank() {
        let key = "levels.0.chunker.proj.weight"
        let converter = WeightConverter(precision: .nvfp4)
        for dims in [[16], [2, 16]] {
            let tensor = MLXArray.zeros(dims + [8], dtype: .uint32)
            let scales = MLXArray.ones(dims + [1], dtype: .bfloat16)
            let packed = PackedWeight(
                scales: scales, biases: scales,
                quantization: BaseConfiguration.Quantization(groupSize: 64, bits: 4, mode: .affine))
            let format = converter.specialFormat(key, tensor, packed: packed, sourceQuantized: true)
            if case .nvfp4? = format {
                #expect(tensor.ndim == 2)
            } else {
                #expect(tensor.ndim == 3)
            }
        }
    }
}

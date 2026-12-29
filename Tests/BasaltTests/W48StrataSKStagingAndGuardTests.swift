import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("W48StrataSKStagingAndGuardTests", .serialized)
struct W48StrataSKStagingAndGuardTests {
    @Test("needsCanonicalStaging enables canonical decode for strata-sk on affine and fp8 sources and skips dense")
    func needsCanonicalStagingForStrataSK() {
        let target = QuantizationTarget.strataSK(bpw: 3.0)
        let quantizedSources = [
            DetectedSourceCheckpoint(format: "affine:4:64", effectiveBPW: 4.5, totalBytes: 1_000_000, requiresCanonicalDecode: false),
            DetectedSourceCheckpoint(format: "affine:8:64", effectiveBPW: 8.5, totalBytes: 2_000_000, requiresCanonicalDecode: false),
            DetectedSourceCheckpoint(format: "fp8:e4m3", effectiveBPW: 8.0, totalBytes: 2_000_000, requiresCanonicalDecode: true),
            DetectedSourceCheckpoint(format: "fp8:e5m2", effectiveBPW: 8.0, totalBytes: 2_000_000, requiresCanonicalDecode: false),
            DetectedSourceCheckpoint(format: "hf:fp8:e4m3", effectiveBPW: 8.0, totalBytes: 2_000_000, requiresCanonicalDecode: true),
            DetectedSourceCheckpoint(format: "mxfp4", effectiveBPW: 4.25, totalBytes: 1_000_000, requiresCanonicalDecode: true),
        ]
        for source in quantizedSources {
            #expect(UniversalModelConverter.needsCanonicalStaging(detected: source, target: target))
        }
        let affine4 = quantizedSources[0]
        #expect(!UniversalModelConverter.isResidentConversion(detected: affine4, target: target))
        let readiness = UniversalModelConverter.assessConversionReadiness(detected: affine4, target: target)
        #expect(readiness.mode == .streamingCanonicalDecode)

        let denseSources = [
            DetectedSourceCheckpoint(format: "dense:bf16", effectiveBPW: 16.0, totalBytes: 4_000_000, requiresCanonicalDecode: false),
            DetectedSourceCheckpoint(format: "dense:f16", effectiveBPW: 16.0, totalBytes: 4_000_000, requiresCanonicalDecode: false),
            DetectedSourceCheckpoint(format: "dense:f32", effectiveBPW: 32.0, totalBytes: 8_000_000, requiresCanonicalDecode: false),
        ]
        for source in denseSources {
            #expect(!UniversalModelConverter.needsCanonicalStaging(detected: source, target: target))
        }
    }

    @Test("StrataSKTensorFilter excludes sensitive non-decoder weights and admits aligned decoder projections")
    func tensorFilterExclusionsAndAdmissions() {
        let excludedKeys = [
            "model.embed_tokens.weight", "language_model.model.embed_tokens.weight",
            "lm_head.weight", "language_model.lm_head.weight",
            "model.norm.weight", "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight", "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.mlp.router.weight", "model.layers.0.mlp.router.proj.weight",
            "model.layers.0.mlp.gate.weight", "model.layers.0.mlp.shared_expert_gate.weight",
            "vision_tower.layers.0.self_attn.q_proj.weight", "visual.blocks.0.mlp.fc1.weight",
            "audio_tower.layers.0.self_attn.q_proj.weight", "encoder_engram_0.proj.weight",
            "model.layers.0.hc_trunk_0.weight", "model.layers.0.hc_mix.weight", "",
        ]
        for key in excludedKeys {
            #expect(StrataSKTensorFilter.isExcluded(key: key))
            #expect(!StrataSKTensorFilter.shouldQuantize(key: key, shape: [151_936, 1024], dtype: .bfloat16))
        }

        let admittedKeys = [
            "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight", "language_model.model.layers.0.self_attn.q_proj.weight",
        ]
        let sampleDense = MLXArray.zeros([4, 256], dtype: .bfloat16)
        for key in admittedKeys {
            #expect(!StrataSKTensorFilter.isExcluded(key: key))
            #expect(StrataSKTensorFilter.shouldQuantize(key: key, shape: [1024, 1024], dtype: .bfloat16))
            #expect(StrataSKTensorFilter.shouldQuantize(key: key, tensor: sampleDense))
        }

        #expect(!StrataSKTensorFilter.shouldQuantize(key: "model.layers.0.self_attn.q_proj.weight", shape: [1024, 128], dtype: .bfloat16))
        #expect(!StrataSKTensorFilter.shouldQuantize(key: "model.layers.0.self_attn.q_proj.weight", shape: [4, 256, 256], dtype: .bfloat16))
        #expect(!StrataSKTensorFilter.shouldQuantize(key: "model.layers.0.self_attn.q_proj.weight", shape: [0, 256], dtype: .bfloat16))
        #expect(!StrataSKTensorFilter.shouldQuantize(key: "model.layers.0.self_attn.q_proj.weight", shape: [1024, 256], dtype: .uint32))
        #expect(!StrataSKTensorFilter.shouldQuantize(key: "model.layers.0.self_attn.q_proj.bias", shape: [1024, 256], dtype: .bfloat16))
    }

    @Test("StrataSKConfigSanitizer strips stale quantization keys and writes clean strata-sk metadata")
    func configSanitizerStripsStaleKeysAndWritesMetadata() throws {
        let staleTextConfig: [String: Any] = [
            "hidden_size": 1024,
            "quantization": ["bits": 4, "group_size": 64],
            "quantization_config": ["quant_method": "awq", "bits": 4] as [String: Any],
            "fp8_quantization": ["fmt": "e4m3"],
        ]
        let sourceConfig: [String: Any] = [
            "model_type": PrismHadamard.modelType,
            "hidden_size": 1024,
            "vocab_size": 151_936,
            "quantization": ["bits": 4, "group_size": 64],
            "quantization_config": ["quant_method": "fp8", "bits": 8] as [String: Any],
            "macaq_quantization": ["modules": [String: Any]()] as [String: Any],
            "fp8_quantization": ["fmt": "e4m3"],
            "prism_hadamard": ["base_model_type": "qwen3_5"],
            "basalt_ptq_recipe": "autoround",
            "text_config": staleTextConfig,
        ]
        let stripped = StrataSKConfigSanitizer.stripStaleQuantizationKeys(from: sourceConfig)
        #expect(stripped["model_type"] as? String == "qwen3_5")
        #expect(stripped["hidden_size"] as? Int == 1024)
        for key in StrataSKConfigSanitizer.staleConfigKeys {
            #expect(stripped[key] == nil)
        }
        let strippedText = try #require(stripped["text_config"] as? [String: Any])
        #expect(strippedText["hidden_size"] as? Int == 1024)
        for key in StrataSKConfigSanitizer.staleConfigKeys {
            #expect(strippedText[key] == nil)
        }

        let rawData = try JSONSerialization.data(withJSONObject: sourceConfig, options: [.sortedKeys])
        let sanitizedData = try StrataSKConfigSanitizer.sanitizeConfigData(rawData, bpw: 3.0)
        let parsed = try #require(try JSONSerialization.jsonObject(with: sanitizedData) as? [String: Any])
        #expect(parsed["quantization"] == nil)
        #expect(parsed["macaq_quantization"] == nil)
        #expect(parsed["fp8_quantization"] == nil)
        let qcfg = try #require(parsed["quantization_config"] as? [String: Any])
        #expect(qcfg["quant_method"] as? String == "strata-sk")
        #expect(qcfg["mode"] as? String == "strata-sk")
        #expect(qcfg["bpw"] as? Double == 3.0)
        #expect(qcfg["sk_code"] as? String == "S3_K")
        #expect(qcfg["fwht_block"] as? Int == 128)

        let dir = FileManager.default.temporaryDirectory.appending(component: "w48-strata-cfg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try sanitizedData.write(to: dir.appending(component: "config.json"))
        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "strata-sk:3.00")
        #expect(detected.requiresCanonicalDecode)
    }

    @Test("StrataSKConfigSanitizer rejects non-finite bpw, invalid fwhtBlock, and malformed JSON fail-closed")
    func configSanitizerRejectsInvalidInputs() throws {
        let validJSON = Data(#"{"model_type":"qwen3"}"#.utf8)
        #expect(throws: BasaltError.self) {
            _ = try StrataSKConfigSanitizer.sanitizeConfigData(validJSON, bpw: 0.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try StrataSKConfigSanitizer.sanitizeConfigData(validJSON, bpw: .nan)
        }
        #expect(throws: BasaltError.self) {
            _ = try StrataSKConfigSanitizer.sanitizeConfigData(validJSON, bpw: .infinity)
        }
        #expect(throws: BasaltError.self) {
            _ = try StrataSKConfigSanitizer.sanitizeConfigData(validJSON, bpw: 3.0, fwhtBlock: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try StrataSKConfigSanitizer.sanitizeConfigData(Data("not-json".utf8), bpw: 3.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try StrataSKConfigSanitizer.sanitizeConfigData(Data("[1, 2, 3]".utf8), bpw: 3.0)
        }
    }

    @Test("StrataSKWeightValidator rejects raw uint32, uint8, and quantized companions fail-closed")
    func weightValidatorRejectsPackedPassthroughAndAllowsDense() throws {
        let rawU32 = MLXArray.zeros([4, 32], dtype: .uint32)
        let rawU8 = MLXArray.zeros([4, 256], dtype: .uint8)
        let rawI32 = MLXArray.zeros([4, 32], dtype: .int32)
        #expect(throws: BasaltError.self) {
            try StrataSKWeightValidator.validateTensor(key: "model.layers.0.self_attn.q_proj.weight", tensor: rawU32)
        }
        #expect(throws: BasaltError.self) {
            try StrataSKWeightValidator.validateTensor(key: "model.layers.0.self_attn.q_proj.weight", tensor: rawU8)
        }
        #expect(throws: BasaltError.self) {
            try StrataSKWeightValidator.validateTensor(key: "model.embed_tokens.weight", tensor: rawU32)
        }
        #expect(throws: BasaltError.self) {
            try StrataSKWeightValidator.validateTensor(key: "model.layers.0.mlp.down_proj.weight", tensor: rawI32)
        }
        #expect(throws: BasaltError.self) {
            try StrataSKWeightValidator.validateTensor(key: "", dtype: .bfloat16, shape: [4, 256])
        }
        #expect(throws: BasaltError.self) {
            try StrataSKWeightValidator.validateTensor(key: "model.layers.0.self_attn.q_proj.weight", dtype: .bfloat16, shape: [0, 256])
        }
        for suffix in StrataSKWeightValidator.forbiddenQuantizedSuffixes {
            #expect(throws: BasaltError.self) {
                try StrataSKWeightValidator.validateTensor(
                    key: "model.layers.0.self_attn.q_proj\(suffix)",
                    dtype: .bfloat16,
                    shape: [4, 4]
                )
            }
        }
        let mixedShard: [String: MLXArray] = [
            "model.embed_tokens.weight": MLXArray.zeros([32, 256], dtype: .bfloat16),
            "model.layers.0.self_attn.q_proj.weight": rawU32,
        ]
        #expect(throws: BasaltError.self) {
            try StrataSKWeightValidator.validateShard(mixedShard)
        }

        let validShard: [String: MLXArray] = [
            "model.embed_tokens.weight": MLXArray.zeros([32, 256], dtype: .bfloat16),
            "lm_head.weight": MLXArray.zeros([32, 256], dtype: .float32),
            "model.layers.0.self_attn.q_proj.weight": MLXArray.zeros([4, 256], dtype: .bfloat16),
            "model.layers.0.self_attn.q_proj.bias": MLXArray.zeros([4], dtype: .float16),
            "model.vision_model.embeddings.position_ids": MLXArray.zeros([1, 16], dtype: .int32),
        ]
        try StrataSKWeightValidator.validateShard(validShard)
    }
}

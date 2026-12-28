import Foundation
import Testing
@testable import BasaltCore

@Suite("LastKVQuantizationPolicyTests")
struct LastKVQuantizationPolicyTests {
    private static var lastKV8B256K: [String: Any] {
        [
            "model_type": LastKVConfiguration.modelType,
            "architectures": [LastKVConfiguration.architecture],
            "akv254_kv_mode": "reusekv",
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "num_hidden_layers": 32,
            "max_position_embeddings": 262144,
            "chunk_size": 1024,
            "v_gap": 95,
            "vocab_size": 128256,
            "rms_norm_eps": 1e-5,
            "use_qk_norm": true,
            "use_nope": false,
            "deep_kv_rescale": true,
            "deep_rescale_mode": "v",
            "deep_scale_frozen": false,
            "rope_theta": 500000,
            "rope_scaling": [
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192
            ]
        ]
    }

    private static func decodeConfig(_ raw: [String: Any]) throws -> LastKVConfiguration {
        try JSONDecoder().decode(
            LastKVConfiguration.self,
            from: JSONSerialization.data(withJSONObject: raw)
        )
    }

    @Test("Verified 8B checkpoint matches exact 419-tensor count, 8,030,269,952 params, and affine 4-bit g64 + 256K KV anchors")
    func exactGroundTruthAnchorsFor8B256K() throws {
        let config = try Self.decodeConfig(Self.lastKV8B256K)
        let policy = LastKVQuantizationPolicy()
        let expectedNames = LastKVQuantizationPolicy.expectedTensorNames(for: config)
        #expect(LastKVQuantizationPolicy.expectedTensorCount(for: config) == 419)
        #expect(expectedNames.count == 419)
        #expect(Set(expectedNames).count == 419)
        try policy.validateManifest(tensorNames: expectedNames, config: config)

        let classifications = expectedNames.map { policy.classify($0, layerCount: config.numHiddenLayers) }
        let quantized = classifications.filter(\.shouldQuantize)
        let preserved = classifications.filter { !$0.shouldQuantize }
        #expect(classifications.allSatisfy { $0.isRecognized })
        #expect(quantized.count == 224)
        #expect(preserved.count == 195)

        let budget = try policy.memoryBudget(config: config, bits: 4, groupSize: 64, contextTokens: 262_144)
        #expect(budget.bits == 4)
        #expect(budget.groupSize == 64)
        #expect(!budget.quantizeEmbeddings)
        #expect(budget.contextTokens == 262_144)
        #expect(budget.totalTensorCount == 419)
        #expect(budget.quantizedTensorCount == 224)
        #expect(budget.preservedTensorCount == 195)
        #expect(budget.totalParameters == 8_030_269_952)
        #expect(budget.quantizedParameters == 6_979_321_856)
        #expect(budget.preservedParameters == 1_050_948_096)
        #expect(budget.bf16WeightBytes == 16_060_539_904)
        #expect(budget.quantizedPackedBytes == 3_489_660_928)
        #expect(budget.quantizedGroupParamBytes == 436_207_616)
        #expect(budget.quantizedWeightBytes == 3_925_868_544)
        #expect(budget.preservedWeightBytes == 2_101_896_192)
        #expect(budget.totalWeightBytes == 6_027_764_736)
        #expect(budget.reservedKVBytes == 1_342_177_280)
        #expect(budget.totalBytesWithReservedKV == 7_369_942_016)
        #expect(budget.totalBytesWithNoAliasKV <= budget.totalBytesWithReservedKV)
        #expect(budget.effectiveBitsPerParameter > 6.0 && budget.effectiveBitsPerParameter < 6.01)
    }

    @Test("Preserves LastKV gates, scales, norms, and lm_head even when embedding quantization is opted in")
    func strictPreservationAndEmbeddingOptIn() throws {
        let config = try Self.decodeConfig(Self.lastKV8B256K)
        let defaultPolicy = LastKVQuantizationPolicy(quantizeEmbeddings: false)
        let embedOptInPolicy = LastKVQuantizationPolicy(quantizeEmbeddings: true)

        let strictlyPreserved = [
            "model.layers.0.self_attn.prev_chunk_alphas",
            "model.layers.31.self_attn.prev_chunk_alphas",
            "model.layers.0.self_attn.deep_v_scale",
            "model.layers.31.self_attn.deep_v_scale",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.31.self_attn.k_norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.31.post_attention_layernorm.weight",
            "model.norm.weight",
            "lm_head.weight"
        ]
        for tensor in strictlyPreserved {
            #expect(defaultPolicy.decision(for: tensor, layerCount: 32) == .preserveFullPrecision)
            #expect(embedOptInPolicy.decision(for: tensor, layerCount: 32) == .preserveFullPrecision)
            #expect(!defaultPolicy.shouldQuantize(tensor, layerCount: 32))
            #expect(!embedOptInPolicy.shouldQuantize(tensor, layerCount: 32))
        }

        let quantizableLinears = [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.31.mlp.gate_proj.weight",
            "model.layers.31.mlp.up_proj.weight",
            "model.layers.31.mlp.down_proj.weight"
        ]
        for tensor in quantizableLinears {
            let classified = defaultPolicy.classify(tensor, layerCount: 32)
            #expect(classified.decision == .quantizeLinear)
            #expect(classified.isRecognized)
            #expect(classified.layerIndex != nil)
        }

        #expect(defaultPolicy.decision(for: "model.embed_tokens.weight") == .preserveFullPrecision)
        #expect(embedOptInPolicy.decision(for: "model.embed_tokens.weight") == .quantizeLinear)

        let optInBudget = try embedOptInPolicy.memoryBudget(config: config, bits: 4, groupSize: 64, contextTokens: 262_144)
        #expect(optInBudget.quantizeEmbeddings)
        #expect(optInBudget.quantizedTensorCount == 225)
        #expect(optInBudget.preservedTensorCount == 194)
        #expect(optInBudget.totalWeightBytes == 5_272_593_408)
        #expect(optInBudget.totalBytesWithReservedKV == 6_614_770_688)

        let bf16Budget = try embedOptInPolicy.memoryBudget(config: config, bits: 16, groupSize: 64, contextTokens: 262_144)
        #expect(!bf16Budget.quantizeEmbeddings)
        #expect(bf16Budget.quantizedTensorCount == 0)
        #expect(bf16Budget.preservedTensorCount == 419)
        #expect(bf16Budget.totalWeightBytes == 16_060_539_904)
        #expect(bf16Budget.totalBytesWithReservedKV == 17_402_717_184)
    }

    @Test(
        "Unrecognized and malformed tensor names fail closed to full precision",
        arguments: [
            "",
            "model.layers.",
            "model.layers.0.",
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.q_proj.scales",
            "model.layers.0.self_attn.q_proj.biases",
            "model.layers.00.self_attn.q_proj.weight",
            "model.layers.-1.self_attn.q_proj.weight",
            "lm_head.bias",
            "prev_chunk_alphas",
            "deep_v_scale"
        ]
    )
    func unrecognizedTensorsFailClosed(_ name: String) {
        let policy = LastKVQuantizationPolicy(quantizeEmbeddings: true)
        let result = policy.classify(name, layerCount: 32)
        #expect(result.decision == .preserveFullPrecision)
        #expect(!result.shouldQuantize)
        #expect(!result.isRecognized)
        #expect(result.reason == "unrecognized_tensor")
    }
}

extension LastKVQuantizationPolicyTests {
    @Test("Out-of-range layer indices fail closed to full precision")
    func outOfRangeLayerIndicesFailClosed() {
        let policy = LastKVQuantizationPolicy()
        let high = policy.classify("model.layers.32.self_attn.q_proj.weight", layerCount: 32)
        #expect(high.decision == .preserveFullPrecision)
        #expect(!high.isRecognized)
        #expect(high.layerIndex == 32)
        #expect(high.reason == "layer_index_out_of_range")

        let zeroBound = policy.classify("model.layers.0.self_attn.q_proj.weight", layerCount: 0)
        #expect(zeroBound.decision == .preserveFullPrecision)
        #expect(!zeroBound.isRecognized)
        #expect(zeroBound.reason == "layer_index_out_of_range")
    }

    @Test("Non-monotonic deep_v_scale_init with 105+ decreasing adjacent entries is accepted without error")
    func nonMonotonicDeepVScaleInitIsAccepted() throws {
        var raw = Self.lastKV8B256K
        var scaleMatrix: [[Double]] = []
        var decreases = 0
        for layer in 0 ..< 32 {
            var row: [Double] = []
            for head in 0 ..< 8 {
                let value: Double = layer == 31
                    ? 1.0
                    : (layer.isMultiple(of: 2) ? (1.4 - Double(head) * 0.05) : (0.6 + Double(head) * 0.04))
                row.append(value)
                if layer > 0, value < scaleMatrix[layer - 1][head] {
                    decreases += 1
                }
            }
            scaleMatrix.append(row)
        }
        #expect(decreases >= 105)
        raw["deep_v_scale_init"] = scaleMatrix

        let config = try Self.decodeConfig(raw)
        let policy = LastKVQuantizationPolicy()
        let names = LastKVQuantizationPolicy.expectedTensorNames(for: config)
        try policy.validateManifest(tensorNames: names, config: config)
        let budget = try policy.memoryBudget(config: config, bits: 4, groupSize: 64)
        #expect(budget.totalWeightBytes == 6_027_764_736)
        #expect(budget.totalBytesWithReservedKV == 7_369_942_016)
    }

    @Test("Bit-width and group-size sweep computes exact byte totals and rejects unsupported or non-divisible geometry")
    func bitWidthGroupSizeMatrixAndValidation() throws {
        let config = try Self.decodeConfig(Self.lastKV8B256K)
        let policy = LastKVQuantizationPolicy()

        let b3g64 = try policy.memoryBudget(config: config, bits: 3, groupSize: 64, contextTokens: 262_144)
        let b4g32 = try policy.memoryBudget(config: config, bits: 4, groupSize: 32, contextTokens: 262_144)
        let b4g64 = try policy.memoryBudget(config: config, bits: 4, groupSize: 64, contextTokens: 262_144)
        let b6g64 = try policy.memoryBudget(config: config, bits: 6, groupSize: 64, contextTokens: 262_144)
        let b8g64 = try policy.memoryBudget(config: config, bits: 8, groupSize: 64, contextTokens: 262_144)

        #expect(b3g64.totalWeightBytes == 5_155_349_504)
        #expect(b4g32.totalWeightBytes == 6_463_972_352)
        #expect(b6g64.totalWeightBytes == 7_772_595_200)
        #expect(b8g64.totalWeightBytes == 9_517_425_664)
        #expect(b4g32.quantizedGroupParamBytes == b4g64.quantizedGroupParamBytes * 2)
        #expect(b3g64.totalWeightBytes < b4g64.totalWeightBytes)
        #expect(b4g64.totalWeightBytes < b6g64.totalWeightBytes)
        #expect(b6g64.totalWeightBytes < b8g64.totalWeightBytes)

        for badBits in [-4, 0, 1, 7, 32] {
            #expect(throws: BasaltError.self) {
                try policy.memoryBudget(config: config, bits: badBits, groupSize: 64, contextTokens: 1024)
            }
        }
        for badGroup in [-64, 0, 16, 256] {
            #expect(throws: BasaltError.self) {
                try policy.memoryBudget(config: config, bits: 4, groupSize: badGroup, contextTokens: 1024)
            }
        }
        #expect(throws: BasaltError.self) {
            try policy.memoryBudget(config: config, bits: 16, groupSize: 0, contextTokens: 1024)
        }
        #expect(throws: BasaltError.self) {
            try policy.memoryBudget(config: config, bits: 4, groupSize: 64, contextTokens: -1)
        }
        #expect(throws: BasaltError.self) {
            try policy.memoryBudget(config: config, bits: 4, groupSize: 64, contextTokens: 262_145)
        }

        let tinyRaw: [String: Any] = [
            "model_type": LastKVConfiguration.modelType,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "chunk_size": 4,
            "max_position_embeddings": 32
        ]
        let tiny = try Self.decodeConfig(tinyRaw)
        #expect(throws: BasaltError.self) {
            try policy.memoryBudget(config: tiny, bits: 4, groupSize: 64, contextTokens: 16)
        }
        let tinyBF16 = try policy.memoryBudget(config: tiny, bits: 16, groupSize: 64, contextTokens: 16)
        #expect(tinyBF16.totalTensorCount == 29)
        #expect(tinyBF16.totalWeightBytes == tinyBF16.bf16WeightBytes)
    }

    @Test("Manifest validation enforces exact 419-tensor completeness and rejects missing, duplicate, or unexpected tensors")
    func manifestValidationRejectsIncompleteOrExtraTensors() throws {
        let config = try Self.decodeConfig(Self.lastKV8B256K)
        let valid = LastKVQuantizationPolicy.expectedTensorNames(for: config)
        try LastKVQuantizationPolicy.validateManifest(tensorNames: Array(valid.reversed()), config: config)

        let missingAlpha = valid.filter { $0 != "model.layers.0.self_attn.prev_chunk_alphas" }
        let missingScale = valid.filter { $0 != "model.layers.31.self_attn.deep_v_scale" }
        let missingHead = valid.filter { $0 != "lm_head.weight" }
        let extraBias = valid + ["model.layers.0.self_attn.q_proj.bias"]
        let extraLayer = valid + ["model.layers.32.self_attn.q_proj.weight"]
        let duplicateExtra = valid + ["model.norm.weight"]
        let duplicateSwapped = missingHead + ["model.norm.weight"]
        let badManifests: [[String]] = [
            [], missingAlpha, missingScale, missingHead, extraBias, extraLayer, duplicateExtra, duplicateSwapped
        ]

        for badManifest in badManifests {
            let error = #expect(throws: BasaltError.self) {
                try LastKVQuantizationPolicy.validateManifest(tensorNames: badManifest, config: config)
            }
            if case .weightsCorrupted = error {
                continue
            }
            Issue.record("Expected weightsCorrupted error, got \(String(describing: error))")
        }
    }
}

extension LastKVQuantizationPolicyTests {
    @Test("Host fit check validates Apple Silicon RAM tiers, exact boundaries, invalid fractions, and Int64 overflow safety")
    func hostFitCheckAndOverflowSafety() throws {
        let config = try Self.decodeConfig(Self.lastKV8B256K)
        let q4 = try LastKVQuantizationPolicy.MemoryBudgetEstimate.estimate(
            config: config, bits: 4, groupSize: 64, quantizeEmbeddings: false, contextTokens: 262_144
        )
        let bf16 = try LastKVQuantizationPolicy.MemoryBudgetEstimate.estimate(
            config: config, bits: 16, groupSize: 64, quantizeEmbeddings: false, contextTokens: 262_144
        )
        let gib: Int64 = 1 << 30

        #expect(!q4.fitsOnHost(ramBytes: 8 * gib, workingSetFraction: 0.75))
        #expect(q4.fitsOnHost(ramBytes: 16 * gib, workingSetFraction: 0.75))
        #expect(q4.fitsOnHost(ramBytes: 24 * gib, workingSetFraction: 0.75, overheadBytes: 2 * gib))

        #expect(!bf16.fitsOnHost(ramBytes: 16 * gib, workingSetFraction: 0.75))
        #expect(bf16.fitsOnHost(ramBytes: 24 * gib, workingSetFraction: 0.75, overheadBytes: 0))
        #expect(!bf16.fitsOnHost(ramBytes: 24 * gib, workingSetFraction: 0.75, overheadBytes: 2 * gib))

        #expect(q4.fitsOnHost(ramBytes: q4.totalBytesWithReservedKV, workingSetFraction: 1.0, overheadBytes: 0))
        #expect(!q4.fitsOnHost(ramBytes: q4.totalBytesWithReservedKV, workingSetFraction: 1.0, overheadBytes: 1))
        #expect(q4.fitsOnHost(ramBytes: .max, workingSetFraction: 1.0, overheadBytes: 0))
        #expect(q4.fitsOnHost(ramBytes: .max, workingSetFraction: 0.9999999999999999, overheadBytes: 0))

        #expect(!q4.fitsOnHost(ramBytes: 0, workingSetFraction: 0.75))
        #expect(!q4.fitsOnHost(ramBytes: -1, workingSetFraction: 0.75))
        #expect(!q4.fitsOnHost(ramBytes: 24 * gib, workingSetFraction: 0.0))
        #expect(!q4.fitsOnHost(ramBytes: 24 * gib, workingSetFraction: -0.5))
        #expect(!q4.fitsOnHost(ramBytes: 24 * gib, workingSetFraction: 1.01))
        #expect(!q4.fitsOnHost(ramBytes: 24 * gib, workingSetFraction: .nan))
        #expect(!q4.fitsOnHost(ramBytes: 24 * gib, workingSetFraction: .infinity))
        #expect(!q4.fitsOnHost(ramBytes: 24 * gib, workingSetFraction: 0.75, overheadBytes: -1))
        #expect(!q4.fitsOnHost(ramBytes: 24 * gib, workingSetFraction: 1.0, overheadBytes: .max))
    }

    @Test("Codable round-trip preserves policy and budget values and extreme configs reject Int64 weight overflow cleanly")
    func codableRoundTripAndExtremeOverflowRejection() throws {
        let config = try Self.decodeConfig(Self.lastKV8B256K)
        let policy = LastKVQuantizationPolicy(quantizeEmbeddings: false)
        let classification = policy.classify("model.layers.0.self_attn.prev_chunk_alphas", layerCount: 32)
        let budget = try policy.memoryBudget(config: config, bits: 4, groupSize: 64, contextTokens: 262_144)

        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        let decodedPolicy = try decoder.decode(LastKVQuantizationPolicy.self, from: encoder.encode(policy))
        let decodedClass = try decoder.decode(LastKVTensorClassification.self, from: encoder.encode(classification))
        let decodedBudget = try decoder.decode(
            LastKVQuantizationPolicy.MemoryBudgetEstimate.self,
            from: encoder.encode(budget)
        )
        #expect(decodedPolicy == policy)
        #expect(decodedClass == classification)
        #expect(decodedBudget == budget)

        let extremeRaw: [String: Any] = [
            "model_type": LastKVConfiguration.modelType,
            "hidden_size": 65536,
            "intermediate_size": 2_147_483_520,
            "num_attention_heads": 512,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "num_hidden_layers": 65536,
            "vocab_size": 128,
            "chunk_size": 1,
            "max_position_embeddings": 1,
            "v_gap": 65535
        ]
        let extremeConfig = try Self.decodeConfig(extremeRaw)
        #expect(throws: BasaltError.self) {
            try policy.memoryBudget(config: extremeConfig, bits: 4, groupSize: 64, contextTokens: 1)
        }
    }
}

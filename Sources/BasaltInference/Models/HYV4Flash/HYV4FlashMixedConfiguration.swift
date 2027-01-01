import BasaltCore

enum HYV4FlashMixedConfiguration {
    private typealias Fields = [String: TopologyConfigValue]
    private static let fp8: Fields = [
        "num_bits": .int(8), "type": .string("float"), "strategy": .string("block"),
        "block_structure": .array([.int(128), .int(128)]), "symmetric": .bool(true), "dynamic": .bool(false),
    ]
    private static let int4: Fields = [
        "num_bits": .int(4), "type": .string("int"), "strategy": .string("group"),
        "group_size": .int(128), "symmetric": .bool(true), "dynamic": .bool(false),
    ]

    static func matches(_ fields: [String: Any]) throws(BasaltError) -> Bool {
        guard let modelType = fields["model_type"] as? String, HYV4FlashConfiguration.supportedModelTypes.contains(modelType),
              let raw = fields["quantization_config"] as? [String: Any],
              raw["quant_method"] as? String == "compressed-tensors", raw["format"] as? String == "mixed-precision" else { return false }
        let quant = try TopologyConfigValue.fromJSONObject(raw, path: "quantization_config").objectValue
        let allowed = ["quant_method", "format", "quantization_status", "global_compression_ratio", "kv_cache_scheme", "config_groups", "ignore"]
        guard let quant, Set(quant.keys).isSubset(of: allowed), fields["quantization"] == nil,
              quant["quantization_status"] ?? .string("compressed") == .string("compressed"),
              quant["kv_cache_scheme"] ?? .null == .null,
              let groups = quant["config_groups"]?.objectValue,
              Set(groups.keys) == ["linear_fp8", "moe_int4", "draft_fp8_block_dfly"],
              let draft = groups["draft_fp8_block_dfly"]?.objectValue else {
            throw .modelConfigurationInvalid(path: "quantization_config", reason: "Unsupported Hy4.1 mixed layout")
        }
        try validate(groups, "linear_fp8", expected: fp8)
        try validate(groups, "moe_int4", expected: int4)
        try validate(groups, "draft_fp8_block_dfly", expected: fp8, nested: ["dfly_private_lm_head", "dfly_lc_proj"])
        try validate(draft, "dfly_private_lm_head", expected: fp8)
        try validate(draft, "dfly_lc_proj", expected: int4)
        return true
    }

    private static func validate(_ groups: Fields, _ name: String, expected: Fields, nested: [String] = []) throws(BasaltError) {
        let allowed = ["format", "weights", "targets", "input_activations", "output_activations"] + nested
        let format = expected == int4 ? "pack-quantized" : "float-quantized"
        guard let group = groups[name]?.objectValue, Set(group.keys).isSubset(of: allowed),
              group["format"] == .string(format), group["output_activations"] ?? .null == .null,
              group["input_activations"] ?? .null == .null || group["input_activations"]?.objectValue?["dynamic"] == .bool(true),
              let weights = group["weights"]?.objectValue,
              weights.filter({ $0.key != "observer" }) == expected else {
            throw .modelConfigurationInvalid(path: name, reason: "Expected static symmetric Hy4.1 \(format) weights with 128-wide groups or blocks")
        }
    }
}

import BasaltCore
import Foundation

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
        if let ignore = quant["ignore"], !validSelectors(ignore, allowEmpty: true) {
            throw .modelConfigurationInvalid(path: "quantization_config.ignore", reason: "Expected a list of Hy4.1 module selectors")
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
              validSelectors(group["targets"], allowEmpty: false), validActivation(group["input_activations"], for: name),
              let weights = group["weights"]?.objectValue,
              weights.filter({ $0.key != "observer" }) == expected else {
            throw .modelConfigurationInvalid(path: name, reason: "Invalid Hy4.1 \(format) weight, selector or activation metadata")
        }
    }

    private static func validSelectors(_ value: TopologyConfigValue?, allowEmpty: Bool) -> Bool {
        guard let value else { return true }
        guard let list = value.arrayValue, allowEmpty || !list.isEmpty else { return false }
        return list.allSatisfy { item in
            guard let name = item.stringValue, !name.isEmpty, name == name.trimmingCharacters(in: .whitespacesAndNewlines) else { return false }
            guard name.hasPrefix("re:") else { return true }
            let pattern = String(name.dropFirst(3))
            return !pattern.isEmpty && (try? NSRegularExpression(pattern: pattern, options: [])) != nil
        }
    }

    private static func validActivation(_ value: TopologyConfigValue?, for name: String) -> Bool {
        guard let value, value != .null else { return true }
        guard var fields = value.objectValue, fields.removeValue(forKey: "observer") ?? .null == .null else { return false }
        var expected: Fields = ["num_bits": .int(8), "type": .string("float"), "symmetric": .bool(true), "dynamic": .bool(true)]
        switch name {
        case "linear_fp8", "dfly_private_lm_head":
            expected["strategy"] = .string("group")
            expected["group_size"] = .int(128)
        case "moe_int4", "dfly_lc_proj": expected["strategy"] = .string("token")
        case "draft_fp8_block_dfly": expected["strategy"] = .string("tensor")
        default: return false
        }
        return fields == expected
    }
}

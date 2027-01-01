import BasaltCore
@testable import BasaltInference
import Testing

struct HYV4FlashMixedConfigurationTests {
    static func fields(fp8Changes: [String: Any] = [:], int4Changes: [String: Any] = [:]) -> [String: Any] {
        let fp8: [String: Any] = [
            "num_bits": 8, "type": "float", "strategy": "block", "block_structure": [128, 128], "symmetric": true, "dynamic": false,
        ]
        let int4: [String: Any] = [
            "num_bits": 4, "type": "int", "strategy": "group", "group_size": 128, "symmetric": true, "dynamic": false,
        ]
        let linear: [String: Any] = ["format": "float-quantized", "weights": fp8]
        let experts: [String: Any] = ["format": "pack-quantized", "weights": int4]
        var draft = linear
        draft["dfly_private_lm_head"] = ["format": "float-quantized", "weights": fp8.merging(fp8Changes) { _, new in new }] as [String: Any]
        draft["dfly_lc_proj"] = ["format": "pack-quantized", "weights": int4.merging(int4Changes) { _, new in new }] as [String: Any]
        let quant: [String: Any] = [
            "quant_method": "compressed-tensors", "format": "mixed-precision",
            "config_groups": ["linear_fp8": linear, "moe_int4": experts, "draft_fp8_block_dfly": draft],
        ]
        return ["model_type": "hy_v4_flash", "quantization_config": quant]
    }

    @Test func recognizesOnlyMixedHy() throws {
        var config = Self.fields()
        #expect(try HYV4FlashMixedConfiguration.matches(config))
        config["model_type"] = "qwen4"
        #expect(try !HYV4FlashMixedConfiguration.matches(config))
        #expect(try !HYV4FlashMixedConfiguration.matches(["model_type": "hy_v4_flash"]))
    }

    @Test func rejectsInvalidNestedContracts() {
        for config in [Self.fields(fp8Changes: ["block_structure": [128, 64]]), Self.fields(fp8Changes: ["num_bits": true]),
                       Self.fields(fp8Changes: ["symmetric": 1]), Self.fields(int4Changes: ["dynamic": 0]),
                       Self.fields(int4Changes: ["group_size": 128.5]), Self.fields(int4Changes: ["group_size": "128"]),
                       Self.fields(int4Changes: ["zero_point_signed": true])] {
            #expect(throws: BasaltError.self) { try HYV4FlashMixedConfiguration.matches(config) }
        }
    }

    @Test func rejectsStaticActivationsAndConflictingQuantization() throws {
        var config = Self.fields()
        var quant = try #require(config["quantization_config"] as? [String: Any])
        var groups = try #require(quant["config_groups"] as? [String: [String: Any]])
        groups["linear_fp8"]?["input_activations"] = ["dynamic": false]
        quant["config_groups"] = groups
        config["quantization_config"] = quant
        #expect(throws: BasaltError.self) { try HYV4FlashMixedConfiguration.matches(config) }
        config = Self.fields()
        config["quantization"] = ["bits": 4]
        #expect(throws: BasaltError.self) { try HYV4FlashMixedConfiguration.matches(config) }
    }
}

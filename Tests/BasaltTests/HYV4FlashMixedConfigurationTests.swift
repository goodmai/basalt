import BasaltCore
@testable import BasaltInference
import Foundation
import Testing

struct HYV4FlashMixedConfigurationTests {
    static func fields(fp8Changes: [String: Any] = [:], int4Changes: [String: Any] = [:]) -> [String: Any] {
        let fp8: [String: Any] = [
            "num_bits": 8, "type": "float", "strategy": "block", "block_structure": [128, 128], "symmetric": true, "dynamic": false,
        ]
        let int4: [String: Any] = [
            "num_bits": 4, "type": "int", "strategy": "group", "group_size": 128, "symmetric": true, "dynamic": false,
        ]
        let group: [String: Any] = ["type": "float", "num_bits": 8, "strategy": "group", "group_size": 128,
                                     "symmetric": true, "dynamic": true, "observer": NSNull()]
        let token: [String: Any] = ["type": "float", "num_bits": 8, "strategy": "token", "symmetric": true, "dynamic": true]
        let linear: [String: Any] = ["format": "float-quantized", "weights": fp8, "targets": ["re:.*q_b_proj$"], "input_activations": group]
        let experts: [String: Any] = ["format": "pack-quantized", "weights": int4, "targets": ["re:.*experts.*"], "input_activations": token]
        var draft = linear
        draft["input_activations"] = token.merging(["strategy": "tensor"]) { _, new in new }
        draft["dfly_private_lm_head"] = linear.merging(["weights": fp8.merging(fp8Changes) { _, new in new }, "targets": ["lm_head"]]) { _, new in new }
        draft["dfly_lc_proj"] = experts.merging(["weights": int4.merging(int4Changes) { _, new in new }, "targets": ["re:.*logit_correction.*"]]) { _, new in new }
        let quant: [String: Any] = [
            "quant_method": "compressed-tensors", "format": "mixed-precision", "ignore": ["re:^visual\\..*"],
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

    @Test func optionalMetadataAndStrategyBoundaries() throws {
        var config = Self.fields()
        var quant = try #require(config["quantization_config"] as? [String: Any])
        var groups = try #require(quant["config_groups"] as? [String: [String: Any]])
        let token = try #require(groups["moe_int4"]?["input_activations"])
        let tensor = try #require(groups["draft_fp8_block_dfly"]?["input_activations"])
        groups["linear_fp8"]?["targets"] = nil
        groups["moe_int4"]?["input_activations"] = nil
        groups["draft_fp8_block_dfly"]?["input_activations"] = NSNull()
        quant["ignore"] = [String]()
        quant["config_groups"] = groups
        config["quantization_config"] = quant
        #expect(try HYV4FlashMixedConfiguration.matches(config))
        for (name, invalid) in [("moe_int4", tensor), ("draft_fp8_block_dfly", token)] {
            var changed = groups
            changed[name]?["input_activations"] = invalid
            quant["config_groups"] = changed
            config["quantization_config"] = quant
            #expect(throws: BasaltError.self) { try HYV4FlashMixedConfiguration.matches(config) }
        }
    }

    @Test func rejectsMalformedSelectorsAndDynamicMetadata() throws {
        var config = Self.fields()
        var quant = try #require(config["quantization_config"] as? [String: Any])
        let original = try #require(quant["config_groups"] as? [String: [String: Any]])
        let invalid: [Any] = ["Linear", [1], [""], ["  "], [" lm_head"], ["re:"], ["re:["], ["ok", false] as [Any], NSNull()]
        for value in invalid {
            config["quantization_config"] = quant.merging(["ignore": value]) { _, new in new }
            #expect(throws: BasaltError.self) { try HYV4FlashMixedConfiguration.matches(config) }
        }
        for value in invalid + [[String]()] {
            var groups = original
            groups["linear_fp8"]?["targets"] = value
            quant["config_groups"] = groups
            config["quantization_config"] = quant
            #expect(throws: BasaltError.self) { try HYV4FlashMixedConfiguration.matches(config) }
        }
        let changes: [[String: Any]] = [["strategy": "token"], ["type": "int"], ["num_bits": 4], ["symmetric": false],
                                        ["group_size": 64], ["dynamic": 1], ["observer": true], ["unknown": 0]]
        for change in changes {
            var groups = original
            var head = try #require(groups["draft_fp8_block_dfly"]?["dfly_private_lm_head"] as? [String: Any])
            let activation = try #require(head["input_activations"] as? [String: Any])
            head["input_activations"] = activation.merging(change) { _, new in new }
            groups["draft_fp8_block_dfly"]?["dfly_private_lm_head"] = head
            quant["config_groups"] = groups
            config["quantization_config"] = quant
            #expect(throws: BasaltError.self) { try HYV4FlashMixedConfiguration.matches(config) }
        }
    }
}

import Foundation
import MLX
import Testing
@testable import BasaltInference

@Suite("Nested quantization metadata on direct MLX export")
struct W42NestedQuantizationExportTests {
    @Test("Dense and requantized exports shed stale text recipes while source preserves them")
    func roundTrip() throws {
        let scratch = try WeightConverterTests.Scratch()
        let input = scratch.url("q4")
        try WeightConverter(precision: .affine(bits: 4, groupSize: 64)).run(source: scratch.source, output: input)
        var config = try WeightConverterTests.config(input)
        let block = try #require(config["quantization"] as? [String: Any])
        config["text_config"] = [
            "hidden_size": 128,
            "quantization": block,
            "quantization_config": block,
            "basalt_ptq_recipe": "autoround",
        ]
        config["vision_config"] = ["hidden_size": 96]
        let bytes = try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
        let sourceConfig = input.appending(component: "config.json")
        try bytes.write(to: sourceConfig)
        let outputs: [(WeightConverter.Precision, String, String)] = [
            (.dense(.bfloat16), "bf16", "dense:bf16"),
            (.affine(bits: 8, groupSize: 64), "q8", "affine:8:64"),
            (.source, "copy", "affine:4:64"),
        ]
        for (precision, name, format) in outputs {
            let output = scratch.url(name)
            try WeightConverter(precision: precision).run(source: input, output: output)
            let reloaded = try UniversalSourceReader.detect(at: output)
            #expect(reloaded.format == format)
            let result = try WeightConverterTests.config(output)
            let text = try #require(result["text_config"] as? [String: Any])
            #expect(text["hidden_size"] as? Int == 128)
            #expect(result["vision_config"] as? [String: Int] == ["hidden_size": 96])
            if precision == .source {
                #expect(try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]) == bytes)
            } else {
                #expect(UniversalSourceReader.customConfigKeys.allSatisfy { text[$0] == nil })
            }
        }
        #expect(try Data(contentsOf: sourceConfig) == bytes)
    }
}

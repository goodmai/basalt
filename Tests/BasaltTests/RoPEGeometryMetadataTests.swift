import BasaltCore
@testable import BasaltInference
import Foundation
import MLXLMCommon
import Testing

@Suite("RoPE dimensions from runtime checkpoint metadata")
struct RoPEGeometryMetadataTests {
    private static let text: [String: Int] = ["num_attention_heads": 1, "head_dim": 256, "rope_theta": 10000]

    private static func checkRejected(_ text: [String: Any]) {
        let config: [String: Any] = ["model_type": "qwen3_5", "text_config": text]
        #expect(PolarGeometry.rotatedDims(config: config) == nil)
        #expect(GaugeRoPELayout(config: config) == nil)
    }

    @Test("Reject invalid dimensions and malformed explicit factors instead of using a fallback")
    func malformedNumbers() {
        var config: [String: Any] = Self.text
        config["hidden_size"] = 256
        for bad in [true, "1", 0, -2, 1.5, Int.max, Double.infinity] as [Any] {
            for key in ["head_dim", "num_attention_heads"] {
                var invalid = config
                invalid[key] = bad
                Self.checkRejected(invalid)
            }
        }
        for bad in [true, "1", 0, -1, 1.5, Double.nan, Double.infinity, 1e300, 0.249] as [Any] {
            config["partial_rotary_factor"] = bad
            Self.checkRejected(config)
        }
        for bad in [true, "1", 0, -1, Double.nan, Double.infinity, 1e300] as [Any] {
            var invalid: [String: Any] = Self.text
            invalid["rope_theta"] = bad
            #expect(GaugeRoPELayout(config: invalid) == nil)
        }
    }

    @Test("JSON numbers distinguish a single head and a full rotation from a boolean")
    func jsonNumbers() throws {
        for raw in ["1e300", "true", "1", "0.25"] {
            let json = """
            {"model_type":"qwen3_5","num_attention_heads":1,"head_dim":256,
             "rope_parameters":{"rope_theta":10000,"partial_rotary_factor":\(raw)}}
            """
            let config = try #require(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
            let expected = ["1": 256, "0.25": 64][raw]
            #expect(PolarGeometry.rotatedDims(config: config) == expected)
            #expect(GaugeRoPELayout(config: config)?.rotaryDims == expected)
        }
    }

    @Test("Use the loaded architecture's partial rotation defaults and precedence")
    func defaults() {
        var text: [String: Any] = Self.text
        text["partial_rotary_factor"] = 0.5
        text["rope_parameters"] = ["rope_theta": 10000]
        for type in ModelCapabilities.gaugeRoPEModelTypes {
            let config: [String: Any] = ["model_type": type, "text_config": text]
            #expect(PolarGeometry.rotatedDims(config: config) == 64)
            #expect(GaugeRoPELayout(config: config)?.rotaryDims == 64)
        }
        let config: [String: Any] = ["model_type": "qwen4", "text_config": text]
        #expect(PolarGeometry.rotatedDims(config: config) == 128)
        text["partial_rotary_factor"] = nil
        let scaling: [String: Any] = ["model_type": "qwen4_exp", "num_attention_heads": 4,
                                      "hidden_size": 1024, "rope_scaling": ["partial_rotary_factor": 0.5]]
        #expect(PolarGeometry.rotatedDims(config: scaling) == 128)
        for type in ["qwen4", "qwen4_exp", "qwen3", "qwen3_next", "lfm2"] {
            let expected = type.hasPrefix("qwen4") ? 64 : 256
            #expect(PolarGeometry.rotatedDims(config: ["model_type": type, "text_config": text]) == expected)
        }
    }

    @Test("Qwen4 rejects an unrepresentable or out-of-range rotation during validation")
    func qwen4() throws {
        let data = Data(TinyModel.Family.qwen4.config.utf8)
        var config = try JSONDecoder.json5().decode(Qwen4Configuration.self, from: data).validated()
        #expect(config.rotaryDim > 0)
        for factor in [Float.nan, .infinity, .greatestFiniteMagnitude, -1, 0, 1.01] {
            config.ropeParameters.partialRotaryFactor = factor
            #expect(config.rotaryDim == 0)
            #expect(throws: BasaltError.self) { try config.validated() }
        }
    }
}

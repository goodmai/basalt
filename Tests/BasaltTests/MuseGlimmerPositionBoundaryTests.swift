import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Muse Glimmer model and position admission", .serialized)
struct MuseGlimmerPositionBoundaryTests {
    @Test("Reject invalid counts before the upstream default layer list is allocated",
          arguments: [-1, 0, 513, Int.max])
    func layerCount(_ value: Int) {
        let invalid = #"{"num_hidden_layers":\#(value)}"#
        for json in [invalid, #"{"text_config":\#(invalid)}"#, #"{"text_config":{},"vision_config":\#(invalid)}"#] {
            #expect(throws: BasaltError.self) {
                _ = try MuseGlimmerTextConfiguration.decodeFlexible(from: Data(json.utf8))
            }
        }
    }

    @Test("Runtime rejects out-of-range dimensions",
          arguments: ["num_attention_heads", "head_dim", "sliding_window", "max_position_embeddings", "hidden_size", "vocab_size"])
    func configBounds(_ key: String) {
        let json = #"{"\#(key)":\#(Int.max - 1)}"#
        #expect(throws: BasaltError.self) {
            _ = try MuseGlimmerTextConfiguration.decodeFlexible(from: Data(json.utf8))
        }
    }

    @Test("JSON5 flat and multimodal envelopes share scale and geometry checks")
    func nestedAndFlat() throws {
        for json in ["{num_hidden_layers: 4,}", "{text_config: {num_hidden_layers: 4}, vision_config: {num_hidden_layers: 1}}"] {
            let config = try MuseGlimmerTextConfiguration.decodeFlexible(from: Data(json.utf8))
            #expect(config.layerTypes.count == 4)
            #expect(config.layerRopeTheta.count == 4)
        }
        for json in ["{qk_scale_factor: 0}", "{text_config: {rms_norm_eps: -1}}", "{head_dim: 15}"] {
            #expect(throws: BasaltError.self) {
                _ = try MuseGlimmerTextConfiguration.decodeFlexible(from: Data(json.utf8))
            }
        }
    }

    @Test("The scalar RoPE ramp preserves valid positions and saturates beyond Int32")
    func scalarLimits() {
        let limit = Int(Int32.max)
        let cases: [(Int, [Int32])] = [
            (Int.max, [.max]), (Int.min, [.min, .min]),
            (limit - 1, [.max - 1, .max, .max]), (-1, [-1, 0, 1]), (2047, [2047, 2048])
        ]
        for (start, expected) in cases {
            let result = MuseGlimmerTextAttention.resolvePositions(batch: 2, length: expected.count, ropeOffset: .scalar(start))
            #expect(result.shape == [2, expected.count])
            #expect(result.asArray(Int32.self) == expected + expected)
        }
    }
}

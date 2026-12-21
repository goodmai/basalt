import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Mistral 5 Nano expert geometry")
struct NemoChonkLayoutTests {
    @Test
    func validLayers() {
        let expected = [5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50, 52, 54, 57, 59, 61, 64, 66]
        let names = Set(expected.map { "layers.\($0)" }).union(["mtp_layers.0"])
        #expect(NemoChonkExpertLayout.groups == names)
    }

    @Test
    func malformedGeometry() {
        let cases: [(String, [Int], String)] = [
            ("layers.0.experts.1.w1.weight", [4096, 384], "U8"),
            ("layers.12.experts.511.w1.weight", [4096, 384], "F8_E4M3"),
            ("layers.12.experts.511.w1.weight_scale", [4096, 24], "F8_E5M2"),
            ("layers.12.experts.511.w2.weight_scale", [4096, 24], "U8"),
            ("layers.12.experts.512.w1.weight", [4096, 384], "U8"),
            ("layers.12.experts.01.w1.weight", [4096, 384], "U8"),
            ("layers.12.experts.1.w3.weight", [4096, 384], "U8"),
            ("mtp_layers.1.experts.1.w1.weight", [4096, 384], "U8"),
            ("mtp_layers.0.experts.1.w2.pre_scale", [768], "BF16"),
            ("mtp_layers.0.experts.1.w1.scales", [4096, 12], "U8"),
            ("layers.5.experts.1.w1.weight", [0, 72], "U32")
        ]
        for (name, shape, dtype) in cases {
            let width = dtype == "BF16" ? 2 : dtype == "U32" ? 4 : 1
            let item = TensorDescriptor(
                name: name, shape: shape, dtype: dtype, byteOffset: 32, byteLength: Int64(shape.reduce(width, *)), shardID: "one"
            )
            #expect(throws: BasaltError.self) { try NemoChonkExpertLayout.mxFP4.validate(item) }
            #expect(throws: BasaltError.self) { try NemoChonkExpertLayout.pvMACaQ3.validate(item) }
        }
    }

    @Test
    func expertRegistry() {
        var modules: [String: TopologyConfigValue] = [
            "layers.12.experts.0.w1": .object([:]), "layers.12.experts.0.w2": .object([:]),
            "layers.12.shared_experts.w1": .object([:]), "embeddings": .object([:])
        ]
        #expect(NemoChonkExpertLayout.routedCount(nil) == 0)
        #expect(NemoChonkExpertLayout.routedCount(modules) == 2)
        modules["mtp_layers.0.experts.512.w1"] = .object([:])
        #expect(NemoChonkExpertLayout.routedCount(modules) != 2)
    }

    @Test
    func parameters() throws {
        var config: [String: TopologyConfigValue] = [
            "dim": .int(3072), "n_layers": .int(72),
            "hybrid_layer_pattern": .string("M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"),
            "moe": .object(["num_experts": .int(512), "num_experts_per_tok": .int(10),
                            "expert_latent_dim": .int(768), "expert_hidden_dim": .int(4096)]),
            "mtp": .object(["n_layers": .int(1), "is_moe": .bool(true)]),
            "converted": .object(["PackMxfp4RoutedExperts": .bool(true)])
        ]
        #expect(try NemoChonkExpertLayout.resolve(config, path: "params") == .mxFP4)
        config["macaq_quantization"] = .object([
            "version": .int(1), "bits": .int(3), "group_size": .int(64),
            "hadamard_block": .int(64), "per_expert_pre_scale": .bool(true)
        ])
        #expect(throws: BasaltError.self) { try NemoChonkExpertLayout.resolve(config, path: "conflict") }
        config["converted"] = nil
        #expect(try NemoChonkExpertLayout.resolve(config, path: "pv") == .pvMACaQ3)
        for key in ["dim", "n_layers", "hybrid_layer_pattern", "mtp", "moe", "macaq_quantization"] {
            var broken = config
            broken[key] = nil
            #expect(throws: BasaltError.self) { try NemoChonkExpertLayout.resolve(broken, path: key) }
        }
    }
}

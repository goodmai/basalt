import Foundation
import Testing
@testable import BasaltCore

@Suite("Config-free CALE raw core inspection (#1847)")
struct W50CaleInspectionTests {
    private static let bank = "core_ops.L00.gate_up"

    private static func make(in directory: URL, shape: [Int] = [1, 2, 4]) throws -> [String: Any] {
        let header: [String: Any] = [
            bank: ["dtype": "BF16", "shape": shape, "data_offsets": [0, 16]],
            "core_ops.L00.orig_to_local": ["dtype": "I32", "shape": [2], "data_offsets": [16, 24]],
            "embed_corebpe_raw.weight": ["dtype": "BF16", "shape": [4, 4], "data_offsets": [24, 56]],
            "lm_head_corebpe_raw.weight": ["dtype": "BF16", "shape": [4, 4], "data_offsets": [56, 88]],
            "embed_corebpe_raw.sub_to_orig": ["dtype": "I64", "shape": [4], "data_offsets": [88, 120]],
            "lm_head_corebpe_raw.sub_to_orig": ["dtype": "I64", "shape": [4], "data_offsets": [120, 152]],
        ]
        let data = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var file = withUnsafeBytes(of: UInt64(data.count).littleEndian) { Data($0) }
        file.append(data)
        file.append(Data(count: 152))
        try file.write(to: directory.appending(component: "core.safetensors"))
        return [
            "format": "cale_cold_standalone_rcm_bf16_v2", "file": "core.safetensors", "ple_enabled": false,
            "vocab_mode": "core_bpe_raw", "v_sub": 4, "router_mode": "full256_a2", "sh_scales": [:] as [String: Int],
            "quantization": "none_pure_bf16", "expected_file_bytes": file.count,
            "core_layer_params": ["L00": 8], "total_real_bf16_params": 40,
            "core_kinds": ["L00": "hybrid_dense_routed_moe"], "tensor_byte_offsets": [bank: 0],
            "text_config": [
                "kept_orig_layers": [0], "hidden_size": 4, "num_hidden_layers": 1,
                "num_experts": 2, "num_experts_per_tok": 2, "layer_types": ["linear_attention"],
                "vocab_size": 4, "eos_token_id": 3
            ] as [String: Any],
        ]
    }

    private static func inspect(_ manifest: [String: Any], in root: URL) async throws -> ModelInspector.Report {
        let url = root.appending(component: "core.manifest.json")
        try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys]).write(to: url)
        return await ModelInspector().inspect(modelIdOrPath: root.path)
    }

    @Test("The declared single shard, vocabulary and per-layer counts must match")
    func rawCore() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("inspect-cale")
        defer { try? FileManager.default.removeItem(at: root) }
        let manifest = try Self.make(in: root)
        let valid = try await Self.inspect(manifest, in: root)
        #expect(valid.intact)
        #expect(valid.detectedBitWidth == 16)
        #expect(valid.bitWidthDescription.contains("CALE"))
        #expect(valid.totalShards == 1)
        let bytes = try #require(manifest["expected_file_bytes"] as? Int)
        #expect(valid.totalSizeBytes == Int64(bytes))
        var invalidText = try #require(manifest["text_config"] as? [String: Any])
        invalidText["eos_token_id"] = 4
        let invalid: [String: Any] = [
            "text_config": invalidText, "top_k": 3,
            "file": "missing.safetensors", "v_sub": 3, "total_real_bf16_params": 41,
            "core_layer_params": ["L00": 7], "tensor_byte_offsets": [Self.bank: 2],
            "expected_file_bytes": 1, "quantization": "int4", "vocab_mode": "other",
        ]
        for (key, value) in invalid {
            var broken = manifest
            broken[key] = value
            let result = try await Self.inspect(broken, in: root)
            #expect(!result.intact, "Accepted inconsistent \(key)")
        }
        try Data("{".utf8).write(to: root.appending(component: "config.json"))
        #expect(!(try await Self.inspect(manifest, in: root)).intact)
    }

    @Test("Malformed shapes cannot pass with plausible byte spans", arguments: [[1, 1, 4], [Int.max, 2], [1, 0]])
    func geometry(shape: [Int]) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("inspect-cale-geometry")
        defer { try? FileManager.default.removeItem(at: root) }
        let bad = try Self.make(in: root, shape: shape)
        #expect(!(try await Self.inspect(bad, in: root)).intact)
    }
}

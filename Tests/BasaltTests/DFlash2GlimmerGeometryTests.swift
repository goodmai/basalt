import BasaltCore
@testable import BasaltInference
import Foundation
import MLXLMCommon
import Testing

@Suite("DFlash2 raw MLX and GGUF geometry admission (#1780)", .serialized)
struct DFlash2GlimmerGeometryTests {
    private let target = DFlash2TargetGeometry(hiddenSize: 64, numLayers: 4)

    private func mlx(_ key: String, _ value: Int) throws -> DFlash2Config {
        var root: [String: Any] = [
            "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
            "intermediate_size": 128, "block_size": 16, "mask_token_id": 1, "head_dim": 32,
            "sliding_window": 2048, "dflash_config": ["target_layer_ids": [0]],
        ]
        root[key] = value
        return try DFlash2GlimmerLoader.parseMLXConfig(data: JSONSerialization.data(withJSONObject: root), targetGeometry: target)
    }

    private func gguf(_ key: String, _ value: Int) throws -> DFlash2Config {
        var metadata: [String: GGUFValue] = [
            "general.architecture": .string("dflash"), "dflash.embedding_length": .uint(64), "dflash.block_count": .uint(1),
            "dflash.attention.head_count": .uint(4), "dflash.attention.key_length": .uint(32),
            "dflash.feed_forward_length": .uint(128), "dflash.block_size": .uint(16),
            "tokenizer.ggml.mask_token_id": .uint(1), "dflash.attention.sliding_window": .uint(2048), "dflash.target_layers": .array([.int(1)]),
        ]
        metadata[key] = .int(Int64(value))
        return try DFlash2GlimmerLoader.parseGGUFConfig(metadata: metadata, tensors: [], targetGeometry: target)
    }

    @Test(arguments: [
        ("hidden_size", "dflash.embedding_length", Int.max),
        ("hidden_size", "dflash.embedding_length", 3),
        ("num_attention_heads", "dflash.attention.head_count", Int.max),
        ("num_attention_heads", "dflash.attention.head_count", 0),
        ("num_hidden_layers", "dflash.block_count", -1),
        ("block_size", "dflash.block_size", Int.max),
        ("block_size", "dflash.block_size", 0),
        ("mask_token_id", "tokenizer.ggml.mask_token_id", Int(Int32.max) + 1),
        ("sliding_window", "dflash.attention.sliding_window", DFlashRingKVCache.maxRingSize - 1),
    ])
    func rejectsMalformedDimensions(mlxKey: String, ggufKey: String, value: Int) {
        #expect(throws: BasaltError.self) { try mlx(mlxKey, value) }
        #expect(throws: BasaltError.self) { try gguf(ggufKey, value) }
    }

    @Test func acceptsExplicitWidthAndReservesSpaceForBlock() throws {
        let a = try mlx("block_size", 32)
        let b = try gguf("dflash.block_size", 32)
        #expect(a.ringSize == 2080)
        #expect(b.ringSize == 2080)
        #expect(a.headDimOverride == 32)
        #expect(b.headDimOverride == 32)
        #expect(throws: BasaltError.self) { try mlx("target_hidden_size", 63) }
    }

    @Test func rejectsInvalidSidecarGeometryBeforeDerivingIntermediateSize() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = try TinyModel.make(.museGlimmerText)
        let raw: [String: Any] = [
            "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
            "dflash_config": ["model_dim": Int.max, "block_size": 16, "mask_token_id": 1, "target_layer_ids": [0]] as [String: Any],
        ]
        let bytes = try JSONSerialization.data(withJSONObject: raw)
        var explicit = raw
        explicit["intermediate_size"] = 128
        let config = try JSONSerialization.data(withJSONObject: explicit)
        #expect(throws: BasaltError.self) { try DFlash2GlimmerLoader.parseMLXConfig(data: config, targetGeometry: target) }
        try bytes.write(to: dir.appending(component: "config.json"))
        try Data().write(to: dir.appending(component: "model.safetensors"))
        do {
            _ = try DFlashSidecarAdapter.loadFromDirectory(dir, rootDir: dir, target: model)
            Issue.record("Invalid model_dim accepted")
        } catch MTPSidecarError.malformed(let reason) {
            #expect(reason.contains("geometry out of bounds"))
        }
    }

    @Test func rejectsNonWeightIndexEntryBeforeShardDiscovery() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let model = try TinyModel.make(.museGlimmerText)
        let raw: [String: Any] = [
            "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 4,
            "dflash_config": ["block_size": 16, "mask_token_id": 1, "target_layer_ids": [0]] as [String: Any],
        ]
        let index = ["weight_map": ["fc.weight": "other.bin"]]
        try JSONSerialization.data(withJSONObject: raw).write(to: dir.appending(component: "config.json"))
        try JSONSerialization.data(withJSONObject: index).write(to: dir.appending(component: "model.safetensors.index.json"))
        do {
            _ = try DFlash2GlimmerLoader.loadFromMLXDirectory(dir, target: model)
            Issue.record("Wrong shard extension accepted")
        } catch BasaltError.modelConfigurationInvalid(_, let reason) {
            #expect(reason.contains("Unsafe shard"))
        }
    }
}

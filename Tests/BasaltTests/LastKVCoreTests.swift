import Foundation
import Testing
@testable import BasaltCore

@Suite("LastKV shared history, boundary commits and capacity")
struct LastKVCoreTests {
    private static var marin: [String: Any] {
        [
            "model_type": LastKVConfiguration.modelType, "architectures": [LastKVConfiguration.architecture],
            "akv254_kv_mode": "reusekv", "hidden_size": 4096, "intermediate_size": 14336,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "num_hidden_layers": 32,
            "max_position_embeddings": 262144, "chunk_size": 1024, "v_gap": 95, "vocab_size": 128256,
            "rms_norm_eps": 1e-5, "use_qk_norm": true, "use_nope": false, "deep_kv_rescale": true,
            "deep_rescale_mode": "v", "deep_scale_frozen": false, "rope_theta": 500000,
            "rope_scaling": [
                "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                "high_freq_factor": 4.0, "original_max_position_embeddings": 8192
            ]
        ]
    }

    private static func decode(_ config: [String: Any]) throws -> LastKVConfiguration {
        try JSONDecoder().decode(LastKVConfiguration.self, from: JSONSerialization.data(withJSONObject: config))
    }

    @Test("Slices keep global chunk alignment through split calls and commit after attention")
    func boundaries() throws {
        let config = try Self.decode(Self.marin)
        let plan = LastKVChunkPlanCore(config)
        let slices = Array(try plan.slices(seenTokens: 1023, incomingLength: 2055))
        #expect(slices.map(\.start) == [0, 1, 1025, 2049])
        #expect(slices.map(\.absoluteStart) == [1023, 1024, 2048, 3072])
        #expect(slices.map(\.take) == [1, 1024, 1024, 6])
        #expect(slices.map(\.olderDeep) == [0, 0, 1024, 2048])
        #expect(slices.map(\.prevBlended) == [0, 1024, 1024, 1024])
        #expect(slices.map(\.activeCurrent) == [1024, 1024, 1024, 6])
        #expect(slices.map(\.commitsBoundary) == [true, true, true, false])
        for slice in slices {
            #expect(slice.olderDeep + slice.prevBlended + slice.activeCurrent == slice.absoluteStart + slice.take)
        }
    }

    @Test("Previous and current chunks are both live, including mid-chunk offsets")
    func liveRows() throws {
        let plan = LastKVChunkPlanCore(try Self.decode(Self.marin))
        #expect(plan.bytesPerRow == 4096)
        #expect(plan.ringBytes == 256 << 20)
        let snapshots = try [0, 1, 1023, 1024, 2048, 2049, 3071, 3072].map { try plan.footprint(seenTokens: $0) }
        #expect(snapshots.map(\.deepTokens) == [0, 0, 0, 1024, 2048, 2048, 2048, 3072])
        #expect(snapshots.map(\.previousTokens) == [0, 0, 0, 1024, 1024, 1024, 1024, 1024])
        #expect(snapshots.map(\.currentTokens) == [0, 1, 1023, 0, 0, 1, 1023, 0])
        let first = try plan.footprint(seenTokens: 1023)
        #expect(first.noAliasBytes == ByteCount(1023 * 32 * 4096))
        #expect(first.aliasedBytes == first.noAliasBytes)
        let state = try plan.footprint(seenTokens: 2049)
        #expect(state.noAliasBytes == ByteCount(34848 * 4096))
        #expect(state.aliasedBytes == ByteCount(33824 * 4096))
        for snapshot in snapshots {
            #expect(snapshot.reservedBytes >= snapshot.noAliasBytes)
            #expect(snapshot.noAliasBytes >= snapshot.aliasedBytes)
        }
    }

    @Test("The checkpoint controls the context ceiling with a fixed uncompressed ring", arguments: [8192, 262144])
    func context(_ limit: Int) throws {
        var config = Self.marin
        config["max_position_embeddings"] = limit
        let geometry = try #require(KVCacheGeometry(config: ["text_config": config]))
        let plan = try #require(geometry.lastKV)
        #expect(geometry == KVCacheGeometry(config: config))
        #expect(geometry.isFromConfig)
        #expect(geometry.fixedStateBytes == 268435456)
        #expect(geometry.elementsPerToken == 2048)
        #expect(geometry.keyElementsPerToken == 1024)
        #expect(geometry.bytesPerToken(.q4) == 4096)
        #expect(geometry.bytes(tokens: 131072) == 805306368)
        #expect(geometry.bytes(tokens: 262144) == 1342177280)
        let zones = KVZones.standard.evicting(0.9)
        let bytes = try plan.footprint(seenTokens: limit).reservedBytes
        let tokens = TokenCount(limit)
        #expect(geometry.bytes(tokens: tokens, kvPrecision: .q4, zones: zones) == bytes)
        #expect(geometry.conversionPeakBytes(tokens: tokens, kvPrecision: .q4) == bytes)
        #expect(geometry.maxTokens(fitting: bytes - 1) == TokenCount(limit - 1))
        #expect(geometry.maxTokens(fitting: bytes * 2, kvPrecision: .q4, zones: zones) == tokens)
        #expect(geometry.maxPromptTokens(fitting: bytes, kvPrecision: .q4) == tokens)
        #expect(geometry.maxTokens(fitting: ByteCount(plan.ringBytes)) == .zero)
        #expect(geometry.maxTokens(fitting: ByteCount(.min)) == .zero)
        #expect(geometry.bytes(tokens: TokenCount(.max)) == ByteCount(.max))
        var planner = KVPlanner(maxTokens: 128, precisionLadder: [.q4, .q8], zones: zones)
        planner.geometry = geometry
        #expect(planner.activeZones == nil)
        #expect(!planner.isAdaptive)
        let room = planner.room(promptTokens: limit - 1, requestedMaxTokens: 32, budget: bytes * 2)
        #expect(room.room == 1)
        #expect(room.kvPrecision == nil)
    }

    @Test("One-token chunks and maximum-length requests are lazy and bounds-checked")
    func bounds() throws {
        var config = Self.marin
        config["chunk_size"] = 1
        config["max_position_embeddings"] = Int(Int32.max)
        let plan = LastKVChunkPlanCore(try Self.decode(config))
        let limit = plan.maxPositionEmbeddings
        let stream = try plan.slices(seenTokens: 0, incomingLength: limit)
        #expect(Array(stream.prefix(3)).map(\.olderDeep) == [0, 0, 1])
        #expect(Array(try plan.slices(seenTokens: limit, incomingLength: 0)).isEmpty)
        #expect(throws: BasaltError.self) { try plan.slices(seenTokens: limit, incomingLength: 1) }
        #expect(throws: BasaltError.self) { try plan.slices(seenTokens: 1, incomingLength: Int.max) }
        #expect(throws: BasaltError.self) { try plan.slices(seenTokens: Int.min, incomingLength: 1) }
        #expect(throws: BasaltError.self) { try plan.slices(seenTokens: 1, incomingLength: -1) }
        #expect(throws: BasaltError.self) { try plan.footprint(seenTokens: -1) }
    }

    @Test("The small eager reference accepts decreasing per-head values and scalar seeds")
    func reference() throws {
        let config: [String: Any] = [
            "model_type": LastKVConfiguration.modelType, "hidden_size": 32, "intermediate_size": 48,
            "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 3,
            "vocab_size": 71, "chunk_size": 4, "max_position_embeddings": 64,
            "deep_v_scale_init": [[0.3, 0.7], [0.8, 1.2], [1.1, 0.9]]
        ]
        let small = try Self.decode(config)
        #expect(small.headDim == 8)
        #expect(small.deepVScale(forLayer: 2) == [1.1, 0.9])
        #expect(small.deepVScale(forLayer: 3) == nil)
        #expect(small.deepVScale(forLayer: -1) == nil)
        var scaled = config
        scaled["deep_v_scale_init"] = 0.75
        #expect(try Self.decode(scaled).deepVScale(forLayer: 0) == [0.75, 0.75])
        scaled["deep_v_scale_init"] = [3, 2, 1]
        #expect(try Self.decode(scaled).deepVScale(forLayer: 1) == [2, 2])
        let marin = try Self.decode(Self.marin)
        #expect(marin.ropeScaling?.factor == 8)
        #expect(marin.ropeScaling?.originalMaxPositionEmbeddings == 8192)
        #expect(marin.deepVScale(forLayer: 31) == Array(repeating: 1, count: 8))
    }

    @Test("Invalid LastKV input is rejected before conventional attention budgeting")
    func reject() throws {
        let patches: [(String, Any)] = [
            ("akv254_kv_mode", "perlayerkv"), ("architectures", ["LlamaForCausalLM"]),
            ("use_nope", true), ("use_qk_norm", false), ("deep_scale_frozen", true), ("deep_kv_rescale", false),
            ("deep_rescale_mode", "k"), ("tie_word_embeddings", true), ("attention_bias", true),
            ("chunk_size", 0), ("chunk_size", true), ("chunk_size", 1.1), ("chunk_size", NSNull()),
            ("num_hidden_layers", Int.min), ("head_dim", Int.max), ("v_gap", 30),
            ("num_key_value_heads", 0), ("num_key_value_heads", 7), ("num_attention_heads", 0),
            ("rms_norm_eps", 0), ("rope_theta", -1), ("rope_scaling", ["rope_type": "yarn"]),
            ("deep_v_scale_init", [[1.0]]), ("deep_v_scale_init", Array(repeating: [1, 2], count: 32)),
            ("max_position_embeddings", Int.max)
        ]
        for (key, value) in patches {
            var config = Self.marin
            config[key] = value
            #expect(throws: DecodingError.self) { try Self.decode(config) }
            #expect(KVCacheGeometry(config: config) == nil)
        }
        var huge = Self.marin
        for key in ["num_hidden_layers", "v_gap", "hidden_size", "head_dim"] { huge[key] = 65536 }
        huge["num_key_value_heads"] = 1
        huge["num_attention_heads"] = 1
        huge["chunk_size"] = Int(Int32.max)
        #expect(throws: DecodingError.self) { try Self.decode(huge) }
    }
}

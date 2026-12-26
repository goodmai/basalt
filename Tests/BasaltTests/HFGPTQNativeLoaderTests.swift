@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("HFGPTQNativeLoader strict validation, split-shard companions, index enforcement, and collision guards (#1214)", .serialized)
struct HFGPTQNativeLoaderTests {
    @Test("Split-shard indexed GPTQ and AWQ checkpoints load end-to-end through HFGPTQNativeLoader")
    func splitShardGPTQAndAWQLoadEndToEnd() async throws {
        for (method, quant) in [
            ("gptq", #"{"quant_method":"gptq","bits":4,"group_size":8,"sym":false,"desc_act":false}"#),
            ("awq", #"{"quant_method":"awq","bits":4,"group_size":8,"zero_point":true,"version":"gemm"}"#),
        ] {
            let dir = try Self.makeTempDir("split-\(method)")
            defer { try? FileManager.default.removeItem(at: dir) }
            try Self.writeTinyQwen2Config(in: dir, quantJSON: quant)
            let (s1, s2) = Self.buildShardedQwen2Weights(method: method)
            try save(arrays: s1, url: dir.appending(component: "model-00001-of-00002.safetensors"))
            try save(arrays: s2, url: dir.appending(component: "model-00002-of-00002.safetensors"))
            var wmap: [String: String] = [:]
            for k in s1.keys { wmap[k] = "model-00001-of-00002.safetensors" }
            for k in s2.keys { wmap[k] = "model-00002-of-00002.safetensors" }
            try Self.writeIndex(in: dir, weightMap: wmap)
            #expect(HFGPTQNativeLoader.isGPTQOrAWQCheckpoint(at: dir))
            let container = try #require(
                try await HFGPTQNativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
            )
            let loadedQWeight = await container.perform { ctx -> [Float] in
                let params = Dictionary(ctx.model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
                guard let w = params["model.layers.0.self_attn.q_proj.weight"] else { return [] }
                eval(w)
                return w.asType(.float32).asArray(Float.self)
            }
            let expected = try Self.scalarReferenceProjWeight(method: method, s1: s1, s2: s2)
            #expect(loadedQWeight.count == expected.count)
            #expect(zip(loadedQWeight, expected).allSatisfy { abs($0 - $1) < 1e-3 })
            let logitsShape = await container.perform { ctx in
                let out = ctx.model(MLXArray([Int32(1), Int32(2)], [1, 2]), cache: nil)
                eval(out)
                return out.shape
            }
            #expect(logitsShape == [1, 2, 32])
        }
    }

    @Test("H1 & H5: rejects missing required companions, unsupported versions, and group_size mismatches while accepting symmetric/no-act and group_size=-1")
    func validatesCompanionsVersionsAndGroupSize() throws {
        let qweight = MLXArray(Array(repeating: Int32(bitPattern: 0x9999_9999), count: 8), [1, 8])
        let scales1 = MLXArray([Float16](repeating: Float16(0.5), count: 8), [1, 8])
        let qweight2g = MLXArray(Array(repeating: Int32(bitPattern: 0x9999_9999), count: 16), [2, 8])
        let scales2g = MLXArray([Float16](repeating: Float16(0.5), count: 16), [2, 8])

        let gptqAsym = HFPackedInt4Config(method: .gptq, bits: 4, groupSize: 8, symmetric: false, activationOrder: false)
        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(["a.qweight": qweight, "a.scales": scales1], config: gptqAsym, dtype: .float16)
        }
        let awqZP = HFPackedInt4Config(method: .awq, bits: 4, groupSize: 8, symmetric: false, activationOrder: false)
        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(
                ["a.qweight": MLXArray(Array(repeating: Int32(bitPattern: 0x9999_9999), count: 8), [8, 1]), "a.scales": scales1],
                config: awqZP,
                dtype: .float16
            )
        }
        let gptqDescAct = HFPackedInt4Config(method: .gptq, bits: 4, groupSize: 8, symmetric: true, activationOrder: true)
        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(["a.qweight": qweight2g, "a.scales": scales2g], config: gptqDescAct, dtype: .float16)
        }
        let gptqSym = HFPackedInt4Config(method: .gptq, bits: 4, groupSize: 8, symmetric: true, activationOrder: false)
        let symOut = try HFGPTQNativeLoader.dequantizeWeights(["a.qweight": qweight, "a.scales": scales1], config: gptqSym, dtype: .float16)
        #expect(symOut["a.weight"]?.shape == [8, 8])

        let perChannel = HFPackedInt4Config(method: .gptq, bits: 4, groupSize: -1, symmetric: true, activationOrder: true)
        let pcOut = try HFGPTQNativeLoader.dequantizeWeights(["a.qweight": qweight2g, "a.scales": scales1], config: perChannel, dtype: .float16)
        #expect(pcOut["a.weight"]?.shape == [8, 16])

        let badGroup = HFPackedInt4Config(method: .gptq, bits: 4, groupSize: 8, symmetric: true, activationOrder: false)
        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(["a.qweight": qweight2g, "a.scales": scales1], config: badGroup, dtype: .float16)
        }
        let badAWQ = HFPackedInt4Config(
            method: .awq, bits: 4, groupSize: 8, symmetric: true,
            layout: HFInt4LayoutDescriptor.resolve(method: .awq, version: "exllama")
        )
        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(["a.qweight": qweight, "a.scales": scales1], config: badAWQ, dtype: .float16)
        }
        let badGPTQ = HFPackedInt4Config(
            method: .gptq, bits: 4, groupSize: 8, symmetric: true,
            layout: HFInt4LayoutDescriptor.resolve(method: .gptq, version: "marlin_v99")
        )
        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(["a.qweight": qweight, "a.scales": scales1], config: badGPTQ, dtype: .float16)
        }
    }

    @Test("H2 & H3: rejects invalid dtypes, OOB g_idx, and same-shard/cross-shard weight collisions")
    func rejectsBadDTypesOOBGIdxAndCollisions() async throws {
        let cfg = HFPackedInt4Config(method: .gptq, bits: 4, groupSize: 8, symmetric: true, activationOrder: true)
        let qweight = MLXArray(Array(repeating: Int32(bitPattern: 0x9999_9999), count: 8), [1, 8])
        let scales = MLXArray([Float16](repeating: Float16(0.5), count: 8), [1, 8])
        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(
                ["a.qweight": qweight.asType(.float16), "a.scales": scales], config: cfg, dtype: .float16
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(
                ["a.qweight": qweight, "a.scales": MLXArray([Int32](repeating: 1, count: 8), [1, 8])], config: cfg, dtype: .float16
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(
                ["a.qweight": qweight, "a.scales": scales, "a.g_idx": MLXArray([Float](repeating: 0, count: 8))],
                config: cfg, dtype: .float16
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(
                ["a.qweight": qweight, "a.scales": scales, "a.g_idx": MLXArray([Int32](repeating: 1, count: 8))],
                config: cfg, dtype: .float16
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(
                ["a.qweight": qweight, "a.scales": scales, "a.weight": MLXArray.zeros([8, 8], dtype: .float16)],
                config: cfg, dtype: .float16
            )
        }

        let dir = try Self.makeTempDir("gptq-dup-cross")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Self.writeTinyQwen2Config(in: dir, quantJSON: #"{"quant_method":"gptq","bits":4,"group_size":8,"sym":false,"desc_act":false}"#)
        let (s1, s2) = Self.buildShardedQwen2Weights(method: "gptq")
        var s2WithDup = s2
        s2WithDup["model.layers.0.mlp.up_proj.weight"] = MLXArray.zeros([16, 16], dtype: .float16)
        try save(arrays: s1, url: dir.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: s2WithDup, url: dir.appending(component: "model-00002-of-00002.safetensors"))
        var wmap: [String: String] = [:]
        for k in s1.keys { wmap[k] = "model-00001-of-00002.safetensors" }
        for k in s2WithDup.keys { wmap[k] = "model-00002-of-00002.safetensors" }
        try Self.writeIndex(in: dir, weightMap: wmap)
        await #expect(throws: BasaltError.self) {
            _ = try await HFGPTQNativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
        }
    }

    @Test("H4: strict index rejects missing shard and ignores unlisted stale companion files")
    func strictIndexRejectsMissingAndStaleShards() async throws {
        let dir = try Self.makeTempDir("gptq-h4-missing")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Self.writeTinyQwen2Config(in: dir, quantJSON: #"{"quant_method":"gptq","bits":4,"group_size":8,"sym":false,"desc_act":false}"#)
        let (s1, s2) = Self.buildShardedQwen2Weights(method: "gptq")
        try save(arrays: s1, url: dir.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: s2, url: dir.appending(component: "stale-extra.safetensors"))
        var wmap: [String: String] = [:]
        for k in s1.keys { wmap[k] = "model-00001-of-00002.safetensors" }
        for k in s2.keys { wmap[k] = "model-00002-of-00002.safetensors" }
        try Self.writeIndex(in: dir, weightMap: wmap)
        await #expect(throws: BasaltError.self) {
            _ = try await HFGPTQNativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
        }
    }

    @Test("H3 & H4: rejects duplicate raw companion across unindexed shards and excludes unlisted keys in indexed shards")
    func rejectsDuplicateRawKeysAndFiltersStaleCompanionInIndexedShard() async throws {
        let dir = try Self.makeTempDir("gptq-h3-h4-stale")
        defer { try? FileManager.default.removeItem(at: dir) }
        try Self.writeTinyQwen2Config(in: dir, quantJSON: #"{"quant_method":"gptq","bits":4,"group_size":8,"sym":false,"desc_act":false}"#)
        let (s1, s2) = Self.buildShardedQwen2Weights(method: "gptq")
        var s2NoUpScale = s2
        let removedScale = s2NoUpScale.removeValue(forKey: "model.layers.0.mlp.up_proj.scales")
        let upScale = try #require(removedScale)
        try save(arrays: s1, url: dir.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: s2, url: dir.appending(component: "model-00002-of-00002.safetensors"))
        var wmap: [String: String] = [:]
        for k in s1.keys { wmap[k] = "model-00001-of-00002.safetensors" }
        for k in s2NoUpScale.keys { wmap[k] = "model-00002-of-00002.safetensors" }
        try Self.writeIndex(in: dir, weightMap: wmap)
        await #expect(throws: BasaltError.self) {
            _ = try await HFGPTQNativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
        }

        let unindexedDir = try Self.makeTempDir("gptq-h3-unindexed")
        defer { try? FileManager.default.removeItem(at: unindexedDir) }
        try Self.writeTinyQwen2Config(in: unindexedDir, quantJSON: #"{"quant_method":"gptq","bits":4,"group_size":8,"sym":false,"desc_act":false}"#)
        var s1WithDupScale = s1
        s1WithDupScale["model.layers.0.mlp.up_proj.scales"] = upScale
        try save(arrays: s1WithDupScale, url: unindexedDir.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: s2, url: unindexedDir.appending(component: "model-00002-of-00002.safetensors"))
        await #expect(throws: BasaltError.self) {
            _ = try await HFGPTQNativeLoader.loadContainer(from: unindexedDir, tokenizerLoader: ByteTokenizerLoader())
        }
    }
}

extension HFGPTQNativeLoaderTests {
    private static func makeTempDir(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func writeTinyQwen2Config(in dir: URL, quantJSON: String) throws {
        let cfg = """
        {
          "architectures": ["Qwen2ForCausalLM"],
          "model_type": "qwen2",
          "hidden_size": 16,
          "intermediate_size": 16,
          "num_hidden_layers": 1,
          "num_attention_heads": 2,
          "num_key_value_heads": 2,
          "vocab_size": 32,
          "rms_norm_eps": 1e-6,
          "rope_theta": 10000.0,
          "tie_word_embeddings": true,
          "torch_dtype": "float16",
          "quantization_config": \(quantJSON)
        }
        """
        try Data(cfg.utf8).write(to: dir.appending(component: "config.json"))
    }

    private static func writeIndex(in dir: URL, weightMap: [String: String]) throws {
        let payload: [String: Any] = ["metadata": [:], "weight_map": weightMap]
        let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        try data.write(to: dir.appending(component: SafetensorsIndexResolver.indexFilename))
    }

    private static func buildShardedQwen2Weights(method: String) -> (shard1: [String: MLXArray], shard2: [String: MLXArray]) {
        let isAWQ = method == "awq"
        let packedShape = isAWQ ? [16, 2] : [2, 16]
        let words: [Int32] = (0 ..< 32).map { i in
            let seed = UInt32(0x1357_2468) &+ UInt32(i) &* UInt32(0x0101_0305)
            return Int32(bitPattern: seed)
        }
        let packed = MLXArray(words, packedShape)
        let scaleVals = (0 ..< 32).map { Float16(0.125 + Float($0 % 5) * 0.0625) }
        let scales = MLXArray(scaleVals, [2, 16])
        let zeroWords: [Int32] = [0x1357_2468, 0x2468_1357, 0x3571_4682, 0x4682_3571].map { Int32(bitPattern: UInt32($0)) }
        let qzeros = MLXArray(zeroWords, [2, 2])
        let embVals = (0 ..< (32 * 16)).map { Float16(sin(Double($0) * 0.25) * 0.5) }
        let linearNames = [
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        ]
        var s1: [String: MLXArray] = [
            "model.embed_tokens.weight": MLXArray(embVals, [32, 16]),
            "model.norm.weight": MLXArray.ones([16], dtype: .float16),
            "model.layers.0.input_layernorm.weight": MLXArray.ones([16], dtype: .float16),
            "model.layers.0.post_attention_layernorm.weight": MLXArray.ones([16], dtype: .float16),
            "model.layers.0.self_attn.q_proj.bias": MLXArray.zeros([16], dtype: .float16),
            "model.layers.0.self_attn.k_proj.bias": MLXArray.zeros([16], dtype: .float16),
            "model.layers.0.self_attn.v_proj.bias": MLXArray.zeros([16], dtype: .float16),
        ]
        var s2: [String: MLXArray] = [:]
        for name in linearNames {
            let stem = "model.layers.0.\(name)"
            s1[stem + ".qweight"] = packed
            s2[stem + ".scales"] = scales
            s2[stem + ".qzeros"] = qzeros
        }
        return (s1, s2)
    }

    private static func scalarReferenceProjWeight(
        method: String,
        s1: [String: MLXArray],
        s2: [String: MLXArray]
    ) throws -> [Float] {
        let stem = "model.layers.0.self_attn.q_proj"
        let qWArr = try #require(s1[stem + ".qweight"])
        let scArr = try #require(s2[stem + ".scales"])
        let qZArr = try #require(s2[stem + ".qzeros"])
        let qW = qWArr.asArray(Int32.self).map(UInt32.init(bitPattern:))
        let sc = scArr.asType(.float32).asArray(Float.self)
        let qZ = qZArr.asArray(Int32.self).map(UInt32.init(bitPattern:))
        let isAWQ = method == "awq"
        let awqOrder = HFInt4PackOrder.awqUnpackOrder
        var out = [Float](repeating: 0, count: 16 * 16)
        for k in 0 ..< 16 {
            let g = k / 8
            for n in 0 ..< 16 {
                let rawW = isAWQ
                    ? Int((qW[k * 2 + (n / 8)] >> (awqOrder[n % 8] * 4)) & 0xF)
                    : Int((qW[(k / 8) * 16 + n] >> ((k % 8) * 4)) & 0xF)
                let rawZ = isAWQ
                    ? Int((qZ[g * 2 + (n / 8)] >> (awqOrder[n % 8] * 4)) & 0xF)
                    : Int((qZ[g * 2 + (n / 8)] >> ((n % 8) * 4)) & 0xF) + 1
                out[n * 16 + k] = Float(rawW - rawZ) * sc[g * 16 + n]
            }
        }
        return out
    }
}

extension HFGPTQNativeLoaderTests {
    @Test("R2 H1/M1/M2: rejects AWQ gemv and malformed raw JSON, admits quantization.quant_method alias, excludes native MLX")
    func r2RejectsGEMVMalformedJSONAndHandlesAlias() async throws {
        let gemmCompatibleQ = MLXArray(Array(repeating: Int32(bitPattern: 0x1234_5678), count: 16), [16, 1])
        let gemvCfg = HFPackedInt4Config(
            method: .awq, bits: 4, groupSize: 8, symmetric: true,
            layout: HFInt4LayoutDescriptor.resolve(method: .awq, version: "gemv")
        )
        do {
            _ = try HFGPTQNativeLoader.dequantizeWeights(
                ["a.qweight": gemmCompatibleQ, "a.scales": MLXArray([Float16](repeating: 0.5, count: 16), [2, 8])],
                config: gemvCfg, dtype: .float16
            )
            Issue.record("Expected AWQ gemv dequantizeWeights to fail")
        } catch let error as BasaltError {
            #expect(error.localizedDescription.contains("unsupported AWQ version"))
        }
        let badCases: [(method: String, quant: String, expected: String?)] = [
            ("gptq", #"{"quant_method":"gptq","bits":4.9,"group_size":8,"sym":true}"#, nil),
            ("gptq", #"{"quant_method":"gptq","bits":4,"group_size":8.5,"sym":true}"#, nil),
            ("gptq", #"{"quant_method":"gptq","bits":4,"group_size":0,"sym":true}"#, nil),
            ("gptq", #"{"quant_method":"gptq","bits":4,"group_size":8,"sym":2}"#, nil),
            ("gptq", #"{"quant_method":"gptq","bits":4,"group_size":8,"sym":true,"checkpoint_format":2}"#, nil),
            ("gptq", #"{"quant_method":"gptq","bits":4,"group_size":8,"sym":true,"checkpoint_format":null}"#, nil),
            ("awq", #"{"quant_method":"awq","bits":null,"w_bit":4,"group_size":8,"zero_point":false}"#, "invalid bits"),
            ("awq", #"{"quant_method":"awq","bits":4,"group_size":null,"q_group_size":8,"zero_point":false}"#, "invalid group_size"),
            ("awq", #"{"quant_method":"awq","bits":4,"group_size":8,"zero_point":false,"version":"gemv"}"#, "unsupported AWQ version"),
        ]
        for (method, quant, expected) in badCases {
            let dir = try Self.makeTempDir("gptq-r2-bad")
            defer { try? FileManager.default.removeItem(at: dir) }
            try Self.writeTinyQwen2Config(in: dir, quantJSON: quant)
            let (s1, s2) = Self.buildShardedQwen2Weights(method: method)
            try save(arrays: s1, url: dir.appending(component: "model-00001-of-00002.safetensors"))
            try save(arrays: s2, url: dir.appending(component: "model-00002-of-00002.safetensors"))
            do {
                _ = try await HFGPTQNativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
                Issue.record("Expected failure for \(quant)")
            } catch let error as BasaltError {
                if let expected { #expect(error.localizedDescription.contains(expected)) }
            }
        }
        let aliasDir = try Self.makeTempDir("gptq-r2-alias")
        defer { try? FileManager.default.removeItem(at: aliasDir) }
        let aliasCfg = #"{"model_type":"qwen2","quantization":{"quant_method":"gptq","bits":4,"group_size":8,"sym":true}}"#
        try Data(aliasCfg.utf8).write(to: aliasDir.appending(component: "config.json"))
        let (s1, _) = Self.buildShardedQwen2Weights(method: "gptq")
        try save(arrays: s1, url: aliasDir.appending(component: "model.safetensors"))
        #expect(HFGPTQNativeLoader.isGPTQOrAWQCheckpoint(at: aliasDir))
        let nativeCfg = #"{"model_type":"qwen2","quantization":{"bits":4,"group_size":64}}"#
        try Data(nativeCfg.utf8).write(to: aliasDir.appending(component: "config.json"))
        #expect(!HFGPTQNativeLoader.isGPTQOrAWQCheckpoint(at: aliasDir))
    }
}

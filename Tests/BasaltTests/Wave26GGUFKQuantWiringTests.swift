import BasaltAppCore
import BasaltCore
import BasaltInference
import Foundation
import MLX
import Testing

private enum Wave26GGUFKQuantFixtures {
    static func makeDenseWeights(rows: Int, cols: Int, seed: Float) -> MLXArray {
        let values: [Float] = (0 ..< (rows * cols)).map { idx in
            let x = Float(idx) * 0.037 + seed
            return sin(x) * 0.75 + cos(x * 0.21) * 0.25
        }
        return MLXArray(values, [rows, cols]).asType(.bfloat16)
    }

    static func writeTinyDenseCheckpoint(
        at dir: URL,
        modelType: String = "qwen2",
        merges: [String] = ["a b"]
    ) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let config: [String: Any] = [
            "model_type": modelType,
            "torch_dtype": "bfloat16",
            "max_position_embeddings": 512,
            "hidden_size": 256,
            "num_hidden_layers": 1,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "vocab_size": 32,
            "eos_token_id": 4,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
        ]
        try JSONSerialization.data(withJSONObject: config).write(to: dir.appending(component: "config.json"))
        let tok: [String: Any] = [
            "model": ["type": "BPE", "vocab": ["<unk>": 0, "a": 1, "b": 2, "c": 3], "merges": merges],
            "added_tokens": [
                ["id": 4, "content": "<|endoftext|>", "special": true],
                ["id": 5, "content": "<|extra|>", "special": false],
            ],
        ]
        try JSONSerialization.data(withJSONObject: tok).write(to: dir.appending(component: "tokenizer.json"))
        var arrays: [String: MLXArray] = [
            "model.embed_tokens.weight": makeDenseWeights(rows: 32, cols: 256, seed: 0.1),
            "model.norm.weight": MLXArray([Float](repeating: 1.0, count: 256), [256]).asType(.bfloat16),
            "lm_head.weight": makeDenseWeights(rows: 32, cols: 256, seed: 0.2),
            "model.layers.0.input_layernorm.weight": MLXArray([Float](repeating: 1.0, count: 256), [256]).asType(.bfloat16),
            "model.layers.0.post_attention_layernorm.weight": MLXArray([Float](repeating: 1.0, count: 256), [256]).asType(.bfloat16),
            "model.layers.0.self_attn.q_proj.weight": makeDenseWeights(rows: 256, cols: 256, seed: 0.5),
            "model.layers.0.self_attn.k_proj.weight": makeDenseWeights(rows: 256, cols: 256, seed: 0.9),
            "model.layers.0.self_attn.v_proj.weight": makeDenseWeights(rows: 256, cols: 256, seed: 1.2),
            "model.layers.0.self_attn.o_proj.weight": makeDenseWeights(rows: 256, cols: 256, seed: 1.5),
            "model.layers.0.mlp.gate_proj.weight": makeDenseWeights(rows: 256, cols: 256, seed: 1.8),
            "model.layers.0.mlp.up_proj.weight": makeDenseWeights(rows: 256, cols: 256, seed: 2.0),
            "model.layers.0.mlp.down_proj.weight": makeDenseWeights(rows: 256, cols: 256, seed: 2.3),
        ]
        if modelType == "qwen3" {
            arrays["model.layers.0.self_attn.q_norm.weight"] = MLXArray([Float](repeating: 1.0, count: 64), [64])
            arrays["model.layers.0.self_attn.k_norm.weight"] = MLXArray([Float](repeating: 1.0, count: 64), [64])
        }
        try save(arrays: arrays, url: dir.appending(component: "model.safetensors"))
    }

    static func rawMetadataTypes(at url: URL) throws -> [String: (type: UInt32, elementType: UInt32?, u32: UInt32?)] {
        let data = try Data(contentsOf: url)
        var pos = 0
        func readInt<T: FixedWidthInteger>(_ type: T.Type) -> T {
            let v = data.subdata(in: pos ..< (pos + MemoryLayout<T>.size)).withUnsafeBytes { $0.loadUnaligned(as: T.self) }
            pos += MemoryLayout<T>.size
            return T(littleEndian: v)
        }
        func readString() -> String {
            let len = Int(readInt(UInt64.self))
            let s = String(decoding: data.subdata(in: pos ..< (pos + len)), as: UTF8.self)
            pos += len
            return s
        }
        func skipValue(_ code: UInt32) {
            switch code {
            case 0, 1, 7: pos += 1
            case 2, 3: pos += 2
            case 4, 5, 6: pos += 4
            case 8: _ = readString()
            case 9:
                let et = readInt(UInt32.self)
                let cnt = Int(readInt(UInt64.self))
                for _ in 0 ..< cnt { skipValue(et) }
            case 10, 11, 12: pos += 8
            default: break
            }
        }
        _ = readInt(UInt32.self)
        _ = readInt(UInt32.self)
        _ = readInt(UInt64.self)
        let kvCount = Int(readInt(UInt64.self))
        var result: [String: (type: UInt32, elementType: UInt32?, u32: UInt32?)] = [:]
        for _ in 0 ..< kvCount {
            let key = readString()
            let code = readInt(UInt32.self)
            if code == 4 {
                let v = readInt(UInt32.self)
                result[key] = (code, nil, v)
            } else if code == 9 {
                let et = readInt(UInt32.self)
                let cnt = Int(readInt(UInt64.self))
                result[key] = (code, et, nil)
                for _ in 0 ..< cnt { skipValue(et) }
            } else {
                result[key] = (code, nil, nil)
                skipValue(code)
            }
        }
        return result
    }

    static func writeU16LE(_ value: UInt16, into out: inout [UInt8], at offset: Int) {
        let le = value.littleEndian
        out[offset] = UInt8(truncatingIfNeeded: le)
        out[offset + 1] = UInt8(truncatingIfNeeded: le >> 8)
    }

    static func writeU32LE(_ value: UInt32, into out: inout [UInt8], at offset: Int) {
        let le = value.littleEndian
        out[offset] = UInt8(truncatingIfNeeded: le)
        out[offset + 1] = UInt8(truncatingIfNeeded: le >> 8)
        out[offset + 2] = UInt8(truncatingIfNeeded: le >> 16)
        out[offset + 3] = UInt8(truncatingIfNeeded: le >> 24)
    }

    static func buildRawGGUF(
        arch: String = "qwen2",
        tensors: [(name: String, rawType: UInt32, dims: [Int], payload: Data)]
    ) -> Data {
        func appendInt<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
            withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
        }
        func appendString(_ text: String, to data: inout Data) {
            let utf8 = Array(text.utf8)
            appendInt(UInt64(utf8.count), to: &data)
            data.append(contentsOf: utf8)
        }
        let alignment = 32
        var out = Data()
        appendInt(GGUFFile.magic, to: &out)
        appendInt(UInt32(3), to: &out)
        appendInt(UInt64(tensors.count), to: &out)
        appendInt(UInt64(2), to: &out)
        appendString("general.alignment", to: &out)
        appendInt(UInt32(4), to: &out)
        appendInt(UInt32(alignment), to: &out)
        appendString("general.architecture", to: &out)
        appendInt(UInt32(8), to: &out)
        appendString(arch, to: &out)
        var offset = 0
        for item in tensors {
            appendString(item.name, to: &out)
            appendInt(UInt32(item.dims.count), to: &out)
            for dim in item.dims { appendInt(UInt64(dim), to: &out) }
            appendInt(item.rawType, to: &out)
            appendInt(UInt64(offset), to: &out)
            let end = offset + item.payload.count
            let rem = end % alignment
            offset = rem == 0 ? end : end + (alignment - rem)
        }
        let hRem = out.count % alignment
        if hRem != 0 { out.append(contentsOf: [UInt8](repeating: 0, count: alignment - hRem)) }
        for item in tensors {
            out.append(item.payload)
            let pRem = item.payload.count % alignment
            if pRem != 0 { out.append(contentsOf: [UInt8](repeating: 0, count: alignment - pRem)) }
        }
        return out
    }
}

@Suite("Pure-Swift GGUF K-quant writer wiring and ik_llama.cpp block decoders (#1752)", .serialized)
struct Wave26GGUFKQuantWiringTests {
    private typealias Fixtures = Wave26GGUFKQuantFixtures

    @Test("QuantizationTarget parses and round-trips all five gguf K-quant specs and rejects invalid ones")
    func parseAndRoundTripGGUFSpecs() throws {
        let specs: [(String, GGUFKQuantPreset)] = [
            ("gguf:q8_0", .q8_0), ("gguf:q4_k_m", .q4_k_m), ("gguf:q5_k_m", .q5_k_m), ("gguf:q6_k", .q6_k), ("gguf:iq4_xs", .iq4_xs),
        ]
        for (spec, preset) in specs {
            let parsed = try QuantizationTarget.parse(spec)
            #expect(parsed == .ggufKQuant(preset) && parsed.specString == spec)
            #expect(QuantizationTarget.standardCatalogSpecs.contains(spec))
            #expect(QuantizationRecipe.rtn.supports(target: parsed))
            #expect(!QuantizationRecipe.sinq.supports(target: parsed))
        }
        #expect(try QuantizationTarget.parse("gguf:q2_0") == .ggufQ2_0)
        #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse("gguf:invalid") }
    }

    @Test("UniversalModelConverter maps HF names and metadata into streaming v3 model.gguf and round-trips through GGUFImporter")
    func endToEndGGUFKQuantExportAndImport() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "gguf-kquant-e2e-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDir = root.appending(component: "src")
        try Fixtures.writeTinyDenseCheckpoint(at: srcDir)

        let expected: [(GGUFKQuantPreset, GGMLType, GGMLType)] = [
            (.q8_0, .q8_0, .q8_0), (.q4_k_m, .q4K, .q6K), (.q5_k_m, .q5K, .q6K), (.q6_k, .q6K, .q6K), (.iq4_xs, .iq4XS, .iq4XS),
        ]
        for (preset, qType, vType) in expected {
            let outDir = root.appending(component: "out-\(preset.rawValue)")
            let req = ModelConversionRequest(source: srcDir.path, outputId: "local/tiny-\(preset.rawValue)", target: .ggufKQuant(preset), recipe: "rtn")
            let result = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: srcDir, outputURL: outDir) { _ in }
            #expect(result.shards == 1 && result.bytesAfter > 0)
            let ggufURL = outDir.appending(component: "model.gguf")
            let file = try GGUFFile(url: ggufURL)
            #expect(file.version == 3)
            #expect(file.metadata["general.architecture"] == .string("qwen2"))
            #expect(file.metadata["qwen2.block_count"] == .uint(1))
            #expect(file.metadata["qwen2.embedding_length"] == .uint(256))
            #expect(file.metadata["general.file_type"] == .uint(UInt64(preset.generalFileType)))
            try Self.assertTokenizerAndWire(file: file, ggufURL: ggufURL, preset: preset)
            let qT = try #require(file.tensor("blk.0.attn_q.weight"))
            let vT = try #require(file.tensor("blk.0.attn_v.weight"))
            #expect(qT.type == qType && vT.type == vType)
            #expect(file.tensor("token_embd.weight")?.type == .f16)
            #expect(file.tensor("output_norm.weight")?.type == .f32)
            #expect(file.tensor("blk.0.attn_norm.weight")?.type == .f32)
            #expect(file.floats(qT).allSatisfy { $0.isFinite })
        }
        let reimportDir = root.appending(component: "reimport")
        let importer = GGUFImporter(file: try GGUFFile(url: root.appending(component: "out-q4_k_m/model.gguf")), layout: GGUFGenericArchitectureLayouts.layout(for: .qwen2), grid: .affine, groupSize: 64, minimumBits: 4)
        let summary = try importer.run(output: reimportDir, template: srcDir)
        #expect(summary.tensors == 12 && summary.skipped.isEmpty)
    }

    @Test("GGUF export rejects unsupported architectures, bad tokenizers, incomplete models, duplicate shards, and non-floating weights")
    func ggufExportStrictRejections() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "gguf-kquant-neg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        for unsupported in ["llama", "mistral", "gemma2", "unknown_arch"] {
            let badArch = root.appending(component: "bad-\(unsupported)")
            try Fixtures.writeTinyDenseCheckpoint(at: badArch, modelType: unsupported)
            await #expect(throws: BasaltError.self) {
                _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: badArch.path, outputId: "x", target: .ggufKQuant(.q4_k_m)), preset: .q4_k_m, sourceURL: badArch, outputURL: root.appending(component: "out-\(unsupported)"))
            }
        }
        let noMerges = root.appending(component: "no-merges")
        try Fixtures.writeTinyDenseCheckpoint(at: noMerges, merges: [])
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: noMerges.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: noMerges, outputURL: root.appending(component: "no-merges-out"))
        }
        let badMerge = root.appending(component: "bad-merge")
        try Fixtures.writeTinyDenseCheckpoint(at: badMerge, merges: ["garbage"])
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: badMerge.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: badMerge, outputURL: root.appending(component: "bad-merge-out"))
        }
        let overflowCfg = root.appending(component: "overflow-cfg")
        try Fixtures.writeTinyDenseCheckpoint(at: overflowCfg)
        let badCfg: [String: Any] = ["model_type": "qwen3", "max_position_embeddings": 512, "hidden_size": 256, "num_hidden_layers": 1, "intermediate_size": 256, "num_attention_heads": 4_000_000_000, "num_key_value_heads": 4_000_000_000, "head_dim": 4_000_000_000, "rms_norm_eps": 1e-6, "tie_word_embeddings": true]
        try JSONSerialization.data(withJSONObject: badCfg).write(to: overflowCfg.appending(component: "config.json"))
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: overflowCfg.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: overflowCfg, outputURL: root.appending(component: "overflow-cfg-out"))
        }
        let badEps = root.appending(component: "bad-eps")
        try Fixtures.writeTinyDenseCheckpoint(at: badEps)
        let epsCfg: [String: Any] = ["model_type": "qwen2", "max_position_embeddings": 512, "hidden_size": 256, "num_hidden_layers": 1, "intermediate_size": 256, "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 64, "vocab_size": 32]
        try JSONSerialization.data(withJSONObject: epsCfg).write(to: badEps.appending(component: "config.json"))
        let epsErr = await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: badEps.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: badEps, outputURL: root.appending(component: "bad-eps-out"))
        }
        #expect(epsErr.map { "\($0)".contains("rms_norm_eps") } == true)
        let sparseTok = root.appending(component: "sparse-tok")
        try Fixtures.writeTinyDenseCheckpoint(at: sparseTok)
        try JSONSerialization.data(withJSONObject: ["model": ["type": "BPE", "vocab": ["a": 0, "b": 2], "merges": ["a b"]]]).write(to: sparseTok.appending(component: "tokenizer.json"))
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: sparseTok.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: sparseTok, outputURL: root.appending(component: "sparse-tok-out"))
        }
        let unigramTok = root.appending(component: "unigram-tok")
        try Fixtures.writeTinyDenseCheckpoint(at: unigramTok)
        try JSONSerialization.data(withJSONObject: ["model": ["type": "Unigram", "vocab": [["a", 0.0]]]]).write(to: unigramTok.appending(component: "tokenizer.json"))
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: unigramTok.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: unigramTok, outputURL: root.appending(component: "unigram-tok-out"))
        }
        let incomplete = root.appending(component: "incomplete")
        try Fixtures.writeTinyDenseCheckpoint(at: incomplete)
        try save(arrays: ["model.norm.weight": MLXArray.ones([256])], url: incomplete.appending(component: "model.safetensors"))
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: incomplete.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: incomplete, outputURL: root.appending(component: "incomplete-out"))
        }
        let dupDir = root.appending(component: "dup")
        try Fixtures.writeTinyDenseCheckpoint(at: dupDir)
        try FileManager.default.removeItem(at: dupDir.appending(component: "model.safetensors"))
        try save(arrays: ["model.norm.weight": MLXArray.ones([256])], url: dupDir.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: ["model.norm.weight": MLXArray.ones([256])], url: dupDir.appending(component: "model-00002-of-00002.safetensors"))
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: dupDir.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: dupDir, outputURL: root.appending(component: "dup-out"))
        }
        let intDir = root.appending(component: "int")
        try Fixtures.writeTinyDenseCheckpoint(at: intDir)
        try save(arrays: ["model.norm.weight": MLXArray([Int32](repeating: 1, count: 256), [256])], url: intDir.appending(component: "model.safetensors"))
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: intDir.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: intDir, outputURL: root.appending(component: "int-out"))
        }
    }

    @Test("GGUFFile accepts verified ik_llama.cpp IDs (9/15/36), rejects unverified 131-135/139, and GGUFImporter enforces native vs affine")
    func ggufFileIKLlamaWireIDsAndImporter() throws {
        var i2s = [UInt8](repeating: 0x55, count: GGUFIKLlamaDecoderCore.i2_STensorBytes(elementCount: 256))
        Fixtures.writeU32LE(Float(2.0).bitPattern, into: &i2s, at: 64)
        let rawGGUF = Fixtures.buildRawGGUF(tensors: [
            (name: "blk.0.attn_q.weight", rawType: 36, dims: [256, 1], payload: Data(i2s)),
        ])
        let root = FileManager.default.temporaryDirectory.appending(path: "ik-llama-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appending(component: "ik.gguf")
        try rawGGUF.write(to: url)
        let file = try GGUFFile(url: url)
        #expect(Set(GGUFIKLlamaType.allCases.map(\.rawValue)) == Set([9, 15, 36]))
        #expect(file.ikLlamaTensors.count == 1)
        let tI2 = try #require(file.ikLlamaTensor("blk.0.attn_q.weight"))
        #expect(try file.ikLlamaFloats(tI2).allSatisfy { $0 == 0.0 })

        for badID: UInt32 in [131, 132, 133, 134, 135, 139] {
            let badURL = root.appending(component: "bad-\(badID).gguf")
            try Fixtures.buildRawGGUF(tensors: [(name: "t.bad", rawType: badID, dims: [256], payload: Data(count: 144))]).write(to: badURL)
            #expect(throws: BasaltError.self) { _ = try GGUFFile(url: badURL) }
        }
        let tpl = root.appending(component: "tpl")
        try Fixtures.writeTinyDenseCheckpoint(at: tpl)
        let nativeImp = GGUFImporter(file: file, layout: GGUFGenericArchitectureLayouts.layout(for: .qwen2), grid: .native)
        #expect(throws: BasaltError.self) { _ = try nativeImp.run(output: root.appending(component: "native-out"), template: tpl) }
        let affineImp = GGUFImporter(file: file, layout: GGUFGenericArchitectureLayouts.layout(for: .qwen2), grid: .affine, groupSize: 64, minimumBits: 4)
        let affineSum = try affineImp.run(output: root.appending(component: "affine-out"), template: tpl)
        #expect(affineSum.tensors == 1)
    }

    @Test("ModelConvertReducer resolves ggufKQuant draft state, forces safetensors, and restricts recipes to RTN")
    func reducerDraftAndValidation() {
        var draft = ConversionDraft(sourceId: "Qwen/Qwen3-0.6B", sourceBytes: 1_200_000_000)
        draft.family = .ggufKQuant
        draft.ggufKQuantPreset = .q5_k_m
        draft.containerFormat = .bslt
        draft.recipe = QuantizationRecipe.sinq.rawValue
        let clamped = draft.clampingBits()
        #expect(clamped.resolvedTarget == .ggufKQuant(.q5_k_m))
        #expect(clamped.containerFormat == .safetensors)
        #expect(clamped.supportedRecipes == [.rtn] && clamped.recipe == "rtn")
    }
}

extension Wave26GGUFKQuantWiringTests {
    private static func assertTokenizerAndWire(file: GGUFFile, ggufURL: URL, preset: GGUFKQuantPreset) throws {
        if case .array(let tokItems)? = file.metadata["tokenizer.ggml.tokens"] {
            #expect(tokItems.count == 32)
        } else {
            Issue.record("missing tokenizer.ggml.tokens array")
        }
        #expect(file.metadata["tokenizer.ggml.pre"] == .string("qwen2"))
        #expect(file.metadata["tokenizer.ggml.merges"] == .array([.string("a b")]))
        if case .array(let typeItems)? = file.metadata["tokenizer.ggml.token_type"] {
            #expect(typeItems.count == 32 && Array(typeItems.prefix(6)) == [.int(1), .int(1), .int(1), .int(1), .int(3), .int(4)] && typeItems[6...].allSatisfy { $0 == .int(5) })
        } else {
            Issue.record("missing tokenizer.ggml.token_type array")
        }
        #expect(file.metadata["tokenizer.ggml.eos_token_id"] == .uint(4))
        let wire = try Fixtures.rawMetadataTypes(at: ggufURL)
        for key in [
            "general.alignment", "general.file_type", "qwen2.block_count", "qwen2.embedding_length",
            "qwen2.feed_forward_length", "qwen2.context_length", "qwen2.attention.head_count",
            "qwen2.attention.head_count_kv", "qwen2.attention.key_length", "qwen2.attention.value_length",
            "tokenizer.ggml.eos_token_id",
        ] {
            #expect(wire[key]?.type == 4)
        }
        #expect(wire["qwen2.attention.layer_norm_rms_epsilon"]?.type == 6)
        #expect(wire["qwen2.rope.freq_base"]?.type == 6)
        #expect(wire["tokenizer.ggml.token_type"]?.elementType == 5)
        if preset == .iq4_xs { #expect(wire["general.file_type"]?.u32 == 30) }
    }

    @Test("GGUF export validates vocab_size, tie_word_embeddings, added_tokens, and single vs duplicate vs distinct EOS IDs")
    func ggufExportStrictConfigAndEOS() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "gguf-kquant-eos-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        func writeCfg(_ dir: URL, extra: [String: Any]) throws {
            var cfg: [String: Any] = ["model_type": "qwen2", "max_position_embeddings": 512, "hidden_size": 256, "num_hidden_layers": 1, "intermediate_size": 256, "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 64, "rms_norm_eps": 1e-6, "vocab_size": 32]
            for (k, v) in extra { cfg[k] = v }
            try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
        }
        let badVocab = root.appending(component: "bad-vocab")
        try Fixtures.writeTinyDenseCheckpoint(at: badVocab)
        try writeCfg(badVocab, extra: ["vocab_size": true])
        let vocabErr = await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: badVocab.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: badVocab, outputURL: root.appending(component: "bad-vocab-out"))
        }
        #expect(vocabErr.map { "\($0)".contains("vocab_size") } == true)
        let badTied = root.appending(component: "bad-tied")
        try Fixtures.writeTinyDenseCheckpoint(at: badTied)
        try writeCfg(badTied, extra: ["tie_word_embeddings": 1])
        let tiedErr = await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: badTied.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: badTied, outputURL: root.appending(component: "bad-tied-out"))
        }
        #expect(tiedErr.map { "\($0)".contains("tie_word_embeddings") } == true)
        let multiEOS = root.appending(component: "multi-eos")
        try Fixtures.writeTinyDenseCheckpoint(at: multiEOS)
        try writeCfg(multiEOS, extra: ["eos_token_id": [4, 3]])
        let eosErr = await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: multiEOS.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: multiEOS, outputURL: root.appending(component: "multi-eos-out"))
        }
        #expect(eosErr.map { "\($0)".contains("multiple distinct stop tokens") } == true)
        let dupEOS = root.appending(component: "dup-eos")
        try Fixtures.writeTinyDenseCheckpoint(at: dupEOS)
        try writeCfg(dupEOS, extra: ["eos_token_id": [4, 4]])
        _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: dupEOS.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: dupEOS, outputURL: root.appending(component: "dup-eos-out"))
        let badBoolTok = root.appending(component: "bad-bool-tok")
        try Fixtures.writeTinyDenseCheckpoint(at: badBoolTok)
        try JSONSerialization.data(withJSONObject: ["model": ["type": "BPE", "vocab": ["a": 0, "b": 1], "merges": ["a b"]], "added_tokens": [["id": 2, "content": "<s>", "special": 1]]]).write(to: badBoolTok.appending(component: "tokenizer.json"))
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: badBoolTok.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: badBoolTok, outputURL: root.appending(component: "bad-bool-tok-out"))
        }
        let dupAddedTok = root.appending(component: "dup-added-tok")
        try Fixtures.writeTinyDenseCheckpoint(at: dupAddedTok)
        try JSONSerialization.data(withJSONObject: ["model": ["type": "BPE", "vocab": ["a": 0, "b": 1], "merges": ["a b"]], "added_tokens": [["id": 2, "content": "a", "special": true]]]).write(to: dupAddedTok.appending(component: "tokenizer.json"))
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertGGUFKQuantDirectory(request: ModelConversionRequest(source: dupAddedTok.path, outputId: "x", target: .ggufKQuant(.q8_0)), preset: .q8_0, sourceURL: dupAddedTok, outputURL: root.appending(component: "dup-added-tok-out"))
        }
    }
}

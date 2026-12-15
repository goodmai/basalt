import BasaltCore
@testable import BasaltInference
import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

private enum LAMQLoaderTestFixtures {
    static func makeTrellisStates(rows: Int, cols: Int, bits: Int, seed: Int) -> [UInt32] {
        var states = [UInt32](repeating: 0, count: rows * cols)
        let mask = UInt32((1 << bits) - 1)
        for r in 0 ..< rows {
            var st: UInt32 = 0
            for c in 0 ..< cols {
                let sym = UInt32((r * 7 + c * 5 + seed) & Int(mask))
                st = ((st << UInt32(bits)) | sym) & 4095
                states[r * cols + c] = st
            }
        }
        return states
    }

    static func encodeU32(_ arr: [UInt32]) -> Data {
        var data = Data(capacity: arr.count * 4)
        for v in arr {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        return data
    }

    static func encodeF32(_ arr: [Float]) -> Data {
        encodeU32(arr.map(\.bitPattern))
    }

    static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    struct TinyQwen35Dims {
        let hidden: Int
        let inter: Int
        let vocab: Int
        let attnHeads: Int
        let kvHeads: Int
        let headDim: Int
    }

    struct GroupedArtifactSpec {
        let cols: Int
        let rows0: Int
        let rows1: Int
        let packed0: LAMQPackedCodes
        let packed1: LAMQPackedCodes
        let rowIDs0: [UInt32]
        let rowIDs1: [UInt32]
        let scales0: [Float]
        let scales1: [Float]
        let table: [Float]
        let signs: [Int8]
    }

    struct OpGraphBundleBuilder {
        var rawEntries: [(String, OpGraphTensorDType, [Int], Data)] = []
        var aliases: [String] = []
        var matrices: [String: OpGraphMatrixSpec] = [:]
    }

    static func makeTinyQwen35ConfigJSON(_ dims: TinyQwen35Dims, tie: Bool) -> String {
        """
        {
          "model_type": "qwen3_5",
          "tie_word_embeddings": \(tie ? "true" : "false"),
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": \(dims.hidden),
            "intermediate_size": \(dims.inter),
            "num_hidden_layers": 1,
            "num_attention_heads": \(dims.attnHeads),
            "num_key_value_heads": \(dims.kvHeads),
            "head_dim": \(dims.headDim),
            "full_attention_interval": 1,
            "layer_types": ["full_attention"],
            "vocab_size": \(dims.vocab),
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": \(tie ? "true" : "false")
          }
        }
        """
    }

    static func verifyForwardFinite(_ container: ModelContainer, vocab: Int) async throws {
        let summary: (shape: [Int], finite: Bool) = try await container.perform { context in
            let caches = try context.model.newCache(parameters: nil)
            let input = LMInput(tokens: MLXArray([Int32(1), 2, 3]).reshaped(1, 3))
            let out = try context.model.prepare(input, cache: caches, state: nil, prefill: PrefillParameters())
            let result: MLXArray
            switch out {
            case .logits(let o): result = o.logits
            case .tokens(let t): result = context.model(t.batchedForForward, cache: caches, state: nil).logits
            }
            eval(result)
            let isFinite = result.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
            return (result.shape, isFinite)
        }
        #expect(summary.shape == [1, 3, vocab])
        #expect(summary.finite)
    }
}

@Suite("LAMQ Runtime Native Loaders (Turbo4 & OpGraph)")
struct LAMQRuntimeLoadersTests {
    @Test("LAMQTurbo4Linear matches Float32 dequantized RHT matmul within FP16 tolerance")
    func turbo4LinearParity() {
        let (rows, cols, groupSize) = (32, 256, 128)
        let groups = cols / groupSize
        let qNibbles = (0 ..< (rows * cols)).map { UInt8(($0 * 7 + 3) % 16) }
        var qBytes = [UInt8](repeating: 0, count: rows * (cols / 2))
        for r in 0 ..< rows {
            for b in 0 ..< (cols / 2) {
                qBytes[r * (cols / 2) + b] = qNibbles[r * cols + 2 * b] | (qNibbles[r * cols + 2 * b + 1] << 4)
            }
        }
        let scalesArr = (0 ..< (rows * groups)).map { Float16(0.05 + Float($0 % 5) * 0.02) }
        let signsArr = (0 ..< cols).map { ($0 % 3 == 0) ? Float(-1) : Float(1) }

        let layer = LAMQTurbo4Linear(
            qBytes: MLXArray(qBytes, [rows, cols / 2]),
            scales: MLXArray(scalesArr, [rows, groups]),
            signs: MLXArray(signsArr, [cols]),
            groupSize: groupSize,
            bits: 4
        )
        let x = MLXArray((0 ..< (2 * cols)).map { Float16(sin(Float($0) * 0.03) * 0.5) }, [1, 2, cols])
        let actual = layer(x)

        let qU32 = MLXArray(qBytes, [rows, cols / 2]).view(dtype: .uint32)
        let scF16 = MLXArray(scalesArr, [rows, groups])
        let deqW = MLX.dequantized(
            qU32, scales: scF16, biases: (MLXArray(Float16(-8.0)) * scF16).asType(.float16),
            groupSize: groupSize, bits: 4, mode: .affine, dtype: .float32
        )
        let signsM = MLXArray(signsArr, [cols])
        let rotX = hadamardTransform((x.asType(.float32) * signsM).reshaped(-1, groupSize), scale: 1.0 / Float(groupSize).squareRoot()).reshaped(x.shape)
        let expected = matmul(rotX, deqW.T)
        eval(actual, expected)
        #expect(MLX.max(MLX.abs(actual.asType(.float32) - expected)).item(Float.self) < 0.05)
    }

    @Test("LAMQOpGraphGroupedTrellisLinear matches loadOpGraphArtifact across permuted multi-bit groups", arguments: [256, 320])
    func opgraphGroupedLinearParity(cols: Int) throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "lamq-opgraph-lin-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let (rows, rows0, rows1) = (8, 4, 4)
        let states0 = LAMQLoaderTestFixtures.makeTrellisStates(rows: rows0, cols: cols, bits: 3, seed: 11)
        let states1 = LAMQLoaderTestFixtures.makeTrellisStates(rows: rows1, cols: cols, bits: 2, seed: 29)
        let packed0 = try LAMQBitStreamCodec.packTrellisStates(states0, rows: rows0, columns: cols, bits: 3)
        let packed1 = try LAMQBitStreamCodec.packTrellisStates(states1, rows: rows1, columns: cols, bits: 2)
        let (scales0, scales1): ([Float], [Float]) = ([0.25, 0.5, 0.75, 1.0], [0.4, 0.8, 1.2, 1.6])
        let (rowIDs0, rowIDs1): ([UInt32], [UInt32]) = ([6, 1, 4, 2], [0, 7, 3, 5])
        let table = (0 ..< 4096).map { Float(($0 % 31) - 15) * 0.05 }
        let signs = (0 ..< cols).map { ($0 % 2 == 0) ? Int8(1) : Int8(-1) }

        let refW = try buildRefGroupedArtifact(in: dir, spec: LAMQLoaderTestFixtures.GroupedArtifactSpec(
            cols: cols, rows0: rows0, rows1: rows1, packed0: packed0, packed1: packed1,
            rowIDs0: rowIDs0, rowIDs1: rowIDs1, scales0: scales0, scales1: scales1, table: table, signs: signs
        ))
        let factors = try #require(SylvesterPaleyRHT.factors(dimension: cols, signs: MLXArray(signs, [cols]).asType(.float32)))
        let g0 = OpGraphTrellisGroup(format: .rtr3, rows: rows0, cols: cols, codes: MLXArray(packed0.words, [rows0, packed0.wordsPerRow]), scales: MLXArray(scales0, [rows0]), lut: MLXArray(table, [4096]).asType(.float16))
        let g1 = OpGraphTrellisGroup(format: .rtr2, rows: rows1, cols: cols, codes: MLXArray(packed1.words, [rows1, packed1.wordsPerRow]), scales: MLXArray(scales1, [rows1]), lut: MLXArray(table, [4096]).asType(.float16))
        let layer = LAMQOpGraphGroupedTrellisLinear(inFeatures: cols, outFeatures: rows, inFactors: factors, groups: [g0, g1], rowOrder: (rowIDs0 + rowIDs1).map(Int32.init))

        let x = MLXArray((0 ..< (2 * cols)).map { Float(cos(Float($0) * 0.05) * 0.4) }, [1, 2, cols])
        let actual = layer(x)
        let expected = matmul(x, refW.T)
        eval(actual, expected)
        #expect(MLX.max(MLX.abs(actual - expected)).item(Float.self) < 0.02)
    }

    @Test("LAMQOpGraphTableEmbedding decodes matching unrotated rows across scalar and trellis buckets")
    func opgraphTableEmbeddingParity() throws {
        let (vocab, dim) = (6, 256)
        let scCodes = (0 ..< (2 * dim)).map { UInt32($0 % 256) }
        let scPacked = try LAMQBitStreamCodec.pack(scCodes, rows: 2, columns: dim, bits: 8)
        let scTable = (0 ..< 256).map { Float($0 - 128) * 0.01 }
        let scScales: [Float] = [1.0, 2.0]
        let scSigns = [Int8](repeating: 1, count: dim)

        let trStates = LAMQLoaderTestFixtures.makeTrellisStates(rows: 4, cols: dim, bits: 2, seed: 7)
        let trPacked = try LAMQBitStreamCodec.packTrellisStates(trStates, rows: 4, columns: dim, bits: 2)
        let trTable = (0 ..< 4096).map { Float(($0 % 19) - 9) * 0.05 }
        let trScales: [Float] = [0.5, 1.0, 1.5, 2.0]
        let trSigns = (0 ..< dim).map { ($0 % 2 == 0) ? Int8(1) : Int8(-1) }

        let embed = LAMQOpGraphTableEmbedding(
            embeddingCount: vocab, dimensions: dim,
            bucketOfRow: [0, 1, 1, 0, 1, 1], localIndexOfRow: [0, 0, 1, 1, 2, 3],
            buckets: [
                OpGraphHostBucket(kind: "scalar", bits: 8, stateBits: 8, cols: dim, wordsPerRow: scPacked.wordsPerRow, signs: MLXArray(scSigns, [dim]).asType(.float32), wordsData: LAMQLoaderTestFixtures.encodeU32(scPacked.words), scales: scScales, table: scTable),
                OpGraphHostBucket(kind: "trellis", bits: 2, stateBits: 12, cols: dim, wordsPerRow: trPacked.wordsPerRow, signs: MLXArray(trSigns, [dim]).asType(.float32), wordsData: LAMQLoaderTestFixtures.encodeU32(trPacked.words), scales: trScales, table: trTable),
            ]
        )
        let out = embed(MLXArray([Int32(0), Int32(4), Int32(3)]))
        let refTrRow2 = try LAMQRHT.applyBackward(MLXArray((0 ..< dim).map { c in trTable[Int(trStates[2 * dim + c])] * trScales[2] }, [1, dim]), signs: MLXArray(trSigns, [dim]))
        let refScRow1 = try LAMQRHT.applyBackward(MLXArray((0 ..< dim).map { c in scTable[Int(scCodes[dim + c])] * scScales[1] }, [1, dim]), signs: MLXArray(scSigns, [dim]))
        eval(out, refTrRow2, refScRow1)
        #expect(out.shape == [3, dim])
        #expect(MLX.max(MLX.abs(out[1, 0...].asType(.float32) - refTrRow2[0, 0...])).item(Float.self) < 0.05)
        #expect(MLX.max(MLX.abs(out[2, 0...].asType(.float32) - refScRow1[0, 0...])).item(Float.self) < 0.05)
    }

    private func buildRefGroupedArtifact(in dir: URL, spec: LAMQLoaderTestFixtures.GroupedArtifactSpec) throws -> MLXArray {
        let rawEntries: [(String, OpGraphTensorDType, [Int], Data)] = [
            ("w.g0.codes", .u32, [spec.rows0, spec.packed0.wordsPerRow], LAMQLoaderTestFixtures.encodeU32(spec.packed0.words)),
            ("w.g0.rows", .u32, [spec.rows0], LAMQLoaderTestFixtures.encodeU32(spec.rowIDs0)),
            ("w.g0.scales", .f32, [spec.rows0], LAMQLoaderTestFixtures.encodeF32(spec.scales0)),
            ("w.g0.table", .f32, [4096], LAMQLoaderTestFixtures.encodeF32(spec.table)),
            ("w.g1.codes", .u32, [spec.rows1, spec.packed1.wordsPerRow], LAMQLoaderTestFixtures.encodeU32(spec.packed1.words)),
            ("w.g1.rows", .u32, [spec.rows1], LAMQLoaderTestFixtures.encodeU32(spec.rowIDs1)),
            ("w.g1.scales", .f32, [spec.rows1], LAMQLoaderTestFixtures.encodeF32(spec.scales1)),
            ("w.signs", .i8, [spec.cols], Data(spec.signs.map { UInt8(bitPattern: $0) })),
        ]
        var blob = Data()
        var specs: [String: OpGraphTensorSpec] = [:]
        for (name, dtype, shape, data) in rawEntries {
            specs[name] = OpGraphTensorSpec(dtype: dtype, shape: shape, nbytes: data.count, offset: blob.count, sha256: LAMQLoaderTestFixtures.sha256(data))
            blob.append(data)
        }
        let anchor = try #require(specs["w.g0.table"])
        specs["w.g1.table"] = OpGraphTensorSpec(dtype: .f32, shape: [4096], nbytes: anchor.nbytes, offset: anchor.offset, sha256: anchor.sha256, aliasOf: "w.g0.table")
        let manifest = OpGraphPackedManifest(blobBytes: blob.count, tensors: specs, matrices: [
            "w": OpGraphMatrixSpec(kind: "grouped", shape: [spec.rows0 + spec.rows1, spec.cols], signs: "w.signs", groups: [
                OpGraphGroupSpec(key: "w.g0", kind: "trellis", bits: 3, rows: spec.rows0, columns: spec.cols),
                OpGraphGroupSpec(key: "w.g1", kind: "trellis", bits: 2, rows: spec.rows1, columns: spec.cols),
            ])
        ])
        try blob.write(to: dir.appending(component: "weights.bin"))
        try JSONEncoder().encode(manifest).write(to: dir.appending(component: "artifact.json"))
        let ref = try LAMQPackReader.loadOpGraphArtifact(directory: dir, verifyChecksums: true)
        return try #require(ref.reconstructedMatrices["w"])
    }
}

@Suite("LAMQ E2E Native Container Loaders")
struct LAMQRuntimeE2EContainerTests {
    @Test("LAMQTurbo4NativeLoader builds executable Qwen35 container from synthetic pack")
    func turbo4LoadContainerRoundtrip() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "lamq-turbo4-e2e-\(UUID().uuidString)")
        let snapshot = root.appending(component: "snapshots").appending(component: "rev1")
        let blobs = root.appending(component: "blobs")
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let dims = LAMQLoaderTestFixtures.TinyQwen35Dims(hidden: 128, inter: 256, vocab: 32, attnHeads: 2, kvHeads: 1, headDim: 64)
        try writeSyntheticTurbo4Bundle(to: snapshot, dims: dims)
        for name in ["weights.safetensors", "embed_tokens.safetensors"] {
            let fileURL = snapshot.appending(component: name)
            let blobURL = blobs.appending(component: UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased())
            try FileManager.default.moveItem(at: fileURL, to: blobURL)
            try FileManager.default.createSymbolicLink(atPath: fileURL.path, withDestinationPath: "../../blobs/\(blobURL.lastPathComponent)")
        }
        let container = try #require(try await LAMQTurbo4NativeLoader.loadContainer(from: snapshot, tokenizerLoader: ByteTokenizerLoader()))
        try await LAMQLoaderTestFixtures.verifyForwardFinite(container, vocab: dims.vocab)
    }

    @Test("LAMQOpGraphNativeLoader builds executable Qwen35 container from synthetic pack")
    func opgraphLoadContainerRoundtrip() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "lamq-opgraph-e2e-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let dims = LAMQLoaderTestFixtures.TinyQwen35Dims(hidden: 256, inter: 256, vocab: 32, attnHeads: 2, kvHeads: 1, headDim: 128)
        try writeSyntheticOpGraphBundle(to: dir, dims: dims)
        let container = try #require(try await LAMQOpGraphNativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader()))
        try await LAMQLoaderTestFixtures.verifyForwardFinite(container, vocab: dims.vocab)
        let compiledFinite = try await container.perform { context in
            let caches = try context.model.newCache(parameters: nil)
            let prefill = context.model(LMInput.Text(tokens: MLXArray([Int32(1), Int32(2)], [1, 2])), cache: caches, state: nil)
            eval(prefill.logits)
            let decode = context.model(LMInput.Text(tokens: MLXArray([Int32(3)], [1, 1])), cache: caches, state: prefill.state)
            eval(decode.logits)
            return MLX.all(MLX.isFinite(decode.logits)).item(Bool.self)
        }
        #expect(compiledFinite)
    }

    private func writeSyntheticTurbo4Bundle(to dir: URL, dims: LAMQLoaderTestFixtures.TinyQwen35Dims) throws {
        try Data(LAMQLoaderTestFixtures.makeTinyQwen35ConfigJSON(dims, tie: true).utf8).write(to: dir.appending(component: "config.json"))
        let manifest: [String: Any] = [
            "format": "turbo4-packed-1", "group_size": 128, "vocab_size": dims.vocab, "hidden_size": dims.hidden, "num_hidden_layers": 1,
            "weights_file": "weights.safetensors", "embed_file": "embed_tokens.safetensors", "layers": [["idx": 0, "is_fa": true]],
        ]
        try JSONSerialization.data(withJSONObject: manifest).write(to: dir.appending(component: "manifest.json"))
        let emb = MLXArray([Float16](repeating: 0.05, count: dims.vocab * dims.hidden), [dims.vocab, dims.hidden]).asType(.bfloat16)
        try MLX.save(arrays: ["embed_tokens": emb], url: dir.appending(component: "embed_tokens.safetensors"))

        func qBytes(_ r: Int, _ c: Int) -> MLXArray { MLXArray([UInt8](repeating: 0x88, count: r * (c / 2)), [r, c / 2]) }
        func scales(_ r: Int, _ c: Int) -> MLXArray { MLXArray([Float16](repeating: 0.02, count: r * (c / 128)), [r, c / 128]) }
        let weights: [String: MLXArray] = [
            "final_norm_w": MLXArray([Float16](repeating: 0, count: dims.hidden), [dims.hidden]),
            "L0.in_norm_w": MLXArray([Float16](repeating: 0, count: dims.hidden), [dims.hidden]),
            "L0.post_norm_w": MLXArray([Float16](repeating: 0, count: dims.hidden), [dims.hidden]),
            "L0.q_norm_w": MLXArray([Float16](repeating: 0, count: dims.headDim), [dims.headDim]),
            "L0.k_norm_w": MLXArray([Float16](repeating: 0, count: dims.headDim), [dims.headDim]),
            "L0.W_qkv.q": qBytes(dims.attnHeads * dims.headDim * 2 + dims.kvHeads * dims.headDim * 2, dims.hidden),
            "L0.W_qkv.s": scales(dims.attnHeads * dims.headDim * 2 + dims.kvHeads * dims.headDim * 2, dims.hidden),
            "L0.W_o.q": qBytes(dims.hidden, dims.attnHeads * dims.headDim),
            "L0.W_o.s": scales(dims.hidden, dims.attnHeads * dims.headDim),
            "L0.W_gate_up.q": qBytes(dims.inter * 2, dims.hidden),
            "L0.W_gate_up.s": scales(dims.inter * 2, dims.hidden),
            "L0.W_down.q": qBytes(dims.hidden, dims.inter),
            "L0.W_down.s": scales(dims.hidden, dims.inter),
            "lm_head.q": qBytes(dims.vocab, dims.hidden),
            "lm_head.s": scales(dims.vocab, dims.hidden),
            "rht.L0.attn_in": MLXArray([Float](repeating: 1, count: dims.hidden), [dims.hidden]),
            "rht.L0.attn_out": MLXArray([Float](repeating: 1, count: dims.attnHeads * dims.headDim), [dims.attnHeads * dims.headDim]),
            "rht.L0.mlp_in": MLXArray([Float](repeating: 1, count: dims.hidden), [dims.hidden]),
            "rht.L0.mlp_down": MLXArray([Float](repeating: 1, count: dims.inter), [dims.inter]),
            "rht.lm_head": MLXArray([Float](repeating: 1, count: dims.hidden), [dims.hidden]),
        ]
        try MLX.save(arrays: weights, url: dir.appending(component: "weights.safetensors"))
    }

    private func writeSyntheticOpGraphBundle(to dir: URL, dims: LAMQLoaderTestFixtures.TinyQwen35Dims) throws {
        try Data(LAMQLoaderTestFixtures.makeTinyQwen35ConfigJSON(dims, tie: false).utf8).write(to: dir.appending(component: "config.json"))
        var builder = LAMQLoaderTestFixtures.OpGraphBundleBuilder()
        let ownerTableName = "lm_head.weight.b0.g0.table"
        builder.rawEntries.append((ownerTableName, .f32, [4096], LAMQLoaderTestFixtures.encodeF32((0 ..< 4096).map { Float(($0 % 17) - 8) * 0.05 })))
        let denseSpecs: [(String, [Int])] = [
            ("model.norm.weight", [dims.hidden]), ("model.layers.0.input_layernorm.weight", [dims.hidden]),
            ("model.layers.0.post_attention_layernorm.weight", [dims.hidden]),
            ("model.layers.0.self_attn.q_norm.weight", [dims.headDim]), ("model.layers.0.self_attn.k_norm.weight", [dims.headDim]),
        ]
        for (name, shape) in denseSpecs { builder.rawEntries.append((name, .f32, shape, LAMQLoaderTestFixtures.encodeF32([Float](repeating: 0, count: shape[0])))) }

        let groupedLayers: [(String, Int, Int)] = [
            ("model.layers.0.self_attn.q_proj.weight", dims.attnHeads * dims.headDim * 2, dims.hidden),
            ("model.layers.0.self_attn.k_proj.weight", dims.kvHeads * dims.headDim, dims.hidden),
            ("model.layers.0.self_attn.v_proj.weight", dims.kvHeads * dims.headDim, dims.hidden),
            ("model.layers.0.self_attn.o_proj.weight", dims.hidden, dims.attnHeads * dims.headDim),
            ("model.layers.0.mlp.gate_proj.weight", dims.inter, dims.hidden),
            ("model.layers.0.mlp.up_proj.weight", dims.inter, dims.hidden),
            ("model.layers.0.mlp.down_proj.weight", dims.hidden, dims.inter),
        ]
        for (idx, item) in groupedLayers.enumerated() {
            try appendTrellisSpec(name: item.0, rows: item.1, cols: item.2, seed: idx + 1, isTable: false, builder: &builder)
        }
        for name in ["model.embed_tokens.weight", "lm_head.weight"] {
            try appendTrellisSpec(name: name, rows: dims.vocab, cols: dims.hidden, seed: name.count, isTable: true, builder: &builder)
        }
        try writeOpGraphFiles(to: dir, builder: builder, ownerTableName: ownerTableName, dense: denseSpecs.map(\.0))
    }

    private func appendTrellisSpec(
        name: String, rows: Int, cols: Int, seed: Int, isTable: Bool,
        builder: inout LAMQLoaderTestFixtures.OpGraphBundleBuilder
    ) throws {
        let prefix = isTable ? "\(name).b0" : name
        let states = LAMQLoaderTestFixtures.makeTrellisStates(rows: rows, cols: cols, bits: 2, seed: seed)
        let packed = try LAMQBitStreamCodec.packTrellisStates(states, rows: rows, columns: cols, bits: 2)
        if isTable { builder.rawEntries.append(("\(prefix).rows", .u32, [rows], LAMQLoaderTestFixtures.encodeU32(Array(0 ..< UInt32(rows))))) }
        builder.rawEntries.append(("\(prefix).signs", .i8, [cols], Data([UInt8](repeating: 1, count: cols))))
        builder.rawEntries.append(("\(prefix).g0.codes", .u32, [rows, packed.wordsPerRow], LAMQLoaderTestFixtures.encodeU32(packed.words)))
        builder.rawEntries.append(("\(prefix).g0.scales", .f32, [rows], LAMQLoaderTestFixtures.encodeF32([Float](repeating: 0.1, count: rows))))
        if name != "lm_head.weight" { builder.aliases.append("\(prefix).g0.table") }
        let grp = OpGraphGroupSpec(key: "\(prefix).g0", kind: "trellis", bits: 2, rows: rows, columns: cols)
        builder.matrices[name] = isTable
            ? OpGraphMatrixSpec(kind: "table", shape: [rows, cols], buckets: [OpGraphMatrixBucket(rows: "\(prefix).rows", matrix: OpGraphGroupedMatrixSpec(shape: [rows, cols], signs: "\(prefix).signs", groups: [grp]))])
            : OpGraphMatrixSpec(kind: "grouped", shape: [rows, cols], signs: "\(prefix).signs", groups: [grp])
    }

    private func writeOpGraphFiles(
        to dir: URL, builder: LAMQLoaderTestFixtures.OpGraphBundleBuilder, ownerTableName: String, dense: [String]
    ) throws {
        var blob = Data()
        var specs: [String: OpGraphTensorSpec] = [:]
        for (name, dtype, shape, data) in builder.rawEntries.sorted(by: { $0.0 < $1.0 }) {
            specs[name] = OpGraphTensorSpec(dtype: dtype, shape: shape, nbytes: data.count, offset: blob.count, sha256: LAMQLoaderTestFixtures.sha256(data))
            blob.append(data)
        }
        let shared = try #require(specs[ownerTableName])
        for alias in builder.aliases {
            specs[alias] = OpGraphTensorSpec(dtype: .f32, shape: [4096], nbytes: shared.nbytes, offset: shared.offset, sha256: shared.sha256, aliasOf: ownerTableName)
        }
        let manifest = OpGraphPackedManifest(blobBytes: blob.count, tensors: specs, matrices: builder.matrices, dense: dense)
        try blob.write(to: dir.appending(component: "weights.bin"))
        try JSONEncoder().encode(manifest).write(to: dir.appending(component: "artifact.json"))
    }
}

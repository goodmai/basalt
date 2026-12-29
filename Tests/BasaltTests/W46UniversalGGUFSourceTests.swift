@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("W46UniversalGGUFSourceTests", .serialized)
struct W46UniversalGGUFSourceTests {
    @Test("UniversalSourceReader detects direct GGUF files and GGUF-only directories without misclassifying safetensors sidecars")
    func detectsDirectFileAndGGUFDirectory() throws {
        let root = try W46GGUFFixture.makeTempDir("detect")
        defer { try? FileManager.default.removeItem(at: root) }
        let fixture = try W46GGUFFixture.makeMinimalGGUFData()
        let directFile = root.appending(component: "standalone.gguf")
        try fixture.data.write(to: directFile)

        let directDetected = try UniversalSourceReader.detect(at: directFile)
        #expect(directDetected.format == "gguf")
        #expect(directDetected.requiresCanonicalDecode)
        #expect(directDetected.totalBytes == Int64(fixture.data.count))
        #expect(directDetected.effectiveBPW > 8.0 && directDetected.effectiveBPW < 16.0)

        let ggufDir = root.appending(component: "gguf-dir")
        try W46GGUFFixture.writeGGUFDirectory(at: ggufDir, ggufData: fixture.data, withConfigAndTokenizer: true)
        let dirDetected = try UniversalSourceReader.detect(at: ggufDir)
        #expect(dirDetected.format == "gguf")
        #expect(dirDetected.requiresCanonicalDecode)
        #expect(dirDetected.totalBytes == Int64(fixture.data.count))

        let bareDir = root.appending(component: "bare-gguf-dir")
        try FileManager.default.createDirectory(at: bareDir, withIntermediateDirectories: true)
        try fixture.data.write(to: bareDir.appending(component: "tiny-q8.gguf"))
        let bareDetected = try UniversalSourceReader.detect(at: bareDir)
        #expect(bareDetected.format == "gguf")
        #expect(bareDetected.requiresCanonicalDecode)

        let safetensorsWithSidecar = root.appending(component: "mlx-with-sidecar")
        try FileManager.default.createDirectory(at: safetensorsWithSidecar, withIntermediateDirectories: true)
        try W46GGUFFixture.writeCompanionConfig(to: safetensorsWithSidecar)
        try save(
            arrays: ["model.norm.weight": MLXArray([Float](repeating: 1.0, count: 64), [64]).asType(.bfloat16)],
            url: safetensorsWithSidecar.appending(component: "model.safetensors")
        )
        try fixture.data.write(to: safetensorsWithSidecar.appending(component: "dflash.gguf"))
        let mlxDetected = try UniversalSourceReader.detect(at: safetensorsWithSidecar)
        #expect(mlxDetected.format == "dense:bf16")
    }

    @Test("UniversalSourceReader round-trips Q8_0, F16, and F32 GGUF tensors into mapped float arrays within tolerance")
    func roundTripsQ8AndF16TensorsWithinTolerance() async throws {
        let root = try W46GGUFFixture.makeTempDir("roundtrip")
        defer { try? FileManager.default.removeItem(at: root) }
        let fixture = try W46GGUFFixture.makeMinimalGGUFData()
        let ggufDir = root.appending(component: "src-gguf")
        try W46GGUFFixture.writeGGUFDirectory(at: ggufDir, ggufData: fixture.data, withConfigAndTokenizer: false)

        let tensors = try UniversalSourceReader.readGGUFTensors(from: ggufDir, dtype: .float32)
        #expect(tensors.count == 12)
        let norm = try #require(tensors["model.norm.weight"])
        #expect(norm.shape == [64])
        #expect(W46GGUFFixture.maxAbsDiff(norm.asArray(Float.self), fixture.normValues) < 1e-6)

        let emb = try #require(tensors["model.embed_tokens.weight"])
        #expect(emb.shape == [16, 64])
        #expect(W46GGUFFixture.maxAbsDiff(emb.asArray(Float.self), fixture.embedValues) < 2e-3)

        let qProj = try #require(tensors["model.layers.0.self_attn.q_proj.weight"])
        #expect(qProj.shape == [64, 64])
        #expect(W46GGUFFixture.maxAbsDiff(qProj.asArray(Float.self), fixture.qProjValues) < 2e-2)

        let canonicalOut = root.appending(component: "canonical-f32")
        let summary = try await UniversalSourceReader.exportCanonicalDense(from: ggufDir, to: canonicalOut, dtype: .float32)
        #expect(summary.outputTensors == 12 && summary.shards == 1)
        let config = try W46GGUFFixture.readJSON(at: canonicalOut.appending(component: "config.json"))
        #expect(config["torch_dtype"] as? String == "float32")
        let loaded = try loadArrays(url: canonicalOut.appending(component: "model.safetensors"))
        let exportedQ = try #require(loaded["model.layers.0.self_attn.q_proj.weight"])
        #expect(exportedQ.shape == [64, 64] && exportedQ.dtype == .float32)
        #expect(W46GGUFFixture.maxAbsDiff(exportedQ.asArray(Float.self), fixture.qProjValues) < 2e-2)
    }

    @Test("UniversalModelConverter converts GGUF directory and standalone GGUF file end-to-end to affine:4:64 and dense:bf16")
    func convertsGGUFEndToEndToAffine4AndDenseBF16() async throws {
        let root = try W46GGUFFixture.makeTempDir("e2e")
        defer { try? FileManager.default.removeItem(at: root) }
        let fixture = try W46GGUFFixture.makeMinimalGGUFData()
        let ggufDir = root.appending(component: "dir-with-gguf")
        try W46GGUFFixture.writeGGUFDirectory(at: ggufDir, ggufData: fixture.data, withConfigAndTokenizer: true)

        let plan = try await UniversalModelConverter().plan(
            source: ggufDir.path, target: .affine(bits: 4, groupSize: 64), budgetGB: nil, pvTune: false
        )
        #expect(plan.sourceFormat == "gguf")

        let affineOut = root.appending(component: "out-affine-dir")
        let affineReq = ModelConversionRequest(
            source: ggufDir.path, outputId: "local/gguf-to-affine", target: .affine(bits: 4, groupSize: 64), recipe: "rtn"
        )
        let affineRes = try await UniversalModelConverter.convertToDirectory(
            request: affineReq, sourceURL: ggufDir, outputURL: affineOut
        ) { _ in }
        #expect(affineRes.shards == 1 && affineRes.bytesAfter > 0)
        #expect(try UniversalSourceReader.detect(at: affineOut).format == "affine:4:64")
        #expect(FileManager.default.fileExists(atPath: affineOut.appending(component: "tokenizer.json").path))
        let affineArrays = try loadArrays(url: affineOut.appending(component: "model.safetensors"))
        #expect(affineArrays["model.layers.0.self_attn.q_proj.weight"] != nil)
        #expect(affineArrays["model.layers.0.self_attn.q_proj.scales"] != nil)
        #expect(affineArrays["model.layers.0.self_attn.q_proj.biases"] != nil)
        let affineCfg = try W46GGUFFixture.readJSON(at: affineOut.appending(component: "config.json"))
        let quant = try #require(affineCfg["quantization"] as? [String: Any])
        #expect(quant["bits"] as? Int == 4 && quant["group_size"] as? Int == 64 && quant["mode"] as? String == "affine")

        let denseOut = root.appending(component: "out-dense-dir")
        try FileManager.default.createDirectory(at: denseOut, withIntermediateDirectories: false)
        let denseReq = ModelConversionRequest(source: ggufDir.path, outputId: "local/gguf-to-dense", target: .denseBF16, recipe: "rtn")
        let denseRes = try await UniversalModelConverter.convertToDirectory(
            request: denseReq, sourceURL: ggufDir, outputURL: denseOut
        ) { _ in }
        #expect(denseRes.shards == 1 && denseRes.bytesAfter > 0)
        #expect(try UniversalSourceReader.detect(at: denseOut).format == "dense:bf16")
        let denseCfg = try W46GGUFFixture.readJSON(at: denseOut.appending(component: "config.json"))
        #expect(denseCfg["quantization"] == nil && denseCfg["torch_dtype"] as? String == "bfloat16")
    }

    @Test("UniversalModelConverter synthesizes config.json from GGUF KV metadata when converting a standalone .gguf file")
    func convertsStandaloneGGUFWithoutCompanionConfig() async throws {
        let root = try W46GGUFFixture.makeTempDir("standalone")
        defer { try? FileManager.default.removeItem(at: root) }
        let fixture = try W46GGUFFixture.makeMinimalGGUFData()
        let isolatedDir = root.appending(component: "isolated")
        try FileManager.default.createDirectory(at: isolatedDir, withIntermediateDirectories: true)
        let ggufURL = isolatedDir.appending(component: "model.gguf")
        try fixture.data.write(to: ggufURL)

        let synthesized = try GGUFDenseExporter.prepare(from: ggufURL, dtype: .float32)
        #expect(synthesized.config["torch_dtype"] as? String == "float32")
        let outDir = root.appending(component: "out-standalone-affine")
        let req = ModelConversionRequest(
            source: ggufURL.path, outputId: "local/standalone-affine", target: .affine(bits: 4, groupSize: 64), recipe: "rtn"
        )
        let result = try await UniversalModelConverter.convertToDirectory(
            request: req, sourceURL: ggufURL, outputURL: outDir
        ) { _ in }
        #expect(result.shards == 1 && result.bytesAfter > 0)
        #expect(try UniversalSourceReader.detect(at: outDir).format == "affine:4:64")

        let cfg = try W46GGUFFixture.readJSON(at: outDir.appending(component: "config.json"))
        #expect(cfg["model_type"] as? String == "qwen2")
        #expect(cfg["hidden_size"] as? Int == 64)
        #expect(cfg["num_hidden_layers"] as? Int == 1)
        #expect(cfg["intermediate_size"] as? Int == 64)
        #expect(cfg["num_attention_heads"] as? Int == 2)
        #expect(cfg["num_key_value_heads"] as? Int == 2)
        #expect(cfg["vocab_size"] as? Int == 16)
        #expect(cfg["tie_word_embeddings"] as? Bool == false)

        let mxfp4Out = root.appending(component: "out-standalone-mxfp4")
        let mxfp4Req = ModelConversionRequest(source: ggufURL.path, outputId: "local/standalone-mxfp4", target: .mxfp4, recipe: "rtn")
        let mxfp4Res = try await UniversalModelConverter.convertToDirectory(
            request: mxfp4Req, sourceURL: ggufURL, outputURL: mxfp4Out
        ) { _ in }
        #expect(mxfp4Res.shards == 1 && mxfp4Res.bytesAfter > 0)
        #expect(try UniversalSourceReader.detect(at: mxfp4Out).format == "mxfp4")
    }

    @Test("UniversalSourceReader fails closed on empty, corrupt, zero-tensor, truncated, ambiguous, and symlink-escaping GGUF inputs")
    func failsClosedOnCorruptTruncatedAndEscapingGGUF() async throws {
        let root = try W46GGUFFixture.makeTempDir("fail-closed")
        defer { try? FileManager.default.removeItem(at: root) }
        let fixture = try W46GGUFFixture.makeMinimalGGUFData()

        let emptyFile = root.appending(component: "empty.gguf")
        try Data().write(to: emptyFile)
        #expect(throws: BasaltError.self) { _ = try UniversalSourceReader.detect(at: emptyFile) }

        let corruptFile = root.appending(component: "corrupt.gguf")
        try Data("NOT_A_GGUF_HEADER_AT_ALL_0123456789".utf8).write(to: corruptFile)
        #expect(throws: BasaltError.self) { _ = try UniversalSourceReader.detect(at: corruptFile) }

        let zeroTensorData = try GGUFWriterCore.encode(metadata: [("general.architecture", .string("qwen2"))], tensors: [])
        let zeroTensorFile = root.appending(component: "zero.gguf")
        try zeroTensorData.write(to: zeroTensorFile)
        #expect(throws: BasaltError.self) { _ = try UniversalSourceReader.detect(at: zeroTensorFile) }

        let truncatedDir = root.appending(component: "truncated-dir")
        try FileManager.default.createDirectory(at: truncatedDir, withIntermediateDirectories: true)
        try fixture.data.dropLast(10).write(to: truncatedDir.appending(component: "model.gguf"))
        #expect(throws: BasaltError.self) { _ = try UniversalSourceReader.detect(at: truncatedDir) }
        #expect(throws: BasaltError.self) { _ = try UniversalSourceReader.readGGUFTensors(from: truncatedDir) }
        await #expect(throws: BasaltError.self) {
            let req = ModelConversionRequest(source: truncatedDir.path, outputId: "local/bad", target: .denseBF16)
            _ = try await UniversalModelConverter.convertToDirectory(
                request: req, sourceURL: truncatedDir, outputURL: root.appending(component: "truncated-out")
            ) { _ in }
        }

        try await assertSymlinkAndAmbiguityRejections(root: root, validData: fixture.data)
    }
}

extension W46UniversalGGUFSourceTests {
    private func assertSymlinkAndAmbiguityRejections(root: URL, validData: Data) async throws {
        let outsideFile = root.appending(component: "outside.gguf")
        try validData.write(to: outsideFile)
        let escapingDir = root.appending(component: "escaping-gguf-dir")
        try FileManager.default.createDirectory(at: escapingDir, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(
            at: escapingDir.appending(component: "model.gguf"), withDestinationURL: outsideFile
        )
        #expect(throws: BasaltError.self) { _ = try UniversalSourceReader.detect(at: escapingDir) }

        let outsideTok = root.appending(component: "outside-tok.json")
        try Data("{}".utf8).write(to: outsideTok)
        let sidecarEscapeDir = root.appending(component: "escaping-sidecar-dir")
        try FileManager.default.createDirectory(at: sidecarEscapeDir, withIntermediateDirectories: true)
        try validData.write(to: sidecarEscapeDir.appending(component: "model.gguf"))
        try FileManager.default.createSymbolicLink(
            at: sidecarEscapeDir.appending(component: "tokenizer.json"), withDestinationURL: outsideTok
        )
        let escapeOut = root.appending(component: "escape-out")
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalSourceReader.exportCanonicalDense(
                from: sidecarEscapeDir, to: escapeOut, dtype: .bfloat16
            )
        }
        #expect(!FileManager.default.fileExists(atPath: escapeOut.path))

        let ambiguousDir = root.appending(component: "ambiguous-dir")
        try FileManager.default.createDirectory(at: ambiguousDir, withIntermediateDirectories: true)
        try validData.write(to: ambiguousDir.appending(component: "alpha.gguf"))
        try validData.write(to: ambiguousDir.appending(component: "beta.gguf"))
        #expect(throws: BasaltError.self) { _ = try UniversalSourceReader.detect(at: ambiguousDir) }
    }
}

extension W46UniversalGGUFSourceTests {
    @Test("GGUF layer inference rejects unrepresentable block counts before decoding")
    func rejectsOverflowingBlockCount() throws {
        let root = try W46GGUFFixture.makeTempDir("block-count")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(component: "model.gguf")
        for index in ["-1", String(Int.max), String(UInt64.max)] {
            let tensor = GGUFWriterTensor(
                name: "blk.\(index).attn_norm.weight", type: .f32, dims: [1], payload: Data(count: 4)
            )
            try GGUFWriterCore.encode(metadata: [], tensors: [tensor]).write(to: source)
            let error = try #require(throws: BasaltError.self) {
                _ = try UniversalSourceReader.detect(at: source)
            }
            guard case .weightsCorrupted(_, let reason) = error else {
                Issue.record("Expected a corrupt GGUF block index, received \(error)")
                continue
            }
            #expect(reason.contains("invalid GGUF block index"))
        }
    }

    @Test("Dense GGUF conversion refuses populated and symlink destinations without touching existing files")
    func preservesExistingDestination() async throws {
        let root = try W46GGUFFixture.makeTempDir("overwrite")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(component: "source")
        let fixture = try W46GGUFFixture.makeMinimalGGUFData()
        try W46GGUFFixture.writeGGUFDirectory(at: source, ggufData: fixture.data, withConfigAndTokenizer: true)
        let out = root.appending(component: "destination")
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: false)
        let link = root.appending(component: "alias")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: out)
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalSourceReader.exportCanonicalDense(from: source, to: link)
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: out.path).isEmpty)
        let sentinel = out.appending(component: "config.json")
        let original = Data("existing".utf8)
        try original.write(to: sentinel)
        let request = ModelConversionRequest(source: source.path, outputId: "local/test", target: .denseBF16, recipe: "rtn")
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(
                request: request, sourceURL: source, outputURL: out
            ) { _ in }
        }
        #expect(try Data(contentsOf: sentinel) == original)
        #expect(try FileManager.default.contentsOfDirectory(atPath: out.path) == ["config.json"])
    }

    @Test("A destination created by another writer during GGUF conversion survives outer error cleanup")
    func preservesConcurrentDestination() async throws {
        let root = try W46GGUFFixture.makeTempDir("concurrent")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(component: "source")
        let fixture = try W46GGUFFixture.makeMinimalGGUFData()
        try W46GGUFFixture.writeGGUFDirectory(at: source, ggufData: fixture.data, withConfigAndTokenizer: true)
        let out = root.appending(component: "new")
        let marker = out.appending(component: "config.json")
        let original = Data("concurrent".utf8)
        let request = ModelConversionRequest(source: source.path, outputId: "local/test", target: .denseBF16, recipe: "rtn")
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalModelConverter.convertToDirectory(
                request: request, sourceURL: source, outputURL: out
            ) { progress in
                guard progress.phase == "decoding" else { return }
                try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: false)
                try? original.write(to: marker, options: .withoutOverwriting)
            }
        }
        #expect(try Data(contentsOf: marker) == original)
    }

    @Test("A rejected GGUF sidecar leaves an existing empty destination and its siblings intact")
    func rollsBackPartialSidecars() async throws {
        let root = try W46GGUFFixture.makeTempDir("rollback")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(component: "source")
        let fixture = try W46GGUFFixture.makeMinimalGGUFData()
        try W46GGUFFixture.writeGGUFDirectory(at: source, ggufData: fixture.data, withConfigAndTokenizer: false)
        let outside = root.appending(component: "outside.json")
        try Data("{}".utf8).write(to: outside)
        try Data("{}".utf8).write(to: source.appending(component: "a.json"))
        try FileManager.default.createSymbolicLink(at: source.appending(component: "tokenizer.json"), withDestinationURL: outside)
        let out = root.appending(component: "out")
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: false)
        let siblings = try FileManager.default.contentsOfDirectory(atPath: root.path).sorted()
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalSourceReader.exportCanonicalDense(from: source, to: out)
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: out.path).isEmpty)
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path).sorted() == siblings)
    }
}

private enum W46GGUFFixture {
    struct FixturePayload {
        let data: Data
        let normValues: [Float]
        let embedValues: [Float]
        let qProjValues: [Float]
    }

    static func makeTempDir(_ label: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "w46-gguf-\(label)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func makeMinimalGGUFData() throws -> FixturePayload {
        let normValues = (0 ..< 64).map { Float(0.75) + Float($0) * 0.005 }
        let embedValues = makeFloats(count: 16 * 64, seed: 0.15)
        let qProjValues = makeFloats(count: 64 * 64, seed: 0.4)
        let metadata: [(key: String, value: GGUFValue)] = [
            ("general.architecture", .string("qwen2")),
            ("general.name", .string("tiny-w46")),
            ("qwen2.context_length", .uint(512)),
            ("qwen2.embedding_length", .uint(64)),
            ("qwen2.block_count", .uint(1)),
            ("qwen2.feed_forward_length", .uint(64)),
            ("qwen2.attention.head_count", .uint(2)),
            ("qwen2.attention.head_count_kv", .uint(2)),
            ("qwen2.attention.key_length", .uint(32)),
            ("qwen2.attention.layer_norm_rms_epsilon", .float(1e-6)),
            ("qwen2.rope.freq_base", .float(10000.0)),
            ("tokenizer.ggml.eos_token_id", .uint(4)),
        ]
        let tensors: [GGUFWriterTensor] = [
            GGUFWriterTensor(name: "token_embd.weight", type: .f16, dims: [64, 16], payload: encodeF16LE(embedValues)),
            GGUFWriterTensor(name: "output_norm.weight", type: .f32, dims: [64], payload: encodeF32LE(normValues)),
            GGUFWriterTensor(name: "output.weight", type: .f16, dims: [64, 16], payload: encodeF16LE(makeFloats(count: 16 * 64, seed: 0.25))),
            GGUFWriterTensor(name: "blk.0.attn_norm.weight", type: .f32, dims: [64], payload: encodeF32LE(normValues)),
            GGUFWriterTensor(name: "blk.0.ffn_norm.weight", type: .f32, dims: [64], payload: encodeF32LE(normValues)),
            GGUFWriterTensor(name: "blk.0.attn_q.weight", type: .q8_0, dims: [64, 64], payload: try GGUFKQuantEncoderCore.encodeQ8_0(qProjValues)),
            GGUFWriterTensor(name: "blk.0.attn_k.weight", type: .q8_0, dims: [64, 64], payload: try GGUFKQuantEncoderCore.encodeQ8_0(makeFloats(count: 64 * 64, seed: 0.7))),
            GGUFWriterTensor(name: "blk.0.attn_v.weight", type: .q8_0, dims: [64, 64], payload: try GGUFKQuantEncoderCore.encodeQ8_0(makeFloats(count: 64 * 64, seed: 1.0))),
            GGUFWriterTensor(name: "blk.0.attn_output.weight", type: .q8_0, dims: [64, 64], payload: try GGUFKQuantEncoderCore.encodeQ8_0(makeFloats(count: 64 * 64, seed: 1.3))),
            GGUFWriterTensor(name: "blk.0.ffn_gate.weight", type: .q8_0, dims: [64, 64], payload: try GGUFKQuantEncoderCore.encodeQ8_0(makeFloats(count: 64 * 64, seed: 1.6))),
            GGUFWriterTensor(name: "blk.0.ffn_up.weight", type: .q8_0, dims: [64, 64], payload: try GGUFKQuantEncoderCore.encodeQ8_0(makeFloats(count: 64 * 64, seed: 1.9))),
            GGUFWriterTensor(name: "blk.0.ffn_down.weight", type: .q8_0, dims: [64, 64], payload: try GGUFKQuantEncoderCore.encodeQ8_0(makeFloats(count: 64 * 64, seed: 2.2))),
        ]
        let data = try GGUFWriterCore.encode(metadata: metadata, tensors: tensors)
        return FixturePayload(data: data, normValues: normValues, embedValues: embedValues, qProjValues: qProjValues)
    }

    static func writeGGUFDirectory(at dir: URL, ggufData: Data, withConfigAndTokenizer: Bool) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try ggufData.write(to: dir.appending(component: "model.gguf"))
        if withConfigAndTokenizer {
            try writeCompanionConfig(to: dir)
            let tok: [String: Any] = [
                "model": ["type": "BPE", "vocab": ["<unk>": 0, "a": 1, "b": 2, "c": 3], "merges": ["a b"]],
            ]
            try JSONSerialization.data(withJSONObject: tok).write(to: dir.appending(component: "tokenizer.json"))
        }
    }

    static func writeCompanionConfig(to dir: URL) throws {
        let cfg: [String: Any] = [
            "model_type": "qwen2",
            "torch_dtype": "bfloat16",
            "max_position_embeddings": 512,
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": false,
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
    }

    static func readJSON(at url: URL) throws -> [String: Any] {
        let data = try Data(contentsOf: url)
        return try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    static func makeFloats(count: Int, seed: Float) -> [Float] {
        (0 ..< count).map { idx in
            let x = Float(idx) * 0.043 + seed
            return sin(x) * 0.65 + cos(x * 0.19) * 0.25
        }
    }

    static func encodeF32LE(_ values: [Float]) -> Data {
        var bytes = [UInt8](repeating: 0, count: values.count * 4)
        for (i, v) in values.enumerated() {
            let le = v.bitPattern.littleEndian
            let off = i * 4
            bytes[off] = UInt8(truncatingIfNeeded: le)
            bytes[off + 1] = UInt8(truncatingIfNeeded: le >> 8)
            bytes[off + 2] = UInt8(truncatingIfNeeded: le >> 16)
            bytes[off + 3] = UInt8(truncatingIfNeeded: le >> 24)
        }
        return Data(bytes)
    }

    static func encodeF16LE(_ values: [Float]) -> Data {
        var bytes = [UInt8](repeating: 0, count: values.count * 2)
        for (i, v) in values.enumerated() {
            let le = Float16(v).bitPattern.littleEndian
            let off = i * 2
            bytes[off] = UInt8(truncatingIfNeeded: le)
            bytes[off + 1] = UInt8(truncatingIfNeeded: le >> 8)
        }
        return Data(bytes)
    }

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        var best: Float = 0
        for (a, b) in zip(lhs, rhs) {
            best = max(best, abs(a - b))
        }
        return best
    }
}

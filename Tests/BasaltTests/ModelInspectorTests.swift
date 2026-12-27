import Testing
import Foundation
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltCloud
@testable import BasaltServer
@testable import BasaltUI
@testable import BasaltCLI

@Suite("ModelInspector integrity and bit width")
struct ModelInspectorTests {

    struct T {
        let name: String
        let dtype: String
        let shape: [Int]
    }

    /// Writes a well-formed safetensors file: each tensor gets 8 data bytes, offsets consecutive.
    /// `truncateBy` drops bytes off the end; `headerLenOverride` lies about the header length.
    @discardableResult
    private func writeShard(_ url: URL, _ tensors: [T], truncateBy: Int = 0, headerLenOverride: UInt64? = nil) throws -> URL {
        let entries = tensors.enumerated().map { i, t in
            "\"\(t.name)\": {\"dtype\": \"\(t.dtype)\", \"shape\": \(t.shape), \"data_offsets\": [\(i * 8), \((i + 1) * 8)]}"
        }.joined(separator: ", ")
        let header = Data("{\(entries)}".utf8)
        let len = (headerLenOverride ?? UInt64(header.count)).littleEndian
        let lenBytes: [UInt8] = (0..<8).map { UInt8((len >> ($0 * 8)) & 0xff) }
        var data = Data(lenBytes)
        data.append(header)
        data.append(Data(repeating: 0, count: tensors.count * 8 - truncateBy))
        try data.write(to: url)
        return url
    }

    /// A model directory with a minimal valid config.json (serve refuses a dir without one).
    private func modelDir(_ name: String = "model", withConfig: Bool = true) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString).appendingPathComponent(name)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        if withConfig { try config(dir, "{}") }
        return dir
    }

    private func cleanup(_ dir: URL) { try? FileManager.default.removeItem(at: dir.deletingLastPathComponent()) }

    private func config(_ dir: URL, _ json: String) throws {
        try Data(json.utf8).write(to: dir.appendingPathComponent("config.json"))
    }

    /// An MLX quantized linear layer: in=4096, group_size=64 → 64 groups; packed width = 4096·bits/32.
    private func quantLayer(_ name: String, bits: Int) -> [T] {
        [T(name: "\(name).weight", dtype: "U32", shape: [8, 4096 * bits / 32]),
         T(name: "\(name).scales", dtype: "BF16", shape: [8, 64]),
         T(name: "\(name).biases", dtype: "BF16", shape: [8, 64])]
    }

    @Test("A complete shard is intact")
    func completeShard() async throws {
        let dir = try modelDir()
        defer { cleanup(dir) }
        try writeShard(dir.appendingPathComponent("model.safetensors"), [T(name: "w", dtype: "F16", shape: [2, 2])])
        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(report.intact)
        #expect(report.errors.isEmpty)
    }

    @Test("TFQ6 inspection counts packed shards with residuals and rejects truncated or malformed headers")
    func packedTFQShards() async throws {
        let dir = try modelDir()
        defer { cleanup(dir) }
        let residual = try writeShard(dir.appendingPathComponent("model.safetensors"), [T(name: "w", dtype: "F16", shape: [2, 2])])
        let tensor = TFQ6ShardTensorInput(
            name: "e000.gate", geometry: .init(rows: 128, cols: 128),
            encoding: (rateX2: 2, a8Hadamard: false, snrDB: 10),
            payload: .init(scales: [0x3C00], words: [UInt32](repeating: 0, count: 512)))
        let expert = dir.appending(component: "moe_L01.tffp6")
        var data = try TFQ6ParsedShard.encodeShard(tensors: [tensor])
        try data.write(to: expert)
        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(report.intact)
        #expect(report.shardFiles.map(\.name) == ["model.safetensors", "moe_L01.tffp6"])
        let total = try Data(contentsOf: residual).count + data.count
        #expect(report.totalSizeBytes == Int64(total))
        try data.prefix(TFQ6Constants.headerBytes).write(to: expert)
        let truncated = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(truncated.shardFiles.first { $0.name == "moe_L01.tffp6" }?.valid == false)
        data[0] ^= 1
        try data.write(to: expert)
        let corrupted = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(!corrupted.intact)
    }

    @Test("Complete shards without a parseable config.json are not intact (serve could not load them)")
    func missingConfig() async throws {
        let dir = try modelDir(withConfig: false)
        defer { cleanup(dir) }
        try writeShard(dir.appendingPathComponent("model.safetensors"), [T(name: "w", dtype: "F16", shape: [2, 2])])
        #expect(await ModelInspector().inspect(modelIdOrPath: dir.path).intact == false)
        try Data("{\"model_type\":".utf8).write(to: dir.appendingPathComponent("config.json"))
        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(!report.intact)
        #expect(report.errors.contains { $0.contains("config.json") })
    }

    @Test("A truncated download keeps a valid header but is reported broken")
    func truncatedShard() async throws {
        let dir = try modelDir()
        defer { cleanup(dir) }
        try writeShard(dir.appendingPathComponent("model.safetensors"),
                       [T(name: "a", dtype: "F16", shape: [2, 2]), T(name: "b", dtype: "F16", shape: [2, 2])],
                       truncateBy: 5)
        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(!report.intact)
        #expect(report.shardFiles.first?.valid == false)
        #expect(report.errors.contains { $0.contains("Truncated") })
    }

    @Test("Bit width is measured from packed weights, for 4-bit and 8-bit alike")
    func measuredBits() async throws {
        for bits in [4, 8] {
            let dir = try modelDir("plain-name")
            defer { cleanup(dir) }
            try writeShard(dir.appendingPathComponent("model.safetensors"),
                           quantLayer("model.layers.0.mlp", bits: bits) + quantLayer("model.layers.1.mlp", bits: bits))
            let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
            #expect(report.detectedBitWidth == bits, "\(bits)-bit weights")
            #expect(report.intact)
        }
    }

    @Test("Mixed per-layer widths (DQ) are reported as mixed")
    func mixedBits() async throws {
        let dir = try modelDir()
        defer { cleanup(dir) }
        try writeShard(dir.appendingPathComponent("model.safetensors"),
                       quantLayer("l0", bits: 3) + quantLayer("l1", bits: 3) + quantLayer("l2", bits: 6))
        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(report.detectedBitWidth == 3)
        #expect(report.bitWidthDescription.contains("mixed 3/6-bit"))
    }

    @Test("A config.json bit claim that the weights contradict is an error")
    func configContradictsWeights() async throws {
        let dir = try modelDir()
        defer { cleanup(dir) }
        try config(dir, #"{"quantization": {"bits": 4, "group_size": 64}}"#)
        try writeShard(dir.appendingPathComponent("model.safetensors"), quantLayer("l0", bits: 8))
        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(report.detectedBitWidth == 8)
        #expect(!report.intact)
        #expect(report.errors.contains { $0.contains("claims 4-bit") })
    }

    @Test("Tensor dtypes beat a misleading repo name: F16 weights in a '4bit' dir are 16-bit")
    func dtypeBeatsName() async throws {
        let dir = try modelDir("Fake-Model-4bit")
        defer { cleanup(dir) }
        try writeShard(dir.appendingPathComponent("model.safetensors"), [T(name: "w", dtype: "F16", shape: [2, 2])])
        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(report.detectedBitWidth == 16)
    }

    @Test("A header length over the 100 MB format limit is rejected even when the file is larger")
    func oversizedHeaderIsInvalid() async throws {
        let dir = try modelDir()
        defer { cleanup(dir) }
        let url = try writeShard(dir.appendingPathComponent("model.safetensors"),
                                 [T(name: "w", dtype: "F16", shape: [2])], headerLenOverride: 120_000_000)
        // Sparse-extend past the claimed header so only the 100 MB cap can reject it.
        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: 150_000_000)
        try handle.close()
        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(!report.intact)
        #expect(report.shardFiles.first?.valid == false)
    }

    @Test("A shard named in the index but absent, and a dangling blob link, are both errors")
    func missingShards() async throws {
        let dir = try modelDir()
        defer { cleanup(dir) }
        try writeShard(dir.appendingPathComponent("model-00001-of-00002.safetensors"), [T(name: "a", dtype: "F16", shape: [2])])
        try Data(#"{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}"#.utf8)
            .write(to: dir.appendingPathComponent("model.safetensors.index.json"))
        try FileManager.default.createSymbolicLink(at: dir.appendingPathComponent("extra.safetensors"),
                                                   withDestinationURL: dir.appendingPathComponent("blobs/missing"))
        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(!report.intact)
        #expect(report.errors.contains { $0.contains("Missing shard referenced in index: model-00002-of-00002.safetensors") })
        #expect(report.errors.contains { $0.contains("missing blob: extra.safetensors") })
    }

    @Test("training_args.bin is not counted as a weight shard")
    func trainingArgsIgnored() async throws {
        let dir = try modelDir()
        defer { cleanup(dir) }
        try writeShard(dir.appendingPathComponent("model.safetensors"), [T(name: "w", dtype: "F16", shape: [2])])
        try Data([1, 2, 3]).write(to: dir.appendingPathComponent("training_args.bin"))
        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(report.totalShards == 1)
    }
}

extension ModelInspectorTests {
    @Test("Multi-component Diffusers HF Hub snapshot without top-level config.json resolves in cache and inspects intact")
    func multiComponentDiffusersHubSnapshot() async throws {
        let hubRoot = FileManager.default.temporaryDirectory.appendingPathComponent("inspector-hub-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: hubRoot) }
        let repoRoot = hubRoot.appendingPathComponent("models--org--diffusers-sr")
        let refs = repoRoot.appendingPathComponent("refs")
        let blobs = repoRoot.appendingPathComponent("blobs")
        let snap = repoRoot.appendingPathComponent("snapshots/rev1")
        let tfDir = snap.appendingPathComponent("transformer")
        let vaeDir = snap.appendingPathComponent("vae")
        try FileManager.default.createDirectory(at: refs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: tfDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: vaeDir, withIntermediateDirectories: true)
        try Data("rev1\n".utf8).write(to: refs.appendingPathComponent("main"))

        try Data(#"{"_class_name":"KandinskyImageSRPipeline","transformer":["diffusers","T"],"vae":["diffusers","V"]}"#.utf8)
            .write(to: blobs.appendingPathComponent("idx"))
        try Data(#"{"_class_name":"KandinskyImageSRBakedTransformer3DModel","torch_dtype":"bfloat16"}"#.utf8)
            .write(to: blobs.appendingPathComponent("tfcfg"))
        try Data(#"{"_class_name":"AutoencoderKL"}"#.utf8)
            .write(to: blobs.appendingPathComponent("vaecfg"))
        try writeShard(blobs.appendingPathComponent("tfblob"), [T(name: "blocks.0.weight", dtype: "BF16", shape: [2, 2])])
        try writeShard(blobs.appendingPathComponent("vaeblob"), [T(name: "conv.weight", dtype: "BF16", shape: [2, 2])])

        let fm = FileManager.default
        try fm.createSymbolicLink(atPath: snap.appendingPathComponent("model_index.json").path, withDestinationPath: "../../blobs/idx")
        try fm.createSymbolicLink(atPath: tfDir.appendingPathComponent("config.json").path, withDestinationPath: "../../../blobs/tfcfg")
        try fm.createSymbolicLink(atPath: vaeDir.appendingPathComponent("config.json").path, withDestinationPath: "../../../blobs/vaecfg")
        try fm.createSymbolicLink(atPath: tfDir.appendingPathComponent("diffusion_pytorch_model.safetensors").path, withDestinationPath: "../../../blobs/tfblob")
        try fm.createSymbolicLink(atPath: vaeDir.appendingPathComponent("diffusion_pytorch_model.safetensors").path, withDestinationPath: "../../../blobs/vaeblob")

        #expect(ModelCache.hasUsableConfig(at: snap))
        #expect(ModelCache.resolve(repoId: "org/diffusers-sr", root: hubRoot)?.standardizedFileURL.path == snap.standardizedFileURL.path)

        let report = await ModelInspector().inspect(modelIdOrPath: snap.path)
        #expect(report.intact)
        #expect(report.errors.isEmpty)
        #expect(report.totalShards == 2)
        #expect(report.totalSizeBytes > 0)
        #expect(report.detectedBitWidth == 16)
        #expect(report.shardFiles.map(\.name) == [
            "transformer/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
        ])
    }

    @Test("Multi-component quantized Diffusers repo measures bit width and rejects escaping shard symlinks or missing indexed shards")
    func multiComponentQuantizedAndEscapeRejection() async throws {
        let dir = try modelDir("diffusers-4bit")
        defer { cleanup(dir) }
        try config(dir, #"{"macaq_quantization":{"modules":{"blocks.0.mlp":{"bits":4,"group_size":64,"mode":"affine"}}}}"#)
        let tfDir = dir.appendingPathComponent("transformer")
        let teDir = dir.appendingPathComponent("text_encoder")
        let vaeDir = dir.appendingPathComponent("vae")
        for sub in [tfDir, teDir, vaeDir] {
            try FileManager.default.createDirectory(at: sub, withIntermediateDirectories: true)
        }
        try writeShard(tfDir.appendingPathComponent("0.safetensors"), quantLayer("blocks.0.mlp", bits: 4))
        try writeShard(teDir.appendingPathComponent("0.safetensors"), quantLayer("layers.0.mlp", bits: 4))
        try writeShard(vaeDir.appendingPathComponent("0.safetensors"), [T(name: "conv.weight", dtype: "BF16", shape: [2, 2])])
        try Data(#"{"weight_map":{"blocks.0.mlp.weight":"0.safetensors"}}"#.utf8)
            .write(to: tfDir.appendingPathComponent("model.safetensors.index.json"))

        let okReport = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(okReport.intact)
        #expect(okReport.totalShards == 3)
        #expect(okReport.detectedBitWidth == 4)

        let outside = FileManager.default.temporaryDirectory.appendingPathComponent("inspector-outside-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: outside) }
        try writeShard(outside, [T(name: "x", dtype: "F16", shape: [2])])
        try FileManager.default.createSymbolicLink(atPath: tfDir.appendingPathComponent("escape.safetensors").path, withDestinationPath: outside.path)
        let escapedReport = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(!escapedReport.intact)
        #expect(escapedReport.errors.contains { $0.contains("escapes model directory") })

        try FileManager.default.removeItem(at: tfDir.appendingPathComponent("escape.safetensors"))
        try Data(#"{"weight_map":{"blocks.0.mlp.weight":"0.safetensors","missing.weight":"1.safetensors"}}"#.utf8)
            .write(to: tfDir.appendingPathComponent("model.safetensors.index.json"))
        let missingIndexed = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(!missingIndexed.intact)
        #expect(missingIndexed.errors.contains { $0.contains("transformer/1.safetensors") })
    }

    @Test("Nested model and preprocessing component subdirectories inspect intact without top-level shards")
    func modelAndPreprocessingSubdirectoriesInspectIntact() async throws {
        let dir = try modelDir("theta-layout")
        defer { cleanup(dir) }
        try config(dir, #"{"model_type":"theta"}"#)
        let modelSub = dir.appendingPathComponent("model")
        let prepSub = dir.appendingPathComponent("preprocessing")
        try FileManager.default.createDirectory(at: modelSub, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: prepSub, withIntermediateDirectories: true)
        try writeShard(modelSub.appendingPathComponent("model.safetensors"), [T(name: "w", dtype: "BF16", shape: [2, 2])])
        try writeShard(prepSub.appendingPathComponent("lape.safetensors"), [T(name: "p", dtype: "BF16", shape: [2, 2])])

        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(report.intact)
        #expect(report.errors.isEmpty)
        #expect(report.totalShards == 2)
        #expect(report.shardFiles.map(\.name) == ["model/model.safetensors", "preprocessing/lape.safetensors"])

        let prepOnly = try modelDir("theta-prep-only")
        defer { cleanup(prepOnly) }
        try config(prepOnly, #"{"model_type":"theta"}"#)
        let prepOnlySub = prepOnly.appendingPathComponent("preprocessing")
        try FileManager.default.createDirectory(at: prepOnlySub, withIntermediateDirectories: true)
        try writeShard(prepOnlySub.appendingPathComponent("lape.safetensors"), [T(name: "p", dtype: "BF16", shape: [2, 2])])
        let badReport = await ModelInspector().inspect(modelIdOrPath: prepOnly.path)
        #expect(!badReport.intact)
        #expect(badReport.errors.contains { $0.contains("No primary model weight shards") })
    }
}

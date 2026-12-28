import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Wave 40 legacy MACaQ vector codebooks (#1798)")
struct W40LegacyVectorCodebookTests {
    private typealias Tensor = ModelInspector.Tensor
    private typealias Object = [String: Any]

    private var layer: Object {
        ["bits": 4, "group_size": 64, "mode": "affine", "hadamard_block": 64, "codebook_size": 256]
    }

    private var manifest: Object {
        ["version": 1, "alpha": 0.75, "modules": ["layer": layer]]
    }

    private var dense: [String: Tensor] {
        [
            "layer.weight": Tensor(dtype: "U32", shape: [32, 8], end: 1024),
            "layer.scales": Tensor(dtype: "BF16", shape: [32, 1], end: 64),
            "layer.codebook": Tensor(dtype: "BF16", shape: [256, 4], end: 2048),
            "layer.pre_scale": Tensor(dtype: "F16", shape: [64], end: 128),
        ]
    }

    private func writeManifest(_ manifest: Object, in directory: URL) throws {
        let config: Object = ["model_type": "qwen3", MACaQNativeLoader.configKey: manifest]
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appending(component: "config.json"))
    }

    private func writeShard(_ tensors: [String: Tensor], to url: URL) throws {
        var header: Object = [:]
        var offset = 0
        for (name, tensor) in tensors {
            let end = offset + tensor.byteSpan
            header[name] = ["dtype": tensor.dtype, "shape": tensor.shape, "data_offsets": [offset, end]] as Object
            offset = end
        }
        var encoded = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while !encoded.count.isMultiple(of: 8) { encoded.append(32) }
        var file = Data((0..<8).map { UInt8(truncatingIfNeeded: encoded.count >> ($0 * 8)) })
        file.append(encoded)
        file.append(Data(count: offset))
        try file.write(to: url)
    }

    private func temporaryDirectory() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "vq-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        return dir
    }

    @Test("An untagged K=256 table keeps two UInt16 codes per word and accounts for all VQ tensor bytes")
    func legacyBytes() throws {
        let dir = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        try writeManifest(manifest, in: dir)
        let url = dir.appending(component: "model.safetensors")
        try writeShard(dense, to: url)
        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "macaq-vq:256:64")
        #expect(detected.effectiveBPW == 12.75)
        #expect(detected.requiresCanonicalDecode)
        let loaded = try #require(try MACaQNativeLoader.manifest(in: dir))
        #expect(loaded.modules["layer"]?.codebookSize == 256)
        var explicit = manifest
        explicit["vq_layout"] = "single_u16"
        explicit["vector_dim"] = 4
        explicit["num_codebooks"] = 1
        try writeManifest(explicit, in: dir)
        #expect(try UniversalSourceReader.detect(at: dir) == detected)
        var rescaled = dense
        rescaled["layer.row_scale"] = Tensor(dtype: "F32", shape: [32], end: 128)
        try writeShard(rescaled, to: url)
        #expect(try UniversalSourceReader.detect(at: dir).effectiveBPW == 13.25)
        var incompatible = dense
        incompatible["layer.weight"] = Tensor(dtype: "U32", shape: [32, 4], end: 512)
        try writeShard(incompatible, to: url)
        #expect(throws: BasaltError.self) { try UniversalSourceReader.detect(at: dir) }
        #expect(throws: BasaltError.self) { try MACaQNativeLoader.manifest(in: dir) }
    }

    @Test("Unsupported and malformed global or per-layer layout tags fail before decoding")
    func incompatibleLayout() throws {
        let dir = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fields: [(String, Any)] = [
            ("vq_layout", "single_u8"), ("vq_layout", "rvq_2x8"), ("vq_layout", "sign4"),
            ("vq_layout", NSNull()), ("vector_dim", 2), ("vector_dim", 4.5),
            ("num_codebooks", 2), ("num_codebooks", true), ("num_codebooks", "1"),
        ]
        for (key, value) in fields {
            var top = manifest
            top[key] = value
            var nested = manifest
            nested["modules"] = ["layer": layer.merging([key: value]) { _, new in new }]
            for invalid in [top, nested] {
                try writeManifest(invalid, in: dir)
                #expect(throws: BasaltError.self) { try UniversalSourceReader.detect(at: dir) }
                #expect(throws: BasaltError.self) { try MACaQNativeLoader.manifest(in: dir) }
            }
        }
    }

    @Test("Configuration-only detection uses the group from the largest actual table")
    func descriptor() throws {
        var config = manifest
        var big = layer
        big["group_size"] = 128
        big["codebook_size"] = 65_536
        config["modules"] = ["a": layer, "z": big]
        let result = try #require(try UniversalSourceReader.detectMACaQ(config, bytes: 42, at: nil))
        #expect(result.format == "macaq-vq:65536:128")
        #expect(result.effectiveBPW == QuantizationTarget.macaqVectorCodebook(codebookSize: 65536, groupSize: 128).effectiveBitsPerWeight)
        var old = layer
        old["codebook_size"] = NSNull()
        old["per_expert_codebook"] = false
        config["modules"] = ["legacy": old]
        #expect(try UniversalSourceReader.detectMACaQ(config, bytes: 0, at: nil)?.format == "macaq:affine:4:64")
        old["per_expert_codebook"] = true
        config["modules"] = ["invalid": old]
        #expect(throws: BasaltError.self) { try UniversalSourceReader.detectMACaQ(config, bytes: 0, at: nil) }
    }
}

extension W40LegacyVectorCodebookTests {
    private var spec: MACaQLayerSpec {
        var spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        spec.codebookSize = 256
        return spec
    }

    @Test("A mixed MoE manifest keeps its budget after validating each VQ entry")
    func hybridDescriptor() throws {
        var config = manifest
        var affine = layer
        affine.removeValue(forKey: "codebook_size")
        affine["bits"] = 2
        config["modules"] = ["a": layer, "b": affine]
        let mixed = try #require(try UniversalSourceReader.detectMACaQ(config, bytes: 42, at: nil))
        #expect(mixed.format == QuantizationTarget.macaqMoEBudget(bpw: 3).specString)
        config["moe_bpw"] = 3.75
        let planned = try #require(try UniversalSourceReader.detectMACaQ(config, bytes: 42, at: nil))
        #expect(planned.effectiveBPW == 3.75)
        for (key, value) in [("mode", "invalid" as Any), ("codebook_size", 0), ("bits", 3), ("levels", true)] {
            let bad = layer.merging([key: value]) { _, new in new }
            config["modules"] = ["a": bad, "b": affine]
            #expect(throws: BasaltError.self) { try UniversalSourceReader.detectMACaQ(config, bytes: 42, at: nil) }
        }
    }

    @Test("Unknown scalar modes fail before fallback classification or installation, including mixed budgets")
    func scalarMode() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        var config = manifest
        var scalar = layer
        scalar.removeValue(forKey: "codebook_size")
        scalar.removeValue(forKey: "mode")
        config["modules"] = ["a": scalar]
        #expect(try UniversalSourceReader.detectMACaQ(config, bytes: 0, at: nil)?.format == "macaq:affine:4:64")
        for mode: Any in ["affien", "nvfp4", "mxfp8", 4, NSNull()] {
            scalar["mode"] = mode
            config["modules"] = ["a": scalar]
            #expect(throws: BasaltError.self) { try UniversalSourceReader.detectMACaQ(config, bytes: 0, at: nil) }
            try writeManifest(config, in: directory)
            #expect(throws: BasaltError.self) { try MACaQNativeLoader.manifest(in: directory) }
            config["modules"] = ["a": layer, "b": scalar]
            config["moe_bpw"] = 3.75
            #expect(throws: BasaltError.self) { try UniversalSourceReader.detectMACaQ(config, bytes: 0, at: nil) }
            config.removeValue(forKey: "moe_bpw")
        }
        scalar["mode"] = "mxfp4"
        config["modules"] = ["a": scalar]
        #expect(throws: BasaltError.self) { try UniversalSourceReader.detectMACaQ(config, bytes: 0, at: nil) }
        scalar["group_size"] = 32
        config["modules"] = ["a": scalar]
        try writeManifest(config, in: directory)
        #expect(try MACaQNativeLoader.manifest(in: directory)?.modules["a"]?.quantizationMode == .mxfp4)
        #expect(try UniversalSourceReader.detectMACaQ(config, bytes: 0, at: nil)?.format == "macaq:mxfp4")
        var invalid = spec
        invalid.codebookSize = nil
        invalid.mode = "other"
        #expect(throws: BasaltError.self) { try MACaQNativeLoader.validateSpec(invalid, path: "b") }
    }

    @Test("Expert tables count once when shared, once per expert when independent")
    func expertStorage() throws {
        var expert = spec
        expert.perExpertPreScale = true
        expert.hasBias = true
        var weights = [
            "layer.weight": Tensor(dtype: "U32", shape: [3, 32, 8], end: 3072),
            "layer.scales": Tensor(dtype: "F32", shape: [3, 32, 1], end: 384),
            "layer.codebook": Tensor(dtype: "BF16", shape: [256, 4], end: 2048),
            "layer.pre_scale": Tensor(dtype: "F16", shape: [3, 64], end: 384),
            "layer.bias": Tensor(dtype: "BF16", shape: [3, 32], end: 192),
        ]
        expert.scaleDType = "\(DType.float32)"
        let shared = try MACaQV1Codebook.bitsPerWeight(["model.layer": expert], tensors: weights)
        #expect(shared == 6080.0 * 8 / 6144)
        expert.perExpertCodebook = true
        #expect(throws: BasaltError.self) { try MACaQV1Codebook.bitsPerWeight(["layer": expert], tensors: weights) }
        weights["layer.codebook"] = Tensor(dtype: "BF16", shape: [3, 256, 4], end: 6144)
        let independent = try MACaQV1Codebook.bitsPerWeight(["model.layer": expert], tensors: weights)
        #expect(independent == 10176.0 * 8 / 6144)
        expert.scaleDType = "\(DType.float16)"
        #expect(throws: BasaltError.self) { try MACaQV1Codebook.bitsPerWeight(["layer": expert], tensors: weights) }
    }

    @Test("Invalid storage fails closed for ambiguous keys, incorrect dtypes and overflow")
    func rejectInvalidStorage() throws {
        let substitutions: [String: Tensor] = [
            "layer.weight": Tensor(dtype: "I32", shape: [32, 8], end: 1024),
            "layer.scales": Tensor(dtype: "BF16", shape: [32, 1], end: 62),
            "layer.pre_scale": Tensor(dtype: "BF16", shape: [32], end: 64),
            "layer.codebook": Tensor(dtype: "BF16", shape: [128, 8], end: 2048),
            "model.layer.weight": Tensor(dtype: "U32", shape: [32, 8], end: 1024),
            "layer.levels": Tensor(dtype: "BF16", shape: [16], end: 32),
        ]
        for (key, tensor) in substitutions {
            var changed = dense
            changed[key] = tensor
            #expect(throws: BasaltError.self) { try MACaQV1Codebook.bitsPerWeight(["layer": spec], tensors: changed) }
        }
        let maxDim = Int(Int32.max)
        for shape in [[1, Int.max], [maxDim, maxDim, 8], [0, 8], [32, 8, 8, 8]] {
            var changed = dense
            changed["layer.weight"] = Tensor(dtype: "U32", shape: shape, end: 1024)
            #expect(throws: BasaltError.self) { try MACaQV1Codebook.bitsPerWeight(["layer": spec], tensors: changed) }
        }
        #expect(throws: BasaltError.self) {
            try MACaQV1Codebook.bitsPerWeight(["layer": spec, "model.layer": spec], tensors: dense)
        }
    }

    @Test("An index selects the complete tensor set and excludes stale root shards")
    func indexedShards() throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let nested = root.appending(component: "shards")
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: false)
        try writeManifest(manifest, in: root)
        try Data([0]).write(to: root.appending(component: "model.safetensors"))
        let a = dense.filter { $0.key.hasSuffix(".weight") }
        let b = dense.filter { !$0.key.hasSuffix(".weight") }
        try writeShard(a, to: nested.appending(component: "a.safetensors"))
        try writeShard(b, to: nested.appending(component: "b.safetensors"))
        var mapping = dense.mapValues { _ in "shards/b.safetensors" }
        mapping["layer.weight"] = "shards/a.safetensors"
        let index = root.appending(component: "model.safetensors.index.json")
        try JSONSerialization.data(withJSONObject: ["weight_map": mapping]).write(to: index)
        #expect(try UniversalSourceReader.detect(at: root).effectiveBPW == 12.75)
        try writeShard(dense, to: nested.appending(component: "b.safetensors"))
        #expect(throws: BasaltError.self) { try UniversalSourceReader.detect(at: root) }
    }
}

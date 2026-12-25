import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("TFQ6 strict manifest metadata validation")
struct TFQ6MetadataValidationTests {
    private static func makeTensor(name: String) -> TFQ6ShardTensorInput {
        TFQ6ShardTensorInput(
            name: name, geometry: .init(rows: 128, cols: 128),
            encoding: (rateX2: 2, a8Hadamard: false, snrDB: 10.0),
            payload: .init(scales: [0x3C00], words: [UInt32](repeating: 0, count: 512))
        )
    }

    private static func writeFixture(src: URL, manifest: Any?, aliases: Any? = nil) throws {
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        let tensors = [
            makeTensor(name: "e000.gate"), makeTensor(name: "e001.gate"),
            makeTensor(name: "e000.up"), makeTensor(name: "e001.up"),
        ]
        try TFQ6ParsedShard.encodeShard(tensors: tensors).write(to: src.appending(component: "moe_L00.tffp6"))
        var q: [String: Any] = ["quant_method": "tfq6", "rate_x2": 2]
        if let manifest { q["moe_manifest"] = manifest }
        if let aliases { q["tensor_name_map"] = aliases }
        try JSONSerialization.data(withJSONObject: ["model_type": "qwen3", "quantization": q])
            .write(to: src.appending(component: "config.json"))
    }

    @Test("H1: both native loader and canonical export reject swapped keys, count mismatch, malformed entries, and unresolved base")
    func rejectsInvalidManifestInBothReaders() throws {
        let baseGate = "model.layers.0.mlp.switch_mlp.gate_proj"
        let baseUp = "model.layers.0.mlp.switch_mlp.up_proj"
        let cases: [(String, Any?, Any?)] = [
            ("swapped", ["moe_L00.tffp6": [
                "gate": ["key": "\(baseUp).weight", "base": baseGate, "num_experts": 2],
                "up": ["key": "\(baseGate).weight", "base": baseUp, "num_experts": 2],
            ]], nil),
            ("count-mismatch", ["moe_L00.tffp6": [
                "gate": ["key": "\(baseGate).weight", "base": baseGate, "num_experts": 3],
                "up": ["key": "\(baseUp).weight", "base": baseUp, "num_experts": 2],
            ]], nil),
            ("malformed-entry", ["moe_L00.tffp6": ["gate": "not-an-object"]], nil),
            ("float-count", ["moe_L00.tffp6": ["gate": ["key": "\(baseGate).weight", "base": baseGate, "num_experts": 2.5]]], nil),
            ("bool-count", ["moe_L00.tffp6": ["gate": ["key": "\(baseGate).weight", "base": baseGate, "num_experts": true]]], nil),
            ("empty-shard", [
                "moe_L00.tffp6": [
                    "gate": ["key": "\(baseGate).weight", "base": baseGate, "num_experts": 2],
                    "up": ["key": "\(baseUp).weight", "base": baseUp, "num_experts": 2],
                ],
                "missing.tffp6": [String: Any](),
            ], nil),
            ("malformed-alias", nil, ["t00000": 42]),
        ]
        for (label, badManifest, badAliases) in cases {
            let root = FileManager.default.temporaryDirectory.appending(component: "tfq6-meta-\(label)-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: root) }
            let (src, out) = (root.appending(component: "src"), root.appending(component: "out"))
            try Self.writeFixture(src: src, manifest: badManifest, aliases: badAliases)
            let host = MetaMoEHost(layer0: SwitchGLU(inputDims: 128, hiddenDims: 128, numExperts: 2))
            let shard = src.appending(component: "moe_L00.tffp6")
            #expect(throws: BasaltError.self) { _ = try TFQ6NativeLoader.applyShards([shard], to: host, directory: src) }
            #expect(throws: BasaltError.self) {
                _ = try UniversalSourceReader.exportTFQ6Shards(from: src, to: out, dtype: .bfloat16, onStep: nil)
            }
        }
        let badBaseRoot = FileManager.default.temporaryDirectory.appending(component: "tfq6-meta-base-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: badBaseRoot) }
        let badBaseSrc = badBaseRoot.appending(component: "src")
        try Self.writeFixture(src: badBaseSrc, manifest: ["moe_L00.tffp6": [
            "gate": ["key": "model.layers.9.mlp.switch_mlp.gate_proj.weight", "base": "model.layers.9.mlp.switch_mlp.gate_proj", "num_experts": 2],
            "up": ["key": "\(baseUp).weight", "base": baseUp, "num_experts": 2],
        ]])
        let host = MetaMoEHost(layer0: SwitchGLU(inputDims: 128, hiddenDims: 128, numExperts: 2))
        #expect(throws: BasaltError.self) {
            _ = try TFQ6NativeLoader.applyShards([badBaseSrc.appending(component: "moe_L00.tffp6")], to: host, directory: badBaseSrc)
        }
    }

    @Test("H1: absent metadata retains legacy fallback in native loader and canonical export")
    func absentMetadataRetainsLegacyFallback() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let root = FileManager.default.temporaryDirectory.appending(component: "tfq6-meta-legacy-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let (src, out) = (root.appending(component: "src"), root.appending(component: "out"))
        try Self.writeFixture(src: src, manifest: nil)
        let host = MetaMoEHost(layer0: SwitchGLU(inputDims: 128, hiddenDims: 128, numExperts: 2))
        let covered = try TFQ6NativeLoader.applyShards([src.appending(component: "moe_L00.tffp6")], to: host, directory: src)
        #expect(covered == ["model.layers.0.mlp.switch_mlp.gate_proj", "model.layers.0.mlp.switch_mlp.up_proj"])
        _ = try UniversalSourceReader.exportTFQ6Shards(from: src, to: out, dtype: .bfloat16, onStep: nil)
        let exported = try loadArrays(url: out.appending(component: "model.safetensors"))
        #expect(exported["model.layers.0.mlp.switch_mlp.gate_proj.weight"]?.shape == [2, 128, 128])
        #expect(exported["model.layers.0.mlp.switch_mlp.up_proj.weight"]?.shape == [2, 128, 128])
    }
}

private final class MetaMoEHost: Module {
    @ModuleInfo(key: "model") var model: MetaMoELayersHost
    init(layer0: SwitchGLU) { self._model.wrappedValue = MetaMoELayersHost(layer0: layer0) }
}
private final class MetaMoELayersHost: Module {
    @ModuleInfo(key: "layers") var layers: [MetaMoEMLPHost]
    init(layer0: SwitchGLU) { self._layers.wrappedValue = [MetaMoEMLPHost(mlp: MetaMoESwitchHost(sw: layer0))] }
}
private final class MetaMoEMLPHost: Module {
    @ModuleInfo(key: "mlp") var mlp: MetaMoESwitchHost
    init(mlp: MetaMoESwitchHost) { self._mlp.wrappedValue = mlp }
}
private final class MetaMoESwitchHost: Module {
    @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU
    init(sw: SwitchGLU) { self._switchMLP.wrappedValue = sw }
}

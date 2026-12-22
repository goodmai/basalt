import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

extension TinyModel {
    static func cascadeStreamReference(at root: URL, bits: Int) throws -> NemotronLightningModel {
        let model = try makeNemotronCascade3(pattern: "E", expertWidth: 128)
        model.train(false)
        var arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let prefix = "backbone.layers.0.mixer."
        let gate = prefix + "gate.weight"
        let router = withRandomState(MLXRandom.RandomState(seed: 16860)) {
            MLXRandom.normal([8, 64], scale: 0.1)
        }
        arrays[gate] = router
        var restored = [gate: router]
        var spec = MACaQLayerSpec(bits: bits, groupSize: 64, mode: .affine, hadamardBlock: 64)
        spec.hasBias = false
        spec.scaleDType = "bfloat16"
        spec.perExpertPreScale = true
        var modules: [String: MACaQLayerSpec] = [:]
        for projection in ["fc1", "fc2"] {
            let path = prefix + "switch_mlp." + projection
            modules[path] = spec
            restored[path + ".weight"] = try cascadePack(&arrays, path: path, bits: bits)
        }
        try model.update(parameters: ModuleParameters.unflattened(restored), verify: .noUnusedKeys)
        eval(model)
        let manifest = MACaQNativeLoader.Manifest(alpha: 0.75, modules: modules)
        let source = nemotronCascade3Config(pattern: "E", expertWidth: 128)
        var config = try #require(JSONSerialization.jsonObject(with: Data(source.utf8)) as? [String: Any])
        config[MACaQNativeLoader.configKey] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(manifest))
        config["quantization"] = ["bits": bits, "group_size": 64, "mode": "affine"] as [String: Any]
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        try JSONSerialization.data(withJSONObject: config).write(to: root.appending(component: "config.json"))
        try Data("{}".utf8).write(to: root.appending(component: "tokenizer_config.json"))
        try MLX.save(arrays: arrays, url: root.appending(component: "model.safetensors"))
        return model
    }

    private static func cascadePack(_ arrays: inout [String: MLXArray], path: String, bits: Int) throws -> MLXArray {
        let source = try #require(arrays[path + ".weight"])
        let pre = withRandomState(MLXRandom.RandomState(seed: UInt64(source.dim(-1)))) {
            MLXRandom.uniform(low: 0.75, high: 1.25, [source.dim(0), source.dim(-1)]).asType(.bfloat16)
        }
        let gains = pre.asType(.float32).expandedDimensions(axis: 1)
        let rotated = hadamardTransform((source / gains).reshaped(-1, 64), scale: 0.125).reshaped(source.shape)
        let q = MLX.quantized(rotated.asType(.bfloat16), groupSize: 64, bits: bits, mode: .affine)
        let biases = try #require(q.biases)
        arrays[path + ".weight"] = q.wq
        arrays[path + ".scales"] = q.scales
        arrays[path + ".biases"] = biases
        arrays[path + ".pre_scale"] = pre
        let restored = MLX.dequantized(
            q.wq, scales: q.scales.asType(.float32), biases: biases.asType(.float32),
            groupSize: 64, bits: bits, mode: .affine, dtype: .float32)
        return hadamardTransform(restored.reshaped(-1, 64), scale: 0.125).reshaped(source.shape) * gains
    }
}

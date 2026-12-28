import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

extension TinyModel.Family {
    static let lastKVConfig = """
        {"model_type":"\(LastKVConfiguration.modelType)","architectures":["\(LastKVConfiguration.architecture)"],
         "akv254_kv_mode":"reusekv","hidden_size":32,"intermediate_size":48,
         "num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"num_hidden_layers":3,
         "max_position_embeddings":4096,"chunk_size":4,"v_gap":95,"vocab_size":256,"rms_norm_eps":1e-5,
         "use_qk_norm":true,"use_nope":false,"deep_kv_rescale":true,"deep_rescale_mode":"v",
         "deep_scale_frozen":false,"rope_theta":500000,"deep_v_scale_init":[[0.45,1.35],[1.25,0.65],[0.85,1.15]]}
        """

    static let lastKVScaling = """
        "rope_scaling":{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,
         "high_freq_factor":4.0,"original_max_position_embeddings":8192},
        """
}

extension TinyModel {
    static func make(_ family: Family, useLlama3Scaling: Bool, seed: UInt64) throws -> LastKVModel {
        let extra = useLlama3Scaling ? Family.lastKVScaling : ""
        let model = try #require(try make(family, adding: extra) as? LastKVModel)
        let config = model.config
        let alphaRows: [[Float]] = [[-1.7, 0.9], [1.4, -0.6], [-0.3, 2.1]]
        let scaleRows: [[Float]] = [[0.45, 1.35], [1.25, 0.65], [0.85, 1.15]]
        var weights: [String: MLXArray] = [:]
        var cursor = seed
        for (key, tensor) in model.parameters().flattened().sorted(by: { $0.0 < $1.0 }) {
            cursor &+= 1
            if key.hasSuffix(".prev_chunk_alphas"), let idx = layerIndex(from: key) {
                weights[key] = MLXArray(alphaRows[idx], [config.numKeyValueHeads]).asType(.float32)
            } else if key.hasSuffix(".deep_v_scale"), let idx = layerIndex(from: key) {
                weights[key] = MLXArray(scaleRows[idx], [config.numKeyValueHeads]).asType(.float32)
            } else if key.hasSuffix(".q_norm.weight") || key.hasSuffix(".k_norm.weight") {
                let half = config.headDim / 2
                let ramp = (0 ..< config.headDim).map { dim -> Float in
                    dim < half ? (0.55 + Float(dim) * 0.12) : (1.55 + Float(dim - half) * 0.18)
                }
                let jitter = MLXRandom.normal([config.headDim], key: MLXRandom.key(cursor)).asType(.float32) * Float(0.08)
                weights[key] = MLXArray(ramp, [config.headDim]).asType(.float32) + jitter
            } else if key.hasSuffix("norm.weight") {
                weights[key] = MLXArray.ones(tensor.shape, dtype: .float32)
                    + MLXRandom.normal(tensor.shape, key: MLXRandom.key(cursor)).asType(.float32) * Float(0.15)
            } else {
                weights[key] = MLXRandom.normal(tensor.shape, key: MLXRandom.key(cursor)).asType(.float32) * Float(0.18)
            }
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        eval(model)
        return model
    }

    private static func layerIndex(from key: String) -> Int? {
        let parts = key.split(separator: ".")
        guard parts.count > 2, parts[0] == "model", parts[1] == "layers" else { return nil }
        return Int(parts[2])
    }
}

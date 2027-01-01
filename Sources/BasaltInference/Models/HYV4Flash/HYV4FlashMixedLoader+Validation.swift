import BasaltCore
import MLX

extension HYV4FlashMixedLoader {
    static func checkBudget(_ weights: [String: MLXArray], budget: ByteCount) throws(BasaltError) {
        var required = ModelFitAnalyzer.defaultNGramRowCacheBytes
        for (key, value) in weights {
            let bytes = ByteCount(Int64(value.nbytes))
            required = CoResidentExpertBudget.saturatingAdd(required, bytes)
            if value.dtype == .uint8 || key.hasSuffix("_proj_scale") || key.hasSuffix(".weight_scale") {
                required = CoResidentExpertBudget.saturatingAdd(required, bytes)
            }
        }
        guard required <= budget else {
            throw .inferenceError("Hy4.1 mixed weights and Engram cache require \(required.rawValue) bytes after decoding; available budget \(budget.rawValue) bytes")
        }
    }

    static func validateKeys(_ weights: [String: MLXArray], model: HYV4FlashModel) throws(BasaltError) {
        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let lookups = Set(model.model.layers.compactMap(\.engramLayer).map { "model.layers.\($0.layerZeroBasedIndex).engram_layer.lookup_table" })
        for key in lookups where weights[key]?.dtype != .int32 || weights[key]?.ndim != 1 {
            throw .modelConfigurationInvalid(path: key, reason: "Mixed Hy4.1 Engram requires an I32 token map")
        }
        for (key, value) in weights where !lookups.contains(key) {
            guard let target = parameters[key], value.shape == target.shape,
                  value.dtype == .uint32 && target.dtype == .uint32 || value.dtype == .float32 || value.dtype == .bfloat16 else {
                throw .modelConfigurationInvalid(path: key, reason: "Unexpected mixed Hy4.1 parameter, shape or dtype: \(value.shape) \(value.dtype)")
            }
        }
    }
}

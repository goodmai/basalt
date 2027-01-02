import BasaltCore
import MLX

extension HYV4FlashMixedLoader {
    static func validateEngram(_ raw: [String: MLXArray], config: HYV4FlashConfiguration) throws(BasaltError) -> Int {
        let count = config.enableIHC ? config.hcMult : 1
        var reductions = 0
        for index in 0..<config.numHiddenLayers where config.hasEngram(atLayer: index) {
            let prefix = "model.layers.\(index).engram_layer."
            let lookup = prefix + "lookup_table"
            guard let size = config.engram?.lookupTableSize, raw[lookup]?.shape == [size] else {
                throw .modelConfigurationInvalid(path: lookup, reason: "Expected a complete Hy4.1 Engram token map")
            }
            let base = prefix + "unified_per_hc_scales"
            if raw[base] != nil {
                guard !raw.keys.contains(where: { $0.hasPrefix(base + ".") }) else {
                    throw .modelConfigurationInvalid(path: base, reason: "Conflicting stacked and split Engram scales")
                }
                continue
            }
            for head in 0..<count where raw["\(base).\(head)"]?.shape != [config.hiddenSize] {
                throw .modelConfigurationInvalid(path: base, reason: "Expected one hidden-size scale vector per Engram channel")
            }
            reductions += count - 1
        }
        return reductions
    }

    static func validStorage(_ array: MLXArray, key: String, header: [String: Any]) -> Bool {
        if key.hasSuffix("_packed") { return array.dtype == .int32 || array.dtype == .uint32 }
        if key.hasSuffix("_proj_scale") || key.hasSuffix(".weight_scale") { return array.dtype == .bfloat16 }
        if key.hasSuffix(".weight_shape") { return array.dtype == .int64 }
        if key.hasSuffix(".lookup_table") { return array.dtype == .int32 }
        let group = HYV4FlashConverterPolicyCore.classifyCompressedTensorsGroup(for: key)
        if key == "dfly.lm_head.weight" || group == .linearFP8Block128 || group == .draftFP8BlockDFly {
            return array.dtype == .uint8 && header["dtype"] as? String == "F8_E4M3"
        }
        return array.dtype == .bfloat16 || array.dtype == .float32
    }

    static func decodedBytes(_ weights: [String: MLXArray]) -> ByteCount {
        var required = ByteCount.zero
        for (key, value) in weights {
            let bytes = ByteCount(Int64(value.nbytes))
            required = CoResidentExpertBudget.saturatingAdd(required, bytes)
            if value.dtype == .uint8 || key.hasSuffix("_proj_scale") || key.hasPrefix("dfly.logit_correction.") && key.hasSuffix(".weight_scale") {
                required = CoResidentExpertBudget.saturatingAdd(required, bytes)
            }
        }
        return required
    }

    static func checkBudget(_ weights: [String: MLXArray], budget: ByteCount) throws(BasaltError) {
        let required = CoResidentExpertBudget.saturatingAdd(decodedBytes(weights), ModelFitAnalyzer.defaultNGramRowCacheBytes)
        guard required <= budget else {
            throw .inferenceError("Hy4.1 mixed weights and Engram cache require \(required.rawValue) bytes after decoding; available budget \(budget.rawValue) bytes")
        }
    }

    static func validateKeys(_ weights: [String: MLXArray], model: HYV4FlashModel) throws(BasaltError) {
        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let lookups = Set(model.model.layers.compactMap(\.engramLayer).map { "model.layers.\($0.layerZeroBasedIndex).engram_layer.lookup_table" })
        for key in parameters.keys where weights[key] == nil {
            throw .modelConfigurationInvalid(path: key, reason: "Missing Hy4.1 parameter")
        }
        for (key, value) in weights where !lookups.contains(key) {
            guard let target = parameters[key], value.shape == target.shape,
                  target.dtype == .uint32 ? value.dtype == .uint32 : (value.dtype == .float32 || value.dtype == .bfloat16) else {
                throw .modelConfigurationInvalid(path: key, reason: "Unexpected mixed Hy4.1 parameter, shape or dtype: \(value.shape) \(value.dtype)")
            }
        }
    }
}

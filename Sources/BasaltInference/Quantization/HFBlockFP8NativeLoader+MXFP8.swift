import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension HFBlockFP8NativeLoader {
    static func isExportedMXFP8(_ json: [String: Any]) -> Bool {
        guard json["quantization"] == nil,
              let q = json["quantization_config"] as? [String: Any],
              q["quant_method"] as? String == "mxfp8", q["mode"] as? String == "mxfp8",
              q["fmt"] as? String == "e4m3", q["scale_granularity"] as? String == "block32",
              q["bits"] as? Int == 8, q["group_size"] as? Int == 32,
              let block = q["weight_block_size"] as? [NSNumber],
              block.allSatisfy({ CFGetTypeID($0) != CFBooleanGetTypeID() }) else { return false }
        return block == [1, 32]
    }

    static func hasMXFP8Storage(_ keys: [String]) -> Bool {
        keys.contains { $0.hasSuffix(".weight_scale_inv") } || !keys.contains { $0.hasSuffix(".scales") }
    }

    static func loadMXFP8Weights(from directory: URL, model: any LanguageModel, dtype: DType) throws {
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        var weights: [String: MLXArray] = [:]
        var metadata: [String: String] = [:]
        for shard in manifest.shardURLs {
            let (raw, meta) = try loadArraysAndMetadata(url: shard)
            if metadata.isEmpty { metadata = meta }
            let scoped = try filterAllowedKeys(raw, manifest: manifest, shard: shard)
            for (key, tensor) in scoped {
                guard weights.updateValue(tensor, forKey: key) == nil else {
                    throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "duplicate MXFP8 tensor '\(key)'")
                }
            }
        }
        let prepared = try prepareMXFP8Weights(weights, metadata: metadata, model: model, dtype: dtype)
        try model.update(parameters: ModuleParameters.unflattened(prepared), verify: [.all])
        try model.prepare()
        eval(model)
    }

    static func packMXFP8(_ raw: [String: MLXArray]) throws -> [String: MLXArray] {
        let suffix = ".weight_scale_inv"
        var result = raw
        for (key, value) in raw {
            if key.hasSuffix(".weight"), value.dtype == .uint8, raw[String(key.dropLast(".weight".count)) + suffix] == nil {
                throw BasaltError.modelConfigurationInvalid(path: key, reason: "missing MXFP8 weight_scale_inv")
            }
            guard key.hasSuffix(suffix) else { continue }
            let stem = String(key.dropLast(suffix.count))
            guard let weight = raw[stem + ".weight"], weight.dtype == .uint8, value.dtype == .uint8,
                  weight.size > 0, ModelOptImporter.isMXFP8Scale(value, for: weight) else {
                throw BasaltError.modelConfigurationInvalid(path: key, reason: "expected U8 E4M3 weight and one U8 E8M0 scale per 32 columns")
            }
            guard raw[stem + ".scales"] == nil, raw[stem + ".biases"] == nil, raw[stem + ".weight_scale"] == nil else {
                throw BasaltError.modelConfigurationInvalid(path: key, reason: "conflicting MXFP8 scale companions")
            }
            let packed = try ModelOptImporter.mxfp8(stem: stem, weight: weight, scale: value)
            result.removeValue(forKey: key)
            result.merge(packed.arrays) { _, packed in packed }
        }
        return result
    }

    static func prepareMXFP8Weights(
        _ raw: [String: MLXArray], metadata: [String: String], model: any LanguageModel, dtype: DType
    ) throws -> [String: MLXArray] {
        let packed = try packMXFP8(raw)
        var weights = Qwen35MoEUnfusedLoader.sanitizeForModel(model, weights: packed, metadata: metadata)
        let layout = PackedLinearLayout(groupSize: 32, bits: 8, mode: .mxfp8)
        let leaves = Dictionary(model.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        let shapes = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first }).mapValues(\.shape)
        var updates: [(String, Module)] = []
        for (key, scales) in weights where key.hasSuffix(".scales") {
            let path = String(key.dropLast(".scales".count))
            let name = path + ".weight"
            guard let packed = weights[name], let expected = shapes[name],
                  layout.logicalShape(packed, scales: scales, biases: nil) == expected else {
                throw BasaltError.modelConfigurationInvalid(path: name, reason: "MXFP8 dimensions do not match model")
            }
            if let linear = leaves[path] as? Linear, !usesRawLinearWeight(path: path, model: model) {
                let layer = QuantizedLinear(
                    weight: packed, bias: linear.bias, scales: scales, biases: nil, groupSize: 32, bits: 8, mode: .mxfp8)
                updates.append((path, layer))
            } else if leaves[path] is SwitchLinear, expected.count == 3 {
                let layer = QuantizedSwitchLinear(
                    weight: packed, scales: scales, bias: weights[path + ".bias"], inputDims: expected[2],
                    outputDims: expected[1], numExperts: expected[0], groupSize: 32, bits: 8, mode: .mxfp8)
                updates.append((path, layer))
            } else {
                weights[name] = MLX.dequantized(
                    packed, scales: scales, biases: nil, groupSize: 32, bits: 8, mode: .mxfp8, dtype: dtype)
                weights.removeValue(forKey: key)
            }
        }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
        return weights
    }
}

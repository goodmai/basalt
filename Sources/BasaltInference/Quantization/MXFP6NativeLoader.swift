import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum MXFP6NativeLoader {
    struct Configuration {
        let format: MXFP6Format
        let configData: Data
        let dtype: DType

        init?(_ json: [String: Any]) throws {
            guard let q = json["quantization"] as? [String: Any] else { return nil }
            let mode = q["mode"] as? String
            let method = q["quant_method"] as? String
            guard let format = MXFP6Format.allCases.first(where: { $0.configTag == mode || $0.configTag == method }) else {
                return nil
            }
            guard mode == format.configTag, method == mode,
                  json["quantization_config"] == nil,
                  q["element_format"] as? String == format.rawValue,
                  q["scale_dtype"] as? String == "e8m0",
                  q["bits"] as? Int == 6, q["group_size"] as? Int == MXFP6Constants.blockSize else {
                throw BasaltError.modelConfigurationInvalid(path: "config.json", reason: "inconsistent MXFP6 quantization")
            }
            var dense = json
            dense.removeValue(forKey: "quantization")
            self.format = format
            configData = try JSONSerialization.data(withJSONObject: dense)
            dtype = HFBlockFP8NativeLoader.resolveTargetDType(from: json)
        }
    }

    static func prepareWeights(
        _ raw: [String: MLXArray], metadata: [String: String], model: any LanguageModel, config: Configuration
    ) throws -> [String: MLXArray] {
        try validateStorage(raw, metadata: metadata, format: config.format)
        var weights = Qwen35MoEUnfusedLoader.sanitizeForModel(model, weights: raw, metadata: metadata)
        let leaves = Dictionary(model.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        let shapes = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first }).mapValues(\.shape)
        var updates: [(String, Module)] = []
        for (key, scales) in weights where key.hasSuffix(".scales") {
            let path = String(key.dropLast(".scales".count))
            let name = path + ".weight"
            guard let packed = weights[name], let expected = shapes[name], (2 ... 3).contains(expected.count) else {
                throw BasaltError.modelConfigurationInvalid(path: name, reason: "MXFP6 projection missing or mismatched")
            }
            if expected.count == 2 {
                let buffers = MXFP6Buffers(
                    packed: packed, scales: scales, rows: expected[0], cols: expected[1], format: config.format
                )
                try MXFP6MetalKernels.validateBuffers(buffers)
                if let linear = leaves[path] as? Linear, !HFBlockFP8NativeLoader.usesRawLinearWeight(path: path, model: model) {
                    updates.append((path, MXFP6Linear(buffers: buffers, bias: linear.bias)))
                } else {
                    weights[name] = MXFP6MetalKernels.dequantize(buffers, outputDType: config.dtype)
                    weights.removeValue(forKey: key)
                }
            } else {
                let buffers = try flattened3DBuffers(
                    packed: packed, scales: scales, shape: expected, format: config.format
                )
                weights[name] = MXFP6MetalKernels.dequantize(buffers, outputDType: config.dtype).reshaped(expected)
                weights.removeValue(forKey: key)
            }
        }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
        return weights
    }

    private static func validateStorage(
        _ weights: [String: MLXArray], metadata: [String: String], format: MXFP6Format
    ) throws {
        guard metadata["mxfp6.element_format"] == format.rawValue, metadata["mxfp6.scale_dtype"] == "e8m0" else {
            throw BasaltError.modelConfigurationInvalid(path: "safetensors", reason: "inconsistent MXFP6 metadata")
        }
        let decoder = JSONDecoder()
        for (key, tensor) in weights {
            if key.hasSuffix(".scales"), !hasPackedWeight(key, weights: weights) {
                throw BasaltError.modelConfigurationInvalid(path: key, reason: "orphan MXFP6 scales")
            }
            guard key.hasSuffix(".weight") else { continue }
            let stem = String(key.dropLast(".weight".count))
            let entry = metadata[UniversalModelConverter.mxfp6MetadataPrefix + stem]
            guard tensor.dtype == .uint8 || entry != nil else { continue }
            guard let scales = weights[stem + ".scales"], let entry,
                  let meta = try? decoder.decode(MXFP6TensorMeta.self, from: Data(entry.utf8)),
                  meta.format == format.rawValue else {
                throw BasaltError.modelConfigurationInvalid(path: key, reason: "missing MXFP6 scales or invalid descriptor")
            }
            if let experts = meta.experts {
                _ = try flattened3DBuffers(
                    packed: tensor, scales: scales, shape: [experts, meta.rows, meta.cols], format: format
                )
            } else {
                try MXFP6MetalKernels.validateBuffers(
                    MXFP6Buffers(packed: tensor, scales: scales, rows: meta.rows, cols: meta.cols, format: format)
                )
            }
        }
    }

    private static func flattened3DBuffers(
        packed: MLXArray, scales: MLXArray, shape: [Int], format: MXFP6Format
    ) throws(MXFP6Error) -> MXFP6Buffers {
        guard shape.count == 3 else {
            throw .invalidDimensions(rows: shape.first ?? 0, cols: shape.last ?? 0)
        }
        let (experts, rows, cols) = (shape[0], shape[1], shape[2])
        let (flatRows, rowOverflow) = experts.multipliedReportingOverflow(by: rows)
        let (_, elemOverflow) = flatRows.multipliedReportingOverflow(by: cols)
        guard experts > 0, rows > 0, cols > 0, cols.isMultiple(of: MXFP6Constants.blockSize),
              !rowOverflow, !elemOverflow else {
            throw .invalidDimensions(rows: rows, cols: cols)
        }
        let packedCols = (cols / MXFP6Constants.elementsPerPack) * MXFP6Constants.bytesPerPack
        let scaleCols = cols / MXFP6Constants.blockSize
        guard packed.dtype == .uint8, packed.shape == [experts, rows, packedCols] else {
            throw .invalidPackedSize(expected: flatRows * packedCols, actual: packed.size)
        }
        guard scales.dtype == .uint8, scales.shape == [experts, rows, scaleCols] else {
            throw .invalidScaleSize(expected: flatRows * scaleCols, actual: scales.size)
        }
        let buffers = MXFP6Buffers(
            packed: packed.reshaped([flatRows, packedCols]),
            scales: scales.reshaped([flatRows, scaleCols]),
            rows: flatRows, cols: cols, format: format
        )
        try MXFP6MetalKernels.validateBuffers(buffers)
        return buffers
    }

    private static func hasPackedWeight(_ key: String, weights: [String: MLXArray]) -> Bool {
        weights[String(key.dropLast(".scales".count)) + ".weight"]?.dtype == .uint8
    }
}

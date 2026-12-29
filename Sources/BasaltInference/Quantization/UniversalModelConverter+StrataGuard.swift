import BasaltCore
import Foundation
import MLX

package enum StrataSKTensorFilter: Sendable {
    package static let superblockAlignment = 256

    package static let excludedSubstrings: [String] = [
        "embed",
        "lm_head",
        "norm",
        "layernorm",
        "router",
        "vision",
        "visual",
        "audio",
        "engram",
        "hc_",
    ]

    package static let excludedExactSegments: Set<Substring> = [
        "gate",
    ]

    package static func isExcluded(key: String) -> Bool {
        guard !key.isEmpty else { return true }
        let lower = key.lowercased()
        let clean = lower.hasSuffix(".weight") ? String(lower.dropLast(".weight".count)) : lower
        if MACaQRefiner.isExcludedTargetPath(key) || MACaQRefiner.isExcludedTargetPath(clean) {
            return true
        }
        let segments = clean.split(separator: ".")
        guard !segments.isEmpty else { return true }
        return segments.contains { segment in
            excludedExactSegments.contains(segment)
                || excludedSubstrings.contains(where: { segment.contains($0) })
        }
    }

    package static func shouldQuantize(key: String, shape: [Int], dtype: DType) -> Bool {
        guard shape.count == 2,
              shape[0] > 0,
              shape[1] > 0,
              shape[1].isMultiple(of: superblockAlignment),
              dtype.isFloatingPoint,
              !isExcluded(key: key)
        else {
            return false
        }
        return WeightConverter.isLinearPath(key, rank: shape.count)
    }

    package static func shouldQuantize(key: String, tensor: MLXArray) -> Bool {
        shouldQuantize(key: key, shape: tensor.shape, dtype: tensor.dtype)
    }
}

package enum StrataSKConfigSanitizer: Sendable {
    private static let extraStaleConfigKeys: [String] = [
        "fp8_quantization",
        "mxfp6_quantization",
        "hifloat4_quantization",
        "strata_sk",
    ]

    package static var staleConfigKeys: [String] {
        var keys = UniversalSourceReader.customConfigKeys
        for key in extraStaleConfigKeys where !keys.contains(key) {
            keys.append(key)
        }
        return keys
    }

    package static func stripStaleQuantizationKeys(from config: [String: Any]) -> [String: Any] {
        var cleaned = config
        if (cleaned["model_type"] as? String) == PrismHadamard.modelType,
           let prism = cleaned["prism_hadamard"] as? [String: Any],
           let baseType = prism["base_model_type"] as? String {
            cleaned["model_type"] = baseType
        }
        let staleKeys = staleConfigKeys
        for key in staleKeys {
            cleaned[key] = nil
        }
        if var textConfig = cleaned["text_config"] as? [String: Any] {
            for key in staleKeys {
                textConfig[key] = nil
            }
            cleaned["text_config"] = textConfig
        }
        return cleaned
    }

    package static func buildStrataConfig(
        from sourceConfig: [String: Any],
        bpw: Double,
        fwhtBlock: Int = 128
    ) -> [String: Any] {
        var cleaned = stripStaleQuantizationKeys(from: sourceConfig)
        let code = StrataSKContainerFile.selectSKCode(forBPW: bpw)
        let metadata: [String: Any] = [
            "quant_method": "strata-sk",
            "mode": "strata-sk",
            "bpw": bpw,
            "sk_code": StrataSKContainerFile.formatName(for: code),
            "fwht_block": fwhtBlock,
        ]
        cleaned["quantization_config"] = metadata
        return cleaned
    }

    package static func sanitizeConfigData(
        _ data: Data,
        bpw: Double,
        fwhtBlock: Int = 128
    ) throws(BasaltError) -> Data {
        guard bpw.isFinite, bpw > 0 else {
            throw .invalidRequestStructure(details: "strata-sk: bpw must be finite and positive, got \(bpw)")
        }
        guard fwhtBlock > 0 else {
            throw .invalidRequestStructure(details: "strata-sk: fwht_block must be positive, got \(fwhtBlock)")
        }
        let parsed: Any
        do {
            parsed = try JSONSerialization.jsonObject(with: data)
        } catch {
            throw .modelConfigurationInvalid(
                path: "config.json",
                reason: "strata-sk: failed to parse config.json: \(error.localizedDescription)"
            )
        }
        guard let sourceConfig = parsed as? [String: Any] else {
            throw .modelConfigurationInvalid(
                path: "config.json",
                reason: "strata-sk: config.json root must be a JSON object"
            )
        }
        let sanitized = buildStrataConfig(from: sourceConfig, bpw: bpw, fwhtBlock: fwhtBlock)
        guard JSONSerialization.isValidJSONObject(sanitized) else {
            throw .modelConfigurationInvalid(
                path: "config.json",
                reason: "strata-sk: sanitized config is not a valid JSON object"
            )
        }
        do {
            return try JSONSerialization.data(withJSONObject: sanitized, options: [.prettyPrinted, .sortedKeys])
        } catch {
            throw .modelConfigurationInvalid(
                path: "config.json",
                reason: "strata-sk: failed to encode sanitized config.json: \(error.localizedDescription)"
            )
        }
    }
}

package enum StrataSKWeightValidator: Sendable {
    package static let forbiddenQuantizedSuffixes: [String] = [
        ".scales",
        ".biases",
        ".qweight",
        ".qzeros",
        ".weight_scale",
        ".weight_scale_inv",
        ".global_scale",
        ".absmax",
        ".quant_map",
    ]

    package static let allowedIntegerBufferLeaves: Set<Substring> = [
        "position_ids",
        "token_type_ids",
        "num_batches_tracked",
    ]

    package static func validateTensor(
        key: String,
        dtype: DType,
        shape: [Int]
    ) throws(BasaltError) {
        guard !key.isEmpty else {
            throw .modelConfigurationInvalid(path: key, reason: "Strata-SK rejects empty tensor key")
        }
        let lower = key.lowercased()
        if let suffix = forbiddenQuantizedSuffixes.first(where: { lower.hasSuffix($0) }) {
            throw .modelConfigurationInvalid(
                path: key,
                reason: "Strata-SK requires canonical dense weights; raw quantized companion '\(suffix)' cannot bypass staging"
            )
        }
        guard shape.allSatisfy({ $0 > 0 }) else {
            throw .modelConfigurationInvalid(
                path: key,
                reason: "Strata-SK requires positive tensor dimensions, got \(shape)"
            )
        }
        guard !dtype.isFloatingPoint else { return }
        let leaf = lower.split(separator: ".").last
        let isAllowedIntegerDType = dtype == .int32 || dtype == .int64
        guard let leaf, isAllowedIntegerDType, allowedIntegerBufferLeaves.contains(leaf) else {
            throw .modelConfigurationInvalid(
                path: key,
                reason: "Strata-SK rejects raw non-floating-point packed tensor (\(dtype)); canonical staging must dequantize source weights first"
            )
        }
    }

    package static func validateTensor(key: String, tensor: MLXArray) throws(BasaltError) {
        try validateTensor(key: key, dtype: tensor.dtype, shape: tensor.shape)
    }

    package static func validateShard(_ arrays: [String: MLXArray]) throws(BasaltError) {
        for key in arrays.keys.sorted() {
            guard let tensor = arrays[key] else { continue }
            try validateTensor(key: key, tensor: tensor)
        }
    }
}

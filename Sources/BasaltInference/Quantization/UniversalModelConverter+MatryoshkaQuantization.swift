import BasaltCore
import Foundation
import MLX

struct MatryoshkaQuantSpec: Equatable, Sendable {
    let bits: Int
    let groupSize: Int
    let mode: String

    static func defaultGroupSize(for mode: String) -> Int {
        switch mode {
        case "mxfp4": 32
        case "nvfp4": 16
        default: 64
        }
    }
}

enum MatryoshkaLayerQuantOverride: Equatable, Sendable {
    case skip
    case quantize(MatryoshkaQuantSpec)
}

struct ParsedMatryoshkaQuantSection: Sendable {
    let global: MatryoshkaQuantSpec?
    let overrides: [String: MatryoshkaLayerQuantOverride]

    func effectiveSpec(for layerPrefix: String) -> MatryoshkaQuantSpec? {
        for candidate in LayerPathCandidates.candidates(for: layerPrefix) {
            if let matched = overrides[candidate] {
                switch matched {
                case .skip:
                    return nil
                case .quantize(let spec):
                    return spec
                }
            }
        }
        return global
    }
}

struct MatryoshkaParsedQuantMetadata {
    let parsed: [String: ParsedMatryoshkaQuantSection]
    let raw: [String: [String: Any]]
}

extension UniversalModelConverter {
    private static let supportedMatryoshkaQuantModes: Set<String> = ["affine", "mxfp4", "nvfp4"]
    private static let supportedMatryoshkaQuantMethods: Set<String> = ["mlx", "affine", "mxfp4", "nvfp4"]
    private static let supportedMatryoshkaQuantBits: Set<Int> = [2, 3, 4, 5, 6, 8]
    private static let quantSectionScalarKeys: Set<String> = [
        "bits",
        "group_size",
        "mode",
        "quant_method",
        "quantization_mode",
        "linear_class",
    ]

    static func parseMatryoshkaQuantizationMetadata(
        from rawJSON: [String: Any],
        configPath: String
    ) throws(BasaltError) -> MatryoshkaParsedQuantMetadata {
        var parsed: [String: ParsedMatryoshkaQuantSection] = [:]
        var raw: [String: [String: Any]] = [:]
        for key in ["quantization", "quantization_config"] {
            guard let sectionAny = rawJSON[key] else { continue }
            guard let dict = sectionAny as? [String: Any] else {
                throw .modelConfigurationInvalid(path: configPath, reason: "Expected dictionary for \(key).")
            }
            guard !dict.isEmpty else {
                throw .modelConfigurationInvalid(path: configPath, reason: "Quantization section '\(key)' cannot be empty.")
            }
            parsed[key] = try parseQuantizationSection(dict, path: "\(configPath):\(key)")
            raw[key] = dict
        }
        return MatryoshkaParsedQuantMetadata(parsed: parsed, raw: raw)
    }

    private static func parseQuantizationSection(
        _ section: [String: Any],
        path: String
    ) throws(BasaltError) -> ParsedMatryoshkaQuantSection {
        try validateSectionScalarMetadata(section, path: path)
        let global = try parseOptionalQuantSpec(section, path: path)
        var overrides: [String: MatryoshkaLayerQuantOverride] = [:]
        for (entryKey, value) in section where !quantSectionScalarKeys.contains(entryKey) {
            let overridePath = "\(path):\(entryKey)"
            if let boolFlag = parseStrictJSONBool(value) {
                if !boolFlag { overrides[entryKey] = .skip }
            } else if let nested = value as? [String: Any] {
                guard !nested.isEmpty else {
                    throw .modelConfigurationInvalid(
                        path: overridePath,
                        reason: "Per-layer quantization override '\(entryKey)' cannot be empty."
                    )
                }
                guard let spec = try parseOptionalQuantSpec(nested, path: overridePath) else {
                    throw .modelConfigurationInvalid(
                        path: overridePath,
                        reason: "Per-layer quantization override '\(entryKey)' requires integer bits."
                    )
                }
                overrides[entryKey] = .quantize(spec)
            } else if isLikelyLayerOverrideKey(entryKey) {
                throw .modelConfigurationInvalid(
                    path: overridePath,
                    reason: "Expected dictionary or boolean for per-layer quantization override '\(entryKey)'."
                )
            }
        }
        guard global != nil || !overrides.isEmpty else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "Quantization metadata must define valid bits or per-layer overrides."
            )
        }
        return ParsedMatryoshkaQuantSection(global: global, overrides: overrides)
    }

    private static func validateSectionScalarMetadata(
        _ section: [String: Any],
        path: String
    ) throws(BasaltError) {
        if let rawQMode = section["quantization_mode"] {
            let qMode = try parseStrictJSONString(rawQMode, field: "quantization_mode", path: path)
            guard supportedMatryoshkaQuantModes.contains(qMode) else {
                throw .modelConfigurationInvalid(path: path, reason: "Unsupported Matryoshka quantization mode '\(qMode)'.")
            }
        }
        if let rawLinearClass = section["linear_class"] {
            _ = try parseStrictJSONString(rawLinearClass, field: "linear_class", path: path)
        }
    }
}

extension UniversalModelConverter {
    private static func parseOptionalQuantSpec(
        _ dict: [String: Any],
        path: String
    ) throws(BasaltError) -> MatryoshkaQuantSpec? {
        if let rawMethod = dict["quant_method"] {
            let method = try parseStrictJSONString(rawMethod, field: "quant_method", path: path)
            guard supportedMatryoshkaQuantMethods.contains(method) else {
                throw .modelConfigurationInvalid(path: path, reason: "Unsupported Matryoshka quantization quant_method '\(method)'.")
            }
        }
        let parsedMode: String?
        if let rawMode = dict["mode"] {
            let mode = try parseStrictJSONString(rawMode, field: "mode", path: path)
            guard supportedMatryoshkaQuantModes.contains(mode) else {
                throw .modelConfigurationInvalid(path: path, reason: "Unsupported Matryoshka quantization mode '\(mode)'.")
            }
            parsedMode = mode
        } else {
            parsedMode = nil
        }
        let parsedGroupSize: Int?
        if let rawGS = dict["group_size"] {
            let gs = try parseStrictJSONInt(rawGS, field: "group_size", path: path)
            guard gs > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "Invalid Matryoshka quantization group_size \(gs).")
            }
            parsedGroupSize = gs
        } else {
            parsedGroupSize = nil
        }
        guard let rawBits = dict["bits"] else { return nil }
        let bits = try parseStrictJSONInt(rawBits, field: "bits", path: path)
        guard supportedMatryoshkaQuantBits.contains(bits) else {
            throw .modelConfigurationInvalid(path: path, reason: "Unsupported Matryoshka quantization bits \(bits).")
        }
        let mode = parsedMode ?? "affine"
        let groupSize = parsedGroupSize ?? MatryoshkaQuantSpec.defaultGroupSize(for: mode)
        let spec = MatryoshkaQuantSpec(bits: bits, groupSize: groupSize, mode: mode)
        try validateQuantSpecCombination(spec, path: path)
        return spec
    }

    private static func validateQuantSpecCombination(
        _ spec: MatryoshkaQuantSpec,
        path: String
    ) throws(BasaltError) {
        switch spec.mode {
        case "affine":
            return
        case "mxfp4":
            guard spec.bits == 4, spec.groupSize == 32 else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "Matryoshka mxfp4 quantization requires bits=4 and group_size=32."
                )
            }
        case "nvfp4":
            guard spec.bits == 4, spec.groupSize == 16 else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "Matryoshka nvfp4 quantization requires bits=4 and group_size=16."
                )
            }
        default:
            throw .modelConfigurationInvalid(path: path, reason: "Unsupported Matryoshka quantization mode '\(spec.mode)'.")
        }
    }

    private static func parseStrictJSONInt(
        _ raw: Any,
        field: String,
        path: String
    ) throws(BasaltError) -> Int {
        guard let number = raw as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID()
        else {
            throw .modelConfigurationInvalid(path: path, reason: "Expected integer for Matryoshka quantization \(field).")
        }
        let doubleValue = number.doubleValue
        let intValue = number.intValue
        guard doubleValue.isFinite, Double(intValue) == doubleValue else {
            throw .modelConfigurationInvalid(path: path, reason: "Expected integer for Matryoshka quantization \(field).")
        }
        return intValue
    }

    private static func parseStrictJSONString(
        _ raw: Any,
        field: String,
        path: String
    ) throws(BasaltError) -> String {
        guard let str = raw as? String, !str.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "Expected non-empty string for Matryoshka quantization \(field).")
        }
        return str.lowercased()
    }

    private static func parseStrictJSONBool(_ raw: Any) -> Bool? {
        guard let number = raw as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() else {
            return nil
        }
        return number.boolValue
    }

    private static func isLikelyLayerOverrideKey(_ key: String) -> Bool {
        key.contains("layers.") || key.hasSuffix("_proj") || key.hasSuffix("embed_tokens") || key == "lm_head"
    }
}

extension UniversalModelConverter {
    static func validateAndFilterMatryoshkaQuantMetadata(
        _ metadata: MatryoshkaParsedQuantMetadata,
        sourceWeights: [String: MLXArray],
        extractedWeights: [String: MLXArray],
        childConfig: MatFormerConfiguration,
        configPath: String
    ) throws(BasaltError) -> [String: Any] {
        let packedPrefixes = try collectRetainedPackedPrefixes(in: extractedWeights)
        if packedPrefixes.isEmpty {
            let sourceHasPacked = sourceWeights.keys.contains { $0.hasSuffix(".scales") }
            if !metadata.parsed.isEmpty && !sourceHasPacked {
                throw .modelConfigurationInvalid(
                    path: configPath,
                    reason: "Quantization metadata is present in config.json but source weights contain no packed layers."
                )
            }
            return [:]
        }
        guard !metadata.parsed.isEmpty else {
            throw .modelConfigurationInvalid(
                path: configPath,
                reason: "Quantized Matryoshka weights require valid quantization metadata in config.json."
            )
        }
        for (sectionKey, section) in metadata.parsed.sorted(by: { $0.key < $1.key }) {
            for prefix in packedPrefixes {
                guard let spec = section.effectiveSpec(for: prefix) else {
                    throw .modelConfigurationInvalid(
                        path: "\(configPath):\(sectionKey)",
                        reason: "No effective quantization specification for retained packed layer '\(prefix)'."
                    )
                }
                try validatePackedTensorLayout(
                    prefix: prefix,
                    spec: spec,
                    weights: extractedWeights,
                    childConfig: childConfig
                )
            }
        }
        return filterChildQuantMetadata(rawSections: metadata.raw, retainedLayers: childConfig.numHiddenLayers)
    }

    private static func filterChildQuantMetadata(
        rawSections: [String: [String: Any]],
        retainedLayers: Int
    ) -> [String: Any] {
        var filtered: [String: Any] = [:]
        for (sectionKey, rawSection) in rawSections {
            var kept: [String: Any] = [:]
            for (entryKey, value) in rawSection {
                if let layerIdx = parseQuantLayerIndex(from: entryKey), layerIdx >= retainedLayers {
                    continue
                }
                kept[entryKey] = value
            }
            filtered[sectionKey] = kept
        }
        return filtered
    }

    private static func collectRetainedPackedPrefixes(
        in weights: [String: MLXArray]
    ) throws(BasaltError) -> [String] {
        var prefixes: Set<String> = []
        for key in weights.keys where key.hasSuffix(".scales") {
            prefixes.insert(String(key.dropLast(".scales".count)))
        }
        for (key, tensor) in weights {
            if key.hasSuffix(".biases") {
                let prefix = String(key.dropLast(".biases".count))
                guard prefixes.contains(prefix) else {
                    throw .modelConfigurationInvalid(path: prefix, reason: "Orphan quantization biases without scales for '\(prefix)'.")
                }
            } else if key.hasSuffix(".global_scale") {
                let prefix = String(key.dropLast(".global_scale".count))
                guard prefixes.contains(prefix) else {
                    throw .modelConfigurationInvalid(path: prefix, reason: "Orphan quantization global_scale without scales for '\(prefix)'.")
                }
            } else if key.hasSuffix(".weight"), tensor.dtype == .uint32 {
                let prefix = String(key.dropLast(".weight".count))
                guard prefixes.contains(prefix) else {
                    throw .modelConfigurationInvalid(path: prefix, reason: "Packed uint32 weight without scales for '\(prefix)'.")
                }
            }
        }
        return prefixes.sorted()
    }

    private static func parseQuantLayerIndex(from key: String) -> Int? {
        guard let range = key.range(of: "layers.") else { return nil }
        let rest = key[range.upperBound...]
        let token = rest.split(separator: ".", maxSplits: 1).first ?? rest
        return Int(token)
    }
}

extension UniversalModelConverter {
    private static func validatePackedTensorLayout(
        prefix: String,
        spec: MatryoshkaQuantSpec,
        weights: [String: MLXArray],
        childConfig: MatFormerConfiguration
    ) throws(BasaltError) {
        guard let w = weights["\(prefix).weight"],
              let s = weights["\(prefix).scales"],
              w.dtype == .uint32,
              w.ndim == 2,
              s.ndim == 2,
              w.dim(0) > 0,
              w.dim(1) > 0,
              s.dim(1) > 0,
              w.dim(0) == s.dim(0)
        else {
            throw .modelConfigurationInvalid(path: prefix, reason: "Invalid packed quantization tensors for '\(prefix)'.")
        }
        if let dims = try expectedChildLinearDimensions(for: prefix, config: childConfig) {
            let packedBits = dims.inWidth.multipliedReportingOverflow(by: spec.bits)
            guard !packedBits.overflow,
                  w.dim(0) == dims.outWidth,
                  dims.inWidth % spec.groupSize == 0,
                  s.dim(1) == dims.inWidth / spec.groupSize,
                  packedBits.partialValue % 32 == 0,
                  w.dim(1) == packedBits.partialValue / 32
            else {
                throw .modelConfigurationInvalid(
                    path: prefix,
                    reason: "Packed layout for '\(prefix)' mismatches quantization spec (mode=\(spec.mode), bits=\(spec.bits), group_size=\(spec.groupSize))."
                )
            }
        } else if !matchesFallbackPackedWidth(weightCols: w.dim(1), scaleCols: s.dim(1), spec: spec) {
            throw .modelConfigurationInvalid(
                path: prefix,
                reason: "Packed layout for '\(prefix)' mismatches quantization spec (mode=\(spec.mode), bits=\(spec.bits), group_size=\(spec.groupSize))."
            )
        }
        try validatePackedAuxiliaryTensors(prefix: prefix, spec: spec, scalesShape: s.shape, weights: weights)
    }

    static func matchesFallbackPackedWidth(
        weightCols: Int,
        scaleCols: Int,
        spec: MatryoshkaQuantSpec
    ) -> Bool {
        guard weightCols > 0, scaleCols > 0, spec.groupSize > 0, spec.bits > 0 else {
            return false
        }
        let lhs = weightCols.multipliedReportingOverflow(by: 32)
        let unpackedWidth = scaleCols.multipliedReportingOverflow(by: spec.groupSize)
        let rhs = unpackedWidth.partialValue.multipliedReportingOverflow(by: spec.bits)
        return !lhs.overflow && !unpackedWidth.overflow && !rhs.overflow && lhs.partialValue == rhs.partialValue
    }

    private static func validatePackedAuxiliaryTensors(
        prefix: String,
        spec: MatryoshkaQuantSpec,
        scalesShape: [Int],
        weights: [String: MLXArray]
    ) throws(BasaltError) {
        let biases = weights["\(prefix).biases"]
        let hasGlobalScale = weights["\(prefix).global_scale"] != nil
        switch spec.mode {
        case "affine":
            guard let biases, biases.shape == scalesShape, !hasGlobalScale else {
                throw .modelConfigurationInvalid(
                    path: prefix,
                    reason: "Affine packed layer '\(prefix)' requires matching biases and no global_scale."
                )
            }
        case "mxfp4":
            guard biases == nil, !hasGlobalScale else {
                throw .modelConfigurationInvalid(
                    path: prefix,
                    reason: "mxfp4 packed layer '\(prefix)' must not contain biases or global_scale."
                )
            }
        case "nvfp4":
            guard biases == nil else {
                throw .modelConfigurationInvalid(
                    path: prefix,
                    reason: "nvfp4 packed layer '\(prefix)' must not contain biases."
                )
            }
        default:
            throw .modelConfigurationInvalid(path: prefix, reason: "Unsupported Matryoshka quantization mode '\(spec.mode)'.")
        }
    }

    private static func expectedChildLinearDimensions(
        for prefix: String,
        config: MatFormerConfiguration
    ) throws(BasaltError) -> (inWidth: Int, outWidth: Int)? {
        let headDim = config.resolvedHeadDim
        let (qWidth, qOverflow) = config.numAttentionHeads.multipliedReportingOverflow(by: headDim)
        let (kvWidth, kvOverflow) = config.numKeyValueHeads.multipliedReportingOverflow(by: headDim)
        guard !qOverflow, !kvOverflow else {
            throw .modelConfigurationInvalid(
                path: prefix,
                reason: "MatFormer attention projection dimensions overflow Int for '\(prefix)'."
            )
        }
        if prefix == "model.embed_tokens" || prefix == "embed_tokens" || prefix == "lm_head" {
            return (config.hiddenSize, config.vocabSize)
        }
        if prefix.hasSuffix(".self_attn.q_proj") {
            return (config.hiddenSize, qWidth)
        }
        if prefix.hasSuffix(".self_attn.k_proj") || prefix.hasSuffix(".self_attn.v_proj") {
            return (config.hiddenSize, kvWidth)
        }
        if prefix.hasSuffix(".self_attn.o_proj") {
            return (qWidth, config.hiddenSize)
        }
        if prefix.hasSuffix(".gate_proj") || prefix.hasSuffix(".up_proj") {
            return (config.hiddenSize, config.intermediateSize)
        }
        if prefix.hasSuffix(".down_proj") {
            return (config.intermediateSize, config.hiddenSize)
        }
        return nil
    }
}

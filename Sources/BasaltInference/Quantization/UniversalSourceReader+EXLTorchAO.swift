import BasaltCore
import Foundation
import MLX

extension UniversalSourceReader {
    private static let extendedQuantPrefixes = [
        "exl2:", "exl3:", "torchao:", "smoothquant:", "fbgemm_fp8:",
    ]

    private static let extendedQuantMethods: Set<String> = [
        "exl2", "exllamav2", "exl3", "exllamav3",
        "torchao", "smoothquant", "smooth_quant", "w8a8",
        "fbgemm_fp8", "fbgemm-fp8",
    ]

    static func isExtendedQuantFormat(_ format: String) -> Bool {
        extendedQuantPrefixes.contains { format.hasPrefix($0) }
    }

    static func isExtendedQuantConfig(_ quant: [String: Any]) -> Bool {
        let method = ((quant["quant_method"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if extendedQuantMethods.contains(method) { return true }
        guard method.isEmpty else { return false }
        let nested = quant["quant_type"] as? [String: Any]
        let rawType = ((nested?["_type"] as? String) ?? (nested?["type"] as? String) ?? (quant["quant_type"] as? String) ?? (quant["_type"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return rawType.contains("int4_weight_only") || rawType.contains("int4wo") || rawType.contains("int4weightonly")
            || rawType.contains("int8_dynamic_activation_int8_weight") || rawType.contains("int8da8w")
            || rawType.contains("int8dynamicactivationint8weight")
            || rawType.contains("int8_weight_only") || rawType.contains("int8wo") || rawType.contains("int8weightonly")
            || rawType.contains("float8_weight_only") || rawType.contains("fp8wo") || rawType.contains("float8weightonly")
    }

    static func detectExtendedOrThetaOrDense(
        _ rootJSON: [String: Any],
        at directory: URL,
        bytes: Int64
    ) throws(BasaltError) -> DetectedSourceCheckpoint {
        if let textCfg = rootJSON["text_config"] as? [String: Any],
           let textQuant = textCfg["quantization_config"] as? [String: Any] {
            return try detectStandardQuant(textQuant, json: rootJSON, at: directory, bytes: bytes)
        }
        let fallback = try detectThetaOrMagentaOrDense(rootJSON, at: directory, bytes: bytes)
        if !fallback.requiresCanonicalDecode,
           fallback.format.hasPrefix("dense:"),
           let tensorDetected = detectExtendedQuantFromTensors(at: directory, rootJSON: rootJSON, bytes: bytes) {
            return tensorDetected
        }
        return fallback
    }

    static func detectExtendedQuantFromTensors(
        at directory: URL,
        rootJSON: [String: Any],
        bytes: Int64
    ) -> DetectedSourceCheckpoint? {
        let names = shardNames(in: directory)
        guard !names.isEmpty else { return nil }
        let dtypes = collectSafetensorsTensorDTypes(in: directory, shardNames: names)
        guard !dtypes.isEmpty else { return nil }
        if let detected = try? ExtendedExternalQuantDetector.detect(json: [:], tensorNames: Array(dtypes.keys)) {
            return DetectedSourceCheckpoint(
                format: detected.detectedFormatLabel,
                effectiveBPW: extendedEffectiveBPW(detected),
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        if rootJSON[StaticW4A8NativeLoader.configKey] == nil, isInferredSmoothQuantHeader(dtypes) {
            return DetectedSourceCheckpoint(
                format: "smoothquant:w8a8",
                effectiveBPW: 8.0,
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        return nil
    }

    package static func collectSafetensorsTensorDTypes(in directory: URL, shardNames: [String]) -> [String: String] {
        var dtypes: [String: String] = [:]
        let fm = FileManager.default
        for name in shardNames {
            let url = directory.appending(component: name).resolvingSymlinksInPath()
            let size = (try? fm.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: url, fileSize: size) else { continue }
            for (key, info) in header.tensors {
                dtypes[key] = info.dtype
            }
        }
        return dtypes
    }

    static func isInferredSmoothQuantHeader(_ tensorDTypes: [String: String]) -> Bool {
        tensorDTypes.keys.contains { $0.hasSuffix(".act_scales") }
            && tensorDTypes.contains { $0.key.hasSuffix(".weight") && $0.value.uppercased() == "I8" }
    }

    private static func extendedEffectiveBPW(_ format: ExtendedExternalQuantFormat) -> Double {
        switch format {
        case .exl2(let cfg): cfg.bits
        case .exl3(let cfg): cfg.bits
        case .torchAO(let cfg): cfg.variant == .int4WeightOnly ? 4.0 + 32.0 / Double(max(1, cfg.groupSize)) : 8.0
        case .smoothQuant(let cfg): Double(cfg.bits)
        case .fbgemmFP8: 8.0
        }
    }
}

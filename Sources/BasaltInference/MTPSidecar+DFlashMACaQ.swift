import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension DFlashSidecarAdapter {
    private static let dflashPathPrefixes = ["draft_model.", "model.", "dflash."]
    private static let dflashPathAliases: [(old: String, new: String)] = [
        ("context_projection", "fc"),
        ("context_norm", "hidden_norm"),
        ("output_norm", "norm"),
    ]

    static func normalizeDFlashPath(_ raw: String) -> String? {
        var key = raw
        for prefix in dflashPathPrefixes where key.hasPrefix(prefix) {
            key = String(key.dropFirst(prefix.count))
            break
        }
        for alias in dflashPathAliases {
            if key == alias.old {
                key = alias.new
                break
            }
            if key.hasPrefix(alias.old + ".") {
                key = alias.new + key.dropFirst(alias.old.count)
                break
            }
        }
        if key.isEmpty || key == "confidence_head" || key.hasPrefix("confidence_head.") {
            return nil
        }
        return key
    }

    static func normalizeMACaQModules(
        _ modules: [String: MACaQLayerSpec]
    ) throws(MTPSidecarError) -> [String: MACaQLayerSpec] {
        var normalized: [String: MACaQLayerSpec] = [:]
        normalized.reserveCapacity(modules.count)
        for (raw, spec) in modules.sorted(by: { $0.key < $1.key }) {
            guard let path = normalizeDFlashPath(raw) else {
                throw .malformed("MACaQ manifest contains unsupported DFlash module path \(raw)")
            }
            guard normalized[path] == nil else {
                throw .malformed("MACaQ manifest has colliding DFlash module path \(path)")
            }
            normalized[path] = spec
        }
        return normalized
    }
}

extension DFlashSidecarAdapter {
    func sanitizeChecked(weights: [String: MLXArray]) throws(MTPSidecarError) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (raw, value) in weights.sorted(by: { $0.key < $1.key }) {
            guard let normalized = Self.normalizeDFlashPath(raw) else { continue }
            guard out[normalized] == nil else {
                throw .malformed("Duplicate canonical DFlash tensor key \(normalized) from \(raw)")
            }
            out[normalized] = value
        }
        return out
    }

    static func validateMACaQSpecAndDTypes(
        path: String,
        spec: MACaQLayerSpec,
        weights: [String: MLXArray]
    ) throws(MTPSidecarError) {
        guard let qMode = QuantizationMode(rawValue: spec.mode) else {
            throw .malformed("Unsupported DFlash MACaQ mode \(spec.mode) at \(path)")
        }
        let floating: Set<DType> = [.bfloat16, .float16, .float32]
        guard let preScale = weights["\(path).pre_scale"], floating.contains(preScale.dtype) else {
            throw .malformed("Invalid or missing floating .pre_scale dtype at \(path)")
        }
        guard let packed = weights["\(path).weight"], packed.dtype == .uint32 else {
            throw .malformed("Invalid or missing uint32 packed weight at \(path)")
        }
        guard let scales = weights["\(path).scales"] else {
            throw .malformed("Missing .scales tensor at \(path)")
        }
        if let declared = spec.scaleDType, "\(scales.dtype)" != declared {
            throw .malformed("MACaQ scale_dtype \(declared) mismatches tensor dtype \(scales.dtype) at \(path)")
        }
        switch qMode {
        case .affine:
            guard floating.contains(scales.dtype) else {
                throw .malformed("Invalid affine .scales dtype \(scales.dtype) at \(path)")
            }
            guard let biases = weights["\(path).biases"], floating.contains(biases.dtype) else {
                throw .malformed("Invalid or missing affine .biases dtype at \(path)")
            }
        case .mxfp4, .mxfp8:
            guard scales.dtype == .uint8, weights["\(path).biases"] == nil else {
                throw .malformed("Invalid \(spec.mode) aux tensor dtype or unexpected .biases at \(path)")
            }
        default:
            throw .malformed("Unsupported DFlash MACaQ mode \(spec.mode) at \(path)")
        }
    }

    static func preScaleModulePaths(in weights: [String: MLXArray]) -> Set<String> {
        let suffix = ".pre_scale"
        var paths: Set<String> = []
        for key in weights.keys where key.hasSuffix(suffix) {
            paths.insert(String(key.dropLast(suffix.count)))
        }
        return paths
    }

    func applyDraftWeights(
        _ weights: [String: MLXArray],
        manifest: MACaQNativeLoader.Manifest?,
        to draft: DFlash2DraftModel,
        quantizeUnquantized: Bool,
        config: DFlash2Config
    ) throws {
        try MTPSidecar.validateQuantizedWeights(in: draft, weights: weights)
        let preScalePaths = Self.preScaleModulePaths(in: weights)
        if let manifest {
            let normalized = try Self.normalizeMACaQModules(manifest.modules)
            let manifestPaths = Set(normalized.keys)
            if manifestPaths != preScalePaths {
                let missing = preScalePaths.subtracting(manifestPaths).sorted()
                let unexpected = manifestPaths.subtracting(preScalePaths).sorted()
                throw MTPSidecarError.malformed(
                    "MACaQ manifest mismatch with .pre_scale weights (missing=\(missing), unexpected=\(unexpected))"
                )
            }
            for (path, spec) in normalized.sorted(by: { $0.key < $1.key }) {
                try Self.validateMACaQSpecAndDTypes(path: path, spec: spec, weights: weights)
            }
            try MACaQNativeLoader.install(normalized, in: draft)
        } else if !preScalePaths.isEmpty {
            throw MTPSidecarError.malformed(
                "DFlash checkpoint contains .pre_scale weights without a valid macaq_quantization manifest"
            )
        }
        FlintModel.quantizeModulesMatchingPackedWeights(in: draft, weights: weights)
        try draft.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        if manifest == nil, quantizeUnquantized, !weights.keys.contains(where: { $0.hasSuffix(".scales") }) {
            _ = draft.quantizeDraftLayersAtLoad(
                bits: config.loadTimeQuantBits ?? 4,
                groupSize: config.loadTimeQuantGroupSize
            )
        }
    }
}

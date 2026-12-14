import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

enum DeepseekV4FP4ScaleFormat: Sendable, Equatable {
    case auto
    case ue8m0
    case e4m3
    case float
}

extension DeepseekV4Checkpoint {
    private static let visionPrefixMap: [(from: String, to: String)] = [
        ("model.vision_tower.vision_model.", "vision_tower."),
        ("vision_tower.vision_model.", "vision_tower."),
        ("model.vision_tower.", "vision_tower."),
        ("vision_tower.", "vision_tower."),
        ("model.visual.", "vision_tower."),
        ("visual.", "vision_tower."),
        ("vision_model.", "vision_tower."),
        ("vision_projector.0.", "vision_tower.projector.norm."),
        ("vision_projector.1.", "vision_tower.projector.fc1."),
        ("vision_projector.3.", "vision_tower.projector.fc2."),
        ("vision_projector.", "vision_tower.projector."),
        ("multi_modal_projector.linear_1.", "vision_tower.projector.fc1."),
        ("multi_modal_projector.linear_2.", "vision_tower.projector.fc2."),
        ("multi_modal_projector.", "vision_tower.projector."),
    ]

    static func isIgnoredRawKey(_ key: String, config: DeepseekV4Configuration) -> Bool {
        if key.contains("rotary_emb.inv_freq") || key == "position_ids" || key.hasSuffix(".position_ids") {
            return true
        }
        if config.visionConfig == nil && isVisionKey(key) {
            return true
        }
        return config.numNextnPredictLayers == 0 && (key.hasPrefix("mtp.") || key.contains(".mtp.") || key.contains("nextn_predict"))
    }

    static func canonicalizeKey(_ rawKey: String, config: DeepseekV4Configuration) -> String {
        if config.visionConfig != nil, let visionKey = canonicalizeVisionKey(rawKey) {
            return visionKey
        }
        var key = rawKey
        if key.hasPrefix("language_model.lm_head.") {
            key = "lm_head." + key.dropFirst("language_model.lm_head.".count)
        } else if key.hasPrefix("language_model.model.") {
            key = "model." + key.dropFirst("language_model.model.".count)
        } else if key.hasPrefix("language_model.") {
            key = "model." + key.dropFirst("language_model.".count)
        } else if !key.hasPrefix("model."), !key.hasPrefix("lm_head."), !key.hasPrefix("mtp.") {
            key = "model." + key
        }
        key = key.replacingOccurrences(of: "model.word_embeddings.", with: "model.embed_tokens.")
            .replacingOccurrences(of: ".mlp.shared_expert.", with: ".mlp.shared_experts.")
            .replacingOccurrences(of: ".mlp.gate.expert_bias", with: ".mlp.gate.e_score_correction_bias")
            .replacingOccurrences(of: ".mlp.expert_bias", with: ".mlp.gate.e_score_correction_bias")
        return remapMTPKey(key, config: config)
    }

    static func shouldDropCanonical(_ key: String, config: DeepseekV4Configuration) -> Bool {
        if config.tieWordEmbeddings && key.hasPrefix("lm_head.") { return true }
        if !config.usesExpertBias && key.hasSuffix(".mlp.gate.e_score_correction_bias") { return true }
        let parts = key.split(separator: ".", maxSplits: 3)
        if parts.count >= 3, parts[0] == "model", parts[1] == "layers", let idx = Int(parts[2]) {
            if idx >= config.numHiddenLayers { return true }
            if config.isHashRoutedLayer(idx) && key.contains(".mlp.gate.") { return true }
        }
        return false
    }

    private static func isVisionKey(_ key: String) -> Bool {
        if key.contains(".vision_tower.") || key.contains(".visual.") { return true }
        return visionPrefixMap.contains { key.hasPrefix($0.from) }
    }

    private static func canonicalizeVisionKey(_ rawKey: String) -> String? {
        for entry in visionPrefixMap where rawKey.hasPrefix(entry.from) {
            return entry.to + rawKey.dropFirst(entry.from.count)
        }
        return nil
    }

    private static func remapMTPKey(_ key: String, config: DeepseekV4Configuration) -> String {
        var out = key
        if out.hasPrefix("mtp.") {
            out = out.replacingOccurrences(of: "mtp.pre_fc_norm_embedding.", with: "mtp.enorm.")
                .replacingOccurrences(of: "mtp.pre_fc_norm_hidden.", with: "mtp.hnorm.")
                .replacingOccurrences(of: "mtp.fc.", with: "mtp.eh_proj.")
                .replacingOccurrences(of: "mtp.shared_head.norm.", with: "mtp.norm.")
        }
        let parts = out.split(separator: ".", maxSplits: 3)
        guard parts.count == 4, parts[0] == "model", parts[1] == "layers", let idx = Int(parts[2]),
              idx >= config.numHiddenLayers, idx < config.numHiddenLayers + config.numNextnPredictLayers else { return out }
        return "mtp.layers.\(idx - config.numHiddenLayers).\(parts[3])"
    }
}

extension DeepseekV4Checkpoint {
    fileprivate struct FP4Candidate {
        let stem: String
        let scaleKey: String
        let weightKey: String
        let weight: MLXArray
        let scale: MLXArray
        let globalScale: MLXArray?
    }

    static let fp4E2M1LUT: [Float] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]

    private static let fp4ScaleSuffixes = [".weight_scale", ".weight_scale_inv", ".scales"]

    static func dequantizeFP4BlockTensor(
        _ weight: MLXArray,
        scales: MLXArray,
        globalScale: MLXArray? = nil,
        scaleFormat: DeepseekV4FP4ScaleFormat = .auto,
        blockSize: Int? = nil,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.dtype == .uint8, weight.ndim >= 2, scales.ndim == weight.ndim else {
            throw .modelConfigurationInvalid(
                path: "fp4",
                reason: "FP4 dequant requires uint8 >=2D weight \(weight.shape) and matching-rank scales \(scales.shape)"
            )
        }
        let lead = Array(weight.shape.dropLast(2))
        let scaleLead = Array(scales.shape.dropLast(2))
        let (outRows, packedCols, scaleCols) = (weight.dim(-2), weight.dim(-1), scales.dim(-1))
        let unpackedCols = packedCols * 2
        guard lead == scaleLead, scales.dim(-2) == outRows, packedCols > 0, scaleCols > 0 else {
            throw .modelConfigurationInvalid(
                path: "fp4",
                reason: "FP4 shape mismatch: weight \(weight.shape) vs scales \(scales.shape)"
            )
        }
        let resolvedBlock = try resolveExplicitBlockSize(blockSize, unpackedCols: unpackedCols, scaleCols: scaleCols)
        let raw = weight.asType(.uint32)
        let nibbles = stacked([raw & UInt32(0x0F), (raw >> UInt32(4)) & UInt32(0x0F)], axis: -1)
            .reshaped(lead + [outRows, unpackedCols])
        let values = MLXArray(fp4E2M1LUT, [16]).take(nibbles.asType(.int32), axis: 0)
        let decodedScales = try decodeFP4Scales(scales, format: scaleFormat, hasGlobalScale: globalScale != nil)
        var expanded = repeated(decodedScales, count: resolvedBlock, axis: -1)
        if expanded.dim(-1) > unpackedCols {
            expanded = expanded[.ellipsis, ..<unpackedCols]
        }
        var dense = values * expanded
        if let globalScale {
            dense = dense * reshapeGlobalScale(globalScale, for: dense)
        }
        return dense.asType(dtype)
    }

    static func dequantizeFP4Experts(
        _ out: inout [String: MLXArray],
        config: DeepseekV4Configuration,
        targetDType: DType? = nil
    ) {
        let computeDType = targetDType ?? resolveTargetComputeDType(in: out, config: config)
        for key in Array(out.keys).sorted() {
            guard let candidate = fp4Candidate(forScaleKey: key, in: out),
                  let spec = resolveFP4Spec(candidate, config: config),
                  let decoded = try? dequantizeFP4BlockTensor(
                      candidate.weight,
                      scales: candidate.scale,
                      globalScale: candidate.globalScale,
                      scaleFormat: spec.format,
                      blockSize: spec.blockSize,
                      dtype: computeDType
                  ) else {
                continue
            }
            out[candidate.weightKey] = decoded
            out.removeValue(forKey: candidate.scaleKey)
            out.removeValue(forKey: candidate.stem + ".global_scale")
            out.removeValue(forKey: candidate.stem + ".weight_scale_2")
        }
    }

    private static func fp4Candidate(forScaleKey key: String, in out: [String: MLXArray]) -> FP4Candidate? {
        guard let suffix = fp4ScaleSuffixes.first(where: { key.hasSuffix($0) }),
              let scale = out[key] else { return nil }
        let stem = String(key.dropLast(suffix.count))
        guard out[stem + ".biases"] == nil else { return nil }
        let weightKey = out[stem + ".weight"] != nil ? (stem + ".weight") : stem
        guard let weight = out[weightKey], weight.dtype == .uint8,
              weight.ndim >= 2, scale.ndim == weight.ndim,
              Array(weight.shape.dropLast(2)) == Array(scale.shape.dropLast(2)),
              scale.dim(-2) == weight.dim(-2) else { return nil }
        let globalScale = out[stem + ".global_scale"] ?? out[stem + ".weight_scale_2"]
        return FP4Candidate(stem: stem, scaleKey: key, weightKey: weightKey, weight: weight, scale: scale, globalScale: globalScale)
    }

    private static func resolveFP4Spec(
        _ c: FP4Candidate,
        config: DeepseekV4Configuration
    ) -> (blockSize: Int, format: DeepseekV4FP4ScaleFormat)? {
        guard !isExplicitFP8BlockMatch(c, config: config) else { return nil }
        let unpackedCols = c.weight.dim(-1) * 2
        let scaleCols = c.scale.dim(-1)
        let blockSize: Int?
        if scaleCols > 0, unpackedCols.isMultiple(of: scaleCols) {
            let ratio = unpackedCols / scaleCols
            blockSize = (ratio == 16 || ratio == 32) ? ratio : nil
        } else if let cfgGroup = config.quantization?.groupSize, (cfgGroup == 16 || cfgGroup == 32),
                  scaleCols == (unpackedCols + cfgGroup - 1) / cfgGroup,
                  (c.globalScale != nil || isFP4Configured(stem: c.stem, config: config) || c.scaleKey.hasSuffix(".weight_scale")) {
            blockSize = cfgGroup
        } else {
            blockSize = nil
        }
        guard let resolvedBlock = blockSize else { return nil }
        let format: DeepseekV4FP4ScaleFormat
        if c.scale.dtype.isFloatingPoint {
            format = .float
        } else if c.scale.dtype == .uint8 {
            format = (c.globalScale != nil || isNVFP4Configured(stem: c.stem, config: config)) ? .e4m3 : .ue8m0
        } else {
            return nil
        }
        return (resolvedBlock, format)
    }
}

extension DeepseekV4Checkpoint {
    fileprivate static func resolveExplicitBlockSize(
        _ blockSize: Int?,
        unpackedCols: Int,
        scaleCols: Int
    ) throws(BasaltError) -> Int {
        if let blockSize {
            guard blockSize > 0, scaleCols * blockSize >= unpackedCols else {
                throw .modelConfigurationInvalid(
                    path: "fp4",
                    reason: "FP4 scales cols \(scaleCols) * blockSize \(blockSize) < unpacked cols \(unpackedCols)"
                )
            }
            return blockSize
        }
        guard unpackedCols.isMultiple(of: scaleCols) else {
            throw .modelConfigurationInvalid(
                path: "fp4",
                reason: "FP4 unpacked cols \(unpackedCols) not divisible by scale cols \(scaleCols)"
            )
        }
        return unpackedCols / scaleCols
    }

    fileprivate static func decodeFP4Scales(
        _ scales: MLXArray,
        format: DeepseekV4FP4ScaleFormat,
        hasGlobalScale: Bool
    ) throws(BasaltError) -> MLXArray {
        if scales.dtype.isFloatingPoint || format == .float {
            return scales.asType(.float32)
        }
        guard scales.dtype == .uint8 else {
            throw .modelConfigurationInvalid(path: "fp4", reason: "unsupported FP4 scale dtype \(scales.dtype)")
        }
        switch format {
        case .e4m3:
            return fromFP8(scales, dtype: .float32)
        case .ue8m0:
            return decodeUE8M0(scales)
        case .auto:
            return hasGlobalScale ? fromFP8(scales, dtype: .float32) : decodeUE8M0(scales)
        case .float:
            return scales.asType(.float32)
        }
    }

    private static func decodeUE8M0(_ scales: MLXArray) -> MLXArray {
        let rawExp = scales.asType(.float32)
        return MLX.where(rawExp .== Float(255), MLXArray(Float.nan), pow(Float(2.0), rawExp - Float(127.0)))
    }

    fileprivate static func reshapeGlobalScale(_ globalScale: MLXArray, for dense: MLXArray) -> MLXArray {
        if globalScale.size == 1 { return globalScale.asType(.float32).reshaped([]) }
        if dense.ndim >= 3, globalScale.ndim >= 1, globalScale.dim(0) == dense.dim(0),
           globalScale.shape.dropFirst().allSatisfy({ $0 == 1 }) {
            return globalScale.asType(.float32).reshaped([dense.dim(0)] + Array(repeating: 1, count: dense.ndim - 1))
        }
        return globalScale.asType(.float32)
    }

    fileprivate static func isExplicitFP8BlockMatch(_ c: FP4Candidate, config: DeepseekV4Configuration) -> Bool {
        guard c.scaleKey.hasSuffix(".weight_scale_inv"), c.globalScale == nil else { return false }
        let qMode = config.quantization?.mode.lowercased()
        guard qMode == "fp8" || qMode == "mxfp8" || config.quantization?.bits == 8 else { return false }
        if isExpertStem(c.stem), isFP4DType(config.expertDType) { return false }
        let (br, bc) = config.quantization?.resolvedBlockSize ?? (128, 128)
        let (m, n) = (c.weight.dim(-2), c.weight.dim(-1))
        let (sm, sn) = (c.scale.dim(-2), c.scale.dim(-1))
        return sm * br >= m && (sm - 1) * br < m && sn * bc >= n && (sn - 1) * bc < n
    }

    private static func isExpertStem(_ stem: String) -> Bool {
        stem.contains(".experts.") || stem.contains(".switch_mlp.")
    }

    private static func isFP4DType(_ name: String?) -> Bool {
        guard let lower = name?.lowercased() else { return false }
        return lower == "mxfp4" || lower == "nvfp4" || lower == "fp4"
    }

    fileprivate static func isFP4Configured(stem: String, config: DeepseekV4Configuration) -> Bool {
        if isFP4DType(config.quantization?.mode) { return true }
        return isExpertStem(stem) && isFP4DType(config.expertDType)
    }

    fileprivate static func isNVFP4Configured(stem: String, config: DeepseekV4Configuration) -> Bool {
        if config.quantization?.mode.lowercased() == "nvfp4" { return true }
        return isExpertStem(stem) && config.expertDType?.lowercased() == "nvfp4"
    }

    static func dequantizeFP8Blocks(_ out: inout [String: MLXArray], config: DeepseekV4Configuration) {
        let blockSize = config.quantization?.resolvedBlockSize ?? (128, 128)
        let targetDType = preferredFloatDType(in: out)
        for scaleKey in Array(out.keys) where scaleKey.hasSuffix(".weight_scale_inv") {
            guard let scaleInv = out.removeValue(forKey: scaleKey) else { continue }
            let weightKey = String(scaleKey.dropLast(".weight_scale_inv".count)) + ".weight"
            guard let weight = out[weightKey],
                  let decoded = try? UniversalSourceReader.dequantizeHFMXFP8(
                      weight, scaleInv: scaleInv, blockSize: blockSize, dtype: targetDType
                  ) else {
                continue
            }
            out[weightKey] = decoded
        }
    }

    static func resolveTargetComputeDType(in weights: [String: MLXArray], config: DeepseekV4Configuration) -> DType {
        if let explicit = DeepseekV4Activation.resolveDType(config.expertDType) {
            return explicit
        }
        return preferredFloatDType(in: weights)
    }

    private static func preferredFloatDType(in weights: [String: MLXArray]) -> DType {
        if let embed = weights["model.embed_tokens.weight"], embed.dtype.isFloatingPoint {
            return embed.dtype
        }
        for (key, value) in weights where value.dtype.isFloatingPoint {
            if !key.hasSuffix(".global_scale") && !key.hasSuffix(".weight_scale_2")
                && !key.hasSuffix(".weight_scale") && !key.hasSuffix(".scales") {
                return value.dtype
            }
        }
        return .bfloat16
    }
}

extension DeepseekV4Model {
    static func registerVisionAliases() async {
        for type in supportedModelTypes {
            await VLMTypeRegistry.shared.registerModelType(type) { data in try DeepseekV4Model(configurationData: data) }
        }
    }
}

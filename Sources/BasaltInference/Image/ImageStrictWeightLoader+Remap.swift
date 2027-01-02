import Foundation
import MLX
import MLXNN
import BasaltCore

extension ImageStrictWeightLoader {
    package struct MLXQuantSpec {
        package let bits: Int
        package let groupSize: Int
        package let mode: QuantizationMode
    }

    static func collectScaleModulePaths(batches: [ComponentBatch]) -> Set<String> {
        var paths: Set<String> = []
        for batch in batches {
            for key in batch.tensors.keys where key.hasSuffix(".scales") {
                paths.insert(String(key.dropLast(".scales".count)))
                let remapped = remapDiffusersKey(key)
                if remapped.hasSuffix(".scales") {
                    paths.insert(String(remapped.dropLast(".scales".count)))
                }
            }
        }
        return paths
    }

    static func installQuantizationIfPresent(
        directory: URL,
        into module: Module,
        vaeModule: Module?,
        externalDecoderDirectory: URL?,
        scaleModulePaths: Set<String>
    ) throws(BasaltError) {
        let rootDirs = [directory.appending(component: "transformer"), directory]
        let rootHasMACaQ = try installMACaQManifestIfPresent(in: rootDirs, into: module)
        if !rootHasMACaQ {
            if let rootSpec = try readQuantizationSpec(in: rootDirs) {
                try applyMLXQuantization(
                    to: module,
                    spec: rootSpec,
                    scaleModulePaths: scaleModulePaths,
                    keyPrefix: "",
                    requiredPathPrefix: nil,
                    path: directory.path
                )
            }
            let textDirs = [
                directory.appending(component: "text_encoder"),
                directory.appending(component: "text_encoder_2"),
            ]
            for textDir in textDirs {
                if let textSpec = try readQuantizationSpec(in: [textDir]) {
                    try applyMLXQuantization(
                        to: module,
                        spec: textSpec,
                        scaleModulePaths: scaleModulePaths,
                        keyPrefix: "",
                        requiredPathPrefix: "text_enc.",
                        path: textDir.path
                    )
                }
            }
        }
        guard let vaeModule else { return }
        let vaeDirs: [URL] = if let externalDecoderDirectory {
            [externalDecoderDirectory.appending(component: "vae"), externalDecoderDirectory]
        } else {
            [directory.appending(component: "vae")]
        }
        let vaeHasMACaQ = try installMACaQManifestIfPresent(in: vaeDirs, into: vaeModule, stripPrefix: "vae.")
        if !vaeHasMACaQ, let vaeSpec = try readQuantizationSpec(in: vaeDirs) {
            try applyMLXQuantization(
                to: vaeModule,
                spec: vaeSpec,
                scaleModulePaths: scaleModulePaths,
                keyPrefix: "vae.",
                requiredPathPrefix: nil,
                path: directory.path
            )
        }
    }

    @discardableResult
    private static func installMACaQManifestIfPresent(
        in candidates: [URL],
        into module: Module,
        stripPrefix: String? = nil
    ) throws(BasaltError) -> Bool {
        for candidate in candidates {
            if let manifest = try MACaQNativeLoader.manifest(in: candidate) {
                let modules = try resolveMACaQModules(manifest.modules, stripPrefix: stripPrefix, path: candidate.path)
                try MACaQNativeLoader.install(modules, in: module)
                return true
            }
        }
        return false
    }
}

extension ImageStrictWeightLoader {
    private static func resolveMACaQModules(
        _ rawModules: [String: MACaQLayerSpec],
        stripPrefix: String?,
        path: String
    ) throws(BasaltError) -> [String: MACaQLayerSpec] {
        guard let stripPrefix else { return rawModules }
        var stripped: [String: MACaQLayerSpec] = [:]
        stripped.reserveCapacity(rawModules.count)
        for (key, spec) in rawModules {
            let clean = key.hasPrefix(stripPrefix) ? String(key.dropFirst(stripPrefix.count)) : key
            guard stripped[clean] == nil else {
                throw .weightsCorrupted(
                    path: path,
                    reason: "macaq: duplicate module '\(clean)' after stripping '\(stripPrefix)'"
                )
            }
            stripped[clean] = spec
        }
        return stripped
    }

    package static func readQuantizationSpec(in directories: [URL]) throws(BasaltError) -> MLXQuantSpec? {
        for dir in directories {
            let cfgURL = dir.appending(component: "config.json")
            guard let data = try? PosixIO.readRegularFile(path: cfgURL.path, maxBytes: 16 * 1024 * 1024, allowSymlinks: true),
                  let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  let quant = (json["quantization"] as? [String: Any]) ?? (json["quantization_config"] as? [String: Any]) else {
                continue
            }
            let hasMode = quant["mode"] != nil
            let hasBits = quant["bits"] != nil
            let hasGroup = quant["group_size"] != nil
            guard hasMode || hasBits || hasGroup else { continue }
            let mode = try parseStrictQuantMode(quant["mode"], path: cfgURL.path)
            let rawBits = try parseOptionalStrictInt(quant["bits"], field: "bits", path: cfgURL.path)
            let rawGroup = try parseOptionalStrictInt(quant["group_size"], field: "group_size", path: cfgURL.path)
            let defaultBits = mode == .mxfp8 ? 8 : 4
            let defaultGroup = switch mode {
            case .mxfp4, .mxfp8: 32
            case .nvfp4: 16
            case .affine: 64
            }
            return try validateMLXQuantSpec(
                mode: mode,
                bits: rawBits ?? defaultBits,
                groupSize: rawGroup ?? defaultGroup,
                path: cfgURL.path
            )
        }
        return nil
    }

    package static func validateMLXQuantSpec(
        mode: QuantizationMode,
        bits: Int,
        groupSize: Int,
        path: String
    ) throws(BasaltError) -> MLXQuantSpec {
        let valid: Bool
        switch mode {
        case .affine:
            valid = [32, 64, 128].contains(groupSize) && [1, 2, 3, 4, 5, 6, 8].contains(bits)
        case .mxfp4:
            valid = bits == 4 && groupSize == 32
        case .mxfp8:
            valid = bits == 8 && groupSize == 32
        case .nvfp4:
            valid = bits == 4 && groupSize == 16
        @unknown default:
            valid = false
        }
        guard valid else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "unsupported MLX quantization spec mode=\(mode) bits=\(bits) group_size=\(groupSize)"
            )
        }
        return MLXQuantSpec(bits: bits, groupSize: groupSize, mode: mode)
    }

    private static func parseStrictQuantMode(_ raw: Any?, path: String) throws(BasaltError) -> QuantizationMode {
        guard let raw else { return .affine }
        guard let text = raw as? String else {
            throw .modelConfigurationInvalid(path: path, reason: "quantization mode must be a string")
        }
        switch text.lowercased() {
        case "affine": return .affine
        case "mxfp4": return .mxfp4
        case "mxfp8": return .mxfp8
        case "nvfp4": return .nvfp4
        default:
            throw .modelConfigurationInvalid(path: path, reason: "unsupported MLX quantization mode '\(text)'")
        }
    }

    private static func parseOptionalStrictInt(
        _ raw: Any?,
        field: String,
        path: String
    ) throws(BasaltError) -> Int? {
        guard let raw else { return nil }
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else {
            throw .modelConfigurationInvalid(path: path, reason: "quantization \(field) must be an integer")
        }
        let d = num.doubleValue
        guard d.isFinite, d.rounded() == d, let exact = Int(exactly: d) else {
            throw .modelConfigurationInvalid(path: path, reason: "quantization \(field) must be an exact integer")
        }
        return exact
    }

    private static func applyMLXQuantization(
        to module: Module,
        spec: MLXQuantSpec,
        scaleModulePaths: Set<String>,
        keyPrefix: String,
        requiredPathPrefix: String?,
        path: String
    ) throws(BasaltError) {
        var updates: [(String, Module)] = []
        for (modPath, leaf) in module.leafModules().flattened() {
            guard type(of: leaf) == Linear.self, let lin = leaf as? Linear else { continue }
            guard lin.weight.dim(-1).isMultiple(of: spec.groupSize) else { continue }
            if let requiredPathPrefix, !modPath.hasPrefix(requiredPathPrefix) { continue }
            if !scaleModulePaths.isEmpty {
                let fullPath = keyPrefix.isEmpty ? modPath : (keyPrefix + modPath)
                guard scaleModulePaths.contains(fullPath) || scaleModulePaths.contains(modPath) else { continue }
            }
            updates.append((modPath, QuantizedLinear(lin, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode)))
        }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: module)
    }
}

extension ImageStrictWeightLoader {
    static func isIgnoredMetadataKey(_ key: String) -> Bool {
        key.hasSuffix(".position_ids")
            || key.hasSuffix(".inv_freq")
            || key == "encoder.embed_tokens.weight"
            || key.hasSuffix(".encoder.embed_tokens.weight")
            || key == "initted"
            || key == "step"
    }

    static func remapDiffusersKey(_ key: String) -> String {
        let prefixRules: [(from: String, to: String)] = [
            ("transformer_blocks.", "dual_blocks."),
            ("single_transformer_blocks.", "single_blocks."),
            ("x_embedder.", "patch_in."),
            ("pos_embed.proj.", "patch_in."),
            ("norm_out.", "final_norm."),
            ("proj_out.", "vel_head."),
            ("context_embedder.", "text_enc.txt_in."),
            ("text_enc.model.", "text_enc."),
            ("text_enc.clip.text_model.embeddings.", "text_enc.clip."),
            ("text_enc.clip.text_model.encoder.", "text_enc.clip."),
            ("text_enc.clip.text_model.", "text_enc.clip."),
            ("text_enc.t5.encoder.block.", "text_enc.t5.blocks."),
            ("text_enc.t5.encoder.", "text_enc.t5."),
            ("vae.encoder.conv_in.", "vae.enc_conv_in."),
            ("vae.encoder.down_blocks.", "vae.down_blocks."),
            ("vae.encoder.mid_block.resnets.0.", "vae.enc_mid_res1."),
            ("vae.encoder.mid_block.resnets.1.", "vae.enc_mid_res2."),
            ("vae.encoder.mid_block.attentions.0.", "vae.enc_mid_attn."),
            ("vae.encoder.conv_norm_out.", "vae.enc_norm_out."),
            ("vae.encoder.conv_out.", "vae.enc_conv_out."),
            ("vae.decoder.conv_in.", "vae.dec_conv_in."),
            ("vae.decoder.mid_block.resnets.0.", "vae.dec_mid_res1."),
            ("vae.decoder.mid_block.resnets.1.", "vae.dec_mid_res2."),
            ("vae.decoder.mid_block.attentions.0.", "vae.dec_mid_attn."),
            ("vae.decoder.up_blocks.", "vae.up_blocks."),
            ("vae.decoder.conv_norm_out.", "vae.dec_norm_out."),
            ("vae.decoder.conv_out.", "vae.dec_conv_out."),
        ]
        let subkeyRules: [(from: String, to: String)] = [
            (".self_attn.", "."),
            (".mlp.", "."),
            (".layer.0.SelfAttention.", "."),
            (".layer.0.layer_norm.", ".attn_norm."),
            (".layer.1.DenseReluDense.", "."),
            (".layer.1.layer_norm.", ".ff_norm."),
            (".downsamplers.0.conv.", ".downsample."),
            (".upsamplers.0.conv.", ".upsample."),
            (".attn.to_out.0.", ".attn.to_out."),
            (".to_out.0.", ".to_out."),
        ]
        var current = key
        for rule in prefixRules where current.hasPrefix(rule.from) {
            current = rule.to + current.dropFirst(rule.from.count)
        }
        for rule in subkeyRules where current.contains(rule.from) {
            current = current.replacingOccurrences(of: rule.from, with: rule.to)
        }
        return current
    }
}

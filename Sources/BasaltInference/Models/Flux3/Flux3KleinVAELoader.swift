import BasaltCore
import Foundation
import MLX
import MLXNN

package struct Flux3KleinVAELatentNorm {
    package let mean: MLXArray
    package let std: MLXArray
}

package enum Flux3KleinVAELoader {
    package static func loadVAEIfPresent(
        directory: URL,
        externalDecoderDirectory: URL?,
        modelConfig: Flux3KleinConfiguration
    ) throws(BasaltError) -> (vae: DiffusionAutoencoderKL, latentNorm: Flux3KleinVAELatentNorm?, loadedReal: Bool) {
        let latCh = max(4, modelConfig.inChannels / 4)
        let (configFromFile, bnEps) = readVAEConfigJSON(
            directory: directory,
            externalDecoderDirectory: externalDecoderDirectory,
            fallbackLatentChannels: latCh
        )
        guard let (rawVAE, vaePath) = try loadRawVAETensors(
            directory: directory,
            externalDecoderDirectory: externalDecoderDirectory
        ) else {
            let fallback = configFromFile ?? DiffusionVAEConfig.tiny(latentChannels: latCh, decoderChannels: 24)
            return (DiffusionAutoencoderKL(fallback), nil, false)
        }
        let isFlux2Or3 = rawVAE.keys.contains {
            $0.hasPrefix("bn.") || $0.hasPrefix("quant_conv.") || $0.hasPrefix("post_quant_conv.")
                || $0.hasPrefix("encoder.quant_conv.") || $0.hasPrefix("decoder.post_quant_conv.")
        }
        var cfg = configFromFile ?? inferFlux3VAEConfig(from: rawVAE, fallbackLatentChannels: latCh)
        if isFlux2Or3 {
            cfg.scalingFactor = 1.0
            cfg.shiftFactor = 0.0
            cfg.doubleZ = true
            cfg.useQuantConv = rawVAE["quant_conv.weight"] != nil || rawVAE["encoder.quant_conv.weight"] != nil
            cfg.usePostQuantConv = rawVAE["post_quant_conv.weight"] != nil || rawVAE["decoder.post_quant_conv.weight"] != nil
            cfg.asymmetricDownsamplePadding = true
        }
        let builtVAE = DiffusionAutoencoderKL(cfg)
        let latentNorm = try loadWeights(rawVAE, into: builtVAE, path: vaePath, bnEps: bnEps)
        return (builtVAE, latentNorm, true)
    }

    private static func loadRawVAETensors(
        directory: URL,
        externalDecoderDirectory: URL?
    ) throws(BasaltError) -> (tensors: [String: MLXArray], path: String)? {
        let dirCandidates = [
            externalDecoderDirectory?.appending(component: "vae"),
            externalDecoderDirectory,
            directory.appending(component: "vae"),
        ].compactMap { $0 }
        for dir in dirCandidates where MediaDiTStrictLoader.hasCheckpointFiles(in: dir) {
            let (raw, path) = try MediaDiTStrictLoader.loadDirectoryTensors(in: dir, tag: "flux3_klein.vae")
            return (raw, path)
        }
        let aeFiles = [
            externalDecoderDirectory?.appending(component: "ae.safetensors"),
            directory.appending(component: "ae.safetensors"),
        ].compactMap { $0 }
        for aeFile in aeFiles where ImageStrictWeightLoader.isRegularFile(aeFile) {
            do {
                let raw = try MLX.loadArrays(url: aeFile)
                return (raw, aeFile.path)
            } catch {
                throw .weightsCorrupted(path: aeFile.path, reason: "flux3_klein.vae: \(error.localizedDescription)")
            }
        }
        return nil
    }

    private static func loadWeights(
        _ rawVAE: [String: MLXArray],
        into vae: DiffusionAutoencoderKL,
        path: String,
        bnEps: Float
    ) throws(BasaltError) -> Flux3KleinVAELatentNorm? {
        let expected = Dictionary(uniqueKeysWithValues: vae.parameters().flattened())
        let numLevels = vae.config.blockOutChannels.count
        var remappedEntries: [(key: String, tensor: MLXArray)] = []
        remappedEntries.reserveCapacity(rawVAE.count)
        for (rawKey, tensor) in rawVAE where !rawKey.hasPrefix("bn.") {
            let localKey = mapVAEKey(rawKey, numLevels: numLevels)
            guard expected[localKey] != nil else { continue }
            remappedEntries.append((localKey, tensor))
        }
        let shouldTransposeConv2d = try inferConv2dTranspose(entries: remappedEntries, expected: expected, path: path)
        var mapped: [String: MLXArray] = [:]
        mapped.reserveCapacity(expected.count)
        for entry in remappedEntries {
            guard let target = expected[entry.key] else { continue }
            if let converted = convertTensor(
                entry.tensor,
                key: entry.key,
                target: target,
                transposeConv2d: shouldTransposeConv2d
            ) {
                mapped[entry.key] = converted
            }
        }
        fillOptionalConvBiases(expected: expected, mapped: &mapped)
        guard mapped.count == expected.count else {
            let missing = Set(expected.keys).subtracting(mapped.keys).sorted().prefix(6).joined(separator: ", ")
            throw .weightsCorrupted(
                path: path,
                reason: "flux3_klein.vae: parameter mismatch (loaded \(mapped.count)/\(expected.count), missing: [\(missing)])"
            )
        }
        do {
            try vae.update(parameters: ModuleParameters.unflattened(Array(mapped)), verify: .all)
        } catch {
            throw .weightsCorrupted(path: path, reason: "flux3_klein.vae: \(error.localizedDescription)")
        }
        eval(vae)
        guard let mean = rawVAE["bn.running_mean"], let variance = rawVAE["bn.running_var"] else {
            return nil
        }
        let meanArr = mean.asType(.float32).reshaped(1, 1, -1)
        let stdArr = sqrt(variance.asType(.float32) + bnEps).reshaped(1, 1, -1)
        eval(meanArr, stdArr)
        return Flux3KleinVAELatentNorm(mean: meanArr, std: stdArr)
    }
}

extension Flux3KleinVAELoader {
    package static func inferConv2dTranspose(
        entries: [(key: String, tensor: MLXArray)],
        expected: [String: MLXArray],
        path: String
    ) throws(BasaltError) -> Bool {
        var sawOHWI = false
        var sawOIHW = false
        for entry in entries {
            guard entry.key.hasSuffix(".weight"),
                  entry.tensor.ndim == 4,
                  let target = expected[entry.key],
                  target.ndim == 4 else {
                continue
            }
            let isOHWI = entry.tensor.shape == target.shape
            let isOIHW = [entry.tensor.dim(0), entry.tensor.dim(2), entry.tensor.dim(3), entry.tensor.dim(1)] == target.shape
            if isOHWI && !isOIHW { sawOHWI = true }
            if isOIHW && !isOHWI { sawOIHW = true }
        }
        if sawOHWI && sawOIHW {
            throw .weightsCorrupted(path: path, reason: "flux3_klein.vae: mixed Conv2d layouts (both OHWI and OIHW)")
        }
        return sawOIHW
    }

    private static func convertTensor(
        _ tensor: MLXArray,
        key: String,
        target: MLXArray,
        transposeConv2d: Bool
    ) -> MLXArray? {
        if target.ndim == 2 && tensor.ndim == 4 {
            let matchOIHW1x1 = tensor.shape == [target.dim(0), target.dim(1), 1, 1]
            let matchOHWI1x1 = tensor.shape == [target.dim(0), 1, 1, target.dim(1)]
            if matchOIHW1x1 || matchOHWI1x1 {
                let squeezed = tensor.reshaped(target.shape)
                return squeezed.dtype == target.dtype ? squeezed : squeezed.asType(target.dtype)
            }
        }
        if transposeConv2d, key.hasSuffix(".weight"), tensor.ndim == 4, target.ndim == 4,
           [tensor.dim(0), tensor.dim(2), tensor.dim(3), tensor.dim(1)] == target.shape {
            let nhwc = tensor.transposed(0, 2, 3, 1)
            return nhwc.dtype == target.dtype ? nhwc : nhwc.asType(target.dtype)
        }
        if tensor.shape == target.shape {
            return tensor.dtype == target.dtype ? tensor : tensor.asType(target.dtype)
        }
        return nil
    }

    private static func fillOptionalConvBiases(expected: [String: MLXArray], mapped: inout [String: MLXArray]) {
        for key in ["quant_conv.bias", "post_quant_conv.bias"] where expected[key] != nil && mapped[key] == nil {
            if let target = expected[key] {
                mapped[key] = MLXArray.zeros(target.shape, dtype: target.dtype)
            }
        }
    }

    package static func mapVAEKey(_ rawKey: String, numLevels: Int = 4) -> String {
        let bare = rawKey.hasPrefix("vae.") ? String(rawKey.dropFirst("vae.".count)) : rawKey
        if let bflMapped = mapBFLNativeVAEKey(bare, numLevels: numLevels) {
            return bflMapped
        }
        let remapped = ImageStrictWeightLoader.remapDiffusersKey("vae." + bare)
        return remapped.hasPrefix("vae.") ? String(remapped.dropFirst("vae.".count)) : remapped
    }

    private static func mapBFLNativeVAEKey(_ key: String, numLevels: Int) -> String? {
        let directPrefixes: [(String, String)] = [
            ("encoder.quant_conv.", "quant_conv."),
            ("decoder.post_quant_conv.", "post_quant_conv."),
            ("encoder.norm_out.", "enc_norm_out."),
            ("decoder.norm_out.", "dec_norm_out."),
            ("encoder.mid.block_1.", "enc_mid_res1."),
            ("encoder.mid.block_2.", "enc_mid_res2."),
            ("encoder.mid.attn_1.", "enc_mid_attn."),
            ("decoder.mid.block_1.", "dec_mid_res1."),
            ("decoder.mid.block_2.", "dec_mid_res2."),
            ("decoder.mid.attn_1.", "dec_mid_attn."),
        ]
        for (src, dst) in directPrefixes where key.hasPrefix(src) {
            return mapBFLSubkey(dst + key.dropFirst(src.count))
        }
        if key.hasPrefix("encoder.down.") {
            let tail = String(key.dropFirst("encoder.down.".count))
            return mapBFLBlockTail(tail, prefix: "down_blocks.", reverseLevel: nil)
        }
        if key.hasPrefix("decoder.up.") {
            let tail = String(key.dropFirst("decoder.up.".count))
            return mapBFLBlockTail(tail, prefix: "up_blocks.", reverseLevel: max(1, numLevels))
        }
        return nil
    }

    private static func mapBFLBlockTail(_ tail: String, prefix: String, reverseLevel: Int?) -> String? {
        let parts = tail.split(separator: ".", maxSplits: 1)
        guard parts.count == 2, let rawIdx = Int(parts[0]) else { return nil }
        let idx = reverseLevel.map { max(0, ($0 - 1) - rawIdx) } ?? rawIdx
        var rest = String(parts[1])
        rest = rest.replacingOccurrences(of: "block.", with: "resnets.")
        rest = rest.replacingOccurrences(of: "downsample.conv.", with: "downsample.")
        rest = rest.replacingOccurrences(of: "upsample.conv.", with: "upsample.")
        return mapBFLSubkey("\(prefix)\(idx).\(rest)")
    }

    private static func mapBFLSubkey(_ key: String) -> String {
        var current = key.replacingOccurrences(of: ".nin_shortcut.", with: ".conv_shortcut.")
        if current.hasPrefix("enc_mid_attn.") || current.hasPrefix("dec_mid_attn.") {
            let rules: [(String, String)] = [
                (".norm.", ".group_norm."),
                (".q.", ".to_q."),
                (".k.", ".to_k."),
                (".v.", ".to_v."),
                (".proj_out.", ".to_out."),
            ]
            for (src, dst) in rules {
                current = current.replacingOccurrences(of: src, with: dst)
            }
        }
        return current
    }
}

extension Flux3KleinVAELoader {
    private static func readVAEConfigJSON(
        directory: URL,
        externalDecoderDirectory: URL?,
        fallbackLatentChannels: Int
    ) -> (DiffusionVAEConfig?, Float) {
        let candidates: [(url: URL, root: URL)] = [
            externalDecoderDirectory.map { ($0.appending(component: "config.json"), $0) },
            externalDecoderDirectory.map { ($0.appending(path: "vae/config.json"), $0) },
            (directory.appending(path: "vae/config.json"), directory),
        ].compactMap { $0 }
        for (cfgURL, root) in candidates
            where Flux3KleinConfiguration.isContainedOrHubBlob(cfgURL, under: root)
                && ImageStrictWeightLoader.isRegularFile(cfgURL) {
            guard let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let blocks = json["block_out_channels"] as? [Int], blocks.count == 4 else {
                continue
            }
            var cfg = DiffusionVAEConfig(
                inChannels: json["in_channels"] as? Int ?? 3,
                outChannels: json["out_channels"] as? Int ?? 3,
                latentChannels: json["latent_channels"] as? Int ?? fallbackLatentChannels,
                blockOutChannels: blocks,
                layersPerBlock: json["layers_per_block"] as? Int ?? 2,
                normNumGroups: json["norm_num_groups"] as? Int ?? 32
            )
            let isDiffusersKL = (json["_class_name"] as? String)?.lowercased().contains("autoencoderkl") == true
                || json["up_block_types"] != nil
            if let explicitDoubleZ = json["double_z"] as? Bool {
                cfg.doubleZ = explicitDoubleZ
            } else if isDiffusersKL || json["use_quant_conv"] as? Bool == true {
                cfg.doubleZ = true
            }
            if let decLayers = json["decoder_layers_per_block"] as? Int, decLayers >= 1 {
                cfg.decoderLayersPerBlock = decLayers
            } else if isDiffusersKL {
                cfg.decoderLayersPerBlock = cfg.layersPerBlock + 1
            }
            let bnEps = (json["batch_norm_eps"] as? NSNumber)?.floatValue ?? 1e-4
            return (cfg, bnEps)
        }
        return (nil, 1e-4)
    }

    private static func inferFlux3VAEConfig(
        from rawVAE: [String: MLXArray],
        fallbackLatentChannels: Int
    ) -> DiffusionVAEConfig {
        let postQuant = rawVAE["post_quant_conv.weight"] ?? rawVAE["decoder.post_quant_conv.weight"]
        let latCh = postQuant?.dim(0) ?? fallbackLatentChannels
        var blocks: [Int] = []
        for idx in 0 ..< 4 {
            let w = rawVAE["encoder.down_blocks.\(idx).resnets.0.conv2.weight"]
                ?? rawVAE["encoder.down.\(idx).block.0.conv2.weight"]
            if let outCh = w?.dim(0) { blocks.append(outCh) }
        }
        let resolvedBlocks = blocks.count == 4 ? blocks : [128, 256, 512, 512]
        var encLayers = 0
        while rawVAE["encoder.down_blocks.0.resnets.\(encLayers).conv1.weight"] != nil
            || rawVAE["encoder.down.0.block.\(encLayers).conv1.weight"] != nil {
            encLayers += 1
        }
        let layersPerBlock = max(1, encLayers == 0 ? 2 : encLayers)
        var decLayers = 0
        while rawVAE["decoder.up_blocks.0.resnets.\(decLayers).conv1.weight"] != nil
            || rawVAE["decoder.up.3.block.\(decLayers).conv1.weight"] != nil {
            decLayers += 1
        }
        var cfg = DiffusionVAEConfig(
            inChannels: 3,
            outChannels: 3,
            latentChannels: latCh,
            blockOutChannels: resolvedBlocks,
            layersPerBlock: layersPerBlock,
            normNumGroups: DiffusionVAEConfig.resolvedGroupCount(for: resolvedBlocks[0], requested: 32)
        )
        cfg.doubleZ = true
        cfg.decoderLayersPerBlock = max(1, decLayers == 0 ? (layersPerBlock + 1) : decLayers)
        return cfg
    }
}

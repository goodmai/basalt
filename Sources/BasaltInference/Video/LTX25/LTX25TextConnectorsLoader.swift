import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum LTX25PathValidator {
    package static func isContainedRegularFile(_ url: URL, under root: URL) -> Bool {
        let resolved = url.resolvingSymlinksInPath().standardizedFileURL
        guard isRegularFile(resolved) else { return false }
        return isContainedPath(resolved.path, under: root)
    }

    package static func isContainedDirectory(_ url: URL, under root: URL) -> Bool {
        let resolved = url.resolvingSymlinksInPath().standardizedFileURL
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: resolved.path, isDirectory: &isDir), isDir.boolValue else {
            return false
        }
        return isContainedPath(resolved.path, under: root)
    }

    package static func isRegularFile(_ url: URL) -> Bool {
        let resolved = url.resolvingSymlinksInPath().standardizedFileURL
        guard let values = try? resolved.resourceValues(forKeys: [.isRegularFileKey]) else {
            return false
        }
        return values.isRegularFile == true
    }

    package static func isContainedPath(_ resolvedPath: String, under root: URL) -> Bool {
        let rootResolved = root.resolvingSymlinksInPath().standardizedFileURL.path
        if hasPathPrefix(resolvedPath, prefix: rootResolved) {
            return true
        }
        if let blobsRoot = hfBlobsRoot(for: root) {
            return hasPathPrefix(resolvedPath, prefix: blobsRoot)
        }
        return false
    }

    package static func readContainedData(
        at url: URL,
        under root: URL,
        maxBytes: Int = 64 * 1024 * 1024
    ) throws(BasaltError) -> Data {
        guard isContainedRegularFile(url, under: root) else {
            throw .modelConfigurationInvalid(path: url.path, reason: "file is missing, non-regular, or escapes allowed root")
        }
        let resolved = url.resolvingSymlinksInPath().standardizedFileURL
        if let attrs = try? FileManager.default.attributesOfItem(atPath: resolved.path),
           let size = (attrs[.size] as? NSNumber)?.intValue,
           size > maxBytes {
            throw .modelConfigurationInvalid(path: url.path, reason: "config file exceeds \(maxBytes) byte bound")
        }
        do {
            return try Data(contentsOf: resolved)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: error.localizedDescription)
        }
    }

    package static func logicalSafetensorsFiles(in directory: URL, under root: URL) -> [URL] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names
            .filter { !$0.hasPrefix(".") && URL(fileURLWithPath: $0).pathExtension.lowercased() == "safetensors" }
            .sorted()
            .map { directory.appending(component: $0) }
            .filter { isContainedRegularFile($0, under: root) }
    }

    private static func hfBlobsRoot(for root: URL) -> String? {
        let comps = root.standardizedFileURL.pathComponents
        guard let snapIdx = comps.lastIndex(of: "snapshots"), snapIdx >= 1 else {
            return nil
        }
        let repoComponents = comps[0 ..< snapIdx]
        var blobsURL = URL(fileURLWithPath: "/")
        for comp in repoComponents where comp != "/" {
            blobsURL.append(component: comp)
        }
        blobsURL.append(component: "blobs")
        return blobsURL.resolvingSymlinksInPath().standardizedFileURL.path
    }

    private static func hasPathPrefix(_ path: String, prefix: String) -> Bool {
        if path == prefix { return true }
        let normalized = prefix.hasSuffix("/") ? prefix : prefix + "/"
        return path.hasPrefix(normalized)
    }
}

package enum LTX25ConnectorKeySanitizer {
    private static let leadingPrefixes = [
        "model.diffusion_model.",
        "diffusion_model.",
        "connectors.",
        "transformer.",
    ]

    private static let connectorPrefixes = [
        "video_connector.",
        "audio_connector.",
        "video_embeddings_connector.",
        "audio_embeddings_connector.",
        "text_proj_in.",
        "video_text_proj_in.",
        "audio_text_proj_in.",
        "text_embedding_projection.",
    ]

    package static func isConnectorKey(_ raw: String) -> Bool {
        let stripped = stripLeadingPrefixes(raw)
        return connectorPrefixes.contains { stripped.hasPrefix($0) }
    }

    package static func sanitizeKey(_ raw: String) -> String {
        var key = stripLeadingPrefixes(raw)
        let replacements: [(String, String)] = [
            ("video_embeddings_connector.", "video_connector."),
            ("audio_embeddings_connector.", "audio_connector."),
            (".transformer_1d_blocks.", ".transformer_blocks."),
            ("text_embedding_projection.video_aggregate_embed.", "video_text_proj_in."),
            ("text_embedding_projection.audio_aggregate_embed.", "audio_text_proj_in."),
            ("text_embedding_projection.aggregate_embed.", "text_proj_in."),
            (".q_norm.", ".norm_q."),
            (".k_norm.", ".norm_k."),
        ]
        for (from, to) in replacements where key.contains(from) {
            key = key.replacingOccurrences(of: from, with: to)
        }
        return key
    }

    private static func stripLeadingPrefixes(_ raw: String) -> String {
        var key = raw
        var changed = true
        while changed {
            changed = false
            for prefix in leadingPrefixes where key.hasPrefix(prefix) {
                key = String(key.dropFirst(prefix.count))
                changed = true
                break
            }
        }
        return key
    }
}

package final class LTX25AggregateProjectionOnly: Module {
    package let captionChannels: Int
    package let factor: Int
    package let videoDim: Int
    package let audioDim: Int

    @ModuleInfo(key: "video_text_proj_in") var videoTextProjIn: Linear
    @ModuleInfo(key: "audio_text_proj_in") var audioTextProjIn: Linear

    package init(captionChannels: Int, factor: Int, videoDim: Int, audioDim: Int, bias: Bool) {
        self.captionChannels = captionChannels
        self.factor = factor
        self.videoDim = videoDim
        self.audioDim = audioDim
        let inDim = captionChannels * factor
        self._videoTextProjIn.wrappedValue = Linear(inDim, videoDim, bias: bias)
        self._audioTextProjIn.wrappedValue = Linear(inDim, audioDim, bias: bias)
        super.init()
        train(false)
    }

    package func project(_ states4D: MLXArray, attentionMask: MLXArray) -> (video: MLXArray, audio: MLXArray) {
        let b = states4D.dim(0)
        let l = states4D.dim(1)
        let normed = LTX25TextFeatureNorm.perTokenRMSNorm(states4D).reshaped(b, l, captionChannels * factor)
        let boolMask = (attentionMask .> Int32(0)).reshaped(b, l, 1)
        let masked = MLX.which(boolMask, normed, MLXArray.zeros(normed.shape, dtype: normed.dtype))
        let vScale = Float(sqrt(Double(videoDim) / Double(captionChannels)))
        let aScale = Float(sqrt(Double(audioDim) / Double(captionChannels)))
        let dtype = videoTextProjIn.weight.dtype.isFloatingPoint ? videoTextProjIn.weight.dtype : masked.dtype
        let vOut = videoTextProjIn((masked.asType(.float32) * vScale).asType(dtype))
        let aOut = audioTextProjIn((masked.asType(.float32) * aScale).asType(dtype))
        return (vOut, aOut)
    }
}

package enum LTX25TextConnectorsLoader {
    package static func load(from connectorsDir: URL, root: URL? = nil) throws(BasaltError) -> LTX25TextConnectors {
        let containmentRoot = root ?? connectorsDir
        let cfgURL = connectorsDir.appending(component: "config.json")
        let cfgData = try LTX25PathValidator.readContainedData(at: cfgURL, under: containmentRoot)
        guard let json = (try? JSONSerialization.jsonObject(with: cfgData)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: "invalid JSON in connectors/config.json")
        }
        let cfg = try LTX25TextConnectorsConfig.parse(json, path: cfgURL.path)
        let connectors = LTX25TextConnectors(cfg)
        let (rawTensors, sourcePath) = try MediaDiTStrictLoader.loadDirectoryTensors(
            in: connectorsDir,
            tag: "ltx_2_5.connectors"
        )
        let sanitized = sanitizeAll(rawTensors)
        try installQuantizationIfPresent(in: connectorsDir, model: connectors, sanitizedKeys: Set(sanitized.keys))
        let expected = Dictionary(connectors.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let filtered = sanitized.filter { expected[$0.key] != nil }
        try MediaDiTStrictLoader.applyStrictUpdate(
            expected: expected,
            sanitized: filtered,
            into: connectors,
            path: sourcePath,
            tag: "ltx_2_5.connectors"
        )
        return connectors
    }

    package static func loadAggregateOnlyIfPresent(
        from rawTensors: [String: MLXArray],
        sourcePath: String,
        captionChannels: Int,
        factor: Int
    ) throws(BasaltError) -> LTX25AggregateProjectionOnly? {
        let sanitized = sanitizeAll(rawTensors)
        guard let vWeight = sanitized["video_text_proj_in.weight"],
              let aWeight = sanitized["audio_text_proj_in.weight"] else {
            return nil
        }
        let expectedIn = captionChannels * factor
        guard vWeight.ndim == 2, aWeight.ndim == 2,
              vWeight.dim(1) == expectedIn, aWeight.dim(1) == expectedIn else {
            throw .weightsCorrupted(
                path: sourcePath,
                reason: "ltx_2_5.aggregate_embed: input dim mismatch (expected \(expectedIn))"
            )
        }
        let hasBias = sanitized["video_text_proj_in.bias"] != nil && sanitized["audio_text_proj_in.bias"] != nil
        let proj = LTX25AggregateProjectionOnly(
            captionChannels: captionChannels,
            factor: factor,
            videoDim: vWeight.dim(0),
            audioDim: aWeight.dim(0),
            bias: hasBias
        )
        let expected = Dictionary(proj.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let filtered = sanitized.filter { expected[$0.key] != nil }
        try MediaDiTStrictLoader.applyStrictUpdate(
            expected: expected,
            sanitized: filtered,
            into: proj,
            path: sourcePath,
            tag: "ltx_2_5.aggregate_embed"
        )
        return proj
    }

    private static func sanitizeAll(_ raw: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(raw.count)
        for (rawKey, tensor) in raw where LTX25ConnectorKeySanitizer.isConnectorKey(rawKey) {
            out[LTX25ConnectorKeySanitizer.sanitizeKey(rawKey)] = tensor
        }
        return out
    }

    private static func installQuantizationIfPresent(
        in directory: URL,
        model: LTX25TextConnectors,
        sanitizedKeys: Set<String>
    ) throws(BasaltError) {
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        if let manifest = try MACaQNativeLoader.manifest(in: directory) {
            var mapped: [String: MACaQLayerSpec] = [:]
            for (rawPath, spec) in manifest.modules {
                let clean = LTX25ConnectorKeySanitizer.sanitizeKey(rawPath)
                if let target = named[clean], target is Linear || target is SwitchLinear {
                    mapped[clean] = spec
                }
            }
            if !mapped.isEmpty {
                try MACaQNativeLoader.install(mapped, in: model)
            }
        }
        let cfgURL = directory.appending(component: "config.json")
        guard LTX25PathValidator.isRegularFile(cfgURL),
              let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
              var json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              json["quantization"] != nil || json["quantization_config"] != nil else {
            return
        }
        if json["model_type"] == nil { json["model_type"] = "ltx2_connectors" }
        guard let patchedData = try? JSONSerialization.data(withJSONObject: json),
              let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: patchedData),
              let perLayer = base.perLayerQuantization else {
            return
        }
        let scaleKeys = Set(sanitizedKeys.filter { $0.hasSuffix(".scales") })
        let globalScaleKeys = Set(sanitizedKeys.filter { $0.hasSuffix(".global_scale") })
        try MACaQNativeLoader.installUntouchedQuantized(
            perLayer: perLayer,
            scaleKeys: scaleKeys,
            globalScaleKeys: globalScaleKeys,
            in: model
        )
    }
}

extension LTX25TextConnectors {
    package func callAsFunction(
        _ textHiddenStates: MLXArray,
        attentionMask: MLXArray,
        scaleFactor: Float = 8.0
    ) throws(BasaltError) -> (video: MLXArray, audio: MLXArray, binaryMask: MLXArray) {
        let states4D = try reshapeHiddenStates4D(textHiddenStates)
        let (vProj, aProj) = try projectHiddenStates(states4D, attentionMask: attentionMask, scaleFactor: scaleFactor)
        let (vOut, outMask) = try videoConnector(vProj, binaryMask: attentionMask)
        let maskedVideo = vOut * outMask.expandedDimensions(axis: -1).asType(vOut.dtype)
        let (aOut, _) = try audioConnector(aProj, binaryMask: attentionMask)
        return (maskedVideo, aOut, outMask)
    }

    private func reshapeHiddenStates4D(_ states: MLXArray) throws(BasaltError) -> MLXArray {
        if states.ndim == 4 {
            guard states.dim(2) == config.captionChannels, states.dim(3) == config.textProjInFactor else {
                throw .invalidRequestStructure(
                    details: "ltx_2_5.connectors: expected [B, L, \(config.captionChannels), \(config.textProjInFactor)], got \(states.shape)"
                )
            }
            return states
        }
        guard states.ndim == 3, states.dim(2) == config.textEncoderDim else {
            throw .invalidRequestStructure(
                details: "ltx_2_5.connectors: expected 3D/4D hidden states with dim \(config.textEncoderDim), got \(states.shape)"
            )
        }
        return states.reshaped(states.dim(0), states.dim(1), config.captionChannels, config.textProjInFactor)
    }

    private func projectHiddenStates(
        _ states4D: MLXArray,
        attentionMask: MLXArray,
        scaleFactor: Float
    ) throws(BasaltError) -> (video: MLXArray, audio: MLXArray) {
        if config.perModalityProjections {
            guard let vLinear = videoTextProjIn, let aLinear = audioTextProjIn else {
                throw .inferenceError("ltx_2_5.connectors: missing per-modality text projections")
            }
            let b = states4D.dim(0)
            let l = states4D.dim(1)
            let normed = LTX25TextFeatureNorm.perTokenRMSNorm(states4D, eps: config.normEps)
                .reshaped(b, l, config.textEncoderDim)
            let boolMask = (attentionMask .> Int32(0)).reshaped(b, l, 1)
            let masked = MLX.which(boolMask, normed, MLXArray.zeros(normed.shape, dtype: normed.dtype))
            let vScale = Float(sqrt(Double(config.videoHiddenDim) / Double(config.captionChannels)))
            let aScale = Float(sqrt(Double(config.audioHiddenDim) / Double(config.captionChannels)))
            let targetDType = vLinear.weight.dtype.isFloatingPoint ? vLinear.weight.dtype : masked.dtype
            let vIn = (masked.asType(.float32) * vScale).asType(targetDType)
            let aIn = (masked.asType(.float32) * aScale).asType(targetDType)
            return (vLinear(vIn), aLinear(aIn))
        }
        guard let sharedLinear = textProjIn else {
            throw .inferenceError("ltx_2_5.connectors: missing shared text_proj_in")
        }
        let normed = LTX25TextFeatureNorm.perLayerMaskedMeanNorm(
            states4D,
            attentionMask: attentionMask,
            scaleFactor: scaleFactor,
            eps: config.normEps
        )
        let targetDType = sharedLinear.weight.dtype.isFloatingPoint ? sharedLinear.weight.dtype : normed.dtype
        let projected = sharedLinear(normed.asType(targetDType))
        return (projected, projected)
    }
}

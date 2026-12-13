import BasaltCore
import Foundation
import MLX
@_spi(GemmaEncoder) import MLXLLM
import MLXLMCommon
import MLXNN
import Tokenizers

package enum LTX25TextEncoderSource: Sendable, Equatable {
    case directory(URL)
    case singleFile(URL, root: URL)

    package var path: String {
        switch self {
        case .directory(let url): url.path
        case .singleFile(let url, _): url.path
        }
    }
}

package struct LTX25ConditioningPlan: Sendable, Equatable {
    package var textEncoder: LTX25TextEncoderSource?
    package var connectorsDirectory: URL?
    package var tokenizerDirectory: URL?
}

package struct LTX25Gemma4Metadata: Sendable, Equatable {
    package var hiddenSize: Int
    package var numHiddenLayers: Int
    package var vocabSize: Int
    package var bosTokenID: Int32
    package var padTokenID: Int32
    package var slidingWindow: Int
    package var layerTypes: [String]
    package var hiddenSizePerLayerInput: Int
    package var numKvSharedLayers: Int

    package var factor: Int { numHiddenLayers + 1 }

    package static func parse(_ rootJSON: [String: Any], path: String) throws(BasaltError) -> LTX25Gemma4Metadata {
        let text = (rootJSON["text_config"] as? [String: Any]) ?? rootJSON
        let hidden = intVal(text, "hidden_size") ?? 3840
        let layers = intVal(text, "num_hidden_layers") ?? 48
        let vocab = intVal(text, "vocab_size") ?? intVal(rootJSON, "vocab_size") ?? 262_144
        let bos = Int32(intVal(text, "bos_token_id") ?? intVal(rootJSON, "bos_token_id") ?? 2)
        let pad = Int32(intVal(text, "pad_token_id") ?? intVal(rootJSON, "pad_token_id") ?? 0)
        let window = intVal(text, "sliding_window") ?? 1024
        let pleDim = intVal(text, "hidden_size_per_layer_input") ?? 0
        let kvShared = intVal(text, "num_kv_shared_layers") ?? 0
        let layerTypes = resolveLayerTypes(text: text, numLayers: layers)
        let meta = LTX25Gemma4Metadata(
            hiddenSize: hidden,
            numHiddenLayers: layers,
            vocabSize: vocab,
            bosTokenID: bos,
            padTokenID: pad,
            slidingWindow: window,
            layerTypes: layerTypes,
            hiddenSizePerLayerInput: pleDim,
            numKvSharedLayers: kvShared
        )
        try meta.validateForConnectorTap(path: path)
        return meta
    }

    package func validateForConnectorTap(path: String) throws(BasaltError) {
        guard (4 ... 32_768).contains(hiddenSize), (1 ... 128).contains(numHiddenLayers) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid Gemma 4 text_encoder dimensions")
        }
        guard (16 ... 2_000_000).contains(vocabSize), slidingWindow > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid Gemma 4 vocab_size or sliding_window")
        }
        guard hiddenSizePerLayerInput == 0 && numKvSharedLayers == 0 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "LTX-2.5 Gemma 4 connector tap requires hidden_size_per_layer_input=0 and num_kv_shared_layers=0"
            )
        }
    }

    private static func resolveLayerTypes(text: [String: Any], numLayers: Int) -> [String] {
        if let explicit = text["layer_types"] as? [String], explicit.count == numLayers {
            return explicit
        }
        let pattern = max(1, intVal(text, "sliding_window_pattern") ?? 6)
        return (0 ..< max(1, numLayers)).map { idx in
            (idx + 1).isMultiple(of: pattern) ? "full_attention" : "sliding_attention"
        }
    }

    private static func intVal(_ dict: [String: Any], _ key: String) -> Int? {
        guard let raw = dict[key], !(raw is NSNull) else { return nil }
        if let n = raw as? Int { return n }
        if let num = raw as? NSNumber { return num.intValue }
        return nil
    }
}

package enum LTX25ConditioningLocator {
    package static func discover(
        in directory: URL,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        allowHFCacheDiscovery: Bool = true
    ) -> LTX25ConditioningPlan {
        let connectorsDir = resolveConnectorsDirectory(in: directory, environment: environment)
        let connectorDims = connectorsDir.flatMap { readConnectorInputDims(in: $0, modelRoot: directory) }
        let textEncoder = resolveTextEncoderSource(
            in: directory,
            connectorsDir: connectorsDir,
            expectedDims: connectorDims,
            environment: environment,
            allowHFCacheDiscovery: allowHFCacheDiscovery && environment["BASALT_LTX25_DISABLE_HF_CACHE_DISCOVERY"] != "1"
        )
        let tokenizerDir = resolveTokenizerDirectory(in: directory, textEncoder: textEncoder)
        return LTX25ConditioningPlan(
            textEncoder: textEncoder,
            connectorsDirectory: connectorsDir,
            tokenizerDirectory: tokenizerDir
        )
    }

    private static func readConnectorInputDims(in connDir: URL, modelRoot: URL) -> (hiddenSize: Int, factor: Int)? {
        let root = LTX25PathValidator.isContainedDirectory(connDir, under: modelRoot) ? modelRoot : connDir
        guard let data = try? LTX25PathValidator.readContainedData(at: connDir.appending(component: "config.json"), under: root),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let cfg = try? LTX25TextConnectorsConfig.parse(json, path: connDir.path) else {
            return nil
        }
        return (cfg.captionChannels, cfg.textProjInFactor)
    }

    private static func resolveConnectorsDirectory(
        in directory: URL,
        environment: [String: String]
    ) -> URL? {
        if let raw = environment["BASALT_LTX25_CONNECTORS"]?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            let envURL = URL(fileURLWithPath: raw)
            if hasConnectorsPayload(in: envURL, root: envURL) {
                return envURL
            }
        }
        let bundled = directory.appending(component: "connectors")
        if LTX25PathValidator.isContainedDirectory(bundled, under: directory),
           hasConnectorsPayload(in: bundled, root: directory) {
            return bundled
        }
        let sibling = directory.deletingLastPathComponent().appending(component: "connectors")
        if hasConnectorsPayload(in: sibling, root: sibling) {
            return sibling
        }
        return nil
    }

    private static func resolveTextEncoderSource(
        in directory: URL,
        connectorsDir: URL?,
        expectedDims: (hiddenSize: Int, factor: Int)?,
        environment: [String: String],
        allowHFCacheDiscovery: Bool
    ) -> LTX25TextEncoderSource? {
        if let raw = environment["BASALT_LTX25_TEXT_ENCODER"]?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            let envURL = URL(fileURLWithPath: raw)
            if hasTextEncoderDir(envURL, root: envURL) {
                return .directory(envURL)
            }
            if envURL.pathExtension.lowercased() == "safetensors", LTX25PathValidator.isRegularFile(envURL) {
                return .singleFile(envURL, root: envURL.deletingLastPathComponent())
            }
        }
        let bundledDir = directory.appending(component: "text_encoder")
        if LTX25PathValidator.isContainedDirectory(bundledDir, under: directory),
           hasTextEncoderDir(bundledDir, root: directory) {
            return .directory(bundledDir)
        }
        let comfyDir = directory.appending(component: "text_encoders")
        if LTX25PathValidator.isContainedDirectory(comfyDir, under: directory) {
            let files = LTX25PathValidator.logicalSafetensorsFiles(in: comfyDir, under: directory)
            if let preferred = files.first(where: { $0.lastPathComponent.lowercased().contains("gemma") }) ?? files.first {
                return .singleFile(preferred, root: directory)
            }
        }
        let siblingDir = directory.deletingLastPathComponent().appending(component: "text_encoder")
        if hasTextEncoderDir(siblingDir, root: siblingDir) {
            return .directory(siblingDir)
        }
        guard connectorsDir != nil, allowHFCacheDiscovery, let dims = expectedDims else {
            return nil
        }
        return discoverCachedHPGemma4(expectedDims: dims, environment: environment)
    }

    private static func resolveTokenizerDirectory(
        in directory: URL,
        textEncoder: LTX25TextEncoderSource?
    ) -> URL? {
        let bundledTok = directory.appending(component: "tokenizer")
        if LTX25PathValidator.isContainedRegularFile(bundledTok.appending(component: "tokenizer.json"), under: directory) {
            return bundledTok
        }
        if case .directory(let teDir) = textEncoder,
           LTX25PathValidator.isContainedRegularFile(teDir.appending(component: "tokenizer.json"), under: teDir) {
            return teDir
        }
        if LTX25PathValidator.isContainedRegularFile(directory.appending(component: "tokenizer.json"), under: directory) {
            return directory
        }
        return nil
    }

    private static func hasConnectorsPayload(in dir: URL, root: URL) -> Bool {
        LTX25PathValidator.isContainedRegularFile(dir.appending(component: "config.json"), under: root)
            && MediaDiTStrictLoader.hasCheckpointFiles(in: dir)
    }

    private static func hasTextEncoderDir(_ dir: URL, root: URL) -> Bool {
        LTX25PathValidator.isContainedRegularFile(dir.appending(component: "config.json"), under: root)
            && MediaDiTStrictLoader.hasCheckpointFiles(in: dir)
    }

    private static func discoverCachedHPGemma4(
        expectedDims: (hiddenSize: Int, factor: Int),
        environment: [String: String]
    ) -> LTX25TextEncoderSource? {
        let hubRoot: URL
        if let hfHome = environment["HF_HOME"], !hfHome.isEmpty {
            hubRoot = URL(fileURLWithPath: hfHome).appending(component: "hub")
        } else {
            hubRoot = FileManager.default.homeDirectoryForCurrentUser.appending(path: ".cache/huggingface/hub")
        }
        let entries = (try? FileManager.default.contentsOfDirectory(atPath: hubRoot.path)) ?? []
        let candidates = entries
            .filter { $0.lowercased().hasPrefix("models--") && $0.lowercased().contains("gemma-4-12b") }
            .sorted()
        for repoName in candidates {
            let snapshotsDir = hubRoot.appending(path: "\(repoName)/snapshots")
            let revs = ((try? FileManager.default.contentsOfDirectory(atPath: snapshotsDir.path)) ?? []).sorted()
            for rev in revs {
                let snapURL = snapshotsDir.appending(component: rev)
                guard hasTextEncoderDir(snapURL, root: snapURL),
                      let data = try? LTX25PathValidator.readContainedData(
                          at: snapURL.appending(component: "config.json"),
                          under: snapURL
                      ),
                      let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                      let meta = try? LTX25Gemma4Metadata.parse(json, path: snapURL.path),
                      meta.hiddenSize == expectedDims.hiddenSize,
                      meta.factor == expectedDims.factor else {
                    continue
                }
                return .directory(snapURL)
            }
        }
        return nil
    }
}

package final class LTX25Gemma4TextEncoder {
    package let model: Gemma4Model
    package let metadata: LTX25Gemma4Metadata
    package let aggregateProjection: LTX25AggregateProjectionOnly?

    package init(
        model: Gemma4Model,
        metadata: LTX25Gemma4Metadata,
        aggregateProjection: LTX25AggregateProjectionOnly? = nil
    ) {
        self.model = model
        self.metadata = metadata
        self.aggregateProjection = aggregateProjection
        self.model.train(false)
    }

    package func extractAllHiddenStates(tokenIDs: [Int32]) -> MLXArray {
        let clamped: [Int32] = if tokenIDs.isEmpty {
            [metadata.bosTokenID]
        } else {
            tokenIDs.map { min(Int32(metadata.vocabSize - 1), max(Int32(0), $0)) }
        }
        let seqLen = clamped.count
        let tokens = MLXArray(clamped).reshaped(1, seqLen)
        let inner = model.languageModel.model
        var h = inner.embedTokens(tokens) * inner.embedScale
        let fullMask: MLXFast.ScaledDotProductAttentionMaskMode = seqLen > 1 ? .causal : .none
        let slidingMask = Self.buildSlidingCausalMask(seqLen: seqLen, windowSize: metadata.slidingWindow, dtype: h.dtype)
        var states: [MLXArray] = []
        states.reserveCapacity(inner.layers.count + 1)
        states.append(h)
        for (idx, layer) in inner.layers.enumerated() {
            let layerType = idx < metadata.layerTypes.count ? metadata.layerTypes[idx] : "sliding_attention"
            let mask = layerType == "full_attention" ? fullMask : slidingMask
            let (out, _, _) = layer(
                h,
                mask: mask,
                cache: nil,
                perLayerInput: nil,
                sharedKV: nil,
                positionOffset: nil
            )
            h = out
            states.append(h)
            if (idx + 1).isMultiple(of: 8) { eval(h) }
        }
        states[states.count - 1] = inner.norm(states[states.count - 1])
        let stackedStates = stacked(states, axis: -1)
        eval(stackedStates)
        return stackedStates
    }

    package static func buildSlidingCausalMask(
        seqLen: Int,
        windowSize: Int,
        dtype: DType
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard seqLen > 1 else { return .none }
        if seqLen <= windowSize { return .causal }
        let rows = MLXArray(Int32(0) ..< Int32(seqLen)).reshaped(seqLen, 1)
        let cols = MLXArray(Int32(0) ..< Int32(seqLen)).reshaped(1, seqLen)
        let diff = rows - cols
        let allowed = (diff .>= Int32(0)) .&& (diff .< Int32(windowSize))
        let penalty = MLXArray(Float(-1e4), dtype: .float32)
        let mask = MLX.which(allowed, MLXArray(Float(0.0), dtype: .float32), penalty).asType(dtype)
        return .array(mask)
    }

    package static func padHiddenStatesToMultiple(
        _ states4D: MLXArray,
        multiple: Int,
        minLength: Int = 1
    ) -> (states: MLXArray, mask: MLXArray) {
        let m = max(1, multiple)
        let b = states4D.dim(0)
        let l = states4D.dim(1)
        let d = states4D.dim(2)
        let k = states4D.dim(3)
        let targetBase = max(l, max(m, minLength))
        let paddedLen = ((targetBase + m - 1) / m) * m
        if paddedLen == l {
            return (states4D, MLXArray.ones([b, l], dtype: .int32))
        }
        let pad = MLXArray.zeros([b, paddedLen - l, d, k], dtype: states4D.dtype)
        let padded = concatenated([states4D, pad], axis: 1)
        let ones = MLXArray.ones([b, l], dtype: .int32)
        let zeros = MLXArray.zeros([b, paddedLen - l], dtype: .int32)
        return (padded, concatenated([ones, zeros], axis: 1))
    }

    package static func adaptHiddenStatesWithoutConnectors(
        _ states4D: MLXArray,
        videoDim: Int,
        audioDim: Int
    ) -> (video: MLXArray, audio: MLXArray) {
        let normed = LTX25TextFeatureNorm.perTokenRMSNorm(states4D).asType(.float32)
        let averaged = mean(normed, axis: -1)
        let vOut = fitLastDim(averaged, targetDim: videoDim)
        let aOut = fitLastDim(averaged, targetDim: audioDim)
        return (vOut, aOut)
    }

    private static func fitLastDim(_ x: MLXArray, targetDim: Int) -> MLXArray {
        let cur = x.dim(-1)
        if cur == targetDim { return x }
        if cur > targetDim { return x[0..., 0..., ..<targetDim] }
        let pad = MLXArray.zeros([x.dim(0), x.dim(1), targetDim - cur], dtype: x.dtype)
        return concatenated([x, pad], axis: -1)
    }
}

package enum LTX25Gemma4TextEncoderLoader {
    package static func tokenizePrompt(
        _ prompt: String,
        tokenizerDir: URL?,
        metadata: LTX25Gemma4Metadata,
        maxLength: Int = 1024
    ) async -> [Int32] {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let limit = max(1, maxLength)
        var rawIDs: [Int] = []
        if let tokenizerDir, let tok = try? await MLXInferenceEngine.upstreamTokenizer(at: tokenizerDir) {
            rawIDs = tok.encode(text: trimmed, addSpecialTokens: true)
        }
        if rawIDs.isEmpty {
            let fallback = DiffusionPromptTokenizer(vocabSize: min(metadata.vocabSize, 65_536))
            let tokenized = fallback.encode(trimmed, maxLength: min(limit, 64))
            let activeCount = min(tokenized.ids.count, max(1, tokenized.eosIndex + 1))
            rawIDs = tokenized.ids.prefix(activeCount).map(Int.init)
        }
        var ids = rawIDs.prefix(limit).map { Int32(min(metadata.vocabSize - 1, max(0, $0))) }
        if ids.first != metadata.bosTokenID {
            ids.insert(metadata.bosTokenID, at: 0)
            if ids.count > limit { ids = Array(ids.prefix(limit)) }
        }
        return ids
    }

    package static func load(from source: LTX25TextEncoderSource) throws(BasaltError) -> LTX25Gemma4TextEncoder {
        let (rootJSON, meta) = try loadConfigAndMetadata(from: source)
        let gemmaCfg = try decodeGemma4Configuration(from: rootJSON, path: source.path)
        let model = Gemma4Model(gemmaCfg)
        let (rawTensors, sourcePath) = try loadRawTensors(from: source)
        let sanitized = sanitizeGemma4Weights(rawTensors, model: model)
        if case .directory(let dir) = source {
            try installQuantizationIfPresent(in: dir, model: model, sanitizedKeys: Set(sanitized.keys))
        }
        let expected = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let filtered = sanitized.filter { expected[$0.key] != nil }
        try MediaDiTStrictLoader.applyStrictUpdate(
            expected: expected,
            sanitized: filtered,
            into: model,
            path: sourcePath,
            tag: "ltx_2_5.text_encoder"
        )
        let agg = try LTX25TextConnectorsLoader.loadAggregateOnlyIfPresent(
            from: rawTensors,
            sourcePath: sourcePath,
            captionChannels: meta.hiddenSize,
            factor: meta.factor
        )
        return LTX25Gemma4TextEncoder(model: model, metadata: meta, aggregateProjection: agg)
    }

    private static func loadConfigAndMetadata(
        from source: LTX25TextEncoderSource
    ) throws(BasaltError) -> ([String: Any], LTX25Gemma4Metadata) {
        let json: [String: Any]
        switch source {
        case .directory(let dir):
            let cfgURL = dir.appending(component: "config.json")
            let data = try LTX25PathValidator.readContainedData(at: cfgURL, under: dir)
            guard let parsed = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
                throw .modelConfigurationInvalid(path: cfgURL.path, reason: "invalid JSON in text_encoder/config.json")
            }
            json = parsed
        case .singleFile(let fileURL, let root):
            guard LTX25PathValidator.isContainedRegularFile(fileURL, under: root) else {
                throw .modelConfigurationInvalid(path: fileURL.path, reason: "text_encoder file escapes allowed root")
            }
            guard let (_, metaDict, _) = try? TensorTopologyScanner().scanShard(at: fileURL),
                  let rawCfg = metaDict["gemma_config"] ?? metaDict["config"],
                  let cfgData = rawCfg.data(using: .utf8),
                  let parsed = (try? JSONSerialization.jsonObject(with: cfgData)) as? [String: Any] else {
                throw .modelConfigurationInvalid(path: fileURL.path, reason: "missing gemma_config metadata in single-file text_encoder")
            }
            json = parsed
        }
        let meta = try LTX25Gemma4Metadata.parse(json, path: source.path)
        return (json, meta)
    }

    private static func decodeGemma4Configuration(
        from rootJSON: [String: Any],
        path: String
    ) throws(BasaltError) -> Gemma4Configuration {
        var patched = rootJSON
        patched["tie_word_embeddings"] = true
        if var textCfg = patched["text_config"] as? [String: Any] {
            textCfg["tie_word_embeddings"] = true
            patched["text_config"] = textCfg
        }
        guard JSONSerialization.isValidJSONObject(patched),
              let data = try? JSONSerialization.data(withJSONObject: patched) else {
            throw .modelConfigurationInvalid(path: path, reason: "failed to serialize Gemma 4 configuration")
        }
        do {
            return try JSONDecoder().decode(Gemma4Configuration.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "Gemma4Configuration decode failed: \(error.localizedDescription)")
        }
    }

    private static func loadRawTensors(
        from source: LTX25TextEncoderSource
    ) throws(BasaltError) -> ([String: MLXArray], String) {
        switch source {
        case .directory(let dir):
            return try MediaDiTStrictLoader.loadDirectoryTensors(in: dir, tag: "ltx_2_5.text_encoder")
        case .singleFile(let fileURL, let root):
            guard LTX25PathValidator.isContainedRegularFile(fileURL, under: root) else {
                throw .weightsCorrupted(path: fileURL.path, reason: "ltx_2_5.text_encoder: symlink escapes allowed root")
            }
            do {
                let arrays = try MLX.loadArrays(url: fileURL)
                return (arrays, fileURL.path)
            } catch {
                throw .weightsCorrupted(path: fileURL.path, reason: error.localizedDescription)
            }
        }
    }

    private static func sanitizeGemma4Weights(_ raw: [String: MLXArray], model: Gemma4Model) -> [String: MLXArray] {
        let skippedPrefixes = [
            "vision_tower.", "vision_model.", "audio_tower.", "audio_projector.",
            "multi_modal_projector.", "embed_audio.", "embed_vision.", "vision_embedder.",
            "text_embedding_projection.", "hf_asset__", "tokenizer_json", "lm_head.",
            "model.vision_tower.", "model.vision_model.", "model.audio_tower.",
            "model.audio_projector.", "model.multi_modal_projector.", "model.embed_audio.",
            "model.embed_vision.", "model.vision_embedder.",
        ]
        var normalized: [String: MLXArray] = [:]
        normalized.reserveCapacity(raw.count)
        for (rawKey, tensor) in raw {
            if skippedPrefixes.contains(where: { rawKey.hasPrefix($0) }) { continue }
            var key = rawKey
            if key.hasPrefix("text_encoder.") { key = String(key.dropFirst("text_encoder.".count)) }
            if key.hasPrefix("language_model.model.") {
                normalized[key] = tensor
            } else if key.hasPrefix("model.language_model.") {
                normalized["language_model.model." + key.dropFirst("model.language_model.".count)] = tensor
            } else if key.hasPrefix("language_model.") {
                normalized["language_model.model." + key.dropFirst("language_model.".count)] = tensor
            } else if key.hasPrefix("model.") {
                normalized["language_model." + key] = tensor
            } else if key.hasPrefix("embed_tokens.") || key.hasPrefix("layers.") || key.hasPrefix("norm.") {
                normalized["language_model.model." + key] = tensor
            }
        }
        return model.languageModel.sanitize(weights: normalized)
    }

    private static func installQuantizationIfPresent(
        in dir: URL,
        model: Gemma4Model,
        sanitizedKeys: Set<String>
    ) throws(BasaltError) {
        if let manifest = try MACaQNativeLoader.manifest(in: dir) {
            let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
            var mapped: [String: MACaQLayerSpec] = [:]
            for (rawPath, spec) in manifest.modules {
                for candidate in LayerPathCandidates.candidates(for: rawPath) {
                    if let target = named[candidate], target is Linear || target is SwitchLinear {
                        mapped[candidate] = spec
                        break
                    }
                }
            }
            if !mapped.isEmpty {
                try MACaQNativeLoader.install(mapped, in: model)
            }
        }
        let cfgURL = dir.appending(component: "config.json")
        guard LTX25PathValidator.isContainedRegularFile(cfgURL, under: dir),
              let data = try? Data(contentsOf: cfgURL.resolvingSymlinksInPath()),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              json["quantization"] != nil || json["quantization_config"] != nil,
              let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: data),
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

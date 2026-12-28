import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

package struct SafetensorsHeaderSummary: Sendable {
    package var allKeys: [String] = []
    package var scaleKeys: Set<String> = []
    package var globalScaleKeys: Set<String> = []
    package var activationScaleShapes: [String: [Int]] = [:]
    package var unreadableShards: [String] = []
    package var unsafeIndexedShards: [String] = []
    package var needsVLMQwen35SanitizeWithMLXFormat: Bool = false
}

struct ModelContainerLoadRequest {
    let weightDirectory: URL
    let configDirectory: URL
    let base: BaseConfiguration?
    let modelType: String
    let headerSummary: SafetensorsHeaderSummary
    let quantizationForSanitized: BaseConfiguration.PerLayerQuantization?

    func finalize(
        model: any LanguageModel,
        family: ExpertStreamingLoader.Family,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer {
        if model is MLXVLM.Qwen35, headerSummary.needsVLMQwen35SanitizeWithMLXFormat, let base {
            return try await Qwen35MoEUnfusedLoader.loadSanitizedContainer(
                from: weightDirectory,
                configDirectory: configDirectory,
                model: model,
                base: base,
                quantization: quantizationForSanitized,
                tokenizerLoader: tokenizerLoader)
        }
        let registry = ModelTypeRegistry<any LanguageModel>(creators: [modelType: { _ in model }])
        return try await family.factory(registry).loadContainer(from: weightDirectory, using: tokenizerLoader)
    }

    static func loadResidentContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader,
        preferTextLLM: Bool = false
    ) async throws -> ModelContainer {
        let configURL = directory.appending(component: "config.json")
        if let rawConfig = try? Data(contentsOf: configURL),
           let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: rawConfig) {
            let perLayer = base.perLayerQuantization
            let headerSummary = BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory)
            let hasOverrides = perLayer.map { !$0.perLayerQuantization.isEmpty } ?? false
            let useTextForDFlash = preferTextLLM && ["qwen3_5", "qwen3_5_moe"].contains(base.modelType)
            let needsFrontierPreflight = MLXInferenceEngine.requiresFrontier2027Preflight(modelType: base.modelType)
            if hasOverrides || headerSummary.needsVLMQwen35SanitizeWithMLXFormat || useTextForDFlash || needsFrontierPreflight {
                await MLXInferenceEngine.registerAliases()
                let orderedFamilies = useTextForDFlash
                    ? Array(ExpertStreamingLoader.families.reversed())
                    : ExpertStreamingLoader.families
                var failure: (any Error)?
                for family in orderedFamilies where await family.types.contains(base.modelType) {
                    do {
                        let model = try await family.types.createModel(configuration: rawConfig, modelType: base.modelType)
                        if needsFrontierPreflight {
                            try MLXInferenceEngine.preflightFrontier2027Checkpoint(
                                model: model,
                                headerSummary: headerSummary
                            )
                        }
                        let handledBySanitizedPath = model is MLXVLM.Qwen35 && headerSummary.needsVLMQwen35SanitizeWithMLXFormat
                        if !handledBySanitizedPath, let perLayer {
                            try perLayer.installUntouchedQuantized(
                                in: model,
                                scaleKeys: headerSummary.scaleKeys,
                                globalScaleKeys: headerSummary.globalScaleKeys,
                                onlyPrefixMismatched: true)
                        }
                        let request = ModelContainerLoadRequest(
                            weightDirectory: directory,
                            configDirectory: directory,
                            base: base,
                            modelType: base.modelType,
                            headerSummary: headerSummary,
                            quantizationForSanitized: perLayer)
                        return try await request.finalize(
                            model: model, family: family, tokenizerLoader: tokenizerLoader)
                    } catch {
                        failure = error
                    }
                }
                if let failure { throw failure }
            }
        }
        return try await loadModelContainer(from: directory, using: tokenizerLoader)
    }
}

extension BaseConfiguration.PerLayerQuantization {
    private static func pathExistsOrSymlink(_ url: URL) -> Bool {
        var st = stat()
        return Darwin.lstat(url.path, &st) == 0
    }

    private static func indexedWeightShardURLs(in directory: URL) -> (urls: [URL], unsafeIndexed: [String])? {
        let fm = FileManager.default
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        if pathExistsOrSymlink(indexURL), !HubPathContainment.isContainedOrHubBlob(indexURL, under: directory) {
            return ([], ["model.safetensors.index.json"])
        }
        guard let data = try? Data(contentsOf: indexURL),
              let map = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["weight_map"] as? [String: String]
        else { return nil }
        let names = Set(map.values).sorted()
        guard !names.isEmpty else { return nil }
        var urls: [URL] = []
        var unsafe: [String] = []
        var allExist = true
        for name in names {
            let safeRel = !name.isEmpty && !name.hasPrefix("/") && !name.contains("\0")
                && !name.split(separator: "/").contains("..")
            guard safeRel else {
                unsafe.append(name)
                continue
            }
            let candidate = directory.appendingPathComponent(name)
            guard fm.fileExists(atPath: candidate.path) else {
                allExist = false
                continue
            }
            if HubPathContainment.isContainedOrHubBlob(candidate, under: directory) {
                urls.append(candidate)
            } else {
                unsafe.append(name)
            }
        }
        if !unsafe.isEmpty { return ([], unsafe) }
        return allExist ? (urls, []) : nil
    }

    package static func selectedWeightShardURLs(in directory: URL) -> (urls: [URL], unsafeIndexed: [String]) {
        if let indexed = indexedWeightShardURLs(in: directory) { return indexed }
        let contents = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        let entries = contents
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        let chosen: [URL] = ["model", "weight"]
            .lazy
            .map { prefix in entries.filter { $0.lastPathComponent.hasPrefix(prefix) } }
            .first(where: { !$0.isEmpty }) ?? entries
        var safeURLs: [URL] = []
        var unsafe: [String] = []
        for url in chosen {
            if HubPathContainment.isContainedOrHubBlob(url, under: directory) {
                safeURLs.append(url)
            } else {
                unsafe.append(url.lastPathComponent)
            }
        }
        if !unsafe.isEmpty { return ([], unsafe) }
        return (safeURLs, [])
    }

    package static func safetensorsHeaderSummary(in directory: URL) -> SafetensorsHeaderSummary {
        let fm = FileManager.default
        let selection = selectedWeightShardURLs(in: directory)
        var summary = SafetensorsHeaderSummary()
        summary.unsafeIndexedShards = selection.unsafeIndexed
        for url in selection.urls {
            let resolved = url.resolvingSymlinksInPath()
            let size = (try? fm.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            guard case .success(let hdr) = ModelInspector.readSafetensors(at: resolved, fileSize: size) else {
                summary.unreadableShards.append(url.lastPathComponent)
                continue
            }
            let isMLX = hdr.metadata["format"]?.lowercased() == "mlx"
            for (key, tensor) in hdr.tensors {
                summary.allKeys.append(key)
                if key.hasSuffix(".scales") { summary.scaleKeys.insert(key) }
                if key.hasSuffix(".act_scales") {
                    summary.activationScaleShapes[String(key.dropLast(".act_scales".count))] = tensor.shape
                }
                if key.hasSuffix(".global_scale") { summary.globalScaleKeys.insert(key) }
                if isMLX, Qwen35MoEUnfusedLoader.isUnsanitizedVLMQwen35Tensor(key: key, shape: tensor.shape) {
                    summary.needsVLMQwen35SanitizeWithMLXFormat = true
                }
            }
        }
        return summary
    }
}

extension BaseConfiguration.PerLayerQuantization {
    package func resolvedQuantizationOption(
        layer: String,
        extraCandidates: [String] = []
    ) -> BaseConfiguration.QuantizationOption? {
        let inputs = [layer] + extraCandidates
        for key in inputs {
            if let option = perLayerQuantization[key] { return option }
        }
        for key in inputs {
            for candidate in LayerPathCandidates.candidates(for: key) {
                if let option = perLayerQuantization[candidate] { return option }
            }
        }
        return nil
    }

    package func resolvedQuantization(
        layer: String,
        extraCandidates: [String] = []
    ) -> BaseConfiguration.Quantization? {
        if let option = resolvedQuantizationOption(layer: layer, extraCandidates: extraCandidates) {
            switch option {
            case .skip:
                return nil
            case .quantize(let spec):
                return spec
            }
        }
        return quantization
    }

    package func normalized(for model: Module) -> BaseConfiguration.PerLayerQuantization {
        guard !perLayerQuantization.isEmpty else { return self }
        var updated = perLayerQuantization
        for (path, _) in model.leafModules().flattened() where updated[path] == nil {
            if let option = resolvedQuantizationOption(layer: path) {
                updated[path] = option
            }
        }
        return BaseConfiguration.PerLayerQuantization(
            quantization: quantization,
            perLayerQuantization: updated,
            ignoredKeys: ignoredKeys)
    }

    package static func quantizedReplacement(
        for leaf: Module,
        spec: BaseConfiguration.Quantization,
        hasGlobalScale: Bool,
        globalScaleShape: [Int]? = nil
    ) -> Module? {
        guard !(leaf is Quantized) else { return nil }
        if hasGlobalScale && spec.mode != .nvfp4 { return nil }
        if let switchLayer = leaf as? SwitchLinear {
            let placeholder: MLXArray? = if hasGlobalScale, case .value(let w) = switchLayer.parameters()["weight"] {
                MLXArray.ones([w.dim(0)], dtype: .float32)
            } else {
                nil
            }
            return QuantizedSwitchLinear(
                switchLayer, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode, globalScale: placeholder)
        }
        if let linear = leaf as? Linear, hasGlobalScale {
            return QuantizedLinear(
                weight: linear.weight, bias: linear.bias,
                groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode,
                globalScale: MLXArray(Float(1)))
        }
        if let multi = leaf as? Raon1MultiLinear {
            let placeholder = hasGlobalScale ? globalScaleShape.map { MLXArray.ones($0, dtype: .float32) } : nil
            return Raon1QuantizedMultiLinear(
                weight: multi.weight, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode, globalScale: placeholder)
        }
        return quantizeSingle(layer: leaf, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode)
    }

    package func installUntouchedQuantized(
        in model: Module,
        scaleKeys: Set<String>,
        globalScaleKeys: Set<String> = [],
        skipSSDResidentPLE: Bool = false,
        onlyPrefixMismatched: Bool = false
    ) throws(BasaltError) {
        var updates: [(String, Module)] = []
        for (path, leaf) in model.leafModules().flattened()
        where !(leaf is Quantized) && !(leaf is DiskEmbedding)
            && !(leaf is StreamedSwitchLinear) && !(leaf is MACaQStreamedSwitchLinear) {
            if let emb = leaf as? Embedding, emb.weight.ndim < 2 { continue }
            if skipSSDResidentPLE, ModelFitAnalyzer.isSSDResidentPLEKey("\(path).weight") { continue }
            if onlyPrefixMismatched {
                guard perLayerQuantization[path] == nil,
                      case .quantize = resolvedQuantizationOption(layer: path) else { continue }
            }
            let candidates = LayerPathCandidates.candidates(for: path)
            guard candidates.contains(where: { scaleKeys.contains("\($0).scales") }),
                  let q = resolvedQuantization(layer: path) else { continue }
            let hasGlobalScale = candidates.contains(where: { globalScaleKeys.contains("\($0).global_scale") })
            if hasGlobalScale && q.mode != .nvfp4 {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "global_scale on '\(path)' is only supported for nvfp4 mode, got '\(q.mode.rawValue)'")
            }
            if let replacement = Self.quantizedReplacement(for: leaf, spec: q, hasGlobalScale: hasGlobalScale) {
                updates.append((path, replacement))
            }
        }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
    }
}

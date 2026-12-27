import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum TFQ6NativeLoader {
    package static let configKey = "tfq6"
    package static let quantMethod = "tfq6"

    package static func isTFQ6Directory(_ directory: URL) -> Bool {
        if let cfg = ModelCache.config(at: directory),
           let q = cfg["quantization"] as? [String: Any],
           let m = (q["quant_method"] as? String) ?? (q["mode"] as? String),
           m.lowercased() == "tfq6" || m.lowercased() == "tfp6" {
            return true
        }
        return !shardURLs(in: directory).isEmpty
    }

    package static func shardURLs(in directory: URL) -> [URL] {
        ModelFitAnalyzer.tfq6ShardURLs(in: directory)
    }

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        guard isTFQ6Directory(directory) else { return nil }
        let tfqShards = shardURLs(in: directory)
        let qMeta = ModelCache.config(at: directory)?["quantization"] as? [String: Any]
        if tfqShards.isEmpty {
            let meta = try TFQ6QuantMetadata.decode(from: qMeta, path: directory.path)
            if !meta.isEmpty {
                throw BasaltError.modelConfigurationInvalid(
                    path: directory.path, reason: "TFQ6 manifest declares shards/aliases but no .tffp6 shards exist"
                )
            }
            return nil
        }
        await MLXInferenceEngine.registerAliases()
        let configuration = try HubPathContainment.readContainedFile(
            directory.appending(component: "config.json"), under: directory)
        let cleanConfig = sanitizedConfigData(configuration)
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: cleanConfig)
        var failure: (any Error)?
        for family in ExpertStreamingLoader.families where await family.types.contains(base.modelType) {
            do {
                let model = try await family.types.createModel(configuration: cleanConfig, modelType: base.modelType)
                try InjectedBiasLoader.installIfPresent(in: directory, model: model)
                try installResidualsAndTFQ6(tfqShards, on: model, directory: directory)
                eval(model)
                Memory.clearCache()
                let tokenizer = try await tokenizerLoader.load(from: directory)
                let modelConfig = Qwen35MoEUnfusedLoader.buildModelConfiguration(directory: directory, base: base, model: model)
                let processor = try await Qwen35MoEUnfusedLoader.buildProcessor(
                    directory: directory, model: model, configuration: modelConfig, tokenizer: tokenizer
                )
                return ModelContainer(
                    context: ModelContext(configuration: modelConfig, model: model, processor: processor, tokenizer: tokenizer)
                )
            } catch {
                failure = error
            }
        }
        throw failure ?? BasaltError.inferenceError("TFQ6 native: no model factory knows model_type \(base.modelType)")
    }

    package static func sanitizedConfigData(_ data: Data) -> Data {
        guard var json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return data }
        json.removeValue(forKey: "quantization")
        json.removeValue(forKey: "quantization_config")
        return (try? JSONSerialization.data(withJSONObject: json)) ?? data
    }

    package static func installResidualsAndTFQ6(
        _ tfqShards: [URL], on model: any LanguageModel, directory: URL
    ) throws {
        let residuals = try validatedResiduals(in: directory)
        var weights = [String: MLXArray]()
        for file in residuals {
            let shard = try loadArrays(url: file)
            for (k, v) in shard {
                guard weights[k] == nil else {
                    throw BasaltError.modelConfigurationInvalid(path: file.path, reason: "duplicate residual key \(k)")
                }
                weights[k] = v
            }
        }
        var loadedResidualKeys = Set<String>()
        if !weights.isEmpty {
            let sanitized = model.sanitize(weights: weights)
            applyResidualQuantization(on: model, weights: sanitized, directory: directory)
            try validateResidualShapes(sanitized, on: model, path: directory.path)
            try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.shapeMismatch])
            loadedResidualKeys = Set(sanitized.keys)
        }
        let requiredOriginalKeys = Set(model.parameters().flattened().map(\.0))
        let coveredTFQPaths = try applyShards(tfqShards, to: model, directory: directory)
        try verifyModelCompleteness(
            requiredKeys: requiredOriginalKeys, coveredTFQPaths: coveredTFQPaths,
            loadedResidualKeys: loadedResidualKeys, path: directory.path
        )
    }

    private static func applyResidualQuantization(on model: Module, weights: [String: MLXArray], directory: URL) {
        let quant = ModelCache.config(at: directory)?["quantization"] as? [String: Any]
        guard let rq = quant?["residual_quantization"] as? [String: Any],
              let defaultBits = (rq["bits"] as? NSNumber)?.intValue,
              let defaultGroup = (rq["group_size"] as? NSNumber)?.intValue else { return }
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let overrides = resolveResidualOverrides(rq["overrides"] as? [String: [String: Any]] ?? [:], in: named)
        MLXNN.quantize(
            model: model, groupSize: defaultGroup, bits: defaultBits,
            filter: { path, module in
                !overrides.keys.contains(path) && weights["\(path).scales"] != nil && isQuantizableResidual(module)
            }
        )
        for resolved in overrides.keys.sorted() {
            guard let spec = overrides[resolved], weights["\(resolved).scales"] != nil,
                  let mod = named[resolved], isQuantizableResidual(mod) else { continue }
            MLXNN.quantize(model: model, groupSize: spec.group, bits: spec.bits, filter: { p, _ in p == resolved })
        }
    }

    private static func resolveResidualOverrides(
        _ raw: [String: [String: Any]], in named: [String: Module]
    ) -> [String: (bits: Int, group: Int)] {
        var resolvedOverrides = [String: (bits: Int, group: Int)]()
        for (path, spec) in raw {
            guard let b = (spec["bits"] as? NSNumber)?.intValue,
                  let g = (spec["group_size"] as? NSNumber)?.intValue,
                  let resolved = resolveModulePath(path, in: named) else { continue }
            resolvedOverrides[resolved] = (b, g)
        }
        return resolvedOverrides
    }

    private static func isQuantizableResidual(_ module: Module) -> Bool {
        module is Linear || module is Embedding || module is SwitchLinear
    }
}

extension TFQ6NativeLoader {
    static func validatedResiduals(in directory: URL) throws(BasaltError) -> [URL] {
        let files = UniversalSourceReader.shardNames(in: directory).map { directory.appending(component: $0) }
        for file in files {
            guard HubPathContainment.isContainedOrHubBlob(file, under: directory),
                  let path = HubPathContainment.canonicalPath(file.path),
                  PosixIO.isRegularFile(path: path) else {
                throw .modelConfigurationInvalid(path: file.path, reason: "TFQ6 residual must be a contained regular file")
            }
        }
        return files
    }
}

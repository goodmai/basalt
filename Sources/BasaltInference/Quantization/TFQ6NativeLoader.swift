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
            try applyResidualQuantization(on: model, weights: sanitized, directory: directory)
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

    private static func applyResidualQuantization(on model: Module, weights: [String: MLXArray], directory: URL) throws {
        let keys = weights.keys.filter { $0.hasSuffix(".weight") && weights[$0]?.dtype == .uint32 }
        guard !keys.isEmpty else { return }
        let quant = ModelCache.config(at: directory)?["quantization"] as? [String: Any]
        let residual = try TFQ6PackedSource.residualConfig(quant, at: directory)
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let original = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var companions = ShardCompanions(shards: [])
        var layouts = [String: BaseConfiguration.Quantization]()
        for key in keys.sorted() {
            let base = String(key.dropLast(".weight".count))
            guard let tensor = weights[key], let expected = original[key],
                  let module = named[base], isQuantizableResidual(module) else {
                throw BasaltError.modelConfigurationInvalid(path: directory.path, reason: "unknown packed residual \(base)")
            }
            let input = TFQ6DequantRequest(
                key: key, base: base, tensor: tensor, arrays: weights, shardURL: directory, srcQuant: residual
            )
            guard let source = try TFQ6PackedSource(input, companions: &companions),
                  source.preScale == nil, source.packed.globalScale == nil,
                  tensor.shape.dropLast() == expected.shape.dropLast(),
                  source.packed.scales.dim(-1) * source.packed.quantization.groupSize == expected.dim(-1) else {
                throw BasaltError.modelConfigurationInvalid(path: directory.path, reason: "unexpected residual layout for \(base)")
            }
            layouts[base] = source.packed.quantization
        }
        MLXNN.quantize(model: model, filter: { path, _ -> (groupSize: Int, bits: Int, mode: QuantizationMode)? in
            guard let spec = layouts[path] else { return nil }
            return (spec.groupSize, spec.bits, spec.mode)
        })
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

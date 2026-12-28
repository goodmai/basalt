import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct NativeCheckpointConfiguration {
    let url: URL
    let data: Data
    let fields: [String: Any]

    var modelType: String? {
        fields["model_type"] as? String ?? (fields["text_config"] as? [String: Any])?["model_type"] as? String
    }

    init?(in directory: URL) throws(BasaltError) {
        url = directory.appending(component: "config.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        data = try HubPathContainment.readContainedFile(url, under: directory)
        guard let fields = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return nil }
        self.fields = fields
    }
}

extension NativeCheckpointConfiguration {
    static func loadModel(
        from directory: URL, configData: Data, tokenizerLoader: any TokenizerLoader,
        applyWeights: (any LanguageModel) throws -> Void
    ) async throws -> ModelContainer {
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
        await MLXInferenceEngine.registerAliases()
        let model = try await createModel(modelType: base.modelType, configData: configData, directory: directory)
        if MLXInferenceEngine.requiresFrontier2027Preflight(modelType: base.modelType) {
            try MLXInferenceEngine.preflightFrontier2027Checkpoint(
                model: model, headerSummary: BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory))
        }
        try InjectedBiasLoader.installIfPresent(in: directory, model: model)
        let tokenizer = try await tokenizerLoader.load(from: directory)
        try applyWeights(model)
        let modelConfig = Qwen35MoEUnfusedLoader.buildModelConfiguration(directory: directory, base: base, model: model)
        let processor = try await Qwen35MoEUnfusedLoader.buildProcessor(
            directory: directory, model: model, configuration: modelConfig, tokenizer: tokenizer
        )
        return ModelContainer(
            context: ModelContext(configuration: modelConfig, model: model, processor: processor, tokenizer: tokenizer)
        )
    }

    private static func hasProcessorConfig(in directory: URL) -> Bool {
        for name in ["preprocessor_config.json", "processor_config.json"] {
            if FileManager.default.fileExists(atPath: directory.appending(component: name).path) {
                return true
            }
        }
        return false
    }

    private static func createModel(
        modelType: String,
        configData: Data,
        directory: URL
    ) async throws -> any LanguageModel {
        let orderedFamilies = hasProcessorConfig(in: directory)
            ? ExpertStreamingLoader.families
            : Array(ExpertStreamingLoader.families.reversed())
        var failure: (any Error)?
        for family in orderedFamilies where await family.types.contains(modelType) {
            do {
                return try await family.types.createModel(configuration: configData, modelType: modelType)
            } catch {
                failure = error
            }
        }
        throw failure ?? BasaltError.inferenceError("Native weight loader: unsupported model_type '\(modelType)'")
    }

    static func loadWeights(
        from directory: URL, model: any LanguageModel, format: String,
        prepare: ([String: MLXArray], [String: String]) throws -> [String: MLXArray]
    ) throws {
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        var weights: [String: MLXArray] = [:]
        var metadata: [String: String] = [:]
        for shard in manifest.shardURLs {
            let (raw, meta) = try loadArraysAndMetadata(url: shard)
            try mergeMetadata(meta, into: &metadata, shard: shard.lastPathComponent)
            let scoped = try HFBlockFP8NativeLoader.filterAllowedKeys(raw, manifest: manifest, shard: shard)
            for (key, tensor) in scoped {
                guard weights.updateValue(tensor, forKey: key) == nil else {
                    throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "duplicate \(format) tensor '\(key)'")
                }
            }
        }
        let prepared = try prepare(weights, metadata)
        try model.update(parameters: ModuleParameters.unflattened(prepared), verify: [.all])
        try model.prepare()
        eval(model)
    }

    static func mergeMetadata(
        _ incoming: [String: String], into metadata: inout [String: String], shard: String
    ) throws(BasaltError) {
        if metadata.isEmpty {
            metadata = incoming
            return
        }
        for (key, value) in incoming where key.hasPrefix(UniversalModelConverter.mxfp6MetadataPrefix) {
            if let prior = metadata[key], prior != value {
                throw .modelConfigurationInvalid(path: shard, reason: "conflicting MXFP6 descriptor '\(key)'")
            }
            metadata[key] = value
        }
    }
}

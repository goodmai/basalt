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
        for (key, value) in incoming where key.hasPrefix(UniversalModelConverter.mxfp6MetadataPrefix)
            || key.hasPrefix(FisherQuantHiFloat4MLX.metadataPrefix) || key.hasSuffix(".spec") {
            if let prior = metadata[key], prior != value {
                throw .modelConfigurationInvalid(path: shard, reason: "conflicting quantization descriptor '\(key)'")
            }
            metadata[key] = value
        }
    }
}

enum NativePackedLoader {
    case mxfp6(MXFP6NativeLoader.Configuration)
    case hiFloat4(Data, DType)
    case d4s4(Data, DType)
    case lamq(Data, LAMQPackedLoader)

    init?(_ fields: [String: Any], lamqManifest: Data? = nil) throws {
        if let lamq = try LAMQPackedLoader(fields, data: lamqManifest) {
            var dense = fields
            dense.removeValue(forKey: LAMQUniversalConverter.configKey)
            self = .lamq(try JSONSerialization.data(withJSONObject: dense), lamq)
            return
        }
        if let config = try MXFP6NativeLoader.Configuration(fields) {
            self = .mxfp6(config)
            return
        }
        guard let q = fields["quantization"] as? [String: Any] else { return nil }
        let mode = q["mode"] as? String
        let method = q["quant_method"] as? String
        if method == "d4s4" || method == "lattice:d4" {
            let data = try D4S4NativeLoader.denseConfiguration(fields, quantization: q)
            self = .d4s4(data, HFBlockFP8NativeLoader.resolveTargetDType(from: fields))
            return
        }
        guard mode == "hifloat4" || method == "hifloat4" else { return nil }
        guard mode == method, fields["quantization_config"] == nil, q["bits"] as? Int == 4,
              q["group1_size"] as? Int == HiFloat4Config.defaultGroup1Size,
              q["group2_size"] as? Int == HiFloat4Config.defaultGroup2Size else {
            throw BasaltError.modelConfigurationInvalid(path: "config.json", reason: "inconsistent HiFloat4 quantization")
        }
        var dense = fields
        dense.removeValue(forKey: "quantization")
        self = .hiFloat4(try JSONSerialization.data(withJSONObject: dense), HFBlockFP8NativeLoader.resolveTargetDType(from: fields))
    }

    var configData: Data {
        switch self {
        case .mxfp6(let config): config.configData
        case .hiFloat4(let data, _), .d4s4(let data, _), .lamq(let data, _): data
        }
    }

    private var name: String {
        switch self {
        case .mxfp6: "MXFP6"
        case .hiFloat4: "HiFloat4"
        case .d4s4: "D4S4"
        case .lamq(_, let loader): loader.manifest.target
        }
    }

    static func loadContainer(
        from directory: URL, tokenizerLoader: any TokenizerLoader = DefaultTokenizerLoader()
    ) async throws -> ModelContainer? {
        guard let source = try NativeCheckpointConfiguration(in: directory) else { return nil }
        let manifest = try LAMQPackedLoader.manifestURL(in: directory, fields: source.fields).map {
            try HubPathContainment.readContainedFile($0, under: directory)
        }
        guard let loader = try NativePackedLoader(source.fields, lamqManifest: manifest) else { return nil }
        return try await NativeCheckpointConfiguration.loadModel(
            from: directory, configData: loader.configData, tokenizerLoader: tokenizerLoader
        ) { model in
            try NativeCheckpointConfiguration.loadWeights(from: directory, model: model, format: loader.name) { weights, metadata in
                try loader.prepare(weights, metadata: metadata, model: model, headersOnly: false)
            }
        }
    }

    func prepare(
        _ raw: [String: MLXArray], metadata: [String: String], model: any LanguageModel, headersOnly: Bool
    ) throws -> [String: MLXArray] {
        switch self {
        case .mxfp6(let config):
            try MXFP6NativeLoader.prepareWeights(raw, metadata: metadata, model: model, config: config)
        case .lamq(_, let loader):
            try loader.prepare(raw, metadata: metadata, model: model, headersOnly: headersOnly)
        case .d4s4(_, let dtype):
            try D4S4NativeLoader.prepareWeights(raw, metadata: metadata, model: model, dtype: dtype, headersOnly: headersOnly)
        case .hiFloat4(_, let dtype):
            try HiFloat4NativeLoader.prepareWeights(raw, metadata: metadata, model: model, dtype: dtype, headersOnly: headersOnly)
        }
    }
}

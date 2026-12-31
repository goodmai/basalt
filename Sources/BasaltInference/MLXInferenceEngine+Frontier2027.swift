import BasaltCore
import Foundation
import MLXLLM
import MLXLMCommon
import MLXVLM

extension MLXInferenceEngine {
    static func registerFrontier2027Aliases() async {
        let llmRegistry = LLMTypeRegistry.shared
        let vlmRegistry = VLMTypeRegistry.shared
        for type in MatFormerModel.modelTypes {
            await llmRegistry.registerModelType(type) { try MatFormerModel(configurationData: $0) }
            await vlmRegistry.registerModelType(type) { try MatFormerModel(configurationData: $0) }
        }
        for type in HNetModel.modelTypes {
            await llmRegistry.registerModelType(type) { try HNetModel(configurationData: $0) }
        }
        for type in LLaDA2MoEModel.modelTypes {
            await llmRegistry.registerModelType(type) { try LLaDA2MoEModel(configurationData: $0) }
        }
        for type in GatedDeltaNetStandaloneModel.modelTypes {
            await llmRegistry.registerModelType(type) { try GatedDeltaNetStandaloneModel(configurationData: $0) }
        }
        for type in Dory2Model.modelTypes { await llmRegistry.registerModelType(type) { try Dory2Model(configurationData: $0) } }
        await Qwen3ASRModel.registerAliases()
    }

    public static func detectFrontier2027ModelType(
        at directory: URL,
        configJSON: [String: Any]
    ) -> String? {
        if HNetDetectionCore.isHNetConfig(jsonObject: configJSON) {
            return "hnet"
        }
        if MatFormerDetectionCore.detectMatFormerConfig(jsonObject: configJSON) {
            return MatFormerModel.modelType
        }
        if TitansInferenceMemoryWrapper.isWrapperConfig(configJSON) {
            return "titans_mac"
        }
        let architectures = (configJSON["architectures"] as? [String] ?? []).map { $0.lowercased() }
        let modelType = (configJSON["model_type"] as? String)?.lowercased() ?? ""
        if modelType == LLaDA2MoEModel.modelType || architectures.contains("llada2moemodellm") {
            return LLaDA2MoEModel.modelType
        }
        if modelType == GatedDeltaNetStandaloneModel.modelType || architectures.contains("gateddeltanetforcausallm") {
            return GatedDeltaNetStandaloneModel.modelType
        }
        if modelType == Dory2Model.modelType || architectures.contains("dory2forcausallm") { return Dory2Model.modelType }
        if modelType.isEmpty && architectures.isEmpty && HNetDetectionCore.detectDirectory(at: directory) {
            return "hnet"
        }
        return nil
    }

    public static func detectRawHNetConversionDirectory(at directory: URL) -> Bool {
        ModelCache.config(at: directory) == nil && HNetDetectionCore.detectDirectory(at: directory)
    }

    static func loadFrontier2027OverrideContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        let configURL = directory.appending(component: "config.json")
        guard let rawConfig = try? Data(contentsOf: configURL),
              let json = (try? JSONSerialization.jsonObject(with: rawConfig)) as? [String: Any],
              let detectedType = detectFrontier2027ModelType(at: directory, configJSON: json)
        else {
            return nil
        }
        let rawModelType = (json["model_type"] as? String)?.lowercased() ?? ""
        guard !rawModelType.isEmpty, detectedType.lowercased() != rawModelType else {
            return nil
        }
        guard let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: rawConfig) else {
            return nil
        }
        await registerAliases()
        let headerSummary = BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory)
        let model = try await createFrontier2027OverrideModel(detectedType: detectedType, rawConfig: rawConfig)
        try preflightFrontier2027Checkpoint(model: model, headerSummary: headerSummary)
        try InjectedBiasLoader.installIfPresent(in: directory, model: model)
        if let perLayer = base.perLayerQuantization {
            try perLayer.installUntouchedQuantized(
                in: model,
                scaleKeys: headerSummary.scaleKeys,
                globalScaleKeys: headerSummary.globalScaleKeys,
                onlyPrefixMismatched: true
            )
        }
        let llmFamily = ExpertStreamingLoader.Family(types: LLMModelFactory.shared.typeRegistry) {
            LLMModelFactory(typeRegistry: $0, modelRegistry: LLMRegistry.shared)
        }
        let request = ModelContainerLoadRequest(
            weightDirectory: directory,
            configDirectory: directory,
            base: base,
            modelType: base.modelType,
            headerSummary: headerSummary,
            quantizationForSanitized: base.perLayerQuantization
        )
        return try await request.finalize(model: model, family: llmFamily, tokenizerLoader: tokenizerLoader)
    }

    static func requiresFrontier2027Preflight(modelType: String) -> Bool {
        let lower = modelType.lowercased()
        return MatFormerModel.modelTypes.contains(lower)
            || TitansModel.modelTypes.contains(lower)
            || LLaDA2MoEModel.modelTypes.contains(lower)
    }

    static func preflightFrontier2027Checkpoint(
        model: any LanguageModel,
        headerSummary: SafetensorsHeaderSummary
    ) throws(BasaltError) {
        if !headerSummary.unsafeIndexedShards.isEmpty {
            let preview = headerSummary.unsafeIndexedShards.prefix(4).joined(separator: ", ")
            throw .modelConfigurationInvalid(
                path: preview,
                reason: "Unsafe shard path outside checkpoint directory: \(preview)"
            )
        }
        if !headerSummary.unreadableShards.isEmpty {
            let preview = headerSummary.unreadableShards.prefix(4).joined(separator: ", ")
            throw .modelConfigurationInvalid(
                path: preview,
                reason: "Unreadable safetensors header in selected weight shard: \(preview)"
            )
        }
        let allKeys = headerSummary.allKeys
        if let titans = model as? TitansModel {
            try titans.validateWrapperMemoryCoverage(rawKeys: allKeys)
        }
        if let matformer = model as? MatFormerModel {
            try MatFormerModel.validateNoAliasCollisions(
                in: allKeys,
                tieWordEmbeddings: matformer.configuration.tieWordEmbeddings
            )
        }
        if let llada = model as? LLaDA2MoEModel {
            try LLaDA2MoECheckpoint.validateNoAliasCollisions(in: allKeys, config: llada.configuration)
        }
    }

    private static func createFrontier2027OverrideModel(
        detectedType: String,
        rawConfig: Data
    ) async throws -> any LanguageModel {
        if detectedType == "titans_mac" {
            return try TitansModel(wrapperConfigurationData: rawConfig)
        }
        return try await LLMTypeRegistry.shared.createModel(configuration: rawConfig, modelType: detectedType)
    }
}

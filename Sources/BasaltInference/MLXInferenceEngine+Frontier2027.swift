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
    }

    public static func detectFrontier2027ModelType(
        at directory: URL,
        configJSON: [String: Any]
    ) -> String? {
        if HNetDetectionCore.detectDirectory(at: directory) || HNetDetectionCore.isHNetConfig(jsonObject: configJSON) {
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
        return nil
    }
}

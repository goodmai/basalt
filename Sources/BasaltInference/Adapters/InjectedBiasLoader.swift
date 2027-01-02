import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

package enum InjectedBiasLoader {
    package static let configKey = "basalt_injected_biases"

    package static func hasInjectedBiases(in directory: URL) -> Bool {
        guard let config = try? NativeCheckpointConfiguration(in: directory) else { return false }
        return hasInjectedBiases(config)
    }

    private static func hasInjectedBiases(_ config: NativeCheckpointConfiguration) -> Bool {
        guard let flag = config.fields[configKey] as? NSNumber, CFGetTypeID(flag) == CFBooleanGetTypeID() else {
            return false
        }
        return flag.boolValue
    }

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        guard let config = try NativeCheckpointConfiguration(in: directory), hasInjectedBiases(config) else { return nil }
        guard let modelType = config.modelType else {
            throw BasaltError.inferenceError("InjectedBiasLoader: missing model_type in config.json")
        }
        await MLXInferenceEngine.registerAliases()
        let base = try? JSONDecoder.json5().decode(BaseConfiguration.self, from: config.data)
        let headerSummary = BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory)
        let biasKeys = Set(headerSummary.allKeys.filter { $0.hasSuffix(".bias") })
        let needsFrontierPreflight = MLXInferenceEngine.requiresFrontier2027Preflight(modelType: modelType)
        var failure: (any Error)?
        for family in ExpertStreamingLoader.families where await family.types.contains(modelType) {
            do {
                let model = try await family.types.createModel(configuration: config.data, modelType: modelType)
                if needsFrontierPreflight {
                    try MLXInferenceEngine.preflightFrontier2027Checkpoint(
                        model: model,
                        headerSummary: headerSummary
                    )
                }
                try installInjectedBiases(biasKeys: biasKeys, in: model)
                try base?.perLayerQuantization?.installUntouchedQuantized(
                    in: model,
                    scaleKeys: headerSummary.scaleKeys,
                    globalScaleKeys: headerSummary.globalScaleKeys,
                    onlyPrefixMismatched: !headerSummary.needsVLMQwen35SanitizeWithMLXFormat)
                let request = ModelContainerLoadRequest(
                    weightDirectory: directory,
                    configDirectory: directory,
                    base: base,
                    modelType: modelType,
                    headerSummary: headerSummary,
                    quantizationForSanitized: nil)
                return try await request.finalize(model: model, family: family, tokenizerLoader: tokenizerLoader)
            } catch {
                failure = error
            }
        }
        throw failure ?? BasaltError.inferenceError("InjectedBiasLoader: no model factory knows model_type \(modelType)")
    }

    package static func installIfPresent(in directory: URL, model: Module) throws(BasaltError) {
        guard hasInjectedBiases(in: directory) else { return }
        try installInjectedBiases(biasKeys: safetensorsBiasKeys(in: directory), in: model)
    }

    static func installInjectedBiases(biasKeys: Set<String>, in model: Module) throws(BasaltError) {
        var updates: [(String, Module)] = []
        for (path, leaf) in model.leafModules().flattened() {
            let matched = LayerPathCandidates.candidates(for: path).contains { biasKeys.contains("\($0).bias") }
            guard matched, let updated = leafWithInjectedBias(leaf) else { continue }
            updates.append((path, updated))
        }
        guard !updates.isEmpty else { return }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        model.invalidateCompiledTraces()
    }

    private static func leafWithInjectedBias(_ leaf: Module) -> Module? {
        if let rgs = leaf as? Raon1GlobalScaledLinear, rgs.bias == nil {
            return Raon1GlobalScaledLinear(
                weight: rgs.weight,
                scales: rgs.scales,
                globalScale: rgs.globalScale,
                bias: MLXArray.zeros([rgs.shape.0], dtype: .bfloat16)
            )
        }
        if type(of: leaf) == QuantizedLinear.self, let ql = leaf as? QuantizedLinear, ql.bias == nil {
            let dt: DType = ql.scales.dtype.isFloatingPoint ? ql.scales.dtype : .bfloat16
            return QuantizedLinear(
                weight: ql.weight,
                bias: MLXArray.zeros([ql.shape.0], dtype: dt),
                scales: ql.scales,
                biases: ql.biases,
                groupSize: ql.groupSize,
                bits: ql.bits,
                mode: ql.mode,
                globalScale: ql.globalScale
            )
        }
        guard !FullRankTrainer.isQuantizedModule(leaf), let linear = leaf as? Linear, linear.bias == nil else { return nil }
        return Linear(weight: linear.weight, bias: MLXArray.zeros([linear.shape.0], dtype: linear.weight.dtype))
    }

    static func safetensorsBiasKeys(in directory: URL) -> Set<String> {
        let summary = BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory)
        return Set(summary.allKeys.filter { $0.hasSuffix(".bias") })
    }
}

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public enum SpectralLoRAApplicator {
    @discardableResult
    public static func apply(
        to model: Module,
        rank: Int,
        scale: Float = 10.0,
        initMethod: AdapterInitMethod,
        layers: [Int]? = nil,
        targetSuffixes: [String]? = nil
    ) throws(BasaltError) -> (configuration: LoRAConfiguration, adaptedPaths: [String]) {
        try initMethod.validate(prefix: "spectral_lora")
        try AdapterMethod.lora(rank: rank, scale: scale).validate(prefix: "spectral_lora")
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "spectral_lora: an adapter is already applied; revert it before applying another")
        }
        let blocks = MLXInferenceEngine.loraBlocks(of: model)
        let spec = AdapterSpec(method: .lora(rank: rank, scale: scale), layers: layers, targetSuffixes: targetSuffixes)
        let targets = try PHMAdapterApplicator.resolveTargets(in: model, spec: spec, targetSuffixes: targetSuffixes)
        model.freeze()
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for target in targets {
            let wrapped = try SpectralLoRALinear.wrappedModule(
                linear: target.linear,
                rank: rank,
                scale: scale,
                initMethod: initMethod
            )
            replacements.append((target.fullPath, wrapped))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        let chosenFirst = layers?.min() ?? 0
        let layerCount = blocks.isEmpty ? 1 : max(1, blocks.count - chosenFirst)
        let keys = Array(Set(targets.map(\.relativeKey))).sorted()
        let config = LoRAConfiguration(
            numLayers: layerCount,
            fineTuneType: .lora,
            loraParameters: .init(rank: rank, scale: scale, keys: keys)
        )
        return (config, replacements.map(\.0))
    }

    public static func compensatedLoRAParameters(
        in model: Module
    ) -> (parameters: [String: MLXArray], exportRank: Int?, keys: [String]) {
        var out: [String: MLXArray] = [:]
        var exportRank: Int?
        var keys = Set<String>()
        for (path, module) in model.namedModules() {
            guard !path.isEmpty, let layer = module as? any SpectralLoRAAdapterLayer else { continue }
            let dtype = layer.loraA.dtype
            if layer.initMethod == .standard {
                out["\(path).lora_a"] = layer.loraA
                out["\(path).lora_b"] = layer.loraB
                exportRank = exportRank ?? layer.loraA.dim(1)
            } else {
                let aCat = concatenated([layer.loraA.asType(dtype), layer.initialLoraA.asType(dtype)], axis: 1)
                let bCat = concatenated([layer.loraB.asType(dtype), -layer.initialLoraB.asType(dtype)], axis: 0)
                eval(aCat, bCat)
                out["\(path).lora_a"] = aCat
                out["\(path).lora_b"] = bCat
                exportRank = exportRank ?? aCat.dim(1)
            }
            if let rel = PEFTLoRAReader.layerRelative(path) {
                keys.insert(rel)
            }
        }
        return (out, exportRank, keys.sorted())
    }

    public static func saveCompensatedAdapter(
        configuration: LoRAConfiguration,
        initMethod: AdapterInitMethod,
        model: Module,
        to directory: URL
    ) throws {
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            let exported = compensatedLoRAParameters(in: model)
            guard !exported.parameters.isEmpty else {
                try MLXInferenceEngine.saveAdapter(configuration, model: model, to: directory)
                return
            }
            let effectiveRank = exported.exportRank ?? configuration.loraParameters.rank
            let effectiveKeys = exported.keys.isEmpty ? configuration.loraParameters.keys : exported.keys
            let effectiveConfig = LoRAConfiguration(
                numLayers: configuration.numLayers,
                fineTuneType: .lora,
                loraParameters: .init(
                    rank: effectiveRank,
                    scale: configuration.loraParameters.scale,
                    dropout: configuration.loraParameters.dropout,
                    keys: effectiveKeys
                )
            )
            let configData = try JSONEncoder().encode(effectiveConfig)
            if initMethod == .standard {
                try configData.write(to: directory.appending(component: "adapter_config.json"))
            } else if var jsonObject = try JSONSerialization.jsonObject(with: configData) as? [String: Any] {
                jsonObject["adapter_init"] = initMethod.rawValue
                jsonObject["source_rank"] = configuration.loraParameters.rank
                let enriched = try JSONSerialization.data(withJSONObject: jsonObject, options: [.sortedKeys])
                try enriched.write(to: directory.appending(component: "adapter_config.json"))
            }
            try MLX.save(arrays: exported.parameters, url: directory.appending(component: "adapters.safetensors"))
        }
    }
}

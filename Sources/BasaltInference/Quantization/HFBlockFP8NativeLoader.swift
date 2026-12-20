import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum HFBlockFP8NativeLoader {
    private static let supportedFP8Formats: Set<String> = ["e4m3", "e4m3fn", "float8_e4m3fn"]
    private static let companionSuffixes = [
        ".weight_scale_inv",
        ".weight_scale",
        ".input_scale",
        ".activation_scale",
    ]

    package static func isBlockFP8Checkpoint(at directory: URL) -> Bool {
        let configURL = directory.appending(component: "config.json")
        guard let configData = try? HubPathContainment.readContainedFile(configURL, under: directory),
              let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any],
              !hasNativeMLXQuantization(json),
              let parsed = try? HFExternalQuantParser.parse(configData: configData, path: configURL.path),
              case .standaloneFP8(let fp8Config) = parsed,
              supportedFP8Formats.contains(fp8Config.fmt.lowercased()) else {
            return false
        }
        return UniversalSourceReader.hasWeightScaleInv(in: directory)
            || UniversalSourceReader.hasTensorSuffix(".weight_scale", in: directory)
    }

    package static func resolveTargetDType(from json: [String: Any]) -> DType {
        let textCfg = json["text_config"] as? [String: Any]
        let raw = ((json["torch_dtype"] as? String)
            ?? (json["dtype"] as? String)
            ?? (textCfg?["torch_dtype"] as? String)
            ?? (textCfg?["dtype"] as? String)
            ?? "bfloat16").lowercased()
        if raw == "float16" || raw == "fp16" || raw == "f16" { return .float16 }
        if raw == "float32" || raw == "fp32" || raw == "f32" { return .float32 }
        return .bfloat16
    }

    package static func dequantizeWeights(
        _ rawWeights: [String: MLXArray],
        config: HFStandaloneFP8Config,
        dtype: DType,
        companionLookup: ((String) throws -> MLXArray?)? = nil
    ) throws -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(rawWeights.count)
        for key in rawWeights.keys.sorted() {
            if isCompanionKey(key) { continue }
            guard let tensor = rawWeights[key] else { continue }
            if key.hasSuffix(".weight"), tensor.dtype == .uint8 {
                let stem = String(key.dropLast(".weight".count))
                if !config.isIgnored(stem) {
                    guard let scale = try resolveScale(stem: stem, in: rawWeights, lookup: companionLookup) else {
                        throw BasaltError.modelConfigurationInvalid(
                            path: key,
                            reason: "missing FP8 scale companion (.weight_scale_inv or .weight_scale)"
                        )
                    }
                    let deq = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
                        tensor,
                        scaleInv: scale,
                        blockSize: config.weightBlockSize,
                        dtype: dtype
                    )
                    eval(deq)
                    out[key] = deq
                    continue
                }
            }
            out[key] = tensor
        }
        return out
    }

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader = DefaultTokenizerLoader()
    ) async throws -> ModelContainer? {
        guard isBlockFP8Checkpoint(at: directory) else { return nil }
        return try await load(from: directory, tokenizerLoader: tokenizerLoader)
    }

    package static func load(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader = DefaultTokenizerLoader()
    ) async throws -> ModelContainer {
        let configURL = directory.appending(component: "config.json")
        let configData = try HubPathContainment.readContainedFile(configURL, under: directory)
        guard let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any],
              let parsed = try HFExternalQuantParser.parse(configData: configData, path: configURL.path),
              case .standaloneFP8(let fp8Config) = parsed else {
            throw BasaltError.modelConfigurationInvalid(
                path: configURL.path,
                reason: "checkpoint is not a standalone HF FP8 checkpoint"
            )
        }
        guard supportedFP8Formats.contains(fp8Config.fmt.lowercased()) else {
            throw BasaltError.modelConfigurationInvalid(
                path: configURL.path,
                reason: "unsupported HF FP8 format '\(fp8Config.fmt)'; expected e4m3"
            )
        }
        let targetDType = resolveTargetDType(from: json)
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
        await MLXInferenceEngine.registerAliases()
        let model = try await createModel(modelType: base.modelType, configData: configData, directory: directory)
        try InjectedBiasLoader.installIfPresent(in: directory, model: model)
        let tokenizer = try await tokenizerLoader.load(from: directory)
        try loadAndApplyWeights(from: directory, model: model, config: fp8Config, dtype: targetDType)
        let modelConfig = Qwen35MoEUnfusedLoader.buildModelConfiguration(directory: directory, base: base, model: model)
        let processor = try await Qwen35MoEUnfusedLoader.buildProcessor(
            directory: directory, model: model, configuration: modelConfig, tokenizer: tokenizer
        )
        return ModelContainer(
            context: ModelContext(configuration: modelConfig, model: model, processor: processor, tokenizer: tokenizer)
        )
    }
}

extension HFBlockFP8NativeLoader {
    private static func hasNativeMLXQuantization(_ json: [String: Any]) -> Bool {
        if let quant = json["quantization"] as? [String: Any],
           quant["bits"] != nil || quant["group_size"] != nil {
            return true
        }
        if let quant = json["quantization_config"] as? [String: Any],
           quant["bits"] != nil, quant["group_size"] != nil {
            return true
        }
        return false
    }

    private static func isCompanionKey(_ key: String) -> Bool {
        companionSuffixes.contains { key.hasSuffix($0) }
    }

    private static func resolveScale(
        stem: String,
        in weights: [String: MLXArray],
        lookup: ((String) throws -> MLXArray?)?
    ) throws -> MLXArray? {
        let invKey = stem + ".weight_scale_inv"
        if let scale = weights[invKey] { return scale }
        if let scale = try lookup?(invKey) { return scale }
        let scaleKey = stem + ".weight_scale"
        if let scale = weights[scaleKey] { return scale }
        return try lookup?(scaleKey)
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
        throw failure ?? BasaltError.inferenceError("HF block FP8 loader: unsupported model_type '\(modelType)'")
    }

    private static func loadAndApplyWeights(
        from directory: URL,
        model: any LanguageModel,
        config: HFStandaloneFP8Config,
        dtype: DType
    ) throws {
        let shards = try ExpertStreamingLoader.shardURLs(in: directory)
        guard !shards.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(path: directory.path, reason: "no safetensors shards found")
        }
        var companions = ShardCompanions(shards: shards)
        var weights: [String: MLXArray] = [:]
        var metadata: [String: String] = [:]
        for shard in shards {
            let (arrays, meta) = try loadArraysAndMetadata(url: shard)
            if metadata.isEmpty { metadata = meta }
            let scoped = try scopeCompanions(for: arrays, shard: shard, config: config, companions: &companions)
            let dequantized = try dequantizeWeights(scoped, config: config, dtype: dtype)
            weights.merge(dequantized) { _, new in new }
            Memory.clearCache()
        }
        let sanitized = Qwen35MoEUnfusedLoader.sanitizeForModel(model, weights: weights, metadata: metadata)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        try model.prepare()
        eval(model)
        Memory.clearCache()
    }

    private static func scopeCompanions(
        for arrays: [String: MLXArray],
        shard: URL,
        config: HFStandaloneFP8Config,
        companions: inout ShardCompanions
    ) throws -> [String: MLXArray] {
        var needed: [String] = []
        for (key, tensor) in arrays where key.hasSuffix(".weight") && tensor.dtype == .uint8 {
            let stem = String(key.dropLast(".weight".count))
            guard !config.isIgnored(stem) else { continue }
            let invKey = stem + ".weight_scale_inv"
            let scaleKey = stem + ".weight_scale"
            if arrays[invKey] == nil && arrays[scaleKey] == nil {
                needed.append(invKey)
                needed.append(scaleKey)
            }
        }
        guard !needed.isEmpty else { return arrays }
        return try companions.scope(needed, over: arrays, shard: shard)
    }
}

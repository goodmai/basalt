import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum HFGPTQNativeLoader {
    private static let companionSuffixes = [".scales", ".qzeros", ".g_idx"]
    private static let supportedAxes: Set<HFInt4PackingAxis> = [.inputRows, .outputColumns]

    package static func isGPTQOrAWQCheckpoint(at directory: URL) -> Bool {
        let configURL = directory.appending(component: "config.json")
        guard let configData = try? HubPathContainment.readContainedFile(configURL, under: directory),
              let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any],
              !hasNativeMLXQuantization(json),
              let parsed = try? HFExternalQuantParser.parse(configData: configData, path: configURL.path),
              case .packedInt4(let cfg) = parsed,
              cfg.bits == 4,
              supportedAxes.contains(cfg.packingAxis)
        else { return false }
        return UniversalSourceReader.hasTensorSuffix(".qweight", in: directory)
    }

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader = DefaultTokenizerLoader()
    ) async throws -> ModelContainer? {
        guard isGPTQOrAWQCheckpoint(at: directory) else { return nil }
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
              case .packedInt4(let cfg) = parsed,
              cfg.bits == 4,
              supportedAxes.contains(cfg.packingAxis)
        else {
            throw BasaltError.modelConfigurationInvalid(
                path: configURL.path,
                reason: "checkpoint is not a supported 4-bit HF GPTQ/AWQ checkpoint"
            )
        }
        let targetDType = HFBlockFP8NativeLoader.resolveTargetDType(from: json)
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
        await MLXInferenceEngine.registerAliases()
        let model = try await createModel(modelType: base.modelType, configData: configData, directory: directory)
        try InjectedBiasLoader.installIfPresent(in: directory, model: model)
        let tokenizer = try await tokenizerLoader.load(from: directory)
        try loadAndApplyWeights(from: directory, model: model, config: cfg, dtype: targetDType)
        let modelConfig = Qwen35MoEUnfusedLoader.buildModelConfiguration(directory: directory, base: base, model: model)
        let processor = try await Qwen35MoEUnfusedLoader.buildProcessor(
            directory: directory, model: model, configuration: modelConfig, tokenizer: tokenizer
        )
        return ModelContainer(
            context: ModelContext(configuration: modelConfig, model: model, processor: processor, tokenizer: tokenizer)
        )
    }

    package static func dequantizeWeights(
        _ rawWeights: [String: MLXArray],
        config: HFPackedInt4Config,
        dtype: DType
    ) throws -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(rawWeights.count)
        for key in rawWeights.keys.sorted() {
            if isCompanionKey(key) { continue }
            guard let tensor = rawWeights[key] else { continue }
            if key.hasSuffix(".qweight") {
                let stem = String(key.dropLast(".qweight".count))
                guard let scales = rawWeights[stem + ".scales"] else {
                    throw BasaltError.modelConfigurationInvalid(
                        path: key,
                        reason: "missing GPTQ/AWQ scales companion for '\(stem)'"
                    )
                }
                let qzeros = rawWeights[stem + ".qzeros"]
                let gIdx = rawWeights[stem + ".g_idx"]
                let deq = try HFExternalQuantImporter.dequantizePackedInt4ZeroPoint(
                    qweight: tensor, scales: scales, qzeros: qzeros, gIdx: gIdx, config: config, dtype: dtype
                )
                eval(deq)
                out[stem + ".weight"] = deq
                continue
            }
            out[key] = tensor
        }
        return out
    }
}

extension HFGPTQNativeLoader {
    private static func hasNativeMLXQuantization(_ json: [String: Any]) -> Bool {
        if let quant = json["quantization"] as? [String: Any],
           quant["bits"] != nil || quant["group_size"] != nil {
            return true
        }
        return false
    }

    private static func isCompanionKey(_ key: String) -> Bool {
        companionSuffixes.contains { key.hasSuffix($0) }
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
        throw failure ?? BasaltError.inferenceError("HF GPTQ/AWQ loader: unsupported model_type '\(modelType)'")
    }

    private static func loadAndApplyWeights(
        from directory: URL,
        model: any LanguageModel,
        config: HFPackedInt4Config,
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
            let scoped = try scopeCompanions(for: arrays, shard: shard, companions: &companions)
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
        companions: inout ShardCompanions
    ) throws -> [String: MLXArray] {
        var needed: [String] = []
        for key in arrays.keys where key.hasSuffix(".qweight") {
            let stem = String(key.dropLast(".qweight".count))
            for suffix in companionSuffixes {
                let candidate = stem + suffix
                if arrays[candidate] == nil {
                    needed.append(candidate)
                }
            }
        }
        guard !needed.isEmpty else { return arrays }
        return try companions.scope(needed, over: arrays, shard: shard)
    }
}

import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

enum HYV4FlashMixedLoader {
    static func loadIfPresent(
        from directory: URL, budget: ByteCount, kvBytes: ByteCount, tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        guard let source = try NativeCheckpointConfiguration(in: directory),
              try HYV4FlashMixedConfiguration.matches(source.fields) else { return nil }
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: source.data)
        let tokenizer = try await tokenizerLoader.load(from: directory)
        let model = try HYV4FlashModel(configurationData: source.data)
        try InjectedBiasLoader.installIfPresent(in: directory, model: model)
        let config = Qwen35MoEUnfusedLoader.buildModelConfiguration(directory: directory, base: base, model: model)
        let processor = TextProcessor(tokenizer: tokenizer, generator: model.messageGenerator(tokenizer: tokenizer))
        let available = FileCacheAwareAvailability.liveCleanAvailableBytes(totalRAM: Int64(clamping: ProcessInfo.processInfo.physicalMemory))
        let weightBudget = MLXInferenceEngine.fitBudget(min(budget, ByteCount(available)), reserving: kvBytes)
        try loadWeights(from: directory, into: model, budget: weightBudget)
        return ModelContainer(context: ModelContext(configuration: config, model: model, processor: processor, tokenizer: tokenizer))
    }

    private struct TextProcessor: UserInputProcessor {
        let tokenizer: any Tokenizer
        let generator: any MessageGenerator

        func prepare(input: UserInput) throws -> LMInput {
            guard input.images.isEmpty, input.videos.isEmpty, input.audios.isEmpty else {
                throw BasaltError.invalidRequestStructure(details: "Hy4.1 mixed checkpoint loading supports text inputs only")
            }
            let tokens = try tokenizer.applyChatTemplate(
                messages: generator.generate(from: input), tools: input.tools, additionalContext: input.additionalContext
            )
            return LMInput(tokens: MLXArray(tokens))
        }
    }

    static func loadWeights(from directory: URL, into model: HYV4FlashModel, budget: ByteCount) throws {
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        let shards = try manifest.shardURLs.map { try SafetensorsShard(url: $0) }
        guard let setup = try model.prepareDiskEngram(
            shards: shards, allowedKeysByShard: manifest.allowedKeysByShard,
            maxCacheBytes: ModelFitAnalyzer.defaultNGramRowCacheBytes, bypassOSPageCache: true
        ) else { throw BasaltError.inferenceError("Expected disk-backed Hy4.1 Engram tables") }
        do {
            setup.attachEngramTables(to: model)
            try model.update(
                parameters: ModuleParameters.unflattened(prepare(shards: shards, manifest: manifest, model: model, budget: budget)),
                verify: .all
            )
            try model.prepare()
            for layer in model.model.layers {
                try Task.checkCancellation()
                eval(layer)
            }
            eval(model)
        } catch {
            setup.closeAll()
            throw error
        }
    }

    static func prepare(
        shards: [SafetensorsShard], manifest: SafetensorsIndexManifest, model: HYV4FlashModel, budget: ByteCount
    ) throws -> [String: MLXArray] {
        var weights = try residentWeights(shards: shards, manifest: manifest, config: model.config)
        try checkBudget(weights, budget: budget)
        let packed = try takePacked(from: &weights, config: model.config)
        try decodeProjections(&weights, model: model)
        let report = try HYV4FlashINT4Loader.applyINT4Weights(packed, to: model, materialize: false)
        guard report.denseSwitchModulesBound == 0, report.quantizedDFlyModulesBound == 4 else {
            throw BasaltError.inferenceError("Hy4.1 mixed checkpoint requires native affine INT4 modules")
        }
        let paths = Set(report.boundPaths)
        for (key, value) in model.parameters().flattened() {
            guard let split = key.lastIndex(of: "."), paths.contains(String(key[..<split])) else { continue }
            guard weights.updateValue(value, forKey: key) == nil else {
                throw BasaltError.modelConfigurationInvalid(path: key, reason: "Conflicting dense and packed Hy4.1 parameters")
            }
        }
        try validateKeys(weights, model: model)
        return weights
    }

    private static func residentWeights(
        shards: [SafetensorsShard], manifest: SafetensorsIndexManifest, config: HYV4FlashConfiguration
    ) throws -> [String: MLXArray] {
        var raw: [String: MLXArray] = [:]
        for shard in shards {
            try Task.checkCancellation()
            let allowed = manifest.allowedKeys(forShard: shard.url.lastPathComponent)
            let keys = allowed ?? Set(shard.entries.keys).subtracting(["__metadata__"])
            guard keys.contains(where: { ModelFitAnalyzer.hyV4FlashEngramLayer(for: $0) == nil }) else { continue }
            let arrays = try MLX.loadArrays(url: shard.url)
            for name in keys where ModelFitAnalyzer.hyV4FlashEngramLayer(for: name) == nil {
                let key = HYV4FlashCheckpoint.canonicalizeKey(name)
                guard let array = arrays[name], raw[key] == nil,
                      let entry = shard.entries[name] as? [String: Any],
                      validStorage(array, key: key, header: entry) else {
                    throw BasaltError.modelConfigurationInvalid(path: name, reason: "Missing, duplicate or unsupported Hy4.1 tensor")
                }
                raw[key] = array
            }
        }
        let reductions = try validateEngram(raw, config: config)
        let mapped = HYV4FlashCheckpoint.sanitize(raw, config: config)
        guard raw.count - mapped.count == reductions else {
            throw BasaltError.inferenceError("Unexpected dropped or colliding Hy4.1 checkpoint keys")
        }
        return mapped
    }
}

extension HYV4FlashMixedLoader {
    private static func takePacked(
        from weights: inout [String: MLXArray], config: HYV4FlashConfiguration
    ) throws -> [String: MLXArray] {
        var keys: [String] = []
        for index in 0..<config.numHiddenLayers where config.isMoELayer(index) {
            let prefix = "model.layers.\(index).mlp."
            for role in HYV4FlashStackedExpertRole.allCases {
                keys.append(prefix + role.packedKeySuffix)
                keys.append(prefix + role.scaleKeySuffix)
            }
        }
        for role in HYV4FlashDFlyLogitCorrectionRole.allCases {
            let prefix = "dfly.logit_correction.\(role.rawValue).weight_"
            keys += [prefix + "packed", prefix + "scale", prefix + "shape"]
        }
        keys += ["dfly.lm_head.weight", "dfly.lm_head.weight_scale"]
        var packed: [String: MLXArray] = [:]
        for key in keys {
            guard let tensor = weights.removeValue(forKey: key) else {
                throw BasaltError.modelConfigurationInvalid(path: key, reason: "Missing mixed Hy4.1 tensor")
            }
            packed[key] = tensor
        }
        return packed
    }

    static func decodeProjections(_ weights: inout [String: MLXArray], model: HYV4FlashModel) throws {
        let block = HFWeightBlockSize(rows: 128, cols: 128)
        for (key, parameter) in model.parameters().flattened() where key.hasSuffix(".weight") {
            let group = HYV4FlashConverterPolicyCore.classifyCompressedTensorsGroup(for: key)
            guard group == .linearFP8Block128 || group == .draftFP8BlockDFly else { continue }
            try Task.checkCancellation()
            let shape = parameter.shape.map { ($0 + 127) / 128 }
            guard let fp8 = weights[key], fp8.dtype == .uint8, fp8.shape == parameter.shape, fp8.ndim == 2,
                  let scale = weights.removeValue(forKey: key + "_scale"), scale.shape == shape, scale.dtype == .bfloat16 else {
                throw BasaltError.modelConfigurationInvalid(path: key, reason: "Expected E4M3 projection and BF16 block-128 scales")
            }
            let decoded = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(fp8, scaleInv: scale, blockSize: block)
            eval(decoded)
            guard MLX.all(MLX.isFinite(decoded)).item(Bool.self) else {
                throw BasaltError.modelConfigurationInvalid(path: key, reason: "Non-finite Hy4.1 FP8 projection")
            }
            weights[key] = decoded
        }
        for (key, value) in weights where value.dtype == .uint8 || key.hasSuffix(".weight_scale") {
            throw BasaltError.modelConfigurationInvalid(path: key, reason: "Unexpected mixed Hy4.1 companion or undecoded FP8 tensor")
        }
    }
}

import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum HFGPTQNativeLoader {
    private static let companionSuffixes = [".scales", ".qzeros", ".g_idx"]
    private static let supportedAxes: Set<HFInt4PackingAxis> = [.inputRows, .outputColumns]
    private static let packedWordDTypes: Set<DType> = [.int32, .uint32]
    private static let floatDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    private static let integralDTypes: Set<DType> = [.int8, .uint8, .int16, .uint16, .int32, .uint32, .int64, .uint64]
    private static let denseZeroPointDTypes: Set<DType> = [
        .int8, .uint8, .int16, .uint16, .int32, .uint32, .float16, .bfloat16, .float32,
    ]

    package static func isGPTQOrAWQCheckpoint(at directory: URL) -> Bool {
        let configURL = directory.appending(component: "config.json")
        guard let configData = try? HubPathContainment.readContainedFile(configURL, under: directory),
              let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any],
              !hasNativeMLXQuantization(json)
        else { return false }
        let quantMethod = extractQuantMethod(json)
        if let parsed = try? HFExternalQuantParser.parse(configData: configData, path: configURL.path) {
            if case .packedInt4(let cfg) = parsed, cfg.method == .gptq || cfg.method == .awq {
                return hasQWeightKey(in: directory)
            }
            return false
        }
        return quantMethod == "gptq" || quantMethod == "awq"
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
              case .packedInt4(let cfg) = parsed
        else {
            throw BasaltError.modelConfigurationInvalid(
                path: configURL.path,
                reason: "checkpoint is not a supported 4-bit HF GPTQ/AWQ checkpoint"
            )
        }
        try validateRawQuantJSON(json, method: cfg.method, path: configURL.path)
        try validateConfig(cfg, path: configURL.path)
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
        try validateConfig(config, path: config.detectedFormatLabel)
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(rawWeights.count)
        for key in rawWeights.keys.sorted() {
            if isCompanionKey(key) { continue }
            guard let tensor = rawWeights[key] else { continue }
            if key.hasSuffix(".qweight") {
                let stem = String(key.dropLast(".qweight".count))
                let targetKey = stem + ".weight"
                guard out[targetKey] == nil else {
                    throw BasaltError.modelConfigurationInvalid(
                        path: targetKey,
                        reason: "duplicate output weight collision for '\(targetKey)'"
                    )
                }
                let scales = rawWeights[stem + ".scales"]
                let qzeros = rawWeights[stem + ".qzeros"]
                let gIdx = rawWeights[stem + ".g_idx"]
                let checkedScales = try validateLayerTensors(
                    stem: stem, qweight: tensor, scales: scales, qzeros: qzeros, gIdx: gIdx, config: config
                )
                let deq = try HFExternalQuantImporter.dequantizePackedInt4ZeroPoint(
                    qweight: tensor, scales: checkedScales, qzeros: qzeros, gIdx: gIdx, config: config, dtype: dtype
                )
                eval(deq)
                out[targetKey] = deq
                continue
            }
            guard out[key] == nil else {
                throw BasaltError.modelConfigurationInvalid(
                    path: key,
                    reason: "duplicate output weight collision for '\(key)'"
                )
            }
            out[key] = tensor
        }
        return out
    }

    private static func validateConfig(_ config: HFPackedInt4Config, path: String) throws(BasaltError) {
        guard config.bits == 4, supportedAxes.contains(config.packingAxis) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "unsupported HF GPTQ/AWQ bits=\(config.bits) or axis=\(config.packingAxis)"
            )
        }
        switch config.method {
        case .awq:
            let version = (config.version ?? "gemm").lowercased()
            guard version == "gemm" else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "unsupported AWQ version '\(version)'; only 'gemm' layout is supported"
                )
            }
        case .gptq:
            let format = (config.version ?? "gptq").lowercased()
            guard format == "gptq" || format == "gptq_v2" else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "unsupported GPTQ checkpoint_format '\(format)'; expected 'gptq' or 'gptq_v2'"
                )
            }
        case .compressedTensors, .autoRound:
            throw .modelConfigurationInvalid(
                path: path,
                reason: "unsupported quant_method '\(config.method.rawValue)' in HFGPTQNativeLoader"
            )
        }
    }
}

extension HFGPTQNativeLoader {
    private static func validateLayerTensors(
        stem: String,
        qweight: MLXArray,
        scales: MLXArray?,
        qzeros: MLXArray?,
        gIdx: MLXArray?,
        config: HFPackedInt4Config
    ) throws(BasaltError) -> MLXArray {
        guard qweight.ndim == 2, qweight.dim(0) > 0, qweight.dim(1) > 0,
              packedWordDTypes.contains(qweight.dtype)
        else {
            throw .modelConfigurationInvalid(
                path: stem + ".qweight",
                reason: "expected 2D int32/uint32 qweight, got shape \(qweight.shape) dtype \(qweight.dtype)"
            )
        }
        let (k, n) = config.packingAxis == .outputColumns
            ? (qweight.dim(0), qweight.dim(1) * 8)
            : (qweight.dim(0) * 8, qweight.dim(1))
        let expectedGroups = try resolveExpectedGroups(stem: stem, inFeatures: k, config: config)
        let checkedScales = try validateScales(stem: stem, scales: scales, groups: expectedGroups, outFeatures: n)
        try validateQZeros(stem: stem, qzeros: qzeros, groups: expectedGroups, outFeatures: n, config: config)
        try validateGIdx(stem: stem, gIdx: gIdx, inFeatures: k, groups: expectedGroups, config: config)
        return checkedScales
    }

    private static func resolveExpectedGroups(
        stem: String,
        inFeatures: Int,
        config: HFPackedInt4Config
    ) throws(BasaltError) -> Int {
        if config.groupSize == -1 { return 1 }
        guard config.groupSize > 0, inFeatures.isMultiple(of: config.groupSize) else {
            throw .modelConfigurationInvalid(
                path: stem,
                reason: "inFeatures \(inFeatures) incompatible with group_size \(config.groupSize)"
            )
        }
        return inFeatures / config.groupSize
    }

    private static func validateScales(
        stem: String,
        scales: MLXArray?,
        groups: Int,
        outFeatures: Int
    ) throws(BasaltError) -> MLXArray {
        guard let scales else {
            throw .modelConfigurationInvalid(path: stem + ".qweight", reason: "missing GPTQ/AWQ scales companion for '\(stem)'")
        }
        guard scales.ndim == 2, scales.dim(0) == groups, scales.dim(1) == outFeatures,
              floatDTypes.contains(scales.dtype)
        else {
            throw .modelConfigurationInvalid(
                path: stem + ".scales",
                reason: "expected floating scales [\(groups), \(outFeatures)], got \(scales.shape) dtype \(scales.dtype)"
            )
        }
        return scales
    }

    private static func validateQZeros(
        stem: String,
        qzeros: MLXArray?,
        groups: Int,
        outFeatures: Int,
        config: HFPackedInt4Config
    ) throws(BasaltError) {
        guard let qzeros else {
            guard config.symmetric else {
                throw .modelConfigurationInvalid(path: stem + ".qzeros", reason: "missing required qzeros companion for asymmetric '\(stem)'")
            }
            return
        }
        guard qzeros.ndim == 2, qzeros.dim(0) == groups else {
            throw .modelConfigurationInvalid(path: stem + ".qzeros", reason: "unexpected qzeros shape \(qzeros.shape) for \(groups) groups")
        }
        if outFeatures.isMultiple(of: 8) && qzeros.dim(1) == outFeatures / 8 {
            guard packedWordDTypes.contains(qzeros.dtype) else {
                throw .modelConfigurationInvalid(path: stem + ".qzeros", reason: "packed qzeros must be int32/uint32, got \(qzeros.dtype)")
            }
            return
        }
        if qzeros.dim(1) == outFeatures {
            guard denseZeroPointDTypes.contains(qzeros.dtype) else {
                throw .modelConfigurationInvalid(path: stem + ".qzeros", reason: "unsupported qzeros dtype \(qzeros.dtype)")
            }
            return
        }
        throw .modelConfigurationInvalid(path: stem + ".qzeros", reason: "unexpected qzeros shape \(qzeros.shape) for [\(groups), \(outFeatures)]")
    }

    private static func validateGIdx(
        stem: String,
        gIdx: MLXArray?,
        inFeatures: Int,
        groups: Int,
        config: HFPackedInt4Config
    ) throws(BasaltError) {
        guard let gIdx else {
            if config.method == .gptq && config.activationOrder && groups > 1 {
                throw .modelConfigurationInvalid(path: stem + ".g_idx", reason: "missing required g_idx companion for desc_act multi-group '\(stem)'")
            }
            return
        }
        guard gIdx.ndim == 1, gIdx.dim(0) == inFeatures, integralDTypes.contains(gIdx.dtype) else {
            throw .modelConfigurationInvalid(
                path: stem + ".g_idx",
                reason: "expected 1D integral g_idx [\(inFeatures)], got \(gIdx.shape) dtype \(gIdx.dtype)"
            )
        }
        let g64 = gIdx.asType(.int64)
        let minIdx = g64.min().item(Int64.self)
        let maxIdx = g64.max().item(Int64.self)
        guard minIdx >= 0, maxIdx < Int64(groups) else {
            throw .modelConfigurationInvalid(
                path: stem + ".g_idx",
                reason: "g_idx values [\(minIdx), \(maxIdx)] out of bounds for 0..<\(groups)"
            )
        }
    }
}

extension HFGPTQNativeLoader {
    private static func hasNativeMLXQuantization(_ json: [String: Any]) -> Bool {
        guard let quant = json["quantization"] as? [String: Any] else { return false }
        if let method = (quant["quant_method"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           method == "gptq" || method == "awq" {
            return false
        }
        return quant["bits"] != nil || quant["group_size"] != nil
    }

    private static func extractQuantDict(_ json: [String: Any]) -> [String: Any]? {
        let textCfg = json["text_config"] as? [String: Any]
        return (json["quantization_config"] as? [String: Any])
            ?? (json["quantization"] as? [String: Any])
            ?? (textCfg?["quantization_config"] as? [String: Any])
    }

    private static func extractQuantMethod(_ json: [String: Any]) -> String? {
        (extractQuantDict(json)?["quant_method"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
    }

    private static func hasQWeightKey(in directory: URL) -> Bool {
        let indexURL = directory.appending(component: SafetensorsIndexResolver.indexFilename)
        if FileManager.default.fileExists(atPath: indexURL.path) {
            guard let data = try? HubPathContainment.readContainedFile(indexURL, under: directory),
                  let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  let weightMap = root["weight_map"] as? [String: String]
            else { return true }
            return weightMap.keys.contains { $0.hasSuffix(".qweight") }
        }
        return UniversalSourceReader.hasTensorSuffix(".qweight", in: directory)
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
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        var companions = ShardCompanions(shards: manifest.shardURLs, allowedKeysByShard: manifest.allowedKeysByShard)
        try companions.validateNoDuplicateKeys(path: directory.path)
        var weights: [String: MLXArray] = [:]
        var metadata: [String: String] = [:]
        for shard in manifest.shardURLs {
            let (rawArrays, meta) = try loadArraysAndMetadata(url: shard)
            if metadata.isEmpty { metadata = meta }
            let arrays = try filterAllowedKeys(rawArrays, manifest: manifest, shard: shard)
            let scoped = try scopeCompanions(for: arrays, shard: shard, companions: &companions)
            let dequantized = try dequantizeWeights(scoped, config: config, dtype: dtype)
            for (key, value) in dequantized {
                guard weights[key] == nil else {
                    throw BasaltError.modelConfigurationInvalid(
                        path: shard.path,
                        reason: "duplicate output weight collision for '\(key)' across shards"
                    )
                }
                weights[key] = value
            }
            Memory.clearCache()
        }
        let sanitized = Qwen35MoEUnfusedLoader.sanitizeForModel(model, weights: weights, metadata: metadata)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        try model.prepare()
        eval(model)
        Memory.clearCache()
    }

    private static func filterAllowedKeys(
        _ rawArrays: [String: MLXArray],
        manifest: SafetensorsIndexManifest,
        shard: URL
    ) throws(BasaltError) -> [String: MLXArray] {
        guard let allowed = manifest.allowedKeys(forShard: shard.lastPathComponent) else {
            return rawArrays
        }
        for key in allowed.sorted() where rawArrays[key] == nil {
            throw .modelConfigurationInvalid(
                path: shard.path,
                reason: "indexed tensor '\(key)' missing from shard '\(shard.lastPathComponent)'"
            )
        }
        return rawArrays.filter { allowed.contains($0.key) }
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

extension HFGPTQNativeLoader {
    private static func validateRawQuantJSON(
        _ json: [String: Any],
        method: HFExternalInt4Method,
        path: String
    ) throws(BasaltError) {
        guard let quant = extractQuantDict(json) else { return }
        try validateRawIntegers(quant, path: path)
        try validateRawFlagsAndVersion(quant, method: method, path: path)
    }

    private static func isPresent(_ value: Any?) -> Bool {
        value != nil
    }

    private static func validateRawIntegers(_ quant: [String: Any], path: String) throws(BasaltError) {
        for key in ["bits", "w_bit"] where isPresent(quant[key]) {
            guard let n = quant[key] as? NSNumber, case .integer(4) = JSONNumber(n) else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid \(key) value in quantization_config; expected integer 4")
            }
        }
        for key in ["group_size", "q_group_size"] where isPresent(quant[key]) {
            guard let n = quant[key] as? NSNumber, case .integer(let g) = JSONNumber(n), g > 0 || g == -1 else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid \(key) value in quantization_config; expected positive integer or -1")
            }
        }
    }

    private static func validateRawFlagsAndVersion(
        _ quant: [String: Any],
        method: HFExternalInt4Method,
        path: String
    ) throws(BasaltError) {
        let boolKeys = method == .gptq ? ["sym", "desc_act"] : ["zero_point"]
        for key in boolKeys where isPresent(quant[key]) {
            guard let n = quant[key] as? NSNumber, case .boolean = JSONNumber(n) else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid boolean \(key) in quantization_config")
            }
        }
        let strKey = method == .gptq ? "checkpoint_format" : "version"
        if isPresent(quant[strKey]) {
            guard let s = quant[strKey] as? String, !s.isEmpty else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid string \(strKey) in quantization_config")
            }
        }
    }
}

import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum HFBlockFP8NativeLoader {
    private static let companionSuffixes = [
        ".weight_scale_inv",
        ".weight_scale",
        ".input_scale",
        ".activation_scale",
    ]

    package static func resolveFP8Format(_ raw: String) -> FP8Format? {
        switch raw.lowercased() {
        case "e4m3", "e4m3fn", "float8_e4m3fn": .e4m3fn
        case "e5m2", "float8_e5m2": .e5m2
        default: nil
        }
    }

    package static func isBlockFP8Checkpoint(at directory: URL) -> Bool {
        let configURL = directory.appending(component: "config.json")
        guard let configData = try? HubPathContainment.readContainedFile(configURL, under: directory),
              let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any] else { return false }
        if isExportedMXFP8(json) {
            let header = BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory)
            return hasMXFP8Storage(header.allKeys)
        }
        guard !hasNativeMLXQuantization(json),
              let parsed = try? HFExternalQuantParser.parse(configData: configData, path: configURL.path),
              case .standaloneFP8(let fp8Config) = parsed,
              resolveFP8Format(fp8Config.fmt) != nil else {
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
                        fmt: config.fmt,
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
        let json = try JSONSerialization.jsonObject(with: configData) as? [String: Any] ?? [:]
        let fp8Config = try isExportedMXFP8(json) ? nil : standaloneConfig(configData, path: configURL.path)
        let targetDType = resolveTargetDType(from: json)
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configData)
        await MLXInferenceEngine.registerAliases()
        let model = try await createModel(modelType: base.modelType, configData: configData, directory: directory)
        if MLXInferenceEngine.requiresFrontier2027Preflight(modelType: base.modelType) {
            try MLXInferenceEngine.preflightFrontier2027Checkpoint(
                model: model, headerSummary: BaseConfiguration.PerLayerQuantization.safetensorsHeaderSummary(in: directory))
        }
        try InjectedBiasLoader.installIfPresent(in: directory, model: model)
        let tokenizer = try await tokenizerLoader.load(from: directory)
        if let fp8Config {
            try loadAndApplyWeights(from: directory, model: model, config: fp8Config, dtype: targetDType)
        } else {
            try loadMXFP8Weights(from: directory, model: model, dtype: targetDType)
        }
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
    private static func standaloneConfig(_ data: Data, path: String) throws -> HFStandaloneFP8Config {
        guard let parsed = try HFExternalQuantParser.parse(configData: data, path: path),
              case .standaloneFP8(let fp8Config) = parsed else {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "checkpoint is not a standalone HF FP8 checkpoint"
            )
        }
        guard resolveFP8Format(fp8Config.fmt) != nil else {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "unsupported HF FP8 format '\(fp8Config.fmt)'; expected e4m3 or e5m2"
            )
        }
        return fp8Config
    }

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
        let scaleKey = stem + ".weight_scale"
        let invScale = try weights[invKey] ?? lookup?(invKey)
        let plainScale = try weights[scaleKey] ?? lookup?(scaleKey)
        if invScale != nil && plainScale != nil {
            throw BasaltError.modelConfigurationInvalid(
                path: invKey,
                reason: "conflicting FP8 scale aliases '.weight_scale_inv' and '.weight_scale' for '\(stem)'"
            )
        }
        return invScale ?? plainScale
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
            if arrays[invKey] == nil { needed.append(invKey) }
            if arrays[scaleKey] == nil { needed.append(scaleKey) }
        }
        guard !needed.isEmpty else { return arrays }
        return try companions.scope(needed, over: arrays, shard: shard)
    }
}

private struct PendingBlockFP8 {
    let weight: MLXArray
    let scale: MLXArray
    let layout: BlockFP8Layout
}

private struct ShardPartitionContext {
    let config: HFStandaloneFP8Config
    let format: FP8Format
    let dtype: DType
    let model: any LanguageModel
    let leafModules: [String: Module]
}

extension HFBlockFP8NativeLoader {
    private static let rawWeightLinearSuffixes = [
        ".altup.prediction_coefs",
        ".altup.correction_coefs",
    ]

    package static func usesRawLinearWeight(path: String, model: any LanguageModel) -> Bool {
        if rawWeightLinearSuffixes.contains(where: { path.hasSuffix($0) }) {
            return true
        }
        let typeName = String(describing: type(of: model))
        let isLMHead = path == "lm_head" || path.hasSuffix(".lm_head")
        if isLMHead, (typeName.contains("Qwen35") || typeName.contains("HYV3")) {
            return true
        }
        if typeName.contains("HYV3"), path.hasSuffix(".router.gate") {
            return true
        }
        return false
    }

    static func filterAllowedKeys(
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

    private static func loadAndApplyWeights(
        from directory: URL,
        model: any LanguageModel,
        config: HFStandaloneFP8Config,
        dtype: DType
    ) throws {
        let manifest = try SafetensorsIndexResolver.resolve(in: directory)
        var companions = ShardCompanions(shards: manifest.shardURLs, allowedKeysByShard: manifest.allowedKeysByShard)
        try companions.validateNoDuplicateKeys(path: directory.path)
        guard let fp8Format = resolveFP8Format(config.fmt) else {
            throw BasaltError.modelConfigurationInvalid(
                path: directory.path,
                reason: "unsupported HF FP8 format '\(config.fmt)'; expected e4m3 or e5m2"
            )
        }
        let leafModules = Dictionary(model.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        let ctx = ShardPartitionContext(config: config, format: fp8Format, dtype: dtype, model: model, leafModules: leafModules)
        var weights: [String: MLXArray] = [:]
        var pendingFP8: [String: PendingBlockFP8] = [:]
        var metadata: [String: String] = [:]
        for shard in manifest.shardURLs {
            let (rawArrays, meta) = try loadArraysAndMetadata(url: shard)
            if metadata.isEmpty { metadata = meta }
            let arrays = try filterAllowedKeys(rawArrays, manifest: manifest, shard: shard)
            let scoped = try scopeCompanions(for: arrays, shard: shard, config: config, companions: &companions)
            try partitionShardWeights(
                arrays: arrays,
                scoped: scoped,
                context: ctx,
                weights: &weights,
                pendingFP8: &pendingFP8
            )
            Memory.clearCache()
        }
        var sanitized = Qwen35MoEUnfusedLoader.sanitizeForModel(model, weights: weights, metadata: metadata)
        try installBlockFP8Modules(pendingFP8, leafModules: leafModules, in: model, sanitized: &sanitized)
        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        try model.prepare()
        eval(model)
        warmUpBlockFP8Kernels(in: model, dtype: dtype)
        Memory.clearCache()
    }
}

extension HFBlockFP8NativeLoader {
    private static func warmUpBlockFP8Kernels(in model: any LanguageModel, dtype: DType) {
        guard Device.defaultDevice() == .gpu else { return }
        guard let sample = model.leafModules().flattened().lazy.compactMap({ $0.1 as? BlockFP8Linear }).first else {
            return
        }
        let inputs = BlockFP8DispatchInputs(
            weight: sample.weight,
            scales: sample.weightScaleInv,
            bias: sample.bias,
            layout: sample.layout
        )
        let probe = MLXArray.zeros([1, sample.layout.cols], dtype: dtype)
        if let g = BlockFP8MetalKernel.gemv(probe, inputs: inputs),
           let d = BlockFP8MetalKernel.dequantize(inputs, outputDType: dtype) {
            eval(g, d)
        }
    }

    private static func insertDenseWeight(_ tensor: MLXArray, key: String, into weights: inout [String: MLXArray]) throws {
        guard weights[key] == nil else {
            throw BasaltError.modelConfigurationInvalid(
                path: key,
                reason: "duplicate output weight collision for '\(key)' across shards"
            )
        }
        weights[key] = tensor
    }

    private static func partitionShardWeights(
        arrays: [String: MLXArray],
        scoped: [String: MLXArray],
        context: ShardPartitionContext,
        weights: inout [String: MLXArray],
        pendingFP8: inout [String: PendingBlockFP8]
    ) throws {
        for key in arrays.keys.sorted() {
            if isCompanionKey(key) { continue }
            guard let tensor = arrays[key] else { continue }
            guard key.hasSuffix(".weight"), tensor.dtype == .uint8 else {
                try insertDenseWeight(tensor, key: key, into: &weights)
                continue
            }
            let stem = String(key.dropLast(".weight".count))
            guard !context.config.isIgnored(stem) else {
                try insertDenseWeight(tensor, key: key, into: &weights)
                continue
            }
            guard let scale = try resolveScale(stem: stem, in: scoped, lookup: nil) else {
                throw BasaltError.modelConfigurationInvalid(
                    path: key,
                    reason: "missing FP8 scale companion (.weight_scale_inv or .weight_scale)"
                )
            }
            if let match = try resolveEligibleBlockFP8(stem: stem, weight: tensor, scale: scale, context: context) {
                guard pendingFP8[match.path] == nil else {
                    throw BasaltError.modelConfigurationInvalid(path: match.path, reason: "duplicate FP8 weight for '\(match.path)'")
                }
                eval(match.entry.weight, match.entry.scale)
                pendingFP8[match.path] = match.entry
                continue
            }
            let deq = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
                tensor,
                scaleInv: scale,
                blockSize: context.config.weightBlockSize,
                fmt: context.config.fmt,
                dtype: context.dtype
            )
            eval(deq)
            try insertDenseWeight(deq, key: key, into: &weights)
        }
    }

    private static func resolveEligibleBlockFP8(
        stem: String,
        weight: MLXArray,
        scale: MLXArray,
        context: ShardPartitionContext
    ) throws(BasaltError) -> (path: String, entry: PendingBlockFP8)? {
        guard weight.ndim == 2, weight.dim(0) > 0, weight.dim(1) > 0, scale.dtype.isFloatingPoint else {
            return nil
        }
        guard let resolvedPath = LayerPathCandidates.candidates(for: stem).first(where: { context.leafModules[$0] != nil }),
              !context.config.isIgnored(resolvedPath),
              !usesRawLinearWeight(path: resolvedPath, model: context.model),
              let linear = context.leafModules[resolvedPath] as? Linear,
              type(of: linear) == Linear.self,
              linear.shape == (weight.dim(0), weight.dim(1)) else {
            return nil
        }
        let floatScale = scale.dtype == .float64 ? scale.asType(.float32) : scale
        let blockM = context.config.weightBlockSize?.rows ?? 0
        let blockN = context.config.weightBlockSize?.cols ?? 0
        let layout = try BlockFP8Layout.resolve(
            weightShape: weight.shape,
            scaleShape: floatScale.shape,
            blockM: blockM,
            blockN: blockN,
            path: stem + ".weight_scale_inv",
            format: context.format
        )
        let entry = PendingBlockFP8(
            weight: contiguous(weight),
            scale: floatScale.ndim == 0 ? floatScale : contiguous(floatScale),
            layout: layout
        )
        return (resolvedPath, entry)
    }

    private static func installBlockFP8Modules(
        _ pendingFP8: [String: PendingBlockFP8],
        leafModules: [String: Module],
        in model: any LanguageModel,
        sanitized: inout [String: MLXArray]
    ) throws {
        guard !pendingFP8.isEmpty else { return }
        var updates: [(String, Module)] = []
        updates.reserveCapacity(pendingFP8.count)
        for path in pendingFP8.keys.sorted() {
            let weightKey = "\(path).weight"
            let scaleKey = "\(path).weight_scale_inv"
            guard sanitized[weightKey] == nil && sanitized[scaleKey] == nil else {
                throw BasaltError.modelConfigurationInvalid(
                    path: weightKey,
                    reason: "conflicting dense and FP8 weights for '\(path)'"
                )
            }
            guard let entry = pendingFP8[path],
                  let existing = leafModules[path] as? Linear else { continue }
            let layer = try BlockFP8Linear(
                weight: entry.weight,
                weightScaleInv: entry.scale,
                bias: existing.bias,
                blockM: entry.layout.blockM,
                blockN: entry.layout.blockN,
                format: entry.layout.format
            )
            updates.append((path, layer))
            sanitized[weightKey] = entry.weight
            sanitized[scaleKey] = entry.scale
        }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
    }
}

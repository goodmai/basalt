import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import BasaltCore

public struct MoELoRAConfiguration: Sendable, Codable, Equatable {
    public var fineTuneType: String
    public var numLayers: Int
    public var moeParameters: MoELoRAConfig

    enum CodingKeys: String, CodingKey {
        case fineTuneType = "fine_tune_type"
        case numLayers = "num_layers"
        case moeParameters = "moe_parameters"
    }

    public init(numLayers: Int, moeParameters: MoELoRAConfig) {
        self.fineTuneType = "moe_lora"
        self.numLayers = numLayers
        self.moeParameters = moeParameters
    }
}

public struct MoELoRAAdapterContainer: ModelAdapter {
    public typealias SavedTensor = PHMAdapterContainer.SavedTensor

    public let configuration: MoELoRAConfiguration
    public let tensors: [String: SavedTensor]

    public init(configuration: MoELoRAConfiguration, tensors: [String: SavedTensor]) {
        self.configuration = configuration
        self.tensors = tensors
    }

    public init(configuration: MoELoRAConfiguration, weights: [String: MLXArray]) {
        self.configuration = configuration
        self.tensors = weights.mapValues { SavedTensor($0) }
    }

    public static func from(directory: URL) throws -> MoELoRAAdapterContainer {
        let configURL = directory.appending(component: "adapter_config.json")
        let weightsURL = directory.appending(component: "adapters.safetensors")
        let data = try Data(contentsOf: configURL)
        let configuration = try JSONDecoder().decode(MoELoRAConfiguration.self, from: data)
        guard configuration.fineTuneType == "moe_lora" else {
            throw BasaltError.invalidRequestStructure(details: "moe_lora: expected fine_tune_type moe_lora, got \(configuration.fineTuneType)")
        }
        try configuration.moeParameters.validate(prefix: "moe_lora")
        let arrays = try MLX.loadArrays(url: weightsURL)
        return MoELoRAAdapterContainer(configuration: configuration, weights: arrays)
    }

    public static func save(configuration: MoELoRAConfiguration, model: Module, to directory: URL) throws {
        let weights = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        try save(configuration: configuration, weights: weights, to: directory)
    }

    public static func save(configuration: MoELoRAConfiguration, weights: [String: MLXArray], to directory: URL) throws {
        guard !weights.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "moe_lora: cannot save empty adapter weights")
        }
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(configuration)
            try data.write(to: directory.appending(component: "adapter_config.json"), options: .atomic)
            try MLX.save(arrays: weights, url: directory.appending(component: "adapters.safetensors"))
        }
    }

    public func save(to directory: URL) throws {
        let arrays = tensors.mapValues { $0.makeArray() }
        try Self.save(configuration: configuration, weights: arrays, to: directory)
    }

    public func load(into model: any LanguageModel) throws {
        _ = try MoELoRAApplicator.apply(to: model, config: configuration.moeParameters)
        let expected = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
        let actual = tensors.mapValues(\.shape)
        guard expected.allSatisfy({ actual[$0.key] == $0.value }) else {
            _ = PHMAdapterApplicator.revert(in: model)
            throw BasaltError.invalidRequestStructure(details: "moe_lora: adapter weights do not match target model shapes")
        }
        do {
            let arrays = tensors.mapValues { $0.makeArray() }
            try model.update(parameters: .unflattened(arrays), verify: [.noUnusedKeys, .shapeMismatch])
            eval(model.trainableParameters().flattened().map(\.1))
            MLXInferenceEngine.settle(model)
        } catch {
            _ = PHMAdapterApplicator.revert(in: model)
            throw error
        }
    }

    public func fuse(with model: any LanguageModel) throws {
        try load(into: model)
        _ = PHMAdapterApplicator.fuse(in: model)
    }

    public func unload(from model: any LanguageModel) {
        _ = PHMAdapterApplicator.revert(in: model)
    }
}

public enum MoELoRAApplicator {
    @discardableResult
    public static func apply(to model: Module, config: MoELoRAConfig) throws(BasaltError) -> [String] {
        try config.validate(prefix: "moe_lora")
        guard !model.namedModules().contains(where: { $0.1 is LoRALayer }) else {
            throw .invalidRequestStructure(details: "moe_lora: an adapter is already applied; revert it before applying another")
        }
        let dummy = AdapterSpec(method: .lora(rank: 1), layers: config.layers, targetSuffixes: config.targetSuffixes)
        let targets = try PHMAdapterApplicator.resolveTargets(in: model, spec: dummy, targetSuffixes: config.targetSuffixes)
        model.freeze()
        var replacements: [(String, Module)] = []
        replacements.reserveCapacity(targets.count)
        for target in targets {
            let adapted = try MoELoRALinear.wrappedModule(linear: target.linear, config: config)
            replacements.append((target.fullPath, adapted))
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: replacements)
        MLXInferenceEngine.settle(model)
        return replacements.map(\.0)
    }

    public static func composeFromSources(
        sources: [SuperAdapterSpec.Source],
        topK: Int? = nil,
        seed: UInt64 = 42,
        for model: Module
    ) throws(BasaltError) -> MoELoRAAdapterContainer {
        try SuperAdapterComposer.validateSources(sources)
        guard sources.count >= 2 else {
            throw .invalidRequestStructure(details: "moe_lora: composeFromSources requires at least 2 source adapters")
        }
        guard let loraModel = model as? LoRAModel else {
            throw .invalidRequestStructure(details: "moe_lora: the \(type(of: model)) architecture takes no LoRA adapter")
        }
        let linears = Dictionary(
            model.namedModules().compactMap { path, module in (module as? Linear).map { (path, $0) } },
            uniquingKeysWith: { first, _ in first }
        )
        var loaded: [SuperAdapterComposer.LoadedSource] = []
        loaded.reserveCapacity(sources.count)
        for source in sources {
            loaded.append(try SuperAdapterComposer.loadSource(source, linears: linears, for: model))
        }
        let maxRank = max(1, loaded.map(\.rank).max() ?? 1)
        let allModules = Set(loaded.flatMap(\.pairs.keys)).sorted()
        guard !allModules.isEmpty else {
            throw .invalidRequestStructure(details: "moe_lora: sources contain no LoRA weights")
        }
        let suffixKeys = Array(Set(allModules.compactMap { PEFTLoRAReader.layerRelative($0) })).sorted()
        let adaptedLayers = extractLayerIndices(from: allModules, totalLayers: loraModel.loraLayers.count)
        var config = MoELoRAConfig(rank: maxRank, numExperts: loaded.count, topK: topK, sharedA: false, scale: 1.0)
        config.loadBalanceWeight = 0.0
        config.layers = adaptedLayers
        config.targetSuffixes = suffixKeys
        try config.validate(prefix: "moe_lora")
        let params = try buildExpertParameters(loaded: loaded, modules: allModules, linears: linears, config: config, seed: seed)
        return MoELoRAAdapterContainer(
            configuration: MoELoRAConfiguration(numLayers: loraModel.loraLayers.count, moeParameters: config),
            weights: params
        )
    }

    public static func trainCalibration(
        config: MoELoRAConfig,
        samples: [CATSoupTrainer.CalibrationSample],
        optimization: CATSoupConfig = CATSoupConfig(),
        for model: any LanguageModel,
        outputDirectory: URL? = nil
    ) throws(BasaltError) -> (losses: [Float], container: MoELoRAAdapterContainer) {
        try config.validate(prefix: "moe_lora")
        try optimization.validate(prefix: "moe_lora")
        guard !samples.isEmpty, samples.allSatisfy({ !$0.promptIds.isEmpty && !$0.targetIds.isEmpty }) else {
            throw .invalidRequestStructure(details: "moe_lora: trainCalibration requires non-empty samples with valid tokens")
        }
        let numLayers = (model as? LoRAModel)?.loraLayers.count ?? 1
        defer { _ = PHMAdapterApplicator.revert(in: model) }
        do {
            _ = try withRandomState(MLXRandom.RandomState(seed: optimization.seed)) {
                try apply(to: model, config: config)
            }
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .inferenceError("moe_lora: failed to initialize layers: \(error.localizedDescription)")
        }
        let losses = try runCalibrationSteps(samples: samples, optimization: optimization, for: model)
        let weights = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        let configuration = MoELoRAConfiguration(numLayers: numLayers, moeParameters: config)
        let container = MoELoRAAdapterContainer(configuration: configuration, weights: weights)
        if let outputDirectory {
            do {
                try MoELoRAAdapterContainer.save(configuration: configuration, weights: weights, to: outputDirectory)
            } catch {
                throw .inferenceError("moe_lora: could not save to \(outputDirectory.path): \(error.localizedDescription)")
            }
        }
        return (losses, container)
    }
}

extension MoELoRAApplicator {
    private static func runCalibrationSteps(
        samples: [CATSoupTrainer.CalibrationSample],
        optimization: CATSoupConfig,
        for model: any LanguageModel
    ) throws(BasaltError) -> [Float] {
        let optimizer = AdamW(learningRate: optimization.learningRate)
        let stepFn = valueAndGrad(model: model as Module) { (_, batch: [CATSoupTrainer.CalibrationSample]) in
            let terms = batch.map { sample in
                -ADPOTrainer.tokenLogProbs(model: model, promptIds: sample.promptIds, responseIds: sample.targetIds).mean()
            }
            return [stacked(terms).mean()]
        }
        var rng = SplitMix64(seed: optimization.seed)
        var order: [Int] = []
        var cursor = 0
        var losses: [Float] = []
        losses.reserveCapacity(optimization.iterations)
        for step in 0 ..< optimization.iterations {
            let batch = AdapterMergeMath.batchSlice(
                from: samples, batchSize: optimization.batchSize, order: &order, cursor: &cursor, rng: &rng
            )
            let (values, gradients) = stepFn(model as Module, batch)
            optimizer.update(model: model as Module, gradients: gradients)
            eval(model as Module, optimizer, values)
            let loss = values[0].item(Float.self)
            guard loss.isFinite else {
                throw .inferenceError("moe_lora: training loss became non-finite at step \(step)")
            }
            losses.append(loss)
        }
        return losses
    }
    private static func extractLayerIndices(from modules: [String], totalLayers: Int) -> [Int]? {
        var indices = Set<Int>()
        for path in modules {
            let parts = path.split(separator: ".")
            if let pos = parts.firstIndex(of: "layers"), pos + 1 < parts.count, let idx = Int(parts[pos + 1]) {
                indices.insert(idx)
            }
        }
        guard !indices.isEmpty, indices.count < totalLayers else { return nil }
        return indices.sorted()
    }

    private static func buildExpertParameters(
        loaded: [SuperAdapterComposer.LoadedSource],
        modules: [String],
        linears: [String: Linear],
        config: MoELoRAConfig,
        seed: UInt64
    ) throws(BasaltError) -> [String: MLXArray] {
        var params: [String: MLXArray] = [:]
        for (modIdx, modulePath) in modules.enumerated() {
            guard let linear = linears[modulePath] else {
                throw .invalidRequestStructure(details: "moe_lora: \(modulePath) belongs to no linear layer of this model")
            }
            let (outputs, inputs) = linear.shape
            let gate = withRandomState(MLXRandom.RandomState(seed: seed ^ UInt64(modIdx + 1))) {
                MLXRandom.normal([inputs, config.numExperts]) * Float(0.02)
            }
            var aList: [MLXArray] = []
            var bList: [MLXArray] = []
            for source in loaded {
                if let pair = source.pairs[modulePath] {
                    aList.append(padColumns(pair.a.asType(.float32), inputs: inputs, rank: config.rank))
                    bList.append(padRows(pair.b.asType(.float32) * MLXArray(source.effectiveScale), rank: config.rank, outputs: outputs))
                } else {
                    aList.append(MLXArray.zeros([inputs, config.rank], dtype: .float32))
                    bList.append(MLXArray.zeros([config.rank, outputs], dtype: .float32))
                }
            }
            params["\(modulePath).moe_gate"] = gate
            params["\(modulePath).moe_a"] = stacked(aList, axis: 0)
            params["\(modulePath).moe_b"] = stacked(bList, axis: 0)
        }
        return params
    }

    private static func padColumns(_ matrix: MLXArray, inputs: Int, rank: Int) -> MLXArray {
        let extra = rank - matrix.dim(1)
        guard extra > 0 else { return matrix }
        return concatenated([matrix, MLXArray.zeros([inputs, extra], dtype: .float32)], axis: 1)
    }

    private static func padRows(_ matrix: MLXArray, rank: Int, outputs: Int) -> MLXArray {
        let extra = rank - matrix.dim(0)
        guard extra > 0 else { return matrix }
        return concatenated([matrix, MLXArray.zeros([extra, outputs], dtype: .float32)], axis: 0)
    }
}

extension MLXInferenceEngine {
    public func composeMoELoRA(
        sources: [SuperAdapterSpec.Source],
        topK: Int? = nil,
        seed: UInt64 = 42,
        outputDirectory: URL
    ) async throws(BasaltError) {
        guard let container else { throw .modelNotLoaded }
        try await Self.labRun(container, "MoE-LoRA composition") { context in
            let moe = try MoELoRAApplicator.composeFromSources(sources: sources, topK: topK, seed: seed, for: context.model)
            do {
                try moe.save(to: outputDirectory)
            } catch {
                throw BasaltError.inferenceError("moe_lora: could not save to \(outputDirectory.path): \(error.localizedDescription)")
            }
        }
    }
}

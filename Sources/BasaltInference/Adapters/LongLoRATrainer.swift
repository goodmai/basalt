import BasaltCore
import Darwin
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers

public struct LongLoRATrainSchedule: Sendable, Equatable {
    public var learningRate: Float
    public var steps: Int
    public var batchSize: Int
    public var optimizerOptions: TrainingOptimizerOptions
    public var checkpointEvery: Int
    public var resume: Bool

    public init(
        learningRate: Float = 1e-3,
        steps: Int = 6,
        batchSize: Int = 1,
        optimizerOptions: TrainingOptimizerOptions = TrainingOptimizerOptions(),
        checkpointEvery: Int = 0,
        resume: Bool = false
    ) {
        self.learningRate = learningRate
        self.steps = steps
        self.batchSize = batchSize
        self.optimizerOptions = optimizerOptions
        self.checkpointEvery = checkpointEvery
        self.resume = resume
    }
}

public struct LongLoRATrainingOutcome: Sendable, Equatable {
    public let losses: [Float]
    public let normParamsUnfrozen: Int
    public let embeddingParamsUnfrozen: Int
    public let loraParams: Int
}

public enum LongLoRATrainer {
    public static func configureTrainableParameters(in model: Module, config: LongLoRAConfig) -> LongLoRAParameterBudget {
        var totalParams = 0
        for (_, array) in model.parameters().flattened() {
            totalParams += array.size
        }
        var loraParams = 0
        var normParams = 0
        var embeddingParams = 0
        let allModules = model.namedModules()
        let textPrefix = allModules.contains { $0.0 == "language_model.model.embed_tokens" } ? "language_model.model." : ""
        for (path, module) in allModules {
            if module is LoRALayer {
                for (_, param) in module.trainableParameters().flattened() { loraParams += param.size }
            }
            guard textPrefix.isEmpty || path.hasPrefix(textPrefix) else { continue }
            if isNormModule(path: path, module: module) {
                for (_, param) in module.parameters().flattened() { normParams += param.size }
                if config.unfreezeNorms { module.unfreeze(recursive: false) }
            }
            if module is Embedding, !FullRankTrainer.isQuantizedModule(module) {
                for (_, param) in module.parameters().flattened() { embeddingParams += param.size }
                if config.unfreezeEmbeddings { module.unfreeze(recursive: false) }
            }
        }
        model.invalidateCompiledTraces()
        return config.parameterBudget(
            totalParams: totalParams, loraParams: loraParams, normParams: normParams, embeddingParams: embeddingParams)
    }

    private static func isNormModule(path: String, module: Module) -> Bool {
        guard !FullRankTrainer.isQuantizedModule(module) else { return false }
        if module is RMSNorm || module is LayerNorm { return true }
        let suffix = path.split(separator: ".").last ?? ""
        return suffix.contains("norm") && module.parameters().flattened().contains { $0.1.ndim == 1 && $0.1.dtype.isFloatingPoint }
    }

    public static func forward(model: any LanguageModel, tokens: MLXArray, groupSize: Int?) throws(BasaltError) -> MLXArray {
        guard let graph = CoDesignModelGraph(model) else {
            throw .invalidRequestStructure(details: "longlora: model architecture is not supported by S2-Attn CoDesignModelGraph")
        }
        return graph.forward(tokens: tokens, cache: nil, sparseGroupSize: groupSize)
    }

    public static func train(
        model: any LanguageModel,
        sequences: [MLXArray],
        config: LongLoRAConfig,
        learningRate: Float = 1e-3,
        steps: Int = 6
    ) throws(BasaltError) -> LongLoRATrainingOutcome {
        let schedule = LongLoRATrainSchedule(learningRate: learningRate, steps: steps)
        return try train(model: model, sequences: sequences, config: config, schedule: schedule)
    }

    package static func train(
        model: any LanguageModel,
        sequences: [MLXArray],
        config: LongLoRAConfig,
        schedule: LongLoRATrainSchedule,
        hints: CoDesignModelHints? = nil,
        checkpointDirectory: URL? = nil
    ) throws(BasaltError) -> LongLoRATrainingOutcome {
        let graph = try trainingGraph(model, config: config, hints: hints, sequences: sequences, steps: schedule.steps)
        let module: Module = model
        let wasTraining = module.training
        module.train(true)
        defer { module.train(wasTraining) }
        let budget = configureTrainableParameters(in: module, config: config)
        let optimizer = TrainingOptimizerFactory.make(options: schedule.optimizerOptions, learningRate: schedule.learningRate)
        var (startStep, losses) = try loadCheckpointIfNeeded(schedule: schedule, module: module, optimizer: optimizer, directory: checkpointDirectory)
        let lossAndGrad = valueAndGrad(model: module) { _, arrays -> [MLXArray] in
            let input = arrays[0]
            let logits = graph.forward(tokens: input[0..., ..<(input.dim(1) - 1)], cache: nil, sparseGroupSize: config.groupSize).asType(.float32)
            let targets = input[0..., 1...]
            return [crossEntropy(logits: logits, targets: targets).mean()]
        }
        let microbatch = max(1, schedule.batchSize)
        for step in startStep ..< schedule.steps {
            var accumGrads: ModuleParameters?
            var totalLoss: Float = 0
            var count = 0
            for micro in 0 ..< microbatch {
                guard !Task.isCancelled else { throw .cancelled }
                let seq = sequences[(step * microbatch + micro) % sequences.count]
                let (values, grads) = lossAndGrad(module, [seq])
                let lossVal = values[0]
                eval(lossVal)
                totalLoss += lossVal.item(Float.self)
                count += 1
                accumGrads = accumGrads.map { mergeGrads($0, grads) } ?? grads
            }
            guard let stepGrads = accumGrads, count > 0 else { continue }
            let scaledGrads = count > 1 ? scaleGrads(stepGrads, by: 1.0 / Float(count)) : stepGrads
            guard !Task.isCancelled else { throw .cancelled }
            optimizer.update(model: module, gradients: scaledGrads)
            eval(module, optimizer.innerState())
            Memory.clearCache()
            losses.append(totalLoss / Float(count))
            let completed = step + 1
            if schedule.checkpointEvery > 0, completed % schedule.checkpointEvery == 0, completed < schedule.steps, let checkpointDirectory {
                try saveCheckpoint(step: completed, losses: losses, module: module, optimizer: optimizer, directory: checkpointDirectory)
            }
        }
        guard !Task.isCancelled else { throw .cancelled }
        if let checkpointDirectory, schedule.resume || schedule.checkpointEvery > 0 {
            clearCheckpoint(checkpointDirectory)
        }
        return LongLoRATrainingOutcome(
            losses: losses, normParamsUnfrozen: budget.trainableNormParams,
            embeddingParamsUnfrozen: budget.trainableEmbeddingParams, loraParams: budget.trainableLoRAParams
        )
    }

    private static func clearCheckpoint(_ url: URL) {
        guard let directory = try? PosixIO.openDirectory(path: url.path) else { return }
        for file in ["longlora_checkpoint.json", "longlora_trainable.safetensors", "longlora_optimizer.safetensors"] {
            _ = Darwin.unlinkat(directory.rawValue, file, 0)
        }
        _ = Darwin.rmdir(url.path)
    }

    private static func trainingGraph(
        _ model: any LanguageModel, config: LongLoRAConfig, hints: CoDesignModelHints?, sequences: [MLXArray], steps: Int
    ) throws(BasaltError) -> CoDesignModelGraph {
        try config.validate(prefix: "longlora")
        guard let graph = CoDesignModelGraph(model, hints: hints) else {
            throw .invalidRequestStructure(details: "longlora: --longlora-group-size requires dense attention layers and refuses this model architecture")
        }
        guard !sequences.isEmpty, steps > 0, sequences.allSatisfy({ $0.ndim == 2 && $0.dim(0) > 0 && $0.dim(1) >= 2 }) else {
            throw .invalidRequestStructure(details: "longlora: steps must be positive and each sequence must contain two or more tokens")
        }
        return graph
    }

    private static func mergeGrads(_ lhs: ModuleParameters, _ rhs: ModuleParameters) -> ModuleParameters {
        let right = Dictionary(rhs.flattened(), uniquingKeysWith: { first, _ in first })
        let summed = lhs.flattened().map { key, value -> (String, MLXArray) in
            (key, right[key].map { value + $0 } ?? value)
        }
        return ModuleParameters.unflattened(summed)
    }

    private static func scaleGrads(_ grads: ModuleParameters, by factor: Float) -> ModuleParameters {
        ModuleParameters.unflattened(grads.flattened().map { ($0.0, $0.1 * factor) })
    }

    private struct CheckpointMeta: Codable {
        let step: Int
        let losses: [Float]
    }

    package static func saveCheckpoint(
        step: Int, losses: [Float], module: Module, optimizer: TrainingOptimizer, directory: URL
    ) throws(BasaltError) {
        do {
            try withTaskCancellationShield {
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
                let meta = try JSONEncoder().encode(CheckpointMeta(step: step, losses: losses))
                try meta.write(to: directory.appending(component: "longlora_checkpoint.json"), options: .atomic)
                let weights = Dictionary(uniqueKeysWithValues: module.trainableParameters().flattened())
                try MLX.save(arrays: weights, url: directory.appending(component: "longlora_trainable.safetensors"))
                let optState = Dictionary(uniqueKeysWithValues: optimizer.state().flattened())
                try MLX.save(arrays: optState, url: directory.appending(component: "longlora_optimizer.safetensors"))
            }
        } catch {
            throw .inferenceError("longlora checkpoint save failed: \(error.localizedDescription)")
        }
    }

    private static func loadCheckpointIfNeeded(
        schedule: LongLoRATrainSchedule, module: Module, optimizer: TrainingOptimizer, directory: URL?
    ) throws(BasaltError) -> (Int, [Float]) {
        guard schedule.resume, let directory else { return (0, []) }
        let metaURL = directory.appending(component: "longlora_checkpoint.json")
        guard FileManager.default.fileExists(atPath: metaURL.path) else {
            throw .invalidRequestStructure(details: "longlora: no checkpoint at \(directory.path) to resume")
        }
        do {
            let meta = try JSONDecoder().decode(CheckpointMeta.self, from: Data(contentsOf: metaURL))
            guard meta.step >= 0, meta.losses.count == meta.step, meta.losses.allSatisfy(\.isFinite) else {
                throw BasaltError.invalidRequestStructure(details: "longlora: inconsistent checkpoint progress")
            }
            guard meta.step < schedule.steps else {
                throw BasaltError.invalidRequestStructure(details: "longlora: checkpoint is already at step \(meta.step); pass --iterations > \(meta.step)")
            }
            let weights = try MLX.loadArrays(url: directory.appending(component: "longlora_trainable.safetensors"))
            let expected = Dictionary(uniqueKeysWithValues: module.trainableParameters().flattened())
            guard weights.count == expected.count, weights.allSatisfy({ key, tensor in
                expected[key]?.shape == tensor.shape && expected[key]?.dtype == tensor.dtype
            }) else {
                throw BasaltError.invalidRequestStructure(details: "longlora: checkpoint does not match the trainable tensors")
            }
            let optState = try MLX.loadArrays(url: directory.appending(component: "longlora_optimizer.safetensors"))
            try module.update(parameters: .unflattened(weights), verify: .noUnusedKeys)
            if !optState.isEmpty { optimizer.update(parameters: .unflattened(optState)) }
            eval(module, optimizer.innerState())
            return (meta.step, meta.losses)
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .inferenceError("longlora checkpoint load failed: \(error.localizedDescription)")
        }
    }
}

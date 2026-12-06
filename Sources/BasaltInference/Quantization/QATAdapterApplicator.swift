import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers

package struct QADDistillExample: Sendable {
    package let tokens: [Int32]
    package let promptCount: Int
    package let topIDs: [Int32]
    package let topLogprobs: [Float]
    package let seqLen: Int
    package let topK: Int
}

package enum QATAdapterApplicator {
    static func scale(for configuration: ConfiguredAdapter) -> Float {
        switch configuration {
        case .lora(let cfg): cfg.loraParameters.scale
        case .adalora(let cfg): cfg.adaloraParameters.scale
        case .phm(let cfg): cfg.phmParameters.scale
        case .oft, .ia3, .bottleneck, .softPrompt, .mamAndUniPELT: 1.0
        case .moeLoRA(let cfg): cfg.moeParameters.scale
        case .qalora(let cfg): cfg.qaloraParameters.scale
        case .irQLoRA(let cfg): cfg.irQloraParameters.scale
        case .vera(let cfg): cfg.veraParameters.scale
        case .basis(let cfg): cfg.basisParameters.method.scale
        }
    }

    @discardableResult
    package static func apply(
        to model: Module,
        config: QATTrainConfig,
        adapterScale: Float
    ) throws(BasaltError) -> [String] {
        try config.validate(prefix: "qat")
        let explicitGrid: QATGridSpec?
        if let raw = config.targetSpec?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty {
            explicitGrid = try QATGridSpec.parse(raw)
        } else {
            explicitGrid = nil
        }
        var updates: [(String, Module)] = []
        for (path, mod) in model.namedModules() where !path.isEmpty {
            guard let lora = mod as? LoRALayer, !(mod is QATAdapterLinear) else { continue }
            let base = lora.reverted()
            let grid = explicitGrid ?? QATLayerCodec.inferGrid(from: base) ?? QATGridSpec(kind: .affine, bits: 4, groupSize: 64)
            guard let wrapped = QATAdapterLinear(
                wrapping: lora, scale: adapterScale, grid: grid, activationMode: config.activationMode) else {
                throw .invalidRequestStructure(details: "qat: adapter layer '\(path)' does not expose lora_a and lora_b")
            }
            updates.append((path, wrapped))
        }
        guard !updates.isEmpty else {
            throw .invalidRequestStructure(details: "qat: no LoRA/DoRA adapter layers were found to wrap with STE")
        }
        PHMAdapterApplicator.updateLeafModules(in: model, updates: updates)
        MLXInferenceEngine.settle(model)
        return updates.map(\.0)
    }

    static func collectQADExamples(
        rows: [DistillRow],
        teacherSpec: String?,
        studentContainer: ModelContainer,
        maxExamples: Int = 32
    ) async throws(BasaltError) -> [QADDistillExample] {
        let selected = Array(rows.filter { $0.tokens.count >= 2 }.prefix(max(1, maxExamples)))
        guard !selected.isEmpty else {
            throw .invalidRequestStructure(details: "qad: training split has no rows with at least 2 tokens")
        }
        if let rawTeacher = teacherSpec?.trimmingCharacters(in: .whitespacesAndNewlines), !rawTeacher.isEmpty {
            let teacherURL = try UniversalModelConverter.resolveDirectory(rawTeacher)
            let teacherEngine = MLXInferenceEngine(.conversion)
            defer {
                await withTaskCancellationShield {
                    await teacherEngine.unload()
                    Memory.clearCache()
                }
            }
            try await teacherEngine.load(modelPath: teacherURL.path)
            guard let container = await teacherEngine.container else { throw .modelNotLoaded }
            return try await collectFromContainer(container, rows: selected)
        }
        return try await collectFromContainer(studentContainer, rows: selected)
    }

    private static func collectFromContainer(
        _ container: ModelContainer,
        rows: [DistillRow],
        topK: Int = 64
    ) async throws(BasaltError) -> [QADDistillExample] {
        let collected = await container.performEvaluating(nonSendable: ()) { context, _ in
            let vocab = MLXInferenceEngine.vocabularySize(context.model)
            let k = max(1, min(topK, vocab))
            var out: [QADDistillExample] = []
            out.reserveCapacity(rows.count)
            for row in rows {
                guard row.tokens.count >= 2, row.tokens.allSatisfy({ $0 >= 0 && $0 < vocab }) else { continue }
                let seqTokens = Array(row.tokens.dropLast()).map(Int32.init)
                let logits = context.model(LMInput.Text(tokens: MLXArray(seqTokens)[.newAxis]), cache: nil, state: nil)
                    .logits[0].asType(.float32)
                let lse = logSumExp(logits, axis: -1, keepDims: true)
                let topIdx = argPartition(-logits, kth: k - 1, axis: -1)[0..., 0 ..< k]
                let topVal = takeAlong(logits, topIdx, axis: -1) - lse
                eval(topIdx, topVal)
                out.append(QADDistillExample(
                    tokens: row.tokens.map(Int32.init),
                    promptCount: row.promptCount,
                    topIDs: topIdx.asArray(Int32.self),
                    topLogprobs: topVal.asArray(Float.self),
                    seqLen: seqTokens.count,
                    topK: k))
            }
            return out
        }
        guard !collected.isEmpty else {
            throw .invalidRequestStructure(details: "qad: teacher produced zero valid token sequences for this model")
        }
        return collected
    }

    static func qadDistillStep(
        _ examples: [QADDistillExample],
        index: Int,
        optimizer: TrainingOptimizer,
        model: any LanguageModel,
        qat: QATTrainConfig
    ) throws -> Float {
        try Task.checkCancellation()
        let ex = examples[index % examples.count]
        let seqLen = ex.seqLen
        let inputs = MLXArray(Array(ex.tokens.dropLast())).reshaped(1, seqLen)
        let targets = MLXArray(Array(ex.tokens.dropFirst())).reshaped(1, seqLen)
        var maskVals = [Float](repeating: 0, count: seqLen)
        for pos in 0 ..< seqLen where pos + 1 >= ex.promptCount { maskVals[pos] = 1 }
        let mask = MLXArray(maskVals).reshaped(1, seqLen)
        let ids = MLXArray(ex.topIDs).reshaped(seqLen, ex.topK)
        let tLogp = MLXArray(ex.topLogprobs).reshaped(seqLen, ex.topK)
        let alpha = qat.qadAlpha
        let stepFn = valueAndGrad(model: model as Module) { _, arrays in
            let logits = model(arrays[0], cache: nil).asType(.float32)
            let ce = (crossEntropy(logits: logits, targets: arrays[1], reduction: .none) * arrays[2]).sum()
                / maximum(arrays[2].sum(), 1)
            let kl = QADLossMath.lossFromLogits(logits[0], ids: arrays[3], tLogp: arrays[4], kind: qat.qadLoss)
            let loss = (Float(1.0) - alpha) * ce + alpha * kl
            return [loss, stopGradient(kl)]
        }
        let (values, gradients) = stepFn(model as Module, [inputs, targets, mask, ids, tLogp])
        optimizer.update(model: model as Module, gradients: gradients)
        eval(model as Module, optimizer, values)
        return values[0].item(Float.self)
    }
}

extension QATAdapterApplicator {
    package static func withCachedInference<T>(in model: Module, body: () throws -> T) rethrows -> T {
        let qatLayers = model.namedModules().compactMap { $0.1 as? QATAdapterLinear }
        for layer in qatLayers { layer.setInferenceCaching(true) }
        defer {
            for layer in qatLayers { layer.setInferenceCaching(false) }
        }
        return try body()
    }
}

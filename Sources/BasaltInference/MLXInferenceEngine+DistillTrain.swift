import Foundation
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon
import MLXOptimizers
import BasaltCore

extension MLXInferenceEngine {
    static func distillAdapter(
        _ train: [TrainingTask], heldOut: [TrainingTask], request: DistillRequest, directory: URL, steps: AdapterSteps
    ) async throws(BasaltError) -> DistillRun {
        try request.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "distill")
        let (rows, layerCount) = try await steps.read { context in
            TrainingOptimizerFactory.warnIfUnscaledQuantizedLoRAPlus(
                model: context.model, learningRate: request.learningRate,
                loraPlusRatio: request.effectiveOptimizerOptions.loraPlusRatio, explicitWeightBits: request.quantizedBaseBits
            )
            return (try distillRows(train, heldOut: heldOut, maxSeqLen: request.maxSeqLen, context), loraBlocks(of: context.model).count)
        }
        let identity = AdapterProgress(request, model: steps.fingerprint, data: AdapterProgress.digest(rows.train + rows.heldOut), layerCount: layerCount)
        var state = AdapterState(optimizer: TrainingOptimizerFactory.make(options: request.effectiveOptimizerOptions, learningRate: request.learningRate))
        var progress = try await started(&state, identity, trainRows: rows.train, request: request, directory: directory, steps: steps)
        let resumedAt = request.resume ? progress.step : nil
        var before: Float = 0
        for row in rows.heldOut { before += try await steps.read { context in nll([row], context.model) } }
        let monitor = TrainingStabilityMonitor(sampleEvery: request.stabilityTelemetryEvery ?? 0)
        var stability = TrainingStabilityAccumulator()
        var qkClipCurve: [QKClipStepRecord] = []
        while progress.step < request.iterations {
            let (next, stepTelemetry, qkClip) = try await steps.section(&state) { [progress, rows] context, state in
                let adaLoRA = AdaLoRAStepContext(config: state.adaLoRA?.config, tracker: state.adaLoRAStats)
                let (stepOut, nextTracker) = try steps.withAdapter(&state, context: context) { context, optimizer, _ in
                    try distillStepTracked(
                        rows.train, batch: DistillBatchSlice(index: progress.step, size: request.batchSize),
                        adaLoRA: adaLoRA, optimizer: optimizer, model: context.model, monitor: monitor
                    )
                }
                state.adaLoRAStats = nextTracker
                try AdaLoRAMath.advanceScheduleWithScoresIfNeeded(&state, completedStep: progress.step + 1, scores: stepOut.adaLoRASensitivities)
                return (progress.advanced(by: stepOut.loss), stepOut.telemetry, stepOut.qkClip)
            }
            if let stepTelemetry { stability.record(stepTelemetry) }
            if let qkClip {
                qkClipCurve.append(QKClipStepRecord(step: progress.step, maxLogit: qkClip.maxObservedLogit, clippedLayers: qkClip.clippedLayers, clippedHeads: qkClip.clippedHeads))
            }
            try await steps.confirm()
            guard next.losses.last?.isFinite != false else {
                AdapterCheckpoint.discard(in: directory)
                throw .inferenceError("distill: the loss became non-finite at step \(progress.step); the checkpoint was discarded, since a resume would replay the same batch, and no adapter was saved")
            }
            if next.checkpointDue(every: request.checkpointEvery, of: request.iterations) { try checkpoint(state, next, to: directory) }
            progress = next
        }
        var after: Float = 0
        for row in rows.heldOut { after += try await steps.trainedAdapter(&state) { context, _, _ in nll([row], context.model) } }
        let spectralSave = steps.saveOptions(for: state)
        try await steps.trainedAdapter(&state) { context, _, configuration in
            try saveConfiguredAdapter(configuration, model: context.model, spectral: spectralSave, to: directory)
        }
        AdapterCheckpoint.discard(in: directory)
        let count = Float(rows.heldOut.count)
        let summary = monitor.isEnabled ? stability.finalize() : nil
        return DistillRun(losses: reported(progress.losses), nllBefore: before / count, nllAfter: after / count, tooLong: rows.tooLong, resumedAt: resumedAt, stabilitySummary: summary, qkClipCurve: qkClipCurve.isEmpty ? nil : qkClipCurve)
    }

    static func started(
        _ state: inout sending AdapterState,
        _ identity: AdapterProgress,
        trainRows: [DistillRow],
        request: DistillRequest,
        directory: URL,
        steps: AdapterSteps
    ) async throws(BasaltError) -> AdapterProgress {
        if request.resume {
            let progress = try AdapterCheckpoint.progress(in: directory, as: identity, iterations: request.iterations)
            try await steps.section(&state) { context, state in try steps.restore(&state, from: directory, context: context) }
            if progress.adaLoRAConfig != nil && state.adaLoRA == nil {
                throw .invalidRequestStructure(details: "distill: checkpoint is missing \(AdapterCheckpoint.adaLoRAFile)")
            }
            return progress
        }
        let needsAdaLoRA: Bool = if case .adalora = steps.method { true } else { false }
        let needsSpectral = steps.adapterInit != .standard
        if request.checkpointEvery > 0 || needsAdaLoRA || needsSpectral {
            try await steps.section(&state) { context, state in
                let calSeqs = try AdapterSteps.calibrationSequences(
                    rows: trainRows,
                    initMethod: steps.adapterInit,
                    options: steps.spectralOptions,
                    context: context
                )
                try steps.prepareSpectralInit(&state, context: context, calibrationSequences: calSeqs)
                let modulePaths = try steps.withAdapter(&state, context: context) { context, _, _ in
                    AdaLoRAMath.modulePaths(in: context.model)
                }
                try AdaLoRAMath.initializeScheduleIfNeeded(
                    &state,
                    method: steps.method,
                    scheduleOverride: request.adaLoRASchedule,
                    totalSteps: request.iterations,
                    modulePaths: modulePaths
                )
            }
            try await steps.confirm()
            if request.checkpointEvery > 0 {
                try checkpoint(state, identity, to: directory)
            }
        }
        return identity
    }

    static func checkpoint(_ state: AdapterState, _ progress: AdapterProgress, to directory: URL) throws(BasaltError) {
        do {
            try AdapterCheckpoint.write(state, progress, to: directory)
        } catch {
            throw .inferenceError("distill: the checkpoint in \(directory.path) could not be written: \(briefly(error))")
        }
    }

    static func distillRows(
        _ train: [TrainingTask], heldOut: [TrainingTask], maxSeqLen: Int, _ context: ModelContext
    ) throws -> (train: [DistillRow], heldOut: [DistillRow], tooLong: Int) {
        let all = try (train + heldOut).map { try distillRow($0, context) }
        let fits = all.map { $0.tokens.count <= maxSeqLen }
        let trainRows = zip(all.prefix(train.count), fits.prefix(train.count)).filter(\.1).map(\.0)
        let heldOutRows = zip(all.suffix(heldOut.count), fits.suffix(heldOut.count)).filter(\.1).map(\.0)
        guard !trainRows.isEmpty, !heldOutRows.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "distill: every training or held-out example is longer than maxSeqLen \(maxSeqLen) tokens")
        }
        return (trainRows, heldOutRows, fits.filter { !$0 }.count)
    }
}

extension MLXInferenceEngine {
    static func saveAdapter(_ configuration: LoRAConfiguration, model: Module, to directory: URL) throws {
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(configuration).write(to: directory.appending(component: "adapter_config.json"))
            try LoRATrain.saveLoRAWeights(model: model, url: directory.appending(component: "adapters.safetensors"))
        }
    }

    static func distillRow(_ pair: TrainingTask, _ context: ModelContext) throws -> DistillRow {
        let thinking = opensThinking(pair.answer)
        let prompt = try labPrompt(pair.prompt, context, thinking: thinking)
        var answer = Substring(pair.answer)
        if thinking, tailOpensThinking(context.tokenizer.decode(tokenIds: prompt, skipSpecialTokens: false)),
           let opener = thinkingOpeners.first(where: { answer.hasPrefix($0) }) {
            answer = answer.dropFirst(opener.count).drop(while: \.isNewline)
        }
        let completion = context.tokenizer.encode(text: String(answer), addSpecialTokens: false) + [context.tokenizer.eosTokenId].compactMap { $0 }
        return DistillRow(tokens: prompt + completion, promptCount: prompt.count)
    }

    static func distillBatch(_ rows: [DistillRow]) -> (inputs: MLXArray, targets: MLXArray, mask: MLXArray) {
        let width = (rows.map(\.tokens.count).max() ?? 1) - 1
        var inputs = [Int32](), targets = [Int32](), mask = [Float]()
        for row in rows {
            for position in 0 ..< width {
                let inside = position + 1 < row.tokens.count
                inputs.append(Int32(inside ? row.tokens[position] : 0))
                targets.append(Int32(inside ? row.tokens[position + 1] : 0))
                mask.append(inside && position + 1 >= row.promptCount ? 1 : 0)
            }
        }
        let shape = [rows.count, width]
        return (MLXArray(inputs).reshaped(shape), MLXArray(targets).reshaped(shape), MLXArray(mask).reshaped(shape))
    }

    static func maskedLoss(_ model: any LanguageModel, _ inputs: MLXArray, _ targets: MLXArray, _ mask: MLXArray) -> MLXArray {
        let logits = model(inputs, cache: nil).asType(.float32)
        return (crossEntropy(logits: logits, targets: targets, reduction: .none) * mask).sum() / maximum(mask.sum(), 1)
    }

    static func nll(_ rows: [DistillRow], _ model: any LanguageModel) -> Float {
        let total = rows.reduce(Float(0)) { sum, row in
            let (inputs, targets, mask) = distillBatch([row])
            return sum + maskedLoss(model, inputs, targets, mask).item(Float.self)
        }
        return total / Float(rows.count)
    }
}

struct DistillStepOutput {
    let loss: Float
    let telemetry: TrainingStepTelemetry?
    let qkClip: QKClipStats?
    let adaLoRASensitivities: [String: [Float]]
}

struct DistillBatchSlice {
    let index: Int
    let size: Int
}

struct AdaLoRAStepContext {
    var config: AdaLoRARankScheduleConfig? = nil
    var tracker: AdaLoRAImportanceTracker? = nil
}

extension MLXInferenceEngine {
    static func distillStep(_ rows: [DistillRow], index: Int, batchSize: Int, optimizer: TrainingOptimizer, model: any LanguageModel) throws -> Float {
        try distillStepMonitored(rows, index: index, batchSize: batchSize, optimizer: optimizer, model: model, monitor: TrainingStabilityMonitor()).loss
    }

    static func distillStepMonitored(
        _ rows: [DistillRow], index: Int, batchSize: Int, optimizer: TrainingOptimizer, model: any LanguageModel, monitor: TrainingStabilityMonitor
    ) throws -> DistillStepOutput {
        try distillStepTracked(
            rows,
            batch: DistillBatchSlice(index: index, size: batchSize),
            adaLoRA: AdaLoRAStepContext(),
            optimizer: optimizer,
            model: model,
            monitor: monitor
        ).0
    }

    static func distillStepTracked(
        _ rows: [DistillRow],
        batch: DistillBatchSlice,
        adaLoRA: AdaLoRAStepContext,
        optimizer: TrainingOptimizer,
        model: any LanguageModel,
        monitor: TrainingStabilityMonitor
    ) throws -> (DistillStepOutput, AdaLoRAImportanceTracker?) {
        try DistillAdaLoRAStepRunner.run(
            rows,
            batch: batch,
            adaLoRA: adaLoRA,
            optimizer: optimizer,
            model: model,
            monitor: monitor
        )
    }
}

private enum DistillAdaLoRAStepRunner {
    static func run(
        _ rows: [DistillRow],
        batch: DistillBatchSlice,
        adaLoRA: AdaLoRAStepContext,
        optimizer: TrainingOptimizer,
        model: any LanguageModel,
        monitor: TrainingStabilityMonitor
    ) throws -> (DistillStepOutput, AdaLoRAImportanceTracker?) {
        try Task.checkCancellation()
        let sample = monitor.shouldSample(step: batch.index)
        let before = sample ? TrainingStabilityMonitor.snapshotWeights(model.trainableParameters()) : [:]
        let isAdaLoRA = !AdaLoRAMath.modulePaths(in: model).isEmpty
        if optimizer.usesQKClip {
            let (loss, qkClip, sens, nextTracker) = try runQKClip(
                rows,
                batch: batch,
                adaLoRA: adaLoRA,
                optimizer: optimizer,
                model: model,
                isAdaLoRA: isAdaLoRA
            )
            let telemetry = sample ? TrainingStabilityMonitor.computeStepTelemetry(step: batch.index, before: before, after: model.trainableParameters(), topK: monitor.topK) : nil
            return (DistillStepOutput(loss: loss, telemetry: telemetry, qkClip: qkClip, adaLoRASensitivities: sens), nextTracker)
        }
        let orthWeight = adaLoRA.config?.orthRegWeight ?? AdaLoRAMath.defaultOrthRegWeight
        let step = valueAndGrad(model: model as Module) { _, arrays in
            let ((logits, taskLoss), moeAux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                let logits = model(arrays[0], cache: nil).asType(.float32)
                let taskLoss = (crossEntropy(logits: logits, targets: arrays[1], reduction: .none) * arrays[2]).sum() / maximum(arrays[2].sum(), 1)
                return (logits, taskLoss)
            }
            let baseObjective = isAdaLoRA ? (taskLoss + MLXArray(orthWeight) * AdaLoRAMath.orthogonalityLoss(in: model)) : taskLoss
            let objective = baseObjective + moeAux
            var out = [objective, stopGradient(taskLoss)]
            if sample { out.append(stopGradient(logits)) }
            return out
        }
        let size = min(batch.size, rows.count)
        let (inputs, targets, mask) = MLXInferenceEngine.distillBatch((0 ..< size).map { rows[(batch.index * size + $0) % rows.count] })
        let (values, gradients) = step(model as Module, [inputs, targets, mask])
        optimizer.update(model: model as Module, gradients: gradients)
        eval(model as Module, optimizer, values)
        let (sensitivities, nextTracker) = AdaLoRALoopSupport.updatedAdaLoRAScores(
            in: model,
            gradients: gradients,
            config: adaLoRA.config,
            tracker: adaLoRA.tracker
        )
        let telemetry = sample
            ? TrainingStabilityMonitor.computeStepTelemetry(
                step: batch.index, before: before, after: model.trainableParameters(),
                gradients: gradients,
                logitObservation: values.count > 2 ? .init(logits: values[2], mask: mask) : nil,
                topK: monitor.topK)
            : nil
        let reportedLoss = values[0].item(Float.self).isFinite ? values[1].item(Float.self) : Float.nan
        return (DistillStepOutput(loss: reportedLoss, telemetry: telemetry, qkClip: nil, adaLoRASensitivities: sensitivities), nextTracker)
    }

    private static func runQKClip(
        _ rows: [DistillRow],
        batch: DistillBatchSlice,
        adaLoRA: AdaLoRAStepContext,
        optimizer: TrainingOptimizer,
        model: any LanguageModel,
        isAdaLoRA: Bool
    ) throws -> (loss: Float, qkClip: QKClipStats, sensitivities: [String: [Float]], tracker: AdaLoRAImportanceTracker?) {
        try QKClipController.validateTrainableSupport(for: model, prefix: "train")
        let layers = QKClipController.attentionLayers(of: model)
        let probe = QKResidualProbe()
        let size = min(batch.size, rows.count)
        let batchRows = (0 ..< size).map { rows[(batch.index * size + $0) % rows.count] }
        let lengths = batchRows.map { max(0, $0.tokens.count - 1) }
        let orthWeight = adaLoRA.config?.orthRegWeight ?? AdaLoRAMath.defaultOrthRegWeight
        let step = valueAndGrad(model: model as Module) { _, arrays in
            probe.reset()
            let (taskLoss, moeAux) = MoELoRAMath.withLoadBalanceCapture(in: model) {
                let logits = QKClipController.forward(model, inputs: arrays[0], probe: probe).asType(.float32)
                return (crossEntropy(logits: logits, targets: arrays[1], reduction: .none) * arrays[2]).sum() / maximum(arrays[2].sum(), 1)
            }
            let baseObjective = isAdaLoRA ? (taskLoss + MLXArray(orthWeight) * AdaLoRAMath.orthogonalityLoss(in: model)) : taskLoss
            let objective = baseObjective + moeAux
            let maxLogits = QKClipController.layerMaxLogits(
                model: model, layers: layers, inputs: arrays[0], probe: probe, isCausal: true, validLengths: lengths
            )
            probe.reset()
            return [objective, stopGradient(taskLoss)] + maxLogits
        }
        let (inputs, targets, mask) = MLXInferenceEngine.distillBatch(batchRows)
        let (values, gradients) = step(model as Module, [inputs, targets, mask])
        optimizer.update(model: model as Module, gradients: gradients)
        eval(model as Module, optimizer, values)
        let (sensitivities, nextTracker) = AdaLoRALoopSupport.updatedAdaLoRAScores(
            in: model,
            gradients: gradients,
            config: adaLoRA.config,
            tracker: adaLoRA.tracker
        )
        let stats = QKClipController.applyClip(
            model: model,
            layers: layers,
            layerMaxLogitArrays: Array(values.dropFirst(2)),
            tau: optimizer.options.qkClipTau,
            alpha: optimizer.options.qkClipAlpha
        )
        BasaltLogger(module: "MuonClip").info(
            "step=\(batch.index) maxLogit=\(String(format: "%.3f", stats.maxObservedLogit)) tau=\(optimizer.options.qkClipTau) clippedLayers=\(stats.clippedLayers) clippedHeads=\(stats.clippedHeads)"
        )
        let reportedLoss = values[0].item(Float.self).isFinite ? values[1].item(Float.self) : Float.nan
        return (reportedLoss, stats, sensitivities, nextTracker)
    }
}

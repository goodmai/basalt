import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers

final class StepJEPAJointModule: Module {
    let backbone: Module
    let components: StepJEPAComponents

    init(backbone: Module, components: StepJEPAComponents) {
        self.backbone = backbone
        self.components = components
        super.init()
    }
}

struct StepJEPAEMAState {
    private(set) var targetWeights: [String: MLXArray]
    let decay: Float

    init(components: StepJEPAComponents, decay: Float) {
        self.decay = decay
        var initial: [String: MLXArray] = [:]
        for (k, v) in components.parameters().flattened() {
            let copied = stopGradient(v)
            eval(copied)
            initial[k] = copied
        }
        self.targetWeights = initial
    }

    mutating func update(from components: StepJEPAComponents) {
        let alpha = 1.0 - decay
        var updated: [String: MLXArray] = [:]
        for (k, online) in components.parameters().flattened() {
            let next = targetWeights[k].map { stopGradient($0 * decay + online * alpha) } ?? stopGradient(online)
            eval(next)
            updated[k] = next
        }
        targetWeights = updated
    }

    func applyTargetPredictor(_ latent: MLXArray, template: StepJEPAComponents) -> MLXArray {
        let roleTable = targetWeights["role_embeddings.weight"] ?? template.roleEmbeddings.weight
        let predRole = stopGradient(roleTable[StepJEPARole.predict.tokenIndex]).asType(latent.dtype).reshaped(1, 1, -1)
        let x = latent + predRole
        guard let dw = targetWeights["pred_down.weight"],
              let db = targetWeights["pred_down.bias"],
              let uw = targetWeights["pred_up.weight"],
              let ub = targetWeights["pred_up.bias"] else {
            return stopGradient(template.predictNext(latent))
        }
        let h = geluApproximate(matmul(x, dw.asType(latent.dtype).T) + db.asType(latent.dtype))
        let out = matmul(h, uw.asType(latent.dtype).T) + ub.asType(latent.dtype)
        return stopGradient(latent + out)
    }
}

struct StepJEPABuiltSample {
    let segments: [StepJEPASegmentInput]
    let stepTokenTargets: [[Int32]]
    let answerTargets: [Int32]
}

enum StepJEPATrainSupport {
    static func buildSegments(
        sample: StepJEPASample, tokenizer: any MLXLMCommon.Tokenizer, maxSteps: Int, maxSeqLen: Int
    ) -> StepJEPABuiltSample {
        func tok(_ s: String) -> [Int32] {
            let ids = tokenizer.encode(text: s, addSpecialTokens: false).prefix(max(4, maxSeqLen / 4)).map(Int32.init)
            return ids.isEmpty ? [Int32(1)] : Array(ids)
        }
        var segments = [StepJEPASegmentInput(role: .encode, tokenIds: tok(sample.context), parentSegment: nil)]
        var stepTargets: [[Int32]] = []
        for step in sample.steps.prefix(maxSteps) {
            let sIds = tok(step)
            stepTargets.append(sIds)
            segments.append(StepJEPASegmentInput(role: .encode, tokenIds: sIds, parentSegment: segments.count - 1))
        }
        let ansIds = tok(sample.answer)
        segments.append(StepJEPASegmentInput(role: .answer, tokenIds: ansIds, parentSegment: segments.count - 1))
        return StepJEPABuiltSample(segments: segments, stepTokenTargets: stepTargets, answerTargets: ansIds)
    }

    static func computeLosses(
        mod: StepJEPAJointModule,
        built: StepJEPABuiltSample,
        request: StepJEPATrainRequest,
        ema: StepJEPAEMAState,
        seed: UInt64
    ) -> [MLXArray] {
        guard let (hidden, ranges) = try? StepJEPAForward.encodeMaskedSegments(
            model: mod.backbone, components: mod.components, inputs: built.segments
        ) else {
            let nan = MLXArray(Float.nan)
            return [nan, nan, nan, nan, nan, nan, nan]
        }
        let stepEmbeddings = (0 ..< max(1, ranges.count - 1)).map {
            hidden[0..., ranges[$0], 0...].mean(axis: 1, keepDims: true)
        }
        let transition = stepTransitionAndHalt(mod: mod, stepEmbeddings: stepEmbeddings, ema: ema)
        let stackedSteps = concatenated(stepEmbeddings, axis: 1).reshaped(-1, mod.components.hiddenDim).asType(.float32)
        let sigHelper = LeJEPALoss(baseLambda: request.lambdaSigReg, sliceCount: 128, viewsPerScene: 1)
        let sigRegLoss = sigHelper.sigRegLoss(LeJEPALoss.servedSpace(stackedSteps), seed: seed)
        let answerLoss = tokenCrossEntropy(model: mod.backbone, hidden: hidden[0..., ranges[ranges.count - 1], 0...], targetIds: built.answerTargets)
        let decodeLoss = stepEmbeddings.count > 1 && !built.stepTokenTargets.isEmpty
            ? tokenCrossEntropy(model: mod.backbone, hidden: hidden[0..., ranges[1], 0...], targetIds: built.stepTokenTargets[0])
            : MLXArray(Float(0))
        let total = MLXArray(request.lambdaJEPA) * transition.jepa
            + MLXArray(request.lambdaSigReg) * sigRegLoss
            + MLXArray(request.lambdaDecode) * decodeLoss
            + MLXArray(request.lambdaAnswer) * answerLoss
            + MLXArray(request.lambdaHalt) * transition.halt
        return [total, transition.jepa, sigRegLoss, decodeLoss, answerLoss, transition.halt, transition.meanHalt]
    }

    private static func stepTransitionAndHalt(
        mod: StepJEPAJointModule, stepEmbeddings: [MLXArray], ema: StepJEPAEMAState
    ) -> (jepa: MLXArray, halt: MLXArray, meanHalt: MLXArray) {
        let zero = MLXArray(Float(0))
        var jepaTerms: [MLXArray] = []
        var haltTargets: [Float] = []
        var haltLogits: [MLXArray] = []
        for i in 0 ..< max(0, stepEmbeddings.count - 1) {
            let pred = mod.components.predictNext(stepEmbeddings[i])
            let emaNext = stopGradient(ema.applyTargetPredictor(stepEmbeddings[i + 1], template: mod.components))
            jepaTerms.append(PHOTONStepJEPA.smoothL1Loss(pred, emaNext) + Float(1.0) - PHOTONStepJEPA.cosineSimilarity(pred, emaNext).mean())
            haltLogits.append(mod.components.haltLogit(stepEmbeddings[i]).squeezed())
            haltTargets.append(i == stepEmbeddings.count - 2 ? 1.0 : 0.0)
        }
        let jepa = jepaTerms.isEmpty ? zero : jepaTerms.reduce(zero, +) / Float(jepaTerms.count)
        guard !haltLogits.isEmpty else {
            return (jepa, zero, sigmoid(mod.components.haltLogit(stepEmbeddings[0])).mean())
        }
        let logitsArr = stacked(haltLogits)
        let halt = binaryCrossEntropy(logits: logitsArr, targets: MLXArray(haltTargets), reduction: .mean)
        return (jepa, halt, sigmoid(logitsArr).mean())
    }

    private static func tokenCrossEntropy(model: Module, hidden: MLXArray, targetIds: [Int32]) -> MLXArray {
        let len = min(hidden.dim(1), targetIds.count)
        guard len >= 2 else {
            let logits = StepJEPAForward.projectLogits(model: model, hidden: hidden[0..., 0 ..< 1, 0...]).asType(.float32)
            return crossEntropy(logits: logits, targets: MLXArray([targetIds[0]], [1, 1]), reduction: .mean)
        }
        let logits = StepJEPAForward.projectLogits(model: model, hidden: hidden[0..., 0 ..< (len - 1), 0...]).asType(.float32)
        return crossEntropy(logits: logits, targets: MLXArray(Array(targetIds[1 ..< len]), [1, len - 1]), reduction: .mean)
    }

    static func probeIsotropy(
        model: Module, components: StepJEPAComponents, dataset: StepJEPADataset, tokenizer: any MLXLMCommon.Tokenizer
    ) -> (rank: Double?, eppsPulley: Double?) {
        var vectors: [MLXArray] = []
        for sample in dataset.samples.prefix(8) {
            let built = buildSegments(sample: sample, tokenizer: tokenizer, maxSteps: 4, maxSeqLen: 64)
            guard let (hidden, ranges) = try? StepJEPAForward.encodeMaskedSegments(model: model, components: components, inputs: built.segments) else { continue }
            for r in ranges { vectors.append(hidden[0..., r, 0...].mean(axis: 1)) }
        }
        guard vectors.count >= 2 else { return (nil, nil) }
        let mat = concatenated(vectors, axis: 0).asType(.float32)
        let unit = mat / sqrt(maximum((mat * mat).sum(axis: -1, keepDims: true), MLXArray(Float(1e-18))))
        eval(unit)
        do {
            let iso = try EmbeddingIsotropy.measure(unit, sliceCount: 128, seed: 42)
            return (iso.effectiveRank, iso.eppsPulley)
        } catch {
            return (nil, nil)
        }
    }

    static func evaluateRankCollapseGuard(beforeRank: Double?, afterRank: Double?) -> Bool {
        guard let beforeRank, beforeRank.isFinite, beforeRank > 0 else { return true }
        guard let afterRank, afterRank.isFinite, afterRank > 0 else { return true }
        return afterRank < max(1.0, beforeRank * 0.5)
    }
}

extension MLXInferenceEngine {
    public func trainStepJEPA(_ request: StepJEPATrainRequest) async throws(BasaltError) -> StepJEPATrainReport {
        guard let container else { throw .modelNotLoaded }
        let validated = try request.validated()
        let dataset = try StepJEPADataset.load(from: validated.datasetPath)
        let directory = try adapterDirectory(validated.output)
        let report = try await Self.labRun(container, "StepJEPA training") { context in
            try Self.trainStepJEPAModel(validated, dataset: dataset, directory: directory, model: context.model, tokenizer: context.tokenizer)
        }
        guard self.container === container else {
            throw .inferenceError("the model changed during StepJEPA training; artifacts in \(directory.path) belong to the previous model")
        }
        return report
    }

    static func trainStepJEPAModel(
        _ request: StepJEPATrainRequest,
        dataset: StepJEPADataset,
        directory: URL,
        model: Module,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> StepJEPATrainReport {
        let backbone = LeJEPABackbone.headlessBackbone(of: model)
        guard StepJEPAForward.childUnary(of: backbone, key: "embed_tokens") != nil,
              StepJEPAForward.childUnary(of: backbone, key: "norm") != nil,
              !LeJEPABackbone.layers(of: backbone).isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "train_stepjepa: backbone requires embed_tokens, norm, and non-empty transformer layers")
        }
        let probeIds = Array(tokenizer.encode(text: "step", addSpecialTokens: true).prefix(4).map(Int32.init))
        let arr = MLXArray(probeIds.isEmpty ? [Int32(1)] : probeIds, [1, max(1, probeIds.count)])
        guard let hidden = LeJEPABackbone.encode(model: model, inputIds: arr, isCausal: true).hiddenStates else {
            throw BasaltError.invalidRequestStructure(details: "train_stepjepa: backbone has no transformer encoder path")
        }
        eval(hidden)
        let usesQKClip = request.effectiveOptimizerOptions.kind == .muonclip
        if usesQKClip { try QKClipController.validateModelSupport(for: model, prefix: "train_stepjepa") }
        let layers = request.loraTopLayers.map { top in
            let count = loraBlocks(of: model).count
            return Array(max(0, count - top) ..< count)
        } ?? request.layers
        let loraConfig = try attachLoRA(to: model, layers: layers, rank: request.rank, keys: QKClipController.targetKeysIfNeeded(for: model, usesQKClip: usesQKClip))
        var qkRestore: QKClipTrainableRestore?
        defer {
            qkRestore?.restore()
            detachLoRA(from: model)
        }
        if usesQKClip { qkRestore = try QKClipController.prepareTrainableTargets(in: model, prefix: "train_stepjepa") }

        let components = StepJEPAComponents(hiddenDim: hidden.dim(-1))
        eval(components)
        let joint = StepJEPAJointModule(backbone: model, components: components)
        var history = try runStepJEPALoop(request: request, dataset: dataset, joint: joint, tokenizer: tokenizer)
        let cfg = components.makeConfiguration(rank: request.rank, request: request, photonIntegration: model is PHOTONModel)
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(loraConfig).write(to: directory.appending(component: "adapter_config.json"))
            try JSONEncoder().encode(cfg).write(to: directory.appending(component: StepJEPAConfig.fileName))
            try LoRATrain.saveLoRAWeights(model: model, url: directory.appending(component: "adapters.safetensors"))
            try MLX.save(arrays: Dictionary(uniqueKeysWithValues: components.parameters().flattened()), url: directory.appending(component: StepJEPAConfig.weightsFileName))
        }
        history.adapterDirectory = directory.path
        history.configPath = directory.appending(component: StepJEPAConfig.fileName).path
        history.weightsPath = directory.appending(component: StepJEPAConfig.weightsFileName).path
        return history
    }

    private static func runStepJEPALoop(
        request: StepJEPATrainRequest,
        dataset: StepJEPADataset,
        joint: StepJEPAJointModule,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> StepJEPATrainReport {
        let before = StepJEPATrainSupport.probeIsotropy(model: joint.backbone, components: joint.components, dataset: dataset, tokenizer: tokenizer)
        let optimizer = TrainingOptimizerFactory.make(options: request.effectiveOptimizerOptions, learningRate: request.learningRate)
        let warmup = max(1, Int(Float(request.iterations) * request.warmupRatio))
        let schedule = joinSchedules([linearSchedule(0, end: request.learningRate, steps: warmup), cosineDecay(request.learningRate, decaySteps: max(1, request.iterations - warmup))], boundaries: [warmup])
        var ema = StepJEPAEMAState(components: joint.components, decay: request.emaDecay)
        var report = StepJEPATrainReport()
        for stepIdx in 0 ..< request.iterations {
            try Task.checkCancellation()
            let built = StepJEPATrainSupport.buildSegments(sample: dataset.samples[stepIdx % dataset.samples.count], tokenizer: tokenizer, maxSteps: request.maxLatentSteps, maxSeqLen: request.maxSeqLen)
            let (values, grads) = valueAndGrad(model: joint) { mod, _ in
                StepJEPATrainSupport.computeLosses(mod: mod, built: built, request: request, ema: ema, seed: UInt64(stepIdx) &+ 7)
            }(joint, [])
            let (clipped, norm) = clipGradNorm(gradients: grads, maxNorm: request.maxGradNorm)
            eval(values, norm)
            guard values[0].item(Float.self).isFinite, norm.item(Float.self).isFinite else {
                throw BasaltError.inferenceError("train_stepjepa: non-finite loss or grad norm at step \(stepIdx)")
            }
            optimizer.learningRate = schedule(stepIdx)
            optimizer.update(model: joint, gradients: clipped)
            eval(joint, optimizer)
            ema.update(from: joint.components)
            report.losses.append(values[0].item(Float.self))
            report.jepaLosses.append(values[1].item(Float.self))
            report.sigRegLosses.append(values[2].item(Float.self))
            report.decodeLosses.append(values[3].item(Float.self))
            report.answerLosses.append(values[4].item(Float.self))
            report.haltLosses.append(values[5].item(Float.self))
            report.gradNorms.append(norm.item(Float.self))
            report.meanHaltProbability = values[6].item(Float.self)
        }
        let after = StepJEPATrainSupport.probeIsotropy(model: joint.backbone, components: joint.components, dataset: dataset, tokenizer: tokenizer)
        (report.effectiveRankBefore, report.effectiveRankAfter, report.eppsPulleyAfter) = (before.rank, after.rank, after.eppsPulley)
        report.rankCollapseGuardTriggered = StepJEPATrainSupport.evaluateRankCollapseGuard(beforeRank: before.rank, afterRank: after.rank)
        return report
    }
}

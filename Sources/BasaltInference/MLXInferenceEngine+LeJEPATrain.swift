import Foundation
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon
import MLXOptimizers
import BasaltCore

extension MLXInferenceEngine {
    static let jepaProjection = 512
    static let jepaHidden = 2048
    static let jepaSlices = 1024
    static let jepaBatchScenes = 1...1024
    static let jepaSequence = 4...512

    public func trainJEPA(_ request: LeJEPATrainRequest) async throws(BasaltError) -> LeJEPATrainReport {
        guard let container else { throw .modelNotLoaded }
        try Self.validate(request)
        let dataset = try GoodViewDataset.load(from: request.datasetPath)
        let directory = try adapterDirectory(request.output)
        let report = try await Self.labRun(container, "JEPA training") { context in
            try Self.trainJEPA(request, dataset: dataset, directory: directory, context: context)
        }
        guard self.container === container else { throw .inferenceError("the model changed during JEPA training; the adapter in \(directory.path) is saved but belongs to the previous model") }
        return report
    }

    static func validate(_ request: LeJEPATrainRequest) throws(BasaltError) {
        func refused(_ reason: String) -> BasaltError { .invalidRequestStructure(details: "train_jepa: \(reason)") }
        guard trainingRanks.contains(request.rank) else { throw refused("rank must be in \(trainingRanks)") }
        guard trainingIterations.contains(request.iterations) else { throw refused("iterations must be in \(trainingIterations)") }
        guard jepaBatchScenes.contains(request.batchSize) else { throw refused("batchSize must be in \(jepaBatchScenes)") }
        guard jepaSequence.contains(request.maxSeqLen) else { throw refused("maxSeqLen must be in \(jepaSequence)") }
        guard request.learningRate.isFinite, request.learningRate > 0, request.learningRate <= 1 else { throw refused("learningRate must be in (0, 1]") }
        guard request.weightDecay.isFinite, request.weightDecay >= 0 else { throw refused("weightDecay must be finite and non-negative") }
        guard request.warmupRatio.isFinite, (0 ... 1).contains(request.warmupRatio) else { throw refused("warmupRatio must be in [0, 1]") }
        guard request.lambda.isFinite, request.lambda >= 0 else { throw refused("lambda must be finite and non-negative") }
        guard request.maxGradNorm.isFinite, request.maxGradNorm > 0 else { throw refused("maxGradNorm must be finite and positive") }
        guard request.servedSigReg.isFinite, request.servedSigReg >= 0 else { throw refused("servedSigReg must be finite and non-negative") }
        guard (request.loraTopLayers ?? 1) >= 1, request.loraTopLayers == nil || request.layers == nil else { throw refused("loraTopLayers must be positive and is exclusive with layers") }
        try request.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "train_jepa")
    }

    static func jepaSchedule(_ request: LeJEPATrainRequest) -> (Int) -> Float {
        let warmup = max(1, Int(Float(request.iterations) * request.warmupRatio))
        return joinSchedules(
            [linearSchedule(0, end: request.learningRate, steps: warmup),
             cosineDecay(request.learningRate, decaySteps: max(1, request.iterations - warmup))],
            boundaries: [warmup])
    }

    static func jepaScenes(_ scenes: [GoodViewScene], batchSize: Int, step: Int) -> [GoodViewScene] {
        let size = min(batchSize, scenes.count)
        return (0 ..< size).map { scenes[(step * size + $0) % scenes.count] }
    }

    static func embeddingRank(_ head: JEPAHead, _ batch: GoodViewBatch) -> Int? {
        let projected = head(batch.inputIds, attentionMask: batch.attentionMask).projected
        eval(projected)
        return (try? WeightSpectrum.measure(rows: projected.dim(0), columns: projected.dim(1)) { projected[$0] })?.rank
    }

    static func trainJEPA(
        _ request: LeJEPATrainRequest, dataset: GoodViewDataset, directory: URL, context: ModelContext
    ) throws -> LeJEPATrainReport {
        let collator = GoodViewCollator(maxSeqLen: request.maxSeqLen)
        let encode: (String) -> [Int] = { context.tokenizer.encode(text: $0, addSpecialTokens: true) }
        var rng = SplitMix64(seed: 0)
        let probe = try collator.collate(scenes: jepaScenes(dataset.scenes, batchSize: request.batchSize, step: 0), encode: encode, rng: &rng)
        guard let hidden = LeJEPABackbone.encode(model: context.model, inputIds: probe.inputIds[0 ..< 1], isCausal: request.isCausal).hiddenStates else {
            throw BasaltError.invalidRequestStructure(details: "train_jepa: this architecture has no attention-only encoder path (hybrid and recurrent layers are not supported)")
        }
        let usesQKClip = request.effectiveOptimizerOptions.kind == .muonclip
        if usesQKClip { try QKClipController.validateModelSupport(for: context.model, prefix: "train_jepa") }
        let keys = QKClipController.targetKeysIfNeeded(for: context.model, usesQKClip: usesQKClip)
        let configuration = try attachLoRA(to: context.model, layers: loraLayers(request, model: context.model), rank: request.rank, keys: keys)
        var qkRestore: QKClipTrainableRestore?
        defer {
            qkRestore?.restore()
            detachLoRA(from: context.model)
        }
        if usesQKClip { qkRestore = try QKClipController.prepareTrainableTargets(in: context.model, prefix: "train_jepa") }
        let head = JEPAHead(
            backbone: context.model, inputDim: hidden.dim(-1), hiddenDim: jepaHidden, outputDim: jepaProjection,
            isCausal: request.isCausal, poolingStrategy: .mean)
        head.projector.train(false)
        let rankBefore = embeddingRank(head, probe)
        head.projector.train()
        var history = try jepaSteps(request, dataset: dataset, collator: collator, encode: encode, head: head)
        head.projector.train(false)
        history.embeddingRankBefore = rankBefore
        history.embeddingRankAfter = embeddingRank(head, probe)
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(configuration).write(to: directory.appending(component: "adapter_config.json"))
            try JSONEncoder().encode(LeJEPAAdapterMode(isCausal: request.isCausal))
                .write(to: directory.appending(component: LeJEPAAdapterMode.fileName))
            try LoRATrain.saveLoRAWeights(model: context.model, url: directory.appending(component: "adapters.safetensors"))
            try MLX.save(arrays: Dictionary(uniqueKeysWithValues: head.projector.parameters().flattened()), url: directory.appending(component: "jepa_projector.safetensors"))
        }
        history.adapterDirectory = directory.path
        history.projectorPath = directory.appending(component: "jepa_projector.safetensors").path
        return history
    }

    static func jepaSteps(
        _ request: LeJEPATrainRequest, dataset: GoodViewDataset, collator: GoodViewCollator, encode: (String) -> [Int], head: JEPAHead
    ) throws -> LeJEPATrainReport {
        let views = GoodViewCollator.totalViewsPerScene
        let loss = LeJEPALoss(baseLambda: request.lambda, referenceSamples: request.batchSize * views, sliceCount: jepaSlices, viewsPerScene: views)
        let optimizer = TrainingOptimizerFactory.make(options: request.effectiveOptimizerOptions, learningRate: request.learningRate)
        if optimizer.usesQKClip {
            try QKClipController.validateTrainableSupport(for: head.backbone, prefix: "train_jepa")
        }
        let schedule = jepaSchedule(request)
        let step = valueAndGrad(model: head) { head, arrays in
            let (embeddings, projected) = head(arrays[0], attentionMask: arrays[1])
            let out = loss(projected, directions: arrays[2])
            guard arrays.count > 3 else { return [out.total, out.invariance, out.sigReg] }
            let served = loss.sigRegLoss(LeJEPALoss.servedSpace(embeddings), directions: arrays[3])
            return [out.total + MLXArray(request.servedSigReg) * served, out.invariance, out.sigReg, served]
        }
        var report = LeJEPATrainReport()
        var served: [Float] = []
        for index in 0 ..< request.iterations {
            try Task.checkCancellation()
            let seed = UInt64(index) &+ 42
            var rng = SplitMix64(seed: seed)
            let batch = try collator.collate(scenes: jepaScenes(dataset.scenes, batchSize: request.batchSize, step: index), encode: encode, rng: &rng)
            let directions = LeJEPALoss.unitDirections(projDim: jepaProjection, sliceCount: jepaSlices, seed: seed)
            let (values, gradients) = step(head, [batch.inputIds, batch.attentionMask, directions] + servedDirections(request, head: head, seed: seed))
            let (clipped, norm) = clipGradNorm(gradients: gradients, maxNorm: request.maxGradNorm)
            eval(values, norm)
            let total = values[0].item(Float.self)
            guard total.isFinite, norm.item(Float.self).isFinite else {
                throw BasaltError.inferenceError(
                    "train_jepa: the loss or its gradient became non-finite at step \(index) (loss \(total), invariance \(values[1].item(Float.self)), "
                        + "SIGReg \(values[2].item(Float.self)), gradient norm \(norm.item(Float.self))); "
                        + "the steps before it: loss \(report.losses.suffix(4)), gradient norm \(report.gradNorms.suffix(4)); nothing was saved")
            }
            optimizer.learningRate = schedule(index)
            optimizer.update(model: head, gradients: clipped)
            eval(head, optimizer)
            if optimizer.usesQKClip {
                QKClipController.measureAndClip(model: head.backbone, inputs: batch.inputIds, isCausal: request.isCausal, options: optimizer.options)
            }
            report.losses.append(total)
            report.invarianceLosses.append(values[1].item(Float.self))
            report.sigRegLosses.append(values[2].item(Float.self))
            report.gradNorms.append(norm.item(Float.self))
            served += values.dropFirst(3).map { $0.item(Float.self) }
        }
        var result = LeJEPATrainReport(
            losses: reported(report.losses), invarianceLosses: reported(report.invarianceLosses),
            sigRegLosses: reported(report.sigRegLosses), gradNorms: reported(report.gradNorms))
        result.servedSigRegLosses = served.isEmpty ? nil : reported(served)
        return result
    }
}

extension MLXInferenceEngine {
    static func loraLayers(_ request: LeJEPATrainRequest, model: Module) -> [Int]? {
        guard let top = request.loraTopLayers else { return request.layers }
        let count = loraBlocks(of: model).count
        return Array(max(0, count - top) ..< count)
    }

    static func servedDirections(_ request: LeJEPATrainRequest, head: JEPAHead, seed: UInt64) -> [MLXArray] {
        guard request.servedSigReg > 0 else { return [] }
        return [LeJEPALoss.unitDirections(projDim: head.projector.inputDim, sliceCount: jepaSlices, seed: seed)]
    }
}

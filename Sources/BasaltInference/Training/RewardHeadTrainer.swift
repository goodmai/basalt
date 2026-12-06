import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

public struct ScalarProjectionConfig: Codable, Sendable, Equatable {
    public var inputDim: Int
    public var hiddenDim: Int?

    public init(inputDim: Int, hiddenDim: Int? = nil) {
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim
    }
}

public final class ScalarProjectionHead: Module, UnaryLayer {
    @ModuleInfo(key: "fc1") var fc1: Linear?
    @ModuleInfo(key: "proj") var proj: Linear

    public let inputDim: Int
    public let hiddenDim: Int?

    public init(inputDim: Int, hiddenDim: Int? = nil) {
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim
        if let hiddenDim {
            _fc1.wrappedValue = Linear(inputDim, hiddenDim, bias: true)
            _proj.wrappedValue = Linear(hiddenDim, 1, bias: true)
        } else {
            _fc1.wrappedValue = nil
            _proj.wrappedValue = Linear(inputDim, 1, bias: true)
        }
        super.init()
        eval(self)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x.asType(.float32)
        let activated = fc1.map { silu($0(h)) } ?? h
        return proj(activated).squeezed(axis: -1)
    }

    public func save(to directory: URL, prefix: String) throws {
        try withTaskCancellationShield {
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
            let config = ScalarProjectionConfig(inputDim: inputDim, hiddenDim: hiddenDim)
            let configURL = directory.appending(component: "\(prefix)_config.json")
            try JSONEncoder().encode(config).write(to: configURL)
            let weights = Dictionary(uniqueKeysWithValues: parameters().flattened())
            eval(Array(weights.values))
            try MLX.save(arrays: weights, url: directory.appending(component: "\(prefix).safetensors"))
        }
    }

    public static func load(from path: String, prefix: String) throws -> ScalarProjectionHead {
        let expanded = (path as NSString).expandingTildeInPath
        let url = URL(fileURLWithPath: expanded)
        let isFile = url.pathExtension == "safetensors"
        let weightsURL = isFile ? url : url.appending(component: "\(prefix).safetensors")
        let dirURL = isFile ? url.deletingLastPathComponent() : url
        let configURL = dirURL.appending(component: "\(prefix)_config.json")
        let config: ScalarProjectionConfig
        do {
            config = try JSONDecoder().decode(ScalarProjectionConfig.self, from: Data(contentsOf: configURL))
        } catch {
            throw BasaltError.invalidRequestStructure(details: "\(prefix): cannot read config at \(configURL.path)")
        }
        let head = ScalarProjectionHead(inputDim: config.inputDim, hiddenDim: config.hiddenDim)
        do {
            let arrays = try MLX.loadArrays(url: weightsURL)
            try head.update(parameters: ModuleParameters.unflattened(arrays), verify: .all)
            eval(head)
        } catch {
            throw BasaltError.invalidRequestStructure(details: "\(prefix): cannot load weights at \(weightsURL.path): \(error.localizedDescription)")
        }
        return head
    }
}

enum ForwardHiddenExtractor {
    static func validateSupport(
        model: any LanguageModel,
        prefix: String
    ) throws -> (norm: any UnaryLayer, hiddenDim: Int) {
        guard let norm = MultiHeadDecisionEngine.finalNorm(of: model) else {
            throw BasaltError.invalidRequestStructure(
                details: "\(prefix): architecture exposes no final normalization layer for ForwardProbe"
            )
        }
        let probeTokens = MLXArray([Int32(0), Int32(0)]).reshaped([1, 2])
        let probe = FinalResidual()
        _ = forwardModel(model, inputs: probeTokens, probe: probe)
        guard let residual = probe.hidden, residual.ndim == 3, residual.dim(-1) > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "\(prefix): architecture does not report residual hidden states to ForwardProbe"
            )
        }
        let hiddenDim = residual.dim(-1)
        Memory.clearCache()
        return (norm, hiddenDim)
    }

    static func forwardWithHidden(
        model: any LanguageModel,
        inputs: MLXArray
    ) throws -> (logits: MLXArray, residual: MLXArray) {
        let probe = FinalResidual()
        let logits = forwardModel(model, inputs: inputs, probe: probe)
        guard let residual = probe.hidden else {
            throw BasaltError.invalidRequestStructure(
                details: "forward: architecture reported no residual hidden states to ForwardProbe"
            )
        }
        return (logits, residual)
    }

    static func forwardWithOptionalHidden(
        model: any LanguageModel,
        inputs: MLXArray
    ) -> (logits: MLXArray, residual: MLXArray?) {
        let probe = FinalResidual()
        let logits = forwardModel(model, inputs: inputs, probe: probe)
        return (logits, probe.hidden)
    }

    static func lastTokenHidden(
        model: any LanguageModel,
        norm: any UnaryLayer,
        tokens: [Int]
    ) throws -> MLXArray {
        let input = MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count])
        let (_, residual) = try forwardWithHidden(model: model, inputs: input)
        let lastSlice = residual[0 ..< 1, (tokens.count - 1) ..< tokens.count]
        return norm(lastSlice)[0, 0].asType(.float32)
    }

    private static func forwardModel(
        _ model: any LanguageModel,
        inputs: MLXArray,
        probe: FinalResidual
    ) -> MLXArray {
        if let probable = model as? any BasaltProbableModel {
            return probable.forwardWithProbe(inputs, cache: nil, probe: probe)
        }
        return withForwardProbe(probe) { model(inputs, cache: nil) }
    }
}

private struct CachedHiddenPair: Sendable {
    let chosen: [Float]
    let rejected: [Float]
}

public enum RewardHeadTrainer {
    public static func bradleyTerryLoss(chosenScores: MLXArray, rejectedScores: MLXArray) -> MLXArray {
        ADPOTrainer.negLogSigmoid(chosenScores - rejectedScores).mean()
    }

    static func train(
        pairs: [PreferencePair],
        config: RewardHeadConfig,
        directory: URL?,
        context: ModelContext
    ) throws -> (head: ScalarProjectionHead, report: RewardHeadReport) {
        let (norm, hiddenDim) = try ForwardHiddenExtractor.validateSupport(model: context.model, prefix: "rm")
        let tokenized = try OfflineDPOTrainer.tokenize(pairs, maxSeqLen: config.maxSeqLen, context: context)
        guard !tokenized.isEmpty else {
            throw BasaltError.invalidRequestStructure(
                details: "rm: no valid tokenized preference pairs within maxSeqLen \(config.maxSeqLen)"
            )
        }
        let cached = try extractHiddenPairs(tokenized: tokenized, model: context.model, norm: norm)
        let head = withRandomState(MLXRandom.RandomState(seed: config.seed)) {
            ScalarProjectionHead(inputDim: hiddenDim, hiddenDim: config.hiddenDim)
        }
        let before = evaluate(head: head, cached: cached, hiddenDim: hiddenDim)
        let losses = try optimizeHead(head: head, cached: cached, hiddenDim: hiddenDim, config: config)
        let after = evaluate(head: head, cached: cached, hiddenDim: hiddenDim)
        if let directory {
            try head.save(to: directory, prefix: "reward_head")
        }
        var report = RewardHeadReport(outputPath: directory?.path ?? "")
        report.losses = losses
        report.accuracyBefore = before.accuracy
        report.accuracyAfter = after.accuracy
        report.meanMarginBefore = before.meanMargin
        report.meanMarginAfter = after.meanMargin
        return (head, report)
    }

    private static func extractHiddenPairs(
        tokenized: [TokenizedPreferencePair],
        model: any LanguageModel,
        norm: any UnaryLayer
    ) throws -> [CachedHiddenPair] {
        var cached: [CachedHiddenPair] = []
        cached.reserveCapacity(tokenized.count)
        for pair in tokenized {
            try Task.checkCancellation()
            let ch = try ForwardHiddenExtractor.lastTokenHidden(model: model, norm: norm, tokens: pair.promptIds + pair.chosenIds)
            let rj = try ForwardHiddenExtractor.lastTokenHidden(model: model, norm: norm, tokens: pair.promptIds + pair.rejectedIds)
            eval(ch, rj)
            cached.append(CachedHiddenPair(chosen: ch.asArray(Float.self), rejected: rj.asArray(Float.self)))
            Memory.clearCache()
        }
        return cached
    }

    private static func optimizeHead(
        head: ScalarProjectionHead,
        cached: [CachedHiddenPair],
        hiddenDim: Int,
        config: RewardHeadConfig
    ) throws -> [Float] {
        let optimizer = AdamW(learningRate: config.learningRate, weightDecay: config.weightDecay)
        let stepFn = valueAndGrad(model: head) { head, arrays in
            let rW = head(arrays[0])
            let rL = head(arrays[1])
            return [bradleyTerryLoss(chosenScores: rW, rejectedScores: rL)]
        }
        var rng = SplitMix64(seed: config.seed)
        var order: [Int] = []
        var cursor = 0
        var losses: [Float] = []
        losses.reserveCapacity(config.iterations)
        for step in 0 ..< config.iterations {
            try Task.checkCancellation()
            let batch = OfflineDPOTrainer.nextBatch(from: cached, batchSize: config.batchSize, order: &order, cursor: &cursor, rng: &rng)
            let chosenArr = MLXArray(batch.flatMap(\.chosen)).reshaped([batch.count, hiddenDim])
            let rejectedArr = MLXArray(batch.flatMap(\.rejected)).reshaped([batch.count, hiddenDim])
            let (values, grads) = stepFn(head, [chosenArr, rejectedArr])
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: config.maxGradNorm)
            optimizer.update(model: head, gradients: clipped)
            eval(head, optimizer, values)
            let loss = values[0].item(Float.self)
            guard loss.isFinite else {
                throw BasaltError.inferenceError("rm: reward head loss became non-finite at step \(step)")
            }
            losses.append(loss)
        }
        return losses
    }

    private static func evaluate(
        head: ScalarProjectionHead,
        cached: [CachedHiddenPair],
        hiddenDim: Int
    ) -> (accuracy: Float, meanMargin: Float) {
        let chosenArr = MLXArray(cached.flatMap(\.chosen)).reshaped([cached.count, hiddenDim])
        let rejectedArr = MLXArray(cached.flatMap(\.rejected)).reshaped([cached.count, hiddenDim])
        let margins = head(chosenArr) - head(rejectedArr)
        eval(margins)
        let values = margins.asArray(Float.self)
        let correct = values.count { $0 > 0 }
        let meanMargin = values.reduce(Float(0), +) / Float(max(1, values.count))
        return (Float(correct) / Float(max(1, values.count)), meanMargin)
    }
}

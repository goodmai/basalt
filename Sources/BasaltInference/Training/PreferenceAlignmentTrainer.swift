import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXOptimizers
import BasaltCore

protocol PreferenceSequenceSample {
    var promptIds: [Int] { get }
    var primaryResponseIds: [Int] { get }
}

extension CachedDPOPair: PreferenceSequenceSample {
    var promptIds: [Int] { pair.promptIds }
    var primaryResponseIds: [Int] { pair.chosenIds }
}

struct CachedKTOExample: Sendable, PreferenceSequenceSample {
    let promptIds: [Int]
    let completionIds: [Int]
    let desirable: Bool
    let refLogp: Float

    var primaryResponseIds: [Int] { completionIds }
}

public enum KTOTrainer {
    public static func batchLoss(
        policyLogProbs: [MLXArray],
        refLogps: [Float],
        desirable: [Bool],
        beta: Float,
        weights: KTOWeights = KTOWeights()
    ) -> MLXArray {
        let count = min(policyLogProbs.count, min(refLogps.count, desirable.count))
        guard count > 0 else { return MLXArray(Float(0)) }
        let logRatios = (0 ..< count).map { policyLogProbs[$0].sum() - MLXArray(refLogps[$0]) }
        let z0: MLXArray
        if count >= 2 {
            z0 = maximum(MLXArray(Float(0)), stopGradient(stacked(logRatios).mean()))
        } else {
            z0 = MLXArray(Float(0))
        }
        let betaArr = MLXArray(beta)
        var losses: [MLXArray] = []
        losses.reserveCapacity(count)
        for index in 0 ..< count {
            let signed = desirable[index]
                ? betaArr * (logRatios[index] - z0)
                : betaArr * (z0 - logRatios[index])
            let weight = desirable[index] ? weights.desirable : weights.undesirable
            losses.append(MLXArray(weight) * sigmoid(-signed))
        }
        return stacked(losses).mean()
    }

    static func train(
        examples: [BinaryFeedbackExample],
        config: OfflineDPOConfig,
        directory: URL,
        family: String?,
        context: ModelContext
    ) throws -> OfflineDPOReport {
        try config.effectiveOptimizerOptions.validateAdapterCompatible(prefix: "kto")
        let tokenized = try tokenize(examples, maxSeqLen: config.maxSeqLen, context: context)
        guard !tokenized.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "kto: no valid tokenized examples within maxSeqLen \(config.maxSeqLen)")
        }
        let usesQKClip = config.effectiveOptimizerOptions.kind == .muonclip
        if usesQKClip { try QKClipController.validateModelSupport(for: context.model, prefix: "kto") }
        var qkRestore: QKClipTrainableRestore?
        defer {
            qkRestore?.restore()
            _ = PHMAdapterApplicator.revert(in: context.model)
        }
        let (configuration, cached) = try attachAndCacheReference(tokenized: tokenized, config: config, model: context.model)
        if usesQKClip { qkRestore = try QKClipController.prepareTrainableTargets(in: context.model, prefix: "kto") }
        let evalSubset = Array(tokenized.prefix(min(4, tokenized.count)).map {
            TokenizedPreferencePair(promptIds: $0.promptIds, chosenIds: $0.completionIds, rejectedIds: $0.completionIds)
        })
        let entropyBefore = ADPOTrainer.policyEntropy(model: context.model, pairs: evalSubset)
        let before = evaluate(model: context.model, cached: cached)
        let (losses, stabilitySummary) = try OfflineDPOTrainer.optimizeLoop(
            items: cached,
            evalSubset: evalSubset,
            entropyBefore: entropyBefore,
            config: config,
            model: context.model
        ) { batch in
            [batchObjective(model: context.model, batch: batch, config: config)]
        }
        let entropyAfter = ADPOTrainer.policyEntropy(model: context.model, pairs: evalSubset)
        let after = evaluate(model: context.model, cached: cached)
        var gatePassed: Bool?
        if let gate = config.gate {
            gatePassed = try MLXInferenceEngine.gate(gate, context: context, live: [:], family: family).passed
        }
        try MLXInferenceEngine.saveConfiguredAdapter(configuration, model: context.model, to: directory)
        var report = OfflineDPOReport(outputPath: directory.path)
        report.losses = losses
        report.meanMarginBefore = before.meanMargin
        report.meanMarginAfter = after.meanMargin
        report.preferenceAccuracyBefore = before.accuracy
        report.preferenceAccuracyAfter = after.accuracy
        report.klDivergence = after.klDivergence
        report.gatePassed = gatePassed
        report.stabilitySummary = stabilitySummary
        report.entropyBefore = entropyBefore
        report.entropyAfter = entropyAfter
        report.sharpeningTax = ADPOMetrics.sharpeningTax(before: entropyBefore, after: entropyAfter)
        return report
    }
}

extension KTOTrainer {
    static func tokenize(
        _ examples: [BinaryFeedbackExample],
        maxSeqLen: Int,
        context: ModelContext
    ) throws -> [(promptIds: [Int], completionIds: [Int], desirable: Bool)] {
        let vocab = MLXInferenceEngine.vocabularySize(context.model)
        let eos = context.tokenizer.eosTokenId.map { [$0] } ?? []
        var tokenized: [(promptIds: [Int], completionIds: [Int], desirable: Bool)] = []
        tokenized.reserveCapacity(examples.count)
        for example in examples {
            try Task.checkCancellation()
            let promptIds = try MLXInferenceEngine.labPrompt(example.prompt, context)
            guard promptIds.count < maxSeqLen, OfflineDPOTrainer.isValidTokens(promptIds, vocab: vocab) else { continue }
            let budget = maxSeqLen - promptIds.count
            let completionIds = Array((context.tokenizer.encode(text: example.completion, addSpecialTokens: false) + eos).prefix(budget))
            guard OfflineDPOTrainer.isValidTokens(completionIds, vocab: vocab) else { continue }
            tokenized.append((promptIds: promptIds, completionIds: completionIds, desirable: example.desirable))
        }
        return tokenized
    }

    static func attachAndCacheReference(
        tokenized: [(promptIds: [Int], completionIds: [Int], desirable: Bool)],
        config: OfflineDPOConfig,
        model: any LanguageModel
    ) throws -> (ConfiguredAdapter, [CachedKTOExample]) {
        if let initPath = config.initialAdapterPath {
            let initURL = URL(fileURLWithPath: (initPath as NSString).expandingTildeInPath)
            let configuration = try OfflineDPOTrainer.attachInitialAdapter(at: initURL, to: model)
            let cached = try cacheReference(tokenized, model: model)
            return (configuration, cached)
        }
        let cached = try cacheReference(tokenized, model: model)
        let method = MLXInferenceEngine.configuredMethod(explicit: config.method, fallbackRank: config.rank)
        let keys = QKClipController.targetKeysIfNeeded(for: model, usesQKClip: config.effectiveOptimizerOptions.kind == .muonclip)
        let configuration = try withRandomState(MLXRandom.RandomState(seed: config.seed)) {
            try MLXInferenceEngine.attachConfiguredAdapter(to: model, layers: config.layers, method: method, keys: keys)
        }
        return (configuration, cached)
    }

    private static func cacheReference(
        _ examples: [(promptIds: [Int], completionIds: [Int], desirable: Bool)],
        model: any LanguageModel
    ) throws -> [CachedKTOExample] {
        var cached: [CachedKTOExample] = []
        cached.reserveCapacity(examples.count)
        for item in examples {
            try Task.checkCancellation()
            let lp = ADPOTrainer.tokenLogProbs(model: model, promptIds: item.promptIds, responseIds: item.completionIds).sum()
            eval(lp)
            cached.append(CachedKTOExample(
                promptIds: item.promptIds,
                completionIds: item.completionIds,
                desirable: item.desirable,
                refLogp: lp.item(Float.self)
            ))
        }
        return cached
    }

    private static func batchObjective(
        model: any LanguageModel,
        batch: [CachedKTOExample],
        config: OfflineDPOConfig
    ) -> MLXArray {
        let logProbs = batch.map { item in
            ADPOTrainer.tokenLogProbs(model: model, promptIds: item.promptIds, responseIds: item.completionIds)
        }
        return batchLoss(
            policyLogProbs: logProbs,
            refLogps: batch.map(\.refLogp),
            desirable: batch.map(\.desirable),
            beta: config.beta,
            weights: KTOWeights(desirable: config.ktoDesirableWeight, undesirable: config.ktoUndesirableWeight)
        )
    }

    static func evaluate(model: any LanguageModel, cached: [CachedKTOExample]) -> DPOEvalMetrics {
        guard !cached.isEmpty else { return DPOEvalMetrics(meanMargin: 0, accuracy: 0, klDivergence: 0) }
        var rewards: [Float] = []
        var desirableRewards: [Float] = []
        var undesirableRewards: [Float] = []
        var klSum: Float = 0
        rewards.reserveCapacity(cached.count)
        for item in cached {
            let lp = ADPOTrainer.tokenLogProbs(model: model, promptIds: item.promptIds, responseIds: item.completionIds).sum()
            eval(lp)
            let pi = lp.item(Float.self)
            let reward = pi - item.refLogp
            rewards.append(reward)
            if item.desirable { desirableRewards.append(reward) } else { undesirableRewards.append(reward) }
            let n = Float(max(1, item.completionIds.count))
            klSum += DPOMath.schulmanKL(logPolicy: pi / n, logReference: item.refLogp / n)
        }
        let z0 = KTOMath.referenceKLBaseline(logRatios: rewards)
        let correct = zip(cached, rewards).filter { $0.0.desirable ? ($0.1 > z0) : ($0.1 < z0) }.count
        return DPOEvalMetrics(
            meanMargin: ktoMargin(desirable: desirableRewards, undesirable: undesirableRewards),
            accuracy: Float(correct) / Float(cached.count),
            klDivergence: klSum / Float(cached.count)
        )
    }

    private static func ktoMargin(desirable: [Float], undesirable: [Float]) -> Float {
        let posMean = desirable.isEmpty ? Float(0) : desirable.reduce(Float(0), +) / Float(desirable.count)
        let negMean = undesirable.isEmpty ? Float(0) : undesirable.reduce(Float(0), +) / Float(undesirable.count)
        if !desirable.isEmpty && !undesirable.isEmpty { return posMean - negMean }
        return desirable.isEmpty ? -negMean : posMean
    }
}

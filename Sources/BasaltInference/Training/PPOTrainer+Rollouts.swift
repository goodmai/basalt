import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

struct RawPPORollout {
    let promptIds: [Int]
    let responseIds: [Int]
    let oldLogProbs: [Float]
    let oldValues: [Float]
}

extension PPOTrainer {
    static func collectRoundRollouts(
        round: Int,
        env: PPOEnvironment,
        valueHead: ScalarProjectionHead,
        stops: Set<Int>,
        config: PPOConfig,
        context: ModelContext
    ) throws -> [PPORollout] {
        var rng = SplitMix64(seed: config.seed ^ (UInt64(bitPattern: Int64(round)) &* 0x9E37_79B9_7F4A_7C15))
        var raw: [RawPPORollout] = []
        for slot in 0 ..< config.rolloutsPerRound {
            try Task.checkCancellation()
            let promptIdx = Int(rng.next() % UInt64(env.promptCache.count))
            let promptIds = env.promptCache[promptIdx]
            let seed = GRPOTrainer.rolloutSeed(base: config.seed, round: round, taskIndex: promptIdx, slot: slot)
            var genCfg = GRPOConfig(rounds: config.rounds, learningRate: config.learningRate, seed: seed)
            genCfg.maxTokens = config.maxTokens
            genCfg.temperature = config.temperature
            let sample = try GRPOTrainer.sampleOne(promptIds: promptIds, seed: seed, config: genCfg, stops: stops, context: context)
            guard !sample.tokenIds.isEmpty else { continue }
            let (oldLP, oldV) = policyLogProbsAndValues(
                model: context.model,
                valueHead: valueHead,
                norm: env.norm,
                promptIds: promptIds,
                responseIds: sample.tokenIds
            )
            eval(oldLP, oldV)
            raw.append(RawPPORollout(
                promptIds: promptIds,
                responseIds: sample.tokenIds,
                oldLogProbs: oldLP.asArray(Float.self),
                oldValues: oldV.asArray(Float.self)
            ))
            Memory.clearCache()
        }
        guard !raw.isEmpty else { return [] }
        return try scoreAndComputeGAE(raw: raw, rewardHead: env.rewardHead, norm: env.norm, config: config, model: context.model)
    }

    private static func scoreAndComputeGAE(
        raw: [RawPPORollout],
        rewardHead: any RewardScoringHead,
        norm: any UnaryLayer,
        config: PPOConfig,
        model: any LanguageModel
    ) throws -> [PPORollout] {
        let refOutputs: [(refLogProbs: [Float], reward: Float)] = try ADPOTrainer.withReferencePolicy(in: model) {
            try raw.map { item in
                let full = item.promptIds + item.responseIds
                let inputs = MLXArray(full.map(Int32.init)).reshaped([1, full.count])
                let (logits, residual) = try ForwardHiddenExtractor.forwardWithHidden(model: model, inputs: inputs)
                let pLen = item.promptIds.count
                let rLen = item.responseIds.count
                let refLogits = logits[0..., (pLen - 1) ..< (pLen - 1 + rLen), 0...].reshaped([rLen, logits.dim(-1)]).asType(.float32)
                let targets = MLXArray(item.responseIds.map(Int32.init)).reshaped([rLen, 1])
                let refLP = takeAlong(refLogits, targets, axis: -1).reshaped([rLen]) - logSumExp(refLogits, axis: -1)
                let lastHidden = norm(residual[0 ..< 1, (full.count - 1) ..< full.count])[0, 0].asType(.float32)
                let score = rewardHead(lastHidden)
                eval(refLP, score)
                Memory.clearCache()
                return (refLP.asArray(Float.self), score.item(Float.self))
            }
        }
        return assembleGAERollouts(raw: raw, refOutputs: refOutputs, config: config)
    }

    private static func assembleGAERollouts(
        raw: [RawPPORollout],
        refOutputs: [(refLogProbs: [Float], reward: Float)],
        config: PPOConfig
    ) -> [PPORollout] {
        var rollouts: [PPORollout] = []
        rollouts.reserveCapacity(raw.count)
        var allAdvantages: [Float] = []
        for (item, refOut) in zip(raw, refOutputs) {
            let shaped = PPOMath.shapedTokenRewards(
                reward: refOut.reward,
                logPolicies: item.oldLogProbs,
                logReferences: refOut.refLogProbs,
                betaKL: config.betaKL
            )
            let gae = PPOMath.computeGAE(
                rewards: shaped.rewards,
                values: item.oldValues,
                gamma: config.gaeGamma,
                lambda: config.gaeLambda
            )
            let meanKL = shaped.kls.reduce(Float(0), +) / Float(max(1, shaped.kls.count))
            allAdvantages.append(contentsOf: gae.advantages)
            rollouts.append(PPORollout(
                promptIds: item.promptIds,
                responseIds: item.responseIds,
                oldLogProbs: item.oldLogProbs,
                refLogProbs: refOut.refLogProbs,
                advantages: gae.advantages,
                returns: gae.returns,
                oldValues: item.oldValues,
                reward: refOut.reward,
                kl: meanKL
            ))
        }
        let whitened = PPOMath.whiten(allAdvantages)
        var offset = 0
        for idx in rollouts.indices {
            let len = rollouts[idx].advantages.count
            rollouts[idx].advantages = Array(whitened[offset ..< (offset + len)])
            offset += len
        }
        return rollouts
    }

    static func policyLogProbsAndValues(
        model: any LanguageModel,
        valueHead: ScalarProjectionHead,
        norm: any UnaryLayer,
        promptIds: [Int],
        responseIds: [Int]
    ) -> (logProbs: MLXArray, values: MLXArray) {
        let pLen = promptIds.count
        let rLen = responseIds.count
        let full = promptIds + responseIds
        let inputs = MLXArray(full.dropLast().map(Int32.init)).reshaped([1, pLen + rLen - 1])
        let (logits, maybeResidual) = ForwardHiddenExtractor.forwardWithOptionalHidden(model: model, inputs: inputs)
        let responseLogits = logits[0..., (pLen - 1) ..< (pLen - 1 + rLen), 0...].reshaped([rLen, logits.dim(-1)]).asType(.float32)
        let targets = MLXArray(responseIds.map(Int32.init)).reshaped([rLen, 1])
        let logProbs = takeAlong(responseLogits, targets, axis: -1).reshaped([rLen]) - logSumExp(responseLogits, axis: -1)
        guard let residual = maybeResidual else {
            return (logProbs, MLXArray.zeros([rLen], dtype: .float32))
        }
        let hiddenSlice = stopGradient(residual[0..., (pLen - 1) ..< (pLen - 1 + rLen), 0...]).reshaped([rLen, residual.dim(-1)])
        let normed = stopGradient(norm(hiddenSlice))
        let values = valueHead(normed).reshaped([rLen])
        return (logProbs, values)
    }
}

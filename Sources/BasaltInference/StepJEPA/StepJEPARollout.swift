import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct StepJEPARolloutResult: Sendable {
    public let trace: StepJEPARolloutTrace
    public let isolatedScratchCleaned: Bool
}

public enum StepJEPARolloutEngine {
    public static func runLatentRollout(
        model: Module,
        tokenizer: any MLXLMCommon.Tokenizer,
        promptTokens: [Int],
        components: StepJEPAComponents,
        config: LatentReasoningConfig
    ) throws(BasaltError) -> StepJEPARolloutResult {
        let validated = try config.validated()
        let ids = promptTokens.isEmpty ? [Int32(1)] : promptTokens.map(Int32.init)
        let backbone = try resolveBackbone(of: model)
        var scratchCaches: [any KVCache] = backbone.blocks.map { _ in KVCacheSimple() }
        var z = encodeLastToken(
            backbone: backbone,
            promptIds: ids,
            components: components,
            caches: scratchCaches
        )
        let loopResult = stepLatentLoop(model: model, tokenizer: tokenizer, initialLatent: &z, components: components, config: validated)
        let isolatedSlots = scratchCaches.reduce(0) { $0 + $1.offset }
        scratchCaches.removeAll()
        let trace = StepJEPARolloutTrace(
            stepsExecuted: loopResult.haltProbs.count,
            haltedEarly: loopResult.haltedEarly,
            haltProbabilities: loopResult.haltProbs,
            decodedSteps: validated.decodeSteps ? loopResult.decodedSteps : nil,
            isolatedKVSlots: isolatedSlots
        )
        return StepJEPARolloutResult(trace: trace, isolatedScratchCleaned: scratchCaches.isEmpty)
    }

    private struct RolloutBackbone {
        let blocks: [Module]
        let embed: any UnaryLayer
        let norm: any UnaryLayer
        let kvHeads: [Int]?
    }

    private static func resolveBackbone(of model: Module) throws(BasaltError) -> RolloutBackbone {
        let backbone = LeJEPABackbone.headlessBackbone(of: model)
        let blocks = LeJEPABackbone.layers(of: backbone)
        guard !blocks.isEmpty,
              let embed = StepJEPAForward.childUnary(of: backbone, key: "embed_tokens"),
              let norm = StepJEPAForward.childUnary(of: backbone, key: "norm") else {
            throw .invalidRequestStructure(details: "stepjepa: rollout requires standard transformer layers")
        }
        return RolloutBackbone(
            blocks: blocks,
            embed: embed,
            norm: norm,
            kvHeads: (model as? KVCacheDimensionProvider)?.kvHeads
        )
    }

    private static func encodeLastToken(
        backbone: RolloutBackbone,
        promptIds: [Int32],
        components: StepJEPAComponents,
        caches: [any KVCache]
    ) -> MLXArray {
        var hidden = backbone.embed(MLXArray(promptIds, [1, promptIds.count]))
        hidden = hidden + components.roleVector(.encode, dtype: hidden.dtype).reshaped(1, 1, -1)
        for (idx, block) in backbone.blocks.enumerated() {
            let kvHint = backbone.kvHeads.flatMap { idx < $0.count ? $0[idx] : nil }
            hidden = StepJEPAForward.forwardBlock(
                block,
                hidden,
                mask: .causal,
                positionOffset: 0,
                ropeCache: caches[idx],
                kvHeadsHint: kvHint
            )
        }
        let z = backbone.norm(hidden)[0..., (promptIds.count - 1) ..< promptIds.count, 0...]
        eval(z)
        return z
    }

    private static func stepLatentLoop(
        model: Module,
        tokenizer: any MLXLMCommon.Tokenizer,
        initialLatent z: inout MLXArray,
        components: StepJEPAComponents,
        config: LatentReasoningConfig
    ) -> (haltProbs: [Float], decodedSteps: [String], haltedEarly: Bool) {
        var haltProbs: [Float] = []
        var decodedSteps: [String] = []
        var haltedEarly = false
        for _ in 0 ..< config.maxSteps {
            let pHaltArray = components.haltProbability(z)
            eval(pHaltArray)
            let pHalt = pHaltArray.item(Float.self)
            haltProbs.append(pHalt)
            if config.decodeSteps {
                let decRole = components.roleVector(.decode, dtype: z.dtype).reshaped(1, 1, -1)
                let logits = StepJEPAForward.projectLogits(model: model, hidden: z + decRole)
                let topToken = argMax(logits.squeezed(), axis: -1)
                eval(topToken)
                decodedSteps.append(tokenizer.decode(tokenIds: [topToken.item(Int.self)]))
            }
            if pHalt >= config.haltThreshold {
                haltedEarly = true
                break
            }
            z = components.predictNext(z, withRoleMask: true)
            eval(z)
        }
        return (haltProbs, decodedSteps, haltedEarly)
    }

    static func rolloutTraceIfEnabled(
        input: LMInput,
        options: LaunchOptions,
        context: ModelContext
    ) -> StepJEPARolloutTrace? {
        guard let lr = options.latentReasoning, lr.enabled else { return nil }
        do {
            return try executeRolloutIfEnabled(input: input, options: options, context: context, config: lr)
        } catch {
            BasaltLogger(module: "StepJEPA").warn("StepJEPA rollout failed: \(error.localizedDescription)")
            return nil
        }
    }

    static func executeRolloutIfEnabled(
        input: LMInput,
        options: LaunchOptions,
        context: ModelContext,
        config: LatentReasoningConfig
    ) throws(BasaltError) -> StepJEPARolloutTrace {
        let validated = try config.validated()
        let tokens = input.text.tokens
        guard tokens.dim(0) > 0, (tokens.ndim < 2 || tokens.dim(1) > 0) else {
            throw .invalidRequestStructure(details: "stepjepa: rollout requires non-empty input tokens")
        }
        guard let dim = resolveHiddenDim(model: context.model, tokens: tokens), dim > 0 else {
            throw .invalidRequestStructure(details: "stepjepa: unable to resolve backbone hidden dimension")
        }
        let comps: StepJEPAComponents
        if case .directory(let directory) = context.configuration.id,
           let loaded = try StepJEPAComponents.loadIfPresent(from: directory, hiddenDim: dim) {
            comps = loaded
        } else {
            comps = StepJEPAComponents(hiddenDim: dim)
            eval(comps)
        }
        return try runLatentRollout(
            model: context.model,
            tokenizer: context.tokenizer,
            promptTokens: options.promptTokens,
            components: comps,
            config: validated
        ).trace
    }

    private static func resolveHiddenDim(model: Module, tokens: MLXArray) -> Int? {
        let backbone = LeJEPABackbone.headlessBackbone(of: model)
        if let norm = StepJEPAForward.childModule(of: backbone, key: "norm"),
           let weight = norm.parameters().flattened().first(where: { $0.0 == "weight" })?.1 ?? norm.parameters().flattened().first?.1,
           weight.dim(-1) > 0 {
            return weight.dim(-1)
        }
        if let embed = StepJEPAForward.childModule(of: backbone, key: "embed_tokens") as? Embedding {
            return embed.weight.dim(-1)
        }
        let oneToken = tokens.ndim >= 2 ? tokens[0 ..< 1, 0 ..< 1] : tokens[0 ..< 1]
        return LeJEPABackbone.encode(model: model, inputIds: oneToken, isCausal: true).hiddenStates?.dim(-1)
    }
}

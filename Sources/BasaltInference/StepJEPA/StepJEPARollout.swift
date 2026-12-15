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
        let backbone = LeJEPABackbone.headlessBackbone(of: model)
        let blocks = LeJEPABackbone.layers(of: backbone)
        guard !blocks.isEmpty,
              let embed = StepJEPAForward.childUnary(of: backbone, key: "embed_tokens"),
              let norm = StepJEPAForward.childUnary(of: backbone, key: "norm") else {
            throw .invalidRequestStructure(details: "stepjepa: rollout requires standard transformer layers")
        }

        var scratchCaches: [any KVCache] = blocks.map { _ in KVCacheSimple() }
        let promptArr = MLXArray(ids, [1, ids.count])
        var hidden = embed(promptArr)
        let encRole = components.roleVector(.encode, dtype: hidden.dtype).reshaped(1, 1, -1)
        hidden = hidden + encRole
        for (idx, block) in blocks.enumerated() {
            hidden = StepJEPAForward.forwardBlock(block, hidden, mask: .causal, positionOffset: 0, ropeCache: scratchCaches[idx])
        }
        var z = norm(hidden)[0..., (ids.count - 1) ..< ids.count, 0...]
        eval(z)

        var haltProbs: [Float] = []
        var decodedSteps: [String] = []
        var haltedEarly = false

        for _ in 0 ..< validated.maxSteps {
            let pHaltArray = components.haltProbability(z)
            eval(pHaltArray)
            let pHalt = pHaltArray.item(Float.self)
            haltProbs.append(pHalt)
            if validated.decodeSteps {
                let decRole = components.roleVector(.decode, dtype: z.dtype).reshaped(1, 1, -1)
                let logits = StepJEPAForward.projectLogits(model: model, hidden: z + decRole)
                let topToken = argMax(logits.squeezed(), axis: -1)
                eval(topToken)
                let tokText = tokenizer.decode(tokenIds: [topToken.item(Int.self)])
                decodedSteps.append(tokText)
            }
            if pHalt >= validated.haltThreshold {
                haltedEarly = true
                break
            }
            z = components.predictNext(z, withRoleMask: true)
            eval(z)
        }

        let isolatedSlots = scratchCaches.reduce(0) { $0 + $1.offset }
        scratchCaches.removeAll()
        let trace = StepJEPARolloutTrace(
            stepsExecuted: haltProbs.count,
            haltedEarly: haltedEarly,
            haltProbabilities: haltProbs,
            decodedSteps: validated.decodeSteps ? decodedSteps : nil,
            isolatedKVSlots: isolatedSlots
        )
        return StepJEPARolloutResult(trace: trace, isolatedScratchCleaned: scratchCaches.isEmpty)
    }

    static func rolloutTraceIfEnabled(
        input: LMInput,
        options: LaunchOptions,
        context: ModelContext
    ) -> StepJEPARolloutTrace? {
        guard let lr = options.latentReasoning, lr.enabled else { return nil }
        let dim = (LeJEPABackbone.encode(model: context.model, inputIds: input.text.tokens[0 ..< 1], isCausal: true).hiddenStates?.dim(-1)) ?? 256
        let comps = StepJEPAComponents(hiddenDim: dim)
        eval(comps)
        return (try? runLatentRollout(
            model: context.model, tokenizer: context.tokenizer,
            promptTokens: options.promptTokens, components: comps, config: lr
        ))?.trace
    }
}

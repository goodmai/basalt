import MLX
import MLXLMCommon
import BasaltCore

extension GenerationLauncher {
    func sharedKVMTP(
        _ drafter: any MTPDrafterModel, request: MTPRequest, prompt: CachedPrompt, keepsCache: Bool
    ) throws -> MLXInferenceEngine.GenerationLaunch {
        let reused = prompt.reuse?.reusedTokens ?? 0
        let cache: PromptCache? = try keepsCache ? prompt.reuse?.cache ?? PromptCache(context.model.newCache(parameters: params)) : nil
        let launchParams = drafter.requiresPromptPrefill ? params : params.lastRowPrefill
        let head = try cache.map {
            try HybridPrefixSnapshot.prefillHead(input.text.tokens, into: $0, plan: prompt, model: context.model, prefill: launchParams.prefill)
        }
        try Task.checkCancellation()
        let iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: input.text.tokens[.ellipsis, (head?.start ?? reused)...]), mainModel: context.model,
            drafter: drafter, mainCache: cache?.layers, parameters: launchParams, blockSize: request.blockSize, components: components)
        let (stream, task, prefill, onyx) = handing(iterator, promptTokens: input.text.tokens.dim(-1) - reused)
        return MLXInferenceEngine.GenerationLaunch(
            stream: stream, task: task, cache: head?.kept, anchors: head?.anchors ?? [], reusedTokens: TokenCount(reused),
            prefillSeconds: prefill, onyxReasoning: onyx)
    }
}

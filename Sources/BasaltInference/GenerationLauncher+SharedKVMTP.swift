import Foundation
import MLX
import MLXLMCommon
import BasaltCore
import Synchronization

package struct ConfidenceMTPPathStats: Sendable, Equatable {
    package var iteratorInitCount: Int = 0
    package var chunkedPrefillRuns: Int = 0
    package var confidenceTrimRounds: Int = 0
    package var trimmedDraftTokens: Int = 0
}

package enum ConfidenceMTPPathCounters {
    private static let box = Mutex(ConfidenceMTPPathStats())

    package static func reset() {
        box.withLock { $0 = ConfidenceMTPPathStats() }
    }

    package static func snapshot() -> ConfidenceMTPPathStats {
        box.withLock { $0 }
    }

    static func recordInit() {
        box.withLock { $0.iteratorInitCount += 1 }
    }

    static func recordChunkedPrefill() {
        box.withLock { $0.chunkedPrefillRuns += 1 }
    }

    static func recordConfidenceTrim(trimmed: Int) {
        box.withLock {
            $0.confidenceTrimRounds += 1
            $0.trimmedDraftTokens += trimmed
        }
    }
}

struct MTPHandoffOptions {
    let blockSize: Int
    let promptTokens: Int
    let parameters: GenerateParameters
}

extension GenerationLauncher {
    func handOffMTP(
        input: LMInput,
        target: any LanguageModel,
        drafter: any MTPDrafterModel,
        mainCache: [any KVCache],
        drafterState: MTPDrafterState?,
        options: MTPHandoffOptions
    ) throws -> (AsyncStream<Generation>, Task<Void, Never>, TimeInterval, OnyxReasoningBox?) {
        let result: (AsyncStream<Generation>, Task<Void, Never>, TimeInterval, OnyxReasoningBox?)
        if mainCache.contains(where: { $0 is NemotronMambaCache }) {
            if !NemotronLightningModel.supportsSpeculativeRewind(in: mainCache) {
                NemotronLightningModel.disarmRewind(in: mainCache)
                let fallback = try TokenIterator(
                    input: input,
                    model: context.model,
                    cache: mainCache,
                    parameters: options.parameters.lastRowPrefill,
                    components: components
                )
                let liveCacheArrays = mainCache.flatMap { $0.innerState() }
                if !liveCacheArrays.isEmpty { eval(liveCacheArrays) }
                Stream.defaultStream.synchronize()
                return handing(fallback, promptTokens: options.promptTokens)
            }
            let iterator = try NemotronMTPSpeculativeIterator(
                input: input,
                mainModel: target,
                drafter: drafter,
                mainCache: mainCache,
                parameters: options.parameters,
                options: NemotronMTPOptions(
                    drafterState: drafterState,
                    blockSize: options.blockSize,
                    components: components
                )
            )
            let liveCacheArrays = mainCache.flatMap { $0.innerState() }
            if !liveCacheArrays.isEmpty { eval(liveCacheArrays) }
            Stream.defaultStream.synchronize()
            result = handing(iterator, promptTokens: options.promptTokens)
            return result
        }
        let handed = try handOffStandardMTP(
            input: input, target: target, drafter: drafter, mainCache: mainCache,
            drafterState: drafterState, options: options
        )
        for layer in mainCache {
            (layer as? Qwen4GDNCache)?.resetCheckpoints(savingCurrent: false)
        }
        let liveCacheArrays = mainCache.flatMap { $0.innerState() }
        if !liveCacheArrays.isEmpty { eval(liveCacheArrays) }
        Stream.defaultStream.synchronize()
        return handed
    }

    private func handOffStandardMTP(
        input: LMInput,
        target: any LanguageModel,
        drafter: any MTPDrafterModel,
        mainCache: [any KVCache],
        drafterState: MTPDrafterState?,
        options: MTPHandoffOptions
    ) throws -> (AsyncStream<Generation>, Task<Void, Never>, TimeInterval, OnyxReasoningBox?) {
        let scopedPrefill = drafter.requiresPromptPrefill ? PrefillParameters() : options.parameters.prefill
        let minConfidence = DFlashAuxTargetModel.extractAdapter(from: drafter)?.draftModel.draftMinConfidence ?? 0.0
        let useConfidenceIterator = !drafter.requiresSharedTargetKV && (drafter.requiresPromptPrefill || minConfidence > 0)
        if useConfidenceIterator {
            let confidenceOpts = ConfidenceMTPOptions(
                drafterState: drafterState,
                blockSize: options.blockSize,
                confidencePolicy: MTPDraftConfidencePolicy(minConfidence: minConfidence),
                components: components
            )
            let confidenceIterator: ConfidenceMTPSpeculativeIterator? = try Gemma4LastRowPrefillHead.withScopedHead(
                model: target, cacheCount: mainCache.count, prefill: scopedPrefill, probe: nil
            ) {
                do {
                    return try ConfidenceMTPSpeculativeIterator(
                        input: input, mainModel: target, drafter: drafter, mainCache: mainCache,
                        parameters: options.parameters, options: confidenceOpts
                    )
                } catch ConfidenceMTPError.nonStageableCache {
                    return nil
                }
            }
            if let confidenceIterator {
                return handing(confidenceIterator, promptTokens: options.promptTokens)
            }
        }
        let fallback = try Gemma4LastRowPrefillHead.withScopedHead(
            model: target, cacheCount: mainCache.count, prefill: scopedPrefill, probe: nil
        ) {
            try MTPSpeculativeTokenIterator(
                input: input, mainModel: target, drafter: drafter, mainCache: mainCache,
                drafterState: drafterState, parameters: options.parameters,
                blockSize: options.blockSize, components: components
            )
        }
        return handing(fallback, promptTokens: options.promptTokens)
    }

    func sharedKVMTP(
        _ drafter: any MTPDrafterModel, request: MTPRequest, prompt: CachedPrompt, keepsCache: Bool
    ) throws -> MLXInferenceEngine.GenerationLaunch {
        let reusable = usableReuse(prompt.reuse)
        let reused = reusable?.reusedTokens ?? 0
        var routed = prompt
        routed.reuse = reusable
        let cache: PromptCache? = try keepsCache ? reusable?.cache ?? PromptCache(freshSteeredLayers()) : nil
        let mainCache = try cache?.layers ?? freshSteeredLayers()
        if reused == 0 { applyEffortSteering(to: mainCache) }
        let launchParams = drafter.requiresPromptPrefill ? params : params.lastRowPrefill
        let head = try cache.map {
            try HybridPrefixSnapshot.prefillHead(input.text.tokens, into: $0, plan: routed, model: context.model, prefill: launchParams.prefill)
        }
        try Task.checkCancellation()
        let (stream, task, prefill, onyx) = try handOffMTP(
            input: LMInput(tokens: input.text.tokens[.ellipsis, (head?.start ?? reused)...]),
            target: context.model,
            drafter: drafter,
            mainCache: mainCache,
            drafterState: nil,
            options: MTPHandoffOptions(
                blockSize: request.blockSize,
                promptTokens: input.text.tokens.dim(-1) - reused,
                parameters: launchParams
            )
        )
        return MLXInferenceEngine.GenerationLaunch(
            stream: stream, task: task, cache: head?.kept, anchors: head?.anchors ?? [], reusedTokens: TokenCount(reused),
            prefillSeconds: prefill, onyxReasoning: onyx)
    }
}

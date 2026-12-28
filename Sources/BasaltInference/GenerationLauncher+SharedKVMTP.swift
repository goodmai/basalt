import Foundation
import MLX
import MLXLMCommon
import BasaltCore
import Synchronization

package struct ConfidenceMTPPathStats: Sendable, Equatable {
    package var iteratorInitCount: Int = 0
    package var chunkedPrefillRuns: Int = 0
    package var prefillChunkCount: Int = 0
    package var confidenceTrimRounds: Int = 0
    package var trimmedDraftTokens: Int = 0
    package var handoffEvents: [String] = []
    package var verification = DFlashVerificationHistogram()
}

package final class ConfidenceMTPRecorder: Sendable {
    private let box = Mutex(ConfidenceMTPPathStats())

    package init() {}

    package func snapshot() -> ConfidenceMTPPathStats {
        box.withLock { $0 }
    }

    func recordInit() {
        box.withLock { $0.iteratorInitCount += 1 }
    }

    func recordChunkedPrefill(chunks: Int) {
        box.withLock {
            $0.chunkedPrefillRuns += 1
            $0.prefillChunkCount += chunks
        }
    }

    func recordVerification(requested: Int, verified: Int, accepted: Int) {
        box.withLock { $0.verification.record(requested: requested, verified: verified, accepted: accepted) }
    }

    func recordConfidenceTrim(trimmed: Int) {
        box.withLock {
            if trimmed > 0 { $0.confidenceTrimRounds += 1 }
            $0.trimmedDraftTokens += trimmed
        }
    }

    package func recordHandoffEvent(_ event: String) {
        box.withLock { $0.handoffEvents.append(event) }
    }
}

package enum ConfidenceMTPPathCounters {
    @TaskLocal package static var recorder: ConfidenceMTPRecorder?
}

struct MTPRequest {
    var drafter: any MTPDrafterModel
    var blockSize: Int
    var prefix: MTPPrefix?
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
        return try handOffStandardMTP(
            input: input, target: target, drafter: drafter, mainCache: mainCache,
            drafterState: drafterState, options: options
        )
    }

    private func finalizeAndHandOffStandardMTP<I: TokenIteratorProtocol>(
        _ iterator: I,
        mainCache: [any KVCache],
        promptTokens: Int
    ) -> (AsyncStream<Generation>, Task<Void, Never>, TimeInterval, OnyxReasoningBox?) {
        for layer in mainCache {
            (layer as? Qwen4GDNCache)?.resetCheckpoints(savingCurrent: false)
        }
        ConfidenceMTPPathCounters.recorder?.recordHandoffEvent("reset")
        let liveCacheArrays = mainCache.flatMap { $0.innerState() }
        if !liveCacheArrays.isEmpty { eval(liveCacheArrays) }
        Stream.defaultStream.synchronize()
        ConfidenceMTPPathCounters.recorder?.recordHandoffEvent("sync")
        ConfidenceMTPPathCounters.recorder?.recordHandoffEvent("handoff")
        return handing(iterator, promptTokens: promptTokens)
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
                return finalizeAndHandOffStandardMTP(confidenceIterator, mainCache: mainCache, promptTokens: options.promptTokens)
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
        return finalizeAndHandOffStandardMTP(fallback, mainCache: mainCache, promptTokens: options.promptTokens)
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

import BasaltCore
import MLXLMCommon

struct Qwen4TailCheckpoint {
    let namespace: String
    let epoch: ModelEpoch
    let tokens: [Int]
    let cache: PromptCache
    let bytes: ByteCount

    func candidate(for prompt: [Int], namespace: String, epoch: ModelEpoch) -> PromptCache? {
        guard self.namespace == namespace, self.epoch == epoch, prompt.starts(with: tokens) else { return nil }
        let copy = PromptCache(cache.layers.map { $0.copy() })
        copy.tailStride = cache.tailStride
        return copy
    }
}

extension PromptCacheTree {
    var tailRoom: ByteCount {
        min(byteBudget.remaining(after: byteCount), (snapshotByteBudget ?? byteBudget).remaining(after: snapshotByteCount))
    }

    mutating func storeTail(_ cache: PromptCache, tokens: [Int], namespace: String, epoch: ModelEpoch) {
        let count = cache.tokenCount
        guard tailEvictFirst, cache.tailStride != nil, count > 0, count < tokens.count,
              storedPrefix(of: tokens, in: namespace) == tokens.count else { return }
        let bytes = cache.byteCount
        guard bytes > 0, bytes <= tailRoom + (qwenTail?.bytes ?? 0) else { return }
        qwenTail = Qwen4TailCheckpoint(namespace: namespace, epoch: epoch,
            tokens: Array(tokens.prefix(count)), cache: cache, bytes: bytes)
    }
}

extension CachedPrompt {
    mutating func resolveTail(prefill: PrefillParameters, enabled: @autoclosure () -> Bool) {
        guard tailCandidate != nil || tailBudget > 0 else { return }
        defer { tailCandidate = nil }
        guard enabled(), prefill.stepSize == nil, prefill.chunking == .balanced else {
            tailBudget = 0
            return
        }
        guard let candidate = tailCandidate, let stride = candidate.tailStride, stride > 0 else { return }
        let offset = candidate.tokenCount
        let first = min(cuts.min() ?? boundary, boundary)
        guard offset > 0, offset < first, offset.isMultiple(of: stride),
              first - 1 - offset <= stride, prefill.chunkLength(forChunking: first - 1) == stride,
              candidate.isSnapshot(of: offset) else { return }
        reuse = (candidate, offset)
    }
}

extension Qwen4MoeVLModel {
    func prepareTail(_ input: LMInput, cache: PromptCache, prefill: PrefillParameters,
                     budget: ByteCount, anchors: inout [PromptCache]) throws -> PrepareResult {
        let total = input.text.tokens.dim(-1) - 1
        let stride = prefill.chunkLength(forChunking: total) ?? 0
        var previous = 0
        return try prepareObserved(input, cache: cache.layers, prefill: prefill) { end in
            guard end - previous == stride else { return }
            previous = end
            guard PromptCacheTailPlanner.nearTailBoundary(totalTokens: total, doneTokens: end, chunkSize: stride) != nil,
                  cache.layers.allSatisfy({ $0 is Qwen4GDNCache || $0 is Qwen4QSACache }),
                  cache.isSnapshot(of: end), cache.byteCount <= budget else { return }
            let saved = cache.snapshot(at: end, state: nil)
            saved.tailStride = stride
            anchors.append(saved)
        }
    }
}

extension MLXInferenceEngine {
    func planTail(_ cached: inout CachedPrompt, namespace: String?, prompt: PromptInput,
                  plan: GenerationPlan, options: LaunchOptions) {
        guard configuration.promptCacheTail, !configuration.cacheMessageBoundary, let namespace,
              leases.count == 1, plan.findsAnchors, !plan.drafts, effectiveSearchAnchorLimit() > 0,
              prompt.media.end == 0, prompt.renderedCount == prompt.tokens.count,
              cached.reuse == nil, cached.blend == nil, cached.sharedAHit == nil, cached.sharedACapture == nil,
              options.supportsTailCheckpoint else { return }
        if cached.cuts.isEmpty {
            if observedSnapshotBytes > 0, observedSnapshotBytes <= promptCaches.tailRoom / 2 {
                cached.tailBudget = promptCaches.tailRoom / 2
            }
        } else if cached.cuts.count == 1 {
            cached.tailCandidate = promptCaches.qwenTail?.candidate(for: prompt.tokens, namespace: namespace, epoch: modelEpoch)
        }
    }
}

extension LaunchOptions {
    var supportsTailCheckpoint: Bool {
        keepsCache && loopRequest == nil && batch == nil && !lookup.requested && !mtp && ringShards == nil &&
            kvPrecision == nil && params.kvBits == nil && params.kvScheme == nil && params.maxKVSize == nil &&
            tools == nil && patchResiduals.isEmpty && servedAdapterWeights == nil && !prefillHeadAlias
    }
}

import Foundation
import MLX
import MLXLMCommon
import BasaltCore

struct AnchorSearch: Sendable {
    let prompt: [Int]
    let reused: Int
    let boundary: Int
    let limit: Int
    private(set) var found: [Int] = []

    var hasRoom: Bool { boundary - reused >= 2 * HybridPrefixSnapshot.minAnchorSpacing }
    var wantsMore: Bool { found.count < limit }

    mutating func admit(_ rendered: [Int]) -> Bool {
        let spacing = HybridPrefixSnapshot.minAnchorSpacing
        let offset = zip(prompt, rendered).prefix { $0 == $1 }.count
        guard offset - reused >= spacing else { return false }
        if boundary - offset >= spacing, found.allSatisfy({ abs($0 - offset) >= spacing }) {
            found.append(offset)
        }
        return true
    }

    mutating func admitSystemPrefix(_ rendered: [Int]) {
        guard wantsMore else { return }
        let spacing = HybridPrefixSnapshot.minSystemAnchorTokens
        let offset = zip(prompt, rendered).prefix { $0 == $1 }.count
        guard offset - reused >= spacing, boundary - offset >= 1,
              found.allSatisfy({ abs($0 - offset) >= spacing })
        else { return }
        found.append(offset)
    }
}

extension MLXInferenceEngine {
    func evaluateDrafterContinuity(
        namespace: String?,
        tokens: [Int],
        leasedCount: Int,
        boundary: Int
    ) -> (prefix: MTPPrefix?, decision: DrafterContinuityDecision) {
        guard let namespace, leasedCount > 0 else {
            return (nil, .rePrefillFromScratch(reason: "no reusable checkpoint"))
        }
        let prefixTokens = Array(tokens.prefix(leasedCount))
        let stored = mtpPrefixes.last { $0.namespace == namespace && $0.tokens == prefixTokens }?.prefix
        let residency: DrafterTailResidency = stored.map { $0.isDeviceResident ? .deviceResident : .hostResident } ?? .missing
        let kind: ContinuityCheckpointKind = leasedCount > boundary ? .terminalPostGeneration : .promptBoundary
        let boundaryPrefixTokens = Array(tokens.prefix(min(boundary, leasedCount)))
        let hasBoundaryPrefix = boundary > 0 && boundary < leasedCount
            && mtpPrefixes.contains { $0.namespace == namespace && $0.tokens == boundaryPrefixTokens && $0.prefix.isDeviceResident }
        let decision = DrafterPrefillContinuityGuard.evaluate(DrafterContinuityInput(
            checkpointKind: kind,
            tailResidency: residency,
            reusedTokens: leasedCount,
            appendedTokens: max(0, tokens.count - leasedCount),
            promptBoundaryTokens: hasBoundaryPrefix ? boundary : 0
        ))
        return (stored, decision)
    }

    func restoreIfNeeded(_ namespace: String?, drafts: Bool, tokens: [Int], container: ModelContainer, epoch: ModelEpoch) async throws {
        await noteRetokenizedPrefix(namespace, tokens: tokens, container: container, epoch: epoch)
        guard let namespace, !drafts || !modelFacts.mtpDrafterKeepsState else { return }
        try faults.check(.restoreFromDisk)
        await restoreFromDisk(namespace, prompt: tokens, container: container, epoch: epoch)
    }

    static let modelSwitchPersistDeadline = Duration.seconds(10)

    func readPromptCaches<R: Sendable>(_ read: @Sendable (PromptCacheTree) throws -> R) rethrows -> R {
        try read(promptCaches)
    }

    private static func hasRecurrentCacheLayer(_ cache: [any KVCache]) -> Bool {
        cache.contains { layer in
            layer is ArraysCache
                || layer is NemotronMambaCache
                || layer is GigaChat4LinearCache
                || layer is AliceAIKDACache
                || layer is Qwen4GDNCache
                || layer is RWKV7LayerCache
                || layer is XLSTMLayerCache
                || layer is FastWeightLayerCache
                || layer is HNetCache
                || layer is MirageEngramCache
        }
    }

    private static func isRecurrentModel(_ model: any LanguageModel) -> Bool {
        model is BailingHybridModel
            || model is Mamba3Model
            || model is GatedDeltaNet2Model
            || model is Raon1NanoModel
            || model is Raon1MiniModel
    }

    func cacheIsHybrid(_ container: ModelContainer, epoch: ModelEpoch) async -> Bool {
        if epoch == modelEpoch, let known = modelIsHybrid { return known }
        let kinds = (try? await container.perform { context -> (hybrid: Bool, recurrent: Bool, tailFamily: PrefillTailModelFamily?) in
            let cache = try context.model.newCache(parameters: nil)
            let recurrent = Self.hasRecurrentCacheLayer(cache) || Self.isRecurrentModel(context.model)
            let tailFamily = (context.model as? any PrefillTailObservable)?.tailModelFamily
            return (PromptCache(cache).isHybrid, recurrent, tailFamily)
        }) ?? (hybrid: false, recurrent: false, tailFamily: nil)
        record(.learned(epoch) { ($0.isHybrid, $0.hasRecurrentState, $0.tailFamily) = (kinds.hybrid, kinds.recurrent, kinds.tailFamily) })
        return kinds.hybrid
    }

    func snapshotBoundary(
        _ count: Int, container: ModelContainer, epoch: ModelEpoch, template: String?,
        policy: ReasoningPolicy = .modelDefault,
        _ makeInput: @Sendable (String) -> UserInput
    ) async -> Int {
        guard await cacheIsHybrid(container, epoch: epoch) else { return count - 1 }
        let suffixKey = template.map { "\($0)|\(policy)" }
        if let suffixKey, let suffix = templateSuffixes[suffixKey] {
            return count - suffix
        }
        let suffix = await HybridPrefixSnapshot.templateSuffixLength(container, makeInput)
        if let suffixKey, epoch == modelEpoch {
            if templateSuffixes.count >= 64 {
                templateSuffixes.removeAll()
            }
            templateSuffixes[suffixKey] = suffix
        }
        return count - suffix
    }

    func anchorOffsets(
        _ prompt: RenderedPrompt, _ search: AnchorSearch, container: ModelContainer, tools: [ToolSpec]?
    ) async -> [Int] {
        var search = search
        if search.hasRoom {
            for prefix in HybridPrefixSnapshot.anchorPrefixes(prompt.anchorTurns) where search.wantsMore {
                guard let rendered = try? await container.prepare(
                    input: UserInput(
                        chat: Self.chat(prefix, lastText: prefix.last?.text ?? "", images: prompt.images), tools: tools,
                        additionalContext: prompt.context))
                else { continue }
                guard search.admit(rendered.text.tokens.asArray(Int.self)) else { break }
            }
        }
        if search.found.isEmpty, search.wantsMore,
           let probe = HybridPrefixSnapshot.systemAnchorProbe(prompt.anchorTurns, hasTools: tools?.isEmpty == false),
           let rendered = try? await container.prepare(
               input: UserInput(
                   chat: Self.chat(probe, lastText: probe.last?.text ?? "", images: prompt.images), tools: tools,
                   additionalContext: prompt.context))
        {
            search.admitSystemPrefix(rendered.text.tokens.asArray(Int.self))
        }
        return search.found
    }
}

extension MLXInferenceEngine {
    func restoreFromDisk(_ namespace: String, prompt: [Int], container: ModelContainer, epoch: ModelEpoch) async {
        guard promptCacheDisk != nil, modelFingerprint != nil, !kvSharedRowApplies,
              promptCaches.storedPrefix(of: prompt, in: namespace) < prompt.count - 1,
              let layout = await cacheLayout(container, epoch: epoch),
              epoch == modelEpoch, let fingerprint = modelFingerprint,
              let hit = promptCacheDisk?.longestPrefix(
                fingerprint: fingerprint, namespace: namespace, of: Array(prompt.dropLast()),
                longerThan: promptCaches.storedPrefix(of: prompt, in: namespace), maxBytes: promptCaches.byteBudget)
        else { return }
        let started = ContinuousClock.now
        guard let disk = promptCacheDisk else { return }
        do {
            let cache = try await container.performEvaluating(nonSendable: ()) { _, _ in
                try disk.load(hit.entry, layout: layout)
            }
            guard epoch == modelEpoch else { return }
            promptCaches.store(namespace, tokens: Array(hit.entry.tokens.prefix(hit.usable)), cache: cache)
            let seconds = (ContinuousClock.now - started).inSeconds
            logger.info(String(
                format: "Restored %d of %d stored prompt tokens from disk: %.1f MB in %.3f s (%.2f GB/s)",
                hit.usable, hit.entry.tokens.count, Double(hit.entry.bytes) / 1e6, seconds,
                Double(hit.entry.bytes) / 1e9 / max(seconds, 1e-9)))
        } catch {
            let removed = promptCacheDisk?.discardIfBroken(hit.entry, after: error) == true
            logger.warn("Prompt-cache file \(hit.entry.name) could not be restored (\(removed ? "removed" : "kept, the error may be transient")): \(error)")
        }
    }

    public func persistPromptCache(within deadline: Duration) async {
        guard let writeRate = promptCacheDisk?.assumedWriteBytesPerSecond, let fingerprint = modelFingerprint else { return }
        let epoch = modelEpoch
        let currentContainer = container
        let description = modelDescription
        let started = ContinuousClock.now
        var written: Set<String> = []
        var skipped = 0
        for path in promptCaches.storedPathsByRecency() {
            guard epoch == modelEpoch, let disk = promptCacheDisk,
                  let lease = promptCaches.lease(path.namespace, for: path.tokens + [0], countsAccess: false) else { continue }
            let tokens = Array(path.tokens.prefix(lease.reusedTokens))
            guard !tokens.isEmpty else { continue }
            let alreadyOnDisk = disk.has(fingerprint: fingerprint, namespace: path.namespace, tokens: tokens)
            let expectedWrite = alreadyOnDisk ? 0 : Double(PromptCacheDiskStore.estimatedBytes(of: lease.cache, tokens: tokens.count))
                / writeRate
            guard ContinuousClock.now - started + .seconds(expectedWrite) <= deadline else {
                skipped += 1
                continue
            }
            let kept = written
            let stored: (PromptCacheDiskStore, String?)
            if let currentContainer {
                stored = await currentContainer.performEvaluating(nonSendable: (disk, lease.cache)) { _, pair in
                    var copy = pair.0
                    let name = copy.store(
                        fingerprint: fingerprint, model: description, namespace: path.namespace,
                        tokens: tokens, cache: pair.1, keeping: kept)
                    return (copy, name)
                }
            } else {
                var copy = disk
                let name = copy.store(
                    fingerprint: fingerprint, model: description, namespace: path.namespace,
                    tokens: tokens, cache: lease.cache, keeping: kept)
                stored = (copy, name)
            }
            if epoch == modelEpoch { promptCacheDisk = stored.0 }
            if let name = stored.1 { written.insert(name) }
        }
        logger.info("Persisted \(written.count) prompt-cache paths in \(String(format: "%.2f", (ContinuousClock.now - started).inSeconds)) s"
            + (skipped > 0 ? "; \(skipped) paths skipped that could not be written within the \(deadline) deadline" : ""))
    }
}

extension MLXInferenceEngine {
    func noteRetokenizedPrefix(_ namespace: String?, tokens: [Int], container: ModelContainer, epoch: ModelEpoch) async {
        guard let namespace, let found = promptCaches.storedContinuations(of: tokens, in: namespace) else { return }
        let candidates = found.branches
        let prompt = Array(tokens[found.matched...].prefix(PromptCacheTree.continuationWindow))
        let matched = await container.perform { context -> [Int]? in
            let promptText = context.tokenizer.decode(tokenIds: prompt, skipSpecialTokens: false)
            return candidates.first { stored in
                PromptCacheTree.sameText(
                    context.tokenizer.decode(tokenIds: stored, skipSpecialTokens: false),
                    promptText)
            }
        }
        guard let matched, epoch == modelEpoch else { return }
        promptCaches.recordRetokenizedMismatch(
            in: namespace, prefix: Array(tokens.prefix(found.matched)), orphanedTail: matched)
    }

    public func prefillTailRuntimeBinding(
        namespace: String,
        family: PrefillTailModelFamily? = nil,
        strideKind: PrefillTailStrideKind = .balanced
    ) -> PrefillTailEngineBinding {
        buildPrefillTailRuntimeBinding(namespace: namespace, family: family, strideKind: strideKind)
    }
}

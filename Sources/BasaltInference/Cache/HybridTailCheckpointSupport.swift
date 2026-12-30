import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

protocol PrefillTailObservable: LanguageModel {
    var tailModelFamily: PrefillTailModelFamily { get }
    var tailScheduleKind: PrefillTailStrideKind { get }
    var supportsTailCapture: Bool { get }
    var allowsStatefulTextTailCapture: Bool { get }
    func admitsTailLayer(_ layer: any KVCache) -> Bool
    func prepareObservedTail(
        _ input: LMInput,
        cache: [any KVCache],
        prefill: PrefillParameters,
        didChunk: (Int) -> Void
    ) throws -> PrepareResult
}

struct HybridTailLookup {
    let namespace: String
    let epoch: ModelEpoch
    let cacheFence: Int
    let family: PrefillTailModelFamily?
    let prefill: PrefillParameters
    let hasPacer: Bool

    init(
        namespace: String,
        epoch: ModelEpoch,
        cacheFence: Int = 0,
        family: PrefillTailModelFamily? = nil,
        prefill: PrefillParameters = PrefillParameters(),
        hasPacer: Bool = false
    ) {
        self.namespace = namespace
        self.epoch = epoch
        self.cacheFence = cacheFence
        self.family = family
        self.prefill = prefill
        self.hasPacer = hasPacer
    }
}

enum HybridTailCheckpointAdapter {
    static func scheduleOptions(
        prefill: PrefillParameters,
        hasPacer: Bool = false,
        strideKind: PrefillTailStrideKind = .balanced
    ) -> PrefillTailScheduleOptions {
        PrefillTailScheduleOptions(
            isBalanced: prefill.chunking == .balanced,
            hasExplicitStepSize: prefill.stepSize != nil,
            defaultStep: prefill.resolvedStepSize(),
            strideKind: strideKind,
            hasPacer: hasPacer
        )
    }

    static func matchesSchedule(
        offset: Int,
        stride: Int?,
        first: Int,
        prefill: PrefillParameters,
        hasPacer: Bool = false,
        schedule: PrefillTailStrideKind = .balanced
    ) -> Bool {
        guard let stride, stride > 0 else { return false }
        let options = scheduleOptions(prefill: prefill, hasPacer: hasPacer, strideKind: schedule)
        return PrefillTailScheduleCore.canReuseWithoutCopy(
            checkpointOffset: offset,
            checkpointStride: stride,
            forkIndex: first,
            schedule: options
        )
    }

    static func shouldStore(
        _ slot: PrefillTailSlotMetadata,
        in tree: PromptCacheTree,
        allowStore: Bool = true
    ) -> Bool {
        var reducer = PrefillTailSlotReducer()
        return reducer.install(slot, budget: tree.prefillTailBudget(), allowStore: allowStore)
    }

    static func coldStartBudget(
        tree: PromptCacheTree,
        observedSnapshotBytes: ByteCount
    ) -> ByteCount {
        let byteRoom = tree.byteBudget.remaining(after: tree.byteCount + tree.sharedA.byteCount)
        let snapshotRoom = (tree.snapshotByteBudget ?? tree.byteBudget).remaining(after: tree.snapshotByteCount)
        guard byteRoom > ByteCount(1), snapshotRoom > ByteCount(1), observedSnapshotBytes >= .zero else {
            return .zero
        }
        let reducer = PrefillTailSlotReducer()
        let allowedBytes = reducer.shouldCaptureOnColdStart(
            availableRoom: Int(clamping: byteRoom.rawValue),
            observedSnapshotBytes: Int(clamping: observedSnapshotBytes.rawValue)
        )
        let allowedSnapshots = reducer.shouldCaptureOnColdStart(
            availableRoom: Int(clamping: snapshotRoom.rawValue),
            observedSnapshotBytes: Int(clamping: observedSnapshotBytes.rawValue)
        )
        guard allowedBytes > 0, allowedSnapshots > 0 else { return .zero }
        return ByteCount(Int64(allowedBytes))
    }

    static func admitsLayer(_ layer: any KVCache, family: PrefillTailModelFamily) -> Bool {
        switch family {
        case .qwen4Hybrid:
            layer is Qwen4GDNCache || layer is Qwen4QSACache || layer is MambaCache
        case .arraysCacheGDN:
            layer is ArraysCache || type(of: layer) == RotatingKVCache.self || layer.holdsWholeContext
        case .ssmLinearHybrid:
            admitsSSMLinearLayer(layer)
        case .swaHybrid:
            admitsSWALayer(layer)
        case .pureRecurrent:
            admitsPureRecurrentLayer(layer)
        }
    }

    private static func admitsSSMLinearLayer(_ layer: any KVCache) -> Bool {
        layer is ArraysCache
            || layer is NemotronMambaCache
            || layer is GigaChat4LinearCache
            || layer is AliceAIKDACache
            || layer.isIndexedSnapshotLayer
            || type(of: layer) == RotatingKVCache.self
            || layer.holdsWholeContext
    }

    private static func admitsSWALayer(_ layer: any KVCache) -> Bool {
        type(of: layer) == RotatingKVCache.self
            || layer is MuseGlimmerSWACache
            || layer.isHYV4FlashCache
            || layer.holdsWholeContext
    }

    private static func admitsPureRecurrentLayer(_ layer: any KVCache) -> Bool {
        layer is ArraysCache || layer is RWKV7LayerCache || layer is XLSTMLayerCache
    }

    static func layersReadyForTailCapture(
        _ layers: [any KVCache],
        at end: Int,
        admits: (any KVCache) -> Bool
    ) -> Bool {
        guard end > 0, !layers.isEmpty else { return false }
        var hasSnapshotOnly = false
        for layer in layers {
            guard admits(layer) else { return false }
            if layer.isSnapshotOnly {
                hasSnapshotOnly = true
                let allowsUnsetOffset = layer is ArraysCache || layer is NemotronMambaCache
                guard layer.offset == end || (allowsUnsetOffset && layer.offset == 0) else { return false }
                guard !layer.innerState().isEmpty else { return false }
            } else {
                guard layer.holdsWholeContext, layer.offset == end else { return false }
            }
        }
        return hasSnapshotOnly
    }

    static func estimatedTailBytes(_ layers: [any KVCache], upTo end: Int) -> ByteCount {
        var total = PromptCacheTree.slicedBytes(layers, range: 0 ..< end)
        for layer in layers where layer.isSnapshotOnly {
            total += ByteCount(layer.innerState().reduce(0) { $0 + $1.nbytes })
        }
        return total
    }
}

extension HybridTailCheckpointAdapter {
    static func captureDetachedTailSnapshot(
        from cache: PromptCache,
        at end: Int,
        budget: ByteCount,
        state: LMOutput.State? = nil
    ) -> PromptCache? {
        guard end > 0, budget > .zero, estimatedTailBytes(cache.layers, upTo: end) <= budget else {
            return nil
        }
        var copied: [any KVCache] = []
        copied.reserveCapacity(cache.layers.count)
        for layer in cache.layers {
            guard let clone = cloneLayer(layer, at: end) else { return nil }
            copied.append(clone)
        }
        eval(copied.flatMap { $0.innerState() })
        let saved = PromptCache(copied)
        saved.state = state
        guard saved.isSnapshot(of: end), saved.tokenCount == end,
              saved.byteCount > .zero, saved.byteCount <= budget
        else { return nil }
        return saved
    }

    private static func cloneLayer(_ layer: any KVCache, at end: Int) -> (any KVCache)? {
        if layer.isSnapshotOnly {
            return cloneSnapshotLayer(layer, at: end)
        }
        return cloneWholeContextLayer(layer, at: end)
    }

    private static func cloneSnapshotLayer(_ layer: any KVCache, at end: Int) -> (any KVCache)? {
        let clone = layer.copy()
        clone.finalize()
        if let rotating = clone as? RotatingKVCache {
            compactRotatingSnapshot(rotating)
        }
        syncSnapshotOffset(clone, to: end)
        return clone.offset == end ? clone : nil
    }

    private static func compactRotatingSnapshot(_ rotating: RotatingKVCache) {
        guard let maxSize = rotating.maxSize, maxSize > 0 else { return }
        var meta = rotating.metaState
        guard meta.count >= 7, meta[6] == "false", let keep = Int(meta[0]), keep >= 0, keep < maxSize else { return }
        let tensors = rotating.state
        guard tensors.count == 2 else { return }
        let length = tensors[0].dim(2)
        guard length > maxSize, Int(meta[4]) == length else { return }
        let trim = length - maxSize
        rotating.state = tensors.map { tensor in
            guard keep > 0 else { return contiguous(tensor[.ellipsis, trim..., 0...]) }
            return contiguous(concatenated([tensor[.ellipsis, ..<keep, 0...], tensor[.ellipsis, (keep + trim)..., 0...]], axis: 2))
        }
        meta[4] = String(maxSize)
        rotating.metaState = meta
    }

    private static func syncSnapshotOffset(_ clone: any KVCache, to end: Int) {
        if let arrays = clone as? ArraysCache { arrays.offset = end; return }
        if let mamba = clone as? NemotronMambaCache { mamba.offset = end; return }
        if let linear = clone as? GigaChat4LinearCache { linear.offset = end; return }
        if let kda = clone as? AliceAIKDACache { kda.offset = end; return }
        if let gdn = clone as? Qwen4GDNCache { gdn.offset = end; return }
        if let qsa = clone as? Qwen4QSACache { qsa.offset = end; return }
        if let photon = clone as? PHOTONLevelCache { photon.offset = end }
    }

    private static func cloneWholeContextLayer(_ layer: any KVCache, at end: Int) -> (any KVCache)? {
        let state = layer.state
        guard !state.isEmpty, state.allSatisfy({ $0.ndim >= 3 && $0.dim(2) >= end }) else { return nil }
        let sliced = state.map { contiguous($0[.ellipsis, ..<end, 0...]) }
        if type(of: layer) == KVCacheSimple.self {
            let clone = KVCacheSimple()
            clone.state = sliced
            return clone.offset == end ? clone : nil
        }
        if let row = layer as? KEqVRowKVCache {
            let clone = row.emptied()
            clone.state = sliced
            return clone.offset == end ? clone : nil
        }
        return nil
    }

    struct ObservedTailChunk {
        let end: Int
        let state: LMOutput.State?
    }

    static func prepareObservedText(
        model: any LanguageModel,
        input: LMInput,
        cache: [any KVCache],
        prefill: PrefillParameters,
        didChunk: (Int) -> Void
    ) throws -> PrepareResult {
        var state: LMOutput.State? = nil
        return try prepareObservedText(
            model: model,
            input: input,
            cache: cache,
            state: &state,
            prefill: prefill
        ) { chunk in
            if chunk.state == nil { didChunk(chunk.end) }
        }
    }

    static func prepareObservedText(
        model: any LanguageModel,
        input: LMInput,
        cache: [any KVCache],
        state: inout LMOutput.State?,
        prefill: PrefillParameters,
        didChunk: (ObservedTailChunk) -> Void
    ) throws -> PrepareResult {
        let stepSize = prefill.resolvedStepSize()
        let y = input.text
        let singleRow = y.tokens.ndim <= 1 || (y.tokens.ndim == 2 && y.tokens.dim(0) == 1)
        let flatTokens = y.tokens.ndim == 2 && singleRow ? y.tokens[0] : y.tokens
        let flatMask = y.mask.map { $0.ndim >= 2 && singleRow ? $0[0] : $0 }
        let total = flatTokens.ndim == 0 ? 0 : flatTokens.dim(-1)
        guard total > stepSize else {
            return .tokens(LMInput.Text(tokens: flatTokens, mask: flatMask))
        }
        var activeState = state
        let reserved = prefill.chunking == .remainder ? stepSize : 1
        let activeCache = cache.isEmpty ? nil : cache
        let processed = try withPreparedCache(
            cache, lengths: observedSequenceLengths(for: y, singleRow: singleRow, flatMask: flatMask)
        ) {
            try prefill.forEachChunk(total: total, reserving: reserved) { range in
                let chunk = Qwen4Model.slicedTextInput(
                    tokens: flatTokens, mask: flatMask, singleRow: singleRow, range: range
                ).batchedForForward
                activeState = model(chunk, cache: activeCache, state: activeState).state ?? activeState
                asyncEval(cache)
                didChunk(ObservedTailChunk(end: range.upperBound, state: activeState))
            }
        }
        state = activeState
        if processed > 0 { eval(cache) }
        return .tokens(
            Qwen4Model.slicedTextSuffix(tokens: flatTokens, mask: flatMask, singleRow: singleRow, from: processed)
        )
    }
}

extension PrefillTailObservable {
    var tailScheduleKind: PrefillTailStrideKind { .balanced }
    var supportsTailCapture: Bool { true }
    var allowsStatefulTextTailCapture: Bool { false }

    func admitsTailLayer(_ layer: any KVCache) -> Bool {
        HybridTailCheckpointAdapter.admitsLayer(layer, family: tailModelFamily)
    }

    func prepareObservedTail(
        _ input: LMInput,
        cache: [any KVCache],
        prefill: PrefillParameters,
        didChunk: (Int) -> Void
    ) throws -> PrepareResult {
        try HybridTailCheckpointAdapter.prepareObservedText(
            model: self, input: input, cache: cache, prefill: prefill, didChunk: didChunk
        )
    }

    func prepareTail(
        _ input: LMInput,
        cache: PromptCache,
        prefill: PrefillParameters,
        budget: ByteCount,
        anchors: inout [PromptCache]
    ) throws -> PrepareResult {
        var state: LMOutput.State? = nil
        return try prepareTail(
            input, cache: cache, state: &state, prefill: prefill, budget: budget, anchors: &anchors
        )
    }

    func prepareTail(
        _ input: LMInput,
        cache: PromptCache,
        state: inout LMOutput.State?,
        prefill: PrefillParameters,
        budget: ByteCount,
        anchors: inout [PromptCache]
    ) throws -> PrepareResult {
        let promptLength = input.text.tokens.ndim > 0 ? input.text.tokens.dim(-1) : 0
        let minWindow = cache.layers.compactMap(\.maxSize).min()
        let schedule = HybridTailCheckpointAdapter.scheduleOptions(
            prefill: prefill, hasPacer: false, strideKind: tailScheduleKind
        )
        guard supportsTailCapture,
              input.image == nil, input.video == nil, input.audio == nil,
              budget > .zero,
              promptLength >= tailModelFamily.minimumPromptLength(slidingWindow: minWindow),
              let target = PrefillTailScheduleCore.captureBoundary(
                  promptLength: promptLength, hasExistingCut: false, schedule: schedule
              )
        else {
            return try prepare(input, cache: cache.layers, state: state, prefill: prefill)
        }
        var previous = 0
        func recordAnchor(_ chunk: HybridTailCheckpointAdapter.ObservedTailChunk) {
            guard chunk.end - previous == target.stride else { return }
            previous = chunk.end
            guard chunk.end == target.offset,
                  HybridTailCheckpointAdapter.layersReadyForTailCapture(
                      cache.layers, at: chunk.end, admits: self.admitsTailLayer
                  ),
                  let saved = HybridTailCheckpointAdapter.captureDetachedTailSnapshot(
                      from: cache, at: chunk.end, budget: budget, state: chunk.state
                  )
            else { return }
            saved.tailStride = target.stride
            saved.tailSchedule = self.tailScheduleKind
            anchors.append(saved)
        }
        if allowsStatefulTextTailCapture {
            return try HybridTailCheckpointAdapter.prepareObservedText(
                model: self,
                input: input,
                cache: cache.layers,
                state: &state,
                prefill: prefill,
                didChunk: recordAnchor
            )
        }
        return try prepareObservedTail(input, cache: cache.layers, prefill: prefill) { end in
            recordAnchor(HybridTailCheckpointAdapter.ObservedTailChunk(end: end, state: nil))
        }
    }
}

extension Qwen4Model: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .qwen4Hybrid }

    func prepareObservedTail(
        _ input: LMInput,
        cache: [any KVCache],
        prefill: PrefillParameters,
        didChunk: (Int) -> Void
    ) throws -> PrepareResult {
        try Qwen4Model.withPrefillGDNMode(cache) {
            try HybridTailCheckpointAdapter.prepareObservedText(
                model: self, input: input, cache: cache, prefill: prefill, didChunk: didChunk
            )
        }
    }
}

extension NemotronLightningModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }

    func prepareObservedTail(
        _ input: LMInput,
        cache: [any KVCache],
        prefill: PrefillParameters,
        didChunk: (Int) -> Void
    ) throws -> PrepareResult {
        let armed = Self.hasArmedMamba(in: cache)
        let singleSequence = (input.text.tokens.ndim < 2 || input.text.tokens.dim(0) == 1)
            && input.text.mask == nil
        let pruneHead = !training
            && singleSequence
            && prefill.lastRowLogitsOnly
            && currentBasaltForwardProbe == nil
            && !armed
        guard pruneHead else {
            return try HybridTailCheckpointAdapter.prepareObservedText(
                model: self, input: input, cache: cache, prefill: prefill
            ) { end in
                if !armed { didChunk(end) }
            }
        }
        backing.recorder.keepLastRowOnly = true
        defer { backing.recorder.keepLastRowOnly = false }
        return try HybridTailCheckpointAdapter.prepareObservedText(
            model: self, input: input, cache: cache, prefill: prefill, didChunk: didChunk
        )
    }
}

extension GatedDeltaNet2Model: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .arraysCacheGDN }
}

extension Qwen35TextModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .arraysCacheGDN }
}

extension MLXLLM::Qwen35Model: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .arraysCacheGDN }
}

extension MLXVLM::Qwen35: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .arraysCacheGDN }
    var allowsStatefulTextTailCapture: Bool { true }
}

extension Qwen3NextModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .arraysCacheGDN }
}

extension NemotronHModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }
}

extension BailingHybridModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }
}

extension GigaChat4Model: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }
}

extension AliceAIModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }
}

extension LFM2Model: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }
}

extension LFM2MoEModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }
}

extension LFM3Model: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }
}

extension Gemma4TextModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .swaHybrid }
}

extension MLXLLM::Gemma4Model: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .swaHybrid }
}

extension MLXVLM::Gemma4: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .swaHybrid }
}

extension MLXVLM::Gemma4Unified: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .swaHybrid }
}

extension Gemma3TextModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .swaHybrid }
}

extension MuseGlimmerTextModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .swaHybrid }
}

extension MuseGlimmerVLM: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .swaHybrid }
}

extension RWKV7Model: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .pureRecurrent }
}

extension Mamba3Model: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .pureRecurrent }
}

extension XLSTMModel: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .pureRecurrent }
}

extension HeadroomPolicy {
    var budgetAudit: RelaxedBudgetAuditCore {
        RelaxedBudgetAuditCore(
            effectiveDirective: effectiveDirective,
            workingSetBytes: workingSet.rawValue,
            activeMemoryBytes: activeMemory.rawValue,
            effectivePromptBudgetBytes: promptCacheByteBudget.rawValue,
            fullPromptBudgetBytes: fullPromptCacheBudget.rawValue,
            wiresWorkingSet: wiresWorkingSet
        )
    }
}

extension PromptCacheBudget {
    static func audit(_ policy: HeadroomPolicy) -> RelaxedBudgetAuditCore {
        policy.budgetAudit
    }
}

extension MLXInferenceEngine {
    public var budgetAudit: RelaxedBudgetAuditCore {
        let sampled = currentWorkingSetAndActive()
        let policy = headroomPolicy(
            workingSet: sampled.workingSet,
            activeMemory: sampled.activeMemory,
            promptCacheBytes: promptCaches.byteCount
        )
        let directive = max(appliedMemoryDirective, policy.effectiveDirective)
        let observedCap = min(promptCaches.byteBudget.rawValue, policy.promptCacheByteBudget.rawValue)
        return RelaxedBudgetAuditCore(
            effectiveDirective: directive,
            workingSetBytes: sampled.workingSet.rawValue,
            activeMemoryBytes: sampled.activeMemory.rawValue,
            effectivePromptBudgetBytes: observedCap,
            fullPromptBudgetBytes: promptCacheFullBudget.rawValue,
            wiresWorkingSet: configuration.wiresWorkingSet
        )
    }
}

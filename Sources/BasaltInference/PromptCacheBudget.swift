import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

extension ByteCount {
    func remaining(after reservation: ByteCount) -> ByteCount {
        let amount = max(.zero, reservation)
        return self > amount ? self - amount : .zero
    }
}

extension LaunchOptions {
    func canReserveRepeatedPrefix(observed: ByteCount, available: ByteCount, availableSnapshots: ByteCount) -> Bool {
        keepsCache && loopRequest == nil && observed > 0 && observed <= min(available, availableSnapshots) / 2
    }
}

enum HybridRecurrentCacheEligibility {
    static func preservesTemplateBoundary(_ model: any LanguageModel) -> Bool {
        let exp = model as? Qwen4ExpModel
        guard let text = exp?.model ?? (model as? Qwen4MoeVLModel)?.model.languageModel else { return false }
        let type = text.configuration.base.modelType
        let moe = type == Qwen4ExpModel.moeModelType || type == Qwen4ExpModel.moeTextModelType
        return text.modules().contains { layer in
            if layer is MACaQQuantizedLinear || layer is MACaQSwitchLinear || layer is MACaQStreamedSwitchLinear {
                return exp != nil
            }
            guard moe, layer is QuantizedLinear || layer is QuantizedSwitchLinear,
                  let linear = layer as? any Quantized else { return false }
            return linear.mode == .affine && linear.bits == 4 && linear.groupSize == 64
        }
    }

    static func isEligibleRecurrentLayer(_ layer: any KVCache) -> Bool {
        layer is ArraysCache
            || layer is Qwen4GDNCache
            || layer is NemotronMambaCache
            || layer is GigaChat4LinearCache
            || layer is AliceAIKDACache
            || layer is RWKV7LayerCache
            || layer is XLSTMLayerCache
            || layer is FastWeightLayerCache
    }

    static func containsEligibleRecurrentLayer(_ layers: [any KVCache]) -> Bool {
        layers.contains(where: isEligibleRecurrentLayer)
    }
}

enum PromptCacheBudget {
    static func initial(
        workingSet: ByteCount, activeMemory: ByteCount, expertReserve: ByteCount,
        configuration: EngineConfiguration
    ) -> (prompt: ByteCount, kv: ByteCount) {
        let available = workingSet.remaining(after: expertReserve)
        let free = available.remaining(after: activeMemory)
        let gpu = ByteCount(configuration.gpuCacheLimit ?? 0)
        let prompt = configuration.promptCacheBytes.map { ByteCount(max(0, $0)) }
            ?? automatic(
                workingSet: available, weights: activeMemory, gpuCacheLimit: gpu, wiresWorkingSet: configuration.wiresWorkingSet)
        let reserved = configuration.wiresWorkingSet || free < HeadroomPolicy.tightMargin ? gpu : .zero
        return (prompt, free.remaining(after: prompt).remaining(after: reserved))
    }

    static func automatic(workingSet: ByteCount, weights: ByteCount) -> ByteCount {
        workingSet.remaining(after: weights) / 2
    }

    static func automatic(
        workingSet: ByteCount,
        weights: ByteCount,
        gpuCacheLimit: ByteCount,
        wiresWorkingSet: Bool
    ) -> ByteCount {
        let free = workingSet.remaining(after: weights)
        guard wiresWorkingSet || free < HeadroomPolicy.tightMargin else {
            return free / 2
        }
        return free.remaining(after: gpuCacheLimit).remaining(after: HeadroomPolicy.decodeScratchReserve) / 2
    }

    static func gpuWorkingSet() -> ByteCount {
        ByteCount(GPU.maxRecommendedWorkingSetBytes() ?? Int(ProcessInfo.processInfo.physicalMemory) / 4 * 3)
    }

    static func anchorLimit(configured: Int, directive: MemoryDirective, headroom: ByteCount) -> Int {
        let base = max(0, configured)
        guard base > 0 else { return 0 }
        if directive == .critical { return 0 }
        if directive >= .tight || headroom < HeadroomPolicy.tightMargin { return min(base, 1) }
        return base
    }

    static func snapshotByteBudget(
        promptCacheBudget: ByteCount,
        singleSnapshotBytes: ByteCount,
        constrained: Bool
    ) -> ByteCount? {
        guard constrained, promptCacheBudget > 0 else { return nil }
        return min(promptCacheBudget, max(singleSnapshotBytes, promptCacheBudget / 2))
    }

    static let prefillCacheLimitFloor = 512 << 20
    static let prefillCacheFloorMinHeadroom = ByteCount(1 << 30)

    static func withPrefillCacheFloor<T>(_ body: () throws -> T) rethrows -> T {
        let previous = Memory.cacheLimit
        let headroom = gpuWorkingSet().remaining(after: ByteCount(Memory.activeMemory))
        let raised = previous > 0 && previous < prefillCacheLimitFloor && headroom >= prefillCacheFloorMinHeadroom
        if raised { Memory.cacheLimit = prefillCacheLimitFloor }
        defer {
            if raised {
                Memory.cacheLimit = previous
                if Memory.cacheMemory > previous { Memory.clearCache() }
            }
        }
        return try body()
    }
}

struct HeadroomPolicy: Sendable, Equatable {
    static let tightMargin = ByteCount(3 << 29)
    static let criticalMargin = ByteCount(512 << 20)
    static let decodeScratchReserve = ByteCount(512 << 20)
    static let restoreHysteresis = ByteCount(256 << 20)

    let workingSet: ByteCount
    let activeMemory: ByteCount
    let promptCacheBytes: ByteCount
    let fullPromptCacheBudget: ByteCount
    let configuredGPUCacheLimit: Int?
    let configuredHybridAnchors: Int
    let wiresWorkingSet: Bool
    let coordinatorDirective: MemoryDirective
    let currentDirective: MemoryDirective
    let observedSnapshotBytes: ByteCount
    var moESlabShieldBytes: ByteCount = .zero

    var headroom: ByteCount {
        workingSet.remaining(after: activeMemory)
    }

    var effectiveDirective: MemoryDirective {
        max(coordinatorDirective, headroomDirective)
    }

    private var headroomDirective: MemoryDirective {
        if headroom < Self.criticalMargin {
            return .critical
        }
        if currentDirective == .critical && headroom < Self.criticalMargin + Self.restoreHysteresis {
            return .critical
        }
        if headroom < Self.tightMargin {
            return .tight
        }
        if currentDirective >= .tight && headroom < Self.tightMargin + Self.restoreHysteresis {
            return .tight
        }
        return .relaxed
    }

    var cacheLimitBytes: Int? {
        configuredGPUCacheLimit.map { effectiveDirective.scaledCacheBytes($0) }
    }

    var promptCacheByteBudget: ByteCount {
        let scaled = ByteCount(effectiveDirective.scaledCacheBytes(fullPromptCacheBudget.rawValue, prompt: true))
        guard effectiveDirective < .critical else { return 0 }
        let uncachedActive = activeMemory.remaining(after: promptCacheBytes)
        let cacheReserve = ByteCount(cacheLimitBytes ?? 0)
        let shield = MoESlabAntiEvictionShield(protectedSlabBytes: moESlabShieldBytes)
        let available = workingSet.remaining(after: uncachedActive)
        let safeRoom = available.remaining(after: cacheReserve).remaining(after: Self.decodeScratchReserve)
        let criticalCeiling = available.remaining(after: Self.criticalMargin)
        let requested: ByteCount
        if effectiveDirective == .tight, fullPromptCacheBudget > 0, observedSnapshotBytes > 0 {
            let shieldAllowed = shield.clampPromptCacheBudget(
                workingSet: workingSet,
                uncachedActive: uncachedActive,
                requestedPromptBudget: observedSnapshotBytes,
                cacheReserve: cacheReserve,
                scratchReserve: Self.decodeScratchReserve
            )
            let snapshotCeiling = min(shieldAllowed, min(safeRoom, criticalCeiling))
            requested = snapshotCeiling >= observedSnapshotBytes ? max(scaled, observedSnapshotBytes) : scaled
        } else {
            requested = scaled
        }
        let shielded = shield.clampPromptCacheBudget(
            workingSet: workingSet,
            uncachedActive: uncachedActive,
            requestedPromptBudget: requested,
            cacheReserve: cacheReserve,
            scratchReserve: Self.decodeScratchReserve
        )
        guard wiresWorkingSet || headroom < Self.tightMargin else { return shielded }
        return min(shielded, safeRoom)
    }

    var effectiveHybridAnchors: Int {
        PromptCacheBudget.anchorLimit(
            configured: configuredHybridAnchors,
            directive: effectiveDirective,
            headroom: headroom)
    }

    var snapshotByteBudget: ByteCount? {
        PromptCacheBudget.snapshotByteBudget(
            promptCacheBudget: promptCacheByteBudget,
            singleSnapshotBytes: observedSnapshotBytes,
            constrained: wiresWorkingSet || effectiveDirective >= .tight || headroom < Self.tightMargin)
    }

    struct LimitsTarget: Equatable {
        let directive: MemoryDirective
        let promptCacheBudget: ByteCount
        let anchorLimit: Int
        let snapshotByteBudget: ByteCount?
        let cacheLimitBytes: Int?

        var promptCacheMiB: Int64 { promptCacheBudget.rawValue >> 20 }

        func shouldLogChange(from current: Self, evicted: Int) -> Bool {
            directive != current.directive || promptCacheMiB != current.promptCacheMiB || evicted > 0
        }
    }

    var target: LimitsTarget {
        LimitsTarget(
            directive: effectiveDirective,
            promptCacheBudget: promptCacheByteBudget,
            anchorLimit: max(1, effectiveHybridAnchors),
            snapshotByteBudget: snapshotByteBudget,
            cacheLimitBytes: cacheLimitBytes)
    }
}

extension MLXInferenceEngine {
    func setHeadroomProbe(_ probe: (@Sendable () -> (workingSet: ByteCount, activeMemory: ByteCount))?) {
        headroomProbe = probe
    }

    func currentWorkingSetAndActive() -> (workingSet: ByteCount, activeMemory: ByteCount) {
        if let headroomProbe { return headroomProbe() }
        let workingSet = wiredLimitBytes.map(ByteCount.init) ?? PromptCacheBudget.gpuWorkingSet()
        return (workingSet, ByteCount(Memory.activeMemory))
    }

    func headroomPolicy(workingSet: ByteCount, activeMemory: ByteCount, promptCacheBytes: ByteCount) -> HeadroomPolicy {
        HeadroomPolicy(
            workingSet: workingSet,
            activeMemory: activeMemory,
            promptCacheBytes: promptCacheBytes,
            fullPromptCacheBudget: promptCacheFullBudget,
            configuredGPUCacheLimit: configuration.gpuCacheLimit,
            configuredHybridAnchors: configuration.hybridAnchors,
            wiresWorkingSet: configuration.wiresWorkingSet,
            coordinatorDirective: coordinatorDirective,
            currentDirective: appliedMemoryDirective,
            observedSnapshotBytes: observedSnapshotBytes,
            moESlabShieldBytes: state.attached?.facts.moESlabShieldBytes ?? .zero)
    }

    func effectiveSearchAnchorLimit() -> Int {
        let (workingSet, activeMemory) = currentWorkingSetAndActive()
        let policy = headroomPolicy(workingSet: workingSet, activeMemory: activeMemory, promptCacheBytes: promptCaches.byteCount)
        let anchors = policy.effectiveHybridAnchors
        if observedSnapshotBytes > 0, let snapBudget = promptCaches.snapshotByteBudget, snapBudget / 2 < observedSnapshotBytes {
            return 0
        }
        return anchors
    }

    @discardableResult
    func reconcileMemoryLimits(workingSet: ByteCount? = nil, activeMemory: ByteCount? = nil) -> MemoryDirective {
        let sampled = currentWorkingSetAndActive()
        let policy = headroomPolicy(
            workingSet: workingSet ?? sampled.workingSet,
            activeMemory: activeMemory ?? sampled.activeMemory,
            promptCacheBytes: promptCaches.byteCount)
        let target = policy.target
        let current = HeadroomPolicy.LimitsTarget(
            directive: appliedMemoryDirective,
            promptCacheBudget: promptCaches.byteBudget,
            anchorLimit: promptCaches.anchorLimit,
            snapshotByteBudget: promptCaches.snapshotByteBudget,
            cacheLimitBytes: target.directive >= .tight ? appliedCacheLimit : target.cacheLimitBytes)
        guard target != current else { return appliedMemoryDirective }
        let previous = appliedMemoryDirective
        let loweredCacheLimit = applyCacheLimitIfNeeded(target.cacheLimitBytes, directive: target.directive, previous: previous)
        let evicted = rebudgetPromptCaches(target)
        if (target.directive > previous && target.directive.clearsCache) || (target.directive >= .tight && (evicted > 0 || loweredCacheLimit)) {
            Memory.clearCache()
        }
        if target.shouldLogChange(from: current, evicted: evicted) {
            logger.info("Memory directive \(previous) → \(target.directive): prompt cache \(target.promptCacheMiB) MB, \(evicted) nodes evicted (headroom \(policy.headroom.rawValue >> 20) MB)")
        }
        appliedMemoryDirective = target.directive
        return target.directive
    }

    private func applyCacheLimitIfNeeded(_ cacheLimit: Int?, directive: MemoryDirective, previous: MemoryDirective) -> Bool {
        guard let cacheLimit, directive != previous || directive >= .tight else { return false }
        let lowered = appliedCacheLimit.map { cacheLimit < $0 } ?? true
        Memory.cacheLimit = cacheLimit
        appliedCacheLimit = cacheLimit
        return lowered
    }

    private func rebudgetPromptCaches(_ target: HeadroomPolicy.LimitsTarget) -> Int {
        let evictedBefore = promptCaches.evictions
        promptCaches.rebudget(target.promptCacheBudget, anchorLimit: target.anchorLimit, snapshotByteBudget: target.snapshotByteBudget)
        return promptCaches.evictions - evictedBefore
    }
}

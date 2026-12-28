import Foundation

public enum PrefillTailModelFamily: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case qwen4Hybrid = "qwen4_hybrid"
    case arraysCacheGDN = "arrays_cache_gdn"
    case swaHybrid = "swa_hybrid"
    case ssmLinearHybrid = "ssm_linear_hybrid"
    case pureRecurrent = "pure_recurrent"

    public var requiresStrictBalancedStride: Bool {
        switch self {
        case .qwen4Hybrid, .arraysCacheGDN, .ssmLinearHybrid, .pureRecurrent:
            true
        case .swaHybrid:
            false
        }
    }

    public func minimumPromptLength(slidingWindow: Int? = nil) -> Int {
        switch self {
        case .qwen4Hybrid, .arraysCacheGDN, .ssmLinearHybrid, .pureRecurrent:
            return 2
        case .swaHybrid:
            guard let slidingWindow, slidingWindow > 0 else { return 2 }
            return slidingWindow < Int.max ? slidingWindow + 1 : Int.max
        }
    }
}

public struct PrefillTailScheduleOptions: Sendable, Codable, Equatable {
    public var isBalanced: Bool
    public var hasExplicitStepSize: Bool
    public var defaultStep: Int

    public init(
        isBalanced: Bool = true,
        hasExplicitStepSize: Bool = false,
        defaultStep: Int = PrefillTailScheduleCore.defaultStep
    ) {
        self.isBalanced = isBalanced
        self.hasExplicitStepSize = hasExplicitStepSize
        self.defaultStep = defaultStep
    }
}

public enum PrefillTailScheduleCore {
    public static let defaultStep = 512

    public static func balancedChunkLength(
        total: Int,
        defaultStep: Int = PrefillTailScheduleCore.defaultStep
    ) -> Int {
        let step = max(1, defaultStep)
        guard total > step else { return max(total, 1) }
        let chunkCount = (total - 1) / step + 1
        return (total - 1) / chunkCount + 1
    }

    public static func captureBoundary(
        promptLength: Int,
        defaultStep: Int = PrefillTailScheduleCore.defaultStep,
        hasExistingCut: Bool,
        isBalanced: Bool,
        hasExplicitStepSize: Bool
    ) -> (offset: Int, stride: Int)? {
        guard !hasExistingCut, isBalanced, !hasExplicitStepSize, defaultStep > 0, promptLength > 2 else {
            return nil
        }
        let chunkable = promptLength - 1
        guard chunkable > defaultStep else { return nil }
        let stride = balancedChunkLength(total: chunkable, defaultStep: defaultStep)
        let offset = ((chunkable - 1) / stride) * stride
        guard offset > 0, offset < chunkable else { return nil }
        return (offset: offset, stride: stride)
    }

    public static func canReuseWithoutCopy(
        checkpointOffset: Int,
        checkpointStride: Int,
        forkIndex: Int,
        isBalanced: Bool,
        hasExplicitStepSize: Bool,
        defaultStep: Int = PrefillTailScheduleCore.defaultStep
    ) -> Bool {
        guard isBalanced, !hasExplicitStepSize, defaultStep > 0 else { return false }
        guard checkpointStride > 0, checkpointOffset > 0, checkpointOffset < forkIndex else { return false }
        guard checkpointOffset.isMultiple(of: checkpointStride) else { return false }
        let chunkable = forkIndex - 1
        guard chunkable - checkpointOffset <= checkpointStride else { return false }
        return balancedChunkLength(total: chunkable, defaultStep: defaultStep) == checkpointStride
    }
}

public struct PrefillTailSlotIdentity: Sendable, Codable, Equatable, Hashable {
    public var namespace: String
    public var epoch: Int
    public var cacheFence: Int
    public var family: PrefillTailModelFamily

    public init(
        namespace: String,
        epoch: Int,
        cacheFence: Int = 0,
        family: PrefillTailModelFamily
    ) {
        self.namespace = namespace
        self.epoch = epoch
        self.cacheFence = cacheFence
        self.family = family
    }
}

public struct PrefillTailSlotMetadata: Sendable, Codable, Equatable {
    public var identity: PrefillTailSlotIdentity
    public var tokens: [Int]
    public var offset: Int
    public var stride: Int
    public var bytes: Int
    public var snapshotBytes: Int

    public var namespace: String { identity.namespace }
    public var epoch: Int { identity.epoch }
    public var cacheFence: Int { identity.cacheFence }
    public var family: PrefillTailModelFamily { identity.family }
    public var byteCount: ByteCount { ByteCount(Int64(bytes)) }

    public init(
        identity: PrefillTailSlotIdentity,
        tokens: [Int],
        offset: Int,
        stride: Int,
        bytes: Int,
        snapshotBytes: Int? = nil
    ) {
        let clampedBytes = max(0, bytes)
        let clampedSnapshot = snapshotBytes.map { min(max(0, $0), clampedBytes) } ?? clampedBytes
        self.identity = identity
        self.tokens = tokens
        self.offset = offset
        self.stride = stride
        self.bytes = clampedBytes
        self.snapshotBytes = clampedSnapshot
    }
}

public struct PrefillTailBudget: Sendable, Codable, Equatable {
    public var byteBudget: Int
    public var ordinaryBytes: Int
    public var sharedABytes: Int
    public var snapshotBudget: Int?
    public var snapshotBytes: Int

    public init(
        byteBudget: Int,
        ordinaryBytes: Int = 0,
        sharedABytes: Int = 0,
        snapshotBudget: Int? = nil,
        snapshotBytes: Int = 0
    ) {
        self.byteBudget = byteBudget
        self.ordinaryBytes = ordinaryBytes
        self.sharedABytes = sharedABytes
        self.snapshotBudget = snapshotBudget
        self.snapshotBytes = snapshotBytes
    }

    public static func fromByteCounts(
        byteBudget: ByteCount,
        ordinaryBytes: ByteCount = .zero,
        sharedABytes: ByteCount = .zero,
        snapshotBudget: ByteCount? = nil,
        snapshotBytes: ByteCount = .zero
    ) -> Self {
        Self(
            byteBudget: Int(clamping: byteBudget.rawValue),
            ordinaryBytes: Int(clamping: ordinaryBytes.rawValue),
            sharedABytes: Int(clamping: sharedABytes.rawValue),
            snapshotBudget: snapshotBudget.map { Int(clamping: $0.rawValue) },
            snapshotBytes: Int(clamping: snapshotBytes.rawValue)
        )
    }
}

public struct PrefillTailExecutionContext: Sendable, Codable, Equatable {
    public var epoch: Int
    public var cacheFence: Int
    public var modelModified: Bool
    public var allowStore: Bool

    public init(
        epoch: Int,
        cacheFence: Int = 0,
        modelModified: Bool = false,
        allowStore: Bool = true
    ) {
        self.epoch = epoch
        self.cacheFence = cacheFence
        self.modelModified = modelModified
        self.allowStore = allowStore
    }

    public init(
        epoch: Int,
        cacheFence: Int = 0,
        modelModified: Bool = false,
        storePolicy: PromptCacheStorePolicy
    ) {
        self.epoch = epoch
        self.cacheFence = cacheFence
        self.modelModified = modelModified
        self.allowStore = storePolicy.allowsBoundaryStore
    }
}

public struct PrefillTailLookupRequest: Sendable, Codable, Equatable {
    public var namespace: String
    public var promptTokens: [Int]
    public var forkIndex: Int?
    public var context: PrefillTailExecutionContext
    public var schedule: PrefillTailScheduleOptions

    public init(
        namespace: String,
        promptTokens: [Int],
        forkIndex: Int? = nil,
        context: PrefillTailExecutionContext,
        schedule: PrefillTailScheduleOptions = .init()
    ) {
        self.namespace = namespace
        self.promptTokens = promptTokens
        self.forkIndex = forkIndex
        self.context = context
        self.schedule = schedule
    }
}

public struct PrefillTailSlotReducer: Sendable, Codable, Equatable {
    public private(set) var slot: PrefillTailSlotMetadata?
    public private(set) var hits: Int
    public private(set) var misses: Int
    public private(set) var evictions: Int

    public init(
        slot: PrefillTailSlotMetadata? = nil,
        hits: Int = 0,
        misses: Int = 0,
        evictions: Int = 0
    ) {
        self.slot = slot
        self.hits = max(0, hits)
        self.misses = max(0, misses)
        self.evictions = max(0, evictions)
    }

    public var tailBytes: Int {
        slot?.bytes ?? 0
    }

    public var tailSnapshotBytes: Int {
        slot?.snapshotBytes ?? 0
    }

    public func availableTailRoom(
        budget: PrefillTailBudget,
        replacingExisting: Bool = true
    ) -> Int {
        guard budget.byteBudget > 0 else { return 0 }
        let snapshotCap = budget.snapshotBudget ?? budget.byteBudget
        guard snapshotCap > 0 else { return 0 }
        let keptTailBytes = replacingExisting ? 0 : tailBytes
        let keptTailSnapshot = replacingExisting ? 0 : tailSnapshotBytes
        let usedTotal = Self.saturatingSum(
            max(0, budget.ordinaryBytes),
            max(0, budget.sharedABytes),
            keptTailBytes
        )
        let usedSnapshots = Self.saturatingAdd(
            max(0, budget.snapshotBytes),
            keptTailSnapshot
        )
        let totalRoom = max(0, budget.byteBudget - usedTotal)
        let snapshotRoom = max(0, snapshotCap - usedSnapshots)
        return min(totalRoom, snapshotRoom)
    }

    public func availableTailRoom(
        byteBudget: Int,
        ordinaryBytes: Int,
        sharedABytes: Int,
        snapshotBudget: Int?,
        snapshotBytes: Int,
        replacingExisting: Bool
    ) -> Int {
        availableTailRoom(
            budget: PrefillTailBudget(
                byteBudget: byteBudget,
                ordinaryBytes: ordinaryBytes,
                sharedABytes: sharedABytes,
                snapshotBudget: snapshotBudget,
                snapshotBytes: snapshotBytes
            ),
            replacingExisting: replacingExisting
        )
    }

    public func shouldEvictTailBeforeSharedA(
        budget: PrefillTailBudget,
        incomingBytes: Int,
        incomingSnapshotBytes: Int = 0
    ) -> Bool {
        guard let existing = slot else { return false }
        guard budget.byteBudget > 0 else { return true }
        let snapshotCap = budget.snapshotBudget ?? budget.byteBudget
        guard snapshotCap > 0 else { return true }
        let projectedTotal = Self.saturatingSum(
            max(0, budget.ordinaryBytes),
            max(0, budget.sharedABytes),
            existing.bytes,
            max(0, incomingBytes)
        )
        if projectedTotal > budget.byteBudget { return true }
        let projectedSnapshots = Self.saturatingSum(
            max(0, budget.snapshotBytes),
            existing.snapshotBytes,
            max(0, incomingSnapshotBytes)
        )
        return projectedSnapshots > snapshotCap
    }

    public func shouldCaptureOnColdStart(
        availableRoom: Int,
        observedSnapshotBytes: Int
    ) -> Int {
        guard availableRoom > 1, observedSnapshotBytes >= 0 else { return 0 }
        let budget = availableRoom / 2
        guard observedSnapshotBytes == 0 || observedSnapshotBytes <= budget else { return 0 }
        return budget
    }

    public func shouldPreserveUnderHeadroom(
        newTokensIfMiss: Int,
        longContextThreshold: Int = MemoryDirective.longContextTokens,
        isTightHeadroom: Bool
    ) -> Bool {
        guard isTightHeadroom else { return true }
        return newTokensIfMiss < max(1, longContextThreshold)
    }
}

extension PrefillTailSlotReducer {
    @discardableResult
    public mutating func install(
        _ candidate: PrefillTailSlotMetadata,
        budget: PrefillTailBudget,
        allowStore: Bool = true,
        maxBytes: Int? = nil
    ) -> Bool {
        guard allowStore,
              candidate.bytes > 0,
              candidate.offset > 0,
              candidate.stride > 0,
              candidate.offset <= candidate.tokens.count,
              candidate.offset.isMultiple(of: candidate.stride)
        else {
            return false
        }
        let room = availableTailRoom(budget: budget, replacingExisting: true)
        let cap = maxBytes.map { min(room, max(0, $0)) } ?? room
        guard candidate.bytes <= cap else { return false }
        slot = candidate
        return true
    }

    public func lookupCandidate(
        _ request: PrefillTailLookupRequest
    ) -> PrefillTailSlotMetadata? {
        guard request.context.allowStore,
              !request.context.modelModified,
              let existing = slot,
              existing.epoch == request.context.epoch,
              existing.cacheFence == request.context.cacheFence,
              existing.namespace == request.namespace
        else {
            return nil
        }
        let effectiveForkIndex = request.forkIndex ?? request.promptTokens.count
        guard effectiveForkIndex <= request.promptTokens.count,
              existing.offset <= existing.tokens.count,
              PrefillTailScheduleCore.canReuseWithoutCopy(
                  checkpointOffset: existing.offset,
                  checkpointStride: existing.stride,
                  forkIndex: effectiveForkIndex,
                  isBalanced: request.schedule.isBalanced,
                  hasExplicitStepSize: request.schedule.hasExplicitStepSize,
                  defaultStep: request.schedule.defaultStep
              )
        else {
            return nil
        }
        guard request.promptTokens.prefix(existing.offset)
            .elementsEqual(existing.tokens.prefix(existing.offset))
        else {
            return nil
        }
        return existing
    }

    public mutating func clear() {
        slot = nil
    }

    @discardableResult
    public mutating func evictSlot() -> Int {
        guard let existing = slot else { return 0 }
        slot = nil
        evictions += 1
        return existing.bytes
    }

    @discardableResult
    public mutating func evictTailBeforeSharedAIfNeeded(
        budget: PrefillTailBudget,
        incomingBytes: Int,
        incomingSnapshotBytes: Int = 0
    ) -> Int {
        guard shouldEvictTailBeforeSharedA(
            budget: budget,
            incomingBytes: incomingBytes,
            incomingSnapshotBytes: incomingSnapshotBytes
        ) else {
            return 0
        }
        return evictSlot()
    }

    @discardableResult
    public mutating func applyHeadroomPolicy(
        newTokensIfMiss: Int,
        longContextThreshold: Int = MemoryDirective.longContextTokens,
        isTightHeadroom: Bool
    ) -> Int {
        guard !shouldPreserveUnderHeadroom(
            newTokensIfMiss: newTokensIfMiss,
            longContextThreshold: longContextThreshold,
            isTightHeadroom: isTightHeadroom
        ) else {
            return 0
        }
        return evictSlot()
    }

    @discardableResult
    public mutating func evictNamespace(_ namespace: String) -> Int {
        guard let existing = slot, existing.namespace == namespace else { return 0 }
        return evictSlot()
    }

    @discardableResult
    public mutating func evictPrefix(_ prefix: [Int], in namespace: String) -> Int {
        guard !prefix.isEmpty,
              let existing = slot,
              existing.namespace == namespace
        else {
            return 0
        }
        let checkpointPrefix = existing.tokens.prefix(existing.offset)
        guard !checkpointPrefix.isEmpty,
              checkpointPrefix.starts(with: prefix) || prefix.starts(with: checkpointPrefix)
        else {
            return 0
        }
        return evictSlot()
    }
}

extension PrefillTailSlotReducer {
    public mutating func recordOrdinaryMiss() {
        misses += 1
    }

    public mutating func recordTailHit(convertingOrdinaryMiss: Bool = true) {
        hits += 1
        if convertingOrdinaryMiss, misses > 0 {
            misses -= 1
        }
    }

    public func reconciledNamespaceBytes(
        ordinaryByNamespace: [String: Int]
    ) -> [String: Int] {
        var reconciled = ordinaryByNamespace
        guard let existing = slot, existing.bytes > 0 else { return reconciled }
        let base = max(0, reconciled[existing.namespace] ?? 0)
        reconciled[existing.namespace] = Self.saturatingAdd(base, existing.bytes)
        return reconciled
    }

    public func reconciledTotalBytes(
        ordinaryBytes: Int,
        sharedABytes: Int = 0
    ) -> Int {
        Self.saturatingSum(max(0, ordinaryBytes), max(0, sharedABytes), tailBytes)
    }
}

private extension PrefillTailSlotReducer {
    static func saturatingAdd(_ lhs: Int, _ rhs: Int) -> Int {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? Int.max : sum
    }

    static func saturatingSum(_ a: Int, _ b: Int, _ c: Int) -> Int {
        saturatingAdd(saturatingAdd(a, b), c)
    }

    static func saturatingSum(_ a: Int, _ b: Int, _ c: Int, _ d: Int) -> Int {
        saturatingAdd(saturatingSum(a, b, c), d)
    }
}

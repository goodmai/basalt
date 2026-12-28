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

public enum PrefillTailStrideKind: String, Sendable, Codable, Hashable {
    case balanced
    case fixedStep
}

public struct PrefillTailScheduleOptions: Sendable, Codable, Equatable {
    public var strideKind: PrefillTailStrideKind
    public var hasPacer: Bool
    public var isBalanced: Bool
    public var hasExplicitStepSize: Bool
    public var defaultStep: Int

    public init(
        isBalanced: Bool = true,
        hasExplicitStepSize: Bool = false,
        defaultStep: Int = PrefillTailScheduleCore.defaultStep,
        strideKind: PrefillTailStrideKind = .balanced,
        hasPacer: Bool = false
    ) {
        self.strideKind = strideKind
        self.hasPacer = hasPacer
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
        let options = PrefillTailScheduleOptions(
            isBalanced: isBalanced, hasExplicitStepSize: hasExplicitStepSize, defaultStep: defaultStep
        )
        return captureBoundary(promptLength: promptLength, hasExistingCut: hasExistingCut, schedule: options)
    }

    private static func stride(for total: Int, schedule: PrefillTailScheduleOptions) -> Int? {
        guard schedule.isBalanced, !schedule.hasExplicitStepSize, !schedule.hasPacer,
              schedule.defaultStep > 0 else { return nil }
        switch schedule.strideKind {
        case .balanced:
            return balancedChunkLength(total: total, defaultStep: schedule.defaultStep)
        case .fixedStep:
            return total >= schedule.defaultStep ? schedule.defaultStep : nil
        }
    }

    public static func captureBoundary(
        promptLength: Int, hasExistingCut: Bool, schedule: PrefillTailScheduleOptions
    ) -> (offset: Int, stride: Int)? {
        guard !hasExistingCut, promptLength > 2 else { return nil }
        let chunkable = promptLength - 1
        guard chunkable > schedule.defaultStep,
              let stride = stride(for: chunkable, schedule: schedule) else { return nil }
        let offset = ((chunkable - 1) / stride) * stride
        guard offset > 0, chunkable - offset > 1 else { return nil }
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
        let options = PrefillTailScheduleOptions(
            isBalanced: isBalanced, hasExplicitStepSize: hasExplicitStepSize, defaultStep: defaultStep
        )
        return canReuseWithoutCopy(
            checkpointOffset: checkpointOffset, checkpointStride: checkpointStride,
            forkIndex: forkIndex, schedule: options
        )
    }

    public static func canReuseWithoutCopy(
        checkpointOffset: Int, checkpointStride: Int, forkIndex: Int, schedule: PrefillTailScheduleOptions
    ) -> Bool {
        guard forkIndex > schedule.defaultStep, checkpointStride > 0,
              checkpointOffset > 0, checkpointOffset < forkIndex else { return false }
        guard checkpointOffset.isMultiple(of: checkpointStride) else { return false }
        let chunkable = forkIndex - 1
        guard chunkable - checkpointOffset <= checkpointStride else { return false }
        return stride(for: chunkable, schedule: schedule) == checkpointStride
    }
}

public struct PrefillTailSlotIdentity: Sendable, Codable, Equatable, Hashable {
    public var namespace: String
    public var epoch: Int
    public var cacheFence: Int
    public var family: PrefillTailModelFamily
    public var strideKind: PrefillTailStrideKind

    public init(
        namespace: String,
        epoch: Int,
        cacheFence: Int = 0,
        family: PrefillTailModelFamily,
        strideKind: PrefillTailStrideKind = .balanced
    ) {
        self.namespace = namespace
        self.epoch = epoch
        self.cacheFence = cacheFence
        self.family = family
        self.strideKind = strideKind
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
        self.identity = identity
        self.tokens = tokens
        self.offset = offset
        self.stride = stride
        self.bytes = bytes
        self.snapshotBytes = snapshotBytes ?? bytes
    }

    fileprivate var isValid: Bool {
        bytes > 0 && snapshotBytes >= 0 && snapshotBytes <= bytes &&
            stride > 0 && offset > 0 && offset == tokens.count && offset.isMultiple(of: stride)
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

    fileprivate var remaining: (bytes: Int, snapshots: Int)? {
        let cap = snapshotBudget ?? byteBudget
        guard byteBudget > 0, cap > 0, ordinaryBytes >= 0, ordinaryBytes <= byteBudget,
              sharedABytes >= 0, sharedABytes <= byteBudget - ordinaryBytes,
              snapshotBytes >= 0, snapshotBytes <= cap else { return nil }
        return (byteBudget - ordinaryBytes - sharedABytes, cap - snapshotBytes)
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
    public var family: PrefillTailModelFamily
    public var modelModified: Bool
    public var allowStore: Bool

    public init(
        epoch: Int,
        cacheFence: Int = 0,
        family: PrefillTailModelFamily,
        modelModified: Bool = false,
        allowStore: Bool = true
    ) {
        self.epoch = epoch
        self.cacheFence = cacheFence
        self.family = family
        self.modelModified = modelModified
        self.allowStore = allowStore
    }

    public init(
        epoch: Int,
        cacheFence: Int = 0,
        family: PrefillTailModelFamily,
        modelModified: Bool = false,
        storePolicy: PromptCacheStorePolicy
    ) {
        self.epoch = epoch
        self.cacheFence = cacheFence
        self.family = family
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
        self.slot = slot?.isValid == true ? slot : nil
        self.hits = max(0, hits)
        self.misses = max(0, misses)
        self.evictions = max(0, evictions)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let decoded = try c.decodeIfPresent(PrefillTailSlotMetadata.self, forKey: .slot)
        guard decoded?.isValid != false else {
            throw DecodingError.dataCorruptedError(forKey: .slot, in: c, debugDescription: "Invalid tail checkpoint")
        }
        let hits = try c.decode(Int.self, forKey: .hits)
        let misses = try c.decode(Int.self, forKey: .misses)
        let evictions = try c.decode(Int.self, forKey: .evictions)
        self.init(slot: decoded, hits: hits, misses: misses, evictions: evictions)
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
        guard let room = budget.remaining else { return 0 }
        let bytes = room.bytes - (replacingExisting ? 0 : tailBytes)
        let snapshots = room.snapshots - (replacingExisting ? 0 : tailSnapshotBytes)
        return max(0, min(bytes, snapshots))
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
        guard let room = budget.remaining, incomingBytes >= 0, incomingSnapshotBytes >= 0 else { return true }
        return incomingBytes > room.bytes - existing.bytes ||
            incomingSnapshotBytes > room.snapshots - existing.snapshotBytes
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
        guard allowStore, candidate.isValid, let room = budget.remaining,
              candidate.bytes <= min(room.bytes, maxBytes ?? room.bytes),
              candidate.snapshotBytes <= room.snapshots else { return false }
        slot = candidate
        return true
    }

    public func lookupCandidate(
        _ request: PrefillTailLookupRequest
    ) -> PrefillTailSlotMetadata? {
        guard request.context.allowStore,
              !request.context.modelModified,
              let existing = slot,
              existing.identity.strideKind == request.schedule.strideKind,
              existing.family == request.context.family,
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
                  schedule: request.schedule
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
        evictions = Self.saturatingAdd(evictions, 1)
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
    public mutating func recordResolvedAccess(tailHit: Bool) {
        if tailHit {
            hits = Self.saturatingAdd(hits, 1)
        } else {
            misses = Self.saturatingAdd(misses, 1)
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
}

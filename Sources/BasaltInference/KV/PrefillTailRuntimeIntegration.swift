import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

public struct PrefillTailRuntimeConfig: Sendable, Codable, Equatable {
    public var enabled: Bool
    public var budget: PrefillTailBudget
    public var schedule: PrefillTailScheduleOptions
    public var maxSlotBytes: Int?

    public init(
        enabled: Bool = true,
        budget: PrefillTailBudget = PrefillTailBudget(byteBudget: 64 * 1024 * 1024),
        schedule: PrefillTailScheduleOptions = PrefillTailScheduleOptions(),
        maxSlotBytes: Int? = nil
    ) {
        self.enabled = enabled
        self.budget = budget
        self.schedule = schedule
        self.maxSlotBytes = maxSlotBytes
    }

    public func resolvedSchedule(for identity: PrefillTailSlotIdentity) -> PrefillTailScheduleOptions {
        var resolved = schedule
        resolved.strideKind = identity.strideKind
        return resolved
    }
}

public struct PrefillTailEngineBinding: Sendable, Equatable {
    public let enabled: Bool
    public let identity: PrefillTailSlotIdentity
    public let budget: PrefillTailBudget
    public let modelModified: Bool

    public init(
        enabled: Bool,
        identity: PrefillTailSlotIdentity,
        budget: PrefillTailBudget,
        modelModified: Bool = false
    ) {
        self.enabled = enabled
        self.identity = identity
        self.budget = budget
        self.modelModified = modelModified
    }
}

public enum PrefillTailCaptureOutcome: Sendable, Equatable {
    case captured(PrefillTailCheckpointReceipt)
    case disabled
    case declined(PrefillTailBridgeError)
}

public final class PrefillTailRuntimeCoordinator {
    private let bridge: PrefillTailCheckpointBridge
    public private(set) var configuration: PrefillTailRuntimeConfig

    public init(
        configuration: PrefillTailRuntimeConfig = PrefillTailRuntimeConfig(),
        bridge: PrefillTailCheckpointBridge = PrefillTailCheckpointBridge()
    ) {
        self.configuration = configuration
        self.bridge = bridge
    }

    public var isEnabled: Bool { configuration.enabled }
    public var currentGenerationID: UInt64? { bridge.currentGenerationID }
    public var activeMetadata: PrefillTailSlotMetadata? { bridge.activeMetadata }
    public var activeEpoch: Int? { bridge.activeMetadata?.epoch }
    public var activeCacheFence: Int? { bridge.activeMetadata?.cacheFence }
    public var residentBytes: Int { bridge.telemetry.tailBytes }

    public func planBoundary(
        promptLength: Int,
        family: PrefillTailModelFamily,
        strideKind: PrefillTailStrideKind = .balanced,
        slidingWindow: Int? = nil,
        hasExistingCut: Bool = false
    ) -> PrefillTailBoundary? {
        guard configuration.enabled else { return nil }
        var schedule = configuration.schedule
        schedule.strideKind = strideKind
        return PrefillTailCheckpointBridge.planCaptureBoundary(
            promptLength: promptLength,
            hasExistingCut: hasExistingCut,
            schedule: schedule,
            family: family,
            slidingWindow: slidingWindow
        )
    }

    public func prepareRestore(
        identity: PrefillTailSlotIdentity,
        promptTokens: [Int],
        templateCache: [any KVCache],
        storePolicy: PromptCacheStorePolicy = .store,
        modelModified: Bool = false
    ) throws(PrefillTailBridgeError) -> PrefillTailRestoreResult? {
        guard configuration.enabled else { return nil }
        let context = PrefillTailExecutionContext(
            epoch: identity.epoch,
            cacheFence: identity.cacheFence,
            family: identity.family,
            modelModified: modelModified,
            storePolicy: storePolicy
        )
        let request = PrefillTailLookupRequest(
            namespace: identity.namespace,
            promptTokens: promptTokens,
            context: context,
            schedule: configuration.resolvedSchedule(for: identity)
        )
        let expectation = PrefillTailRestoreExpectation(matchingTemplate: templateCache)
        return try bridge.restore(for: request, expectation: expectation)
    }

    public func prepareRestore(
        using binding: PrefillTailEngineBinding,
        promptTokens: [Int],
        templateCache: [any KVCache],
        storePolicy: PromptCacheStorePolicy = .store
    ) throws(PrefillTailBridgeError) -> PrefillTailRestoreResult? {
        guard configuration.enabled, binding.enabled else { return nil }
        return try prepareRestore(
            identity: binding.identity,
            promptTokens: promptTokens,
            templateCache: templateCache,
            storePolicy: storePolicy,
            modelModified: binding.modelModified
        )
    }

    @discardableResult
    public func captureAtBoundary(
        identity: PrefillTailSlotIdentity,
        promptTokens: [Int],
        boundary: PrefillTailBoundary,
        cache: [any KVCache],
        modelState: LMOutput.State? = nil,
        storePolicy: PromptCacheStorePolicy = .store
    ) throws(PrefillTailBridgeError) -> PrefillTailCheckpointReceipt? {
        let request = PrefillTailCaptureRequest(
            identity: identity,
            promptTokens: promptTokens,
            boundary: boundary,
            cache: cache,
            modelState: modelState
        )
        return try captureAtBoundary(request, budget: configuration.budget, storePolicy: storePolicy)
    }

    @discardableResult
    public func captureAtBoundary(
        using binding: PrefillTailEngineBinding,
        promptTokens: [Int],
        boundary: PrefillTailBoundary,
        cache: [any KVCache],
        modelState: LMOutput.State? = nil,
        storePolicy: PromptCacheStorePolicy = .store
    ) throws(PrefillTailBridgeError) -> PrefillTailCheckpointReceipt? {
        guard configuration.enabled, binding.enabled, !binding.modelModified else { return nil }
        let request = PrefillTailCaptureRequest(
            identity: binding.identity,
            promptTokens: promptTokens,
            boundary: boundary,
            cache: cache,
            modelState: modelState
        )
        return try captureAtBoundary(request, budget: binding.budget, storePolicy: storePolicy)
    }

    @discardableResult
    public func captureAtBoundary(
        _ request: PrefillTailCaptureRequest,
        budget: PrefillTailBudget? = nil,
        storePolicy: PromptCacheStorePolicy = .store
    ) throws(PrefillTailBridgeError) -> PrefillTailCheckpointReceipt? {
        guard configuration.enabled else { return nil }
        guard storePolicy.allowsBoundaryStore else { throw .storePolicyDenied }
        guard request.modelState == nil else { throw .unsupportedModelState }
        let policy = PrefillTailCapturePolicy(
            budget: budget ?? configuration.budget,
            storePolicy: storePolicy,
            maxBytes: configuration.maxSlotBytes
        )
        return try bridge.capture(request, policy: policy)
    }
}

extension PrefillTailRuntimeCoordinator {
    @discardableResult
    public func tryCaptureAtBoundary(
        _ request: PrefillTailCaptureRequest,
        budget: PrefillTailBudget? = nil,
        storePolicy: PromptCacheStorePolicy = .store
    ) -> PrefillTailCaptureOutcome {
        guard configuration.enabled else { return .disabled }
        do throws(PrefillTailBridgeError) {
            guard let receipt = try captureAtBoundary(request, budget: budget, storePolicy: storePolicy) else {
                return .disabled
            }
            return .captured(receipt)
        } catch {
            return .declined(error)
        }
    }

    public func telemetrySnapshot() -> PrefillTailBridgeTelemetry {
        bridge.telemetry
    }

    public func invalidateAll() {
        bridge.clear()
    }

    public func invalidateIfEpochChanged(to epoch: Int, cacheFence: Int? = nil) {
        if let currentEpoch = activeEpoch, epoch != currentEpoch {
            invalidateAll()
            return
        }
        if let fence = cacheFence, let currentFence = activeCacheFence, fence != currentFence {
            invalidateAll()
        }
    }

    @discardableResult
    public func evictNamespace(_ namespace: String) -> Int {
        bridge.evictNamespace(namespace)
    }

    public func updateBudget(_ budget: PrefillTailBudget) {
        configuration.budget = budget
        guard let active = bridge.activeMetadata else { return }
        var probe = PrefillTailSlotReducer()
        let stillFits = probe.install(
            active,
            budget: budget,
            allowStore: true,
            maxBytes: configuration.maxSlotBytes
        )
        if !stillFits {
            _ = bridge.evictSlot()
        }
    }
}

extension Qwen4TailCheckpoint {
    var snapshotBytes: ByteCount {
        guard let recurrent = RecurrentSnapshot(of: cache), recurrent.bytes > .zero else {
            return bytes
        }
        return min(bytes, recurrent.bytes)
    }
}

extension PromptCacheTree {
    func prefillTailBudget() -> PrefillTailBudget {
        let existingTailBytes = qwenTail?.bytes ?? .zero
        let existingTailSnapshots = qwenTail?.snapshotBytes ?? .zero
        return PrefillTailBudget.fromByteCounts(
            byteBudget: byteBudget,
            ordinaryBytes: byteCount.remaining(after: existingTailBytes),
            sharedABytes: sharedA.byteCount,
            snapshotBudget: snapshotByteBudget,
            snapshotBytes: snapshotByteCount.remaining(after: existingTailSnapshots)
        )
    }

    mutating func storeObservedTail(
        _ cache: PromptCache,
        tokens: [Int],
        identity: PrefillTailSlotIdentity
    ) {
        let count = cache.tokenCount
        guard tailEvictFirst, let stride = cache.tailStride, count > 0, count < tokens.count,
              cache.isSnapshot(of: count),
              storedPrefix(of: tokens, in: identity.namespace) == tokens.count
        else { return }
        let bytes = cache.byteCount
        guard bytes > .zero else { return }
        let prefixTokens = Array(tokens.prefix(count))
        let candidate = Qwen4TailCheckpoint(
            identity: identity,
            tokens: prefixTokens,
            cache: cache,
            bytes: bytes
        )
        let metadata = PrefillTailSlotMetadata(
            identity: identity,
            tokens: prefixTokens,
            offset: count,
            stride: stride,
            bytes: Int(clamping: bytes.rawValue),
            snapshotBytes: Int(clamping: candidate.snapshotBytes.rawValue)
        )
        guard HybridTailCheckpointAdapter.shouldStore(metadata, in: self) else { return }
        qwenTail = candidate
    }
}

extension HybridTailCheckpointAdapter {
    static func observedSequenceLengths(
        for text: LMInput.Text,
        singleRow: Bool,
        flatMask: MLXArray?
    ) -> [Int]? {
        singleRow && flatMask == nil ? nil : text.sequenceLengths
    }
}

extension MLXInferenceEngine {
    func buildPrefillTailRuntimeBinding(
        namespace: String,
        family: PrefillTailModelFamily?,
        strideKind: PrefillTailStrideKind
    ) -> PrefillTailEngineBinding {
        let identity = PrefillTailSlotIdentity(
            namespace: namespace,
            epoch: modelEpoch.rawValue,
            cacheFence: modelFacts.cacheFence,
            family: family ?? modelFacts.tailFamily ?? .qwen4Hybrid,
            strideKind: strideKind
        )
        return PrefillTailEngineBinding(
            enabled: configuration.promptCacheTail && !configuration.cacheMessageBoundary,
            identity: identity,
            budget: promptCaches.prefillTailBudget(),
            modelModified: modelModified
        )
    }

    public func prefillTailRuntimeConfig(
        schedule: PrefillTailScheduleOptions = PrefillTailScheduleOptions()
    ) -> PrefillTailRuntimeConfig {
        PrefillTailRuntimeConfig(
            enabled: configuration.promptCacheTail && !configuration.cacheMessageBoundary,
            budget: promptCaches.prefillTailBudget(),
            schedule: schedule
        )
    }
}

extension MLXVLM::LFM2VL: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }
}

extension MLXVLM::LFM3VL: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }
}

extension MLXVLM::LFM3Audio: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }
}

extension MLXVLM::LFM3Omni: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .ssmLinearHybrid }
}

extension MLXVLM::Gemma3: PrefillTailObservable {
    var tailModelFamily: PrefillTailModelFamily { .swaHybrid }
}

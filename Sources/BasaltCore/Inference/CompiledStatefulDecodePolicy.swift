import Foundation

public enum CompiledStatefulDecodeFamily: String, CaseIterable, Sendable, Codable, Hashable {
    case qwen35Hybrid = "qwen35_hybrid"
    case qwen4Hybrid = "qwen4_hybrid"
    case lfm2SSM = "lfm2_ssm"
    case nemotronH = "nemotron_h"
    case rwkv7 = "rwkv7"
    case aldersonState = "alderson_state"
    case dflyDrafter = "dfly_drafter"

    public var hasHybridAttentionLayers: Bool {
        switch self {
        case .qwen35Hybrid, .qwen4Hybrid, .lfm2SSM, .nemotronH:
            true
        case .rwkv7, .aldersonState, .dflyDrafter:
            false
        }
    }

    public var isPureRecurrentState: Bool {
        !hasHybridAttentionLayers
    }
}

public struct CompiledStateTensorDescriptor: Sendable, Codable, Hashable {
    public let shape: [Int]
    public let dtypeTag: String

    public init(shape: [Int], dtypeTag: String) {
        self.shape = shape
        self.dtypeTag = dtypeTag
    }

    public func elementCount() -> Int? {
        guard !shape.isEmpty else { return nil }
        var total = 1
        for dim in shape {
            guard dim > 0 else { return nil }
            let (next, overflow) = total.multipliedReportingOverflow(by: dim)
            if overflow { return nil }
            total = next
        }
        return total
    }
}

public struct CompiledAttentionSlotCapacity: Sendable, Codable, Hashable {
    public let layerIndex: Int
    public let offset: Int
    public let capacity: Int

    public init(layerIndex: Int, offset: Int, capacity: Int) {
        self.layerIndex = layerIndex
        self.offset = offset
        self.capacity = capacity
    }
}

public struct CompiledStatefulDecodeKey: Sendable, Codable, Hashable {
    public let family: CompiledStatefulDecodeFamily
    public let batchSize: Int
    public let tokenCount: Int
    public let stateDescriptors: [CompiledStateTensorDescriptor]
    public let attentionCursor: [Int]
    public let epoch: UInt64

    public init(
        family: CompiledStatefulDecodeFamily,
        batchSize: Int,
        tokenCount: Int,
        stateDescriptors: [CompiledStateTensorDescriptor],
        attentionCursor: [Int] = [],
        epoch: UInt64
    ) {
        self.family = family
        self.batchSize = batchSize
        self.tokenCount = tokenCount
        self.stateDescriptors = stateDescriptors
        self.attentionCursor = attentionCursor
        self.epoch = epoch
    }
}

public enum CompiledStatefulDecodeRejection: Sendable, Codable, Equatable, Hashable {
    case invalidDecodeTokenCount(Int)
    case invalidBatchSize(Int)
    case untracedOverlayActive(count: Int)
    case trainingModeActive
    case externalProbeActive
    case epochMismatch(expected: UInt64, actual: UInt64)
    case emptyState
    case stateCountOverflow(count: Int, limit: Int)
    case invalidStateShape(index: Int, shape: [Int])
    case stateElementOverflow(index: Int)
    case totalStateElementOverflow(limit: Int)
    case stateShapeDrift(expectedCount: Int, actualCount: Int)
    case dynamicAttentionCapacityExceeded(layer: Int, offset: Int, capacity: Int)
    case invalidAttentionOffset(layer: Int, offset: Int)
    case unsupportedDevice
    case externalModelStateActive
    case unsupportedCacheState
}

public enum CompiledStatefulDecodeDecision: Sendable, Equatable {
    case admit(CompiledStatefulDecodeKey)
    case reject(CompiledStatefulDecodeRejection)

    public var isAdmitted: Bool {
        if case .admit = self { return true }
        return false
    }

    public var rejection: CompiledStatefulDecodeRejection? {
        if case .reject(let reason) = self { return reason }
        return nil
    }

    public var admittedKey: CompiledStatefulDecodeKey? {
        if case .admit(let key) = self { return key }
        return nil
    }
}

public struct CompiledStatefulDecodeLimits: Sendable, Codable, Equatable {
    public static let defaultMaxStateTensors = 512
    public static let defaultMaxTotalElements = 268_435_456

    public let maxStateTensors: Int
    public let maxTotalElements: Int
    public let requireGPUDevice: Bool

    public init(
        maxStateTensors: Int = Self.defaultMaxStateTensors,
        maxTotalElements: Int = Self.defaultMaxTotalElements,
        requireGPUDevice: Bool = false
    ) {
        self.maxStateTensors = maxStateTensors
        self.maxTotalElements = maxTotalElements
        self.requireGPUDevice = requireGPUDevice
    }
}

public struct CompiledStatefulDecodeShapeState: Sendable, Equatable {
    public var batchSize: Int
    public var tokenCount: Int
    public var stateDescriptors: [CompiledStateTensorDescriptor]
    public var expectedStateDescriptors: [CompiledStateTensorDescriptor]?
    public var attentionSlots: [CompiledAttentionSlotCapacity]

    public init(
        batchSize: Int,
        tokenCount: Int,
        stateDescriptors: [CompiledStateTensorDescriptor],
        expectedStateDescriptors: [CompiledStateTensorDescriptor]? = nil,
        attentionSlots: [CompiledAttentionSlotCapacity] = []
    ) {
        self.batchSize = batchSize
        self.tokenCount = tokenCount
        self.stateDescriptors = stateDescriptors
        self.expectedStateDescriptors = expectedStateDescriptors
        self.attentionSlots = attentionSlots
    }
}

public struct CompiledStatefulDecodeRuntimeGuards: Sendable, Equatable {
    public var activeUntracedOverlayCount: Int
    public var isTraining: Bool
    public var hasExternalProbe: Bool
    public var isGPUDevice: Bool
    public var currentEpoch: UInt64
    public var expectedEpoch: UInt64?
    public var hasExternalModelState: Bool
    public var hasUnsupportedCacheState: Bool

    public init(
        activeUntracedOverlayCount: Int = 0,
        isTraining: Bool = false,
        hasExternalProbe: Bool = false,
        isGPUDevice: Bool = true,
        currentEpoch: UInt64 = 0,
        expectedEpoch: UInt64? = nil
    ) {
        self.activeUntracedOverlayCount = activeUntracedOverlayCount
        self.isTraining = isTraining
        self.hasExternalProbe = hasExternalProbe
        self.isGPUDevice = isGPUDevice
        self.currentEpoch = currentEpoch
        self.expectedEpoch = expectedEpoch
        self.hasExternalModelState = false
        self.hasUnsupportedCacheState = false
    }
}

public struct CompiledStatefulDecodeRequest: Sendable, Equatable {
    public var family: CompiledStatefulDecodeFamily
    public var shape: CompiledStatefulDecodeShapeState
    public var guards: CompiledStatefulDecodeRuntimeGuards
    public var limits: CompiledStatefulDecodeLimits

    public init(
        family: CompiledStatefulDecodeFamily,
        shape: CompiledStatefulDecodeShapeState,
        guards: CompiledStatefulDecodeRuntimeGuards = CompiledStatefulDecodeRuntimeGuards(),
        limits: CompiledStatefulDecodeLimits = CompiledStatefulDecodeLimits()
    ) {
        self.family = family
        self.shape = shape
        self.guards = guards
        self.limits = limits
    }
}

public enum CompiledStatefulDecodeEligibility: Sendable {
    public static func evaluate(_ request: CompiledStatefulDecodeRequest) -> CompiledStatefulDecodeDecision {
        if let reason = validateGuards(request.guards, requireGPU: request.limits.requireGPUDevice) {
            return .reject(reason)
        }
        if let reason = validateGeometry(request.shape) {
            return .reject(reason)
        }
        if let reason = validateStates(request.shape, limits: request.limits) {
            return .reject(reason)
        }
        if let reason = validateAttentionSlots(request.shape.attentionSlots, tokenCount: request.shape.tokenCount) {
            return .reject(reason)
        }
        let key = CompiledStatefulDecodeKey(
            family: request.family,
            batchSize: request.shape.batchSize,
            tokenCount: request.shape.tokenCount,
            stateDescriptors: request.shape.stateDescriptors,
            attentionCursor: request.shape.attentionSlots.map(\.offset),
            epoch: request.guards.currentEpoch
        )
        return .admit(key)
    }

    public static func requiresInvalidation(
        cached: CompiledStatefulDecodeKey?,
        incoming: CompiledStatefulDecodeKey
    ) -> Bool {
        guard let cached else { return false }
        return cached != incoming
    }

    public static func hasEpochChanged(cachedEpoch: UInt64?, currentEpoch: UInt64) -> Bool {
        guard let cachedEpoch else { return false }
        return cachedEpoch != currentEpoch
    }

    private static func validateGuards(
        _ guards: CompiledStatefulDecodeRuntimeGuards,
        requireGPU: Bool
    ) -> CompiledStatefulDecodeRejection? {
        if requireGPU && !guards.isGPUDevice {
            return .unsupportedDevice
        }
        if guards.isTraining {
            return .trainingModeActive
        }
        if guards.hasExternalProbe {
            return .externalProbeActive
        }
        if guards.hasExternalModelState {
            return .externalModelStateActive
        }
        if guards.hasUnsupportedCacheState {
            return .unsupportedCacheState
        }
        if guards.activeUntracedOverlayCount != 0 {
            return .untracedOverlayActive(count: guards.activeUntracedOverlayCount)
        }
        if let expected = guards.expectedEpoch, expected != guards.currentEpoch {
            return .epochMismatch(expected: expected, actual: guards.currentEpoch)
        }
        return nil
    }

    private static func validateGeometry(
        _ shape: CompiledStatefulDecodeShapeState
    ) -> CompiledStatefulDecodeRejection? {
        if shape.batchSize < 1 {
            return .invalidBatchSize(shape.batchSize)
        }
        if shape.tokenCount != 1 {
            return .invalidDecodeTokenCount(shape.tokenCount)
        }
        return nil
    }

    private static func validateStates(
        _ shape: CompiledStatefulDecodeShapeState,
        limits: CompiledStatefulDecodeLimits
    ) -> CompiledStatefulDecodeRejection? {
        guard limits.maxStateTensors >= 1 else {
            return .stateCountOverflow(count: shape.stateDescriptors.count, limit: limits.maxStateTensors)
        }
        guard limits.maxTotalElements >= 1 else {
            return .totalStateElementOverflow(limit: limits.maxTotalElements)
        }
        guard !shape.stateDescriptors.isEmpty else {
            return .emptyState
        }
        guard shape.stateDescriptors.count <= limits.maxStateTensors else {
            return .stateCountOverflow(count: shape.stateDescriptors.count, limit: limits.maxStateTensors)
        }
        var totalElements = 0
        for (index, descriptor) in shape.stateDescriptors.enumerated() {
            guard !descriptor.shape.isEmpty, descriptor.shape.allSatisfy({ $0 > 0 }) else {
                return .invalidStateShape(index: index, shape: descriptor.shape)
            }
            guard let count = descriptor.elementCount() else {
                return .stateElementOverflow(index: index)
            }
            let (nextTotal, overflow) = totalElements.addingReportingOverflow(count)
            if overflow || nextTotal > limits.maxTotalElements {
                return .totalStateElementOverflow(limit: limits.maxTotalElements)
            }
            totalElements = nextTotal
        }
        if let expected = shape.expectedStateDescriptors, expected != shape.stateDescriptors {
            return .stateShapeDrift(expectedCount: expected.count, actualCount: shape.stateDescriptors.count)
        }
        return nil
    }

    private static func validateAttentionSlots(
        _ slots: [CompiledAttentionSlotCapacity],
        tokenCount: Int
    ) -> CompiledStatefulDecodeRejection? {
        for slot in slots {
            if slot.offset < 0 {
                return .invalidAttentionOffset(layer: slot.layerIndex, offset: slot.offset)
            }
            let (nextOffset, overflow) = slot.offset.addingReportingOverflow(tokenCount)
            if overflow || slot.capacity < 1 || nextOffset > slot.capacity {
                return .dynamicAttentionCapacityExceeded(
                    layer: slot.layerIndex,
                    offset: slot.offset,
                    capacity: slot.capacity
                )
            }
        }
        return nil
    }
}

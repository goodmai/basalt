import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public final class PHOTONLevelCache: KVCache {
    public let encoderLayers: Int
    public let decoderLayers: Int
    public var numLayers: Int { encoderLayers }
    public let chunkFactor: Int
    public let maxDecoderSpan: Int
    public package(set) var encoderReleased = false
    public var offset = 0
    package var slots: [MLXArray?]
    package var engramStepCache: PHOTONEngramStepCache?
    private var pendingSlotIndices: [Int]?
    private var compactSlotsCount: Int?
    private var pendingEngramMeta: (maxOrder: Int, offset: Int, hasTrailing: Bool, historyCapacity: Int?)?

    package var extraBase: Int { 2 * (encoderLayers + decoderLayers) }

    package enum ExtraSlot {
        package static let encoderChunkBuffer = 0
        package static let decoderReconstructionBuffer = 1
        package static let activeLatent = 2
        package static let lastDecoderOutput = 3
        package static let lastEncoderOutput = 4
        package static let count = 5
    }

    public init(configuration: PHOTONConfiguration, levelIndex: Int) {
        let enc = configuration.encoderLayerCount(at: levelIndex)
        let dec = configuration.decoderLayerCount(at: levelIndex)
        self.encoderLayers = enc
        self.decoderLayers = dec
        self.chunkFactor = configuration.chunkFactors[levelIndex]
        self.maxDecoderSpan = configuration.conditioningLengths[levelIndex] + configuration.chunkFactors[levelIndex]
        self.slots = Array(repeating: nil, count: 2 * (enc + dec) + ExtraSlot.count)
    }

    init(encoderLayers: Int, decoderLayers: Int, chunkFactor: Int, maxDecoderSpan: Int) {
        self.encoderLayers = encoderLayers
        self.decoderLayers = decoderLayers
        self.chunkFactor = chunkFactor
        self.maxDecoderSpan = maxDecoderSpan
        self.slots = Array(repeating: nil, count: 2 * (encoderLayers + decoderLayers) + ExtraSlot.count)
    }

    convenience init(numLayers: Int, chunkFactor: Int, maxDecoderSpan: Int) {
        self.init(encoderLayers: numLayers, decoderLayers: numLayers, chunkFactor: chunkFactor, maxDecoderSpan: maxDecoderSpan)
    }

    public subscript(index: Int) -> MLXArray? {
        get { slots[index] }
        set { slots[index] = newValue }
    }

    public var maxSize: Int? { nil }
    public var isTrimmable: Bool { false }
    public func isTrimmable(after positions: Int) -> Bool { false }
    public func innerState() -> [MLXArray] { slots.compactMap { $0 } }

    public var state: [MLXArray] {
        get {
            guard let ec = engramStepCache, let trailing = ec.trailingTokens else { return innerState() }
            return innerState() + [trailing]
        }
        set {
            slots = Array(repeating: nil, count: slots.count)
            var slotValues = newValue
            if let engramMeta = pendingEngramMeta {
                let defaultCapacity = max(engramMeta.maxOrder - 1, chunkFactor + engramMeta.maxOrder - 2)
                let ec = PHOTONEngramStepCache(
                    maxOrder: engramMeta.maxOrder,
                    historyCapacity: engramMeta.historyCapacity ?? defaultCapacity
                )
                if engramMeta.hasTrailing, let trailing = slotValues.popLast() {
                    ec.state = [trailing]
                }
                ec.metaState = [String(engramMeta.offset)]
                engramStepCache = ec
                pendingEngramMeta = nil
            }
            if let indices = pendingSlotIndices, indices.count == slotValues.count {
                assignSlots(values: slotValues, indices: indices)
                pendingSlotIndices = nil
                compactSlotsCount = nil
            } else {
                for idx in 0 ..< min(slots.count, slotValues.count) {
                    slots[idx] = slotValues[idx]
                }
                compactSlotsCount = slotValues.count
            }
        }
    }

    public var metaState: [String] {
        get {
            let indices = slots.enumerated()
                .compactMap { $0.element == nil ? nil : String($0.offset) }
                .joined(separator: ",")
            var out = [String(offset), encoderReleased ? "1" : "0", indices]
            if let ec = engramStepCache {
                out.append("\(ec.maxOrder):\(ec.offset):\(ec.trailingTokens == nil ? 0 : 1):\(ec.historyCapacity)")
            }
            return out
        }
        set {
            if let first = newValue.first, let stored = Int(first) {
                offset = max(0, stored)
            }
            if newValue.count > 1 {
                encoderReleased = newValue[1] == "1"
            }
            if newValue.count > 3 {
                applyEngramMeta(newValue[3])
            } else {
                pendingEngramMeta = nil
                engramStepCache = nil
            }
            if newValue.count > 2 {
                restoreSlotIndices(newValue[2].split(separator: ",").compactMap { Int($0) })
            }
        }
    }

    public var encoderKVPositions: Int { self[0]?.dim(2) ?? 0 }
    public var decoderWindowPositions: Int { self[2 * encoderLayers]?.dim(2) ?? 0 }
    public var encoderKVBytes: Int64 { sumSlotBytes(0 ..< (2 * encoderLayers)) }
    public var decoderKVBytes: Int64 { sumSlotBytes((2 * encoderLayers) ..< extraBase) }
    public var scratchBytes: Int64 { sumSlotBytes(extraBase ..< (extraBase + ExtraSlot.count)) }

    public var activeLatent: MLXArray? {
        get { self[extraBase + ExtraSlot.activeLatent] }
        set { self[extraBase + ExtraSlot.activeLatent] = newValue }
    }

    public var lastDecoderOutput: MLXArray? {
        get { self[extraBase + ExtraSlot.lastDecoderOutput] }
        set { self[extraBase + ExtraSlot.lastDecoderOutput] = newValue }
    }

    public var lastEncoderOutput: MLXArray? {
        get { self[extraBase + ExtraSlot.lastEncoderOutput] }
        set { self[extraBase + ExtraSlot.lastEncoderOutput] = newValue }
    }

    public var bufferedEncoderCount: Int {
        self[extraBase + ExtraSlot.encoderChunkBuffer]?.dim(1) ?? 0
    }

    public var bufferedDecoderReconstructionCount: Int {
        self[extraBase + ExtraSlot.decoderReconstructionBuffer]?.dim(1) ?? 0
    }

    public func releaseEncoderState() {
        for slot in 0 ..< (2 * encoderLayers) {
            self[slot] = nil
        }
        self[extraBase + ExtraSlot.encoderChunkBuffer] = nil
        self[extraBase + ExtraSlot.lastEncoderOutput] = nil
        encoderReleased = true
    }

    public func resetDecoder() {
        for slot in (2 * encoderLayers) ..< extraBase {
            self[slot] = nil
        }
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    @discardableResult
    public func trim(_ n: Int) -> Int { 0 }

    public func makeMask(
        n: Int,
        windowSize: Int?,
        returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 { return .none }
        if returnArray || (windowSize != nil && n > windowSize!) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    public func copy() -> any KVCache {
        let copied = PHOTONLevelCache(
            encoderLayers: encoderLayers,
            decoderLayers: decoderLayers,
            chunkFactor: chunkFactor,
            maxDecoderSpan: maxDecoderSpan
        )
        copied.slots = slots.map { $0.map { $0 + MLXArray(Float(0)).asType($0.dtype) } }
        copied.offset = offset
        copied.encoderReleased = encoderReleased
        copied.engramStepCache = engramStepCache?.copy() as? PHOTONEngramStepCache
        return copied
    }
}

extension PHOTONLevelCache {
    func encoderCaches() -> [KVCache] {
        (0 ..< encoderLayers).map { PHOTONSlotKVCache(owner: self, layerIndex: $0, isDecoder: false) }
    }

    func decoderCaches() -> [KVCache] {
        (0 ..< decoderLayers).map { PHOTONSlotKVCache(owner: self, layerIndex: $0, isDecoder: true) }
    }

    func layerKVLength(layerIndex: Int, isDecoder: Bool) -> Int {
        let kSlot = (isDecoder ? 2 * encoderLayers : 0) + layerIndex
        return self[kSlot]?.dim(2) ?? 0
    }

    func appendLayerKV(
        layerIndex: Int,
        isDecoder: Bool,
        keys: MLXArray,
        values: MLXArray
    ) -> (MLXArray, MLXArray) {
        let count = isDecoder ? decoderLayers : encoderLayers
        let kSlot = (isDecoder ? 2 * encoderLayers : 0) + layerIndex
        let vSlot = kSlot + count
        let nextK = self[kSlot].map { concatenated([$0, keys], axis: 2) } ?? keys
        let nextV = self[vSlot].map { concatenated([$0, values], axis: 2) } ?? values
        if isDecoder {
            precondition(
                nextK.dim(2) <= maxDecoderSpan,
                "PHOTON decoder cache length \(nextK.dim(2)) exceeds bound \(maxDecoderSpan)"
            )
        }
        self[kSlot] = nextK
        self[vSlot] = nextV
        return (nextK, nextV)
    }

    func appendEncoderBuffer(_ tensor: MLXArray) {
        let slot = extraBase + ExtraSlot.encoderChunkBuffer
        self[slot] = self[slot].map { concatenated([$0, tensor], axis: 1) } ?? tensor
    }

    func takeEncoderBuffer() -> MLXArray? {
        let slot = extraBase + ExtraSlot.encoderChunkBuffer
        let value = self[slot]
        self[slot] = nil
        return value
    }

    func appendDecoderReconstruction(_ tensor: MLXArray) {
        let slot = extraBase + ExtraSlot.decoderReconstructionBuffer
        self[slot] = self[slot].map { concatenated([$0, tensor], axis: 1) } ?? tensor
    }

    func takeDecoderReconstruction() -> MLXArray? {
        let slot = extraBase + ExtraSlot.decoderReconstructionBuffer
        let value = self[slot]
        self[slot] = nil
        return value
    }

    func trimDecoderKV(to positions: Int) {
        let clamped = max(0, positions)
        let base = 2 * encoderLayers
        for layerIdx in 0 ..< decoderLayers {
            let kSlot = base + layerIdx
            let vSlot = kSlot + decoderLayers
            if clamped == 0 {
                self[kSlot] = nil
                self[vSlot] = nil
                continue
            }
            if let k = self[kSlot], k.dim(2) > clamped {
                self[kSlot] = k[0..., 0..., ..<clamped, 0...]
            }
            if let v = self[vSlot], v.dim(2) > clamped {
                self[vSlot] = v[0..., 0..., ..<clamped, 0...]
            }
        }
    }

    private func applyEngramMeta(_ raw: String) {
        let parts = raw.split(separator: ":").compactMap { Int($0) }
        guard parts.count >= 3 else {
            pendingEngramMeta = nil
            engramStepCache = nil
            return
        }
        let maxOrder = max(1, parts[0])
        let engramOffset = max(0, parts[1])
        let hasTrailing = parts[2] != 0
        let cap: Int? = parts.count >= 4 ? max(0, parts[3]) : nil
        if let compactCount = compactSlotsCount {
            let defaultCapacity = max(maxOrder - 1, chunkFactor + maxOrder - 2)
            let ec = PHOTONEngramStepCache(maxOrder: maxOrder, historyCapacity: cap ?? defaultCapacity)
            if hasTrailing, compactCount > 0, let trailing = slots[compactCount - 1] {
                slots[compactCount - 1] = nil
                compactSlotsCount = compactCount - 1
                ec.state = [trailing]
            }
            ec.metaState = [String(engramOffset)]
            engramStepCache = ec
            pendingEngramMeta = nil
        } else {
            pendingEngramMeta = (maxOrder: maxOrder, offset: engramOffset, hasTrailing: hasTrailing, historyCapacity: cap)
        }
    }

    private func assignSlots(values: [MLXArray], indices: [Int]) {
        for (slotIdx, array) in zip(indices, values) where slotIdx >= 0 && slotIdx < slots.count {
            slots[slotIdx] = array
        }
    }

    private func restoreSlotIndices(_ indices: [Int]) {
        if let compactCount = compactSlotsCount, indices.count == compactCount {
            let packed = (0 ..< compactCount).compactMap { slots[$0] }
            slots = Array(repeating: nil, count: slots.count)
            assignSlots(values: packed, indices: indices)
            compactSlotsCount = nil
            pendingSlotIndices = nil
        } else {
            pendingSlotIndices = indices
        }
    }

    private func sumSlotBytes(_ range: Range<Int>) -> Int64 {
        var total: Int64 = 0
        for idx in range {
            if let arr = self[idx] {
                total += Int64(arr.nbytes)
            }
        }
        return total
    }
}

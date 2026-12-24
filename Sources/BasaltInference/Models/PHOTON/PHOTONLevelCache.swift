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
    private var pendingPackedState: [MLXArray]?
    private var pendingEngramMeta: (maxOrder: Int, offset: Int, hasTrailing: Bool, historyCapacity: Int)?
    private var hasPendingEngramMeta = false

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
        set { applyDeserializedState(newValue) }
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
        set { applyMetaState(newValue) }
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

private extension PHOTONLevelCache {
    typealias ParsedEngramMeta = (maxOrder: Int, offset: Int, hasTrailing: Bool, historyCapacity: Int)

    func parseStrictInt<S: StringProtocol>(_ raw: S) -> Int? {
        guard !raw.isEmpty else { return nil }
        return Int(raw)
    }

    func parseSlotIndices(_ raw: String) -> [Int]? {
        if raw.isEmpty { return [] }
        let parts = raw.split(separator: ",", omittingEmptySubsequences: false)
        var indices: [Int] = []
        indices.reserveCapacity(parts.count)
        var seen: Set<Int> = []
        for part in parts {
            guard let idx = parseStrictInt(part), idx >= 0, idx < slots.count, seen.insert(idx).inserted else {
                return nil
            }
            indices.append(idx)
        }
        return indices
    }

    func parseEngramMeta(_ raw: String, expectedOffset: Int) -> ParsedEngramMeta? {
        let fields = raw.split(separator: ":", omittingEmptySubsequences: false)
        guard fields.count == 3 || fields.count == 4,
              let maxOrder = parseStrictInt(fields[0]),
              let engramOffset = parseStrictInt(fields[1]),
              let hasTrailingRaw = parseStrictInt(fields[2]),
              hasTrailingRaw == 0 || hasTrailingRaw == 1
        else { return nil }
        let explicitCap: Int?
        if fields.count == 4 {
            guard let parsedCap = parseStrictInt(fields[3]) else { return nil }
            explicitCap = parsedCap
        } else {
            explicitCap = nil
        }
        guard let validCap = PHOTONEngramStepCache.validatedHistoryCapacity(
                  maxOrder: maxOrder,
                  chunkFactor: chunkFactor,
                  explicit: explicitCap
              ),
              PHOTONEngramStepCache.isValidOffset(engramOffset),
              engramOffset == expectedOffset
        else { return nil }
        return (maxOrder: maxOrder, offset: engramOffset, hasTrailing: hasTrailingRaw == 1, historyCapacity: validCap)
    }

    func applyDeserializedState(_ values: [MLXArray]) {
        if let indices = pendingSlotIndices {
            let meta = hasPendingEngramMeta ? pendingEngramMeta : nil
            let expectsEngram = hasPendingEngramMeta
            pendingSlotIndices = nil
            pendingEngramMeta = nil
            hasPendingEngramMeta = false
            pendingPackedState = nil
            if expectsEngram && meta == nil {
                slots = Array(repeating: nil, count: slots.count)
                engramStepCache = nil
                return
            }
            commitDeserialized(values: values, indices: indices, engramMeta: meta)
        } else {
            slots = Array(repeating: nil, count: slots.count)
            engramStepCache = nil
            pendingPackedState = values
        }
    }

    func applyMetaState(_ rawMeta: [String]) {
        guard let first = rawMeta.first,
              let parsedOffset = parseStrictInt(first),
              PHOTONEngramStepCache.isValidOffset(parsedOffset)
        else {
            clearPendingDeserialization()
            return
        }
        let nextReleased = rawMeta.count > 1 ? (rawMeta[1] == "1") : encoderReleased
        guard rawMeta.count <= 2 || parseSlotIndices(rawMeta[2]) != nil else {
            clearPendingDeserialization()
            return
        }
        let parsedIndices = rawMeta.count > 2 ? (parseSlotIndices(rawMeta[2]) ?? []) : []
        let parsedEngram: ParsedEngramMeta?
        if rawMeta.count > 3 {
            guard let valid = parseEngramMeta(rawMeta[3], expectedOffset: parsedOffset) else {
                clearPendingDeserialization()
                return
            }
            parsedEngram = valid
        } else {
            parsedEngram = nil
        }
        offset = parsedOffset
        encoderReleased = nextReleased
        if let pending = pendingPackedState {
            pendingPackedState = nil
            pendingSlotIndices = nil
            pendingEngramMeta = nil
            hasPendingEngramMeta = false
            commitDeserialized(values: pending, indices: parsedIndices, engramMeta: parsedEngram)
        } else {
            pendingSlotIndices = rawMeta.count > 2 ? parsedIndices : nil
            pendingEngramMeta = parsedEngram
            hasPendingEngramMeta = rawMeta.count > 3
        }
    }

    func commitDeserialized(values: [MLXArray], indices: [Int], engramMeta: ParsedEngramMeta?) {
        slots = Array(repeating: nil, count: slots.count)
        engramStepCache = nil
        var slotValues = values[...]
        var restoredEC: PHOTONEngramStepCache?
        if let meta = engramMeta {
            let ec = PHOTONEngramStepCache(maxOrder: meta.maxOrder, historyCapacity: meta.historyCapacity)
            if meta.hasTrailing {
                guard let trailing = slotValues.popLast() else { return }
                ec.state = [trailing]
            }
            ec.metaState = [String(meta.offset)]
            restoredEC = ec
        }
        guard slotValues.count == indices.count else { return }
        for (slotIdx, array) in zip(indices, slotValues) where slotIdx >= 0 && slotIdx < slots.count {
            slots[slotIdx] = array
        }
        engramStepCache = restoredEC
    }

    func clearPendingDeserialization() {
        slots = Array(repeating: nil, count: slots.count)
        engramStepCache = nil
        pendingPackedState = nil
        pendingSlotIndices = nil
        pendingEngramMeta = nil
        hasPendingEngramMeta = false
    }
}

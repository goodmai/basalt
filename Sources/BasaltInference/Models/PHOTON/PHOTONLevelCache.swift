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
    let sparseCopyWidth: Int?
    public package(set) var encoderReleased = false
    public var offset = 0
    package var slots: [MLXArray?]
    package var engramStepCache: PHOTONEngramStepCache?
    package var scbPolicyState = PHOTONSCBCachePolicyState()
    private var pendingImport: PendingImport?

    package var extraBase: Int { 2 * (encoderLayers + decoderLayers) }

    package enum ExtraSlot {
        package static let encoderChunkBuffer = 0
        package static let decoderReconstructionBuffer = 1
        package static let activeLatent = 2
        package static let lastDecoderOutput = 3
        package static let lastEncoderOutput = 4
        package static let projectedHiddenBuffer = 5
        package static let count = 6
    }

    public convenience init(configuration: PHOTONConfiguration, levelIndex: Int) {
        let factor = configuration.chunkFactors[levelIndex]
        let spec = configuration.sparseCopyBypass
        self.init(
            encoderLayers: configuration.encoderLayerCount(at: levelIndex),
            decoderLayers: configuration.decoderLayerCount(at: levelIndex),
            chunkFactor: factor,
            maxDecoderSpan: configuration.conditioningLengths[levelIndex] + factor,
            sparseCopyWidth: levelIndex == 0 && spec?.enabled == true ? spec?.keyValueWidth : nil
        )
    }

    init(encoderLayers: Int, decoderLayers: Int, chunkFactor: Int, maxDecoderSpan: Int, sparseCopyWidth: Int? = nil) {
        self.encoderLayers = encoderLayers
        self.decoderLayers = decoderLayers
        self.chunkFactor = chunkFactor
        self.maxDecoderSpan = maxDecoderSpan
        self.sparseCopyWidth = sparseCopyWidth
        let capacity = 2 * (encoderLayers + decoderLayers) + ExtraSlot.count + (sparseCopyWidth == nil ? 0 : 1)
        self.slots = Array(repeating: nil, count: capacity)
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
    public var scratchBytes: Int64 { sumSlotBytes(extraBase ..< slots.count) }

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
            maxDecoderSpan: maxDecoderSpan,
            sparseCopyWidth: sparseCopyWidth
        )
        copied.slots = slots.map { $0.map { $0 + MLXArray(Float(0)).asType($0.dtype) } }
        copied.offset = offset
        copied.encoderReleased = encoderReleased
        copied.engramStepCache = engramStepCache?.copy() as? PHOTONEngramStepCache
        copied.scbPolicyState = scbPolicyState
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
    typealias StagedMetaState = (offset: Int, encoderReleased: Bool, indices: [Int], engramMeta: ParsedEngramMeta?)
    enum PendingImport { case meta(StagedMetaState), packed([MLXArray]), rejectedMeta }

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
        let hasTrailing = hasTrailingRaw == 1
        if engramOffset == 0 && hasTrailing { return nil }
        if engramOffset > 0 && maxOrder > 1 && !hasTrailing { return nil }
        return (maxOrder: maxOrder, offset: engramOffset, hasTrailing: hasTrailing, historyCapacity: validCap)
    }

    func applyDeserializedState(_ values: [MLXArray]) {
        switch pendingImport {
        case .rejectedMeta:
            pendingImport = nil
        case .meta(let staged):
            pendingImport = nil
            commitDeserialized(values: values, meta: staged)
        case .packed, nil:
            pendingImport = .packed(values)
        }
    }

    func applyMetaState(_ rawMeta: [String]) {
        guard rawMeta.count == 3 || rawMeta.count == 4,
              let parsedOffset = parseStrictInt(rawMeta[0]),
              PHOTONEngramStepCache.isValidOffset(parsedOffset),
              rawMeta[1] == "0" || rawMeta[1] == "1",
              let parsedIndices = parseSlotIndices(rawMeta[2])
        else {
            rejectPendingMeta()
            return
        }
        let parsedEngram: ParsedEngramMeta?
        if rawMeta.count == 4 {
            guard let valid = parseEngramMeta(rawMeta[3], expectedOffset: parsedOffset) else {
                rejectPendingMeta()
                return
            }
            parsedEngram = valid
        } else {
            parsedEngram = nil
        }
        let staged: StagedMetaState = (
            offset: parsedOffset,
            encoderReleased: rawMeta[1] == "1",
            indices: parsedIndices,
            engramMeta: parsedEngram
        )
        if case .packed(let pending) = pendingImport {
            pendingImport = nil
            commitDeserialized(values: pending, meta: staged)
        } else {
            pendingImport = .meta(staged)
        }
    }

    func commitDeserialized(values: [MLXArray], meta: StagedMetaState) {
        var slotValues = values[...]
        let trailing: MLXArray?
        if let em = meta.engramMeta, em.hasTrailing {
            guard let popped = slotValues.popLast() else { return }
            trailing = popped
        } else {
            trailing = nil
        }
        guard slotValues.count == meta.indices.count else { return }
        let expectedBatch = slotValues.first(where: { $0.ndim >= 2 })?.dim(0)
        var restoredEC: PHOTONEngramStepCache?
        if let em = meta.engramMeta {
            guard PHOTONEngramStepCache.isValidTrailingTokens(
                trailing,
                offset: em.offset,
                maxOrder: em.maxOrder,
                historyCapacity: em.historyCapacity,
                expectedBatch: expectedBatch
            ) else { return }
            let ec = PHOTONEngramStepCache(maxOrder: em.maxOrder, historyCapacity: em.historyCapacity)
            ec.state = trailing.map { [$0] } ?? []
            ec.metaState = [String(em.offset)]
            restoredEC = ec
        }
        var nextSlots = Array<MLXArray?>(repeating: nil, count: slots.count)
        for (slotIdx, array) in zip(meta.indices, slotValues) {
            guard slotIdx >= 0 && slotIdx < nextSlots.count else { return }
            nextSlots[slotIdx] = array
        }
        guard validCopyHistory(nextSlots, at: meta.offset) else { return }
        slots = nextSlots
        offset = meta.offset
        encoderReleased = meta.encoderReleased
        engramStepCache = restoredEC
    }

    func rejectPendingMeta() {
        if case .packed = pendingImport {
            pendingImport = nil
        } else {
            pendingImport = .rejectedMeta
        }
    }

    func clearPendingDeserialization() {
        pendingImport = nil
    }
}

extension PHOTONLevelCache {
    package func resetPendingDeserialization() {
        clearPendingDeserialization()
    }

    package static func expectedProjectedHiddenCount(offset: Int, chunkFactor: Int) -> Int {
        guard offset > 0 else { return 0 }
        let factor = max(1, chunkFactor)
        let sub = offset % factor
        return offset < factor ? sub : (sub + 1)
    }

    package func appendProjectedHidden(_ tensor: MLXArray, previousOffset: Int) {
        let slot = extraBase + ExtraSlot.projectedHiddenBuffer
        let expectedPrev = Self.expectedProjectedHiddenCount(offset: previousOffset, chunkFactor: chunkFactor)
        if expectedPrev == 0 {
            self[slot] = tensor
        } else if let existing = self[slot],
                  existing.ndim == 3,
                  tensor.ndim == 3,
                  existing.dim(0) == tensor.dim(0),
                  existing.dim(1) == expectedPrev,
                  existing.dim(2) == tensor.dim(2),
                  existing.dtype == tensor.dtype
        {
            self[slot] = concatenated([existing, tensor], axis: 1)
        } else {
            self[slot] = nil
        }
    }

    package func setProjectedHiddenBoundary(_ tensor: MLXArray) {
        self[extraBase + ExtraSlot.projectedHiddenBuffer] = tensor
    }

    package func validatedLastProjectedHidden(hiddenDim: Int, batchSize: Int = 1) -> MLXArray? {
        let expected = Self.expectedProjectedHiddenCount(offset: offset, chunkFactor: chunkFactor)
        guard expected > 0,
              let buf = self[extraBase + ExtraSlot.projectedHiddenBuffer],
              buf.ndim == 3,
              buf.dim(0) == batchSize,
              buf.dim(1) == expected,
              buf.dim(2) == hiddenDim,
              buf.dtype.isFloatingPoint
        else { return nil }
        return buf[0..., (expected - 1) ..< expected, 0...]
    }
}

extension PHOTONLevelCache {
    var sparseCopyHistory: MLXArray? {
        get { sparseCopyWidth == nil ? nil : self[extraBase + ExtraSlot.count] }
        set {
            if sparseCopyWidth != nil { self[extraBase + ExtraSlot.count] = newValue }
        }
    }

    func validCopyHistory(_ candidate: [MLXArray?], at position: Int) -> Bool {
        guard let width = sparseCopyWidth else { return true }
        guard candidate.count == slots.count else { return false }
        guard let memory = candidate[extraBase + ExtraSlot.count] else { return position == 0 }
        guard position > 0, memory.ndim == 4,
              [.bfloat16, .float16, .float32].contains(memory.dtype),
              memory.dim(0) > 0, memory.dim(1) == position,
              memory.dim(2) == 3, memory.dim(3) == width
        else { return false }
        let reference = candidate.dropLast().compactMap { $0 }.first { $0.ndim >= 2 }
        return reference.map { $0.dim(0) == memory.dim(0) } ?? false
    }
}

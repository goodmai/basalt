import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXVLM

package enum MuseGlimmerKVCacheFactory {
    package static func makeCaches(
        configuration: MuseGlimmerTextConfiguration,
        parameters: GenerateParameters?
    ) throws -> [any KVCache] {
        let config = try configuration.validated()
        guard let parameters else { return makeDefaultCaches(config) }
        if parameters.kvCache == nil, let custom = parseBasaltKVScheme(parameters.kvScheme) {
            return try makeBasaltQuantizedCaches(config: config, parameters: parameters, scheme: custom)
        }
        _ = try makeHybridAttentionKVCache(
            parameters: parameters, slidingWindow: config.slidingWindow, usesSlidingWindow: false
        )
        if parameters.maxKVSize != nil || parameters.kvCache?.capacity != nil {
            return try makeStockHybridCaches(config: config, parameters: parameters)
        }
        if let typed = parameters.kvCache {
            return try makeTypedCaches(config: config, parameters: parameters, typed: typed)
        }
        return try makeLegacyQuantizedOrDefaultCaches(config: config, parameters: parameters)
    }

    private enum BasaltKVScheme { case fp8(FP8KVFormat), kivi2 }

    private static func makeDefaultCaches(_ config: MuseGlimmerTextConfiguration) -> [any KVCache] {
        config.layerTypes.map { layerType -> any KVCache in
            if layerType == "sliding_attention" {
                return MuseGlimmerSWACache(window: config.slidingWindow)
            }
            return KVCacheSimple()
        }
    }

    private static func parseBasaltKVScheme(_ raw: String?) -> BasaltKVScheme? {
        switch raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "fp8", "fp8_e4m3", "fp8_e4m3fn": .fp8(.e4m3fn)
        case "fp8_e5m2": .fp8(.e5m2)
        case "kivi2": .kivi2
        default: nil
        }
    }

    private static func makeBasaltQuantizedCaches(
        config: MuseGlimmerTextConfiguration, parameters: GenerateParameters, scheme: BasaltKVScheme
    ) throws -> [any KVCache] {
        var check = parameters
        check.kvScheme = nil
        _ = try makeAttentionKVCache(parameters: check)
        return try config.layerTypes.map { layerType in
            if layerType == "sliding_attention" {
                return check.maxKVSize != nil
                    ? try makeHybridAttentionKVCache(parameters: check, slidingWindow: config.slidingWindow, usesSlidingWindow: true)
                    : MuseGlimmerSWACache(window: config.slidingWindow)
            }
            switch scheme {
            case .fp8(let format): return FP8PagedKVCache(format: format)
            case .kivi2: return KIVI2BitKVCache()
            }
        }
    }

    private static func makeTypedCaches(
        config: MuseGlimmerTextConfiguration, parameters: GenerateParameters, typed: KVCacheConfiguration
    ) throws -> [any KVCache] {
        if typed.strategy.identifier == .fullPrecision { return makeDefaultCaches(config) }
        if typed.strategy == .affine(.fourBit) {
            return makeAffineCaches(config: config, bits: 4, groupSize: 64, start: 0)
        }
        if typed.strategy == .affine(.eightBit) {
            return makeAffineCaches(config: config, bits: 8, groupSize: 64, start: 0)
        }
        return try makeStockHybridCaches(config: config, parameters: parameters)
    }

    private static func makeLegacyQuantizedOrDefaultCaches(
        config: MuseGlimmerTextConfiguration, parameters: GenerateParameters
    ) throws -> [any KVCache] {
        if let affine = resolveAffineScheme(parameters.kvScheme) {
            return makeAffineCaches(
                config: config, bits: affine.bits, groupSize: affine.groupSize, start: parameters.quantizedKVStart
            )
        }
        if parameters.kvScheme != nil {
            return try makeStockHybridCaches(config: config, parameters: parameters)
        }
        if let bits = parameters.kvBits {
            return makeAffineCaches(
                config: config, bits: bits, groupSize: parameters.kvGroupSize, start: parameters.quantizedKVStart
            )
        }
        return makeDefaultCaches(config)
    }

    private static func makeAffineCaches(
        config: MuseGlimmerTextConfiguration, bits: Int, groupSize: Int, start: Int
    ) -> [any KVCache] {
        let effectiveGroup = compatibleGroupSize(requested: groupSize, headDim: config.headDimensions)
        return config.layerTypes.map { layerType in
            if layerType == "sliding_attention" { return MuseGlimmerSWACache(window: config.slidingWindow) }
            if start == 0, let effectiveGroup { return QuantizedKVCache(groupSize: effectiveGroup, bits: bits) }
            return KVCacheSimple()
        }
    }

    private static func makeStockHybridCaches(
        config: MuseGlimmerTextConfiguration, parameters: GenerateParameters
    ) throws -> [any KVCache] {
        try config.layerTypes.map {
            try makeHybridAttentionKVCache(
                parameters: parameters, slidingWindow: config.slidingWindow, usesSlidingWindow: $0 == "sliding_attention"
            )
        }
    }

    private static func compatibleGroupSize(requested: Int, headDim: Int) -> Int? {
        let target = max(1, requested)
        return [32, 64, 128].filter { headDim.isMultiple(of: $0) }.min { lhs, rhs in
            let (dl, dr) = (abs(lhs - target), abs(rhs - target))
            return dl == dr ? lhs < rhs : dl < dr
        }
    }
}

package struct MuseGlimmerSWADecodeView {
    package let keys: MLXArray
    package let values: MLXArray
    package let positions: MuseGlimmerGQAPositions
}

private struct MuseGlimmerSWASnapshot {
    let ringKeys, ringValues: MLXArray?
    let slotPositions: [Int32]
    let writeIndex, validCount, offset, batchSize, numKVHeads, headDim: Int
    let hasEverWrapped: Bool
    let storedDType: DType
}

private struct MuseGlimmerSWAVerifySession {
    let startOffset, maxTokens: Int
    var written: Int
    let snapshot: MuseGlimmerSWASnapshot
}

private struct MuseGlimmerSWAMeta {
    let window, maxVerifyTokens, offset, validCount: Int
}

private struct MuseGlimmerSWAPendingRestore {
    let validCount: Int
    let previous: MuseGlimmerSWASnapshot
}

package final class MuseGlimmerSWACache: KVCacheAttentionProtocol {
    package static let defaultMaxVerifyTokens = 16
    private static let metadataVersion = "muse_glimmer_swa_v1"
    private static let allocationStep = 256

    package let window: Int
    package let maxVerifyTokens: Int
    package var ringCapacity: Int { window + maxVerifyTokens }
    package var maxSize: Int? { window }
    package var requiresAttentionThroughCache: Bool { false }
    package private(set) var offset: Int = 0
    package private(set) var rejectedMutationCount: Int = 0
    package private(set) var fastDecodeHits: Int = 0

    fileprivate var ringKeys, ringValues, cachedKeyPositions: MLXArray?
    fileprivate var slotPositions: [Int32] = []
    fileprivate var writeIndex = 0, validCount = 0, batchSize = 0, numKVHeads = 0, headDim = 0
    fileprivate var hasEverWrapped = false, sharesBuffers = false
    fileprivate var storedDType: DType = .float16
    fileprivate var activeVerify: MuseGlimmerSWAVerifySession?
    fileprivate var pendingMetaState: MuseGlimmerSWAMeta?
    fileprivate var pendingStateRestore: MuseGlimmerSWAPendingRestore?
    fileprivate var rejectedPendingMeta = false

    package init(window: Int, maxVerifyTokens: Int = defaultMaxVerifyTokens) {
        self.window = min(Int(Int32.max), max(1, window))
        self.maxVerifyTokens = min(Int(Int32.max) - self.window, max(0, maxVerifyTokens))
    }

    package var retainedKeyCount: Int { validCount }
    package var isVerifying: Bool { activeVerify != nil }
    package var verifyWrittenTokens: Int { activeVerify?.written ?? 0 }
    package var oldestRetainedPosition: Int { max(0, offset - validCount) }
    package var hasFullWindowHistory: Bool { validCount >= min(offset, window) }
    package var activeScanLength: Int { hasEverWrapped ? slotPositions.count : validCount }

    package var exactRollbackBudget: Int {
        guard validCount > 0 else { return 0 }
        return oldestRetainedPosition == 0 ? offset : max(0, validCount - window)
    }

    package var isTrimmable: Bool { activeVerify == nil && (offset == 0 || exactRollbackBudget > 0) }

    private func canAdvance(by positions: Int) -> Bool {
        positions >= 0 && positions <= Int(Int32.max) - offset
    }

    package func isTrimmable(after positions: Int) -> Bool {
        guard activeVerify == nil, canAdvance(by: positions) else { return false }
        if positions == 0 { return isTrimmable }
        return offset + positions <= ringCapacity || (positions <= maxVerifyTokens && hasFullWindowHistory)
    }

    package func innerState() -> [MLXArray] { [ringKeys, ringValues].compactMap { $0 } }

    package var state: [MLXArray] {
        get { chronologicalSlice(count: validCount).map { [$0.0, $0.1] } ?? [] }
        set { applyStateSetter(newValue) }
    }

    package var metaState: [String] {
        get { [Self.metadataVersion, String(window), String(maxVerifyTokens), String(offset), String(validCount)] }
        set { applyMetaStateSetter(newValue) }
    }

    package func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 1 else { return .none }
        guard canAdvance(by: n) else { return .causal }
        let effWindow = windowSize.map { min(window, $0) } ?? window
        let priorShown = min(validCount, max(0, window - 1))
        if returnArray || priorShown + n > effWindow {
            return .array(createCausalMask(n: n, offset: priorShown, windowSize: effWindow))
        }
        return .causal
    }

    package func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        appendCore(keys: keys, values: values, buildChronological: true) ?? (keys, values)
    }

    package func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray,
        scale: Float, mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        MuseGlimmerGQAAttentionKernel.attendWithCacheUpdate(
            queries: queries, keys: keys, values: values, cache: self,
            spec: MuseGlimmerGQAAttentionSpec(scale: scale, windowSize: window), mask: mask
        )
    }

    @discardableResult
    package func trim(_ n: Int) -> Int {
        guard n > 0 else {
            if n < 0 { rejectedMutationCount += 1 }
            return 0
        }
        guard activeVerify == nil, n <= exactRollbackBudget else {
            rejectedMutationCount += 1
            return 0
        }
        clearPendingRestore()
        rewindSlots(count: n)
        return n
    }

    package func copy() -> any KVCache {
        let copied = MuseGlimmerSWACache(window: window, maxVerifyTokens: maxVerifyTokens)
        (sharesBuffers, copied.sharesBuffers) = (true, true)
        (copied.ringKeys, copied.ringValues, copied.cachedKeyPositions) = (ringKeys, ringValues, cachedKeyPositions)
        (copied.slotPositions, copied.writeIndex, copied.validCount, copied.offset) = (slotPositions, writeIndex, validCount, offset)
        (copied.hasEverWrapped, copied.batchSize, copied.numKVHeads, copied.headDim) = (hasEverWrapped, batchSize, numKVHeads, headDim)
        copied.storedDType = storedDType
        return copied
    }
}

extension MuseGlimmerSWACache {
    package var decodeBuffers: (keys: MLXArray, values: MLXArray)? {
        guard validCount > 0, let rk = ringKeys, let rv = ringValues else { return nil }
        return (rk, rv)
    }

    package var keyPositions: MLXArray {
        if let cached = cachedKeyPositions { return cached }
        let arr = slotPositions.isEmpty ? MLXArray.zeros([0], dtype: .int32) : MLXArray(slotPositions)
        cachedKeyPositions = arr
        return arr
    }

    package var validKeyLengths: MLXArray {
        MLXArray(Array(repeating: Int32(activeScanLength), count: max(1, batchSize)))
    }

    package func splitKeyCount(at position: Int) -> Int {
        let block = min(max(0, position), ringCapacity - 1) / Self.allocationStep
        return min(ringCapacity, (block + 1) * Self.allocationStep)
    }

    package func makeDecodePositions(batchSize overrideBatch: Int? = nil) -> MuseGlimmerGQAPositions {
        let b = max(1, overrideBatch ?? batchSize)
        let qPos = offset > 0 ? Int32(offset - 1) : Int32(-1)
        return MuseGlimmerGQAPositions(
            queryPositions: MLXArray(Array(repeating: qPos, count: b)),
            keyPositions: keyPositions,
            validKeyLengths: MLXArray(Array(repeating: Int32(activeScanLength), count: b)),
            splitKeyCount: splitKeyCount(at: offset - 1)
        )
    }

    package func appendForDecode(keys: MLXArray, values: MLXArray) -> MuseGlimmerSWADecodeView? {
        guard appendCore(keys: keys, values: values, buildChronological: false) != nil,
              let rk = ringKeys, let rv = ringValues else { return nil }
        return MuseGlimmerSWADecodeView(keys: rk, values: rv, positions: makeDecodePositions(batchSize: keys.dim(0)))
    }

    package func chronologicalWindowKV() -> (MLXArray, MLXArray)? {
        chronologicalSlice(count: min(validCount, window))
    }

    package func recordFastDecodeHit() { fastDecodeHits += 1 }

    package func canBeginVerify(maxTokens: Int) -> Bool {
        maxTokens > 0 && isTrimmable(after: maxTokens)
    }

    @discardableResult
    package func beginVerify(maxTokens: Int) -> Bool {
        guard canBeginVerify(maxTokens: maxTokens) else {
            rejectedMutationCount += 1
            return false
        }
        clearPendingRestore()
        activeVerify = MuseGlimmerSWAVerifySession(
            startOffset: offset, maxTokens: maxTokens, written: 0, snapshot: captureSnapshot()
        )
        return true
    }

    @discardableResult
    package func commitVerify(retaining: Int) -> Bool {
        guard let session = activeVerify, retaining >= 0, retaining <= session.written else {
            rejectedMutationCount += 1
            return false
        }
        if retaining == 0 {
            restoreSnapshot(session.snapshot)
            activeVerify = nil
            return true
        }
        let rejected = session.written - retaining
        if rejected > 0 {
            guard rejected <= exactRollbackBudget else {
                rejectedMutationCount += 1
                return false
            }
            rewindSlots(count: rejected)
        }
        activeVerify = nil
        return true
    }

    @discardableResult
    package func rollbackVerify() -> Bool {
        guard let session = activeVerify else {
            rejectedMutationCount += 1
            return false
        }
        restoreSnapshot(session.snapshot)
        activeVerify = nil
        return true
    }
}

extension MuseGlimmerSWACache {
    private func hasValidIncomingShape(keys: MLXArray, values: MLXArray) -> Bool {
        let ranksOK = keys.ndim == 4 && values.ndim == 4 && keys.shape == values.shape && keys.dtype == values.dtype
        return ranksOK && keys.dim(0) > 0 && keys.dim(1) > 0 && keys.dim(2) > 0 && keys.dim(3) > 0
    }

    private func canAdmitAppend(keys: MLXArray, values: MLXArray) -> Bool {
        guard hasValidIncomingShape(keys: keys, values: values) else { return false }
        let incoming = keys.dim(2)
        guard canAdvance(by: incoming) else { return false }
        if let session = activeVerify, session.written + incoming > session.maxTokens { return false }
        guard validCount > 0 else { return true }
        return keys.dim(0) == batchSize && keys.dim(1) == numKVHeads
            && keys.dim(3) == headDim && keys.dtype == storedDType
    }

    @discardableResult
    fileprivate func appendCore(keys: MLXArray, values: MLXArray, buildChronological: Bool) -> (MLXArray, MLXArray)? {
        guard canAdmitAppend(keys: keys, values: values) else {
            rejectedMutationCount += 1
            return nil
        }
        clearPendingRestore()
        let incoming = keys.dim(2)
        let priorTail = (buildChronological && incoming > 1)
            ? chronologicalSlice(count: min(validCount, max(0, window - 1))) : nil
        if validCount == 0 {
            (batchSize, numKVHeads, headDim, storedDType) = (keys.dim(0), keys.dim(1), keys.dim(3), keys.dtype)
        }
        let startPos = offset
        writeToRing(keys: keys, values: values, startPos: startPos)
        offset = startPos + incoming
        cachedKeyPositions = nil
        if activeVerify != nil { activeVerify?.written += incoming }
        guard buildChronological else { return (keys, values) }
        if incoming == 1 { return chronologicalSlice(count: min(validCount, window)) ?? (keys, values) }
        guard let priorTail else { return (keys, values) }
        return (concatenated([priorTail.0, keys], axis: 2), concatenated([priorTail.1, values], axis: 2))
    }

    private func writeToRing(keys: MLXArray, values: MLXArray, startPos: Int) {
        let incoming = keys.dim(2), newOffset = startPos + incoming
        if incoming >= ringCapacity {
            let keepStart = incoming - ringCapacity
            ringKeys = contiguous(keys[0..., 0..., keepStart ..< incoming, 0...])
            ringValues = contiguous(values[0..., 0..., keepStart ..< incoming, 0...])
            slotPositions = (0 ..< ringCapacity).map { Int32(newOffset - ringCapacity + $0) }
            (sharesBuffers, writeIndex, validCount, hasEverWrapped) = (false, 0, ringCapacity, true)
            return
        }
        ensureRingCapacity(forIncoming: incoming, dtype: keys.dtype)
        detachBuffersIfShared()
        let cap = slotPositions.count
        let first = min(incoming, cap - writeIndex)
        ringKeys?[0..., 0..., writeIndex ..< (writeIndex + first), 0...] = first == incoming ? keys : keys[0..., 0..., 0 ..< first, 0...]
        ringValues?[0..., 0..., writeIndex ..< (writeIndex + first), 0...] = first == incoming ? values : values[0..., 0..., 0 ..< first, 0...]
        for idx in 0 ..< first { slotPositions[writeIndex + idx] = Int32(startPos + idx) }
        if first < incoming {
            let second = incoming - first
            ringKeys?[0..., 0..., 0 ..< second, 0...] = keys[0..., 0..., first ..< incoming, 0...]
            ringValues?[0..., 0..., 0 ..< second, 0...] = values[0..., 0..., first ..< incoming, 0...]
            for idx in 0 ..< second { slotPositions[idx] = Int32(startPos + first + idx) }
            (writeIndex, hasEverWrapped) = (second % cap, true)
        } else {
            writeIndex += first
            if writeIndex == cap && cap == ringCapacity { (writeIndex, hasEverWrapped) = (0, true) }
        }
        validCount = min(validCount + incoming, cap)
    }

    private func ensureRingCapacity(forIncoming incoming: Int, dtype: DType) {
        if ringKeys == nil {
            let cap = min(ringCapacity, max(incoming, Self.allocationStep))
            ringKeys = MLXArray.zeros([batchSize, numKVHeads, cap, headDim], dtype: dtype)
            ringValues = MLXArray.zeros([batchSize, numKVHeads, cap, headDim], dtype: dtype)
            slotPositions = Array(repeating: Int32(-1), count: cap)
            (writeIndex, validCount, hasEverWrapped, sharesBuffers) = (0, 0, false, false)
            return
        }
        let cur = slotPositions.count
        guard !hasEverWrapped, writeIndex + incoming > cur, cur < ringCapacity else { return }
        let extra = min(ringCapacity, max(cur + Self.allocationStep, writeIndex + incoming)) - cur
        ringKeys = ringKeys.map { concatenated([$0, MLXArray.zeros([batchSize, numKVHeads, extra, headDim], dtype: dtype)], axis: 2) }
        ringValues = ringValues.map { concatenated([$0, MLXArray.zeros([batchSize, numKVHeads, extra, headDim], dtype: dtype)], axis: 2) }
        slotPositions.append(contentsOf: repeatElement(Int32(-1), count: extra))
        sharesBuffers = false
    }

    private func detachBuffersIfShared() {
        guard sharesBuffers else { return }
        ringKeys = ringKeys.map { $0 + MLXArray(0, dtype: $0.dtype) }
        ringValues = ringValues.map { $0 + MLXArray(0, dtype: $0.dtype) }
        sharesBuffers = false
    }

    fileprivate func rewindSlots(count: Int) {
        let cap = slotPositions.count
        guard cap > 0 else { return }
        for _ in 0 ..< count {
            writeIndex = (writeIndex - 1 + cap) % cap
            slotPositions[writeIndex] = -1
        }
        validCount -= count
        offset -= count
        cachedKeyPositions = nil
        if validCount == 0 { resetStorage() }
    }

    fileprivate func chronologicalSlice(count: Int) -> (MLXArray, MLXArray)? {
        guard count > 0, count <= validCount, let rk = ringKeys, let rv = ringValues else { return nil }
        let cap = slotPositions.count
        guard cap > 0 else { return nil }
        let start = (writeIndex - count + cap) % cap
        if start + count <= cap {
            return (rk[0..., 0..., start ..< (start + count), 0...], rv[0..., 0..., start ..< (start + count), 0...])
        }
        let head = count - (cap - start)
        return (
            concatenated([rk[0..., 0..., start ..< cap, 0...], rk[0..., 0..., 0 ..< head, 0...]], axis: 2),
            concatenated([rv[0..., 0..., start ..< cap, 0...], rv[0..., 0..., 0 ..< head, 0...]], axis: 2)
        )
    }
}

extension MuseGlimmerSWACache {
    fileprivate func clearPendingRestore() { (pendingMetaState, pendingStateRestore, rejectedPendingMeta) = (nil, nil, false) }

    fileprivate func resetStorage() {
        (ringKeys, ringValues, cachedKeyPositions, slotPositions) = (nil, nil, nil, [])
        (writeIndex, validCount, offset, batchSize, numKVHeads, headDim) = (0, 0, 0, 0, 0, 0)
        (hasEverWrapped, sharesBuffers) = (false, false)
    }

    fileprivate func captureSnapshot() -> MuseGlimmerSWASnapshot {
        sharesBuffers = true
        return MuseGlimmerSWASnapshot(
            ringKeys: ringKeys, ringValues: ringValues, slotPositions: slotPositions,
            writeIndex: writeIndex, validCount: validCount, offset: offset,
            batchSize: batchSize, numKVHeads: numKVHeads, headDim: headDim,
            hasEverWrapped: hasEverWrapped, storedDType: storedDType
        )
    }

    fileprivate func restoreSnapshot(_ snap: MuseGlimmerSWASnapshot) {
        (ringKeys, ringValues, cachedKeyPositions) = (snap.ringKeys, snap.ringValues, nil)
        (slotPositions, writeIndex, validCount, offset) = (snap.slotPositions, snap.writeIndex, snap.validCount, snap.offset)
        (batchSize, numKVHeads, headDim, hasEverWrapped) = (snap.batchSize, snap.numKVHeads, snap.headDim, snap.hasEverWrapped)
        (storedDType, sharesBuffers) = (snap.storedDType, true)
    }

    private func isValidStateArrays(_ arrays: [MLXArray]) -> Bool {
        if arrays.isEmpty { return true }
        guard arrays.count == 2 else { return false }
        let (k, v) = (arrays[0], arrays[1])
        let layoutOK = k.ndim == 4 && v.ndim == 4 && k.shape == v.shape && k.dtype == v.dtype
        return layoutOK && k.dim(0) > 0 && k.dim(1) > 0 && k.dim(2) > 0 && k.dim(2) <= ringCapacity && k.dim(3) > 0
    }

    private func isConsistentMeta(window w: Int, verify mv: Int, offset off: Int, valid vc: Int) -> Bool {
        guard w == window, (0 ... Int(Int32.max) - window).contains(mv),
              (0 ... Int(Int32.max)).contains(off) else { return false }
        return (min(off, window) ... min(off, ringCapacity, window + mv)).contains(vc)
    }

    private func parseMetaState(_ raw: [String]) -> MuseGlimmerSWAMeta? {
        guard raw.count == 5, raw[0] == Self.metadataVersion,
              let w = Int(raw[1]), let mv = Int(raw[2]), let off = Int(raw[3]), let vc = Int(raw[4]),
              isConsistentMeta(window: w, verify: mv, offset: off, valid: vc) else { return nil }
        return MuseGlimmerSWAMeta(window: w, maxVerifyTokens: mv, offset: off, validCount: vc)
    }

    private func commitChronologicalArrays(_ arrays: [MLXArray], offset targetOffset: Int) {
        activeVerify = nil
        guard arrays.count == 2 else { resetStorage(); return }
        let (k, v) = (contiguous(arrays[0]), contiguous(arrays[1]))
        let count = k.dim(2)
        (ringKeys, ringValues, sharesBuffers, cachedKeyPositions) = (k, v, true, nil)
        (batchSize, numKVHeads, headDim, storedDType) = (k.dim(0), k.dim(1), k.dim(3), k.dtype)
        slotPositions = (0 ..< count).map { Int32(targetOffset - count + $0) }
        (writeIndex, validCount, offset) = (count == ringCapacity ? 0 : count, count, targetOffset)
        hasEverWrapped = count == ringCapacity
    }

    fileprivate func applyStateSetter(_ newValue: [MLXArray]) {
        if rejectedPendingMeta { rejectedPendingMeta = false; rejectedMutationCount += 1; return }
        guard activeVerify == nil, isValidStateArrays(newValue) else {
            pendingMetaState = nil
            rejectedMutationCount += 1
            return
        }
        let incomingCount = newValue.isEmpty ? 0 : newValue[0].dim(2)
        if let meta = pendingMetaState {
            pendingMetaState = nil
            guard meta.validCount == incomingCount else { rejectedMutationCount += 1; return }
            commitChronologicalArrays(newValue, offset: meta.offset)
            pendingStateRestore = nil
            return
        }
        let previous = captureSnapshot()
        commitChronologicalArrays(newValue, offset: incomingCount)
        pendingStateRestore = MuseGlimmerSWAPendingRestore(validCount: incomingCount, previous: previous)
    }

    fileprivate func applyMetaStateSetter(_ newValue: [String]) {
        guard activeVerify == nil, let parsed = parseMetaState(newValue) else {
            if let pending = pendingStateRestore { restoreSnapshot(pending.previous); pendingStateRestore = nil }
            else { rejectedPendingMeta = true }
            pendingMetaState = nil
            rejectedMutationCount += 1
            return
        }
        rejectedPendingMeta = false
        if let pending = pendingStateRestore {
            pendingStateRestore = nil
            guard pending.validCount == parsed.validCount else {
                restoreSnapshot(pending.previous)
                rejectedMutationCount += 1
                return
            }
            offset = parsed.offset
            slotPositions = (0 ..< parsed.validCount).map { Int32(parsed.offset - parsed.validCount + $0) }
            hasEverWrapped = parsed.validCount == ringCapacity
            cachedKeyPositions = nil
            return
        }
        pendingMetaState = parsed
    }
}

import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct Inkling2FermionKVMemoryBudget: Sendable, Equatable {
    public static let neutrino2WeightBytes: UInt64 = 4_841_920_896
    public static let targetRAMBudgetBytes: UInt64 = 6_300_000_000
    public static let targetContextTokens = 131_072
    public static let scaleAndBiasBytesPerGroup = 4

    public let globalVisits: Int
    public let localVisits: Int
    public let localWindow: Int
    public let kvHeads: Int
    public let headDim: Int
    public let groupSize: Int

    public init(
        globalVisits: Int = 8,
        localVisits: Int = 40,
        localWindow: Int = 1024,
        kvHeads: Int = 8,
        headDim: Int = 128,
        groupSize: Int = 64
    ) {
        self.globalVisits = max(0, globalVisits)
        self.localVisits = max(0, localVisits)
        self.localWindow = max(0, localWindow)
        self.kvHeads = max(1, kvHeads)
        self.headDim = max(1, headDim)
        self.groupSize = max(1, groupSize)
    }

    public static let neutrino2Default = Inkling2FermionKVMemoryBudget()

    private var groupsPerHead: Int { 1 + (headDim - 1) / groupSize }

    private var codeBytes: UInt128 { UInt128(kvHeads) * UInt128(headDim) }

    private var metadataBytes: UInt128 {
        let groups = UInt128(kvHeads) * UInt128(groupsPerHead)
        return min(groups, UInt128(UInt64.max)) * 2 * UInt128(Self.scaleAndBiasBytesPerGroup)
    }

    public var packedCodeBytesPerTokenPerLayer: Int { Int(clamping: codeBytes) }
    public var metadataBytesPerTokenPerLayer: Int { Int(clamping: metadataBytes) }
    public var bytesPerTokenPerLayer: Int { Int(clamping: codeBytes + metadataBytes) }
    public var fp16BytesPerTokenPerLayer: Int { Int(clamping: 4 * codeBytes) }

    public var compressionRatioVsFP16: Double {
        4 * Double(headDim) / (Double(headDim) + 2 * Double(groupsPerHead) * Double(Self.scaleAndBiasBytesPerGroup))
    }

    private func layerRate(bits: Int) -> UInt128 {
        switch bits {
        case 4: codeBytes + metadataBytes
        case 8: 2 * codeBytes
        default: 4 * codeBytes
        }
    }

    public func layerBytesPerToken(bits: Int) -> UInt64 {
        UInt64(clamping: layerRate(bits: bits))
    }

    private func rate(visits: Int, bits: Int) -> UInt128 {
        let overBudget = UInt128(UInt64.max) + 1
        return min(overBudget, UInt128(visits) * min(layerRate(bits: bits), overBudget))
    }

    public func kvBytes(contextTokens: Int, globalBits: Int = 4, localBits: Int = 4) -> UInt64 {
        let tokens = UInt128(max(0, contextTokens))
        let global = rate(visits: globalVisits, bits: globalBits) * tokens
        let local = rate(visits: localVisits, bits: localBits) * min(tokens, UInt128(localWindow))
        return UInt64(clamping: global + local)
    }

    public func totalRAMBytes(
        contextTokens: Int,
        weightBytes: UInt64 = Self.neutrino2WeightBytes,
        globalBits: Int = 4,
        localBits: Int = 4,
        overheadBytes: UInt64 = 0
    ) -> UInt64 {
        let kv = kvBytes(contextTokens: contextTokens, globalBits: globalBits, localBits: localBits)
        return UInt64(clamping: UInt128(weightBytes) + UInt128(kv) + UInt128(overheadBytes))
    }

    public func fitsWithinBudget(
        contextTokens: Int,
        budgetBytes: UInt64 = Self.targetRAMBudgetBytes,
        weightBytes: UInt64 = Self.neutrino2WeightBytes,
        globalBits: Int = 4,
        localBits: Int = 4,
        overheadBytes: UInt64 = 0
    ) -> Bool {
        guard contextTokens >= 0, UInt128(weightBytes) + UInt128(overheadBytes) <= UInt128(budgetBytes) else { return false }
        return contextTokens <= maxContextTokens(
            budgetBytes: budgetBytes, weightBytes: weightBytes, globalBits: globalBits, localBits: localBits, overheadBytes: overheadBytes
        )
    }

    public func maxContextTokens(
        budgetBytes: UInt64 = Self.targetRAMBudgetBytes,
        weightBytes: UInt64 = Self.neutrino2WeightBytes,
        globalBits: Int = 4,
        localBits: Int = 4,
        overheadBytes: UInt64 = 0
    ) -> Int {
        let base = UInt128(weightBytes) + UInt128(overheadBytes)
        guard base <= UInt128(budgetBytes) else { return 0 }
        let room = UInt128(budgetBytes) - base
        let global = rate(visits: globalVisits, bits: globalBits)
        let local = rate(visits: localVisits, bits: localBits)
        if global + local > 0, room / (global + local) < UInt128(localWindow) {
            return Int(room / (global + local))
        }
        guard global > 0 else { return Int.max }
        return Int(clamping: (room - local * UInt128(localWindow)) / global)
    }
}

public final class Inkling2Fermion4BitKVCache: QuantizedKVCacheProtocol {
    public typealias QuantizedTuple = (MLXArray, MLXArray, MLXArray?)

    private static let step = 256
    public let bits: Int = 4
    public let mode: QuantizationMode = .affine
    public let sinkTokens: Int
    public let hotTailTokens: Int
    public private(set) var groupSize: Int
    public private(set) var offset: Int = 0
    public private(set) var quantizedCount: Int = 0
    private var sinkK: MLXArray?, sinkV: MLXArray?, tailK: MLXArray?, tailV: MLXArray?
    private var kCodes: MLXArray?, kScales: MLXArray?, kBiases: MLXArray?
    private var vCodes: MLXArray?, vScales: MLXArray?, vBiases: MLXArray?
    private var storedDType: DType = .float16
    private var logicalKeyDim: Int = 0
    private var logicalValueDim: Int = 0
    private var pendingZonedState: [MLXArray]?
    private var pendingZonedMeta: [String]?

    public init(groupSize: Int = 64, sinkTokens: Int = 0, hotTailTokens: Int = 0) {
        self.groupSize = Self.validatedGroupSize(groupSize)
        self.sinkTokens = max(0, sinkTokens)
        self.hotTailTokens = max(0, hotTailTokens)
    }

    public var maxSize: Int? { nil }
    public var isTrimmable: Bool { true }
    public var hasUnquantizedZones: Bool { sinkTokens > 0 || hotTailTokens > 0 }
    public var sinkCount: Int { sinkK?.dim(2) ?? 0 }
    public var hotTailCount: Int { tailK?.dim(2) ?? 0 }
    public func isTrimmable(after positions: Int) -> Bool { positions >= 0 && positions <= Int(Int32.max) - offset }
    public func innerState() -> [MLXArray] { [sinkK, sinkV, kCodes, kScales, kBiases, vCodes, vScales, vBiases, tailK, tailV].compactMap { $0 } }
    public var allocatedByteCount: Int { innerState().reduce(0) { $0 + $1.nbytes } }
    public var activeByteCount: Int { estimatedBytes }

    public var estimatedBytes: Int {
        let qBytes: Int = quantizedCount > 0
            ? [kCodes, kScales, kBiases, vCodes, vScales, vBiases].compactMap { $0 }
                .reduce(0) { $0 + $1.dim(0) * $1.dim(1) * quantizedCount * $1.dim(3) * $1.itemSize }
            : 0
        return qBytes + (sinkK?.nbytes ?? 0) + (sinkV?.nbytes ?? 0) + (tailK?.nbytes ?? 0) + (tailV?.nbytes ?? 0)
    }

    public var bf16EquivalentBytes: Int {
        guard offset > 0, let sample = sinkK ?? kCodes ?? tailK else { return 0 }
        let keyDim = logicalKeyDim > 0 ? logicalKeyDim : (kCodes.map { $0.dim(3) * 8 } ?? sample.dim(3))
        let valDim = logicalValueDim > 0 ? logicalValueDim : (vCodes.map { $0.dim(3) * 8 } ?? keyDim)
        return sample.dim(0) * sample.dim(1) * offset * (keyDim + valDim) * 2
    }

    public var state: [MLXArray] { get { exportState() } set { importState(newValue) } }
    public var metaState: [String] { get { exportMetaState() } set { importMetaState(newValue) } }

    public func getQuantizedState() -> (QuantizedTuple, QuantizedTuple)? {
        guard quantizedCount > 0,
              let kc = kCodes, let ks = kScales, let kb = kBiases,
              let vc = vCodes, let vs = vScales, let vb = vBiases
        else { return nil }
        return (
            (kc[0..., 0..., ..<quantizedCount, 0...], ks[0..., 0..., ..<quantizedCount, 0...], kb[0..., 0..., ..<quantizedCount, 0...]),
            (vc[0..., 0..., ..<quantizedCount, 0...], vs[0..., 0..., ..<quantizedCount, 0...], vb[0..., 0..., ..<quantizedCount, 0...])
        )
    }

    public func dequantizedState() -> (MLXArray, MLXArray)? {
        guard offset > 0 else { return nil }
        if !hasUnquantizedZones {
            guard let (qk, qv) = getQuantizedState() else { return nil }
            return (decodeTuple(qk, logicalDim: logicalKeyDim), decodeTuple(qv, logicalDim: logicalValueDim))
        }
        return assembleZonedDequantized()
    }

    public func updateQuantized(keys: MLXArray, values: MLXArray) -> (QuantizedTuple, QuantizedTuple) {
        clearPendingZonedRestore()
        let incoming = keys.dim(2)
        resolveGroupSizeIfEmpty(keyDim: keys.dim(3), valueDim: values.dim(3))
        let scaleDType: DType = keys.dtype == .bfloat16 ? .bfloat16 : .float16
        guard incoming > 0 else {
            if offset == 0 { storedDType = keys.dtype }
            return getQuantizedState() ?? emptyQuantizedPair(keys: keys, values: values, scaleDType: scaleDType)
        }
        let prev = isValidRestoredOffset(quantizedCount) ? quantizedCount : 0
        let (end, endOverflow) = prev.addingReportingOverflow(incoming)
        guard !endOverflow, end > 0, end <= Int(Int32.max) else {
            return getQuantizedState() ?? emptyQuantizedPair(keys: keys, values: values, scaleDType: scaleDType)
        }
        storedDType = keys.dtype
        appendQuantizedBlock(keys: keys, values: values, scaleDType: scaleDType)
        offset = sinkCount + quantizedCount + hotTailCount
        return getQuantizedState() ?? emptyQuantizedPair(keys: keys, values: values, scaleDType: scaleDType)
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        guard !hasUnquantizedZones else { return updateWithZones(keys: keys, values: values) }
        let (qk, qv) = updateQuantized(keys: keys, values: values)
        guard offset > 0 else {
            return (MLXArray.zeros(keys.shape, dtype: storedDType), MLXArray.zeros(values.shape, dtype: storedDType))
        }
        return (decodeTuple(qk, logicalDim: logicalKeyDim), decodeTuple(qv, logicalDim: logicalValueDim))
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        clearPendingZonedRestore()
        guard n > 0, offset > 0 else { return 0 }
        let removed = min(n, offset)
        var remaining = trimPair(&tailK, &tailV, remaining: removed)
        remaining = trimQuantized(remaining)
        _ = trimPair(&sinkK, &sinkV, remaining: remaining)
        offset = sinkCount + quantizedCount + hotTailCount
        if offset == 0 { resetToEmpty() }
        return removed
    }

    @discardableResult
    public func rollback(toOffset targetOffset: Int) -> Int {
        guard targetOffset >= 0, targetOffset < offset else { return 0 }
        return trim(offset - targetOffset)
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 0 else { return .none }
        let symbolic: MLXFast.ScaledDotProductAttentionMaskMode = n == 1 ? .none : .causal
        guard isTrimmable(after: n) else { return symbolic }
        let window = windowSize.flatMap { $0 > 0 && $0 < offset + n ? $0 : nil }
        guard returnArray || window != nil else { return symbolic }
        return .array(createCausalMask(n: n, offset: offset, windowSize: window))
    }

    public func copy() -> any KVCache {
        let copied = Inkling2Fermion4BitKVCache(groupSize: groupSize, sinkTokens: sinkTokens, hotTailTokens: hotTailTokens)
        (copied.storedDType, copied.logicalKeyDim, copied.logicalValueDim) = (storedDType, logicalKeyDim, logicalValueDim)
        if let sk = sinkK, let sv = sinkV { (copied.sinkK, copied.sinkV) = (MLX.contiguous(sk), MLX.contiguous(sv)) }
        if let (qk, qv) = getQuantizedState() {
            (copied.kCodes, copied.kScales, copied.kBiases) = (MLX.contiguous(qk.0), MLX.contiguous(qk.1), qk.2.map { MLX.contiguous($0) })
            (copied.vCodes, copied.vScales, copied.vBiases) = (MLX.contiguous(qv.0), MLX.contiguous(qv.1), qv.2.map { MLX.contiguous($0) })
            copied.quantizedCount = quantizedCount
        }
        if let tk = tailK, let tv = tailV { (copied.tailK, copied.tailV) = (MLX.contiguous(tk), MLX.contiguous(tv)) }
        copied.offset = offset
        return copied
    }
}

extension Inkling2Fermion4BitKVCache {
    private typealias PackedTriple = (codes: MLXArray, scales: MLXArray, biases: MLXArray)

    private static func validatedGroupSize(_ requested: Int) -> Int {
        KVCacheGeometry.supportedQuantizedGroupSizes.contains(requested) ? requested : KVCacheGeometry.defaultQuantizedGroupSize
    }

    private func clearPendingZonedRestore() { (pendingZonedState, pendingZonedMeta) = (nil, nil) }

    private func resetToEmpty() {
        (sinkK, sinkV, tailK, tailV) = (nil, nil, nil, nil)
        (kCodes, kScales, kBiases, vCodes, vScales, vBiases) = (nil, nil, nil, nil, nil, nil)
        (offset, quantizedCount, logicalKeyDim, logicalValueDim) = (0, 0, 0, 0)
    }

    private func resolveGroupSizeIfEmpty(keyDim: Int, valueDim: Int) {
        guard offset == 0, kCodes == nil, vCodes == nil, sinkK == nil, tailK == nil else { return }
        (logicalKeyDim, logicalValueDim) = (keyDim, valueDim)
        if keyDim.isMultiple(of: groupSize), valueDim.isMultiple(of: groupSize) { return }
        groupSize = KVCacheGeometry.quantizedGroupSize(keyDim: keyDim, valueDim: valueDim) ?? 32
    }

    private func padToGroupSize(_ tensor: MLXArray) -> MLXArray {
        let dim = tensor.dim(3)
        guard !dim.isMultiple(of: groupSize) else { return tensor }
        let target = ((dim + groupSize - 1) / groupSize) * groupSize
        let copies = (target + dim - 1) / dim
        let repeated = copies == 2 ? MLX.concatenated([tensor, tensor], axis: 3) : MLX.concatenated(Array(repeating: tensor, count: copies), axis: 3)
        return repeated[0..., 0..., 0..., ..<target]
    }

    private func appendQuantizedBlock(keys: MLXArray, values: MLXArray, scaleDType: DType) {
        let incoming = keys.dim(2)
        guard incoming > 0 else { return }
        let prev = isValidRestoredOffset(quantizedCount) ? quantizedCount : 0
        let (end, endOverflow) = prev.addingReportingOverflow(incoming)
        guard !endOverflow, end > 0, end <= Int(Int32.max) else { return }
        let kIn = padToGroupSize(keys.dtype == scaleDType ? keys : keys.asType(scaleDType))
        let vIn = padToGroupSize(values.dtype == scaleDType ? values : values.asType(scaleDType))
        let qk = MLX.quantized(kIn, groupSize: groupSize, bits: bits, mode: mode)
        let qv = MLX.quantized(vIn, groupSize: groupSize, bits: bits, mode: mode)
        let kTriple: PackedTriple = (qk.wq, qk.scales, qk.biases ?? MLXArray.zeros(qk.scales.shape, dtype: qk.scales.dtype))
        let vTriple: PackedTriple = (qv.wq, qv.scales, qv.biases ?? MLXArray.zeros(qv.scales.shape, dtype: qv.scales.dtype))
        ensureCapacity(prev: prev, end: end, kTemplate: kTriple, vTemplate: vTriple)
        writeSlice(range: prev ..< end, kIncoming: kTriple, vIncoming: vTriple)
        quantizedCount = end
    }

    private func isValidRestoredOffset(_ candidate: Int) -> Bool {
        guard candidate >= 0 else { return false }
        let arrays = [kCodes, kScales, kBiases, vCodes, vScales, vBiases].compactMap { $0 }
        return arrays.count == 6 ? arrays.allSatisfy { candidate <= $0.dim(2) } : candidate == 0
    }

    private func isCompatibleGroupSize(_ candidate: Int) -> Bool {
        guard let kc = kCodes, let ks = kScales else { return true }
        return ks.dim(3) > 0 && kc.dim(3) * 8 == ks.dim(3) * candidate
    }

    private static func isFloatScaleDType(_ dtype: DType) -> Bool {
        dtype == .float16 || dtype == .bfloat16 || dtype == .float32
    }

    private static func validatedStateGroupSize(_ tensors: [MLXArray]) -> Int? {
        guard tensors.count == 6, tensors.allSatisfy({ $0.ndim == 4 }) else { return nil }
        let (kc, ks, kb, vc, vs, vb) = (tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5])
        guard kc.dtype == .uint32, vc.dtype == .uint32, ks.dtype == kb.dtype, vs.dtype == vb.dtype,
              isFloatScaleDType(ks.dtype), isFloatScaleDType(vs.dtype), ks.shape == kb.shape, vs.shape == vb.shape
        else { return nil }
        let prefix = [kc.dim(0), kc.dim(1), kc.dim(2)]
        guard prefix.allSatisfy({ $0 > 0 }), tensors.allSatisfy({ [$0.dim(0), $0.dim(1), $0.dim(2)] == prefix && $0.dim(3) > 0 })
        else { return nil }
        let (kLogical, vLogical) = (kc.dim(3) * 8, vc.dim(3) * 8)
        guard kLogical.isMultiple(of: ks.dim(3)), vLogical.isMultiple(of: vs.dim(3)) else { return nil }
        let kGroup = kLogical / ks.dim(3)
        guard kGroup == vLogical / vs.dim(3), KVCacheGeometry.supportedQuantizedGroupSizes.contains(kGroup) else { return nil }
        return kGroup
    }

    private func emptyQuantizedPair(keys: MLXArray, values: MLXArray, scaleDType: DType) -> (QuantizedTuple, QuantizedTuple) {
        let (b, h) = (keys.dim(0), keys.dim(1))
        let kPad = ((keys.dim(3) + groupSize - 1) / groupSize) * groupSize
        let vPad = ((values.dim(3) + groupSize - 1) / groupSize) * groupSize
        return (
            (MLXArray.zeros([b, h, 0, max(1, kPad / 8)], dtype: .uint32), MLXArray.zeros([b, h, 0, max(1, kPad / groupSize)], dtype: scaleDType), MLXArray.zeros([b, h, 0, max(1, kPad / groupSize)], dtype: scaleDType)),
            (MLXArray.zeros([b, h, 0, max(1, vPad / 8)], dtype: .uint32), MLXArray.zeros([b, h, 0, max(1, vPad / groupSize)], dtype: scaleDType), MLXArray.zeros([b, h, 0, max(1, vPad / groupSize)], dtype: scaleDType))
        )
    }

    private func ensureCapacity(prev: Int, end: Int, kTemplate: PackedTriple, vTemplate: PackedTriple) {
        if let kc = kCodes, end <= kc.dim(2) { return }
        let chunks = 1 + (end - 1) / Self.step
        let (roundedCap, capOverflow) = chunks.multipliedReportingOverflow(by: Self.step)
        let cap = capOverflow || roundedCap > Int(Int32.max) ? end : roundedCap
        kCodes = Self.widen(kCodes, used: prev, to: cap, like: kTemplate.codes)
        kScales = Self.widen(kScales, used: prev, to: cap, like: kTemplate.scales)
        kBiases = Self.widen(kBiases, used: prev, to: cap, like: kTemplate.biases)
        vCodes = Self.widen(vCodes, used: prev, to: cap, like: vTemplate.codes)
        vScales = Self.widen(vScales, used: prev, to: cap, like: vTemplate.scales)
        vBiases = Self.widen(vBiases, used: prev, to: cap, like: vTemplate.biases)
    }

    private func writeSlice(range: Range<Int>, kIncoming: PackedTriple, vIncoming: PackedTriple) {
        kCodes![0..., 0..., range, 0...] = kIncoming.codes
        kScales![0..., 0..., range, 0...] = kIncoming.scales
        kBiases![0..., 0..., range, 0...] = kIncoming.biases
        vCodes![0..., 0..., range, 0...] = vIncoming.codes
        vScales![0..., 0..., range, 0...] = vIncoming.scales
        vBiases![0..., 0..., range, 0...] = vIncoming.biases
    }

    private func decodeTuple(_ tuple: QuantizedTuple, logicalDim: Int) -> MLXArray {
        var decoded = MLX.dequantized(tuple.0, scales: tuple.1, biases: tuple.2, groupSize: groupSize, bits: bits, mode: mode)
        if logicalDim > 0, logicalDim < decoded.dim(3) { decoded = decoded[0..., 0..., 0..., ..<logicalDim] }
        return decoded.dtype == storedDType ? decoded : decoded.asType(storedDType)
    }

    private static func widen(_ array: MLXArray?, used: Int, to capacity: Int, like template: MLXArray) -> MLXArray {
        var shape = template.shape
        shape[2] = capacity - used
        let room = MLXArray.zeros(shape, dtype: template.dtype)
        guard let array, used > 0 else { return room }
        return MLX.contiguous(MLX.concatenated([array[0..., 0..., ..<used, 0...], room], axis: 2))
    }
}

extension Inkling2Fermion4BitKVCache {
    private func updateWithZones(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        clearPendingZonedRestore()
        let incoming = keys.dim(2)
        resolveGroupSizeIfEmpty(keyDim: keys.dim(3), valueDim: values.dim(3))
        let emptyFallback = { (MLXArray.zeros(keys.shape, dtype: self.storedDType), MLXArray.zeros(values.shape, dtype: self.storedDType)) }
        guard incoming > 0 else {
            if offset == 0 { storedDType = keys.dtype }
            return assembleZonedDequantized() ?? emptyFallback()
        }
        let (end, overflow) = offset.addingReportingOverflow(incoming)
        guard !overflow, end > 0, end <= Int(Int32.max) else { return assembleZonedDequantized() ?? emptyFallback() }
        storedDType = keys.dtype
        let takeSink = min(max(0, sinkTokens - sinkCount), incoming)
        if takeSink > 0 {
            let (sk, sv) = (keys[0..., 0..., ..<takeSink, 0...], values[0..., 0..., ..<takeSink, 0...])
            sinkK = sinkK.map { MLX.contiguous(MLX.concatenated([$0, sk], axis: 2)) } ?? MLX.contiguous(sk)
            sinkV = sinkV.map { MLX.contiguous(MLX.concatenated([$0, sv], axis: 2)) } ?? MLX.contiguous(sv)
        }
        if incoming > takeSink {
            let remK = takeSink > 0 ? keys[0..., 0..., takeSink..., 0...] : keys
            let remV = takeSink > 0 ? values[0..., 0..., takeSink..., 0...] : values
            ingestAfterSink(keys: remK, values: remV)
        }
        offset = sinkCount + quantizedCount + hotTailCount
        return assembleZonedDequantized() ?? emptyFallback()
    }

    private func ingestAfterSink(keys: MLXArray, values: MLXArray) {
        let scaleDType: DType = keys.dtype == .bfloat16 ? .bfloat16 : .float16
        guard hotTailTokens > 0 else { appendQuantizedBlock(keys: keys, values: values, scaleDType: scaleDType); return }
        let combK = tailK.map { MLX.concatenated([$0, keys], axis: 2) } ?? keys
        let combV = tailV.map { MLX.concatenated([$0, values], axis: 2) } ?? values
        let total = combK.dim(2)
        if total > hotTailTokens {
            let spill = total - hotTailTokens
            appendQuantizedBlock(keys: combK[0..., 0..., ..<spill, 0...], values: combV[0..., 0..., ..<spill, 0...], scaleDType: scaleDType)
            (tailK, tailV) = (MLX.contiguous(combK[0..., 0..., spill..., 0...]), MLX.contiguous(combV[0..., 0..., spill..., 0...]))
        } else {
            (tailK, tailV) = (MLX.contiguous(combK), MLX.contiguous(combV))
        }
    }

    private func assembleZonedDequantized() -> (MLXArray, MLXArray)? {
        var (kParts, vParts) = ([MLXArray](), [MLXArray]())
        if let sk = sinkK, let sv = sinkV, sk.dim(2) > 0 {
            kParts.append(sk.dtype == storedDType ? sk : sk.asType(storedDType))
            vParts.append(sv.dtype == storedDType ? sv : sv.asType(storedDType))
        }
        if let (qk, qv) = getQuantizedState() {
            kParts.append(decodeTuple(qk, logicalDim: logicalKeyDim))
            vParts.append(decodeTuple(qv, logicalDim: logicalValueDim))
        }
        if let tk = tailK, let tv = tailV, tk.dim(2) > 0 {
            kParts.append(tk.dtype == storedDType ? tk : tk.asType(storedDType))
            vParts.append(tv.dtype == storedDType ? tv : tv.asType(storedDType))
        }
        guard !kParts.isEmpty else { return nil }
        return kParts.count == 1 ? (kParts[0], vParts[0]) : (MLX.concatenated(kParts, axis: 2), MLX.concatenated(vParts, axis: 2))
    }

    private func trimPair(_ k: inout MLXArray?, _ v: inout MLXArray?, remaining: Int) -> Int {
        guard remaining > 0, let curK = k, let curV = v else { return remaining }
        let drop = min(remaining, curK.dim(2))
        let keep = curK.dim(2) - drop
        (k, v) = keep == 0 ? (nil, nil) : (MLX.contiguous(curK[0..., 0..., ..<keep, 0...]), MLX.contiguous(curV[0..., 0..., ..<keep, 0...]))
        return remaining - drop
    }

    private func trimQuantized(_ remaining: Int) -> Int {
        guard remaining > 0, quantizedCount > 0 else { return remaining }
        let drop = min(remaining, quantizedCount)
        quantizedCount -= drop
        if quantizedCount == 0 { (kCodes, kScales, kBiases, vCodes, vScales, vBiases) = (nil, nil, nil, nil, nil, nil) }
        return remaining - drop
    }
}

extension Inkling2Fermion4BitKVCache {
    private struct ParsedZonedMeta { let offset, groupSize: Int; let dtype: DType; let sinkCount, quantCount, tailCount: Int }

    private static func parseDTypeTag(_ tag: String) -> DType? {
        if tag == "f32" { return .float32 }
        if tag == "bf16" { return .bfloat16 }
        if tag == "f16" { return .float16 }
        return nil
    }

    private func exportState() -> [MLXArray] {
        guard offset > 0 else { return [] }
        var out: [MLXArray] = []
        if hasUnquantizedZones, let sk = sinkK, let sv = sinkV, sk.dim(2) > 0 { out.append(contentsOf: [sk, sv]) }
        if let (qk, qv) = getQuantizedState(), let kb = qk.2, let vb = qv.2 { out.append(contentsOf: [qk.0, qk.1, kb, qv.0, qv.1, vb]) }
        if hasUnquantizedZones, let tk = tailK, let tv = tailV, tk.dim(2) > 0 { out.append(contentsOf: [tk, tv]) }
        return out
    }

    private func exportMetaState() -> [String] {
        let tag = storedDType == .float32 ? "f32" : (storedDType == .bfloat16 ? "bf16" : "f16")
        guard hasUnquantizedZones else { return [String(offset), String(groupSize), tag] }
        return ["z2", String(offset), String(groupSize), tag, String(sinkCount), String(quantizedCount), String(hotTailCount)]
    }

    private func importState(_ newValue: [MLXArray]) {
        guard !hasUnquantizedZones else { importZonedState(newValue); return }
        guard let inferredGroup = Self.validatedStateGroupSize(newValue) else { resetToEmpty(); return }
        (kCodes, kScales, kBiases) = (MLX.contiguous(newValue[0]), MLX.contiguous(newValue[1]), MLX.contiguous(newValue[2]))
        (vCodes, vScales, vBiases) = (MLX.contiguous(newValue[3]), MLX.contiguous(newValue[4]), MLX.contiguous(newValue[5]))
        (groupSize, quantizedCount, offset) = (inferredGroup, newValue[0].dim(2), newValue[0].dim(2))
        (logicalKeyDim, logicalValueDim) = (newValue[0].dim(3) * 8, newValue[3].dim(3) * 8)
    }

    private func importMetaState(_ newValue: [String]) {
        guard !hasUnquantizedZones else { importZonedMeta(newValue); return }
        guard newValue.count == 3, let count = Int(newValue[0]), (0 ... Int(Int32.max)).contains(count),
              kCodes == nil || count <= offset,
              let group = Int(newValue[1]), KVCacheGeometry.supportedQuantizedGroupSizes.contains(group),
              isCompatibleGroupSize(group), let dt = Self.parseDTypeTag(newValue[2]) else { return }
        (storedDType, groupSize) = (dt, group)
        if count < offset { trim(offset - count) }
    }

    private func importZonedState(_ newValue: [MLXArray]) {
        if newValue.isEmpty { clearPendingZonedRestore(); resetToEmpty(); return }
        if let meta = pendingZonedMeta, let parsed = parseZonedMeta(meta) { pendingZonedMeta = nil; _ = tryCommitZoned(tensors: newValue, meta: parsed); return }
        pendingZonedState = newValue
    }

    private func importZonedMeta(_ newValue: [String]) {
        guard let parsed = parseZonedMeta(newValue) else { clearPendingZonedRestore(); return }
        pendingZonedMeta = nil
        if let staged = pendingZonedState { pendingZonedState = nil; _ = tryCommitZoned(tensors: staged, meta: parsed); return }
        if parsed.offset == 0 { (storedDType, groupSize) = (parsed.dtype, parsed.groupSize); resetToEmpty(); return }
        pendingZonedMeta = newValue
    }

    private func parseZonedMeta(_ raw: [String]) -> ParsedZonedMeta? {
        guard raw.count == 7, raw[0] == "z2", let off = Int(raw[1]), (0 ... Int(Int32.max)).contains(off),
              let grp = Int(raw[2]), KVCacheGeometry.supportedQuantizedGroupSizes.contains(grp), let dt = Self.parseDTypeTag(raw[3]),
              let sc = Int(raw[4]), (0 ... min(sinkTokens, off)).contains(sc),
              let qc = Int(raw[5]), (0 ... off - sc).contains(qc),
              let tc = Int(raw[6]), (0 ... hotTailTokens).contains(tc), tc == off - sc - qc else { return nil }
        return ParsedZonedMeta(offset: off, groupSize: grp, dtype: dt, sinkCount: sc, quantCount: qc, tailCount: tc)
    }

    private static func validateFloatPair(_ k: MLXArray, _ v: MLXArray, expectedCount: Int) -> (MLXArray, MLXArray)? {
        guard k.ndim == 4, v.ndim == 4, k.dim(2) == expectedCount, v.dim(2) == expectedCount,
              k.dim(0) > 0, k.dim(1) > 0, k.dim(0) == v.dim(0), k.dim(1) == v.dim(1), k.dim(3) > 0, v.dim(3) > 0,
              isFloatScaleDType(k.dtype), isFloatScaleDType(v.dtype) else { return nil }
        return (MLX.contiguous(k), MLX.contiguous(v))
    }

    private struct ZonedPayload { let sink: (MLXArray, MLXArray)?; let quant: [MLXArray]?; let tail: (MLXArray, MLXArray)? }

    private func parseZonedPayload(_ tensors: [MLXArray], meta: ParsedZonedMeta) -> ZonedPayload? {
        let expected = (meta.sinkCount > 0 ? 2 : 0) + (meta.quantCount > 0 ? 6 : 0) + (meta.tailCount > 0 ? 2 : 0)
        guard tensors.count == expected else { return nil }
        var (idx, newSink, newQuant, newTail) = (0, Optional<(MLXArray, MLXArray)>.none, Optional<[MLXArray]>.none, Optional<(MLXArray, MLXArray)>.none)
        if meta.sinkCount > 0 {
            guard let pair = Self.validateFloatPair(tensors[idx], tensors[idx + 1], expectedCount: meta.sinkCount) else { return nil }
            newSink = pair; idx += 2
        }
        if meta.quantCount > 0 {
            let slice = Array(tensors[idx ..< (idx + 6)])
            guard Self.validatedStateGroupSize(slice) == meta.groupSize, slice[0].dim(2) == meta.quantCount else { return nil }
            newQuant = slice.map { MLX.contiguous($0) }; idx += 6
        }
        if meta.tailCount > 0 {
            guard let pair = Self.validateFloatPair(tensors[idx], tensors[idx + 1], expectedCount: meta.tailCount) else { return nil }
            newTail = pair
        }
        let samples = [newSink?.0, newQuant?.first, newTail?.0].compactMap { $0 }
        if let first = samples.first, !samples.allSatisfy({ $0.dim(0) == first.dim(0) && $0.dim(1) == first.dim(1) }) { return nil }
        if let s = newSink, let t = newTail, s.0.dim(3) != t.0.dim(3) || s.1.dim(3) != t.1.dim(3) { return nil }
        return ZonedPayload(sink: newSink, quant: newQuant, tail: newTail)
    }

    private func tryCommitZoned(tensors: [MLXArray], meta: ParsedZonedMeta) -> Bool {
        guard let payload = parseZonedPayload(tensors, meta: meta) else { return false }
        if let q = payload.quant, let dense = payload.sink ?? payload.tail {
            let group = meta.groupSize
            guard 1 + (dense.0.dim(3) - 1) / group == q[1].dim(3),
                  1 + (dense.1.dim(3) - 1) / group == q[4].dim(3) else { return false }
        }
        resetToEmpty()
        (sinkK, sinkV, tailK, tailV) = (payload.sink?.0, payload.sink?.1, payload.tail?.0, payload.tail?.1)
        if let q = payload.quant { (kCodes, kScales, kBiases, vCodes, vScales, vBiases) = (q[0], q[1], q[2], q[3], q[4], q[5]) }
        (groupSize, storedDType, quantizedCount, offset) = (meta.groupSize, meta.dtype, meta.quantCount, meta.offset)
        logicalKeyDim = payload.sink?.0.dim(3) ?? payload.tail?.0.dim(3) ?? (payload.quant.map { $0[0].dim(3) * 8 } ?? 0)
        logicalValueDim = payload.sink?.1.dim(3) ?? payload.tail?.1.dim(3) ?? (payload.quant.map { $0[3].dim(3) * 8 } ?? 0)
        return true
    }
}

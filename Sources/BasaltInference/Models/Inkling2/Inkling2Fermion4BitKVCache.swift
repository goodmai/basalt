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
    public private(set) var groupSize: Int
    public private(set) var offset: Int = 0
    private var kCodes: MLXArray?
    private var kScales: MLXArray?
    private var kBiases: MLXArray?
    private var vCodes: MLXArray?
    private var vScales: MLXArray?
    private var vBiases: MLXArray?
    private var storedDType: DType = .float16

    public init(groupSize: Int = 64) {
        self.groupSize = Self.validatedGroupSize(groupSize)
    }

    public var maxSize: Int? { nil }
    public var isTrimmable: Bool { true }
    public func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && positions <= Int(Int32.max) - offset
    }

    public func innerState() -> [MLXArray] {
        [kCodes, kScales, kBiases, vCodes, vScales, vBiases].compactMap { $0 }
    }

    public var allocatedByteCount: Int {
        innerState().reduce(0) { $0 + $1.nbytes }
    }

    public var activeByteCount: Int {
        guard offset > 0 else { return 0 }
        return innerState().reduce(0) { total, array in
            total + array.dim(0) * array.dim(1) * offset * array.dim(3) * array.itemSize
        }
    }

    public var state: [MLXArray] {
        get {
            guard offset > 0,
                  let kc = kCodes, let ks = kScales, let kb = kBiases,
                  let vc = vCodes, let vs = vScales, let vb = vBiases
            else { return [] }
            return [
                kc[0..., 0..., ..<offset, 0...], ks[0..., 0..., ..<offset, 0...], kb[0..., 0..., ..<offset, 0...],
                vc[0..., 0..., ..<offset, 0...], vs[0..., 0..., ..<offset, 0...], vb[0..., 0..., ..<offset, 0...],
            ]
        }
        set {
            guard let inferredGroup = Self.validatedStateGroupSize(newValue) else {
                resetToEmpty()
                return
            }
            kCodes = MLX.contiguous(newValue[0])
            kScales = MLX.contiguous(newValue[1])
            kBiases = MLX.contiguous(newValue[2])
            vCodes = MLX.contiguous(newValue[3])
            vScales = MLX.contiguous(newValue[4])
            vBiases = MLX.contiguous(newValue[5])
            groupSize = inferredGroup
            offset = newValue[0].dim(2)
        }
    }

    public var metaState: [String] {
        get {
            let tag = storedDType == .float32 ? "f32" : (storedDType == .bfloat16 ? "bf16" : "f16")
            return [String(offset), String(groupSize), tag]
        }
        set {
            guard newValue.count == 3, let count = Int(newValue[0]), (0 ... Int(Int32.max)).contains(count),
                  kCodes == nil || count <= offset,
                  let group = Int(newValue[1]), KVCacheGeometry.supportedQuantizedGroupSizes.contains(group),
                  isCompatibleGroupSize(group) else { return }
            switch newValue[2] {
            case "f32": storedDType = .float32
            case "bf16": storedDType = .bfloat16
            case "f16": storedDType = .float16
            default: return
            }
            groupSize = group
            if count < offset { trim(offset - count) }
        }
    }

    public func getQuantizedState() -> (QuantizedTuple, QuantizedTuple)? {
        guard offset > 0,
              let kc = kCodes, let ks = kScales, let kb = kBiases,
              let vc = vCodes, let vs = vScales, let vb = vBiases
        else { return nil }
        return (
            (kc[0..., 0..., ..<offset, 0...], ks[0..., 0..., ..<offset, 0...], kb[0..., 0..., ..<offset, 0...]),
            (vc[0..., 0..., ..<offset, 0...], vs[0..., 0..., ..<offset, 0...], vb[0..., 0..., ..<offset, 0...])
        )
    }

    public func dequantizedState() -> (MLXArray, MLXArray)? {
        guard let (qk, qv) = getQuantizedState() else { return nil }
        return (decodeTuple(qk), decodeTuple(qv))
    }

    public func updateQuantized(keys: MLXArray, values: MLXArray) -> (QuantizedTuple, QuantizedTuple) {
        let incoming = keys.dim(2)
        resolveGroupSizeIfEmpty(keyDim: keys.dim(3), valueDim: values.dim(3))
        let scaleDType: DType = keys.dtype == .bfloat16 ? .bfloat16 : .float16
        guard incoming > 0 else {
            if offset == 0 { storedDType = keys.dtype }
            return getQuantizedState() ?? emptyQuantizedPair(keys: keys, values: values, scaleDType: scaleDType)
        }
        let prev = isValidRestoredOffset(offset) ? offset : 0
        let (end, endOverflow) = prev.addingReportingOverflow(incoming)
        guard !endOverflow, end > 0, end <= Int(Int32.max) else {
            return getQuantizedState() ?? emptyQuantizedPair(keys: keys, values: values, scaleDType: scaleDType)
        }
        storedDType = keys.dtype
        let kIn = keys.dtype == scaleDType ? keys : keys.asType(scaleDType)
        let vIn = values.dtype == scaleDType ? values : values.asType(scaleDType)
        let qk = MLX.quantized(kIn, groupSize: groupSize, bits: bits, mode: mode)
        let qv = MLX.quantized(vIn, groupSize: groupSize, bits: bits, mode: mode)
        let kTriple: PackedTriple = (qk.wq, qk.scales, qk.biases ?? MLXArray.zeros(qk.scales.shape, dtype: qk.scales.dtype))
        let vTriple: PackedTriple = (qv.wq, qv.scales, qv.biases ?? MLXArray.zeros(qv.scales.shape, dtype: qv.scales.dtype))
        ensureCapacity(prev: prev, end: end, kTemplate: kTriple, vTemplate: vTriple)
        writeSlice(range: prev ..< end, kIncoming: kTriple, vIncoming: vTriple)
        offset = end
        return getQuantizedState() ?? ((kTriple.codes, kTriple.scales, kTriple.biases), (vTriple.codes, vTriple.scales, vTriple.biases))
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let (qk, qv) = updateQuantized(keys: keys, values: values)
        guard offset > 0 else {
            return (MLXArray.zeros(keys.shape, dtype: storedDType), MLXArray.zeros(values.shape, dtype: storedDType))
        }
        return (decodeTuple(qk), decodeTuple(qv))
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        guard n > 0, offset > 0, kCodes != nil, vCodes != nil else { return 0 }
        let removed = min(n, offset)
        let keep = offset - removed
        if keep == 0 { resetToEmpty() } else { offset = keep }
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
        let copied = Inkling2Fermion4BitKVCache(groupSize: groupSize)
        copied.state = state
        copied.metaState = metaState
        return copied
    }
}

extension Inkling2Fermion4BitKVCache {
    private typealias PackedTriple = (codes: MLXArray, scales: MLXArray, biases: MLXArray)

    private static func validatedGroupSize(_ requested: Int) -> Int {
        KVCacheGeometry.supportedQuantizedGroupSizes.contains(requested) ? requested : KVCacheGeometry.defaultQuantizedGroupSize
    }

    private func resetToEmpty() {
        (kCodes, kScales, kBiases, vCodes, vScales, vBiases, offset) = (nil, nil, nil, nil, nil, nil, 0)
    }

    private func resolveGroupSizeIfEmpty(keyDim: Int, valueDim: Int) {
        guard offset == 0, kCodes == nil, vCodes == nil else { return }
        if keyDim.isMultiple(of: groupSize), valueDim.isMultiple(of: groupSize) { return }
        if let resolved = KVCacheGeometry.quantizedGroupSize(keyDim: keyDim, valueDim: valueDim) {
            groupSize = resolved
        }
    }

    private func isValidRestoredOffset(_ candidate: Int) -> Bool {
        guard candidate >= 0 else { return false }
        let arrays = innerState()
        guard arrays.count == 6 else { return candidate == 0 }
        return arrays.allSatisfy { candidate <= $0.dim(2) }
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
        guard kc.dtype == .uint32, vc.dtype == .uint32,
              ks.dtype == kb.dtype, vs.dtype == vb.dtype,
              isFloatScaleDType(ks.dtype), isFloatScaleDType(vs.dtype),
              ks.shape == kb.shape, vs.shape == vb.shape
        else { return nil }
        let prefix = [kc.dim(0), kc.dim(1), kc.dim(2)]
        guard prefix.allSatisfy({ $0 > 0 }),
              tensors.allSatisfy({ [$0.dim(0), $0.dim(1), $0.dim(2)] == prefix && $0.dim(3) > 0 })
        else { return nil }
        let (kLogical, vLogical) = (kc.dim(3) * 8, vc.dim(3) * 8)
        guard kLogical.isMultiple(of: ks.dim(3)), vLogical.isMultiple(of: vs.dim(3)) else { return nil }
        let kGroup = kLogical / ks.dim(3)
        guard kGroup == vLogical / vs.dim(3), KVCacheGeometry.supportedQuantizedGroupSizes.contains(kGroup) else { return nil }
        return kGroup
    }

    private func emptyQuantizedPair(keys: MLXArray, values: MLXArray, scaleDType: DType) -> (QuantizedTuple, QuantizedTuple) {
        let (b, h) = (keys.dim(0), keys.dim(1))
        let kCodeDim = max(1, keys.dim(3) / 8)
        let vCodeDim = max(1, values.dim(3) / 8)
        let kGroupDim = max(1, keys.dim(3) / groupSize)
        let vGroupDim = max(1, values.dim(3) / groupSize)
        return (
            (MLXArray.zeros([b, h, 0, kCodeDim], dtype: .uint32), MLXArray.zeros([b, h, 0, kGroupDim], dtype: scaleDType), MLXArray.zeros([b, h, 0, kGroupDim], dtype: scaleDType)),
            (MLXArray.zeros([b, h, 0, vCodeDim], dtype: .uint32), MLXArray.zeros([b, h, 0, vGroupDim], dtype: scaleDType), MLXArray.zeros([b, h, 0, vGroupDim], dtype: scaleDType))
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

    private func decodeTuple(_ tuple: QuantizedTuple) -> MLXArray {
        let decoded = MLX.dequantized(tuple.0, scales: tuple.1, biases: tuple.2, groupSize: groupSize, bits: bits, mode: mode)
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

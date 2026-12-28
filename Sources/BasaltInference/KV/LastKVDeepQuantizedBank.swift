import BasaltCore
import MLX

fileprivate struct LastKVDeepPackedBuffer {
    var codes: MLXArray
    var scales: MLXArray
    var biases: MLXArray

    mutating func write(_ incoming: Self, at range: Range<Int>) {
        codes[0..., 0..., range, 0...] = incoming.codes
        scales[0..., 0..., range, 0...] = incoming.scales
        biases[0..., 0..., range, 0...] = incoming.biases
    }

    func slice(_ range: Range<Int>) -> LastKVDeepQuantizedBank.QuantizedTensor {
        LastKVDeepQuantizedBank.QuantizedTensor(
            codes: codes[0..., 0..., range, 0...],
            scales: scales[0..., 0..., range, 0...],
            biases: biases[0..., 0..., range, 0...]
        )
    }

    func contiguousSlice(_ range: Range<Int>) -> Self {
        Self(
            codes: MLX.contiguous(codes[0..., 0..., range, 0...]),
            scales: MLX.contiguous(scales[0..., 0..., range, 0...]),
            biases: MLX.contiguous(biases[0..., 0..., range, 0...])
        )
    }

    func take(beamIndices: MLXArray) -> Self {
        Self(
            codes: codes.take(beamIndices, axis: 0),
            scales: scales.take(beamIndices, axis: 0),
            biases: biases.take(beamIndices, axis: 0)
        )
    }
}

public final class LastKVDeepQuantizedBank {
    public static let supportedFloatDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    public let spec: LastKVDeepQuantSpec
    public let chunkSize: Int
    public let capacityStepTokens: Int
    public let expectedHeadDim: Int?
    public private(set) var tokenCount: Int = 0
    public private(set) var sourceDType: DType?
    public private(set) var storageDType: DType?

    private var keyBuffer: LastKVDeepPackedBuffer?
    private var valueBuffer: LastKVDeepPackedBuffer?
    private var batchSize: Int = 0
    private var kvHeads: Int = 0
    private var keyHeadDim: Int = 0
    private var valueHeadDim: Int = 0

    public var bits: Int { spec.bits }
    public var groupSize: Int { spec.groupSize }
    public var isEmpty: Bool { tokenCount == 0 }
    public var capacityTokens: Int { keyBuffer?.codes.dim(2) ?? 0 }
    public var committedChunkCount: Int { tokenCount / chunkSize }

    public var liveByteCount: ByteCount {
        guard tokenCount > 0, let kb = keyBuffer, let vb = valueBuffer else { return .zero }
        let arrays = [kb.codes, kb.scales, kb.biases, vb.codes, vb.scales, vb.biases]
        var total: Int128 = 0
        for array in arrays {
            total += Int128(array.dim(0)) * Int128(array.dim(1)) * Int128(tokenCount)
                * Int128(array.dim(3)) * Int128(array.itemSize)
        }
        return ByteCount(Int64(clamping: total))
    }

    public var reservedByteCount: ByteCount {
        let arrays = innerState()
        guard !arrays.isEmpty else { return .zero }
        var total: Int128 = 0
        for array in arrays {
            total += Int128(array.nbytes)
        }
        return ByteCount(Int64(clamping: total))
    }

    private init(
        uncheckedSpec: LastKVDeepQuantSpec,
        chunkSize: Int,
        capacityStepTokens: Int,
        expectedHeadDim: Int?
    ) {
        self.spec = uncheckedSpec
        self.chunkSize = chunkSize
        self.capacityStepTokens = capacityStepTokens
        self.expectedHeadDim = expectedHeadDim
    }

    public init(
        spec: LastKVDeepQuantSpec,
        chunkSize: Int,
        headDim: Int? = nil,
        capacityStepChunks: Int = 1
    ) throws(BasaltError) {
        guard (1 ... Int(Int32.max)).contains(chunkSize) else {
            throw .invalidRequestStructure(details: "LastKV deep bank chunkSize must be in 1...\(Int(Int32.max))")
        }
        guard capacityStepChunks >= 1 else {
            throw .invalidRequestStructure(details: "LastKV deep bank capacityStepChunks must be positive")
        }
        let (step, overflow) = capacityStepChunks.multipliedReportingOverflow(by: chunkSize)
        guard !overflow, step <= Int(Int32.max) else {
            throw .invalidRequestStructure(details: "LastKV deep bank capacityStepTokens overflows Int32")
        }
        if let headDim {
            try spec.validateHeadDim(headDim)
        }
        self.spec = spec
        self.chunkSize = chunkSize
        self.capacityStepTokens = step
        self.expectedHeadDim = headDim
    }
}

extension LastKVDeepQuantizedBank {
    public convenience init(
        bits: Int = LastKVDeepQuantSpec.defaultBits,
        groupSize: Int = LastKVDeepQuantSpec.defaultGroupSize,
        chunkSize: Int,
        headDim: Int? = nil,
        capacityStepChunks: Int = 1
    ) throws(BasaltError) {
        let validatedSpec = try LastKVDeepQuantSpec(bits: bits, groupSize: groupSize)
        try self.init(
            spec: validatedSpec,
            chunkSize: chunkSize,
            headDim: headDim,
            capacityStepChunks: capacityStepChunks
        )
    }

    public convenience init(
        configuration: LastKVConfiguration,
        bits: Int = LastKVDeepQuantSpec.defaultBits,
        groupSize: Int = LastKVDeepQuantSpec.defaultGroupSize,
        capacityStepChunks: Int = 1
    ) throws(BasaltError) {
        let validatedSpec = try LastKVDeepQuantSpec(bits: bits, groupSize: groupSize)
        try self.init(
            spec: validatedSpec,
            chunkSize: configuration.chunkSize,
            headDim: configuration.headDim,
            capacityStepChunks: capacityStepChunks
        )
    }
}

extension LastKVDeepQuantizedBank {
    public struct QuantizedTensor {
        public let codes: MLXArray
        public let scales: MLXArray
        public let biases: MLXArray

        public var tokenCount: Int { codes.dim(2) }
        public var nbytes: Int64 { Int64(codes.nbytes) + Int64(scales.nbytes) + Int64(biases.nbytes) }
    }
}

extension LastKVDeepQuantizedBank {

    public func appendChunk(keys: MLXArray, values: MLXArray) throws(BasaltError) {
        let incomingDType = try validateChunkShapeAndDType(keys: keys, values: values)
        try validateChunkCompatibility(keys: keys, values: values)
        let scaleDType: DType = incomingDType == .bfloat16 ? .bfloat16 : .float16
        let packedKeys = try quantizeTensor(keys, scaleDType: scaleDType)
        let packedValues = try quantizeTensor(values, scaleDType: scaleDType)
        let start = tokenCount
        let end = start + chunkSize
        if var kb = keyBuffer, var vb = valueBuffer, end <= kb.codes.dim(2) {
            kb.write(packedKeys, at: start ..< end)
            vb.write(packedValues, at: start ..< end)
            keyBuffer = kb
            valueBuffer = vb
        } else {
            let cap = try nextCapacity(for: end)
            keyBuffer = Self.growBuffer(keyBuffer, used: start, incoming: packedKeys, capacity: cap)
            valueBuffer = Self.growBuffer(valueBuffer, used: start, incoming: packedValues, capacity: cap)
        }
        if start == 0 {
            batchSize = keys.dim(0)
            kvHeads = keys.dim(1)
            keyHeadDim = keys.dim(3)
            valueHeadDim = values.dim(3)
            sourceDType = incomingDType
            storageDType = scaleDType
        }
        tokenCount = end
    }

    public func quantizedSlice(
        range: Range<Int>
    ) throws(BasaltError) -> (keys: QuantizedTensor, values: QuantizedTensor) {
        guard let kb = keyBuffer, let vb = valueBuffer, tokenCount > 0 else {
            throw .invalidRequestStructure(details: "LastKV deep bank is empty and cannot be sliced")
        }
        guard range.lowerBound >= 0, range.upperBound <= tokenCount else {
            throw .invalidRequestStructure(details: "LastKV deep slice \(range) is outside 0..<\(tokenCount)")
        }
        return (keys: kb.slice(range), values: vb.slice(range))
    }

    public func dequantizedSlice(
        range: Range<Int>,
        dtype: DType? = nil
    ) throws(BasaltError) -> (keys: MLXArray, values: MLXArray) {
        let outDType = try resolveOutputDType(dtype)
        guard let kb = keyBuffer, let vb = valueBuffer, tokenCount > 0 else {
            throw .invalidRequestStructure(details: "LastKV deep bank is empty and cannot be dequantized")
        }
        guard range.lowerBound >= 0, range.upperBound <= tokenCount else {
            throw .invalidRequestStructure(details: "LastKV deep slice \(range) is outside 0..<\(tokenCount)")
        }
        if range.isEmpty {
            return (
                keys: MLXArray.zeros([batchSize, kvHeads, 0, keyHeadDim], dtype: outDType),
                values: MLXArray.zeros([batchSize, kvHeads, 0, valueHeadDim], dtype: outDType)
            )
        }
        let kSlice = kb.slice(range)
        let vSlice = vb.slice(range)
        let decodedK = MLX.dequantized(
            kSlice.codes,
            scales: kSlice.scales,
            biases: kSlice.biases,
            groupSize: spec.groupSize,
            bits: spec.bits,
            mode: .affine,
            dtype: outDType
        )
        let decodedV = MLX.dequantized(
            vSlice.codes,
            scales: vSlice.scales,
            biases: vSlice.biases,
            groupSize: spec.groupSize,
            bits: spec.bits,
            mode: .affine,
            dtype: outDType
        )
        return (keys: decodedK, values: decodedV)
    }

    public func olderDeepDequantized(
        dtype: DType? = nil
    ) throws(BasaltError) -> (keys: MLXArray, values: MLXArray)? {
        if let dtype {
            _ = try validateRequestedDType(dtype)
        }
        guard tokenCount > chunkSize else { return nil }
        return try dequantizedSlice(range: 0 ..< (tokenCount - chunkSize), dtype: dtype)
    }

    public func previousDeepDequantized(
        dtype: DType? = nil
    ) throws(BasaltError) -> (keys: MLXArray, values: MLXArray)? {
        if let dtype {
            _ = try validateRequestedDType(dtype)
        }
        guard tokenCount >= chunkSize else { return nil }
        return try dequantizedSlice(range: (tokenCount - chunkSize) ..< tokenCount, dtype: dtype)
    }
}

extension LastKVDeepQuantizedBank {
    @discardableResult
    public func trim(to targetTokens: Int, compact: Bool = false) throws(BasaltError) -> Int {
        guard (0 ... tokenCount).contains(targetTokens) else {
            throw .invalidRequestStructure(
                details: "LastKV deep bank trim target \(targetTokens) must be in 0...\(tokenCount)"
            )
        }
        let removed = tokenCount - targetTokens
        if targetTokens == 0 {
            resetToEmpty()
            return removed
        }
        tokenCount = targetTokens
        if compact {
            compactStorage()
        }
        return removed
    }

    public func compact() {
        guard tokenCount > 0 else {
            resetToEmpty()
            return
        }
        compactStorage()
    }

    public func reorder(beamIndices: MLXArray) throws(BasaltError) {
        guard beamIndices.ndim == 1, beamIndices.size > 0, beamIndices.dtype.isInteger else {
            throw .invalidRequestStructure(details: "LastKV deep bank beam indices must be a non-empty 1D integer vector")
        }
        guard tokenCount > 0, let kb = keyBuffer, let vb = valueBuffer else { return }
        let batch = Int64(batchSize)
        guard beamIndices.asArray(Int64.self).allSatisfy({ (0 ..< batch).contains($0) }) else {
            throw .invalidRequestStructure(details: "LastKV deep bank beam index out of 0..<\(batchSize)")
        }
        keyBuffer = kb.take(beamIndices: beamIndices)
        valueBuffer = vb.take(beamIndices: beamIndices)
        batchSize = beamIndices.dim(0)
    }

    public func innerState() -> [MLXArray] {
        guard let kb = keyBuffer, let vb = valueBuffer else { return [] }
        return [kb.codes, kb.scales, kb.biases, vb.codes, vb.scales, vb.biases]
    }

    public func copy() -> LastKVDeepQuantizedBank {
        let cloned = LastKVDeepQuantizedBank(
            uncheckedSpec: spec,
            chunkSize: chunkSize,
            capacityStepTokens: capacityStepTokens,
            expectedHeadDim: expectedHeadDim
        )
        guard tokenCount > 0, let kb = keyBuffer, let vb = valueBuffer else { return cloned }
        let liveRange = 0 ..< tokenCount
        cloned.keyBuffer = kb.contiguousSlice(liveRange)
        cloned.valueBuffer = vb.contiguousSlice(liveRange)
        cloned.tokenCount = tokenCount
        cloned.batchSize = batchSize
        cloned.kvHeads = kvHeads
        cloned.keyHeadDim = keyHeadDim
        cloned.valueHeadDim = valueHeadDim
        cloned.sourceDType = sourceDType
        cloned.storageDType = storageDType
        return cloned
    }
}

private extension LastKVDeepQuantizedBank {
    func validateRequestedDType(_ dtype: DType) throws(BasaltError) -> DType {
        guard Self.supportedFloatDTypes.contains(dtype) else {
            throw .invalidRequestStructure(details: "LastKV deep bank supports only float16, bfloat16, or float32")
        }
        return dtype
    }

    func resolveOutputDType(_ dtype: DType?) throws(BasaltError) -> DType {
        if let dtype {
            return try validateRequestedDType(dtype)
        }
        guard let inferred = sourceDType ?? storageDType else {
            throw .invalidRequestStructure(details: "LastKV deep bank is empty and has no inferred dtype")
        }
        return inferred
    }

    func validateChunkShapeAndDType(keys: MLXArray, values: MLXArray) throws(BasaltError) -> DType {
        guard keys.ndim == 4, values.ndim == 4 else {
            throw .invalidRequestStructure(details: "LastKV deep bank expects rank-4 [B, H_kv, C, D] tensors")
        }
        guard keys.dtype == values.dtype, Self.supportedFloatDTypes.contains(keys.dtype) else {
            throw .invalidRequestStructure(details: "LastKV deep bank keys and values must share a real float16/bfloat16/float32 dtype")
        }
        let sharedShape = keys.dim(0) == values.dim(0) && keys.dim(1) == values.dim(1)
        guard sharedShape, keys.dim(0) > 0, keys.dim(1) > 0,
              keys.dim(2) == chunkSize, values.dim(2) == chunkSize else {
            throw .invalidRequestStructure(
                details: "LastKV deep bank chunk must have matching batch/heads and sequence length \(chunkSize)"
            )
        }
        try spec.validateHeadDim(keys.dim(3))
        try spec.validateHeadDim(values.dim(3))
        return keys.dtype
    }

    func validateChunkCompatibility(keys: MLXArray, values: MLXArray) throws(BasaltError) {
        if let expectedHeadDim {
            guard keys.dim(3) == expectedHeadDim, values.dim(3) == expectedHeadDim else {
                throw .invalidRequestStructure(details: "LastKV deep bank expected headDim \(expectedHeadDim)")
            }
        }
        guard tokenCount <= Int(Int32.max) - chunkSize else {
            throw .invalidRequestStructure(details: "LastKV deep bank sequence length exceeds Int32.max")
        }
        guard tokenCount > 0 else { return }
        let matchesGeometry = keys.dim(0) == batchSize && keys.dim(1) == kvHeads
            && keys.dim(3) == keyHeadDim && values.dim(3) == valueHeadDim
        guard matchesGeometry, keys.dtype == sourceDType else {
            throw .invalidRequestStructure(details: "LastKV deep bank chunk geometry or dtype mismatches committed history")
        }
    }

    func quantizeTensor(_ tensor: MLXArray, scaleDType: DType) throws(BasaltError) -> LastKVDeepPackedBuffer {
        let prepared = tensor.dtype == scaleDType ? tensor : tensor.asType(scaleDType)
        let encoded = MLX.quantized(prepared, groupSize: spec.groupSize, bits: spec.bits, mode: .affine)
        guard let biases = encoded.biases else {
            throw .modelInferenceError(details: "MLX affine quantization omitted biases for LastKV deep bank")
        }
        return LastKVDeepPackedBuffer(codes: encoded.wq, scales: encoded.scales, biases: biases)
    }

    func nextCapacity(for required: Int) throws(BasaltError) -> Int {
        let step = Int128(capacityStepTokens)
        let chunks = (Int128(required) + step - 1) / step
        let candidate = chunks * step
        let clamped = Swift.min(candidate, Int128(Int(Int32.max)))
        guard clamped >= Int128(required) else {
            throw .invalidRequestStructure(details: "LastKV deep bank required capacity \(required) exceeds Int32.max")
        }
        return Int(clamped)
    }

    static func growBuffer(
        _ existing: LastKVDeepPackedBuffer?,
        used: Int,
        incoming: LastKVDeepPackedBuffer,
        capacity: Int
    ) -> LastKVDeepPackedBuffer {
        LastKVDeepPackedBuffer(
            codes: growArray(existing?.codes, used: used, incoming: incoming.codes, capacity: capacity),
            scales: growArray(existing?.scales, used: used, incoming: incoming.scales, capacity: capacity),
            biases: growArray(existing?.biases, used: used, incoming: incoming.biases, capacity: capacity)
        )
    }

    static func growArray(
        _ existing: MLXArray?,
        used: Int,
        incoming: MLXArray,
        capacity: Int
    ) -> MLXArray {
        var parts: [MLXArray] = []
        parts.reserveCapacity(3)
        if let existing, used > 0 {
            parts.append(existing[0..., 0..., 0 ..< used, 0...])
        }
        parts.append(incoming)
        let tail = capacity - (used + incoming.dim(2))
        if tail > 0 {
            var tailShape = incoming.shape
            tailShape[2] = tail
            parts.append(MLXArray.zeros(tailShape, dtype: incoming.dtype))
        }
        if parts.count == 1 {
            return MLX.contiguous(parts[0])
        }
        return MLX.contiguous(MLX.concatenated(parts, axis: 2))
    }

    func resetToEmpty() {
        keyBuffer = nil
        valueBuffer = nil
        tokenCount = 0
        batchSize = 0
        kvHeads = 0
        keyHeadDim = 0
        valueHeadDim = 0
        sourceDType = nil
        storageDType = nil
    }

    func compactStorage() {
        guard tokenCount > 0, let kb = keyBuffer, let vb = valueBuffer, tokenCount < kb.codes.dim(2) else { return }
        let liveRange = 0 ..< tokenCount
        keyBuffer = kb.contiguousSlice(liveRange)
        valueBuffer = vb.contiguousSlice(liveRange)
    }
}

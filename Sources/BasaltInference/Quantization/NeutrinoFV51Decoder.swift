import BasaltCore
import Foundation
import MLX
import MLXNN

public enum NeutrinoFV51WeightScheme: Sendable, Equatable {
    case trellis(stepBits: Int)
    case normalFloat(bits: Int, groupSize: Int)

    public var bitsPerWeight: Double {
        switch self {
        case .trellis(let stepBits): Double(stepBits) / Double(NeutrinoFV51Constants.trellisVectorDim)
        case .normalFloat(let bits, _): Double(bits)
        }
    }

    public var nominalGroupSize: Int {
        switch self {
        case .trellis: NeutrinoFV51Constants.trellisVectorDim
        case .normalFloat(_, let groupSize): groupSize
        }
    }

    public var quantBits: Int {
        switch self {
        case .trellis(let stepBits): max(1, Int((Int128(stepBits) + 2) / 4))
        case .normalFloat(let bits, _): bits
        }
    }
}

public struct NeutrinoFV51LinearSpec: Sendable, Equatable {
    public let outFeatures: Int
    public let inFeatures: Int
    public let scheme: NeutrinoFV51WeightScheme

    var hasValidDimensions: Bool {
        let limit = 1 ... Int(Int32.max)
        return limit.contains(outFeatures) && limit.contains(inFeatures) && outFeatures * inFeatures <= Int.max / MemoryLayout<Float>.stride
    }

    public init(outFeatures: Int, inFeatures: Int, scheme: NeutrinoFV51WeightScheme) {
        (self.outFeatures, self.inFeatures, self.scheme) = (outFeatures, inFeatures, scheme)
    }
}

public struct NeutrinoFV51BasisRotation {
    public let sg: MLXArray
    public let qMatrix: MLXArray
    public init(sg: MLXArray, qMatrix: MLXArray) { (self.sg, self.qMatrix) = (sg, qMatrix) }
}

public struct NeutrinoFV51EoRAAdapter {
    public let a: MLXArray
    public let b: MLXArray
    public init(a: MLXArray, b: MLXArray) { (self.a, self.b) = (a, b) }
}

public struct NeutrinoFV51LinearExtras {
    public let bias: MLXArray?
    public let basis: NeutrinoFV51BasisRotation?
    public let eora: NeutrinoFV51EoRAAdapter?
    public static var none: NeutrinoFV51LinearExtras { NeutrinoFV51LinearExtras() }

    public init(bias: MLXArray? = nil, basis: NeutrinoFV51BasisRotation? = nil, eora: NeutrinoFV51EoRAAdapter? = nil) {
        (self.bias, self.basis, self.eora) = (bias, basis, eora)
    }
}

public struct NeutrinoFV51TensorPair: Sendable, Equatable {
    public let first: String
    public let second: String
    public init(_ first: String, _ second: String) { (self.first, self.second) = (first, second) }
}

public struct NeutrinoFV51LinearTensorNames: Sendable, Equatable {
    public let packed: String
    public let scales: String
    public let codebook: String
    public let bias: String?
    public let basis: NeutrinoFV51TensorPair?
    public let eora: NeutrinoFV51TensorPair?

    public init(
        packed: String, scales: String, codebook: String,
        bias: String? = nil, basis: NeutrinoFV51TensorPair? = nil, eora: NeutrinoFV51TensorPair? = nil
    ) {
        (self.packed, self.scales, self.codebook, self.bias, self.basis, self.eora) =
            (packed, scales, codebook, bias, basis, eora)
    }
}

public enum NeutrinoFV51Decoder {
    private static let nf3Centroids: [Float] = [
        -1.0, -0.58712995, -0.32496426, -0.10467502, 0.10467502, 0.32496426, 0.58712995, 1.0,
    ]
    private static let nf4Centroids: [Float] = [
        -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
        -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
        0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
        0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
    ]

    public static func defaultNormalFloatCentroids(bits: Int) throws(NeutrinoFV51Error) -> [Float] {
        switch bits {
        case 3: return nf3Centroids
        case 4: return nf4Centroids
        case 5:
            return (0 ..< 32).map { idx in
                let s = 2.0 * (Double(idx) + 0.5) / 32.0 - 1.0
                return Float(s.sign == .minus ? -Foundation.pow(-s, 1.35) : Foundation.pow(s, 1.35))
            }
        default: throw .invalidCodebook("unsupported Normal-Float bit width \(bits)")
        }
    }

    public static func trellisBytesPerRow(inFeatures: Int, stepBits: Int) throws(NeutrinoFV51Error) -> Int {
        guard inFeatures > 0, inFeatures <= Int32.max, inFeatures.isMultiple(of: NeutrinoFV51Constants.trellisVectorDim) else {
            throw .invalidDimensions(name: "trellis", shape: [inFeatures])
        }
        guard NeutrinoFV51Constants.supportedTrellisStepBits.contains(stepBits) else {
            throw .invalidMetadata("trellis stepBits \(stepBits) outside \(NeutrinoFV51Constants.supportedTrellisStepBits)")
        }
        let quartets = inFeatures / NeutrinoFV51Constants.trellisVectorDim
        return ((quartets - 1) * stepBits + NeutrinoFV51Constants.trellisStateBits + 7) / 8
    }

    public static func normalFloatBytesPerRow(inFeatures: Int, bits: Int, groupSize: Int) throws(NeutrinoFV51Error) -> Int {
        guard inFeatures > 0, inFeatures <= Int32.max, groupSize > 0, inFeatures.isMultiple(of: groupSize) else {
            throw .invalidDimensions(name: "nf", shape: [inFeatures, groupSize])
        }
        guard NeutrinoFV51Constants.supportedNFBits.contains(bits) else {
            throw .invalidMetadata("normalFloat bits \(bits) outside \(NeutrinoFV51Constants.supportedNFBits)")
        }
        return (inFeatures * bits + 7) / 8
    }

    @inline(__always)
    public static func mixTrellisCode16(_ code: UInt16) -> UInt16 {
        var m = UInt32(code)
        m ^= m >> 8
        m = (m &* NeutrinoFV51Constants.trellisMixMul1) & 0xFFFF
        m ^= m >> 7
        m = (m &* NeutrinoFV51Constants.trellisMixMul2) & 0xFFFF
        m ^= m >> 9
        return UInt16(truncatingIfNeeded: m)
    }

    public static func validateTrellisLUT(_ lutI8: [Int8]) throws(NeutrinoFV51Error) {
        let expected = NeutrinoFV51Constants.trellisLUTEntries * NeutrinoFV51Constants.trellisVectorDim
        guard lutI8.count == expected else { throw .invalidCodebook("trellis LUT expected \(expected) entries, got \(lutI8.count)") }
        guard !lutI8.contains(Int8.min) else { throw .invalidCodebook("trellis LUT contains forbidden -128 entry") }
    }

    public static func loadTensor(
        named name: String, from container: NeutrinoFV51Container, data: Data
    ) throws(NeutrinoFV51Error) -> MLXArray {
        let entry = try container.tensorEntry(named: name)
        return try makeMLXArray(from: container.tensorBytes(named: name, in: data), dtype: entry.dtype, shape: entry.shape)
    }

    public static func makeMLXArray(
        from slice: Data, dtype: NeutrinoFV51DType, shape: [Int]
    ) throws(NeutrinoFV51Error) -> MLXArray {
        let entry = NeutrinoFV51TensorEntry(name: "array", offset: 0, nbytes: UInt64(slice.count), dtype: dtype, shape: shape)
        let expected = try entry.expectedByteCount()
        guard entry.nbytes == expected else { throw .byteSizeMismatch(name: entry.name, expected: expected, actual: entry.nbytes) }
        let raw = slice.bytes
        let count = slice.count / dtype.byteWidth
        return makeFloatMLXArray(raw, count: count, dtype: dtype, shape: shape)
            ?? makeIntegerMLXArray(raw, count: count, dtype: dtype, shape: shape)
    }

    private static func makeFloatMLXArray(_ raw: RawSpan, count: Int, dtype: NeutrinoFV51DType, shape: [Int]) -> MLXArray? {
        switch dtype {
        case .f16: MLXArray(readValues(raw, count: count, as: UInt16.self).map(Float16.init(bitPattern:)), shape)
        case .bf16: MLXArray(readValues(raw, count: count, as: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }, shape).asType(.bfloat16)
        case .f32: MLXArray(readValues(raw, count: count, as: UInt32.self).map(Float.init(bitPattern:)), shape)
        default: nil
        }
    }

    private static func makeIntegerMLXArray(_ raw: RawSpan, count: Int, dtype: NeutrinoFV51DType, shape: [Int]) -> MLXArray {
        switch dtype {
        case .u8: MLXArray(readValues(raw, count: count, as: UInt8.self), shape)
        case .i8: MLXArray(readValues(raw, count: count, as: Int8.self), shape)
        case .u16: MLXArray(readValues(raw, count: count, as: UInt16.self), shape)
        case .i16: MLXArray(readValues(raw, count: count, as: Int16.self), shape)
        case .u32: MLXArray(readValues(raw, count: count, as: UInt32.self), shape)
        case .i32: MLXArray(readValues(raw, count: count, as: Int32.self), shape)
        case .u64: MLXArray(readValues(raw, count: count, as: UInt64.self), shape)
        case .i64: MLXArray(readValues(raw, count: count, as: Int64.self), shape)
        default: MLXArray.zeros(shape, dtype: .uint8)
        }
    }

    private static func readValues<T: FixedWidthInteger & BitwiseCopyable>(_ raw: RawSpan, count: Int, as type: T.Type) -> [T] {
        (0 ..< count).map { T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: $0 * MemoryLayout<T>.stride, as: T.self)) }
    }
}

extension NeutrinoFV51Decoder {
    public static func packTrellisBitstream(
        seeds: [UInt16], transitions: [UInt8], spec: NeutrinoFV51LinearSpec
    ) throws(NeutrinoFV51Error) -> [UInt8] {
        guard case .trellis(let stepBits) = spec.scheme, spec.hasValidDimensions else {
            throw .invalidDimensions(name: "trellis_pack", shape: [spec.outFeatures, spec.inFeatures])
        }
        let bpr = try trellisBytesPerRow(inFeatures: spec.inFeatures, stepBits: stepBits)
        let stepCount = max(0, spec.inFeatures / NeutrinoFV51Constants.trellisVectorDim - 1)
        guard seeds.count == spec.outFeatures, transitions.count == spec.outFeatures * stepCount else {
            throw .invalidDimensions(name: "trellis_pack", shape: [seeds.count, transitions.count])
        }
        let maxSym = UInt8((1 << stepBits) - 1)
        var packed = [UInt8](repeating: 0, count: spec.outFeatures * bpr)
        for row in 0 ..< spec.outFeatures {
            writeBitsLE(UInt32(seeds[row]), width: 16, atBit: 0, base: row * bpr, into: &packed)
            for step in 0 ..< stepCount {
                let sym = transitions[row * stepCount + step]
                guard sym <= maxSym else { throw .invalidCodebook("trellis transition \(sym) exceeds \(stepBits)-bit limit") }
                writeBitsLE(UInt32(sym), width: stepBits, atBit: 16 + step * stepBits, base: row * bpr, into: &packed)
            }
        }
        return packed
    }

    public static func packNormalFloatBitstream(
        indices: [UInt8], spec: NeutrinoFV51LinearSpec
    ) throws(NeutrinoFV51Error) -> [UInt8] {
        guard case .normalFloat(let bits, let groupSize) = spec.scheme, spec.hasValidDimensions else {
            throw .invalidDimensions(name: "nf_pack", shape: [spec.outFeatures, spec.inFeatures])
        }
        let bpr = try normalFloatBytesPerRow(inFeatures: spec.inFeatures, bits: bits, groupSize: groupSize)
        guard indices.count == spec.outFeatures * spec.inFeatures else {
            throw .invalidDimensions(name: "nf_pack", shape: [indices.count])
        }
        let maxCode = UInt8((1 << bits) - 1)
        var packed = [UInt8](repeating: 0, count: spec.outFeatures * bpr)
        for row in 0 ..< spec.outFeatures {
            for col in 0 ..< spec.inFeatures {
                let code = indices[row * spec.inFeatures + col]
                guard code <= maxCode else { throw .invalidCodebook("normalFloat code \(code) exceeds \(bits)-bit limit") }
                writeBitsLE(UInt32(code), width: bits, atBit: col * bits, base: row * bpr, into: &packed)
            }
        }
        return packed
    }

    public static func cpuDequantizeTrellis(
        packed: [UInt8], scales: [Float], lutI8: [Int8], spec: NeutrinoFV51LinearSpec
    ) throws(NeutrinoFV51Error) -> [Float] {
        guard case .trellis(let stepBits) = spec.scheme, spec.hasValidDimensions else {
            throw .invalidDimensions(name: "cpu_trellis", shape: [spec.outFeatures, spec.inFeatures])
        }
        let bpr = try trellisBytesPerRow(inFeatures: spec.inFeatures, stepBits: stepBits)
        try validateTrellisLUT(lutI8)
        guard packed.count == spec.outFeatures * bpr, scales.count == spec.outFeatures else {
            throw .byteSizeMismatch(name: "cpu_trellis", expected: UInt64(spec.outFeatures * bpr), actual: UInt64(packed.count))
        }
        let quartets = spec.inFeatures / NeutrinoFV51Constants.trellisVectorDim
        var out = [Float](repeating: 0, count: spec.outFeatures * spec.inFeatures)
        for row in 0 ..< spec.outFeatures {
            let (rowBase, outBase, scale) = (row * bpr, row * spec.inFeatures, scales[row])
            for q in 0 ..< quartets {
                let (byteIdx, shift) = ((q * stepBits) >> 3, (q * stepBits) & 7)
                let b0 = UInt32(packed[rowBase + byteIdx])
                let b1 = (byteIdx + 1 < bpr) ? UInt32(packed[rowBase + byteIdx + 1]) : 0
                let b2 = (byteIdx + 2 < bpr) ? UInt32(packed[rowBase + byteIdx + 2]) : 0
                let mixed = mixTrellisCode16(UInt16(((b0 | (b1 << 8) | (b2 << 16)) >> shift) & 0xFFFF))
                let (entryBase, rot) = (Int(mixed & 1023) * 4, Int((mixed >> 14) & 3))
                for lane in 0 ..< 4 {
                    var value = Int32(lutI8[entryBase + ((lane + rot) & 3)])
                    if ((mixed >> (10 + lane)) & 1) != 0 { value = -value }
                    out[outBase + q * 4 + lane] = Float(value) * scale
                }
            }
        }
        return out
    }

    public static func cpuDequantizeNormalFloat(
        packed: [UInt8], scales: [Float], centroids: [Float], spec: NeutrinoFV51LinearSpec
    ) throws(NeutrinoFV51Error) -> [Float] {
        guard case .normalFloat(let bits, let groupSize) = spec.scheme, spec.hasValidDimensions else {
            throw .invalidDimensions(name: "cpu_nf", shape: [spec.outFeatures, spec.inFeatures])
        }
        let bpr = try normalFloatBytesPerRow(inFeatures: spec.inFeatures, bits: bits, groupSize: groupSize)
        let groups = spec.inFeatures / groupSize
        guard centroids.count == (1 << bits) else { throw .invalidCodebook("normalFloat expected \(1 << bits) centroids") }
        guard packed.count == spec.outFeatures * bpr, scales.count == spec.outFeatures * groups else {
            throw .byteSizeMismatch(name: "cpu_nf", expected: UInt64(spec.outFeatures * bpr), actual: UInt64(packed.count))
        }
        let mask = UInt32((1 << bits) - 1)
        var out = [Float](repeating: 0, count: spec.outFeatures * spec.inFeatures)
        for row in 0 ..< spec.outFeatures {
            let (rowBase, outBase, scaleBase) = (row * bpr, row * spec.inFeatures, row * groups)
            for col in 0 ..< spec.inFeatures {
                let (byteIdx, shift) = ((col * bits) >> 3, (col * bits) & 7)
                let b0 = UInt32(packed[rowBase + byteIdx])
                let b1 = (byteIdx + 1 < bpr) ? UInt32(packed[rowBase + byteIdx + 1]) : 0
                out[outBase + col] = centroids[Int(((b0 | (b1 << 8)) >> shift) & mask)] * scales[scaleBase + col / groupSize]
            }
        }
        return out
    }

    private static func writeBitsLE(_ value: UInt32, width: Int, atBit bitPos: Int, base: Int, into bytes: inout [UInt8]) {
        for bit in 0 ..< width where ((value >> bit) & 1) != 0 {
            let absBit = bitPos + bit
            bytes[base + (absBit >> 3)] |= UInt8(1 << (absBit & 7))
        }
    }
}

extension NeutrinoFV51Decoder {
    fileprivate static func applyBasisRotation(_ x: MLXArray, basis: NeutrinoFV51BasisRotation) -> MLXArray {
        let lead = Array(x.shape.dropLast())
        let inFeatures = x.dim(-1)
        let blocks = basis.qMatrix.dim(0)
        let scaled = x.asType(.float32) * basis.sg.asType(.float32)
        return matmul(basis.qMatrix.asType(.float32), scaled.reshaped([-1, blocks, inFeatures / blocks])).reshaped(lead + [inFeatures])
    }

    public static func dequantizeTrellis(
        packed: MLXArray, scales: MLXArray, lutI8: MLXArray, spec: NeutrinoFV51LinearSpec, dtype: DType = .float32
    ) throws(NeutrinoFV51Error) -> MLXArray {
        try validateTrellisMLXInputs(packed: packed, scales: scales, lutI8: lutI8, spec: spec)
        return dequantizeTrellisUnchecked(packed: packed, scales: scales, lutI8: lutI8, spec: spec, dtype: dtype)
    }

    public static func dequantizeNormalFloat(
        packed: MLXArray, scales: MLXArray, centroids: MLXArray, spec: NeutrinoFV51LinearSpec, dtype: DType = .float32
    ) throws(NeutrinoFV51Error) -> MLXArray {
        try validateNormalFloatMLXInputs(packed: packed, scales: scales, centroids: centroids, spec: spec)
        return dequantizeNormalFloatUnchecked(packed: packed, scales: scales, centroids: centroids, spec: spec, dtype: dtype)
    }

    static func validateTrellisMLXInputs(
        packed: MLXArray, scales: MLXArray, lutI8: MLXArray, spec: NeutrinoFV51LinearSpec
    ) throws(NeutrinoFV51Error) {
        guard case .trellis(let stepBits) = spec.scheme, spec.hasValidDimensions else {
            throw .invalidDimensions(name: "trellis", shape: [spec.outFeatures, spec.inFeatures])
        }
        let bpr = try trellisBytesPerRow(inFeatures: spec.inFeatures, stepBits: stepBits)
        guard packed.dtype == .uint8, packed.shape == [spec.outFeatures, bpr] else { throw .invalidDimensions(name: "trellis.packed", shape: packed.shape) }
        guard scales.dtype.isFloatingPoint, scales.size == spec.outFeatures else { throw .invalidDimensions(name: "trellis.scales", shape: scales.shape) }
        let expectedLUT = [NeutrinoFV51Constants.trellisLUTEntries, NeutrinoFV51Constants.trellisVectorDim]
        guard lutI8.dtype == .int8, lutI8.shape == expectedLUT else { throw .invalidCodebook("trellis LUT expected int8 \(expectedLUT)") }
        let hasMinInt8 = MLX.any(lutI8 .== Int8.min)
        eval(hasMinInt8)
        guard !hasMinInt8.item(Bool.self) else { throw .invalidCodebook("trellis LUT contains forbidden -128 entry") }
    }

    static func validateNormalFloatMLXInputs(
        packed: MLXArray, scales: MLXArray, centroids: MLXArray, spec: NeutrinoFV51LinearSpec
    ) throws(NeutrinoFV51Error) {
        guard case .normalFloat(let bits, let groupSize) = spec.scheme, spec.hasValidDimensions else {
            throw .invalidDimensions(name: "nf", shape: [spec.outFeatures, spec.inFeatures])
        }
        let bpr = try normalFloatBytesPerRow(inFeatures: spec.inFeatures, bits: bits, groupSize: groupSize)
        guard packed.dtype == .uint8, packed.shape == [spec.outFeatures, bpr] else { throw .invalidDimensions(name: "nf.packed", shape: packed.shape) }
        guard scales.dtype.isFloatingPoint, scales.shape == [spec.outFeatures, spec.inFeatures / groupSize] else {
            throw .invalidDimensions(name: "nf.scales", shape: scales.shape)
        }
        guard centroids.dtype.isFloatingPoint, centroids.size == (1 << bits) else {
            throw .invalidCodebook("normalFloat centroids expected \(1 << bits) floats")
        }
    }
}

extension NeutrinoFV51Decoder {
    static func dequantizeTrellisUnchecked(
        packed: MLXArray, scales: MLXArray, lutI8: MLXArray, spec: NeutrinoFV51LinearSpec, dtype: DType
    ) -> MLXArray {
        guard case .trellis(let stepBits) = spec.scheme else { return MLXArray.zeros([spec.outFeatures, spec.inFeatures], dtype: dtype) }
        let (rows, quartets) = (spec.outFeatures, spec.inFeatures / NeutrinoFV51Constants.trellisVectorDim)
        let padded = concatenated([packed.asType(.uint32), MLXArray.zeros([rows, 2], dtype: .uint32)], axis: -1)
        let idx0 = MLXArray((0 ..< quartets).map { Int32(($0 * stepBits) >> 3) })
        let shifts = MLXArray((0 ..< quartets).map { UInt32(($0 * stepBits) & 7) }).reshaped([1, quartets])
        let (b0, b1, b2) = (padded.take(idx0, axis: -1), padded.take(idx0 + Int32(1), axis: -1), padded.take(idx0 + Int32(2), axis: -1))
        var m = ((b0 | (b1 << UInt32(8)) | (b2 << UInt32(16))) >> shifts) & UInt32(0xFFFF)
        m = m ^ (m >> UInt32(8))
        m = (m * UInt32(NeutrinoFV51Constants.trellisMixMul1)) & UInt32(0xFFFF)
        m = m ^ (m >> UInt32(7))
        m = (m * UInt32(NeutrinoFV51Constants.trellisMixMul2)) & UInt32(0xFFFF)
        m = m ^ (m >> UInt32(9))
        let rawQ = lutI8.asType(.float32).take((m & UInt32(1023)).asType(.int32), axis: 0)
        let rot = ((m >> UInt32(14)) & UInt32(3)).expandedDimensions(axis: -1)
        let rotQ = takeAlong(rawQ, ((rot + MLXArray([UInt32(0), 1, 2, 3]).reshaped([1, 1, 4])) & UInt32(3)).asType(.int32), axis: -1)
        let negMask = ((m.expandedDimensions(axis: -1) >> MLXArray([UInt32(10), 11, 12, 13]).reshaped([1, 1, 4])) & UInt32(1)) .!= UInt32(0)
        let dense = which(negMask, -rotQ, rotQ).reshaped([rows, spec.inFeatures]) * scales.asType(.float32).reshaped([rows, 1])
        return dtype == .float32 ? dense : dense.asType(dtype)
    }

    static func dequantizeNormalFloatUnchecked(
        packed: MLXArray, scales: MLXArray, centroids: MLXArray, spec: NeutrinoFV51LinearSpec, dtype: DType
    ) -> MLXArray {
        guard case .normalFloat(let bits, let groupSize) = spec.scheme else {
            return MLXArray.zeros([spec.outFeatures, spec.inFeatures], dtype: dtype)
        }
        let (rows, cols) = (spec.outFeatures, spec.inFeatures)
        let padded = concatenated([packed.asType(.uint32), MLXArray.zeros([rows, 1], dtype: .uint32)], axis: -1)
        let idx0 = MLXArray((0 ..< cols).map { Int32(($0 * bits) >> 3) })
        let shifts = MLXArray((0 ..< cols).map { UInt32(($0 * bits) & 7) }).reshaped([1, cols])
        let codes = (((padded.take(idx0, axis: -1) | (padded.take(idx0 + Int32(1), axis: -1) << UInt32(8))) >> shifts) & UInt32((1 << bits) - 1)).asType(.int32)
        let groups = cols / groupSize
        let values = centroids.asType(.float32).reshaped([-1]).take(codes, axis: 0).reshaped([rows, groups, groupSize])
        let scaled = (values * scales.asType(.float32).reshaped([rows, groups, 1])).reshaped([rows, cols])
        return dtype == .float32 ? scaled : scaled.asType(dtype)
    }
}

extension NeutrinoFV51Linear {
    public static func load(
        from container: NeutrinoFV51Container, data: Data,
        spec: NeutrinoFV51LinearSpec, tensorNames: NeutrinoFV51LinearTensorNames
    ) throws(NeutrinoFV51Error) -> NeutrinoFV51Linear {
        let packed = try NeutrinoFV51Decoder.loadTensor(named: tensorNames.packed, from: container, data: data)
        let scales = try NeutrinoFV51Decoder.loadTensor(named: tensorNames.scales, from: container, data: data)
        let codebook = try NeutrinoFV51Decoder.loadTensor(named: tensorNames.codebook, from: container, data: data)
        var bias: MLXArray?
        if let biasName = tensorNames.bias {
            bias = try NeutrinoFV51Decoder.loadTensor(named: biasName, from: container, data: data)
        }
        var basis: NeutrinoFV51BasisRotation?
        if let pair = tensorNames.basis {
            basis = NeutrinoFV51BasisRotation(
                sg: try NeutrinoFV51Decoder.loadTensor(named: pair.first, from: container, data: data),
                qMatrix: try NeutrinoFV51Decoder.loadTensor(named: pair.second, from: container, data: data)
            )
        }
        var eora: NeutrinoFV51EoRAAdapter?
        if let pair = tensorNames.eora {
            eora = NeutrinoFV51EoRAAdapter(
                a: try NeutrinoFV51Decoder.loadTensor(named: pair.first, from: container, data: data),
                b: try NeutrinoFV51Decoder.loadTensor(named: pair.second, from: container, data: data)
            )
        }
        return try NeutrinoFV51Linear(
            packed: packed, scales: scales, codebook: codebook, spec: spec,
            extras: NeutrinoFV51LinearExtras(bias: bias, basis: basis, eora: eora)
        )
    }

    static func validateParameters(
        packed: MLXArray, scales: MLXArray, codebook: MLXArray,
        spec: NeutrinoFV51LinearSpec, extras: NeutrinoFV51LinearExtras
    ) throws(NeutrinoFV51Error) {
        switch spec.scheme {
        case .trellis: try NeutrinoFV51Decoder.validateTrellisMLXInputs(packed: packed, scales: scales, lutI8: codebook, spec: spec)
        case .normalFloat: try NeutrinoFV51Decoder.validateNormalFloatMLXInputs(packed: packed, scales: scales, centroids: codebook, spec: spec)
        }
        if let bias = extras.bias, (!bias.dtype.isFloatingPoint || bias.shape != [spec.outFeatures]) {
            throw .invalidDimensions(name: "bias", shape: bias.shape)
        }
        if let basis = extras.basis {
            let blocks = basis.qMatrix.ndim == 2 ? basis.qMatrix.dim(0) : 0
            guard basis.sg.dtype.isFloatingPoint, basis.sg.shape == [spec.inFeatures],
                  basis.qMatrix.dtype.isFloatingPoint, blocks > 0, basis.qMatrix.shape == [blocks, blocks],
                  spec.inFeatures.isMultiple(of: blocks) else {
                throw .invalidDimensions(name: "basis", shape: basis.qMatrix.shape)
            }
        }
        if let eora = extras.eora {
            let rank = eora.a.ndim == 2 ? eora.a.dim(1) : 0
            guard eora.a.dtype.isFloatingPoint, eora.b.dtype.isFloatingPoint, rank > 0,
                  eora.a.shape == [spec.outFeatures, rank], eora.b.shape == [rank, spec.inFeatures] else {
                throw .invalidDimensions(name: "eora", shape: eora.a.shape)
            }
        }
    }
}

public final class NeutrinoFV51Linear: Linear, Quantized {
    public let spec: NeutrinoFV51LinearSpec
    @ParameterInfo(key: "scales") public var scales: MLXArray
    @ParameterInfo(key: "codebook") public var codebook: MLXArray
    @ParameterInfo(key: "sg") public var sg: MLXArray?
    @ParameterInfo(key: "q_rot") public var qRot: MLXArray?
    @ParameterInfo(key: "eora_a") public var eoraA: MLXArray?
    @ParameterInfo(key: "eora_b") public var eoraB: MLXArray?

    public var groupSize: Int { spec.scheme.nominalGroupSize }
    public var bits: Int { spec.scheme.quantBits }
    public var mode: QuantizationMode { .affine }
    public override var shape: (Int, Int) { (spec.outFeatures, spec.inFeatures) }

    @discardableResult
    public override func update(
        parameters: ModuleParameters, verify: VerifyUpdate, path: [String] = [], modulePath: [String] = []
    ) throws -> Self {
        try validateUpdate(parameters, verify: verify)
        return try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
    }

    private func validateUpdate(_ changes: ModuleParameters, verify: VerifyUpdate) throws(NeutrinoFV51Error) {
        let current = parameters()
        try Self.validateKeys(changes: changes, current: current, verify: verify)
        let nextSG = changes[unwrapping: "sg"] ?? sg
        let nextQ = changes[unwrapping: "q_rot"] ?? qRot
        let nextA = changes[unwrapping: "eora_a"] ?? eoraA
        let nextB = changes[unwrapping: "eora_b"] ?? eoraB
        let basis = nextSG.flatMap { s in nextQ.map { NeutrinoFV51BasisRotation(sg: s, qMatrix: $0) } }
        let eora = nextA.flatMap { a in nextB.map { NeutrinoFV51EoRAAdapter(a: a, b: $0) } }
        try Self.validateParameters(
            packed: changes[unwrapping: "weight"] ?? weight,
            scales: changes[unwrapping: "scales"] ?? scales,
            codebook: changes[unwrapping: "codebook"] ?? codebook,
            spec: spec,
            extras: NeutrinoFV51LinearExtras(bias: changes[unwrapping: "bias"] ?? bias, basis: basis, eora: eora)
        )
    }

    private static func validateKeys(
        changes: ModuleParameters, current: ModuleParameters, verify: VerifyUpdate
    ) throws(NeutrinoFV51Error) {
        if verify.contains(.allModelKeysSet) {
            for key in current.keys where changes[unwrapping: key] == nil {
                throw .invalidMetadata("missing linear parameter \(key)")
            }
        }
        for (key, item) in changes {
            guard let prior = current[unwrapping: key] else {
                if verify.contains(.noUnusedKeys) { throw .invalidMetadata("unknown linear parameter \(key)") }
                continue
            }
            if case .none = item { continue }
            guard case .value(let value) = item else { throw .invalidMetadata("invalid linear parameter \(key)") }
            if verify.contains(.shapeMismatch), value.shape != prior.shape {
                throw .invalidDimensions(name: key, shape: value.shape)
            }
        }
    }

    public func dequantizedWeight(dtype: DType = .float32) throws(NeutrinoFV51Error) -> MLXArray {
        switch spec.scheme {
        case .trellis:
            return try NeutrinoFV51Decoder.dequantizeTrellis(packed: weight, scales: scales, lutI8: codebook, spec: spec, dtype: dtype)
        case .normalFloat:
            return try NeutrinoFV51Decoder.dequantizeNormalFloat(packed: weight, scales: scales, centroids: codebook, spec: spec, dtype: dtype)
        }
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let lead = Array(x.shape.dropLast())
        guard x.size > 0 else { return MLXArray.zeros(lead + [spec.outFeatures], dtype: x.dtype) }
        let xF32 = x.asType(.float32)
        let xRot = if let sg, let qRot {
            NeutrinoFV51Decoder.applyBasisRotation(xF32, basis: NeutrinoFV51BasisRotation(sg: sg, qMatrix: qRot))
        } else { xF32 }
        let denseW: MLXArray = switch spec.scheme {
        case .trellis:
            NeutrinoFV51Decoder.dequantizeTrellisUnchecked(packed: weight, scales: scales, lutI8: codebook, spec: spec, dtype: .float32)
        case .normalFloat:
            NeutrinoFV51Decoder.dequantizeNormalFloatUnchecked(packed: weight, scales: scales, centroids: codebook, spec: spec, dtype: .float32)
        }
        var y = matmul(xRot, denseW.T)
        if let eoraA, let eoraB {
            y = y + matmul(matmul(xF32, eoraB.asType(.float32).T), eoraA.asType(.float32).T)
        }
        if let bias { y = y + bias.asType(.float32) }
        return x.dtype == .float32 ? y : y.asType(x.dtype)
    }

    public init(
        packed: MLXArray, scales: MLXArray, codebook: MLXArray,
        spec: NeutrinoFV51LinearSpec, extras: NeutrinoFV51LinearExtras = .none
    ) throws(NeutrinoFV51Error) {
        try Self.validateParameters(packed: packed, scales: scales, codebook: codebook, spec: spec, extras: extras)
        self.spec = spec
        self._scales.wrappedValue = contiguous(scales)
        self._codebook.wrappedValue = contiguous(codebook)
        self._sg.wrappedValue = extras.basis.map { contiguous($0.sg) }
        self._qRot.wrappedValue = extras.basis.map { contiguous($0.qMatrix) }
        self._eoraA.wrappedValue = extras.eora.map { contiguous($0.a) }
        self._eoraB.wrappedValue = extras.eora.map { contiguous($0.b) }
        super.init(weight: contiguous(packed), bias: extras.bias.map { contiguous($0) })
        freeze()
        train(false)
    }
}

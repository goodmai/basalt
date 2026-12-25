import Foundation

public enum MXFP6Format: String, Sendable, Equatable, Codable, CaseIterable {
    case e3m2
    case e2m3

    public var exponentBits: Int {
        switch self {
        case .e3m2: 3
        case .e2m3: 2
        }
    }

    public var mantissaBits: Int {
        switch self {
        case .e3m2: 2
        case .e2m3: 3
        }
    }

    public var exponentBias: Int {
        switch self {
        case .e3m2: 3
        case .e2m3: 1
        }
    }

    public var maxUnbiasedExponent: Int {
        switch self {
        case .e3m2: 4
        case .e2m3: 2
        }
    }

    public var maxMagnitude: Float {
        switch self {
        case .e3m2: 28.0
        case .e2m3: 7.5
        }
    }

    public var configTag: String {
        switch self {
        case .e3m2: "mxfp6_e3m2"
        case .e2m3: "mxfp6_e2m3"
        }
    }

    public var specName: String {
        switch self {
        case .e3m2: "mxfp6:e3m2"
        case .e2m3: "mxfp6:e2m3"
        }
    }

    public var effectiveBitsPerWeight: Double {
        MXFP6Constants.effectiveBitsPerWeight
    }
}

public enum MXFP6Error: Error, Sendable, Equatable, LocalizedError {
    case invalidDimensions(rows: Int, cols: Int)
    case invalidValueCount(expected: Int, actual: Int)
    case invalidPackedSize(expected: Int, actual: Int)
    case invalidScaleSize(expected: Int, actual: Int)
    case invalidCodeCount(actual: Int)
    case invalidInputSize(expected: Int, actual: Int)

    public var errorDescription: String? {
        switch self {
        case .invalidDimensions(let rows, let cols):
            "MXFP6 requires rows > 0, cols > 0, and cols divisible by 32 (got \(rows)x\(cols))"
        case .invalidValueCount(let expected, let actual):
            "MXFP6 expected \(expected) float values, got \(actual)"
        case .invalidPackedSize(let expected, let actual):
            "MXFP6 expected \(expected) packed bytes, got \(actual)"
        case .invalidScaleSize(let expected, let actual):
            "MXFP6 expected \(expected) E8M0 scale bytes, got \(actual)"
        case .invalidCodeCount(let actual):
            "MXFP6 code count must be a multiple of 4 (got \(actual))"
        case .invalidInputSize(let expected, let actual):
            "MXFP6 GEMV expected input length \(expected), got \(actual)"
        }
    }
}

public enum MXFP6Constants {
    public static let blockSize = 32
    public static let elementsPerPack = 4
    public static let bytesPerPack = 3
    public static let bytesPerBlock = 24
    public static let effectiveBitsPerWeight: Double = 6.25
    public static let e8m0Bias = 127
    public static let e8m0MinFinite: UInt8 = 0
    public static let e8m0MaxFinite: UInt8 = 254
    public static let e8m0NaN: UInt8 = 255
    public static let codeMask: UInt8 = 0x3F
    public static let magnitudeCount = 32
    public static let e8m0ZeroBitPattern: UInt32 = 0x0040_0000
}

public struct MXFP6QuantizedMatrix: Sendable, Equatable {
    public let rows: Int
    public let cols: Int
    public let format: MXFP6Format
    public let packed: [UInt8]
    public let scales: [UInt8]

    public var scalesPerRow: Int {
        cols / MXFP6Constants.blockSize
    }

    public var packedRowBytes: Int {
        (cols / MXFP6Constants.elementsPerPack) * MXFP6Constants.bytesPerPack
    }

    public init(
        rows: Int,
        cols: Int,
        format: MXFP6Format,
        packed: [UInt8],
        scales: [UInt8]
    ) throws(MXFP6Error) {
        try MXFP6FormatCore.validateLayout(rows: rows, cols: cols, packedCount: packed.count, scaleCount: scales.count)
        self.rows = rows
        self.cols = cols
        self.format = format
        self.packed = packed
        self.scales = scales
    }
}

public enum MXFP6FormatCore {
    public static let e3m2Table: [Float] = (0 ..< 64).map { decodeE3M2Bits(UInt8($0)) }
    public static let e2m3Table: [Float] = (0 ..< 64).map { decodeE2M3Bits(UInt8($0)) }

    public static func table(for format: MXFP6Format) -> [Float] {
        switch format {
        case .e3m2: e3m2Table
        case .e2m3: e2m3Table
        }
    }

    public static func decodeCode(_ code: UInt8, format: MXFP6Format) -> Float {
        switch format {
        case .e3m2: decodeE3M2Bits(code)
        case .e2m3: decodeE2M3Bits(code)
        }
    }

    public static func decodeE3M2Bits(_ code: UInt8) -> Float {
        let masked = code & MXFP6Constants.codeMask
        let sign = (masked >> 5) & 1
        let exp = Int((masked >> 2) & 0x7)
        let mant = Int(masked & 0x3)
        let mag: Float = if exp == 0 {
            Float(mant) * 0.0625
        } else {
            Float(bitPattern: (UInt32(exp + 124) << 23) | (UInt32(mant) << 21))
        }
        return sign == 0 ? mag : -mag
    }

    public static func decodeE2M3Bits(_ code: UInt8) -> Float {
        let masked = code & MXFP6Constants.codeMask
        let sign = (masked >> 5) & 1
        let exp = Int((masked >> 3) & 0x3)
        let mant = Int(masked & 0x7)
        let mag: Float = if exp == 0 {
            Float(mant) * 0.125
        } else {
            Float(bitPattern: (UInt32(exp + 126) << 23) | (UInt32(mant) << 20))
        }
        return sign == 0 ? mag : -mag
    }

    public static func decodeE8M0(_ byte: UInt8) -> Float {
        if byte == MXFP6Constants.e8m0NaN {
            return .nan
        }
        if byte == MXFP6Constants.e8m0MinFinite {
            return Float(bitPattern: MXFP6Constants.e8m0ZeroBitPattern)
        }
        return Float(bitPattern: UInt32(byte) << 23)
    }

    public static func encodeE8M0(maxAbs: Float, format: MXFP6Format) -> UInt8 {
        if maxAbs.isNaN {
            return MXFP6Constants.e8m0NaN
        }
        let mag = abs(maxAbs)
        if mag == 0 {
            return MXFP6Constants.e8m0MinFinite
        }
        if mag.isInfinite {
            return MXFP6Constants.e8m0MaxFinite
        }
        let biasedExp = Int((mag.bitPattern >> 23) & 0xFF)
        if biasedExp == 0 {
            return MXFP6Constants.e8m0MinFinite
        }
        let sharedBiased = biasedExp - format.maxUnbiasedExponent
        return UInt8(min(Int(MXFP6Constants.e8m0MaxFinite), max(Int(MXFP6Constants.e8m0MinFinite), sharedBiased)))
    }

    public static func encodeScalar(_ value: Float, format: MXFP6Format) -> UInt8 {
        if value.isNaN || value == 0 {
            return 0
        }
        let signBit: UInt8 = value.sign == .minus ? 0x20 : 0x00
        let mag = abs(value)
        if mag >= format.maxMagnitude {
            return signBit | 0x1F
        }
        let lut = table(for: format)
        var best: UInt8 = 0
        for idx in 0 ..< (MXFP6Constants.magnitudeCount - 1) {
            let lo = lut[idx]
            let hi = lut[idx + 1]
            if mag <= hi {
                let mid = 0.5 * (lo + hi)
                if mag > mid || (mag == mid && (idx & 1) == 1) {
                    best = UInt8(idx + 1)
                } else {
                    best = UInt8(idx)
                }
                break
            }
        }
        return best == 0 ? 0 : (signBit | best)
    }

    public static func packFour(
        _ c0: UInt8,
        _ c1: UInt8,
        _ c2: UInt8,
        _ c3: UInt8
    ) -> (UInt8, UInt8, UInt8) {
        let w = UInt32(c0 & MXFP6Constants.codeMask)
            | (UInt32(c1 & MXFP6Constants.codeMask) << 6)
            | (UInt32(c2 & MXFP6Constants.codeMask) << 12)
            | (UInt32(c3 & MXFP6Constants.codeMask) << 18)
        return (
            UInt8(truncatingIfNeeded: w),
            UInt8(truncatingIfNeeded: w >> 8),
            UInt8(truncatingIfNeeded: w >> 16)
        )
    }

    public static func unpackFour(
        _ b0: UInt8,
        _ b1: UInt8,
        _ b2: UInt8
    ) -> (UInt8, UInt8, UInt8, UInt8) {
        let w = UInt32(b0) | (UInt32(b1) << 8) | (UInt32(b2) << 16)
        return (
            UInt8(w & 0x3F),
            UInt8((w >> 6) & 0x3F),
            UInt8((w >> 12) & 0x3F),
            UInt8((w >> 18) & 0x3F)
        )
    }

    public static func packCodes(_ codes: [UInt8]) throws(MXFP6Error) -> [UInt8] {
        guard codes.count.isMultiple(of: MXFP6Constants.elementsPerPack) else {
            throw .invalidCodeCount(actual: codes.count)
        }
        var out = [UInt8]()
        out.reserveCapacity((codes.count / MXFP6Constants.elementsPerPack) * MXFP6Constants.bytesPerPack)
        var i = 0
        while i < codes.count {
            let (b0, b1, b2) = packFour(codes[i], codes[i + 1], codes[i + 2], codes[i + 3])
            out.append(b0)
            out.append(b1)
            out.append(b2)
            i += MXFP6Constants.elementsPerPack
        }
        return out
    }

    public static func unpackCodes(_ packed: [UInt8], elementCount: Int) throws(MXFP6Error) -> [UInt8] {
        guard elementCount.isMultiple(of: MXFP6Constants.elementsPerPack) else {
            throw .invalidCodeCount(actual: elementCount)
        }
        let expectedBytes = (elementCount / MXFP6Constants.elementsPerPack) * MXFP6Constants.bytesPerPack
        guard packed.count == expectedBytes else {
            throw .invalidPackedSize(expected: expectedBytes, actual: packed.count)
        }
        var out = [UInt8]()
        out.reserveCapacity(elementCount)
        var i = 0
        while i < packed.count {
            let (c0, c1, c2, c3) = unpackFour(packed[i], packed[i + 1], packed[i + 2])
            out.append(c0)
            out.append(c1)
            out.append(c2)
            out.append(c3)
            i += MXFP6Constants.bytesPerPack
        }
        return out
    }

    public static func validateMatrix(rows: Int, cols: Int) throws(MXFP6Error) {
        guard rows > 0, cols > 0, cols.isMultiple(of: MXFP6Constants.blockSize) else {
            throw .invalidDimensions(rows: rows, cols: cols)
        }
    }

    public static func validateLayout(
        rows: Int,
        cols: Int,
        packedCount: Int,
        scaleCount: Int
    ) throws(MXFP6Error) {
        try validateMatrix(rows: rows, cols: cols)
        let expectedPacked = rows * (cols / MXFP6Constants.elementsPerPack) * MXFP6Constants.bytesPerPack
        guard packedCount == expectedPacked else {
            throw .invalidPackedSize(expected: expectedPacked, actual: packedCount)
        }
        let expectedScales = rows * (cols / MXFP6Constants.blockSize)
        guard scaleCount == expectedScales else {
            throw .invalidScaleSize(expected: expectedScales, actual: scaleCount)
        }
    }
}

extension MXFP6FormatCore {
    public static func quantize(
        values: [Float],
        rows: Int,
        cols: Int,
        format: MXFP6Format
    ) throws(MXFP6Error) -> MXFP6QuantizedMatrix {
        try validateMatrix(rows: rows, cols: cols)
        let expectedCount = rows * cols
        guard values.count == expectedCount else {
            throw .invalidValueCount(expected: expectedCount, actual: values.count)
        }
        let blocksPerRow = cols / MXFP6Constants.blockSize
        var packed = [UInt8]()
        packed.reserveCapacity(rows * blocksPerRow * MXFP6Constants.bytesPerBlock)
        var scales = [UInt8]()
        scales.reserveCapacity(rows * blocksPerRow)
        var codes = [UInt8](repeating: 0, count: MXFP6Constants.blockSize)
        for blockIdx in 0 ..< (rows * blocksPerRow) {
            let base = blockIdx * MXFP6Constants.blockSize
            let scaleByte = quantizeBlock(
                values: values, base: base, format: format, codes: &codes
            )
            scales.append(scaleByte)
            appendPackedBlock(codes: codes, to: &packed)
        }
        return try MXFP6QuantizedMatrix(
            rows: rows, cols: cols, format: format, packed: packed, scales: scales
        )
    }

    public static func dequantize(_ matrix: MXFP6QuantizedMatrix) throws(MXFP6Error) -> [Float] {
        try dequantize(
            packed: matrix.packed,
            scales: matrix.scales,
            rows: matrix.rows,
            cols: matrix.cols,
            format: matrix.format
        )
    }

    public static func dequantize(
        packed: [UInt8],
        scales: [UInt8],
        rows: Int,
        cols: Int,
        format: MXFP6Format
    ) throws(MXFP6Error) -> [Float] {
        try validateLayout(rows: rows, cols: cols, packedCount: packed.count, scaleCount: scales.count)
        let lut = table(for: format)
        let blocksPerRow = cols / MXFP6Constants.blockSize
        let totalBlocks = rows * blocksPerRow
        var out = [Float](repeating: 0, count: rows * cols)
        for blockIdx in 0 ..< totalBlocks {
            let scaleByte = scales[blockIdx]
            let scale = decodeE8M0(scaleByte)
            let pBase = blockIdx * MXFP6Constants.bytesPerBlock
            let oBase = blockIdx * MXFP6Constants.blockSize
            for grp in 0 ..< 8 {
                let (c0, c1, c2, c3) = unpackFour(
                    packed[pBase + grp * 3],
                    packed[pBase + grp * 3 + 1],
                    packed[pBase + grp * 3 + 2]
                )
                let dst = oBase + grp * 4
                if scaleByte == MXFP6Constants.e8m0NaN {
                    out[dst] = .nan
                    out[dst + 1] = .nan
                    out[dst + 2] = .nan
                    out[dst + 3] = .nan
                } else {
                    out[dst] = lut[Int(c0)] * scale
                    out[dst + 1] = lut[Int(c1)] * scale
                    out[dst + 2] = lut[Int(c2)] * scale
                    out[dst + 3] = lut[Int(c3)] * scale
                }
            }
        }
        return out
    }

    public static func cpuGEMVReference(
        input: [Float],
        matrix: MXFP6QuantizedMatrix
    ) throws(MXFP6Error) -> [Float] {
        guard input.count == matrix.cols else {
            throw .invalidInputSize(expected: matrix.cols, actual: input.count)
        }
        let weights = try dequantize(matrix)
        var out = [Float](repeating: 0, count: matrix.rows)
        for r in 0 ..< matrix.rows {
            var acc: Float = 0
            let rowBase = r * matrix.cols
            for c in 0 ..< matrix.cols {
                acc += weights[rowBase + c] * input[c]
            }
            out[r] = acc
        }
        return out
    }

    private static func quantizeBlock(
        values: [Float],
        base: Int,
        format: MXFP6Format,
        codes: inout [UInt8]
    ) -> UInt8 {
        var maxAbs: Float = 0
        var sawNaN = false
        for j in 0 ..< MXFP6Constants.blockSize {
            let v = values[base + j]
            if v.isNaN {
                sawNaN = true
            } else {
                let a = abs(v)
                if a > maxAbs { maxAbs = a }
            }
        }
        if sawNaN {
            for j in 0 ..< MXFP6Constants.blockSize { codes[j] = 0 }
            return MXFP6Constants.e8m0NaN
        }
        let scaleByte = encodeE8M0(maxAbs: maxAbs, format: format)
        let scale = decodeE8M0(scaleByte)
        for j in 0 ..< MXFP6Constants.blockSize {
            codes[j] = encodeScalar(values[base + j] / scale, format: format)
        }
        return scaleByte
    }

    private static func appendPackedBlock(codes: [UInt8], to packed: inout [UInt8]) {
        var j = 0
        while j < MXFP6Constants.blockSize {
            let (b0, b1, b2) = packFour(codes[j], codes[j + 1], codes[j + 2], codes[j + 3])
            packed.append(b0)
            packed.append(b1)
            packed.append(b2)
            j += MXFP6Constants.elementsPerPack
        }
    }
}

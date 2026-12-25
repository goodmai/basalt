import Foundation

public enum FP8Format: String, Sendable, Codable, Equatable, CaseIterable {
    case e4m3fn
    case e5m2

    public var maxFinite: Float {
        switch self {
        case .e4m3fn: 448.0
        case .e5m2: 57344.0
        }
    }

    public var maxNormalExponent: Int {
        switch self {
        case .e4m3fn: 8
        case .e5m2: 15
        }
    }

    public var hfFormatName: String {
        switch self {
        case .e4m3fn: "e4m3"
        case .e5m2: "e5m2"
        }
    }

    public var templateCode: Int {
        switch self {
        case .e4m3fn: 0
        case .e5m2: 1
        }
    }
}

public enum FP8ScaleGranularity: String, Sendable, Codable, Equatable, CaseIterable {
    case perTensor = "tensor"
    case perChannel = "channel"

    public var templateCode: Int {
        switch self {
        case .perTensor: 0
        case .perChannel: 1
        }
    }
}

public enum FP8CodecError: Error, Sendable, Equatable {
    case invalidDimensions(rows: Int, cols: Int)
    case dimensionOverflow(rows: Int, cols: Int)
    case elementCountMismatch(expected: Int, actual: Int)
    case scaleCountMismatch(expected: Int, actual: Int)
    case invalidMXFP8Columns(cols: Int)
    case inputLengthMismatch(expected: Int, actual: Int)
}

public struct FP8QuantizedMatrix: Sendable, Equatable {
    public let codes: [UInt8]
    public let scales: [Float]
    public let rows: Int
    public let cols: Int
    public let format: FP8Format
    public let granularity: FP8ScaleGranularity

    public init(
        codes: [UInt8],
        scales: [Float],
        rows: Int,
        cols: Int,
        format: FP8Format,
        granularity: FP8ScaleGranularity
    ) {
        self.codes = codes
        self.scales = scales
        self.rows = rows
        self.cols = cols
        self.format = format
        self.granularity = granularity
    }
}

public struct MXFP8QuantizedMatrix: Sendable, Equatable {
    public let codes: [UInt8]
    public let e8m0Scales: [UInt8]
    public let rows: Int
    public let cols: Int
    public let format: FP8Format

    public var blocksPerRow: Int { cols / FP8CodecCore.mxfp8BlockSize }

    public init(
        codes: [UInt8],
        e8m0Scales: [UInt8],
        rows: Int,
        cols: Int,
        format: FP8Format = .e4m3fn
    ) {
        self.codes = codes
        self.e8m0Scales = e8m0Scales
        self.rows = rows
        self.cols = cols
        self.format = format
    }
}

public enum FP8CodecCore {
    public static let mxfp8BlockSize = 32
    private static let float32QuietNaNBits: UInt32 = 0x7FC0_0000
    private static let float32InfBits: UInt32 = 0x7F80_0000
    private static let float32MinE8M0SubnormalBits: UInt32 = 0x0040_0000
    private static let maxMantissaFor1Point75: UInt32 = 0x0060_0000

    public static func decodeE4M3FN(_ byte: UInt8) -> Float {
        let signBit = UInt32(byte & 0x80) << 24
        let exp = (byte >> 3) & 0x0F
        let mant = byte & 0x07
        if exp == 15 && mant == 7 {
            return Float(bitPattern: signBit | float32QuietNaNBits)
        }
        if exp == 0 {
            if mant == 0 {
                return Float(bitPattern: signBit)
            }
            let shift = UInt32(mant).leadingZeroBitCount - 29
            let fExp = UInt32(120 - shift) << 23
            let fMant = (UInt32(mant) << (21 + shift)) & 0x007F_FFFF
            return Float(bitPattern: signBit | fExp | fMant)
        }
        let fExp = (UInt32(exp) + 120) << 23
        let fMant = UInt32(mant) << 20
        return Float(bitPattern: signBit | fExp | fMant)
    }

    public static func decodeE4M3FNToFloat16(_ byte: UInt8) -> Float16 {
        Float16(decodeE4M3FN(byte))
    }

    public static func encodeE4M3FN(_ value: Float) -> UInt8 {
        let bits = value.bitPattern
        let sign = UInt8((bits >> 24) & 0x80)
        let absBits = bits & 0x7FFF_FFFF
        if absBits > float32InfBits {
            return sign | 0x7F
        }
        if absBits >= 0x43E0_0000 {
            return sign | 0x7E
        }
        if absBits < 0x3C80_0000 {
            let scaled = abs(value) * 512.0
            let rounded = UInt8(scaled.rounded(.toNearestOrEven))
            return sign | rounded
        }
        var e4Exp = Int((absBits >> 23) & 0xFF) - 120
        let fMant = absBits & 0x007F_FFFF
        var q = fMant >> 20
        let rem = fMant & 0x000F_FFFF
        if rem > 0x0008_0000 || (rem == 0x0008_0000 && (q & 1) == 1) {
            q += 1
        }
        if q == 8 {
            q = 0
            e4Exp += 1
        }
        if e4Exp == 15 && q >= 7 {
            return sign | 0x7E
        }
        return sign | UInt8((e4Exp << 3) | Int(q))
    }

    public static func encodeE4M3FN(_ value: Float16) -> UInt8 {
        encodeE4M3FN(Float(value))
    }

    public static func decodeE5M2(_ byte: UInt8) -> Float {
        let signBit = UInt32(byte & 0x80) << 24
        let exp = (byte >> 2) & 0x1F
        let mant = byte & 0x03
        if exp == 31 {
            if mant == 0 {
                return Float(bitPattern: signBit | float32InfBits)
            }
            return Float(bitPattern: signBit | float32QuietNaNBits | (UInt32(mant) << 20))
        }
        if exp == 0 {
            if mant == 0 {
                return Float(bitPattern: signBit)
            }
            let shift = UInt32(mant).leadingZeroBitCount - 30
            let fExp = UInt32(112 - shift) << 23
            let fMant = (UInt32(mant) << (22 + shift)) & 0x007F_FFFF
            return Float(bitPattern: signBit | fExp | fMant)
        }
        let fExp = (UInt32(exp) + 112) << 23
        let fMant = UInt32(mant) << 21
        return Float(bitPattern: signBit | fExp | fMant)
    }

    public static func decodeE5M2ToFloat16(_ byte: UInt8) -> Float16 {
        Float16(decodeE5M2(byte))
    }

    public static func encodeE5M2(_ value: Float, saturate: Bool = false) -> UInt8 {
        let bits = value.bitPattern
        let sign = UInt8((bits >> 24) & 0x80)
        let absBits = bits & 0x7FFF_FFFF
        if absBits > float32InfBits {
            return sign | 0x7E
        }
        if absBits == float32InfBits {
            return sign | (saturate ? 0x7B : 0x7C)
        }
        if absBits >= 0x4770_0000 {
            return sign | (saturate ? 0x7B : 0x7C)
        }
        if absBits < 0x3880_0000 {
            let scaled = abs(value) * 65536.0
            let rounded = UInt8(scaled.rounded(.toNearestOrEven))
            return sign | rounded
        }
        var e5Exp = Int((absBits >> 23) & 0xFF) - 112
        let fMant = absBits & 0x007F_FFFF
        var q = fMant >> 21
        let rem = fMant & 0x001F_FFFF
        if rem > 0x0010_0000 || (rem == 0x0010_0000 && (q & 1) == 1) {
            q += 1
        }
        if q == 4 {
            q = 0
            e5Exp += 1
        }
        if e5Exp >= 31 {
            return sign | (saturate ? 0x7B : 0x7C)
        }
        return sign | UInt8((e5Exp << 2) | Int(q))
    }

    public static func encodeE5M2(_ value: Float16, saturate: Bool = false) -> UInt8 {
        encodeE5M2(Float(value), saturate: saturate)
    }

    public static func decode(_ byte: UInt8, format: FP8Format) -> Float {
        switch format {
        case .e4m3fn: decodeE4M3FN(byte)
        case .e5m2: decodeE5M2(byte)
        }
    }

    public static func encode(_ value: Float, format: FP8Format, saturate: Bool = true) -> UInt8 {
        switch format {
        case .e4m3fn: encodeE4M3FN(value)
        case .e5m2: encodeE5M2(value, saturate: saturate)
        }
    }

    public static func decodeE8M0(_ byte: UInt8) -> Float {
        if byte == 0xFF {
            return Float(bitPattern: float32QuietNaNBits)
        }
        if byte == 0 {
            return Float(bitPattern: float32MinE8M0SubnormalBits)
        }
        return Float(bitPattern: UInt32(byte) << 23)
    }

    public static func encodeE8M0(maxAbs: Float, format: FP8Format = .e4m3fn) -> UInt8 {
        if maxAbs.isNaN {
            return 0xFF
        }
        if maxAbs <= 0 {
            return 127
        }
        if maxAbs.isInfinite {
            return 254
        }
        let bits = maxAbs.bitPattern & 0x7FFF_FFFF
        let expBits = Int((bits >> 23) & 0xFF)
        if expBits == 0 {
            return 0
        }
        let mantissa = bits & 0x007F_FFFF
        var sharedExp = (expBits - 127) - format.maxNormalExponent
        if mantissa > maxMantissaFor1Point75 {
            sharedExp += 1
        }
        let biased = sharedExp + 127
        if biased <= 0 { return 0 }
        if biased >= 254 { return 254 }
        return UInt8(biased)
    }
}

extension FP8CodecCore {
    fileprivate static func validateMatrixCount(
        rows: Int,
        cols: Int,
        actual: Int
    ) throws(FP8CodecError) -> Int {
        guard rows > 0, cols > 0 else {
            throw .invalidDimensions(rows: rows, cols: cols)
        }
        let (expected, overflow) = rows.multipliedReportingOverflow(by: cols)
        guard !overflow else {
            throw .dimensionOverflow(rows: rows, cols: cols)
        }
        guard actual == expected else {
            throw .elementCountMismatch(expected: expected, actual: actual)
        }
        return expected
    }

    private static func computeScale(maxAbs: Float, format: FP8Format) -> Float {
        if maxAbs.isNaN || !maxAbs.isFinite || maxAbs <= 0 {
            return 1.0
        }
        return maxAbs / format.maxFinite
    }

    public static func quantizePerTensor(
        _ weights: [Float],
        rows: Int,
        cols: Int,
        format: FP8Format
    ) throws(FP8CodecError) -> FP8QuantizedMatrix {
        let count = try validateMatrixCount(rows: rows, cols: cols, actual: weights.count)
        var maxAbs: Float = 0
        var hasNaN = false
        for v in weights {
            if v.isNaN { hasNaN = true }
            let a = abs(v)
            if a > maxAbs { maxAbs = a }
        }
        let scale = hasNaN ? Float(1.0) : computeScale(maxAbs: maxAbs, format: format)
        var codes = [UInt8](repeating: 0, count: count)
        for i in 0 ..< count {
            codes[i] = encode(weights[i] / scale, format: format, saturate: true)
        }
        return FP8QuantizedMatrix(
            codes: codes,
            scales: [scale],
            rows: rows,
            cols: cols,
            format: format,
            granularity: .perTensor
        )
    }

    public static func quantizePerChannel(
        _ weights: [Float],
        rows: Int,
        cols: Int,
        format: FP8Format
    ) throws(FP8CodecError) -> FP8QuantizedMatrix {
        let count = try validateMatrixCount(rows: rows, cols: cols, actual: weights.count)
        var codes = [UInt8](repeating: 0, count: count)
        var scales = [Float](repeating: 1.0, count: rows)
        for r in 0 ..< rows {
            let base = r * cols
            var maxAbs: Float = 0
            var hasNaN = false
            for c in 0 ..< cols {
                let v = weights[base + c]
                if v.isNaN { hasNaN = true }
                let a = abs(v)
                if a > maxAbs { maxAbs = a }
            }
            let scale = hasNaN ? Float(1.0) : computeScale(maxAbs: maxAbs, format: format)
            scales[r] = scale
            for c in 0 ..< cols {
                codes[base + c] = encode(weights[base + c] / scale, format: format, saturate: true)
            }
        }
        return FP8QuantizedMatrix(
            codes: codes,
            scales: scales,
            rows: rows,
            cols: cols,
            format: format,
            granularity: .perChannel
        )
    }

    public static func quantizeMXFP8(
        _ weights: [Float],
        rows: Int,
        cols: Int,
        format: FP8Format = .e4m3fn
    ) throws(FP8CodecError) -> MXFP8QuantizedMatrix {
        let count = try validateMatrixCount(rows: rows, cols: cols, actual: weights.count)
        guard cols.isMultiple(of: mxfp8BlockSize) else {
            throw .invalidMXFP8Columns(cols: cols)
        }
        let blocksPerRow = cols / mxfp8BlockSize
        var codes = [UInt8](repeating: 0, count: count)
        var e8m0 = [UInt8](repeating: 127, count: rows * blocksPerRow)
        for r in 0 ..< rows {
            for b in 0 ..< blocksPerRow {
                let base = r * cols + b * mxfp8BlockSize
                var maxAbs: Float = 0
                var hasNaN = false
                for i in 0 ..< mxfp8BlockSize {
                    let v = weights[base + i]
                    if v.isNaN { hasNaN = true }
                    let a = abs(v)
                    if a > maxAbs { maxAbs = a }
                }
                let sByte = hasNaN ? UInt8(0xFF) : encodeE8M0(maxAbs: maxAbs, format: format)
                e8m0[r * blocksPerRow + b] = sByte
                let scale = sByte == 0xFF ? Float(1.0) : decodeE8M0(sByte)
                for i in 0 ..< mxfp8BlockSize {
                    codes[base + i] = encode(weights[base + i] / scale, format: format, saturate: true)
                }
            }
        }
        return MXFP8QuantizedMatrix(
            codes: codes,
            e8m0Scales: e8m0,
            rows: rows,
            cols: cols,
            format: format
        )
    }
}

extension FP8CodecCore {
    public static func dequantize(_ matrix: FP8QuantizedMatrix) throws(FP8CodecError) -> [Float] {
        let count = try validateMatrixCount(rows: matrix.rows, cols: matrix.cols, actual: matrix.codes.count)
        let expectedScales = matrix.granularity == .perTensor ? 1 : matrix.rows
        guard matrix.scales.count == expectedScales else {
            throw .scaleCountMismatch(expected: expectedScales, actual: matrix.scales.count)
        }
        var out = [Float](repeating: 0, count: count)
        for r in 0 ..< matrix.rows {
            let s = matrix.granularity == .perTensor ? matrix.scales[0] : matrix.scales[r]
            let base = r * matrix.cols
            for c in 0 ..< matrix.cols {
                out[base + c] = decode(matrix.codes[base + c], format: matrix.format) * s
            }
        }
        return out
    }

    public static func dequantizeMXFP8(_ matrix: MXFP8QuantizedMatrix) throws(FP8CodecError) -> [Float] {
        let count = try validateMatrixCount(rows: matrix.rows, cols: matrix.cols, actual: matrix.codes.count)
        guard matrix.cols.isMultiple(of: mxfp8BlockSize) else {
            throw .invalidMXFP8Columns(cols: matrix.cols)
        }
        let expectedScales = matrix.rows * matrix.blocksPerRow
        guard matrix.e8m0Scales.count == expectedScales else {
            throw .scaleCountMismatch(expected: expectedScales, actual: matrix.e8m0Scales.count)
        }
        var out = [Float](repeating: 0, count: count)
        for r in 0 ..< matrix.rows {
            for b in 0 ..< matrix.blocksPerRow {
                let s = decodeE8M0(matrix.e8m0Scales[r * matrix.blocksPerRow + b])
                let base = r * matrix.cols + b * mxfp8BlockSize
                for i in 0 ..< mxfp8BlockSize {
                    out[base + i] = decode(matrix.codes[base + i], format: matrix.format) * s
                }
            }
        }
        return out
    }

    public static func referenceGEMV(x: [Float], matrix: FP8QuantizedMatrix) throws(FP8CodecError) -> [Float] {
        _ = try validateMatrixCount(rows: matrix.rows, cols: matrix.cols, actual: matrix.codes.count)
        let expectedScales = matrix.granularity == .perTensor ? 1 : matrix.rows
        guard matrix.scales.count == expectedScales else {
            throw .scaleCountMismatch(expected: expectedScales, actual: matrix.scales.count)
        }
        guard x.count == matrix.cols else {
            throw .inputLengthMismatch(expected: matrix.cols, actual: x.count)
        }
        var out = [Float](repeating: 0, count: matrix.rows)
        for r in 0 ..< matrix.rows {
            let base = r * matrix.cols
            var acc: Float = 0
            for c in 0 ..< matrix.cols {
                acc = fma(decode(matrix.codes[base + c], format: matrix.format), x[c], acc)
            }
            let s = matrix.granularity == .perTensor ? matrix.scales[0] : matrix.scales[r]
            out[r] = acc * s
        }
        return out
    }

    public static func referenceMXFP8GEMV(x: [Float], matrix: MXFP8QuantizedMatrix) throws(FP8CodecError) -> [Float] {
        _ = try validateMatrixCount(rows: matrix.rows, cols: matrix.cols, actual: matrix.codes.count)
        guard matrix.cols.isMultiple(of: mxfp8BlockSize) else {
            throw .invalidMXFP8Columns(cols: matrix.cols)
        }
        let expectedScales = matrix.rows * matrix.blocksPerRow
        guard matrix.e8m0Scales.count == expectedScales else {
            throw .scaleCountMismatch(expected: expectedScales, actual: matrix.e8m0Scales.count)
        }
        guard x.count == matrix.cols else {
            throw .inputLengthMismatch(expected: matrix.cols, actual: x.count)
        }
        var out = [Float](repeating: 0, count: matrix.rows)
        for r in 0 ..< matrix.rows {
            var rowAcc: Float = 0
            for b in 0 ..< matrix.blocksPerRow {
                let s = decodeE8M0(matrix.e8m0Scales[r * matrix.blocksPerRow + b])
                let base = r * matrix.cols + b * mxfp8BlockSize
                let xBase = b * mxfp8BlockSize
                var blkDot: Float = 0
                for i in 0 ..< mxfp8BlockSize {
                    blkDot = fma(decode(matrix.codes[base + i], format: matrix.format), x[xBase + i], blkDot)
                }
                rowAcc += blkDot * s
            }
            out[r] = rowAcc
        }
        return out
    }
}

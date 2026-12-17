import Foundation

public enum SKCode: Int32, CaseIterable, Sendable, Codable {
    case s1_5 = 1
    case s2K = 2
    case s3K = 3
    case s4K = 4
    case s5K = 5
    case s6K = 6
    case s2E8P = 7
    case s8K = 8

    public var superblockBytes: Int {
        switch self {
        case .s1_5: 58
        case .s2K, .s2E8P: 70
        case .s3K: 102
        case .s4K: 134
        case .s5K: 166
        case .s6K: 198
        case .s8K: 262
        }
    }

    public var bitsPerWeightApprox: Double {
        Double(superblockBytes * 8) / 256.0
    }
}

public enum SKSuperblockCodec {
    public static let superblockElements = 256
    public static let subblockElements = 64

    public static let e8pTable: [UInt8] = [
        0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0,
        2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 0, 2,
        0, 2, 2, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0,
        0, 2, 0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0,
        0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 0, 0, 0,
        0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0, 2, 2, 0, 0,
        0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 2, 0, 2,
        0, 0, 0, 0, 0, 0, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0,
        0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0,
        0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 4, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 0, 2, 0, 0, 0,
        2, 2, 2, 0, 0, 2, 0, 0, 2, 2, 2, 0, 0, 0, 2, 0, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 0, 2, 2, 0, 0, 0,
        2, 2, 0, 2, 0, 2, 0, 0, 2, 2, 0, 2, 0, 0, 2, 0, 2, 2, 0, 2, 0, 0, 0, 2, 2, 2, 0, 0, 2, 2, 0, 0,
        2, 2, 0, 0, 2, 0, 2, 0, 2, 2, 0, 0, 2, 0, 0, 2, 2, 2, 0, 0, 0, 2, 2, 0, 2, 2, 0, 0, 0, 2, 0, 2,
        2, 2, 0, 0, 0, 0, 2, 2, 2, 0, 2, 2, 2, 0, 0, 0, 2, 0, 2, 2, 0, 2, 0, 0, 2, 0, 2, 2, 0, 0, 2, 0,
        2, 0, 2, 2, 0, 0, 0, 2, 2, 0, 2, 0, 2, 2, 0, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 0, 2,
        2, 0, 2, 0, 0, 2, 2, 0, 2, 0, 2, 0, 0, 2, 0, 2, 2, 0, 2, 0, 0, 0, 2, 2, 2, 0, 0, 2, 2, 2, 0, 0,
        2, 0, 0, 2, 2, 0, 2, 0, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 0, 2, 2, 0, 2, 0, 0, 2, 0, 2, 0, 2,
        2, 0, 0, 2, 0, 0, 2, 2, 2, 0, 0, 0, 2, 2, 2, 0, 2, 0, 0, 0, 2, 2, 0, 2, 2, 0, 0, 0, 2, 0, 2, 2,
        2, 0, 0, 0, 0, 2, 2, 2, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 0, 2, 0, 0, 0, 2, 2, 2, 0, 0, 2, 0,
        0, 2, 2, 2, 0, 0, 0, 2, 0, 2, 2, 0, 2, 2, 0, 0, 0, 2, 2, 0, 2, 0, 2, 0, 0, 2, 2, 0, 2, 0, 0, 2,
        0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 0, 2, 0, 2, 2, 0, 0, 0, 2, 2, 0, 2, 0, 2, 2, 2, 0, 0,
        0, 2, 0, 2, 2, 0, 2, 0, 0, 2, 0, 2, 2, 0, 0, 2, 0, 2, 0, 2, 0, 2, 2, 0, 0, 2, 0, 2, 0, 2, 0, 2,
        0, 2, 0, 2, 0, 0, 2, 2, 0, 2, 0, 0, 2, 2, 2, 0, 0, 2, 0, 0, 2, 2, 0, 2, 0, 2, 0, 0, 2, 0, 2, 2,
        0, 2, 0, 0, 0, 2, 2, 2, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 0, 2, 0, 0, 0, 2, 2, 2, 0, 0, 2,
        0, 0, 2, 2, 0, 2, 2, 0, 0, 0, 2, 2, 0, 2, 0, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 0, 2, 2, 2, 0,
        0, 0, 2, 0, 2, 2, 0, 2, 0, 0, 2, 0, 2, 0, 2, 2, 0, 0, 2, 0, 0, 2, 2, 2, 0, 0, 0, 2, 2, 2, 2, 0,
        0, 0, 0, 2, 2, 2, 0, 2, 0, 0, 0, 2, 2, 0, 2, 2, 0, 0, 0, 2, 0, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2,
        3, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1,
        1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 3,
        2, 2, 2, 2, 2, 2, 0, 0, 2, 2, 2, 2, 2, 0, 2, 0, 2, 2, 2, 2, 2, 0, 0, 2, 2, 2, 2, 2, 0, 2, 2, 0,
        2, 2, 2, 2, 0, 2, 0, 2, 2, 2, 2, 2, 0, 0, 2, 2, 2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 0, 2,
        2, 2, 2, 0, 2, 0, 2, 2, 2, 2, 2, 0, 0, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2, 0, 2, 2, 2, 0, 2,
        2, 2, 0, 2, 2, 0, 2, 2, 2, 2, 0, 2, 0, 2, 2, 2, 2, 2, 0, 0, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 0,
        2, 0, 2, 2, 2, 2, 0, 2, 2, 0, 2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 0, 2, 2, 2, 2, 0, 2, 0, 2, 2, 2, 2,
        2, 0, 0, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 0, 0, 2, 2, 2, 2, 2, 0, 2, 0, 2, 2, 2, 2, 0, 2, 2,
        0, 2, 2, 2, 0, 2, 2, 2, 0, 2, 2, 0, 2, 2, 2, 2, 0, 2, 0, 2, 2, 2, 2, 2, 0, 0, 2, 2, 2, 2, 2, 2,
        3, 3, 1, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 3, 1, 1, 3, 1, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1,
        3, 1, 1, 1, 1, 3, 1, 1, 3, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 1, 3, 1, 3, 3, 1, 1, 1, 1, 1,
        1, 3, 1, 3, 1, 1, 1, 1, 1, 3, 1, 1, 3, 1, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 1, 3, 1,
        1, 3, 1, 1, 1, 1, 1, 3, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 3, 1, 1, 3, 1, 1,
        1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 1, 3, 1, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1,
        1, 1, 1, 3, 1, 1, 3, 1, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 3, 1, 3, 1,
        1, 1, 1, 1, 3, 1, 1, 3, 1, 1, 1, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 1, 3, 3,
        4, 2, 0, 2, 0, 0, 0, 0, 4, 2, 0, 0, 0, 2, 0, 0, 4, 2, 0, 0, 0, 0, 0, 2, 4, 0, 2, 0, 2, 0, 0, 0,
        4, 0, 2, 0, 0, 0, 2, 0, 4, 0, 0, 2, 0, 2, 0, 0, 4, 0, 0, 2, 0, 0, 0, 2, 4, 0, 0, 0, 2, 0, 2, 0,
        4, 0, 0, 0, 0, 2, 0, 2, 2, 4, 0, 2, 0, 0, 0, 0, 2, 4, 0, 0, 0, 2, 0, 0, 2, 4, 0, 0, 0, 0, 0, 2,
        0, 4, 2, 2, 0, 0, 0, 0, 0, 4, 2, 0, 0, 2, 0, 0, 0, 4, 2, 0, 0, 0, 0, 2, 0, 4, 0, 2, 2, 0, 0, 0,
        0, 4, 0, 2, 0, 0, 2, 0, 0, 4, 0, 0, 2, 2, 0, 0, 0, 4, 0, 0, 2, 0, 0, 2, 0, 4, 0, 0, 0, 2, 2, 0,
        0, 4, 0, 0, 0, 0, 2, 2, 2, 0, 4, 0, 2, 0, 0, 0, 2, 0, 4, 0, 0, 0, 2, 0, 0, 2, 4, 2, 0, 0, 0, 0,
        0, 2, 4, 0, 0, 2, 0, 0, 0, 2, 4, 0, 0, 0, 0, 2, 0, 0, 4, 2, 0, 2, 0, 0, 0, 0, 4, 2, 0, 0, 0, 2,
        0, 0, 4, 0, 2, 0, 2, 0, 0, 0, 4, 0, 0, 2, 0, 2, 2, 2, 0, 4, 0, 0, 0, 0, 2, 0, 0, 4, 0, 2, 0, 0,
        2, 0, 0, 4, 0, 0, 0, 2, 0, 2, 2, 4, 0, 0, 0, 0, 0, 2, 0, 4, 2, 0, 0, 0, 0, 2, 0, 4, 0, 0, 2, 0,
        0, 0, 2, 4, 0, 2, 0, 0, 0, 0, 2, 4, 0, 0, 0, 2, 0, 0, 0, 4, 2, 2, 0, 0, 0, 0, 0, 4, 2, 0, 0, 2,
        0, 0, 0, 4, 0, 2, 2, 0, 0, 0, 0, 4, 0, 0, 2, 2, 2, 0, 2, 0, 4, 0, 0, 0, 2, 0, 0, 0, 4, 0, 2, 0,
        0, 2, 0, 2, 4, 0, 0, 0, 0, 2, 0, 0, 4, 2, 0, 0, 0, 2, 0, 0, 4, 0, 0, 2, 0, 0, 2, 0, 4, 0, 2, 0,
        0, 0, 0, 2, 4, 2, 0, 0, 0, 0, 0, 2, 4, 0, 0, 2, 0, 0, 0, 0, 4, 2, 0, 2, 2, 2, 0, 0, 0, 4, 0, 0,
        2, 0, 0, 2, 0, 4, 0, 0, 2, 0, 0, 0, 0, 4, 0, 2, 0, 2, 2, 0, 0, 4, 0, 0, 0, 2, 0, 0, 2, 4, 0, 0,
        0, 2, 0, 0, 0, 4, 2, 0, 0, 0, 2, 2, 0, 4, 0, 0, 0, 0, 2, 0, 0, 4, 0, 2, 0, 0, 0, 2, 2, 4, 0, 0,
        0, 0, 0, 2, 0, 4, 2, 0, 0, 0, 0, 0, 2, 4, 0, 2, 0, 0, 0, 0, 0, 4, 2, 2, 2, 0, 2, 0, 0, 0, 4, 0,
        2, 0, 0, 0, 2, 0, 4, 0, 0, 2, 0, 2, 0, 0, 4, 0, 0, 2, 0, 0, 0, 2, 4, 0, 0, 2, 0, 0, 0, 0, 4, 2,
        0, 0, 2, 0, 2, 0, 4, 0, 0, 0, 0, 2, 0, 2, 4, 0, 0, 0, 0, 2, 0, 0, 4, 2, 0, 0, 0, 0, 0, 2, 4, 2,
        2, 2, 0, 0, 0, 0, 0, 4, 2, 0, 0, 2, 0, 0, 0, 4, 2, 0, 0, 0, 0, 2, 0, 4, 0, 2, 2, 0, 0, 0, 0, 4,
        0, 2, 0, 0, 2, 0, 0, 4, 0, 2, 0, 0, 0, 0, 2, 4, 0, 0, 2, 2, 0, 0, 0, 4, 0, 0, 2, 0, 0, 2, 0, 4,
        0, 0, 0, 2, 2, 0, 0, 4, 0, 0, 0, 2, 0, 0, 2, 4, 0, 0, 0, 0, 2, 2, 0, 4, 0, 0, 0, 0, 0, 2, 2, 4,
    ]
}

extension SKSuperblockCodec {
    public static func encodeMatrix(_ weights: [Float], rows: Int, cols: Int, code: SKCode) -> [UInt8] {
        precondition(rows > 0 && cols > 0 && cols.isMultiple(of: superblockElements))
        precondition(weights.count == rows * cols)
        let nsb = cols / superblockElements
        let sbb = code.superblockBytes
        var out = [UInt8](repeating: 0, count: rows * nsb * sbb)
        for r in 0 ..< rows {
            for sb in 0 ..< nsb {
                let srcOff = r * cols + sb * superblockElements
                let dstOff = (r * nsb + sb) * sbb
                encodeBlock(Array(weights[srcOff ..< (srcOff + superblockElements)]), code: code, into: &out, at: dstOff)
            }
        }
        return out
    }

    public static func dequantizeMatrix(_ bytes: [UInt8], rows: Int, cols: Int, code: SKCode) -> [Float] {
        precondition(rows > 0 && cols > 0 && cols.isMultiple(of: superblockElements))
        let nsb = cols / superblockElements
        let sbb = code.superblockBytes
        precondition(bytes.count == rows * nsb * sbb)
        var out = [Float](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            for sb in 0 ..< nsb {
                let srcOff = (r * nsb + sb) * sbb
                let dstOff = r * cols + sb * superblockElements
                dequantizeBlock(bytes, at: srcOff, code: code, into: &out, at: dstOff)
            }
        }
        return out
    }

    private static func encodeBlock(_ block: [Float], code: SKCode, into out: inout [UInt8], at off: Int) {
        let maxAbs = max(block.map { abs($0) }.max() ?? 0, 1e-6)
        let gridMax = codeGridMax(code)
        let d = Float16(min(maxAbs / gridMax, Float(Float16.greatestFiniteMagnitude)))
        let dBits = d.bitPattern
        out[off] = UInt8(dBits & 0xFF)
        out[off + 1] = UInt8(dBits >> 8)
        let dVal = max(Float(d), 1e-6)
        var subScales = [Float](repeating: 1.0, count: 4)
        for g in 0 ..< 4 {
            let gSlice = block[(g * 64) ..< ((g + 1) * 64)]
            let gMax = gSlice.map { abs($0) }.max() ?? 0
            let u = UInt8(min(255, max(1, Int((gMax / (dVal * gridMax) * 255.0).rounded()))))
            out[off + 2 + g] = u
            subScales[g] = dVal * (Float(u) / 255.0)
        }
        encodePayload(block, subScales: subScales, code: code, into: &out, payloadOffset: off + 6)
    }

    private static func codeGridMax(_ code: SKCode) -> Float {
        switch code {
        case .s1_5: 1.0
        case .s2K: 1.5
        case .s3K: 3.5
        case .s4K: 7.5
        case .s5K: 15.5
        case .s6K: 31.5
        case .s2E8P: 4.0
        case .s8K: 127.0
        }
    }

    private static func encodePayload(
        _ block: [Float], subScales: [Float], code: SKCode, into out: inout [UInt8], payloadOffset: Int
    ) {
        switch code {
        case .s1_5: encodeS15(block, subScales: subScales, into: &out, payloadOffset: payloadOffset)
        case .s2E8P: encodeE8P(block, subScales: subScales, into: &out, payloadOffset: payloadOffset)
        case .s8K:
            for j in 0 ..< 256 {
                let q = Int8(min(127, max(-127, Int((block[j] / subScales[j >> 6]).rounded()))))
                out[payloadOffset + j] = UInt8(bitPattern: q)
            }
        case .s2K, .s3K, .s4K, .s5K, .s6K:
            encodeUniformK(block, subScales: subScales, code: code, into: &out, payloadOffset: payloadOffset)
        }
    }

    private static func encodeS15(
        _ block: [Float], subScales: [Float], into out: inout [UInt8], payloadOffset: Int
    ) {
        let pow3 = [1, 3, 9, 27, 81]
        for b in 0 ..< 52 {
            var byteVal = 0
            for d in 0 ..< 5 {
                let idx = b * 5 + d
                let t = idx < 256 ? min(2, max(0, Int((block[idx] / subScales[idx >> 6]).rounded()) + 1)) : 1
                byteVal += t * pow3[d]
            }
            out[payloadOffset + b] = UInt8(byteVal)
        }
    }

    private static func encodeE8P(
        _ block: [Float], subScales: [Float], into out: inout [UInt8], payloadOffset: Int
    ) {
        for g8 in 0 ..< 32 {
            var bestIdx = 0
            var bestSigns: UInt8 = 0
            var bestErr = Float.infinity
            let base = g8 * 8
            for idx in 0 ..< 256 {
                var err: Float = 0
                var signs: UInt8 = 0
                for k in 0 ..< 8 {
                    let target = block[base + k] / subScales[(base + k) >> 6]
                    let mag = Float(e8pTable[idx * 8 + k])
                    let signedMag = target < 0 ? -mag : mag
                    if target < 0 { signs |= UInt8(1 << k) }
                    let diff = target - signedMag
                    err += diff * diff
                }
                if err < bestErr {
                    bestErr = err; bestIdx = idx; bestSigns = signs
                }
            }
            out[payloadOffset + 2 * g8] = UInt8(bestIdx)
            out[payloadOffset + 2 * g8 + 1] = bestSigns
        }
    }

    private static func encodeUniformK(
        _ block: [Float], subScales: [Float], code: SKCode, into out: inout [UInt8], payloadOffset: Int
    ) {
        let bits = Int(code.rawValue)
        let maxQ = (1 << bits) - 1
        let center = Float(maxQ) * 0.5
        for j in 0 ..< 256 {
            let q = min(maxQ, max(0, Int((block[j] / subScales[j >> 6] + center).rounded())))
            if bits <= 3 {
                out[payloadOffset + (j >> 2)] |= UInt8((q & 3) << (2 * (j & 3)))
                if bits == 3 { out[payloadOffset + 64 + (j >> 3)] |= UInt8(((q >> 2) & 1) << (j & 7)) }
            } else {
                out[payloadOffset + (j >> 1)] |= UInt8((q & 15) << (4 * (j & 1)))
                if bits == 5 { out[payloadOffset + 128 + (j >> 3)] |= UInt8(((q >> 4) & 1) << (j & 7)) }
                if bits == 6 { out[payloadOffset + 128 + (j >> 2)] |= UInt8(((q >> 4) & 3) << (2 * (j & 3))) }
            }
        }
    }
}

extension SKSuperblockCodec {
    private static func dequantizeBlock(
        _ bytes: [UInt8], at off: Int, code: SKCode, into out: inout [Float], at dstOff: Int
    ) {
        let dBits = UInt16(bytes[off]) | (UInt16(bytes[off + 1]) << 8)
        let dVal = Float(Float16(bitPattern: dBits))
        let pl = off + 6
        for j in 0 ..< 256 {
            let eff = dVal * (Float(bytes[off + 2 + (j >> 6)]) / 255.0)
            out[dstOff + j] = eff * dequantizePayloadElem(bytes, pl: pl, j: j, code: code)
        }
    }

    private static func dequantizePayloadElem(_ bytes: [UInt8], pl: Int, j: Int, code: SKCode) -> Float {
        switch code {
        case .s1_5:
            let pow3 = [1, 3, 9, 27, 81]
            let b = Int(bytes[pl + j / 5])
            return Float((b / pow3[j % 5]) % 3) - 1.0
        case .s2E8P:
            let g8 = j >> 3
            let idx = Int(bytes[pl + 2 * g8])
            let sg = bytes[pl + 2 * g8 + 1]
            let mag = Float(e8pTable[idx * 8 + (j & 7)])
            return ((sg >> (j & 7)) & 1) != 0 ? -mag : mag
        case .s8K:
            return Float(Int8(bitPattern: bytes[pl + j]))
        case .s2K, .s3K:
            var q = Int((bytes[pl + (j >> 2)] >> (2 * (j & 3))) & 3)
            if code == .s3K { q |= Int((bytes[pl + 64 + (j >> 3)] >> (j & 7)) & 1) << 2 }
            return Float(q) - (code == .s2K ? 1.5 : 3.5)
        case .s4K, .s5K, .s6K:
            var q = Int((bytes[pl + (j >> 1)] >> (4 * (j & 1))) & 15)
            if code == .s5K { q |= Int((bytes[pl + 128 + (j >> 3)] >> (j & 7)) & 1) << 4 }
            if code == .s6K { q |= Int((bytes[pl + 128 + (j >> 2)] >> (2 * (j & 3))) & 3) << 4 }
            return Float(q) - (code == .s4K ? 7.5 : (code == .s5K ? 15.5 : 31.5))
        }
    }
}

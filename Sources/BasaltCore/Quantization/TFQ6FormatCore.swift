import Foundation

public enum TFQ6FormatError: Error, Sendable, Equatable {
    case invalidMagic(UInt32)
    case invalidVersion(UInt32)
    case invalidFlags(UInt32)
    case invalidRate(Int)
    case misaligned(section: String, offset: UInt64)
    case truncated(expected: Int, actual: Int)
    case overlapOrOverflow(section: String)
    case invalidName(index: Int, reason: String)
    case invalidDimensions(name: String, rows: UInt32, cols: UInt32)
    case invalidMetadata(name: String, reason: String)
    case checksumMismatch(name: String, expected: UInt64, actual: UInt64)
}

public enum TFQ6Constants {
    public static let magicTFP6: UInt32 = 0x3650_4654
    public static let formatVersion: UInt32 = 6
    public static let align16K: UInt64 = 16_384
    public static let headerBytes = 64
    public static let metaBytes = 128
    public static let trellisWindowBits: UInt32 = 18
    public static let trellisMask: UInt32 = 0x0003_FFFF
    public static let seed: UInt32 = 0x9E37_5A5A
    public static let flagHasSU: UInt32 = 1 << 0
    public static let flagHasSV: UInt32 = 1 << 1
    public static let flagPerRowBlkRate: UInt32 = 1 << 2
    public static let flagA8Hadamard: UInt32 = 1 << 3
    public static let validHeaderFlags: UInt32 = flagA8Hadamard
    public static let validMetaFlags: UInt32 = flagHasSU | flagHasSV | flagPerRowBlkRate | flagA8Hadamard
    public static let noVec: UInt32 = 0xFFFF_FFFF
    public static let m0: [UInt32] = [0x6A09_E667, 0xBB67_AE85, 0x3C6E_F373, 0xA54F_F53B]
    public static let m1: [UInt32] = [0x510E_527F, 0x9B05_688D, 0x1F83_D9AB, 0x5BE0_CD19]
    public static let invSqrt128: Float = 0.08838834764831845
    public static let invSqrt128Double: Double = 1.0 / 128.0.squareRoot()
    public static let validRatesX2: ClosedRange<Int> = 1 ... 12

    public static func alignUp16K(_ value: UInt64) -> UInt64 {
        let mask = align16K - 1
        return (value &+ mask) & ~mask
    }

    public static func alignUp8(_ value: UInt64) -> UInt64 {
        (value &+ 7) & ~7
    }

    public static func padTo128(_ dim: Int) -> Int {
        ((dim + 127) / 128) * 128
    }
}

public struct TFQ6RateSpec: Sendable, Equatable {
    public let rateX2: Int
    public let coarseBits: Int
    public let fineBits: Int
    public let aMul: Int
    public let bMul: Int
    public let biasByte: UInt32
    public let coarseWords: Int
    public let totalWords: Int
    public let unitBits: UInt32

    public var unitFloat: Float { Float(bitPattern: unitBits) }
    public var fineWords: Int { totalWords - coarseWords }
    public var block128Words: Int { totalWords * 64 }
    public var bitsPerWeight: Double { Double(rateX2) * 0.5 }
    public var biasSWAR: UInt32 { biasByte &* 0x0101_0101 }

    public struct Coeffs: Sendable, Equatable {
        public let aMul: Int
        public let bMul: Int
        public let biasByte: UInt32
        public init(_ aMul: Int, _ bMul: Int, _ biasByte: UInt32) {
            self.aMul = aMul; self.bMul = bMul; self.biasByte = biasByte
        }
    }

    public struct WordLayout: Sendable, Equatable {
        public let coarse: Int
        public let total: Int
        public init(_ coarse: Int, _ total: Int) {
            self.coarse = coarse; self.total = total
        }
    }

    public init(
        rateX2: Int,
        coarseBits: Int,
        fineBits: Int,
        coeffs: Coeffs,
        words: WordLayout,
        unitBits: UInt32
    ) {
        self.rateX2 = rateX2
        self.coarseBits = coarseBits
        self.fineBits = fineBits
        self.aMul = coeffs.aMul
        self.bMul = coeffs.bMul
        self.biasByte = coeffs.biasByte
        self.coarseWords = words.coarse
        self.totalWords = words.total
        self.unitBits = unitBits
    }

    public static let allSpecs: [TFQ6RateSpec] = [
        TFQ6RateSpec(rateX2: 1, coarseBits: 2, fineBits: 0, coeffs: .init(1, 0, 98), words: .init(4, 4), unitBits: 0x3D99_999A),
        TFQ6RateSpec(rateX2: 2, coarseBits: 4, fineBits: 0, coeffs: .init(1, 0, 98), words: .init(8, 8), unitBits: 0x3DC2_8F5C),
        TFQ6RateSpec(rateX2: 3, coarseBits: 6, fineBits: 0, coeffs: .init(1, 0, 98), words: .init(12, 12), unitBits: 0x3DD1_EB85),
        TFQ6RateSpec(rateX2: 4, coarseBits: 8, fineBits: 0, coeffs: .init(1, 0, 98), words: .init(16, 16), unitBits: 0x3DE5_6042),
        TFQ6RateSpec(rateX2: 5, coarseBits: 6, fineBits: 1, coeffs: .init(1, 6, 92), words: .init(12, 20), unitBits: 0x3DC7_AE14),
        TFQ6RateSpec(rateX2: 6, coarseBits: 8, fineBits: 1, coeffs: .init(1, 5, 93), words: .init(16, 24), unitBits: 0x3DD9_1687),
        TFQ6RateSpec(rateX2: 7, coarseBits: 6, fineBits: 2, coeffs: .init(1, 3, 89), words: .init(12, 28), unitBits: 0x3DCC_CCCD),
        TFQ6RateSpec(rateX2: 8, coarseBits: 8, fineBits: 2, coeffs: .init(2, 5, 53), words: .init(16, 32), unitBits: 0x3D54_FDF4),
        TFQ6RateSpec(rateX2: 9, coarseBits: 6, fineBits: 3, coeffs: .init(3, 5, 3), words: .init(12, 36), unitBits: 0x3CFD_F3B6),
        TFQ6RateSpec(rateX2: 10, coarseBits: 8, fineBits: 3, coeffs: .init(3, 5, 3), words: .init(16, 40), unitBits: 0x3CFD_F3B6),
        TFQ6RateSpec(rateX2: 11, coarseBits: 6, fineBits: 4, coeffs: .init(3, 2, 8), words: .init(12, 44), unitBits: 0x3D13_74BC),
        TFQ6RateSpec(rateX2: 12, coarseBits: 8, fineBits: 4, coeffs: .init(3, 2, 8), words: .init(16, 48), unitBits: 0x3D16_BB99),
    ]

    public static func spec(forRateX2 rateX2: Int) throws(TFQ6FormatError) -> TFQ6RateSpec {
        guard TFQ6Constants.validRatesX2.contains(rateX2) else {
            throw .invalidRate(rateX2)
        }
        return allSpecs[rateX2 - 1]
    }
}

public enum TFQ6XXH64 {
    private static let p1: UInt64 = 0x9E37_79B1_85EB_CA87
    private static let p2: UInt64 = 0xC2B2_AE3D_27D4_EB4F
    private static let p3: UInt64 = 0x1656_67B1_9E37_79F9
    private static let p4: UInt64 = 0x85EB_CA77_C2B2_AE63
    private static let p5: UInt64 = 0x27D4_EB2F_1656_67C5

    @inline(__always)
    private static func rotl(_ x: UInt64, _ r: Int) -> UInt64 {
        (x << r) | (x >> (64 - r))
    }

    @inline(__always)
    private static func round(_ acc: UInt64, _ inp: UInt64) -> UInt64 {
        rotl(acc &+ (inp &* p2), 31) &* p1
    }

    @inline(__always)
    private static func merge(_ acc: UInt64, _ val: UInt64) -> UInt64 {
        ((acc ^ round(0, val)) &* p1) &+ p4
    }

    public static func hash(_ bytes: UnsafeRawBufferPointer, seed: UInt64 = 0) -> UInt64 {
        let n = bytes.count
        var p = 0
        var h: UInt64
        if n >= 32 {
            var v1 = seed &+ p1 &+ p2
            var v2 = seed &+ p2
            var v3 = seed
            var v4 = seed &- p1
            while p + 32 <= n {
                v1 = round(v1, readLE64(bytes, p))
                v2 = round(v2, readLE64(bytes, p + 8))
                v3 = round(v3, readLE64(bytes, p + 16))
                v4 = round(v4, readLE64(bytes, p + 24))
                p += 32
            }
            h = rotl(v1, 1) &+ rotl(v2, 7) &+ rotl(v3, 12) &+ rotl(v4, 18)
            h = merge(h, v1)
            h = merge(h, v2)
            h = merge(h, v3)
            h = merge(h, v4)
        } else {
            h = seed &+ p5
        }
        h = h &+ UInt64(n)
        while p + 8 <= n {
            h ^= round(0, readLE64(bytes, p))
            h = (rotl(h, 27) &* p1) &+ p4
            p += 8
        }
        if p + 4 <= n {
            h ^= UInt64(readLE32(bytes, p)) &* p1
            h = (rotl(h, 23) &* p2) &+ p3
            p += 4
        }
        while p < n {
            h ^= UInt64(bytes[p]) &* p5
            h = rotl(h, 11) &* p1
            p += 1
        }
        h ^= h >> 33
        h = h &* p2
        h ^= h >> 29
        h = h &* p3
        h ^= h >> 32
        return h
    }

    public static func hash(_ data: Data, seed: UInt64 = 0) -> UInt64 {
        data.withUnsafeBytes { hash($0, seed: seed) }
    }

    public static func hashWords(_ words: [UInt32], seed: UInt64 = 0) -> UInt64 {
        var bytes = [UInt8]()
        bytes.reserveCapacity(words.count * 4)
        for w in words {
            let le = w.littleEndian
            bytes.append(UInt8(truncatingIfNeeded: le))
            bytes.append(UInt8(truncatingIfNeeded: le >> 8))
            bytes.append(UInt8(truncatingIfNeeded: le >> 16))
            bytes.append(UInt8(truncatingIfNeeded: le >> 24))
        }
        return bytes.withUnsafeBytes { hash($0, seed: seed) }
    }
}

@inline(__always)
func readLE16(_ b: UnsafeRawBufferPointer, _ off: Int) -> UInt16 {
    UInt16(b[off]) | (UInt16(b[off + 1]) << 8)
}

@inline(__always)
func readLE32(_ b: UnsafeRawBufferPointer, _ off: Int) -> UInt32 {
    UInt32(b[off])
        | (UInt32(b[off + 1]) << 8)
        | (UInt32(b[off + 2]) << 16)
        | (UInt32(b[off + 3]) << 24)
}

@inline(__always)
func readLE64(_ b: UnsafeRawBufferPointer, _ off: Int) -> UInt64 {
    UInt64(readLE32(b, off)) | (UInt64(readLE32(b, off + 4)) << 32)
}

func appendLE16(_ out: inout Data, _ v: UInt16) {
    let le = v.littleEndian
    Swift::withUnsafeBytes(of: le) { out.append(contentsOf: $0) }
}

func appendLE32(_ out: inout Data, _ v: UInt32) {
    let le = v.littleEndian
    Swift::withUnsafeBytes(of: le) { out.append(contentsOf: $0) }
}

func appendLE64(_ out: inout Data, _ v: UInt64) {
    let le = v.littleEndian
    Swift::withUnsafeBytes(of: le) { out.append(contentsOf: $0) }
}

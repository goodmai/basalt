import Foundation

public struct TFQ6RefMatrix: Sendable {
    public struct Shape: Sendable {
        public let rows: Int
        public let cols: Int
        public let origRows: Int
        public let origCols: Int
        public init(rows: Int, cols: Int, origRows: Int = 0, origCols: Int = 0) {
            self.rows = rows; self.cols = cols; self.origRows = origRows; self.origCols = origCols
        }
    }

    public struct Equilibration: Sendable {
        public let su: [UInt16]?
        public let sv: [UInt16]?
        public static let none = Equilibration(su: nil, sv: nil)
        public init(su: [UInt16]? = nil, sv: [UInt16]? = nil) {
            self.su = su; self.sv = sv
        }
    }

    public let words: [UInt32]
    public let scales: [UInt16]
    public let rows: Int
    public let cols: Int
    public let rowBlockRates: [Int]
    public let su: [UInt16]?
    public let sv: [UInt16]?
    public let origRows: Int
    public let origCols: Int

    public init(
        words: [UInt32], scales: [UInt16],
        shape: Shape,
        rowBlockRates: [Int],
        equilibration: Equilibration = .none
    ) {
        self.words = words; self.scales = scales
        self.rows = shape.rows; self.cols = shape.cols
        self.origRows = shape.origRows; self.origCols = shape.origCols
        self.rowBlockRates = rowBlockRates
        self.su = equilibration.su; self.sv = equilibration.sv
    }
}

public enum TFQ6ReferenceMath {
    @inline(__always)
    public static func ror18_7(_ x: UInt32) -> UInt32 {
        ((x >> 7) | (x << 11)) & TFQ6Constants.trellisMask
    }

    public static func packTile(coarseSymbols: [UInt32], fineValues: [UInt8]?, rateX2: Int) throws(TFQ6FormatError) -> [UInt32] {
        let spec = try TFQ6RateSpec.spec(forRateX2: rateX2)
        guard coarseSymbols.count == 64 else { throw .invalidMetadata(name: "tile", reason: "expected 64 coarse symbols") }
        var words = [UInt32](repeating: 0, count: spec.totalWords)
        var bitPos = 0
        for t in 0 ..< 64 {
            let sym = coarseSymbols[t] & ((1 << spec.coarseBits) - 1)
            for b in stride(from: spec.coarseBits - 1, through: 0, by: -1) {
                if ((sym >> b) & 1) != 0 { words[bitPos >> 5] |= 1 << (31 - (bitPos & 31)) }
                bitPos += 1
            }
        }
        if spec.fineBits > 0 {
            guard let fv = fineValues, fv.count == 256 else { throw .invalidMetadata(name: "tile", reason: "expected 256 fine values") }
            packFinePlanar(fv: fv, spec: spec, words: &words)
        }
        return words
    }

    private static func packFinePlanar(fv: [UInt8], spec: TFQ6RateSpec, words: inout [UInt32]) {
        let mask = UInt32((1 << spec.fineBits) - 1)
        var sSyms = [UInt32](repeating: 0, count: 64)
        for t in 0 ..< 64 {
            let b = t * 4
            sSyms[t] = (UInt32(fv[b]) & mask) | ((UInt32(fv[b + 1]) & mask) << 8)
                | ((UInt32(fv[b + 2]) & mask) << 16) | ((UInt32(fv[b + 3]) & mask) << 24)
        }
        let wc = spec.coarseWords
        switch spec.fineBits {
        case 1:
            for wi in 0 ..< 8 {
                var w: UInt32 = 0
                for k in 0 ..< 8 { w |= sSyms[wi * 8 + k] << k }
                words[wc + wi] = w
            }
        case 2:
            for wi in 0 ..< 16 {
                var w: UInt32 = 0
                for k in 0 ..< 4 { w |= sSyms[wi * 4 + k] << (k * 2) }
                words[wc + wi] = w
            }
        case 3:
            for p in 0 ..< 3 {
                for wi in 0 ..< 8 {
                    var w: UInt32 = 0
                    for k in 0 ..< 8 { w |= ((sSyms[wi * 8 + k] >> p) & 0x0101_0101) << k }
                    words[wc + p * 8 + wi] = w
                }
            }
        case 4:
            for wi in 0 ..< 32 { words[wc + wi] = sSyms[wi * 2] | (sSyms[wi * 2 + 1] << 4) }
        default: break
        }
    }

    public static func decodeTileStatesSequential(_ words: ArraySlice<UInt32>, rateX2: Int) throws(TFQ6FormatError) -> [UInt32] {
        let spec = try TFQ6RateSpec.spec(forRateX2: rateX2)
        guard words.count >= spec.totalWords else { throw .truncated(expected: spec.totalWords, actual: words.count) }
        let base = words.startIndex
        var states = [UInt32](repeating: 0, count: 64)
        var st = TFQ6Constants.seed & TFQ6Constants.trellisMask
        var bitPos = 0
        for t in 0 ..< 64 {
            var sym: UInt32 = 0
            for _ in 0 ..< spec.coarseBits {
                sym = (sym << 1) | ((words[base + (bitPos >> 5)] >> (31 - (bitPos & 31))) & 1)
                bitPos += 1
            }
            st = ((st << spec.coarseBits) | sym) & TFQ6Constants.trellisMask
            states[t] = st
        }
        return states
    }

    public static func decodeTileStates32Lane(_ words: ArraySlice<UInt32>, rateX2: Int) throws(TFQ6FormatError) -> [UInt32] {
        let spec = try TFQ6RateSpec.spec(forRateX2: rateX2)
        guard words.count >= spec.totalWords else { throw .truncated(expected: spec.totalWords, actual: words.count) }
        let base = words.startIndex
        let (kSc, wc) = (spec.coarseBits, spec.coarseWords)
        var states = [UInt32](repeating: 0, count: 64)
        let (b0Base, winSh) = (32 - 18 + kSc, UInt64(64 - (18 + kSc)))
        for lane in 0 ..< 32 {
            let b0 = b0Base + (2 * kSc) * lane
            let (widx, off) = (b0 >> 5, UInt64(b0 & 31))
            let t0w = widx == 0 ? TFQ6Constants.seed : words[base + widx - 1]
            let t1w = widx < wc ? words[base + widx] : 0
            let win = (((UInt64(t0w) << 32) | UInt64(t1w)) << off) >> winSh
            states[2 * lane] = UInt32(win >> UInt64(kSc)) & TFQ6Constants.trellisMask
            states[2 * lane + 1] = UInt32(win) & TFQ6Constants.trellisMask
        }
        return states
    }

    public static func decodeTileInt8(_ words: ArraySlice<UInt32>, rateX2: Int) throws(TFQ6FormatError) -> [Int8] {
        let spec = try TFQ6RateSpec.spec(forRateX2: rateX2)
        let states = try decodeTileStatesSequential(words, rateX2: rateX2)
        let (base, wc, aMul, b2, bias) = (words.startIndex, spec.coarseWords, UInt32(spec.aMul), UInt32(2 * spec.bMul), spec.biasSWAR)
        var out = [Int8](repeating: 0, count: 256)
        for t in 0 ..< 64 {
            let x = states[t]
            let a = x &* TFQ6Constants.m0[t & 3]
            let b = ror18_7(x) &* TFQ6Constants.m1[t & 3]
            let s4 = (a & 0x0F0F_0F0F) &+ ((a >> 4) & 0x0F0F_0F0F) &+ (b & 0x0F0F_0F0F) &+ ((b >> 4) & 0x0F0F_0F0F)
            var u = s4 &* aMul
            if spec.fineBits > 0 { u &+= unpackFineSWAR(words: words, base: base + wc, step: t, fineBits: spec.fineBits) &* b2 }
            let pk = (u &+ bias) ^ 0x8080_8080
            for v in 0 ..< 4 { out[t * 4 + v] = Int8(bitPattern: UInt8(truncatingIfNeeded: pk >> (8 * v))) }
        }
        return out
    }

    private static func unpackFineSWAR(words: ArraySlice<UInt32>, base: Int, step t: Int, fineBits: Int) -> UInt32 {
        switch fineBits {
        case 1: return (words[base + (t >> 3)] >> (t & 7)) & 0x0101_0101
        case 2: return (words[base + (t >> 2)] >> ((t & 3) * 2)) & 0x0303_0303
        case 3:
            let (wi, sh) = (t >> 3, t & 7)
            let p0 = (words[base + wi] >> sh) & 0x0101_0101
            let p1 = (words[base + wi + 8] >> sh) & 0x0101_0101
            let p2 = (words[base + wi + 16] >> sh) & 0x0101_0101
            return p0 | (p1 << 1) | (p2 << 2)
        case 4: return (words[base + (t >> 1)] >> ((t & 1) * 4)) & 0x0F0F_0F0F
        default: return 0
        }
    }

    public static func fwht128InPlace(_ vec: inout [Double]) {
        unscaledFWHT128(&vec)
        let inv = TFQ6Constants.invSqrt128Double
        for i in 0 ..< 128 { vec[i] *= inv }
    }

    private static func unscaledFWHT128(_ vec: inout [Double]) {
        var h = 1
        while h < 128 {
            let step = h * 2; var i = 0
            while i < 128 {
                for j in 0 ..< h {
                    let (a, b) = (vec[i + j], vec[i + j + h])
                    vec[i + j] = a + b; vec[i + j + h] = a - b
                }
                i += step
            }
            h = step
        }
    }

    public static func fwht128_2DInPlace(_ block: inout [Double]) {
        var tmp = [Double](repeating: 0, count: 128)
        for r in 0 ..< 128 {
            let ro = r * 128
            for c in 0 ..< 128 { tmp[c] = block[ro + c] }
            unscaledFWHT128(&tmp)
            for c in 0 ..< 128 { block[ro + c] = tmp[c] }
        }
        for c in 0 ..< 128 {
            for r in 0 ..< 128 { tmp[r] = block[r * 128 + c] }
            unscaledFWHT128(&tmp)
            for r in 0 ..< 128 { block[r * 128 + c] = tmp[r] / 128 }
        }
    }
}

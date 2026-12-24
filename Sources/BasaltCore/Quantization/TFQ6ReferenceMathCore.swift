import Foundation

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
                if ((sym >> b) & 1) != 0 {
                    words[bitPos >> 5] |= 1 << (31 - (bitPos & 31))
                }
                bitPos += 1
            }
        }
        if spec.fineBits > 0 {
            guard let fv = fineValues, fv.count == 256 else {
                throw .invalidMetadata(name: "tile", reason: "expected 256 fine values")
            }
            packFinePlanar(fv: fv, spec: spec, words: &words)
        }
        return words
    }

    private static func packFinePlanar(fv: [UInt8], spec: TFQ6RateSpec, words: inout [UInt32]) {
        let mask = UInt32((1 << spec.fineBits) - 1)
        var sSyms = [UInt32](repeating: 0, count: 64)
        for t in 0 ..< 64 {
            let b = t * 4
            sSyms[t] = (UInt32(fv[b]) & mask)
                | ((UInt32(fv[b + 1]) & mask) << 8)
                | ((UInt32(fv[b + 2]) & mask) << 16)
                | ((UInt32(fv[b + 3]) & mask) << 24)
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
            for wi in 0 ..< 32 {
                words[wc + wi] = sSyms[wi * 2] | (sSyms[wi * 2 + 1] << 4)
            }
        default:
            break
        }
    }

    public static func decodeTileStatesSequential(_ words: ArraySlice<UInt32>, rateX2: Int) throws(TFQ6FormatError) -> [UInt32] {
        let spec = try TFQ6RateSpec.spec(forRateX2: rateX2)
        guard words.count >= spec.totalWords else {
            throw .truncated(expected: spec.totalWords, actual: words.count)
        }
        let base = words.startIndex
        var states = [UInt32](repeating: 0, count: 64)
        var st = TFQ6Constants.seed & TFQ6Constants.trellisMask
        var bitPos = 0
        for t in 0 ..< 64 {
            var sym: UInt32 = 0
            for _ in 0 ..< spec.coarseBits {
                let bit = (words[base + (bitPos >> 5)] >> (31 - (bitPos & 31))) & 1
                sym = (sym << 1) | bit
                bitPos += 1
            }
            st = ((st << spec.coarseBits) | sym) & TFQ6Constants.trellisMask
            states[t] = st
        }
        return states
    }

    public static func decodeTileStates32Lane(_ words: ArraySlice<UInt32>, rateX2: Int) throws(TFQ6FormatError) -> [UInt32] {
        let spec = try TFQ6RateSpec.spec(forRateX2: rateX2)
        guard words.count >= spec.totalWords else {
            throw .truncated(expected: spec.totalWords, actual: words.count)
        }
        let base = words.startIndex
        let kSc = spec.coarseBits
        let wc = spec.coarseWords
        var states = [UInt32](repeating: 0, count: 64)
        let b0Base = 32 - 18 + kSc
        let winSh = UInt64(64 - (18 + kSc))
        for lane in 0 ..< 32 {
            let b0 = b0Base + (2 * kSc) * lane
            let widx = b0 >> 5
            let off = UInt64(b0 & 31)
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
        let base = words.startIndex
        let wc = spec.coarseWords
        let aMul = UInt32(spec.aMul)
        let b2 = UInt32(2 * spec.bMul)
        let bias = spec.biasSWAR
        var out = [Int8](repeating: 0, count: 256)
        for t in 0 ..< 64 {
            let x = states[t]
            let a = x &* TFQ6Constants.m0[t & 3]
            let b = ror18_7(x) &* TFQ6Constants.m1[t & 3]
            let s4 = (a & 0x0F0F_0F0F) &+ ((a >> 4) & 0x0F0F_0F0F)
                &+ (b & 0x0F0F_0F0F) &+ ((b >> 4) & 0x0F0F_0F0F)
            var u = s4 &* aMul
            if spec.fineBits > 0 {
                u &+= unpackFineSWAR(words: words, base: base + wc, step: t, fineBits: spec.fineBits) &* b2
            }
            let pk = (u &+ bias) ^ 0x8080_8080
            for v in 0 ..< 4 {
                out[t * 4 + v] = Int8(bitPattern: UInt8(truncatingIfNeeded: pk >> (8 * v)))
            }
        }
        return out
    }

    private static func unpackFineSWAR(words: ArraySlice<UInt32>, base: Int, step t: Int, fineBits: Int) -> UInt32 {
        switch fineBits {
        case 1: return (words[base + (t >> 3)] >> (t & 7)) & 0x0101_0101
        case 2: return (words[base + (t >> 2)] >> ((t & 3) * 2)) & 0x0303_0303
        case 3:
            let wi = t >> 3
            let sh = t & 7
            let p0 = (words[base + wi] >> sh) & 0x0101_0101
            let p1 = (words[base + wi + 8] >> sh) & 0x0101_0101
            let p2 = (words[base + wi + 16] >> sh) & 0x0101_0101
            return p0 | (p1 << 1) | (p2 << 2)
        case 4: return (words[base + (t >> 1)] >> ((t & 1) * 4)) & 0x0F0F_0F0F
        default: return 0
        }
    }

    public static func fwht128InPlace(_ vec: inout [Double]) {
        var h = 1
        while h < 128 {
            let step = h * 2
            var i = 0
            while i < 128 {
                for j in 0 ..< h {
                    let a = vec[i + j]
                    let b = vec[i + j + h]
                    vec[i + j] = a + b
                    vec[i + j + h] = a - b
                }
                i += step
            }
            h = step
        }
        let inv = TFQ6Constants.invSqrt128Double
        for i in 0 ..< 128 { vec[i] *= inv }
    }

    public static func fwht128_2DInPlace(_ block: inout [Double]) {
        var tmp = [Double](repeating: 0, count: 128)
        for r in 0 ..< 128 {
            let ro = r * 128
            for c in 0 ..< 128 { tmp[c] = block[ro + c] }
            fwht128InPlace(&tmp)
            for c in 0 ..< 128 { block[ro + c] = tmp[c] }
        }
        for c in 0 ..< 128 {
            for r in 0 ..< 128 { tmp[r] = block[r * 128 + c] }
            fwht128InPlace(&tmp)
            for r in 0 ..< 128 { block[r * 128 + c] = tmp[r] }
        }
    }

    public static func decodeMatrixInt8(
        words: [UInt32],
        rows: Int,
        cols: Int,
        rowBlockRates: [Int]
    ) throws(TFQ6FormatError) -> [Int8] {
        let nbr = rows / 128
        let nbc = cols / 128
        var out = [Int8](repeating: 0, count: rows * cols)
        var rbOff = 0
        for br in 0 ..< nbr {
            let r2 = rowBlockRates[br]
            let tw = 4 * r2
            for bc in 0 ..< nbc {
                let blkOff = rbOff + bc * 64 * tw
                for tc8 in 0 ..< 8 {
                    for tr8 in 0 ..< 8 {
                        let tOff = blkOff + (8 * tc8 + tr8) * tw
                        let tile = try decodeTileInt8(words[tOff ..< (tOff + tw)], rateX2: r2)
                        for rr in 0 ..< 16 {
                            let dstRow = (128 * br + 16 * tr8 + rr) * cols + 128 * bc + 16 * tc8
                            let srcRow = rr * 16
                            for cc in 0 ..< 16 {
                                out[dstRow + cc] = tile[srcRow + cc]
                            }
                        }
                    }
                }
            }
            rbOff += nbc * 64 * tw
        }
        return out
    }

    public struct Matrix: Sendable {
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
            words: [UInt32], scales: [UInt16], rows: Int, cols: Int,
            rowBlockRates: [Int], su: [UInt16]? = nil, sv: [UInt16]? = nil,
            origRows: Int = 0, origCols: Int = 0
        ) {
            self.words = words; self.scales = scales; self.rows = rows; self.cols = cols
            self.rowBlockRates = rowBlockRates; self.su = su; self.sv = sv
            self.origRows = origRows; self.origCols = origCols
        }
    }

    public static func dequantizeMatrixF32(_ m: Matrix) throws(TFQ6FormatError) -> [Float] {
        let wI8 = try decodeMatrixInt8(words: m.words, rows: m.rows, cols: m.cols, rowBlockRates: m.rowBlockRates)
        let nbr = m.rows / 128
        let nbc = m.cols / 128
        let effR = m.origRows == 0 ? m.rows : m.origRows
        let effC = m.origCols == 0 ? m.cols : m.origCols
        var out = [Float](repeating: 0, count: effR * effC)
        var blk = [Double](repeating: 0, count: 128 * 128)
        for br in 0 ..< nbr {
            let unit = Double(try TFQ6RateSpec.spec(forRateX2: m.rowBlockRates[br]).unitFloat)
            for bc in 0 ..< nbc {
                let sBlk = Double(Float16(bitPattern: m.scales[br * nbc + bc])) * unit
                for r in 0 ..< 128 {
                    let srcOff = (br * 128 + r) * m.cols + bc * 128
                    let dstOff = r * 128
                    for c in 0 ..< 128 { blk[dstOff + c] = Double(wI8[srcOff + c]) * sBlk }
                }
                fwht128_2DInPlace(&blk)
                copyBlockToOutput(&out, blk: blk, br: br, bc: bc, matrix: m)
            }
        }
        return out
    }

    private static func copyBlockToOutput(
        _ out: inout [Float], blk: [Double], br: Int, bc: Int, matrix m: Matrix
    ) {
        let effR = m.origRows == 0 ? m.rows : m.origRows
        let effC = m.origCols == 0 ? m.cols : m.origCols
        let rLim = min(128, effR - br * 128)
        let cLim = min(128, effC - bc * 128)
        guard rLim > 0, cLim > 0 else { return }
        for r in 0 ..< rLim {
            let gr = br * 128 + r
            let rowScale = m.sv.map { Double(Float16(bitPattern: $0[gr])) } ?? 1.0
            for c in 0 ..< cLim {
                let gc = bc * 128 + c
                let colScale = m.su.map { Double(Float16(bitPattern: $0[gc])) } ?? 1.0
                out[gr * effC + gc] = Float(blk[r * 128 + c] * rowScale * colScale)
            }
        }
    }

    private static func rotateInputRows(
        x: [Float], rows m: Int, matrix mat: Matrix
    ) -> [Double] {
        let effC = mat.origCols == 0 ? mat.cols : mat.origCols
        let nbc = mat.cols / 128
        var xRot = [Double](repeating: 0, count: m * mat.cols)
        var tmp = [Double](repeating: 0, count: 128)
        for row in 0 ..< m {
            for bc in 0 ..< nbc {
                let c0 = bc * 128
                for j in 0 ..< 128 {
                    let gc = c0 + j
                    let xv = gc < effC ? Double(x[row * effC + gc]) : 0.0
                    tmp[j] = xv * (mat.su.map { Double(Float16(bitPattern: $0[gc])) } ?? 1.0)
                }
                fwht128InPlace(&tmp)
                for j in 0 ..< 128 { xRot[row * mat.cols + c0 + j] = tmp[j] }
            }
        }
        return xRot
    }

    private static func quantizeRotatedRowsInt8(
        xRot: [Double], m: Int, cols: Int
    ) -> ([Int8], [Double]) {
        let nbc = cols / 128
        var xI8 = [Int8](repeating: 0, count: m * cols)
        var xSc = [Double](repeating: 0, count: m * nbc)
        for row in 0 ..< m {
            for bc in 0 ..< nbc {
                let c0 = bc * 128
                var amax = 0.0
                for j in 0 ..< 128 { amax = max(amax, abs(xRot[row * cols + c0 + j])) }
                guard amax > 0 else { continue }
                let sc = amax / 127.0
                let inv = 1.0 / sc
                xSc[row * nbc + bc] = sc
                for j in 0 ..< 128 {
                    let q = (xRot[row * cols + c0 + j] * inv).rounded(.toNearestOrEven)
                    xI8[row * cols + c0 + j] = Int8(min(127.0, max(-127.0, q)))
                }
            }
        }
        return (xI8, xSc)
    }

    private static func finalizeRowBlock(
        _ tmp: inout [Double], out: inout [Float], row: Int, br: Int, matrix m: Matrix
    ) {
        let effR = m.origRows == 0 ? m.rows : m.origRows
        fwht128InPlace(&tmp)
        let r0 = br * 128
        for r in 0 ..< min(128, effR - r0) {
            let gr = r0 + r
            let s = m.sv.map { Double(Float16(bitPattern: $0[gr])) } ?? 1.0
            out[row * effR + gr] = Float(tmp[r] * s)
        }
    }

    public static func gemmA16Reference(x: [Float], m: Int, matrix mat: Matrix) throws(TFQ6FormatError) -> [Float] {
        let effR = mat.origRows == 0 ? mat.rows : mat.origRows
        let wI8 = try decodeMatrixInt8(words: mat.words, rows: mat.rows, cols: mat.cols, rowBlockRates: mat.rowBlockRates)
        let xRot = rotateInputRows(x: x, rows: m, matrix: mat)
        let (nbr, nbc) = (mat.rows / 128, mat.cols / 128)
        var tmp = [Double](repeating: 0, count: 128)
        var out = [Float](repeating: 0, count: m * effR)
        for row in 0 ..< m {
            for br in 0 ..< nbr {
                let unit = Double(try TFQ6RateSpec.spec(forRateX2: mat.rowBlockRates[br]).unitFloat)
                for r in 0 ..< 128 {
                    var acc = 0.0
                    let wrOff = (br * 128 + r) * mat.cols
                    for bc in 0 ..< nbc {
                        let sBlk = Double(Float16(bitPattern: mat.scales[br * nbc + bc])) * unit
                        var dot = 0.0
                        let c0 = bc * 128
                        for j in 0 ..< 128 { dot += xRot[row * mat.cols + c0 + j] * Double(wI8[wrOff + c0 + j]) }
                        acc += dot * sBlk
                    }
                    tmp[r] = acc
                }
                finalizeRowBlock(&tmp, out: &out, row: row, br: br, matrix: mat)
            }
        }
        return out
    }

    public static func gemmA8Reference(x: [Float], m: Int, matrix mat: Matrix) throws(TFQ6FormatError) -> [Float] {
        let effR = mat.origRows == 0 ? mat.rows : mat.origRows
        let wI8 = try decodeMatrixInt8(words: mat.words, rows: mat.rows, cols: mat.cols, rowBlockRates: mat.rowBlockRates)
        let (xI8, xSc) = quantizeRotatedRowsInt8(xRot: rotateInputRows(x: x, rows: m, matrix: mat), m: m, cols: mat.cols)
        let (nbr, nbc) = (mat.rows / 128, mat.cols / 128)
        var tmp = [Double](repeating: 0, count: 128)
        var out = [Float](repeating: 0, count: m * effR)
        for row in 0 ..< m {
            for br in 0 ..< nbr {
                let unit = Double(try TFQ6RateSpec.spec(forRateX2: mat.rowBlockRates[br]).unitFloat)
                for r in 0 ..< 128 {
                    var acc = 0.0
                    let wrOff = (br * 128 + r) * mat.cols
                    for bc in 0 ..< nbc {
                        let c0 = bc * 128
                        var dotI32: Int32 = 0
                        for j in 0 ..< 128 { dotI32 += Int32(xI8[row * mat.cols + c0 + j]) * Int32(wI8[wrOff + c0 + j]) }
                        let sBlk = Double(Float16(bitPattern: mat.scales[br * nbc + bc])) * unit
                        acc += Double(dotI32) * (xSc[row * nbc + bc] * sBlk)
                    }
                    tmp[r] = acc
                }
                finalizeRowBlock(&tmp, out: &out, row: row, br: br, matrix: mat)
            }
        }
        return out
    }
}

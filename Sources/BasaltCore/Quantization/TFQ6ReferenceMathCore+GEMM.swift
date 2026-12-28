import Foundation

extension TFQ6ReferenceMath {
    public static func decodeMatrixInt8(_ m: TFQ6RefMatrix) throws(TFQ6FormatError) -> [Int8] {
        try decodeMatrixInt8(m, useScales: false)
    }

    private static func decodeMatrixInt8(
        _ m: TFQ6RefMatrix, useScales: Bool
    ) throws(TFQ6FormatError) -> [Int8] {
        try m.validateLayout()
        if useScales {
            try TFQ6ParsedShard.validateScales(m.scales, su: m.su, sv: m.sv, rows: m.rows, cols: m.cols, name: "matrix")
        }
        let (nbr, nbc) = (m.rows / 128, m.cols / 128)
        var out = [Int8](repeating: 0, count: m.rows * m.cols)
        var rbOff = 0
        for br in 0 ..< nbr {
            let r2 = m.rowBlockRates[br]
            let tw = 4 * r2
            for bc in 0 ..< nbc {
                let blkOff = rbOff + bc * 64 * tw
                for tc8 in 0 ..< 8 {
                    for tr8 in 0 ..< 8 {
                        let tOff = blkOff + (8 * tc8 + tr8) * tw
                        let tile = try decodeTileInt8(m.words[tOff ..< (tOff + tw)], rateX2: r2)
                        for rr in 0 ..< 16 {
                            let dstRow = (128 * br + 16 * tr8 + rr) * m.cols + 128 * bc + 16 * tc8
                            let srcRow = rr * 16
                            for cc in 0 ..< 16 { out[dstRow + cc] = tile[srcRow + cc] }
                        }
                    }
                }
            }
            rbOff += nbc * 64 * tw
        }
        return out
    }

    public static func dequantizeMatrixF32(_ m: TFQ6RefMatrix) throws(TFQ6FormatError) -> [Float] {
        let wI8 = try decodeMatrixInt8(m, useScales: true)
        let (nbr, nbc) = (m.rows / 128, m.cols / 128)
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
                    for c in 0 ..< 128 { blk[r * 128 + c] = Double(wI8[srcOff + c]) }
                }
                fwht128_2DInPlace(&blk)
                copyBlockToOutput(&out, blk: blk, br: br, bc: bc, matrix: m, scale: sBlk)
            }
        }
        return out
    }

    private static func copyBlockToOutput(_ out: inout [Float], blk: [Double], br: Int, bc: Int, matrix m: TFQ6RefMatrix, scale: Double) {
        let effR = m.origRows == 0 ? m.rows : m.origRows
        let effC = m.origCols == 0 ? m.cols : m.origCols
        let (rLim, cLim) = (min(128, effR - br * 128), min(128, effC - bc * 128))
        guard rLim > 0, cLim > 0 else { return }
        for r in 0 ..< rLim {
            let gr = br * 128 + r
            let rowScale = m.sv.map { Double(Float16(bitPattern: $0[gr])) } ?? 1.0
            for c in 0 ..< cLim {
                let gc = bc * 128 + c
                let colScale = m.su.map { Double(Float16(bitPattern: $0[gc])) } ?? 1.0
                out[gr * effC + gc] = Float(blk[r * 128 + c] * scale * rowScale * colScale)
            }
        }
    }

}

extension TFQ6ReferenceMath {
    private static func rotateInputRows(x: [Float], rows m: Int, matrix mat: TFQ6RefMatrix) -> [Double] {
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

    private static func quantizeRotatedRowsInt8(xRot: [Double], m: Int, cols: Int) -> ([Int8], [Double]) {
        let nbc = cols / 128
        var xI8 = [Int8](repeating: 0, count: m * cols)
        var xSc = [Double](repeating: 0, count: m * nbc)
        for row in 0 ..< m {
            for bc in 0 ..< nbc {
                let c0 = bc * 128
                var amax = 0.0
                for j in 0 ..< 128 { amax = max(amax, abs(xRot[row * cols + c0 + j])) }
                guard amax > 0 else { continue }
                let (sc, inv) = (amax / 127.0, 127.0 / amax)
                xSc[row * nbc + bc] = sc
                for j in 0 ..< 128 {
                    xI8[row * cols + c0 + j] = Int8(min(127.0, max(-127.0, (xRot[row * cols + c0 + j] * inv).rounded(.toNearestOrEven))))
                }
            }
        }
        return (xI8, xSc)
    }

    private static func finalizeRowBlock(_ tmp: inout [Double], out: inout [Float], row: Int, br: Int, matrix m: TFQ6RefMatrix) {
        let effR = m.origRows == 0 ? m.rows : m.origRows
        fwht128InPlace(&tmp)
        let r0 = br * 128
        for r in 0 ..< min(128, effR - r0) {
            let gr = r0 + r
            out[row * effR + gr] = Float(tmp[r] * (m.sv.map { Double(Float16(bitPattern: $0[gr])) } ?? 1.0))
        }
    }

    public static func gemmA16Reference(x: [Float], m: Int, matrix mat: TFQ6RefMatrix) throws(TFQ6FormatError) -> [Float] {
        let (nbr, nbc) = (mat.rows / 128, mat.cols / 128)
        let effR = mat.origRows == 0 ? mat.rows : mat.origRows
        try mat.validateInput(x, batch: m)
        let wI8 = try decodeMatrixInt8(mat, useScales: true)
        let xRot = rotateInputRows(x: x, rows: m, matrix: mat)
        var tmp = [Double](repeating: 0, count: 128); var out = [Float](repeating: 0, count: m * effR)
        for row in 0 ..< m { for br in 0 ..< nbr {
            let unit = Double(try TFQ6RateSpec.spec(forRateX2: mat.rowBlockRates[br]).unitFloat)
            for r in 0 ..< 128 {
                var acc = 0.0; let wrOff = (br * 128 + r) * mat.cols
                for bc in 0 ..< nbc {
                    let sBlk = Double(Float16(bitPattern: mat.scales[br * nbc + bc])) * unit
                    var dot = 0.0; let c0 = bc * 128
                    for j in 0 ..< 128 { dot += xRot[row * mat.cols + c0 + j] * Double(wI8[wrOff + c0 + j]) }
                    acc += dot * sBlk
                }
                tmp[r] = acc
            }
            finalizeRowBlock(&tmp, out: &out, row: row, br: br, matrix: mat)
        } }
        return out
    }

    public static func gemmA8Reference(x: [Float], m: Int, matrix mat: TFQ6RefMatrix) throws(TFQ6FormatError) -> [Float] {
        let (nbr, nbc) = (mat.rows / 128, mat.cols / 128)
        let effR = mat.origRows == 0 ? mat.rows : mat.origRows
        try mat.validateInput(x, batch: m)
        let wI8 = try decodeMatrixInt8(mat, useScales: true)
        let (xI8, xSc) = quantizeRotatedRowsInt8(xRot: rotateInputRows(x: x, rows: m, matrix: mat), m: m, cols: mat.cols)
        var tmp = [Double](repeating: 0, count: 128); var out = [Float](repeating: 0, count: m * effR)
        for row in 0 ..< m { for br in 0 ..< nbr {
            let unit = Double(try TFQ6RateSpec.spec(forRateX2: mat.rowBlockRates[br]).unitFloat)
            for r in 0 ..< 128 {
                var acc = 0.0; let wrOff = (br * 128 + r) * mat.cols
                for bc in 0 ..< nbc {
                    let c0 = bc * 128; var dotI32: Int32 = 0
                    for j in 0 ..< 128 { dotI32 += Int32(xI8[row * mat.cols + c0 + j]) * Int32(wI8[wrOff + c0 + j]) }
                    acc += Double(dotI32) * (xSc[row * nbc + bc] * Double(Float16(bitPattern: mat.scales[br * nbc + bc])) * unit)
                }
                tmp[r] = acc
            }
            finalizeRowBlock(&tmp, out: &out, row: row, br: br, matrix: mat)
        } }
        return out
    }
}

private extension TFQ6RefMatrix {
    func validateLayout() throws(TFQ6FormatError) {
        guard rows > 0, cols > 0, rows.isMultiple(of: 128), cols.isMultiple(of: 128),
              UInt32(exactly: rows) != nil, UInt32(exactly: cols) != nil,
              rows <= Int.max / MemoryLayout<Float>.stride / cols, rowBlockRates.count == rows / 128 else {
            throw .invalidMetadata(name: "matrix", reason: "invalid dimensions or row block count")
        }
        try TFQ6ParsedShard.validateOrigDim(origRows, padded: rows, name: "matrix", axis: "rows")
        try TFQ6ParsedShard.validateOrigDim(origCols, padded: cols, name: "matrix", axis: "cols")
        var count = 0
        for rate in rowBlockRates {
            let spec = try TFQ6RateSpec.spec(forRateX2: rate)
            count += (cols / 128) * 64 * spec.totalWords
        }
        guard words.count == count else {
            throw .invalidMetadata(name: "matrix", reason: "expected \(count) packed words, got \(words.count)")
        }
    }

    func validateInput(_ x: [Float], batch: Int) throws(TFQ6FormatError) {
        let width = origCols == 0 ? cols : origCols
        guard batch >= 0, width > 0, max(rows, cols) > 0,
              batch <= Int.max / MemoryLayout<Double>.stride / max(rows, cols),
              x.count / width == batch, x.count.isMultiple(of: width), x.allSatisfy(\.isFinite) else {
            throw .invalidMetadata(name: "GEMM", reason: "invalid input shape or non-finite activation")
        }
    }
}

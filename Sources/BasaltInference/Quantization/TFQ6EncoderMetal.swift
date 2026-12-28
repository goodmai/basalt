import BasaltCore
import Foundation
import MLX

package struct TFQ6EncodedMatrix {
    package let rows: Int
    package let cols: Int
    package let origRows: Int
    package let origCols: Int
    package let rateX2: Int
    package let words: MLXArray
    package let scales: MLXArray
    package let su: MLXArray?
    package let sv: MLXArray?
    package let snrDB: Float
}

package enum TFQ6EncoderMetal {
    static func paddedShape(_ shape: [Int]) throws(TFQ6FormatError) -> (rows: Int, cols: Int) {
        let limit = Int(Int32.max)
        guard shape.count == 2, shape.allSatisfy({ (1 ... limit).contains($0) }) else {
            throw .invalidMetadata(name: "matrix", reason: "expected a nonempty two-dimensional weight")
        }
        let rows = TFQ6Constants.padTo128(shape[0])
        let cols = TFQ6Constants.padTo128(shape[1])
        let tiles = (rows / 128) * (cols / 128) * 64
        guard rows <= limit, cols <= limit, tiles <= limit / 32 else {
            throw .overlapOrOverflow(section: "TFQ6 encoder grid")
        }
        return (rows, cols)
    }

    package static func encodeMatrix(
        _ weight: MLXArray,
        rateX2: Int,
        equilibrate: Bool = false,
        polishSteps: Int = 1,
        randomizeSigns: Bool = true
    ) throws(TFQ6FormatError) -> TFQ6EncodedMatrix {
        _ = try TFQ6RateSpec.spec(forRateX2: rateX2)
        let (rPad, cPad) = try paddedShape(weight.shape)
        let origR = weight.dim(0)
        let origC = weight.dim(1)
        var wF32 = contiguous(weight.asType(.float32))
        var suArr: MLXArray?
        var svArr: MLXArray?
        if equilibrate {
            let (eqW, su, sv) = sinkhornEquilibrate(wF32)
            wF32 = eqW
            suArr = padOnes(su, to: cPad)
            svArr = padOnes(sv, to: rPad)
        }
        if randomizeSigns {
            let sU = rhtSigns(count: origC, padded: cPad, seed: 0x9E37_79B9_7F4A_7C15)
            let sV = rhtSigns(count: origR, padded: rPad, seed: 0xBF58_476D_1CE4_E5B9)
            wF32 = contiguous(wF32 * sV[0 ..< origR][0..., .newAxis] * sU[0 ..< origC][.newAxis, 0...])
            suArr = contiguous(((suArr?.asType(.float32) ?? MLXArray.ones([cPad], dtype: .float32)) * sU).asType(.float16))
            svArr = contiguous(((svArr?.asType(.float32) ?? MLXArray.ones([rPad], dtype: .float32)) * sV).asType(.float16))
        }
        let wRot = fwht2D(wF32, origRows: origR, origCols: origC, paddedRows: rPad, paddedCols: cPad)
        let nbr = rPad / 128
        let nbc = cPad / 128
        let blocks = wRot.reshaped(nbr, 128, nbc, 128).transposed(0, 2, 1, 3)
        let rms = sqrt(mean(blocks * blocks, axes: [2, 3]) + Float(1e-12))
        var scales = contiguous(rms.asType(.float16)).reshaped(-1)
        var encoded = encodeTiles(wRot: wRot, scales: scales, rows: rPad, cols: cPad, rateX2: rateX2)
        var stats = encoded.stats.reshaped(nbr * nbc, 64, 3)
        var snrDB = computeSNR(stats: stats, scales: scales, origWeight: wF32)
        if polishSteps > 0 {
            for _ in 0 ..< polishSteps {
                let xq = sum(stats[0..., 0..., 1], axis: 1)
                let qq = sum(stats[0..., 0..., 2], axis: 1)
                let newSc = which(qq .> Float(1e-12), xq / maximum(qq, MLXArray(Float(1e-12))), scales.asType(.float32))
                scales = contiguous(maximum(newSc, MLXArray(Float(0))).asType(.float16))
                encoded = encodeTiles(wRot: wRot, scales: scales, rows: rPad, cols: cPad, rateX2: rateX2)
                stats = encoded.stats.reshaped(nbr * nbc, 64, 3)
            }
            snrDB = computeSNR(stats: stats, scales: scales, origWeight: wF32)
        }
        return TFQ6EncodedMatrix(
            rows: rPad, cols: cPad, origRows: origR, origCols: origC, rateX2: rateX2,
            words: encoded.words, scales: scales, su: suArr, sv: svArr, snrDB: snrDB
        )
    }

    private static func sinkhornEquilibrate(_ w: MLXArray, iterations: Int = 8) -> (MLXArray, MLXArray, MLXArray) {
        let origR = w.dim(0)
        let origC = w.dim(1)
        var su = MLXArray.ones([origC], dtype: .float32)
        var sv = MLXArray.ones([origR], dtype: .float32)
        var cur = w
        for _ in 0 ..< iterations {
            let colNorm = sqrt(mean(cur * cur, axis: 0) + Float(1e-12))
            let dCol = sqrt(maximum(colNorm, MLXArray(Float(1e-6))))
            su = su * dCol
            cur = cur / dCol[.newAxis, 0...]
            let rowNorm = sqrt(mean(cur * cur, axis: 1) + Float(1e-12))
            let dRow = sqrt(maximum(rowNorm, MLXArray(Float(1e-6))))
            sv = sv * dRow
            cur = cur / dRow[0..., .newAxis]
        }
        return (contiguous(cur), contiguous(su.asType(.float16)), contiguous(sv.asType(.float16)))
    }

    private static func fwht2D(
        _ w: MLXArray,
        origRows: Int,
        origCols: Int,
        paddedRows: Int,
        paddedCols: Int
    ) -> MLXArray {
        let meta = MLXArray([UInt32(origRows), UInt32(origCols), UInt32(paddedRows), UInt32(paddedCols)])
        let nbc = paddedCols / 128
        let nbr = paddedRows / 128
        let tmp = tfq6Fwht2DRowKernel(
            [contiguous(w), meta],
            template: [],
            grid: (nbc * 32, paddedRows, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[paddedRows, paddedCols]],
            outputDTypes: [.float32]
        )[0]
        return tfq6Fwht2DColKernel(
            [tmp, meta],
            template: [],
            grid: (nbr * 32, paddedCols, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[paddedRows, paddedCols]],
            outputDTypes: [.float32]
        )[0]
    }

    private static func encodeTiles(
        wRot: MLXArray,
        scales: MLXArray,
        rows: Int,
        cols: Int,
        rateX2: Int
    ) -> (words: MLXArray, stats: MLXArray) {
        let totalTiles = (rows / 128) * (cols / 128) * 64
        let tgs = (totalTiles + 7) / 8
        let wTot = 4 * rateX2
        let meta = MLXArray([UInt32(rows), UInt32(cols), UInt32(rateX2)])
        let res = tfq6EncodeTilesKernel(
            [contiguous(wRot), contiguous(scales.asType(.float16)), meta],
            template: [],
            grid: (tgs * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[totalTiles, wTot], [totalTiles, 3]],
            outputDTypes: [.uint32, .float32]
        )
        return (res[0], res[1])
    }

    private static func computeSNR(stats: MLXArray, scales: MLXArray, origWeight: MLXArray) -> Float {
        let xx = sum(stats[0..., 0..., 0], axis: 1)
        let xq = sum(stats[0..., 0..., 1], axis: 1)
        let qq = sum(stats[0..., 0..., 2], axis: 1)
        let sc = scales.asType(.float32)
        let err = maximum(xx - 2.0 * sc * xq + sc * sc * qq, MLXArray(Float(0)))
        let sig = sum(xx).item(Float.self)
        let noise = sum(err).item(Float.self)
        _ = origWeight
        guard sig > 0, noise > 1e-18 else { return noise <= 1e-18 ? 60.0 : 0.0 }
        return 10.0 * log10f(sig / noise)
    }

    package static func encodeToHostInput(
        name: String,
        weight: MLXArray,
        rateX2: Int,
        equilibrate: Bool = false,
        a8Hadamard: Bool = false,
        polishSteps: Int = 1
    ) throws(TFQ6FormatError) -> TFQ6ShardTensorInput {
        let enc = try encodeMatrix(weight, rateX2: rateX2, equilibrate: equilibrate, polishSteps: polishSteps)
        eval(enc.words, enc.scales)
        let suHost: [UInt16]?
        let svHost: [UInt16]?
        if let su = enc.su, let sv = enc.sv {
            eval(su, sv)
            suHost = su.view(dtype: .uint16).asArray(UInt16.self)
            svHost = sv.view(dtype: .uint16).asArray(UInt16.self)
        } else {
            suHost = nil
            svHost = nil
        }
        let scalesU16 = enc.scales.view(dtype: .uint16).asArray(UInt16.self)
        return TFQ6ShardTensorInput(
            name: name,
            geometry: .init(rows: enc.rows, cols: enc.cols, origRows: enc.origRows, origCols: enc.origCols),
            encoding: (rateX2: rateX2, a8Hadamard: a8Hadamard, snrDB: enc.snrDB),
            payload: .init(scales: scalesU16, su: suHost, sv: svHost, words: enc.words.asArray(UInt32.self))
        )
    }
}

extension TFQ6EncoderMetal {
    static func padOnes(_ vec: MLXArray, to padded: Int) -> MLXArray {
        let count = vec.dim(0)
        guard count < padded else { return contiguous(vec.asType(.float16)) }
        let tail = MLXArray.ones([padded - count], dtype: vec.dtype)
        return contiguous(concatenated([vec, tail], axis: 0).asType(.float16))
    }

    static func rhtSigns(count: Int, padded: Int, seed: UInt64) -> MLXArray {
        var values = [Float](repeating: 1.0, count: padded)
        for idx in 0 ..< min(count, padded) {
            var z = seed &+ UInt64(idx)
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            values[idx] = ((z ^ (z >> 31)) & 1) == 0 ? 1.0 : -1.0
        }
        return MLXArray(values)
    }
}

private let tfq6Fwht2DRowKernel = MLXFast.metalKernel(
    name: "tfq6_enc_fwht2d_row", inputNames: ["w", "meta"],
    outputNames: ["tmp"], source: TFQ6EncoderSource.fwht2DRowSource, header: TFQ6MetalSource.header)
private let tfq6Fwht2DColKernel = MLXFast.metalKernel(
    name: "tfq6_enc_fwht2d_col", inputNames: ["tmp", "meta"],
    outputNames: ["w_rot"], source: TFQ6EncoderSource.fwht2DColSource, header: TFQ6MetalSource.header)
private let tfq6EncodeTilesKernel = MLXFast.metalKernel(
    name: "tfq6_enc_tiles_sg", inputNames: ["w_rot", "scales", "meta"],
    outputNames: ["words", "stats"], source: TFQ6EncoderSource.encodeTilesSource, header: TFQ6MetalSource.header)

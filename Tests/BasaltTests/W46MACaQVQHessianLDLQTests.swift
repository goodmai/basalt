import BasaltCore
import Foundation
import MLX
import Testing
@testable import BasaltInference

@Suite("W46MACaQVQHessianLDLQTests", .serialized)
struct W46MACaQVQHessianLDLQTests {
    private static func syntheticLayerWeight(rows: Int, cols: Int, seedOffset: Float = 0) -> MLXArray {
        var vals = [Float](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                let amp: Float = c < 16 ? 0.85 : 1.75
                let a = sin(Float(r * 13 + c * 7 + 3) * 0.17 + seedOffset) * 0.6
                let b = cos(Float(r * 5 - c * 11 + 1) * 0.11 - seedOffset) * 0.4
                vals[r * cols + c] = (a + b) * amp
            }
        }
        return MLXArray(vals, [rows, cols])
    }

    private static func correlatedActivationHessian(
        cols: Int, rho: Float = 0.85, highCols: Int = 16, highWeight: Float = 100.0
    ) -> MLXArray {
        let diag = (0 ..< cols).map { $0 < highCols ? highWeight : Float(1.0) }
        let sq = diag.map { Foundation.sqrt(Swift.max($0, 1e-12)) }
        var mat = [Float](repeating: 0, count: cols * cols)
        for i in 0 ..< cols {
            for j in 0 ..< cols {
                mat[i * cols + j] = sq[i] * sq[j] * pow(rho, Float(Swift.abs(i - j)))
            }
        }
        return MLXArray(mat, [cols, cols])
    }

    private static func hostDoubles(_ array: MLXArray) -> [Double] {
        if array.dtype != .float64 { eval(array) }
        return Device.withDefaultDevice(.cpu) {
            let flat = contiguous(array.dtype == .float64 ? array : array.asType(.float64, stream: .cpu)).reshaped(-1)
            eval(flat)
            return flat.asArray(Double.self)
        }
    }

    @Test("Hessian-weighted EM and Block-LDLQ strictly reduce Hessian-weighted error versus unweighted VQ on correlated synthetic layers",
          arguments: [MACaQVQLayout.singleU8, .sign4U8, .sign4U9, .dim2U8])
    func hessianEMAndBlockLDLQBeatUnweightedVQ(layout: MACaQVQLayout) throws {
        let (rows, cols, groupSize) = (96, 64, 64)
        let w = Self.syntheticLayerWeight(rows: rows, cols: cols, seedOffset: 0.3)
        let hCorr = Self.correlatedActivationHessian(cols: cols, rho: 0.85, highCols: 16, highWeight: 100.0)
        let hDiag = MLXArray((0 ..< cols).map { $0 < 16 ? Float(100.0) : Float(1.0) }, [cols])

        let unweightedCB = MACaQVQHessianRefiner.fitCodebook(w, hessian: nil, groupSize: groupSize, layout: layout, seed: 7)
        let unweightedQ = try VectorCodebookV2Codec.quantize(w, codebook: unweightedCB, groupSize: groupSize, layout: layout)
        let unweightedDeq = try VectorCodebookV2Codec.dequantize(unweightedQ, dtype: .float32)
        let unweightedLoss = try MACaQVQHessianLDLQ.exactHessianLoss(values: unweightedDeq, target: w, hessian: hCorr)

        let emOpts = MACaQVQHessianLDLQ.EMOptions(groupSize: groupSize, layout: layout, iterations: 12, damping: 0.01, seed: 7)
        let weightedCB = try MACaQVQHessianLDLQ.fitWeightedCodebook(weight: w, hessian: hCorr, options: emOpts)
        #expect(weightedCB.shape == [layout.defaultCodebookSize, layout.vectorDim])
        let cbVals = weightedCB.asType(.float32).asArray(Float.self)
        #expect(cbVals.allSatisfy { $0.isFinite })
        if layout.isSigned {
            #expect(cbVals.allSatisfy { $0 >= 0.0 })
        }

        let indepWeightedQ = try VectorCodebookV2Codec.quantize(w, codebook: weightedCB, groupSize: groupSize, layout: layout)
        let indepWeightedLoss = try MACaQVQHessianLDLQ.exactHessianLoss(
            values: try VectorCodebookV2Codec.dequantize(indepWeightedQ, dtype: .float32), target: w, hessian: hCorr)

        let ldlqOpts = MACaQVQHessianLDLQ.BlockLDLQOptions(groupSize: groupSize, layout: layout, damping: 0.01)
        let ldlqQ = try MACaQVQHessianLDLQ.quantizeBlockLDLQ(weight: w, hessian: hCorr, codebook: weightedCB, options: ldlqOpts)
        let ldlqDeq = try VectorCodebookV2Codec.dequantize(ldlqQ, dtype: .float32)
        let ldlqLoss = try MACaQVQHessianLDLQ.exactHessianLoss(values: ldlqDeq, target: w, hessian: hCorr)

        #expect(unweightedLoss.isFinite && ldlqLoss.isFinite)
        #expect(ldlqLoss < unweightedLoss, "\(layout.rawValue) ldlqLoss=\(ldlqLoss) >= unweightedLoss=\(unweightedLoss)")
        #expect(ldlqLoss < indepWeightedLoss, "\(layout.rawValue) ldlqLoss=\(ldlqLoss) >= indepWeightedLoss=\(indepWeightedLoss)")

        let diagQ = try MACaQVQHessianLDLQ.quantizeBlockLDLQ(weight: w, hessian: hDiag, codebook: weightedCB, options: ldlqOpts)
        let diagDeq = try VectorCodebookV2Codec.dequantize(diagQ, dtype: .float32)
        let diagLoss = try MACaQVQHessianLDLQ.exactHessianLoss(values: diagDeq, target: w, hessian: hDiag)
        let unweightedDiagLoss = try MACaQVQHessianLDLQ.exactHessianLoss(values: unweightedDeq, target: w, hessian: hDiag)
        #expect(diagLoss.isFinite && diagLoss < unweightedDiagLoss)
    }

    @Test("Flip-refinement is strictly monotonic and strictly improves perturbed sign and index assignments",
          arguments: [MACaQVQLayout.singleU8, .sign4U8, .sign4U9])
    func flipRefinementMonotonicAndImprovesPerturbedCodes(layout: MACaQVQLayout) throws {
        let (rows, cols, groupSize) = (64, 64, 64)
        let w = Self.syntheticLayerWeight(rows: rows, cols: cols, seedOffset: 0.9)
        let hCorr = Self.correlatedActivationHessian(cols: cols, rho: 0.75, highCols: 16, highWeight: 50.0)
        let cb = try MACaQVQHessianLDLQ.fitWeightedCodebook(
            weight: w, hessian: hCorr, options: .init(groupSize: groupSize, layout: layout, iterations: 10, seed: 11))
        let base = try MACaQVQHessianLDLQ.quantizeBlockLDLQ(
            weight: w, hessian: hCorr, codebook: cb, options: .init(groupSize: groupSize, layout: layout, damping: 0.01))
        let unpacked = try VectorCodebookV2Codec.unpack(base.codes, layout: layout, columns: cols).asType(.uint32)
        let numVecs = cols / layout.vectorDim
        let perturbed: MLXArray
        if layout.isSigned {
            let magBits = UInt32(layout.magnitudeBits)
            let magMask = UInt32((1 << layout.magnitudeBits) - 1)
            let evenMask = MLXArray((0 ..< numVecs).map { $0.isMultiple(of: 2) }).reshaped(1, numVecs)
            let flippedSign = unpacked ^ (UInt32(1) << magBits)
            let bumpedMag = (((unpacked & magMask) + UInt32(5)) & magMask) | (unpacked & ~magMask)
            perturbed = which(evenMask, flippedSign, bumpedMag)
        } else {
            perturbed = (unpacked + UInt32(7)) & UInt32(0xFF)
        }
        let packedPerturbed = try VectorCodebookV2Codec.pack(perturbed, layout: layout, columns: cols)
        let initPerturbed = VectorCodebookV2Weights(
            codes: packedPerturbed, scales: base.scales, codebook: base.codebook,
            groupSize: groupSize, columns: cols, layout: layout)

        let flipOpts = MACaQVQHessianLDLQ.FlipOptions(topK: 32, maxSweeps: 4, damping: 0.01)
        let (refined, res1) = try MACaQVQHessianLDLQ.refineSignAndIndexFlips(
            weight: w, hessian: hCorr, initial: initPerturbed, options: flipOpts)
        #expect(res1.lossBefore.isFinite && res1.lossAfter.isFinite)
        #expect(res1.lossAfter <= res1.lossBefore)
        #expect(res1.lossAfter < res1.lossBefore, "\(layout.rawValue) perturbed loss did not drop")
        #expect(res1.flips > 0 && res1.sweeps >= 1)
        #expect(res1.indexFlips > 0)
        if layout.isSigned {
            #expect(res1.signFlips > 0, "\(layout.rawValue) expected sign flips on sign-perturbed codes")
        }

        let (_, res2) = try MACaQVQHessianLDLQ.refineSignAndIndexFlips(
            weight: w, hessian: hCorr, initial: refined, options: flipOpts)
        #expect(res2.lossAfter.isFinite && res2.lossAfter <= res2.lossBefore)
        #expect(res2.lossAfter <= res1.lossAfter + 1e-12)

        let hDiag = MLXArray((0 ..< cols).map { $0 < 16 ? Float(50.0) : Float(1.0) }, [cols])
        let (_, resDiag) = try MACaQVQHessianLDLQ.refineSignAndIndexFlips(
            weight: w, hessian: hDiag, initial: initPerturbed, options: flipOpts)
        #expect(resDiag.lossAfter.isFinite && resDiag.lossAfter < resDiag.lossBefore)
        #expect(resDiag.flips > 0)
    }
}

extension W46MACaQVQHessianLDLQTests {
    @Test("Damped upper Cholesky inverse and exact FP64 Hessian loss match algebraic identities")
    func dampedCholeskyAndExactLossIdentities() throws {
        let cols = 12
        let h2D = Self.correlatedActivationHessian(cols: cols, rho: 0.8, highCols: 4, highWeight: 16.0)
        let u2D = try MACaQVQHessianLDLQ.dampedUpperCholeskyInverse(hessian: h2D, damping: 0.01)
        #expect(u2D.dtype == .float64 && u2D.shape == [cols, cols])
        let uHost = Self.hostDoubles(u2D)
        let hHost = Self.hostDoubles(h2D)
        var diagSum = 0.0
        for i in 0 ..< cols { diagSum += hHost[i * cols + i] }
        let shift = 0.01 * (diagSum / Double(cols))
        for i in 0 ..< cols {
            for j in 0 ..< i { #expect(Swift.abs(uHost[i * cols + j]) < 1e-14) }
        }
        var uTu = [Double](repeating: 0.0, count: cols * cols)
        for i in 0 ..< cols {
            for j in 0 ..< cols {
                var sum = 0.0
                for p in 0 ..< cols { sum += uHost[p * cols + i] * uHost[p * cols + j] }
                uTu[i * cols + j] = sum
            }
        }
        var maxErr = 0.0
        for i in 0 ..< cols {
            for j in 0 ..< cols {
                var prod = 0.0
                for p in 0 ..< cols {
                    let hIP = hHost[i * cols + p] + (i == p ? shift : 0.0)
                    prod += hIP * uTu[p * cols + j]
                }
                maxErr = Swift.max(maxErr, Swift.abs(prod - (i == j ? 1.0 : 0.0)))
            }
        }
        #expect(maxErr < 1e-10)

        let h1D = MLXArray((0 ..< cols).map { Float($0 + 1) }, [cols])
        let u1D = try MACaQVQHessianLDLQ.dampedUpperCholeskyInverse(hessian: h1D, damping: 0.01)
        #expect(u1D.dtype == .float64 && u1D.shape == [cols, cols])
        let u1Host = Self.hostDoubles(u1D)
        #expect(u1Host.allSatisfy { $0.isFinite })
        for i in 0 ..< cols { #expect(u1Host[i * cols + i] > 0.0) }

        let w = Self.syntheticLayerWeight(rows: 4, cols: cols, seedOffset: 0.2)
        let q = Self.syntheticLayerWeight(rows: 4, cols: cols, seedOffset: 0.6)
        let lossAPI = try MACaQVQHessianLDLQ.exactHessianLoss(values: q, target: w, hessian: h2D)
        let (wH, qH) = (Self.hostDoubles(w), Self.hostDoubles(q))
        var refLoss = 0.0
        for r in 0 ..< 4 {
            for i in 0 ..< cols {
                let di = qH[r * cols + i] - wH[r * cols + i]
                for j in 0 ..< cols { refLoss += di * hHost[i * cols + j] * (qH[r * cols + j] - wH[r * cols + j]) }
            }
        }
        #expect(Swift.abs(lossAPI - refLoss) < 1e-9 * Swift.max(1.0, refLoss))
    }

    @Test("Singular, zero, near-zero, and rank-1 Hessians damp cleanly to finite monotonic outputs",
          arguments: [MACaQVQLayout.singleU8, .sign4U8, .sign4U9])
    func singularAndNearZeroHessiansStayFinite(layout: MACaQVQLayout) throws {
        let (rows, cols, groupSize) = (32, 64, 64)
        let w = Self.syntheticLayerWeight(rows: rows, cols: cols, seedOffset: 0.5)
        let vec = MLXArray((0 ..< cols).map { $0 < 16 ? Float($0 + 1) * 0.1 : Float(0) }, [cols, 1])
        let degenerateHessians: [(String, MLXArray)] = [
            ("zero2D", MLXArray.zeros([cols, cols], dtype: .float32)),
            ("zero1D", MLXArray.zeros([cols], dtype: .float32)),
            ("nearZero2D", eye(cols, dtype: .float32) * Float(1e-20)),
            ("nearZero1D", MLXArray.full([cols], values: MLXArray(Float(1e-20)), dtype: .float32)),
            ("rank1Partial", matmul(vec, vec.T)),
        ]
        for (name, h) in degenerateHessians {
            let u = try MACaQVQHessianLDLQ.dampedUpperCholeskyInverse(hessian: h, damping: 0.01)
            #expect(Self.hostDoubles(u).allSatisfy { $0.isFinite }, "\(layout.rawValue)/\(name) non-finite Cholesky")
            let cb = try MACaQVQHessianLDLQ.fitWeightedCodebook(
                weight: w, hessian: h, options: .init(groupSize: groupSize, layout: layout, iterations: 6, damping: 0.01, seed: 3))
            #expect(cb.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite }, "\(layout.rawValue)/\(name) non-finite codebook")
            let q = try MACaQVQHessianLDLQ.quantizeBlockLDLQ(
                weight: w, hessian: h, codebook: cb, options: .init(groupSize: groupSize, layout: layout, damping: 0.01))
            let (refined, res) = try MACaQVQHessianLDLQ.refineSignAndIndexFlips(
                weight: w, hessian: h, initial: q, options: .init(topK: 16, maxSweeps: 2, damping: 0.01))
            #expect(res.lossBefore.isFinite && res.lossAfter.isFinite, "\(layout.rawValue)/\(name) non-finite loss")
            #expect(res.lossAfter <= res.lossBefore, "\(layout.rawValue)/\(name) non-monotonic")
            let deq = try VectorCodebookV2Codec.dequantize(refined, dtype: .float32)
            eval(deq)
            #expect(deq.asArray(Float.self).allSatisfy { $0.isFinite }, "\(layout.rawValue)/\(name) non-finite dequantized")
        }
    }
}

extension W46MACaQVQHessianLDLQTests {
    @Test("Weighted EM must establish a finite loss before checking convergence")
    func weightedEMReassignsAfterTheFirstUpdate() throws {
        let values: [Float] = [0, 2, 5, 16]
        let weight = MLXArray(values.flatMap { Array(repeating: $0, count: 8) }, [1, 32])
        let diagonal = MLXArray.ones([32], dtype: .float32)
        let rms = sqrt(Float(285) / 4)
        func centers(_ iterations: Int) throws -> [Float] {
            let codebook = try MACaQVQHessianLDLQ.fitWeightedCodebook(
                weight: weight, hessian: diagonal,
                options: .init(groupSize: 32, layout: .singleU16, codebookSize: 2, iterations: iterations, seed: 10))
            return codebook[0..., 0].asType(.float32).asArray(Float.self)
        }
        let fixed: [Float] = [7 / 3, 16]
        for (steps, means) in [(0, [0, 5]), (1, [1, 10.5]), (2, fixed), (12, fixed)] {
            let expected = MLXArray(means.map { $0 / rms }).asType(.bfloat16).asType(.float32).asArray(Float.self)
            let actual = try centers(steps)
            #expect(actual == expected, "Weighted EM after \(steps) updates")
        }
    }

    @Test("Invalid dimensions, non-finite inputs, indefinite Hessians, and unsupported layouts throw cleanly")
    func invalidInputsAndNonPDHessiansThrow() throws {
        let w = Self.syntheticLayerWeight(rows: 16, cols: 64)
        let hGood = eye(64, dtype: .float32)
        let cbGood = try MACaQVQHessianLDLQ.fitWeightedCodebook(weight: w, hessian: hGood, options: .init(iterations: 2))
        let qGood = try MACaQVQHessianLDLQ.quantizeBlockLDLQ(weight: w, hessian: hGood, codebook: cbGood)

        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.fitWeightedCodebook(weight: MLXArray.zeros([64], dtype: .float32), hessian: hGood) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.fitWeightedCodebook(weight: Self.syntheticLayerWeight(rows: 8, cols: 60), hessian: eye(60, dtype: .float32)) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.fitWeightedCodebook(weight: w, hessian: hGood, options: .init(groupSize: 16)) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.fitWeightedCodebook(weight: w, hessian: hGood, options: .init(layout: .residual2x8)) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.fitWeightedCodebook(weight: w, hessian: eye(32, dtype: .float32)) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.fitWeightedCodebook(weight: w, hessian: hGood, options: .init(damping: -0.01)) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.fitWeightedCodebook(weight: w, hessian: MLXArray.full([64], values: MLXArray(Float.nan), dtype: .float32)) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.fitWeightedCodebook(weight: MLXArray.full([16, 64], values: MLXArray(Float.infinity), dtype: .float32), hessian: hGood) }

        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.quantizeBlockLDLQ(weight: w, hessian: hGood, codebook: MLXArray.zeros([128, 4], dtype: .bfloat16)) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.quantizeBlockLDLQ(weight: w, hessian: hGood * Float(-10.0), codebook: cbGood) }
        var indef = [Float](repeating: 0, count: 64 * 64)
        for i in 0 ..< 64 { indef[i * 64 + i] = 1.0 }
        indef[0 * 64 + 1] = 10.0
        indef[1 * 64 + 0] = 10.0
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.dampedUpperCholeskyInverse(hessian: MLXArray(indef, [64, 64]), damping: 0.01) }

        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.refineSignAndIndexFlips(weight: w, hessian: hGood, initial: qGood, options: .init(topK: 0)) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.refineSignAndIndexFlips(weight: w, hessian: hGood, initial: qGood, options: .init(maxSweeps: 0)) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.refineSignAndIndexFlips(weight: Self.syntheticLayerWeight(rows: 8, cols: 64), hessian: hGood, initial: qGood) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQHessianLDLQ.exactHessianLoss(values: w, target: Self.syntheticLayerWeight(rows: 8, cols: 64), hessian: hGood) }
    }

    @Test("Small-sample padding, dead-centroid revival, multi-chunk equivalence, and Float64 inputs behave deterministically")
    func edgeCasesChunkParityAndFloat64Inputs() throws {
        let smallW = Self.syntheticLayerWeight(rows: 4, cols: 64)
        eval(smallW)
        let h64 = Device.withDefaultDevice(.cpu) {
            let h = Self.correlatedActivationHessian(cols: 64, rho: 0.7).asType(.float64, stream: .cpu)
            eval(h); return h
        }
        let w64 = Device.withDefaultDevice(.cpu) {
            let w = smallW.asType(.float64, stream: .cpu)
            eval(w); return w
        }
        let smallCB = try MACaQVQHessianLDLQ.fitWeightedCodebook(
            weight: w64, hessian: h64, options: .init(groupSize: 64, layout: .singleU8, iterations: 4, seed: 5))
        #expect(smallCB.shape == [256, 4])
        #expect(smallCB.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })

        let repeatedRow = Self.syntheticLayerWeight(rows: 1, cols: 64)
        let dupW = concatenated([MLXArray](repeating: repeatedRow, count: 40), axis: 0)
        let dupCB = try MACaQVQHessianLDLQ.fitWeightedCodebook(
            weight: dupW, hessian: h64, options: .init(groupSize: 64, layout: .sign4U8, iterations: 5, seed: 9))
        #expect(dupCB.shape == [256, 4])
        #expect(dupCB.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite && $0 >= 0.0 })

        let fullW = Self.syntheticLayerWeight(rows: 48, cols: 64, seedOffset: 1.3)
        let hCorr = Self.correlatedActivationHessian(cols: 64, rho: 0.8)
        let cb = try MACaQVQHessianLDLQ.fitWeightedCodebook(weight: fullW, hessian: hCorr, options: .init(iterations: 6, seed: 19))
        let oneChunk = try MACaQVQHessianLDLQ.quantizeBlockLDLQ(
            weight: fullW, hessian: hCorr, codebook: cb, options: .init(rowChunkElements: 2_097_152))
        let multiChunk = try MACaQVQHessianLDLQ.quantizeBlockLDLQ(
            weight: fullW, hessian: hCorr, codebook: cb, options: .init(rowChunkElements: 1024))
        #expect(oneChunk.codes.asArray(UInt32.self) == multiChunk.codes.asArray(UInt32.self))

        let flipOne = try MACaQVQHessianLDLQ.refineSignAndIndexFlips(
            weight: fullW, hessian: hCorr, initial: oneChunk, options: .init(topK: 16, maxSweeps: 2, rowChunkElements: 2_097_152))
        let flipMulti = try MACaQVQHessianLDLQ.refineSignAndIndexFlips(
            weight: fullW, hessian: hCorr, initial: multiChunk, options: .init(topK: 16, maxSweeps: 2, rowChunkElements: 1024))
        #expect(flipOne.weights.codes.asArray(UInt32.self) == flipMulti.weights.codes.asArray(UInt32.self))
        #expect(flipOne.result == flipMulti.result)
    }
}

import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("W40 MACaQ VQ Hessian-Weighted EM, Block-LDLQ, Flip-Refinement, and MACaQRefiner V2 wiring (#1800)", .serialized)
struct W40MACaQVQHessianRefinerTests {
    static func detWeight(rows: Int, cols: Int, seedOffset: Float = 0) -> MLXArray {
        var vals = [Float](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                let a = sin(Float(r * 13 + c * 7 + 3) * 0.19 + seedOffset) * 0.55
                let b = cos(Float(r * 5 - c * 11 + 1) * 0.13 - seedOffset) * 0.35
                vals[r * cols + c] = a + b
            }
        }
        return MLXArray(vals, [rows, cols])
    }

    static func anisotropicDiag(cols: Int, highCols: Int = 16, highWeight: Float = 100.0) -> MLXArray {
        let vals = (0 ..< cols).map { $0 < highCols ? highWeight : Float(1.0) }
        return MLXArray(vals, [cols])
    }

    static func correlatedSPDHessian(
        cols: Int,
        rho: Float = 0.85,
        diagWeights: [Float]? = nil
    ) -> MLXArray {
        let d = diagWeights ?? [Float](repeating: 1.0, count: cols)
        let sq = d.map { sqrt(max($0, 1e-12)) }
        var mat = [Float](repeating: 0, count: cols * cols)
        for i in 0 ..< cols {
            for j in 0 ..< cols {
                mat[i * cols + j] = sq[i] * sq[j] * pow(rho, Float(abs(i - j)))
            }
        }
        return MLXArray(mat, [cols, cols])
    }

    @Test("Hessian-weighted VQ EM and VQ flip-refinement strictly lower MACaQMath.hessianLoss on anisotropic 1D diagonal and 2D full SPD Hessians across layouts (#1800)",
          arguments: [MACaQVQLayout.singleU8, .dim2U8, .residual2x8, .sign4U8, .sign4U9])
    func anisotropicHessianEMAndFlipRefineLowerLoss(layout: MACaQVQLayout) throws {
        let (rows, cols, groupSize) = (128, 64, 64)
        let w = Self.detWeight(rows: rows, cols: cols)
        let diagVals = (0 ..< cols).map { $0 < 16 ? Float(100.0) : Float(1.0) }
        let h1D = MLXArray(diagVals, [cols])
        let h2D = Self.correlatedSPDHessian(cols: cols, rho: 0.65, diagWeights: diagVals)

        let cb = MACaQVQHessianRefiner.fitCodebook(w, hessian: nil, groupSize: groupSize, layout: layout, seed: 7)
        let initQ = try MACaQVQHessianRefiner.quantizeInitial(weight: w, codebook: cb, groupSize: groupSize, layout: layout)
        let deqInit = try MACaQVQHessianRefiner.dequantizeV2(initQ, dtype: .float32)

        let loss1DBefore = MACaQVQHessianRefiner.hessianLoss(values: deqInit, target: w, hessian: h1D)
        let em1D = try MACaQVQHessianRefiner.hessianWeightedEM(weight: w, hessian: h1D, initial: initQ, steps: 3, allowCodebookRefit: true)
        let (flip1D, res1D) = try MACaQVQHessianRefiner.flipRefine(weight: w, hessian: h1D, initial: em1D, topK: 16, maxSweeps: 4)
        let deq1D = try MACaQVQHessianRefiner.dequantizeV2(flip1D, dtype: .float32)
        let loss1DAfter = MACaQVQHessianRefiner.hessianLoss(values: deq1D, target: w, hessian: h1D)
        #expect(loss1DBefore.isFinite && loss1DAfter.isFinite)
        #expect(loss1DAfter < loss1DBefore, "\(layout.rawValue) 1D lossAfter=\(loss1DAfter) >= lossBefore=\(loss1DBefore)")
        #expect(res1D.lossAfter <= res1D.lossBefore * 1.00001 + 1e-10)

        let loss2DBefore = MACaQMath.hessianLoss(values: deqInit, target: w, hessian: h2D)
        let directFlip = try MACaQVQHessianRefiner.flipRefine(weight: w, hessian: h2D, initial: initQ, topK: 16, maxSweeps: 4)
        #expect(directFlip.res.flips > 0, "\(layout.rawValue) direct flipRefine expected flips > 0")
        #expect(directFlip.res.lossAfter < loss2DBefore, "\(layout.rawValue) direct flipRefine did not lower 2D loss")

        let em2D = try MACaQVQHessianRefiner.hessianWeightedEM(weight: w, hessian: h2D, initial: initQ, steps: 3, allowCodebookRefit: true)
        let (_, res2D) = try MACaQVQHessianRefiner.flipRefine(weight: w, hessian: h2D, initial: em2D, topK: 16, maxSweeps: 4)
        #expect(res2D.lossAfter.isFinite && res2D.lossAfter < loss2DBefore, "\(layout.rawValue) 2D lossAfter=\(res2D.lossAfter) >= \(loss2DBefore)")
    }

    @Test("Block-LDLQ / OBS VQ error compensation strictly lowers MACaQMath.hessianLoss on correlated SPD Hessian vs independent block quantization and falls back cleanly on 1D diagonal Hessian (#1800)",
          arguments: [MACaQVQLayout.singleU8, .dim2U8, .residual2x8, .sign4U8])
    func blockLDLQStrictlyLowersCorrelatedSPDLoss(layout: MACaQVQLayout) throws {
        let (rows, cols, groupSize) = (96, 64, 64)
        let w = Self.detWeight(rows: rows, cols: cols, seedOffset: 0.4)
        let hCorr = Self.correlatedSPDHessian(cols: cols, rho: 0.88)
        let cb = MACaQVQHessianRefiner.fitCodebook(w, hessian: nil, groupSize: groupSize, layout: layout, seed: 13)
        let indep = try MACaQVQHessianRefiner.quantizeInitial(weight: w, codebook: cb, groupSize: groupSize, layout: layout)
        let ldlq = try MACaQVQHessianRefiner.quantizeBlockLDLQ(
            weight: w, hessian: hCorr, codebook: cb, groupSize: groupSize, layout: layout,
            options: MACaQBlockLDLQOptions(blockCols: 8, damp: 0.005))

        let deqIndep = try MACaQVQHessianRefiner.dequantizeV2(indep, dtype: .float32)
        let deqLDLQ = try MACaQVQHessianRefiner.dequantizeV2(ldlq, dtype: .float32)
        let lossIndep = MACaQMath.hessianLoss(values: deqIndep, target: w, hessian: hCorr)
        let lossLDLQ = MACaQMath.hessianLoss(values: deqLDLQ, target: w, hessian: hCorr)
        #expect(lossIndep.isFinite && lossLDLQ.isFinite)
        #expect(lossLDLQ < lossIndep, "\(layout.rawValue) LDLQ loss=\(lossLDLQ) >= indep=\(lossIndep)")
        let dIndep = deqIndep - w
        let dLDLQ = deqLDLQ - w
        let rowIndep = (matmul(dIndep, hCorr) * dIndep).sum(axis: -1)
        let rowLDLQ = (matmul(dLDLQ, hCorr) * dLDLQ).sum(axis: -1)
        eval(rowIndep, rowLDLQ)
        let rIndepArr = rowIndep.asArray(Float.self)
        let rLDLQArr = rowLDLQ.asArray(Float.self)
        for i in 0 ..< rows {
            #expect(rLDLQArr[i] <= rIndepArr[i] * 1.0001 + 1e-5, "\(layout.rawValue) row \(i) regressed: \(rLDLQArr[i]) > \(rIndepArr[i])")
        }

        let h1D = Self.anisotropicDiag(cols: cols)
        let diagFallback = try MACaQVQHessianRefiner.quantizeBlockLDLQ(
            weight: w, hessian: h1D, codebook: cb, groupSize: groupSize, layout: layout)
        let deqDiag = try MACaQVQHessianRefiner.dequantizeV2(diagFallback, dtype: .float32)
        eval(deqDiag)
        #expect(deqDiag.asArray(Float.self).allSatisfy { $0.isFinite })
        let diagLoss = MACaQVQHessianRefiner.hessianLoss(values: deqDiag, target: w, hessian: h1D)
        let indepDiagLoss = MACaQVQHessianRefiner.hessianLoss(values: deqIndep, target: w, hessian: h1D)
        #expect(diagLoss <= indepDiagLoss * 1.00001 + 1e-10)
        #expect(throws: BasaltError.self) {
            _ = try MACaQVQHessianRefiner.quantizeBlockLDLQ(
                weight: w, hessian: hCorr, codebook: cb, groupSize: 0, layout: layout)
        }
        #expect(throws: BasaltError.self) {
            _ = try MACaQVQHessianRefiner.quantizeBlockLDLQ(
                weight: w, hessian: hCorr, codebook: cb, groupSize: layout.vectorDim - 1, layout: layout)
        }
    }

    @Test("Residual 2x8 alternating 2-table VQ fit produces [2, 256, 4] codebook and strictly lowers reconstruction MSE vs single 256-entry singleU8 table (#1800)")
    func residual2x8LowersMSEVsSingleU8() throws {
        let (rows, cols, groupSize) = (128, 64, 64)
        let w = Self.detWeight(rows: rows, cols: cols, seedOffset: 1.1)
        let hEye = eye(cols, dtype: .float32)

        let singleEnc = try VectorCodebookMetal.quantizeV2WithHessianRefine(
            frame: (w, hEye), groupSize: groupSize, layout: .singleU8, pvPolishSteps: 2, seed: 21)
        let residualEnc = try VectorCodebookMetal.quantizeV2WithHessianRefine(
            frame: (w, hEye), groupSize: groupSize, layout: .residual2x8, pvPolishSteps: 2, seed: 21)

        let cbSingle = try #require(singleEnc.packed.codebook)
        let cbResidual = try #require(residualEnc.packed.codebook)
        #expect(cbSingle.shape == [256, 4])
        #expect(cbResidual.shape == [2, 256, 4])

        let wSingle = VectorCodebookV2Weights(
            codes: singleEnc.packed.weight, scales: singleEnc.packed.scales, codebook: cbSingle,
            groupSize: groupSize, columns: cols, layout: .singleU8)
        let wResidual = VectorCodebookV2Weights(
            codes: residualEnc.packed.weight, scales: residualEnc.packed.scales, codebook: cbResidual,
            groupSize: groupSize, columns: cols, layout: .residual2x8)
        let deqSingle = try MACaQVQHessianRefiner.dequantizeV2(wSingle, dtype: .float32)
        let deqResidual = try MACaQVQHessianRefiner.dequantizeV2(wResidual, dtype: .float32)
        let mseSingle = mean((deqSingle - w).square()).item(Float.self)
        let mseResidual = mean((deqResidual - w).square()).item(Float.self)
        #expect(mseSingle.isFinite && mseResidual.isFinite)
        #expect(mseResidual < mseSingle, "residual2x8 MSE=\(mseResidual) >= singleU8 MSE=\(mseSingle)")
    }

    @Test("Monotonic guard holds and produces zero NaN or Inf on zero, near-zero, and rank-1 edge-case Hessians across all MACaQVQLayout cases (#1800)",
          arguments: MACaQVQLayout.allCases)
    func monotonicGuardAndDegenerateHessians(layout: MACaQVQLayout) throws {
        let (rows, cols, groupSize) = (64, 64, 64)
        let w = Self.detWeight(rows: rows, cols: cols, seedOffset: 0.7)
        let v = MLXArray((0 ..< cols).map { Float($0 + 1) * 0.05 }, [cols, 1])
        let hessians: [(String, MLXArray)] = [
            ("zero2D", MLXArray.zeros([cols, cols], dtype: .float32)),
            ("zero1D", MLXArray.zeros([cols], dtype: .float32)),
            ("tiny2D", eye(cols, dtype: .float32) * Float(1e-20)),
            ("rank1", matmul(v, v.T)),
        ]
        for (label, h) in hessians {
            let enc = try VectorCodebookMetal.quantizeV2WithHessianRefine(
                frame: (w, h), groupSize: groupSize, layout: layout, pvPolishSteps: 2, seed: 5)
            #expect(enc.res.lossBefore.isFinite && enc.res.lossAfter.isFinite, "\(layout.rawValue)/\(label) non-finite loss")
            #expect(enc.res.lossAfter <= enc.res.lossBefore * 1.00001 + 1e-10, "\(layout.rawValue)/\(label) regressed")
            let cb = try #require(enc.packed.codebook)
            let v2w = VectorCodebookV2Weights(
                codes: enc.packed.weight, scales: enc.packed.scales, codebook: cb,
                groupSize: groupSize, columns: cols, layout: layout)
            let deq = try MACaQVQHessianRefiner.dequantizeV2(v2w, dtype: .float32)
            eval(deq)
            #expect(deq.asArray(Float.self).allSatisfy { $0.isFinite }, "\(layout.rawValue)/\(label) produced non-finite weight")
            let entries = cb.ndim >= 2 ? cb.dim(cb.ndim - 2) : cb.dim(0)
            #expect(layout.expectedCodebookEntries.contains(entries), "\(layout.rawValue) unexpected entries \(entries)")
        }
    }
}

extension W40MACaQVQHessianRefinerTests {
    @Test("MACaQTargetMode.vectorCodebookV2 parses and wires through MACaQRefiner dense TinyModel(.qwen3) and MoE TinyModel(.qwen3Moe) populating v2 MACaQLayerSpec fields (#1800)")
    func macaqTargetModeAndRefinerV2Wiring() throws {
        #expect(try MACaQTargetMode.parse("vq") == .vectorCodebook(codebookSize: 65_536, groupSize: 64))
        #expect(try MACaQTargetMode.parse("macaq-vq:4096:32") == .vectorCodebook(codebookSize: 4096, groupSize: 32))
        #expect(try MACaQTargetMode.parse("vq:u8") == .vectorCodebookV2(layout: .singleU8))
        #expect(try MACaQTargetMode.parse("macaq:vq:r2") == .vectorCodebookV2(layout: .residual2x8))
        #expect(try MACaQTargetMode.parse("macaq:vq:d2") == .vectorCodebookV2(layout: .dim2U8))
        #expect(try MACaQTargetMode.parse("macaq:vq:s8") == .vectorCodebookV2(layout: .sign4U8))
        #expect(try MACaQTargetMode.parse("macaq:vq:s9") == .vectorCodebookV2(layout: .sign4U9))

        let cal: [[Int32]] = [[5, 19, 42, 7, 88, 13, 64, 21]]
        let tokens = MLXArray([Int32(5), 19, 42, 7])[.newAxis]
        var cfg = MACaQConfig()
        cfg.hadamardBlock = 64
        cfg.pvPolishSteps = 1

        for layout in [MACaQVQLayout.singleU8, .residual2x8, .dim2U8, .sign4U8, .sign4U9] {
            let dense = try TinyModel.make(.qwen3)
            let (summary, manifest) = try MACaQRefiner.quantizeModel(
                dense, targetMode: .vectorCodebookV2(layout: layout), calibrationTokenBatches: cal, config: cfg)
            #expect(summary.refinedLayers > 0 && !manifest.isEmpty)
            for spec in manifest.values {
                #expect(spec.vqLayout == layout)
                #expect(spec.vectorDim == layout.vectorDim)
                #expect(spec.numCodebooks == layout.numCodebooks)
                #expect(spec.vqSignBits == (layout.isSigned ? 4 : nil))
                #expect(layout.expectedCodebookEntries.contains(spec.codebookSize ?? 0))
            }
            dense.train(false)
            let logits = dense(tokens, cache: nil).asType(.float32)
            eval(logits)
            #expect(logits.asArray(Float.self).allSatisfy { $0.isFinite })
        }

        let moe = try TinyModel.make(.qwen3Moe)
        let (moeSum, moeMan) = try MACaQRefiner.quantizeModel(
            moe, targetMode: .vectorCodebookV2(layout: .sign4U8), calibrationTokenBatches: cal, config: cfg)
        #expect(moeSum.refinedLayers > 0 && moeMan.values.contains { $0.perExpertPreScale == true })
        for spec in moeMan.values {
            #expect(spec.vqLayout == .sign4U8 && spec.vqSignBits == 4 && spec.codebookSize == 256)
        }
        moe.train(false)
        let moeLogits = moe(tokens, cache: nil).asType(.float32)
        eval(moeLogits)
        #expect(moeLogits.asArray(Float.self).allSatisfy { $0.isFinite })

        let wV1 = Self.detWeight(rows: 64, cols: 64, seedOffset: 0.2)
        let hV1 = Self.correlatedSPDHessian(cols: 64, rho: 0.7, diagWeights: (0 ..< 64).map { $0 < 16 ? Float(100.0) : Float(1.0) })
        let v1Out = VectorCodebookMetal.quantizeWithPVPolish(
            frame: (wV1, hV1), groupSize: 64, codebookSize: 128, pvPolishSteps: 2, seed: 3)
        #expect(v1Out.res.lossAfter.isFinite && v1Out.res.lossAfter < v1Out.res.lossBefore)
    }
}

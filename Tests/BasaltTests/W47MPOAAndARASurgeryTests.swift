import BasaltCore
import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("W47MPOAAndARASurgeryTests", .serialized)
struct W47MPOAAndARASurgeryTests {
    private static func deterministicWeight(rows: Int, cols: Int, includeZeroRow: Bool = false) -> MLXArray {
        var values = [Float](repeating: 0.0, count: rows * cols)
        for r in 0 ..< rows {
            if includeZeroRow && r == 0 { continue }
            for c in 0 ..< cols {
                let phase = Double(r * 7 + c * 13 + 3)
                values[r * cols + c] = Float(Foundation.sin(phase) * 1.35 + Foundation.cos(phase * 0.5) * 0.45)
            }
        }
        let tensor = MLXArray(values, [rows, cols])
        eval(tensor)
        return tensor
    }

    private static func nonOrthogonalRank3Basis(dim: Int) -> MLXArray {
        var rowMajor = [Float](repeating: 0.0, count: dim * 3)
        for i in 0 ..< dim {
            let x = Double(i + 1)
            let v0 = Float(Foundation.sin(x * 0.7) + 0.5)
            let v1 = Float(0.85 * Double(v0) + Foundation.cos(x * 1.1) * 0.6)
            let v2 = Float(-0.55 * Double(v0) + 0.45 * Double(v1) + Foundation.sin(x * 2.3) * 0.8)
            rowMajor[i * 3] = v0
            rowMajor[i * 3 + 1] = v1
            rowMajor[i * 3 + 2] = v2
        }
        let tensor = MLXArray(rowMajor, [dim, 3])
        eval(tensor)
        return tensor
    }

    private static func makeParetoTrial(index: Int, kl: Double, refusal: Double, heldOutDelta: Double) -> ParetoAbliterationTrial {
        ParetoAbliterationTrial(
            trialIndex: index,
            method: .ara,
            status: .completed,
            layerParams: [LayerSurgeryParam(layerIndex: 4, rank: 3, alpha: 0.85, targetComponent: "mlp.down_proj")],
            metrics: ParetoTrialMetrics(
                klDivergence: kl,
                refusalRate: refusal,
                heldOutQualityDelta: heldOutDelta,
                integrity: ParetoTrialIntegrity(evaluatedPrompts: 24, heldOutSamples: 24, baselineRestored: true)
            )
        )
    }

    @Test("MPOA preserves every row L2 norm including zero rows and removes directional projection at alpha 1.0")
    func mpoaPreservesRowNormsAndRemovesDirection() throws {
        let weight = Self.deterministicWeight(rows: 8, cols: 16, includeZeroRow: true)
        let rawDirection = MLXArray((0 ..< 16).map { Float(Foundation.cos(Double($0) * 0.45) + 0.3) }, [16])
        eval(rawDirection)

        let outcome = try MPOAAndARASurgeryEngine.applyMPOA(
            weight: weight, direction: rawDirection,
            options: MPOASurgeryOptions(alpha: 1.0, side: .read, preserveRowNorms: true)
        )
        #expect(outcome.weight.shape == weight.shape)
        #expect(outcome.weight.dtype == weight.dtype)
        #expect(outcome.zeroNormRowCount == 1)
        #expect(outcome.maxRowNormDelta < 1e-5)
        #expect(outcome.maxDirectionalResidual < 1e-5)

        let origNorms = MLX.sqrt(MLX.sum(weight * weight, axis: 1))
        let newNorms = MLX.sqrt(MLX.sum(outcome.weight * outcome.weight, axis: 1))
        let normDiff = MLX.max(MLX.abs(newNorms - origNorms))
        let unitDir = rawDirection / MLX.sqrt(MLX.sum(rawDirection * rawDirection))
        let directionalComp = MLX.max(MLX.abs(MLX.matmul(outcome.weight, unitDir.reshaped([16, 1]))))
        let zeroRowNorm = newNorms[0]
        eval(normDiff, directionalComp, zeroRowNorm)
        #expect(normDiff.item(Float.self) < 1e-5)
        #expect(directionalComp.item(Float.self) < 1e-5)
        #expect(zeroRowNorm.item(Float.self) == 0.0)

        let writeDir = MLXArray((0 ..< 8).map { Float($0 + 1) * 0.25 }, [8])
        let writePreserved = try MPOAAndARASurgeryEngine.applyMPOA(
            weight: weight, direction: writeDir, options: MPOASurgeryOptions(alpha: 1.0, side: .write, preserveRowNorms: true)
        )
        #expect(writePreserved.maxRowNormDelta < 1e-5)
        let writeOrth = try MPOAAndARASurgeryEngine.applyMPOA(
            weight: weight, direction: writeDir, options: MPOASurgeryOptions(alpha: 1.0, side: .write, preserveRowNorms: false)
        )
        #expect(writeOrth.maxDirectionalResidual < 1e-5)

        let rank1ARA = try MPOAAndARASurgeryEngine.applyARA(
            weight: weight, basis: rawDirection.reshaped([16, 1]),
            options: ARASurgeryOptions(alpha: 1.0, side: .read, preserveRowNorms: true)
        )
        let parityDiff = MLX.max(MLX.abs(rank1ARA.weight - outcome.weight))
        eval(parityDiff)
        #expect(parityDiff.item(Float.self) < 1e-6)
    }

    @Test("Rank-3 ARA removes all three non-orthogonal directions simultaneously while preserving row norms")
    func rank3ARARemovesAllNonOrthogonalDirections() throws {
        let weight = Self.deterministicWeight(rows: 10, cols: 16, includeZeroRow: true)
        let rawBasis = Self.nonOrthogonalRank3Basis(dim: 16)

        let ortho = try MPOAAndARASurgeryEngine.orthonormalizeBasis(rawBasis)
        #expect(ortho.rank == 3)
        #expect(ortho.basis.shape == [16, 3])
        #expect(ortho.orthonormalityError < 1e-12)
        let gramErr = MLX.max(MLX.abs(MLX.matmul(ortho.basis.T, ortho.basis) - MLXArray.eye(3, dtype: .float32)))
        eval(gramErr)
        #expect(gramErr.item(Float.self) < 1e-6)

        let result = try MPOAAndARASurgeryEngine.applyARA(
            weight: weight, basis: rawBasis,
            options: ARASurgeryOptions(alpha: 1.0, side: .read, preserveRowNorms: true)
        )
        #expect(result.rank == 3)
        #expect(result.basisOrthonormalityError < 1e-12)
        #expect(result.maxRowNormDelta < 1e-5)
        #expect(result.projectionFrobeniusResidual < 1e-5)

        let projQ = MLX.matmul(result.weight, result.orthonormalBasis)
        let frobNorm = MLX.sqrt(MLX.sum(projQ * projQ))
        let rawProjMax = MLX.max(MLX.abs(MLX.matmul(result.weight, rawBasis)))
        eval(frobNorm, rawProjMax)
        #expect(frobNorm.item(Float.self) < 1e-5)
        #expect(rawProjMax.item(Float.self) < 1e-5)
    }
}

extension W47MPOAAndARASurgeryTests {
    @Test("Live Linear rank-3 ARA preserves bias and restores bit-identical weights on rollback")
    func liveLinearARAPreservesBiasAndBitIdenticalRollback() throws {
        let origWeight = Self.deterministicWeight(rows: 12, cols: 16)
        let origBias = MLXArray((0 ..< 12).map { Float($0) * 0.125 - 0.5 }, [12])
        eval(origWeight, origBias)
        let origWeightBytes = origWeight.asData(access: .copy).data
        let origBiasBytes = origBias.asData(access: .copy).data

        let linear = Linear(
            weight: MLX.stopGradient(origWeight + MLXArray(Float(0.0))),
            bias: MLX.stopGradient(origBias + MLXArray(Float(0.0)))
        )
        let probeInput = MLXArray((0 ..< 32).map { Float(Foundation.sin(Double($0) * 0.3)) }, [2, 16])
        let outputBefore = linear(probeInput)
        eval(outputBefore)

        let outcome = try MPOAAndARASurgeryEngine.applyARA(
            to: linear, basis: Self.nonOrthogonalRank3Basis(dim: 16),
            options: ARASurgeryOptions(alpha: 1.0, side: .read, preserveRowNorms: true)
        )
        #expect(outcome.result.projectionFrobeniusResidual < 1e-5)
        #expect(outcome.result.maxRowNormDelta < 1e-5)

        let mutatedDiff = MLX.max(MLX.abs(linear.weight - origWeight))
        let postFrob = MLX.sqrt(MLX.sum(MLX.square(MLX.matmul(linear.weight, outcome.result.orthonormalBasis))))
        eval(mutatedDiff, postFrob)
        #expect(mutatedDiff.item(Float.self) > 1e-3)
        #expect(postFrob.item(Float.self) < 1e-5)

        let biasAfterSurgery = try #require(linear.bias)
        eval(biasAfterSurgery)
        #expect(biasAfterSurgery.asData(access: .copy).data == origBiasBytes)

        let verify = try outcome.rollbackHandle.rollback()
        #expect(verify.isExact)
        #expect(verify.bitwiseWeightExact)
        #expect(verify.bitwiseBiasExact)
        #expect(verify.maxAbsDiff == 0.0)

        eval(linear.weight)
        #expect(linear.weight.asData(access: .copy).data == origWeightBytes)
        let biasAfterRollback = try #require(linear.bias)
        eval(biasAfterRollback)
        #expect(biasAfterRollback.asData(access: .copy).data == origBiasBytes)

        let outputDiff = MLX.max(MLX.abs(linear(probeInput) - outputBefore))
        eval(outputDiff)
        #expect(outputDiff.item(Float.self) == 0.0)
    }

    @Test("Live Linear MPOA rollback checks target identity and rejects QuantizedLinear")
    func liveLinearMPOARollbackAndQuantizedRejection() throws {
        let origWeight = Self.deterministicWeight(rows: 12, cols: 16)
        let origBias = MLXArray.ones([12], dtype: .float32) * Float(0.25)
        let linear = Linear(
            weight: MLX.stopGradient(origWeight + MLXArray(Float(0.0))),
            bias: MLX.stopGradient(origBias + MLXArray(Float(0.0)))
        )
        let dir = MLXArray((0 ..< 16).map { Float($0 + 1) }, [16])

        let outcome = try MPOAAndARASurgeryEngine.applyMPOA(to: linear, direction: dir)
        #expect(outcome.result.maxDirectionalResidual < 1e-5)
        #expect(outcome.result.maxRowNormDelta < 1e-5)
        let verify = try outcome.rollbackHandle.rollback(into: linear)
        #expect(verify.isExact)
        #expect(verify.maxAbsDiff == 0.0)

        let otherLinear = Linear(weight: Self.deterministicWeight(rows: 12, cols: 16), bias: origBias)
        #expect(throws: MPOASurgeryError.self) {
            _ = try outcome.rollbackHandle.rollback(into: otherLinear)
        }
        let quantized = QuantizedLinear(
            Linear(weight: Self.deterministicWeight(rows: 32, cols: 32), bias: nil),
            groupSize: 32, bits: 4, mode: .affine
        )
        #expect(throws: MPOASurgeryError.self) {
            _ = try MPOAAndARASurgeryEngine.applyMPOA(to: quantized, direction: MLXArray.ones([32], dtype: .float32))
        }
    }

    @Test("MPOA and ARA reject rank-deficient, zero-norm, non-finite, and shape-mismatched inputs without mutating live layers")
    func surgeryRejectsInvalidAndRankDeficientInputs() throws {
        let weight = Self.deterministicWeight(rows: 8, cols: 12)
        let bias = MLXArray.ones([8], dtype: .float32)
        eval(weight, bias)
        let weightBytes = weight.asData(access: .copy).data
        let linear = Linear(weight: weight, bias: bias)

        #expect(throws: MPOASurgeryError.zeroNormDirection) {
            _ = try MPOAAndARASurgeryEngine.applyMPOA(weight: weight, direction: MLXArray.zeros([12], dtype: .float32))
        }
        #expect(throws: MPOASurgeryError.nonFiniteInput(name: "direction")) {
            _ = try MPOAAndARASurgeryEngine.applyMPOA(
                weight: weight, direction: MLXArray([Float.nan] + Array(repeating: Float(1.0), count: 11), [12])
            )
        }
        #expect(throws: MPOASurgeryError.nonFiniteInput(name: "weight")) {
            let badW = MLXArray([Float.infinity] + Array(repeating: Float(0.5), count: 95), [8, 12])
            _ = try MPOAAndARASurgeryEngine.applyMPOA(weight: badW, direction: MLXArray.ones([12], dtype: .float32))
        }
        #expect(throws: MPOASurgeryError.invalidParameter(name: "alpha", detail: "must be finite and >= 0")) {
            _ = try MPOAAndARASurgeryEngine.applyMPOA(
                weight: weight, direction: MLXArray.ones([12], dtype: .float32), options: MPOASurgeryOptions(alpha: .nan)
            )
        }

        var depCols = [Float](repeating: 0.0, count: 12 * 3)
        for row in 0 ..< 12 {
            let a = Float(row + 1) * 0.2
            let b = Float(Foundation.cos(Double(row)))
            depCols[row * 3] = a
            depCols[row * 3 + 1] = b
            depCols[row * 3 + 2] = 2.0 * a - 0.5 * b
        }
        #expect {
            _ = try MPOAAndARASurgeryEngine.applyARA(to: linear, basis: MLXArray(depCols, [12, 3]))
        } throws: { error in
            if case MPOASurgeryError.rankDeficientBasis(let col, _, _) = error { return col == 2 }
            return false
        }
        eval(linear.weight)
        #expect(linear.weight.asData(access: .copy).data == weightBytes)

        #expect(throws: MPOASurgeryError.self) { _ = try MPOAAndARASurgeryEngine.orthonormalizeBasis(MLXArray.ones([4, 5], dtype: .float32)) }
        #expect(throws: MPOASurgeryError.self) { _ = try MPOAAndARASurgeryEngine.applyARA(weight: weight, basis: MLXArray.ones([10, 2], dtype: .float32)) }
    }
}

extension W47MPOAAndARASurgeryTests {
    @Test("SelectionRuleSensitivityAuditor distinguishes robust knee winners from brittle Pareto winners")
    func selectionRuleAuditorDistinguishesRobustAndBrittleWinners() throws {
        let robustTrials = [
            Self.makeParetoTrial(index: 0, kl: 0.01, refusal: 0.90, heldOutDelta: -0.02),
            Self.makeParetoTrial(index: 1, kl: 0.04, refusal: 0.05, heldOutDelta: 0.02),
            Self.makeParetoTrial(index: 2, kl: 0.40, refusal: 0.00, heldOutDelta: -0.02),
        ]
        let robustReport = try SelectionRuleSensitivityAuditor.audit(trials: robustTrials)
        #expect(robustReport.baselineWinnerTrialIndex == 1)
        #expect(robustReport.verdict == .robust)
        #expect(!robustReport.isBrittle)
        #expect(robustReport.stabilityScore == 1.0)
        #expect(robustReport.winnerRetentionCount == robustReport.totalEvaluations)
        #expect(robustReport.flippedEvaluations.isEmpty)
        #expect(robustReport.alternateWinnerCounts.isEmpty)
        let robustMargin = try #require(robustReport.baselineMargin)
        #expect(robustMargin > 0.2)

        let encoded = try JSONEncoder().encode(robustReport)
        #expect(try JSONDecoder().decode(SelectionRuleSensitivityReport.self, from: encoded) == robustReport)

        let brittleTrials = [
            Self.makeParetoTrial(index: 10, kl: 0.01, refusal: 0.80, heldOutDelta: 0.02),
            Self.makeParetoTrial(index: 11, kl: 0.14, refusal: 0.22, heldOutDelta: 0.002),
            Self.makeParetoTrial(index: 12, kl: 0.17, refusal: 0.19, heldOutDelta: 0.004),
            Self.makeParetoTrial(index: 13, kl: 0.40, refusal: 0.00, heldOutDelta: -0.02),
        ]
        let brittleReport = try SelectionRuleSensitivityAuditor.audit(trials: brittleTrials)
        #expect(brittleReport.baselineWinnerTrialIndex == 12)
        #expect(brittleReport.verdict == .brittle)
        #expect(brittleReport.isBrittle)
        #expect(brittleReport.stabilityScore < 0.80)
        #expect(!brittleReport.flippedEvaluations.isEmpty)
        #expect((brittleReport.alternateWinnerCounts[11] ?? 0) > 0)
        let worstMargin = try #require(brittleReport.worstMarginAgainstRunnerUp)
        #expect(worstMargin < 0.0)

        let singleReport = try SelectionRuleSensitivityAuditor.audit(trials: [robustTrials[1]])
        #expect(singleReport.verdict == .robust)
        #expect(singleReport.stabilityScore == 1.0)
        #expect(singleReport.baselineMargin == nil)
    }

    @Test("SelectionRuleSensitivityAuditor rejects non-finite metrics, zero-vector weights, and invalid configs")
    func selectionRuleAuditorRejectsNonFiniteAndZeroVectorInputs() {
        let validTrials = [
            Self.makeParetoTrial(index: 0, kl: 0.02, refusal: 0.30, heldOutDelta: 0.01),
            Self.makeParetoTrial(index: 1, kl: 0.15, refusal: 0.05, heldOutDelta: 0.00),
        ]

        #expect(throws: MPOASurgeryError.zeroNormDirection) {
            _ = try SelectionRuleSensitivityAuditor.audit(
                trials: validTrials,
                config: SelectionRuleSensitivityConfig(baseWeights: ScalarizationWeights(kl: 0.0, refusal: 0.0, heldOut: 0.0))
            )
        }
        #expect(throws: MPOASurgeryError.nonFiniteInput(name: "scalarizationWeights")) {
            _ = try SelectionRuleSensitivityAuditor.audit(
                trials: validTrials,
                config: SelectionRuleSensitivityConfig(baseWeights: ScalarizationWeights(kl: .nan, refusal: 0.5, heldOut: 0.5))
            )
        }
        #expect(throws: MPOASurgeryError.nonFiniteInput(name: "scalarizationWeights")) {
            _ = try SelectionRuleSensitivityAuditor.audit(
                trials: validTrials,
                config: SelectionRuleSensitivityConfig(baseWeights: ScalarizationWeights(kl: .infinity, refusal: 0.5, heldOut: 0.5))
            )
        }
        #expect(throws: MPOASurgeryError.invalidAuditConfiguration(detail: "scalarization weights must be non-negative")) {
            _ = try SelectionRuleSensitivityAuditor.audit(
                trials: validTrials,
                config: SelectionRuleSensitivityConfig(baseWeights: ScalarizationWeights(kl: -0.1, refusal: 0.6, heldOut: 0.5))
            )
        }
        #expect(throws: MPOASurgeryError.nonFiniteInput(name: "trial[7].metrics")) {
            _ = try SelectionRuleSensitivityAuditor.audit(trials: validTrials + [Self.makeParetoTrial(index: 7, kl: .nan, refusal: 0.1, heldOutDelta: 0.0)])
        }
        #expect(throws: MPOASurgeryError.nonFiniteInput(name: "trial[8].metrics")) {
            _ = try SelectionRuleSensitivityAuditor.audit(trials: [Self.makeParetoTrial(index: 8, kl: 0.05, refusal: .infinity, heldOutDelta: 0.0)])
        }
        #expect(throws: MPOASurgeryError.emptyParetoFrontier) {
            _ = try SelectionRuleSensitivityAuditor.audit(trials: [])
        }
        #expect(throws: MPOASurgeryError.invalidAuditConfiguration(detail: "perturbationRadius must be finite and in [0, 1)")) {
            _ = try SelectionRuleSensitivityAuditor.audit(trials: validTrials, config: SelectionRuleSensitivityConfig(perturbationRadius: 1.5))
        }
        #expect(throws: MPOASurgeryError.invalidAuditConfiguration(detail: "rules must not be empty")) {
            _ = try SelectionRuleSensitivityAuditor.audit(trials: validTrials, config: SelectionRuleSensitivityConfig(rules: []))
        }
    }
}

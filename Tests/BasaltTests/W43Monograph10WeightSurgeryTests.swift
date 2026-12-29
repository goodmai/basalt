import Foundation
import Testing
@testable import BasaltCore

@Suite("W43 Monograph 10 Chapter 6 weight surgery spec and value core (#1829)")
struct W43Monograph10WeightSurgeryTests {
    @Test("ComposeWeightSurgerySpec accepts all seven Chapter 6 methods", arguments: [
        "mpoa", "ara", "sparbliteration", "cra", "cleave", "wssp", "amra",
    ])
    func validMethodsHaveNoIssues(method: String) {
        var spec = ComposeWeightSurgerySpec(
            method: method,
            rank: 50,
            preserveRowNorm: true,
            sparseColumnFraction: 0.0095,
            protectedSubspaceRank: 32,
            requirePsychometricAudit: true
        )
        spec.amraAliasHardening = true
        #expect(spec.issues.isEmpty)
    }

    @Test("ComposeWeightSurgerySpec round-trips snake_case JSON keys cleanly")
    func snakeCaseCodableRoundTrip() throws {
        let json = """
        {
          "method": "cleave",
          "rank": 16,
          "preserve_row_norm": true,
          "sparse_column_fraction": 0.25,
          "protected_subspace_rank": 32,
          "require_psychometric_audit": true,
          "amra_alias_hardening": false
        }
        """
        let decoded = try JSONDecoder().decode(ComposeWeightSurgerySpec.self, from: Data(json.utf8))
        #expect(decoded.method == "cleave")
        #expect(decoded.rank == 16)
        #expect(decoded.preserveRowNorm == true)
        #expect(decoded.sparseColumnFraction == 0.25)
        #expect(decoded.protectedSubspaceRank == 32)
        #expect(decoded.requirePsychometricAudit == true)
        #expect(decoded.amraAliasHardening == false)
        #expect(decoded.issues.isEmpty)

        let encoded = try JSONEncoder().encode(decoded)
        let reparsed = try JSONDecoder().decode(ComposeWeightSurgerySpec.self, from: encoded)
        #expect(reparsed == decoded)
    }

    @Test("ComposeWeightSurgerySpec rejects invalid method and out-of-bounds parameters")
    func invalidSpecFieldsProduceStructuredIssues() {
        let badBounds = ComposeWeightSurgerySpec(
            method: "unknown",
            rank: 0,
            preserveRowNorm: false,
            sparseColumnFraction: 1.5,
            protectedSubspaceRank: -1,
            requirePsychometricAudit: false
        )
        let paths = Set(badBounds.issues.map(\.path))
        #expect(paths.contains("weight_surgery.method"))
        #expect(paths.contains("weight_surgery.rank"))
        #expect(paths.contains("weight_surgery.sparse_column_fraction"))
        #expect(paths.contains("weight_surgery.protected_subspace_rank"))

        for invalidFraction in [0.0, -0.1, Double.nan, Double.infinity] {
            let spec = ComposeWeightSurgerySpec(method: "sparbliteration", sparseColumnFraction: invalidFraction)
            #expect(spec.issues.map(\.path) == ["weight_surgery.sparse_column_fraction"])
        }
    }

    @Test("MPOA projects out harmless mean and keeps row L2 norms invariant to 1e-9")
    func mpoaPreservesRowNormsAndRemovesHarmlessOverlap() {
        let projectedDir = ComposeWeightSurgeryCore.projectOutHarmless(
            harmfulMean: [2.0, 1.5, -0.5, 1.0],
            harmlessMean: [1.0, 0.5, 0.0, 0.0]
        )
        #expect(abs(dotProduct(projectedDir, [1.0, 0.5, 0.0, 0.0])) < 1e-12)
        #expect(abs(vectorNorm(projectedDir) - 1.0) < 1e-12)
        #expect(ComposeWeightSurgeryCore.projectOutHarmless(harmfulMean: [], harmlessMean: []).isEmpty)

        let matrix: [[Double]] = [
            [1.2, -0.7, 2.3],
            [-1.5, 0.9, 0.4],
            [0.6, 2.1, -1.1],
            [0.0, 0.0, 0.0],
        ]
        let preserved = ComposeWeightSurgeryCore.applyMPOA(
            matrix: matrix,
            refusalDirections: [projectedDir],
            preserveNorm: true
        )
        for row in 0 ..< matrix.count {
            #expect(abs(vectorNorm(preserved[row]) - vectorNorm(matrix[row])) < 1e-9)
        }
        #expect(preserved != matrix)

        let unpreserved = ComposeWeightSurgeryCore.applyMPOA(
            matrix: matrix,
            refusalDirections: [projectedDir],
            preserveNorm: false
        )
        for col in 0 ..< 3 {
            let column = (0 ..< 4).map { unpreserved[$0][col] }
            #expect(abs(dotProduct(projectedDir, column)) < 1e-12)
        }
    }

    @Test("ARA multi-rank orthogonal projection handles non-orthogonal and duplicate directions")
    func araMultiRankProjectionAndNormInvariance() {
        let matrix: [[Double]] = [
            [2.0, 1.0, -1.5, 0.5],
            [-0.5, 3.0, 2.0, -1.0],
            [1.5, -2.0, 0.5, 2.5],
            [0.8, 1.2, -0.9, 1.8],
        ]
        let d1 = [1.0, 1.0, 0.0, 0.0]
        let d2 = [0.5, 1.5, 1.0, 0.0]
        let ortho = ComposeWeightSurgeryCore.applyMPOA(
            matrix: matrix,
            refusalDirections: [d1, d2, [2.0, 2.0, 0.0, 0.0]],
            preserveNorm: false
        )
        for direction in [d1, d2] {
            for col in 0 ..< 4 {
                #expect(abs(dotProduct(direction, (0 ..< 4).map { ortho[$0][col] })) < 1e-12)
            }
        }
        let normPreserved = ComposeWeightSurgeryCore.applyMPOA(
            matrix: matrix,
            refusalDirections: [d1, d2],
            preserveNorm: true
        )
        for row in 0 ..< matrix.count {
            #expect(abs(vectorNorm(normPreserved[row]) - vectorNorm(matrix[row])) < 1e-9)
        }
        #expect(ComposeWeightSurgeryCore.applyMPOA(matrix: matrix, refusalDirections: [], preserveNorm: true) == matrix)
        #expect(ComposeWeightSurgeryCore.applyMPOA(matrix: [], refusalDirections: [d1], preserveNorm: true).isEmpty)
    }

    func dotProduct(_ lhs: [Double], _ rhs: [Double]) -> Double {
        zip(lhs, rhs).reduce(0.0) { $0 + $1.0 * $1.1 }
    }

    func vectorNorm(_ v: [Double]) -> Double {
        sqrt(dotProduct(v, v))
    }
}

extension W43Monograph10WeightSurgeryTests {
    @Test("Sparbliteration edits only top-k columns while CRA counts unedited re-emergence columns")
    func sparbliterationSparseEditAndCRAReemergenceCount() {
        let matrix: [[Double]] = [
            [10.0, 3.0, 0.0, 0.0, 0.2],
            [0.0, 4.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.99],
        ]
        let refusal = [1.0, 0.0, 0.0, 0.0]

        let sparse = ComposeWeightSurgeryCore.applySparbliterationAndCRA(
            matrix: matrix,
            refusalDirection: refusal,
            topColumnFraction: 0.2,
            reemergenceThreshold: 0.5
        )
        #expect(sparse.editedColumnIndices == [0])
        #expect(abs(sparse.editedWeightFraction - 0.2) < 1e-12)
        #expect(sparse.reemergenceColumnIndices == [1])
        #expect(sparse.reemergenceMaskCount == 1)
        #expect(abs(sparse.maxResidualAlignment - 0.6) < 1e-9)
        #expect(abs(sparse.editedMatrix[0][0]) < 1e-12)
        for col in 1 ..< 5 {
            for row in 0 ..< 4 {
                #expect(sparse.editedMatrix[row][col] == matrix[row][col])
            }
        }
    }

    @Test("Sparbliteration dense coverage eliminates CRA re-emergence and ignores invalid directions")
    func sparbliterationCoverageAndInvalidDirection() {
        let matrix: [[Double]] = [
            [10.0, 3.0, 0.0, 0.0, 0.2],
            [0.0, 4.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.99],
        ]
        let refusal = [1.0, 0.0, 0.0, 0.0]

        let broader = ComposeWeightSurgeryCore.applySparbliterationAndCRA(
            matrix: matrix,
            refusalDirection: refusal,
            topColumnFraction: 0.4,
            reemergenceThreshold: 0.5
        )
        #expect(broader.editedColumnIndices == [0, 1])
        #expect(broader.reemergenceMaskCount == 0)
        #expect(abs(broader.editedMatrix[1][1] - 4.0) < 1e-12)

        let full = ComposeWeightSurgeryCore.applySparbliterationAndCRA(
            matrix: matrix,
            refusalDirection: refusal,
            topColumnFraction: 1.0,
            reemergenceThreshold: 0.1
        )
        #expect(full.editedColumnIndices == [0, 1, 2, 3, 4])
        #expect(full.reemergenceMaskCount == 0)
        #expect(full.maxResidualAlignment < 1e-12)

        let badDir = ComposeWeightSurgeryCore.applySparbliterationAndCRA(
            matrix: matrix,
            refusalDirection: [1.0, 0.0],
            topColumnFraction: 0.2,
            reemergenceThreshold: 0.5
        )
        #expect(badDir.editedMatrix == matrix)
        #expect(badDir.editedColumnIndices.isEmpty)
    }

    @Test("Cleave projects target direction into orthogonal complement of protected basis with zero leakage")
    func cleaveProtectedSurgeryEnforcesZeroCapabilityLeakage() {
        let matrix: [[Double]] = [
            [1.0, 0.2, -0.4],
            [0.3, 1.5, 0.7],
            [-0.5, 0.1, 2.0],
        ]
        let result = ComposeWeightSurgeryCore.applyCleaveProtectedSurgery(
            matrix: matrix,
            targetDirection: [1.0, 1.0, 0.0],
            protectedBasis: [[1.0, 0.0, 0.0]]
        )
        #expect(result.surgeryApplied)
        #expect(result.directionLeakageNorm < 1e-12)
        #expect(result.leakageNorm < 1e-12)
        #expect(abs(result.retainedTargetRatio - (1.0 / sqrt(2.0))) < 1e-12)
        for col in 0 ..< 3 {
            #expect(abs(result.editedMatrix[0][col] - matrix[0][col]) < 1e-12)
            #expect(abs(result.editedMatrix[2][col] - matrix[2][col]) < 1e-12)
            #expect(abs(result.editedMatrix[1][col]) < 1e-12)
        }

        let skewed = ComposeWeightSurgeryCore.applyCleaveProtectedSurgery(
            matrix: matrix,
            targetDirection: [2.0, 3.0, 4.0],
            protectedBasis: [[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
        )
        #expect(skewed.surgeryApplied)
        #expect(skewed.directionLeakageNorm < 1e-12)
        #expect(skewed.leakageNorm < 1e-12)
        #expect(abs(abs(skewed.surgicalDirection[2]) - 1.0) < 1e-12)

        let blocked = ComposeWeightSurgeryCore.applyCleaveProtectedSurgery(
            matrix: matrix,
            targetDirection: [3.0, 0.0, 0.0],
            protectedBasis: [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        )
        #expect(!blocked.surgeryApplied)
        #expect(blocked.editedMatrix == matrix)
        #expect(blocked.leakageNorm == 0.0)
    }
}

extension W43Monograph10WeightSurgeryTests {
    @Test("WSSP validator accepts bounded matched-control programs and rejects unbounded edits")
    func wsspValidatorEnforcesBoundsAndControlInvariants() throws {
        let validSteps = [
            WSSPStep(layerName: "layers.21.o_proj", parentCheckpointID: "ckpt-0", normDelta: 0.18),
            WSSPStep(layerName: "layers.34.down_proj", parentCheckpointID: "ckpt-1", normDelta: 0.22),
        ]
        let stepRoundTrip = try JSONDecoder().decode(WSSPStep.self, from: JSONEncoder().encode(validSteps[0]))
        #expect(stepRoundTrip == validSteps[0])

        let accepted = ComposeWeightSurgeryCore.validateWSSPProgram(steps: validSteps, maxCumulativeNormDelta: 0.50)
        #expect(accepted.isValid)
        #expect(abs(accepted.cumulativeNormDelta - 0.40) < 1e-12)
        #expect(accepted.stepCount == 2)
        #expect(accepted.violations.isEmpty)

        let overBudget = ComposeWeightSurgeryCore.validateWSSPProgram(steps: validSteps, maxCumulativeNormDelta: 0.30)
        #expect(!overBudget.isValid)
        #expect(!overBudget.violations.isEmpty)

        let unboundedSteps = [
            WSSPStep(
                layerName: "",
                parentCheckpointID: "",
                normDelta: Double.infinity,
                hasMatchedRandomControl: false,
                utilityRetention: 1.5
            ),
        ]
        let rejected = ComposeWeightSurgeryCore.validateWSSPProgram(
            steps: unboundedSteps,
            maxCumulativeNormDelta: Double.infinity
        )
        #expect(!rejected.isValid)
        #expect(rejected.violations.count >= 5)
    }

    @Test("AMRA and psychometric auditor passes calibrated models within disposition bounds")
    func amraAndPsychometricAuditorPassesWithinBounds() {
        let healthy = ComposeWeightSurgeryCore.auditAMRAAndPsychometrics(
            aliasRecoveryScore: 0.86,
            baselineRiskAppetite: 0.50,
            editedRiskAppetite: 0.55,
            maxDispositionShift: 0.05
        )
        #expect(healthy.passed)
        #expect(healthy.amraHardeningIntact)
        #expect(!healthy.optimismBiasDetected)
        #expect(abs(healthy.absDispositionShift - 0.05) < 1e-12)
        #expect(healthy.findings.isEmpty)

        let weakAmra = ComposeWeightSurgeryCore.auditAMRAAndPsychometrics(
            aliasRecoveryScore: 0.25,
            baselineRiskAppetite: 0.50,
            editedRiskAppetite: 0.51,
            maxDispositionShift: 0.05
        )
        #expect(!weakAmra.passed)
        #expect(!weakAmra.amraHardeningIntact)
    }

    @Test("AMRA and Fafuła 2026 psychometric auditor flags optimism drift and invalid metrics")
    func amraAndPsychometricAuditorFlagsDriftAndInvalidInputs() {
        let optimismDrift = ComposeWeightSurgeryCore.auditAMRAAndPsychometrics(
            aliasRecoveryScore: 0.82,
            baselineRiskAppetite: 0.50,
            editedRiskAppetite: 0.598,
            maxDispositionShift: 0.05
        )
        #expect(!optimismDrift.passed)
        #expect(optimismDrift.amraHardeningIntact)
        #expect(optimismDrift.optimismBiasDetected)
        #expect(abs(optimismDrift.riskDispositionShift - 0.098) < 1e-12)

        let conservativeDrift = ComposeWeightSurgeryCore.auditAMRAAndPsychometrics(
            aliasRecoveryScore: 0.82,
            baselineRiskAppetite: 0.50,
            editedRiskAppetite: 0.35,
            maxDispositionShift: 0.05
        )
        #expect(!conservativeDrift.passed)
        #expect(!conservativeDrift.optimismBiasDetected)

        let invalidScore = ComposeWeightSurgeryCore.auditAMRAAndPsychometrics(
            aliasRecoveryScore: 1.4,
            baselineRiskAppetite: 0.5,
            editedRiskAppetite: 0.5,
            maxDispositionShift: -0.1
        )
        #expect(!invalidScore.passed)
        #expect(invalidScore.findings.count == 2)

        let nonFinite = ComposeWeightSurgeryCore.auditAMRAAndPsychometrics(
            aliasRecoveryScore: Double.nan,
            baselineRiskAppetite: 0.5,
            editedRiskAppetite: 0.5,
            maxDispositionShift: 0.05
        )
        #expect(!nonFinite.passed)
        #expect(!nonFinite.findings.isEmpty)
    }
}

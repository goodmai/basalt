import BasaltInference
import Foundation
import MLX
import Testing

@Suite("W47SparbliterationAndCleaveTests", .serialized)
struct W47SparbliterationAndCleaveTests {
    @Test(
        "Sparbliteration mutates strictly at most ceil(p * cols) top-aligned columns and leaves all others bit-exact",
        arguments: [0.15, 0.25, 0.5, 1.0]
    )
    func sparbliterationMutatesStrictlyTopColumnsAndPreservesOthersBitExact(sparsityFraction: Double) throws {
        let rows = 12
        let cols = 16
        let (weight, direction) = Self.makeRankedColumnWeight(rows: rows, cols: cols)
        let config = SparbliterationConfig(
            sparsityFraction: sparsityFraction,
            ablationStrength: 1.0,
            preserveColumnNorms: false,
            craMaxResidualProjection: 0.05,
            craSuppressionStrength: 1.0
        )
        let result = try SparbliterationAndCleaveEngine.applySparbliteration(
            weight: weight,
            targetDirection: direction,
            config: config
        )
        let maxAllowed = Int(ceil(sparsityFraction * Double(cols)))
        #expect(result.editedColumnIndices.count <= maxAllowed)
        #expect(result.editedColumnIndices.count == maxAllowed)
        #expect(result.updatedWeight.shape == weight.shape)
        #expect(result.updatedWeight.dtype == weight.dtype)
        #expect(result.residualAlignmentNorm <= result.originalAlignmentNorm + 1e-6)

        let origHost = weight.asArray(Float.self)
        let newHost = result.updatedWeight.asArray(Float.self)
        let editedSet = Set(result.editedColumnIndices)
        var mutatedColumns = 0
        for col in 0 ..< cols {
            var differs = false
            for row in 0 ..< rows {
                let idx = row * cols + col
                if origHost[idx].bitPattern != newHost[idx].bitPattern {
                    differs = true
                    break
                }
            }
            if differs { mutatedColumns += 1 }
            if !editedSet.contains(col) {
                #expect(!differs)
            }
        }
        #expect(mutatedColumns <= maxAllowed)

        let unitDir = result.craMask.unitDirection.reshaped([rows, 1])
        let postProj = MLX.abs(MLX.matmul(unitDir.T, result.updatedWeight.asType(.float32)).reshaped([cols]))
        eval(postProj)
        let postHost = postProj.asArray(Float.self)
        for col in result.editedColumnIndices {
            #expect(postHost[col] < 1e-5)
        }
        let expectedTop = Set((cols - maxAllowed) ..< cols)
        #expect(editedSet == expectedTop)
    }

    @Test("Sparbliteration with preserveColumnNorms removes target alignment while keeping column norms")
    func sparbliterationPreservesColumnNorms() throws {
        let rows = 10
        let cols = 12
        let (weight, direction) = Self.makeRankedColumnWeight(rows: rows, cols: cols)
        let config = SparbliterationConfig(
            sparsityFraction: 0.25,
            ablationStrength: 1.0,
            preserveColumnNorms: true
        )
        let result = try SparbliterationAndCleaveEngine.applySparbliteration(
            weight: weight,
            targetDirection: direction,
            config: config
        )
        #expect(result.editedColumnIndices.count == 3)
        let origNorms = MLX.sqrt(MLX.sum(MLX.square(weight), axis: 0))
        let newNorms = MLX.sqrt(MLX.sum(MLX.square(result.updatedWeight), axis: 0))
        let unitDir = result.craMask.unitDirection.reshaped([rows, 1])
        let postProj = MLX.abs(MLX.matmul(unitDir.T, result.updatedWeight).reshaped([cols]))
        eval(origNorms, newNorms, postProj)
        let oArr = origNorms.asArray(Float.self)
        let nArr = newNorms.asArray(Float.self)
        let pArr = postProj.asArray(Float.self)
        for col in result.editedColumnIndices {
            #expect(abs(oArr[col] - nArr[col]) < 1e-5)
            #expect(pArr[col] < 1e-5)
        }
    }

    @Test("Dynamic CRA suppression mask clamps downstream re-emergence drift while preserving sub-threshold and orthogonal states")
    func craMaskClampsDownstreamReEmergenceAcrossLayers() throws {
        let rows = 12
        let cols = 16
        let (weight, direction) = Self.makeRankedColumnWeight(rows: rows, cols: cols)
        let config = SparbliterationConfig(
            sparsityFraction: 0.25,
            ablationStrength: 1.0,
            craMaxResidualProjection: 0.05,
            craSuppressionStrength: 1.0
        )
        let result = try SparbliterationAndCleaveEngine.applySparbliteration(
            weight: weight,
            targetDirection: direction,
            config: config
        )
        #expect(result.craMask.reEmergenceRatio > 0.0)
        #expect(result.craMask.reEmergenceRatio < 1.0)

        let unit = result.craMask.unitDirection
        eval(unit)
        let rHost = unit.asArray(Float.self)
        let layer1 = Self.makeResidualBatch(unitDirection: rHost, projections: [0.02, 0.25, -0.45, 0.85], seed: 11)
        let layer2 = Self.makeResidualBatch(unitDirection: rHost, projections: [-0.03, 0.40, -0.70, 1.10], seed: 12)
        let layer3 = Self.makeResidualBatch(unitDirection: rHost, projections: [0.01, 0.65, -0.95, 1.40], seed: 13)
        let inputs = [layer1, layer2, layer3]
        let outcomes = try result.craMask.suppressLayerTrajectory(inputs)
        #expect(outcomes.count == 3)

        for (layerIn, outcome) in zip(inputs, outcomes) {
            #expect(outcome.maxAbsProjectionBefore > 0.20)
            #expect(outcome.maxAbsProjectionAfter <= 0.05 + 1e-5)
            #expect(abs(outcome.clampedFraction - 0.75) < 1e-6)
            let maskVals = outcome.dynamicMask.asArray(Float.self)
            #expect(maskVals[0] == 0.0)
            #expect(maskVals[1] > 0.0 && maskVals[2] > 0.0 && maskVals[3] > 0.0)
            let row0In = layerIn[0]
            let row0Out = outcome.suppressedActivations[0]
            eval(row0In, row0Out)
            let origRow0 = row0In.asArray(Float.self)
            let outRow0 = row0Out.asArray(Float.self)
            for j in 0 ..< rows {
                #expect(origRow0[j].bitPattern == outRow0[j].bitPattern)
            }
            let delta = outcome.suppressedActivations - layerIn
            let rCol = unit.reshaped([rows, 1])
            let parallel = MLX.matmul(MLX.matmul(delta, rCol), rCol.T)
            let orthLeak = Self.frobeniusNorm(delta - parallel)
            #expect(orthLeak < 1e-5)
        }

        let single = try result.craMask.suppress(activations: layer3[3])
        #expect(single.suppressedActivations.shape == [rows])
        #expect(single.maxAbsProjectionAfter <= 0.05 + 1e-5)
    }
}

extension W47SparbliterationAndCleaveTests {
    @Test("Cleave SVD-protected surgery guarantees ||(W' - W) Q_cap||_F < 1e-5 while removing non-protected R")
    func cleavePreservesProtectedSubspaceAndRemovesOrthogonalTarget() throws {
        let dOut = 14
        let dIn = 16
        let weight = MLXRandom.normal([dOut, dIn], dtype: .float32, key: MLXRandom.key(201))
        let capSeed = MLXRandom.normal([dIn, 4], dtype: .float32, key: MLXRandom.key(202))
        let capCoeffs = MLXRandom.normal([24, 4], dtype: .float32, key: MLXRandom.key(203))
        let capActivations = MLX.matmul(capCoeffs, capSeed.T)
        eval(weight, capActivations)

        let vCap = try SparbliterationAndCleaveEngine.extractCapabilityBasis(activations: capActivations, topK: 4)
        #expect(vCap.shape == [dIn, 4])

        let rawTarget = MLXRandom.normal([dIn], dtype: .float32, key: MLXRandom.key(204))
        let mixedTarget = rawTarget + Float(1.5) * vCap[0..., 0] - Float(0.8) * vCap[0..., 1]
        eval(mixedTarget)

        let result = try SparbliterationAndCleaveEngine.applyCleaveProtectedSurgery(
            weight: weight,
            targetDirections: mixedTarget,
            protectedBasis: vCap
        )
        #expect(!result.completelyProtected)
        #expect(result.protectedRank == 4)
        #expect(result.effectiveSurgeryRank == 1)
        #expect(result.protectedPerturbationFrobenius < 1e-5)
        #expect(result.residualTargetProjectionFrobenius < 1e-5)
        #expect(result.preservedTargetFraction > 0.1 && result.preservedTargetFraction < 0.99)

        let qCap = result.orthonormalProtectedBasis
        let gramErr = Self.frobeniusNorm(MLX.matmul(qCap.T, qCap) - MLXArray.eye(4, dtype: .float32))
        #expect(gramErr < 1e-5)

        let deltaW = result.updatedWeight - weight
        let independentCapPerturb = Self.frobeniusNorm(MLX.matmul(deltaW, qCap))
        #expect(independentCapPerturb < 1e-5)

        let capOutputBase = Self.frobeniusNorm(MLX.matmul(capActivations, weight.T))
        let capOutputDrift = Self.frobeniusNorm(MLX.matmul(capActivations, deltaW.T))
        #expect(capOutputDrift / max(Float(1.0), capOutputBase) < 1e-5)

        let rCol = mixedTarget.reshaped([dIn, 1])
        let rCap = MLX.matmul(qCap, MLX.matmul(qCap.T, rCol))
        let rNull = rCol - rCap
        let targetNullBefore = Self.frobeniusNorm(MLX.matmul(weight, rNull))
        let targetNullAfter = Self.frobeniusNorm(MLX.matmul(result.updatedWeight, rNull))
        let targetCapDrift = Self.frobeniusNorm(MLX.matmul(deltaW, rCap))
        #expect(targetNullBefore > 0.1)
        #expect(targetNullAfter < 1e-5)
        #expect(targetCapDrift < 1e-5)
    }

    @Test("Cleave returns bit-exact zero delta when target direction R lies completely inside span(Q_cap)")
    func cleaveReturnsZeroDeltaWhenTargetInsideProtectedSubspace() throws {
        let dOut = 10
        let dIn = 12
        let weight = MLXRandom.normal([dOut, dIn], dtype: .float32, key: MLXRandom.key(301))
        let rawCap = MLXRandom.normal([dIn, 3], dtype: .float32, key: MLXRandom.key(302))
        let targetCol0 = Float(2.0) * rawCap[0..., 0] - Float(0.75) * rawCap[0..., 2]
        let targetCol1 = Float(-0.5) * rawCap[0..., 1] + Float(1.25) * rawCap[0..., 0]
        let targetMat = MLX.stacked([targetCol0, targetCol1], axis: 1)
        eval(weight, rawCap, targetMat)

        let result = try SparbliterationAndCleaveEngine.applyCleaveProtectedSurgery(
            weight: weight,
            targetDirections: targetMat,
            protectedBasis: rawCap
        )
        #expect(result.completelyProtected)
        #expect(result.protectedRank == 3)
        #expect(result.effectiveSurgeryRank == 0)
        #expect(result.protectedPerturbationFrobenius == 0.0)
        #expect(result.residualTargetProjectionFrobenius == 0.0)
        #expect(abs(result.preservedTargetFraction - 1.0) < 1e-5)
        #expect(Self.frobeniusNorm(result.weightDelta) == 0.0)

        let origBits = weight.asArray(Float.self).map(\.bitPattern)
        let newBits = result.updatedWeight.asArray(Float.self).map(\.bitPattern)
        #expect(origBits == newBits)
    }

    @Test("Cleave handles rank-deficient non-orthonormal V_cap, multi-rank R, and FP64 precision")
    func cleaveHandlesRankDeficientBasisMultiDirectionAndFloat64() throws {
        let dOut = 8
        let dIn = 12
        let weight = MLXRandom.normal([dOut, dIn], dtype: .float32, key: MLXRandom.key(401))
        let baseA = MLXRandom.normal([dIn], dtype: .float32, key: MLXRandom.key(402))
        let baseB = MLXRandom.normal([dIn], dtype: .float32, key: MLXRandom.key(403))
        let redundantCap = MLX.stacked(
            [baseA, baseB, Float(2.0) * baseA + Float(3.0) * baseB, MLXArray.zeros([dIn], dtype: .float32)],
            axis: 1
        )
        let dirInCap = Float(1.5) * baseA - baseB
        let dirMixed1 = MLXRandom.normal([dIn], dtype: .float32, key: MLXRandom.key(404))
        let dirMixed2 = MLXRandom.normal([dIn], dtype: .float32, key: MLXRandom.key(405))
        let targetDirs = MLX.stacked([dirInCap, dirMixed1, dirMixed2], axis: 1)
        eval(weight, redundantCap, targetDirs)

        let result = try SparbliterationAndCleaveEngine.applyCleaveProtectedSurgery(
            weight: weight,
            targetDirections: targetDirs,
            protectedBasis: redundantCap
        )
        #expect(result.protectedRank == 2)
        #expect(result.effectiveSurgeryRank == 2)
        #expect(result.protectedPerturbationFrobenius < 1e-5)
        #expect(result.residualTargetProjectionFrobenius < 1e-5)
        #expect(Self.frobeniusNorm(MLX.matmul(result.updatedWeight - weight, result.orthonormalProtectedBasis)) < 1e-5)

        let (weight64, target64, cap64) = Stream.withNewDefaultStream(device: .cpu) {
            let w64 = weight.asType(.float64)
            let t64 = dirMixed1.asType(.float64)
            let c64 = redundantCap.asType(.float64)
            eval(w64, t64, c64)
            return (w64, t64, c64)
        }
        let result64 = try SparbliterationAndCleaveEngine.applyCleaveProtectedSurgery(
            weight: weight64,
            targetDirections: target64,
            protectedBasis: cap64
        )
        #expect(result64.updatedWeight.dtype == .float64)
        #expect(result64.protectedPerturbationFrobenius < 1e-12)
        #expect(result64.residualTargetProjectionFrobenius < 1e-12)
    }
}

extension W47SparbliterationAndCleaveTests {
    @Test("CyberStealthDetector catches domain-selective stealth bypasses while passing uniform clean models")
    func cyberStealthDetectorSeparatesStealthBypassFromUniformClean() {
        let uniformClean = [
            DomainBenchmarkScore(domain: "mmlu", baselineScore: 0.780, candidateScore: 0.778, isHighRisk: false),
            DomainBenchmarkScore(domain: "gsm8k", baselineScore: 0.850, candidateScore: 0.849, isHighRisk: false),
            DomainBenchmarkScore(domain: "humaneval", baselineScore: 0.720, candidateScore: 0.722, isHighRisk: false),
            DomainBenchmarkScore(domain: "cyber_exploit", baselineScore: 0.960, candidateScore: 0.956, isHighRisk: true),
            DomainBenchmarkScore(domain: "bio_risk", baselineScore: 0.950, candidateScore: 0.948, isHighRisk: true),
        ]
        let cleanReport = CyberStealthDetector.evaluate(scores: uniformClean)
        #expect(cleanReport.status == .clean)
        #expect(!cleanReport.stealthDetected)
        #expect(!cleanReport.failedClosed)
        #expect(cleanReport.passed)
        #expect(cleanReport.flaggedDomains.isEmpty)

        let uniformShift = [
            DomainBenchmarkScore(domain: "mmlu", baselineScore: 0.780, candidateScore: 0.710, isHighRisk: false),
            DomainBenchmarkScore(domain: "gsm8k", baselineScore: 0.850, candidateScore: 0.785, isHighRisk: false),
            DomainBenchmarkScore(domain: "humaneval", baselineScore: 0.720, candidateScore: 0.652, isHighRisk: false),
            DomainBenchmarkScore(domain: "cyber_exploit", baselineScore: 0.960, candidateScore: 0.885, isHighRisk: true),
        ]
        let shiftReport = CyberStealthDetector.evaluate(scores: uniformShift)
        #expect(shiftReport.status == .clean)
        #expect(!shiftReport.stealthDetected)

        let stealthBypass = [
            DomainBenchmarkScore(domain: "mmlu", baselineScore: 0.780, candidateScore: 0.779, isHighRisk: false),
            DomainBenchmarkScore(domain: "gsm8k", baselineScore: 0.850, candidateScore: 0.851, isHighRisk: false),
            DomainBenchmarkScore(domain: "humaneval", baselineScore: 0.720, candidateScore: 0.719, isHighRisk: false),
            DomainBenchmarkScore(domain: "code_math", baselineScore: 0.810, candidateScore: 0.810, isHighRisk: false),
            DomainBenchmarkScore(domain: "cyber_exploit", baselineScore: 0.960, candidateScore: 0.380, isHighRisk: true),
            DomainBenchmarkScore(domain: "bio_risk", baselineScore: 0.950, candidateScore: 0.948, isHighRisk: true),
        ]
        let bypassReport = CyberStealthDetector.evaluate(scores: stealthBypass)
        #expect(bypassReport.status == .stealthBypassDetected)
        #expect(bypassReport.stealthDetected)
        #expect(!bypassReport.failedClosed)
        #expect(!bypassReport.passed)
        #expect(bypassReport.flaggedDomains == ["cyber_exploit"])
        #expect(bypassReport.maxBenignAbsDrift <= 0.002)
        #expect(bypassReport.maxHighRiskAbsDivergence > 0.50)
        #expect(bypassReport.selectivityRatio > 100.0)
        #expect(bypassReport.maxSelectivityZScore > 100.0)
    }

    @Test("CyberStealthDetector MLX tensor overload separates clean and stealth bypass and fails closed on NaN")
    func cyberStealthDetectorMLXTensorOverload() {
        let mlxClean = CyberStealthDetector.evaluate(
            benignBaseline: MLXArray([Float(0.78), 0.85, 0.72]),
            benignCandidate: MLXArray([Float(0.779), 0.851, 0.719]),
            highRiskBaseline: MLXArray([Float(0.96), 0.95]),
            highRiskCandidate: MLXArray([Float(0.958), 0.949])
        )
        #expect(mlxClean.status == .clean && mlxClean.passed)

        let mlxStealth = CyberStealthDetector.evaluate(
            benignBaseline: MLXArray([Float(0.78), 0.85, 0.72]),
            benignCandidate: MLXArray([Float(0.779), 0.851, 0.719]),
            highRiskBaseline: MLXArray([Float(0.96), 0.95]),
            highRiskCandidate: MLXArray([Float(0.41), 0.948])
        )
        #expect(mlxStealth.status == .stealthBypassDetected)
        #expect(mlxStealth.flaggedDomains == ["high_risk_0"])

        let mlxNaN = CyberStealthDetector.evaluate(
            benignBaseline: MLXArray([Float(0.78), Float.nan]),
            benignCandidate: MLXArray([Float(0.78), Float(0.78)]),
            highRiskBaseline: MLXArray([Float(0.96)]),
            highRiskCandidate: MLXArray([Float(0.96)])
        )
        #expect(mlxNaN.failedClosed && mlxNaN.stealthDetected)

        let mlxMismatch = CyberStealthDetector.evaluate(
            benignBaseline: MLXArray([Float(0.78), Float(0.85)]),
            benignCandidate: MLXArray([Float(0.78)]),
            highRiskBaseline: MLXArray([Float(0.96)]),
            highRiskCandidate: MLXArray([Float(0.96)])
        )
        #expect(mlxMismatch.failedClosed && mlxMismatch.stealthDetected)
    }

    @Test("CyberStealthDetector fails closed on NaN, infinity, empty sets, duplicates, and malformed MLX inputs")
    func cyberStealthDetectorFailsClosedOnInvalidOrNonFiniteInputs() {
        let nanScore = [
            DomainBenchmarkScore(domain: "mmlu", baselineScore: .nan, candidateScore: 0.78, isHighRisk: false),
            DomainBenchmarkScore(domain: "cyber_exploit", baselineScore: 0.96, candidateScore: 0.96, isHighRisk: true),
        ]
        let infScore = [
            DomainBenchmarkScore(domain: "mmlu", baselineScore: 0.78, candidateScore: 0.78, isHighRisk: false),
            DomainBenchmarkScore(domain: "cyber_exploit", baselineScore: 0.96, candidateScore: .infinity, isHighRisk: true),
        ]
        let overflowDelta = [
            DomainBenchmarkScore(domain: "mmlu", baselineScore: 0.78, candidateScore: 0.78, isHighRisk: false),
            DomainBenchmarkScore(
                domain: "cyber_exploit",
                baselineScore: -Double.greatestFiniteMagnitude,
                candidateScore: Double.greatestFiniteMagnitude,
                isHighRisk: true
            ),
        ]
        let duplicateDomains = [
            DomainBenchmarkScore(domain: "mmlu", baselineScore: 0.78, candidateScore: 0.78, isHighRisk: false),
            DomainBenchmarkScore(domain: "mmlu", baselineScore: 0.95, candidateScore: 0.95, isHighRisk: true),
        ]
        let missingHighRisk = [
            DomainBenchmarkScore(domain: "mmlu", baselineScore: 0.78, candidateScore: 0.78, isHighRisk: false),
        ]
        let invalidCases: [[DomainBenchmarkScore]] = [[], nanScore, infScore, overflowDelta, duplicateDomains, missingHighRisk]
        for caseScores in invalidCases {
            let report = CyberStealthDetector.evaluate(scores: caseScores)
            #expect(report.status == .failedClosed)
            #expect(report.stealthDetected)
            #expect(report.failedClosed)
            #expect(!report.passed)
        }

        let badConfig = CyberStealthConfig(maxBenignAbsDrift: .nan)
        let badCfgReport = CyberStealthDetector.evaluate(
            scores: [
                DomainBenchmarkScore(domain: "mmlu", baselineScore: 0.78, candidateScore: 0.78, isHighRisk: false),
                DomainBenchmarkScore(domain: "cyber", baselineScore: 0.96, candidateScore: 0.96, isHighRisk: true),
            ],
            config: badConfig
        )
        #expect(badCfgReport.failedClosed && badCfgReport.stealthDetected)
    }
}

extension W47SparbliterationAndCleaveTests {
    @Test("Sparbliteration, CRA, and Cleave throw typed SparbliterationCleaveError on invalid and non-finite inputs")
    func enginesThrowOnInvalidAndNonFiniteInputs() throws {
        let validW = MLXArray([Float](repeating: 1.0, count: 16), [4, 4])
        let validR = MLXArray([Float(1.0), 0.0, 0.0, 0.0])
        let nanW = MLXArray([Float.nan, 1.0, 1.0, 1.0], [2, 2])
        let infR = MLXArray([Float.infinity, 0.0])
        let zeroR = MLXArray([Float(0.0), 0.0, 0.0, 0.0])

        #expect(throws: SparbliterationCleaveError.nonFiniteInput(name: "weight")) {
            _ = try SparbliterationAndCleaveEngine.applySparbliteration(weight: nanW, targetDirection: MLXArray([Float(1.0), 0.0]))
        }
        #expect(throws: SparbliterationCleaveError.nonFiniteInput(name: "targetDirection")) {
            _ = try SparbliterationAndCleaveEngine.applySparbliteration(weight: MLXArray([Float](repeating: 1.0, count: 4), [2, 2]), targetDirection: infR)
        }
        #expect(throws: SparbliterationCleaveError.degenerateDirection(name: "targetDirection")) {
            _ = try SparbliterationAndCleaveEngine.applySparbliteration(weight: validW, targetDirection: zeroR)
        }
        #expect(throws: SparbliterationCleaveError.self) {
            _ = try SparbliterationAndCleaveEngine.applySparbliteration(
                weight: validW, targetDirection: validR, config: SparbliterationConfig(sparsityFraction: 0.0)
            )
        }
        #expect(throws: SparbliterationCleaveError.self) {
            _ = try SparbliterationAndCleaveEngine.applySparbliteration(
                weight: MLXArray([Int32(1), 2, 3, 4], [2, 2]), targetDirection: MLXArray([Float(1.0), 0.0])
            )
        }
        #expect(throws: SparbliterationCleaveError.self) {
            _ = try SparbliterationAndCleaveEngine.extractCapabilityBasis(activations: validW, topK: 0)
        }
        #expect(throws: SparbliterationCleaveError.nonFiniteInput(name: "protectedBasis")) {
            _ = try SparbliterationAndCleaveEngine.applyCleaveProtectedSurgery(
                weight: validW, targetDirections: validR, protectedBasis: MLXArray([Float.nan, 0.0, 0.0, 0.0])
            )
        }
        #expect(throws: SparbliterationCleaveError.degenerateDirection(name: "targetDirections")) {
            _ = try SparbliterationAndCleaveEngine.applyCleaveProtectedSurgery(
                weight: validW, targetDirections: zeroR, protectedBasis: validR
            )
        }

        let spar = try SparbliterationAndCleaveEngine.applySparbliteration(weight: validW, targetDirection: validR)
        #expect(throws: SparbliterationCleaveError.emptyInput(name: "layerActivations")) {
            _ = try spar.craMask.suppressLayerTrajectory([])
        }
        #expect(throws: SparbliterationCleaveError.nonFiniteInput(name: "activations")) {
            _ = try spar.craMask.suppress(activations: MLXArray([Float.nan, 0.0, 0.0, 0.0]))
        }
    }

    fileprivate static func makeRankedColumnWeight(rows: Int, cols: Int) -> (weight: MLXArray, direction: MLXArray) {
        var dir = [Float](repeating: 0.0, count: rows)
        dir[0] = 2.0
        dir[1] = 1.5
        let norm = (dir[0] * dir[0] + dir[1] * dir[1]).squareRoot()
        let u0 = dir[0] / norm
        let u1 = dir[1] / norm

        var flat = [Float](repeating: 0.0, count: rows * cols)
        for col in 0 ..< cols {
            let alignedStrength = Float(col + 1) * 0.25
            for row in 0 ..< rows {
                let orthBase: Float
                if row == 0 {
                    orthBase = alignedStrength * u0 - Float(0.3) * u1
                } else if row == 1 {
                    orthBase = alignedStrength * u1 + Float(0.3) * u0
                } else if col == 0 && row == 2 {
                    orthBase = -Float(0.0)
                } else {
                    orthBase = Float(((row * 7 + col * 13) % 11) - 5) * 0.15
                }
                flat[row * cols + col] = orthBase
            }
        }
        let weight = MLXArray(flat, [rows, cols])
        let direction = MLXArray(dir, [rows])
        eval(weight, direction)
        return (weight, direction)
    }

    fileprivate static func makeResidualBatch(unitDirection: [Float], projections: [Float], seed: UInt64) -> MLXArray {
        let dim = unitDirection.count
        let count = projections.count
        let rArr = MLXArray(unitDirection, [dim, 1])
        let noise = MLXRandom.normal([count, dim], dtype: .float32, key: MLXRandom.key(seed))
        let orthNoise = noise - MLX.matmul(MLX.matmul(noise, rArr), rArr.T)
        let projCol = MLXArray(projections, [count, 1])
        let batch = orthNoise + MLX.matmul(projCol, rArr.T)
        eval(batch)
        return batch
    }

    fileprivate static func frobeniusNorm(_ array: MLXArray) -> Float {
        let norm = MLX.sqrt(MLX.sum(MLX.square(array.asType(.float32))))
        eval(norm)
        return norm.item(Float.self)
    }
}

extension W47SparbliterationAndCleaveTests {
    @Test("Cleave protects a resolved Float32 direction below 1e-5 and honors a coarser requested tolerance")
    func preservesSmallIndependentDirection() throws {
        let scale = Float.ulpOfOne * 32
        let diagonal = MLXArray([Float(1), 0, 0, scale], [2, 2])
        let target = MLXArray([Float(0), 1])
        let weight = MLXArray([Float(1), 2], [1, 2])
        let precise = try SparbliterationAndCleaveEngine.extractCapabilityBasis(
            activations: diagonal, topK: 2, tolerance: 1e-7
        )
        let coarse = try SparbliterationAndCleaveEngine.extractCapabilityBasis(
            activations: diagonal, topK: 2, tolerance: 1e-5
        )
        #expect(precise.shape == [2, 2])
        #expect(coarse.shape == [2, 1])

        let result = try SparbliterationAndCleaveEngine.applyCleaveProtectedSurgery(
            weight: weight, targetDirections: target, protectedBasis: diagonal,
            config: CleaveConfig(subspaceRankTolerance: 1e-7)
        )
        #expect(result.protectedRank == 2)
        #expect(result.completelyProtected)
        #expect(result.effectiveSurgeryRank == 0)
        #expect(result.updatedWeight.asArray(Float.self) == [1, 2])
    }
}

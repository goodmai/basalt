import BasaltCore
import Foundation
import Testing

@Suite("CalePullbackGramCore enforces overflow-safe Gram accumulation, alpha weighting, floor-guaranteed ranking, energy retention, and fail-closed validation (#1818)")
struct W44CalePullbackGramTests {
    static func referenceGramMatrix(samples: [[Double]], weights: [Double]) -> [[Double]] {
        let dim = samples.first?.count ?? 0
        var gram = Array(repeating: Array(repeating: 0.0, count: dim), count: dim)
        for (sample, weight) in zip(samples, weights) {
            for i in 0 ..< dim {
                for j in 0 ..< dim {
                    gram[i][j] += weight * sample[i] * sample[j]
                }
            }
        }
        return gram
    }

    static func quadraticForm(matrix: [[Double]], vector: [Double]) -> Double {
        var total = 0.0
        for i in vector.indices {
            for j in vector.indices {
                total += vector[i] * matrix[i][j] * vector[j]
            }
        }
        return total
    }

    @Test("Diagonal accumulator is bit-for-bit identical between sequential and batch streaming and additive under chunked merge")
    func diagonalStreamingAdditivityInvariance() throws {
        let samples: [[Double]] = [
            [1.5, -2.0, 0.0, 0.5],
            [-0.25, 3.0, 4.0, -1.0],
            [0.0, 0.0, 0.0, 0.0],
            [2.25, 1.0, -1.5, 2.0],
            [-3.5, 0.5, 2.5, -0.75],
        ]
        let weights: [Double] = [1.0, 0.5, 2.0, 1.25, 0.0]

        var sequential = try CaleGramAccumulator(dimension: 4, mode: .diagonal)
        for (sample, weight) in zip(samples, weights) {
            try sequential.accumulate(sample, weight: weight)
        }
        var batched = try CaleGramAccumulator(dimension: 4, mode: .diagonal)
        try batched.accumulateBatch(samples, weights: weights)

        #expect(sequential == batched)
        #expect(sequential.sampleCount == 5 && abs(sequential.totalWeight - 4.75) <= 1e-15)
        #expect(!sequential.isEmpty && sequential.scaleExponent == 0)

        var left = try CaleGramAccumulator(dimension: 4, mode: .diagonal)
        try left.accumulateBatch(Array(samples[0 ..< 2]), weights: Array(weights[0 ..< 2]))
        var middle = try CaleGramAccumulator(dimension: 4, mode: .diagonal)
        try middle.accumulate(samples[2], weight: weights[2])
        var right = try CaleGramAccumulator(dimension: 4, mode: .diagonal)
        try right.accumulateBatch(Array(samples[3 ..< 5]), weights: Array(weights[3 ..< 5]))
        let empty = try CaleGramAccumulator(dimension: 4, mode: .diagonal)
        try left.merge(empty)
        try left.merge(middle)
        try left.merge(right)

        var fromEmpty = try CaleGramAccumulator(dimension: 4, mode: .diagonal)
        try fromEmpty.merge(left)
        #expect(fromEmpty == left)

        let expected = Self.referenceGramMatrix(samples: samples, weights: weights)
        let diagSeq = try sequential.diagonal()
        let diagMerged = try left.diagonal()
        for idx in 0 ..< 4 {
            #expect(abs(diagSeq[idx] - expected[idx][idx]) <= 1e-12)
            #expect(abs(diagMerged[idx] - diagSeq[idx]) <= 1e-12)
        }
        let expectedTrace = (0 ..< 4).reduce(0.0) { $0 + expected[$1][$1] }
        #expect(abs(try sequential.trace() - expectedTrace) <= 1e-12)
        #expect(abs(try left.trace() - expectedTrace) <= 1e-12)
    }

    @Test("Full Gram accumulator matches exact outer-product sum, symmetry, diagonal parity, PSD form, and chunked merge")
    func fullGramStreamingAndAlgebraicInvariants() throws {
        let samples: [[Double]] = [
            [1.0, -2.0, 0.5, 3.0],
            [-1.5, 0.0, 2.0, -0.5],
            [0.25, 1.25, -1.75, 0.75],
            [2.0, -1.0, 0.0, 1.5],
        ]
        let weights: [Double] = [1.0, 2.0, 0.5, 1.5]

        var sequential = try CaleGramAccumulator(dimension: 4, mode: .full)
        for (sample, weight) in zip(samples, weights) {
            try sequential.accumulate(sample, weight: weight)
        }
        var batched = try CaleGramAccumulator(dimension: 4, mode: .full)
        try batched.accumulateBatch(samples, weights: weights)
        #expect(sequential == batched)

        var firstHalf = try CaleGramAccumulator(dimension: 4, mode: .full)
        try firstHalf.accumulateBatch(Array(samples[0 ..< 2]), weights: Array(weights[0 ..< 2]))
        var secondHalf = try CaleGramAccumulator(dimension: 4, mode: .full)
        try secondHalf.accumulateBatch(Array(samples[2 ..< 4]), weights: Array(weights[2 ..< 4]))
        try firstHalf.merge(secondHalf)

        let expected = Self.referenceGramMatrix(samples: samples, weights: weights)
        let fullSeq = try sequential.fullMatrix()
        let fullMerged = try firstHalf.fullMatrix()
        let diagSeq = try sequential.diagonal()

        for i in 0 ..< 4 {
            #expect(fullSeq[i][i] == diagSeq[i])
            for j in 0 ..< 4 {
                #expect(fullSeq[i][j] == fullSeq[j][i])
                #expect(abs(fullSeq[i][j] - expected[i][j]) <= 1e-12)
                #expect(abs(fullMerged[i][j] - expected[i][j]) <= 1e-12)
            }
        }
        for probe in [[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [-0.5, 2.0, -1.5, 0.25]] {
            #expect(Self.quadraticForm(matrix: fullSeq, vector: probe) >= -1e-12)
        }
    }

    @Test("Float activation overloads accumulate in Double precision identically to Double inputs")
    func floatOverloadsMatchDoubleAccumulation() throws {
        let floatSamples: [[Float]] = [[0.5, -1.25, 2.0], [-0.75, 0.25, 1.5]]
        let doubleSamples = floatSamples.map { $0.map(Double.init) }
        let weights = [1.0, 2.5]

        var fromFloatSeq = try CaleGramAccumulator(dimension: 3, mode: .full)
        for (sample, weight) in zip(floatSamples, weights) {
            try fromFloatSeq.accumulate(sample, weight: weight)
        }
        var fromFloatBatch = try CaleGramAccumulator(dimension: 3, mode: .full)
        try fromFloatBatch.accumulateBatch(floatSamples, weights: weights)
        var fromDouble = try CaleGramAccumulator(dimension: 3, mode: .full)
        try fromDouble.accumulateBatch(doubleSamples, weights: weights)

        #expect(fromFloatSeq == fromDouble && fromFloatBatch == fromDouble)
    }
}

extension W44CalePullbackGramTests {
    @Test("Overflow-safe exponent scaling prevents NaN and Inf on huge activations while failing closed on unscaled readout")
    func overflowSafeScalingForHugeActivations() throws {
        var acc = try CaleGramAccumulator(dimension: 3, mode: .full)
        try acc.accumulate([1e200, 2e200, 0.0])
        try acc.accumulate([1e200, 0.0, 0.0])

        #expect(acc.scaleExponent > 0 && acc.scaledDiagonalValues.allSatisfy(\.isFinite))
        let normalized = acc.normalizedDiagonal()
        #expect(abs(normalized[0] - (1.0 / 3.0)) <= 1e-12)
        #expect(abs(normalized[1] - (2.0 / 3.0)) <= 1e-12)
        #expect(normalized[2] == 0.0)

        #expect(throws: CalePullbackGramError.numericalOverflow(label: "diagonal")) { _ = try acc.diagonal() }
        #expect(throws: CalePullbackGramError.numericalOverflow(label: "fullMatrix")) { _ = try acc.fullMatrix() }
        #expect(throws: CalePullbackGramError.numericalOverflow(label: "trace")) { _ = try acc.trace() }

        var merged = try CaleGramAccumulator(dimension: 3, mode: .full)
        try merged.accumulate([1e200, 2e200, 0.0])
        var other = try CaleGramAccumulator(dimension: 3, mode: .full)
        try other.accumulate([1e200, 0.0, 0.0])
        try merged.merge(other)
        let mergedNorm = merged.normalizedDiagonal()
        for idx in 0 ..< 3 {
            #expect(abs(mergedNorm[idx] - normalized[idx]) <= 1e-12)
        }
    }

    @Test("Extreme subnormal and greatestFiniteMagnitude inputs preserve exact energy ratios and transition scales cleanly")
    func extremeSmallAndLargeScaleTransitions() throws {
        var tiny = try CaleGramAccumulator(dimension: 2, mode: .diagonal)
        try tiny.accumulate([1e-200, 2e-200])
        #expect(tiny.scaleExponent < 0)
        #expect(abs(tiny.normalizedDiagonal()[0] - 0.2) <= 1e-12)
        #expect(abs(tiny.normalizedDiagonal()[1] - 0.8) <= 1e-12)

        try tiny.accumulate([3.0, 4.0])
        #expect(tiny.scaleExponent == 0)
        let diag = try tiny.diagonal()
        #expect(abs(diag[0] - 9.0) <= 1e-12 && abs(diag[1] - 16.0) <= 1e-12)

        var subnormal = try CaleGramAccumulator(dimension: 2, mode: .diagonal)
        let unit = Double.leastNonzeroMagnitude
        try subnormal.accumulate([unit, 2.0 * unit], weight: unit)
        #expect(abs(subnormal.normalizedDiagonal()[0] - 0.2) <= 1e-12)
        #expect(abs(subnormal.normalizedDiagonal()[1] - 0.8) <= 1e-12)

        var maxAcc = try CaleGramAccumulator(dimension: 2, mode: .diagonal)
        let maxVal = Double.greatestFiniteMagnitude
        try maxAcc.accumulate([maxVal, 0.5 * maxVal], weight: maxVal)
        #expect(maxAcc.scaledDiagonalValues.allSatisfy { $0.isFinite })
        #expect(abs(maxAcc.normalizedDiagonal()[0] - 0.8) <= 1e-12)
        #expect(abs(maxAcc.normalizedDiagonal()[1] - 0.2) <= 1e-12)
    }

    @Test("Combine computes H_vault + alpha * H_rec accurately for alpha = 0 versus alpha > 0 and updates channel ranking")
    func combineAlphaZeroVsPositiveRecoveryWeighting() throws {
        var vaultAcc = try CaleGramAccumulator(dimension: 4, mode: .diagonal)
        try vaultAcc.accumulate([4.0, 3.0, 0.5, 0.0])
        var recAcc = try CaleGramAccumulator(dimension: 4, mode: .diagonal)
        try recAcc.accumulate([0.0, 0.5, 5.0, 6.0])

        let scoresAlpha0 = try CalePullbackGramCore.combine(vault: vaultAcc, recovery: recAcc, alpha: 0.0)
        let scoresAlpha1 = try CalePullbackGramCore.combine(vault: vaultAcc, recovery: recAcc, alpha: 1.0)
        let scoresAlphaHalf = try CalePullbackGramCore.combine(
            vaultEnergy: [16.0, 9.0, 0.25, 0.0],
            recoveryEnergy: [0.0, 0.25, 25.0, 36.0],
            alpha: 0.5
        )
        #expect(scoresAlpha0 == [16.0, 9.0, 0.25, 0.0])
        #expect(scoresAlpha1 == [16.0, 9.25, 25.25, 36.0])
        #expect(scoresAlphaHalf == [16.0, 9.125, 12.75, 18.0])

        #expect(try CalePullbackGramCore.rankChannels(scores: scoresAlpha0, floor: 2, maxKeep: 2) == [0, 1])
        #expect(try CalePullbackGramCore.rankChannels(scores: scoresAlpha1, floor: 2, maxKeep: 2) == [3, 2])

        let canonicalZero = try CalePullbackGramCore.combine(
            vaultEnergy: [-0.0, 1.0],
            recoveryEnergy: [-0.0, -0.0],
            alpha: 0.0
        )
        #expect(canonicalZero == [0.0, 1.0] && canonicalZero[0].sign == .plus)
        #expect(try CalePullbackGramCore.combine(vaultEnergy: [], recoveryEnergy: [], alpha: 1.0).isEmpty)
    }
}

extension W44CalePullbackGramTests {
    @Test(
        "rankChannels guarantees at least floor surviving SwiGLU channels even when maxKeep is below floor",
        arguments: [2, 3, 4]
    )
    func rankChannelsEnforcesFloorGuarantee(floor: Int) throws {
        let scores = [0.5, 4.0, 1.0, 9.0, 2.0, 0.1]
        let expectedOrder = [3, 1, 4, 2, 0, 5]

        let fromZero = try CalePullbackGramCore.rankChannels(scores: scores, floor: floor, maxKeep: 0)
        let fromOne = try CalePullbackGramCore.rankChannels(scores: scores, floor: floor, maxKeep: 1)
        let keepFive = try CalePullbackGramCore.rankChannels(scores: scores, floor: floor, maxKeep: 5)
        let keepDefault = try CalePullbackGramCore.rankChannels(scores: scores, floor: floor)
        let keepOver = try CalePullbackGramCore.rankChannels(scores: scores, floor: floor, maxKeep: 32)

        #expect(fromZero == Array(expectedOrder.prefix(floor)))
        #expect(fromOne == Array(expectedOrder.prefix(floor)))
        #expect(keepFive == Array(expectedOrder.prefix(5)))
        #expect(keepDefault == expectedOrder)
        #expect(keepOver == expectedOrder)
    }

    @Test("rankChannels clamps floor cleanly on narrow experts and breaks all ties deterministically by lowest index")
    func rankChannelsTieBreakingAndNarrowExpert() throws {
        let tiedScores = [1.0, 5.0, 5.0, 2.0, 2.0, 0.0, 5.0, 0.0]
        #expect(try CalePullbackGramCore.rankChannels(scores: tiedScores, floor: 2) == [1, 2, 6, 3, 4, 0, 5, 7])
        #expect(try CalePullbackGramCore.rankChannels(scores: tiedScores, floor: 2, maxKeep: 4) == [1, 2, 6, 3])
        #expect(try CalePullbackGramCore.rankChannels(scores: [3.5, 3.5, 3.5, 3.5], floor: 2, maxKeep: 3) == [0, 1, 2])
        #expect(try CalePullbackGramCore.rankChannels(scores: [0.0, 0.0, 0.0, 0.0], floor: 3, maxKeep: 1) == [0, 1, 2])
        #expect(try CalePullbackGramCore.rankChannels(scores: [2.0, 7.0], floor: 4, maxKeep: 1) == [1, 0])
        #expect(try CalePullbackGramCore.rankChannels(scores: [2.0, 7.0], floor: 0, maxKeep: 0).isEmpty)
        #expect(CalePullbackGramCore.recommendedChannelFloorRange == 2 ... 4)
    }

    @Test("computeEnergyRetention returns exact Frobenius fraction, handles all-zero experts without NaN, and resists overflow")
    func energyRetentionExactnessZeroExpertsAndOverflowSafety() throws {
        let scores = [1.0, 3.0, 6.0]
        #expect(try CalePullbackGramCore.computeEnergyRetention(scores: scores, selectedIndices: []) == 0.0)
        #expect(abs(try CalePullbackGramCore.computeEnergyRetention(scores: scores, selectedIndices: [2]) - 0.6) <= 1e-15)
        #expect(abs(try CalePullbackGramCore.computeEnergyRetention(scores: scores, selectedIndices: [2, 0]) - 0.7) <= 1e-15)
        #expect(abs(try CalePullbackGramCore.computeEnergyRetention(scores: scores, selectedIndices: [0, 2]) - 0.7) <= 1e-15)
        #expect(try CalePullbackGramCore.computeEnergyRetention(scores: scores, selectedIndices: [0, 1, 2]) == 1.0)

        let zeroExpert = [0.0, 0.0, 0.0, 0.0]
        #expect(try CalePullbackGramCore.computeEnergyRetention(scores: zeroExpert, selectedIndices: [0, 1]) == 1.0)
        #expect(try CalePullbackGramCore.computeEnergyRetention(scores: zeroExpert, selectedIndices: []) == 0.0)
        #expect(try CalePullbackGramCore.computeEnergyRetention(scores: [], selectedIndices: []) == 0.0)

        let sparseActive = [0.0, 5.0, 0.0, 0.0]
        #expect(try CalePullbackGramCore.computeEnergyRetention(scores: sparseActive, selectedIndices: [0, 2]) == 0.0)
        #expect(try CalePullbackGramCore.computeEnergyRetention(scores: sparseActive, selectedIndices: [1]) == 1.0)

        let hugeRetention = try CalePullbackGramCore.computeEnergyRetention(
            scores: [1e308, 1e308, 1e308, 1e308],
            selectedIndices: [0, 2]
        )
        #expect(abs(hugeRetention - 0.5) <= 1e-15)

        let subnormalRetention = try CalePullbackGramCore.computeEnergyRetention(
            scores: [1e-320, 3e-320],
            selectedIndices: [1]
        )
        #expect(abs(subnormalRetention - 0.75) <= 1e-12)
    }

    @Test("End-to-end pullback pipeline yields monotonically non-decreasing energy retention as kept channels grow")
    func endToEndPipelineMonotonicRetention() throws {
        var vault = try CaleGramAccumulator(dimension: 6, mode: .diagonal)
        try vault.accumulateBatch([[3.0, 0.5, 1.0, 0.0, 2.0, 0.25], [2.0, 1.0, 0.5, 0.25, 1.5, 0.0]])
        var recovery = try CaleGramAccumulator(dimension: 6, mode: .diagonal)
        try recovery.accumulate([0.0, 2.5, 0.0, 3.0, 0.5, 0.1])

        let combined = try CalePullbackGramCore.combine(vault: vault, recovery: recovery, alpha: 0.75)
        var previousRetention = 0.0
        for keep in 2 ... 6 {
            let selected = try CalePullbackGramCore.rankChannels(scores: combined, floor: 2, maxKeep: keep)
            let retention = try CalePullbackGramCore.computeEnergyRetention(scores: combined, selectedIndices: selected)
            #expect(selected.count == keep && retention >= previousRetention && retention <= 1.0)
            previousRetention = retention
        }
        #expect(previousRetention == 1.0)
    }
}

extension W44CalePullbackGramTests {
    @Test("Accumulator fails closed on bad dimensions, non-finite inputs, negative weights, mode mismatch, and mid-batch errors")
    func accumulatorFailClosedAndAtomicBatchRejection() throws {
        #expect(throws: CalePullbackGramError.invalidDimension(0)) { _ = try CaleGramAccumulator(dimension: 0) }
        #expect(throws: CalePullbackGramError.invalidDimension(-3)) { _ = try CaleGramAccumulator(dimension: -3, mode: .full) }
        #expect(throws: CalePullbackGramError.invalidDimension(CaleGramAccumulator.maxFullDimension + 1)) {
            _ = try CaleGramAccumulator(dimension: CaleGramAccumulator.maxFullDimension + 1, mode: .full)
        }

        var acc = try CaleGramAccumulator(dimension: 3, mode: .diagonal)
        try acc.accumulate([1.0, 2.0, 3.0], weight: 1.0)
        let snapshot = acc
        let badFloat: [Float] = [1.0, .nan, 3.0]
        let floatBatch: [[Float]] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        let wrongDim = try CaleGramAccumulator(dimension: 4, mode: .diagonal)
        let wrongMode = try CaleGramAccumulator(dimension: 3, mode: .full)

        #expect(throws: CalePullbackGramError.dimensionMismatch(expected: 3, actual: 2)) { try acc.accumulate([1.0, 2.0]) }
        #expect(throws: CalePullbackGramError.nonFiniteValue(label: "activation", index: 1)) { try acc.accumulate([1.0, .nan, 3.0]) }
        #expect(throws: CalePullbackGramError.nonFiniteValue(label: "activation", index: 2)) { try acc.accumulate([1.0, 2.0, .infinity]) }
        #expect(throws: CalePullbackGramError.nonFiniteValue(label: "activation", index: 0)) { try acc.accumulate([-.infinity, 2.0, 3.0]) }
        #expect(throws: CalePullbackGramError.nonFiniteValue(label: "activation", index: 1)) { try acc.accumulate(badFloat) }
        #expect(throws: CalePullbackGramError.nonFiniteValue(label: "weight", index: 0)) { try acc.accumulate([1.0, 2.0, 3.0], weight: .nan) }
        #expect(throws: CalePullbackGramError.negativeValue(label: "weight", index: 0, value: -0.5)) { try acc.accumulate([1.0, 2.0, 3.0], weight: -0.5) }
        #expect(throws: CalePullbackGramError.nonFiniteValue(label: "activation", index: 2)) {
            try acc.accumulateBatch([[4.0, 5.0, 6.0], [1.0, 2.0, .infinity]])
        }
        #expect(throws: CalePullbackGramError.dimensionMismatch(expected: 2, actual: 1)) {
            try acc.accumulateBatch([[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]], weights: [1.0])
        }
        #expect(throws: CalePullbackGramError.dimensionMismatch(expected: 2, actual: 1)) {
            try acc.accumulateBatch(floatBatch, weights: [1.0])
        }
        #expect(throws: CalePullbackGramError.modeMismatch(expected: .full, actual: .diagonal)) { _ = try acc.fullMatrix() }
        #expect(throws: CalePullbackGramError.dimensionMismatch(expected: 3, actual: 4)) { try acc.merge(wrongDim) }
        #expect(throws: CalePullbackGramError.modeMismatch(expected: .diagonal, actual: .full)) { try acc.merge(wrongMode) }
        #expect(acc == snapshot)
    }

    @Test("Combine fails closed on non-finite or negative alpha/energies, shape mismatch, and overflow even when alpha is zero")
    func combineFailClosedValidation() throws {
        let vault2 = try CaleGramAccumulator(dimension: 2)
        let rec3 = try CaleGramAccumulator(dimension: 3)

        #expect(throws: CalePullbackGramError.nonFiniteValue(label: "alpha", index: 0)) {
            _ = try CalePullbackGramCore.combine(vaultEnergy: [1.0], recoveryEnergy: [1.0], alpha: .nan)
        }
        #expect(throws: CalePullbackGramError.nonFiniteValue(label: "alpha", index: 0)) {
            _ = try CalePullbackGramCore.combine(vaultEnergy: [1.0], recoveryEnergy: [1.0], alpha: .infinity)
        }
        #expect(throws: CalePullbackGramError.negativeValue(label: "alpha", index: 0, value: -0.1)) {
            _ = try CalePullbackGramCore.combine(vaultEnergy: [1.0], recoveryEnergy: [1.0], alpha: -0.1)
        }
        #expect(throws: CalePullbackGramError.dimensionMismatch(expected: 2, actual: 3)) {
            _ = try CalePullbackGramCore.combine(vaultEnergy: [1.0, 2.0], recoveryEnergy: [1.0, 2.0, 3.0], alpha: 1.0)
        }
        #expect(throws: CalePullbackGramError.nonFiniteValue(label: "recoveryEnergy", index: 1)) {
            _ = try CalePullbackGramCore.combine(vaultEnergy: [1.0, 2.0], recoveryEnergy: [0.0, .infinity], alpha: 0.0)
        }
        #expect(throws: CalePullbackGramError.negativeValue(label: "recoveryEnergy", index: 0, value: -1.0)) {
            _ = try CalePullbackGramCore.combine(vaultEnergy: [1.0], recoveryEnergy: [-1.0], alpha: 0.0)
        }
        #expect(throws: CalePullbackGramError.negativeValue(label: "vaultEnergy", index: 0, value: -2.0)) {
            _ = try CalePullbackGramCore.combine(vaultEnergy: [-2.0], recoveryEnergy: [1.0], alpha: 1.0)
        }
        #expect(throws: CalePullbackGramError.numericalOverflow(label: "combine")) {
            _ = try CalePullbackGramCore.combine(vaultEnergy: [1e308], recoveryEnergy: [1e308], alpha: 1.0)
        }
        #expect(throws: CalePullbackGramError.dimensionMismatch(expected: 2, actual: 3)) {
            _ = try CalePullbackGramCore.combine(vault: vault2, recovery: rec3, alpha: 1.0)
        }
    }

    @Test("rankChannels and computeEnergyRetention fail closed on invalid bounds, non-finite/negative scores, OOB, and duplicates")
    func rankAndRetentionFailClosedValidation() throws {
        #expect(throws: CalePullbackGramError.invalidDimension(0)) {
            _ = try CalePullbackGramCore.rankChannels(scores: [], floor: 2, maxKeep: 2)
        }
        #expect(throws: CalePullbackGramError.invalidRankingBounds(floor: -1, maxKeep: 2)) {
            _ = try CalePullbackGramCore.rankChannels(scores: [1.0, 2.0], floor: -1, maxKeep: 2)
        }
        #expect(throws: CalePullbackGramError.invalidRankingBounds(floor: 2, maxKeep: -1)) {
            _ = try CalePullbackGramCore.rankChannels(scores: [1.0, 2.0], floor: 2, maxKeep: -1)
        }
        #expect(throws: CalePullbackGramError.nonFiniteValue(label: "scores", index: 1)) {
            _ = try CalePullbackGramCore.rankChannels(scores: [1.0, .nan, 2.0], floor: 2)
        }
        #expect(throws: CalePullbackGramError.negativeValue(label: "scores", index: 0, value: -0.01)) {
            _ = try CalePullbackGramCore.rankChannels(scores: [-0.01, 2.0], floor: 2)
        }
        #expect(throws: CalePullbackGramError.nonFiniteValue(label: "scores", index: 0)) {
            _ = try CalePullbackGramCore.computeEnergyRetention(scores: [.infinity, 1.0], selectedIndices: [0])
        }
        #expect(throws: CalePullbackGramError.negativeValue(label: "scores", index: 1, value: -1.0)) {
            _ = try CalePullbackGramCore.computeEnergyRetention(scores: [1.0, -1.0], selectedIndices: [0])
        }
        #expect(throws: CalePullbackGramError.indexOutOfBounds(index: -1, channelCount: 2)) {
            _ = try CalePullbackGramCore.computeEnergyRetention(scores: [1.0, 2.0], selectedIndices: [-1])
        }
        #expect(throws: CalePullbackGramError.indexOutOfBounds(index: 2, channelCount: 2)) {
            _ = try CalePullbackGramCore.computeEnergyRetention(scores: [1.0, 2.0], selectedIndices: [2])
        }
        #expect(throws: CalePullbackGramError.duplicateIndex(1)) {
            _ = try CalePullbackGramCore.computeEnergyRetention(scores: [1.0, 2.0, 3.0], selectedIndices: [1, 1])
        }
        let errors: [CalePullbackGramError] = [
            .invalidDimension(0), .dimensionMismatch(expected: 2, actual: 3),
            .modeMismatch(expected: .full, actual: .diagonal), .nonFiniteValue(label: "scores", index: 0),
            .negativeValue(label: "alpha", index: 0, value: -1.0), .invalidRankingBounds(floor: -1, maxKeep: nil),
            .indexOutOfBounds(index: 4, channelCount: 2), .duplicateIndex(1), .numericalOverflow(label: "combine"),
        ]
        for error in errors {
            let description = try #require(error.errorDescription)
            #expect(!description.isEmpty)
        }
    }
}

extension W44CalePullbackGramTests {
    @Test("Diagonal storage cannot exceed the full Gram storage ceiling", arguments: [
        CaleGramAccumulator.maxDiagonalDimension + 1, Int.max,
    ])
    func excessiveDiagonalDimension(_ dimension: Int) {
        #expect(throws: CalePullbackGramError.invalidDimension(dimension)) {
            _ = try CaleGramAccumulator(dimension: dimension, mode: .diagonal)
        }
    }
}

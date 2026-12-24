import Foundation

public enum AdapterNumericsError: Error, Sendable, Equatable, LocalizedError {
    case invalidNormOrder
    case invalidDamping
    case dimensionMismatch
    case nonFiniteInput
    case nonFiniteGradient
    case asymmetricFisherMatrix
    case singularFisherMatrix
    case illConditionedFisherMatrix
    case nonFiniteSolution

    public var errorDescription: String? {
        switch self {
        case .invalidNormOrder:
            "PAL norm order p must be finite and at least 1.0."
        case .invalidDamping:
            "NG-LoRA damping and solver tolerances must be finite and positive."
        case .dimensionMismatch:
            "Matrix, vector, or index dimensions do not match."
        case .nonFiniteInput:
            "Input values contain NaN or infinity."
        case .nonFiniteGradient:
            "Gradient values contain NaN or infinity; state left unchanged."
        case .asymmetricFisherMatrix:
            "Fisher matrix exceeds the allowed symmetry tolerance."
        case .singularFisherMatrix:
            "Damped Fisher matrix is not strictly positive definite."
        case .illConditionedFisherMatrix:
            "Damped Fisher matrix exceeds the maximum condition number."
        case .nonFiniteSolution:
            "Linear solve produced a non-finite natural gradient."
        }
    }
}

public struct PALOptimizerConfig: Sendable, Equatable {
    public let learningRate: Double
    public let beta1: Double
    public let beta2: Double
    public let epsilon: Double

    public init(
        learningRate: Double = 1e-3,
        beta1: Double = 0.9,
        beta2: Double = 0.999,
        epsilon: Double = 1e-8
    ) {
        self.learningRate = learningRate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
    }

    func validate() throws(AdapterNumericsError) {
        guard learningRate.isFinite, learningRate >= 0,
              beta1.isFinite, beta1 >= 0, beta1 < 1,
              beta2.isFinite, beta2 >= 0, beta2 < 1,
              epsilon.isFinite, epsilon > 0
        else {
            throw .invalidDamping
        }
    }
}

public enum PALRowProfiler: Sendable {
    public static let zeroNormFloor: Double = 1e-12

    public static func rowLpNorm(_ values: [Double], p: Double = 2.0) throws(AdapterNumericsError) -> Double {
        guard p.isFinite, p >= 1.0 else {
            throw .invalidNormOrder
        }
        guard !values.isEmpty else {
            return 0.0
        }
        var maxAbs = 0.0
        for value in values {
            guard value.isFinite else {
                throw .nonFiniteInput
            }
            let mag = abs(value)
            if mag > maxAbs {
                maxAbs = mag
            }
        }
        guard maxAbs > zeroNormFloor else {
            return 0.0
        }
        var scaledSum = 0.0
        for value in values {
            let scaled = abs(value) / maxAbs
            scaledSum += pow(scaled, p)
        }
        let norm = maxAbs * pow(scaledSum, 1.0 / p)
        guard norm.isFinite else {
            throw .nonFiniteInput
        }
        guard norm > zeroNormFloor else {
            return 0.0
        }
        return norm
    }

    public static func scaleInvariantScores(
        rows: [[Double]],
        p: Double = 2.0
    ) throws(AdapterNumericsError) -> [Double] {
        guard p.isFinite, p >= 1.0 else {
            throw .invalidNormOrder
        }
        guard let expectedWidth = rows.first?.count else {
            return []
        }
        var rawNorms: [Double] = []
        rawNorms.reserveCapacity(rows.count)
        var maxNorm = 0.0
        for row in rows {
            guard row.count == expectedWidth else {
                throw .dimensionMismatch
            }
            let norm = try rowLpNorm(row, p: p)
            rawNorms.append(norm)
            if norm > maxNorm {
                maxNorm = norm
            }
        }
        guard maxNorm > zeroNormFloor else {
            return Array(repeating: 0.0, count: rows.count)
        }
        var scores: [Double] = []
        scores.reserveCapacity(rawNorms.count)
        for norm in rawNorms {
            scores.append(norm / maxNorm)
        }
        return scores
    }

    public static func selectActiveRows(
        scores: [Double],
        locked: [Bool],
        budget: Int
    ) throws(AdapterNumericsError) -> [Int] {
        guard scores.count == locked.count else {
            throw .dimensionMismatch
        }
        var eligible: [(index: Int, score: Double)] = []
        eligible.reserveCapacity(scores.count)
        for index in scores.indices {
            let score = scores[index]
            guard score.isFinite else {
                throw .nonFiniteInput
            }
            if !locked[index] {
                eligible.append((index: index, score: score))
            }
        }
        guard budget > 0, !eligible.isEmpty else {
            return []
        }
        return rankedTopIndices(eligible, limit: min(budget, eligible.count))
    }

    private static func rankedTopIndices(_ eligible: [(index: Int, score: Double)], limit: Int) -> [Int] {
        var ordered = eligible
        ordered.sort { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            return lhs.index < rhs.index
        }
        var selected: [Int] = []
        selected.reserveCapacity(limit)
        for offset in 0 ..< limit {
            selected.append(ordered[offset].index)
        }
        selected.sort()
        return selected
    }
}

public struct PALRowMaskState: Sendable, Equatable {
    public enum Phase: Sendable, Equatable {
        case profile
        case adapt
        case locked
    }

    public let rowCount: Int
    public let colCount: Int
    public private(set) var activeMask: [Bool]
    public private(set) var lockedMask: [Bool]
    public private(set) var firstMoment: [[Double]]
    public private(set) var secondMoment: [[Double]]
    public private(set) var stepCount: Int
    public private(set) var phase: Phase

    public var activeCount: Int { countTrue(activeMask) }
    public var lockedCount: Int { countTrue(lockedMask) }
    public var unlockedCount: Int { rowCount - lockedCount }

    public init(rowCount: Int, colCount: Int) throws(AdapterNumericsError) {
        guard rowCount > 0, colCount > 0 else {
            throw .dimensionMismatch
        }
        self.rowCount = rowCount
        self.colCount = colCount
        self.activeMask = Array(repeating: false, count: rowCount)
        self.lockedMask = Array(repeating: false, count: rowCount)
        let zeroRow = Array(repeating: 0.0, count: colCount)
        self.firstMoment = Array(repeating: zeroRow, count: rowCount)
        self.secondMoment = Array(repeating: zeroRow, count: rowCount)
        self.stepCount = 0
        self.phase = .profile
    }

    public mutating func activate(rows: [Int]) throws(AdapterNumericsError) {
        for index in rows {
            guard index >= 0, index < rowCount else {
                throw .dimensionMismatch
            }
        }
        var activatedAny = false
        for index in rows where !lockedMask[index] {
            activeMask[index] = true
            activatedAny = true
        }
        if activatedAny {
            phase = .adapt
        }
    }

    public mutating func applyRowGradient(
        weights: inout [[Double]],
        gradient: [[Double]],
        config: PALOptimizerConfig = PALOptimizerConfig()
    ) throws(AdapterNumericsError) {
        try config.validate()
        try validateMatrixShape(weights)
        try validateMatrixShape(gradient)
        try validateFiniteActiveGradient(gradient)

        let nextStep = stepCount + 1
        let bc1 = 1.0 - pow(config.beta1, Double(nextStep))
        let bc2 = 1.0 - pow(config.beta2, Double(nextStep))
        var staged: [(row: Int, w: [Double], m: [Double], v: [Double])] = []

        for row in 0 ..< rowCount where activeMask[row] && !lockedMask[row] {
            var rW = Array(repeating: 0.0, count: colCount)
            var rM = Array(repeating: 0.0, count: colCount)
            var rV = Array(repeating: 0.0, count: colCount)
            for col in 0 ..< colCount {
                let g = gradient[row][col]
                let m = config.beta1 * firstMoment[row][col] + (1.0 - config.beta1) * g
                let v = config.beta2 * secondMoment[row][col] + (1.0 - config.beta2) * g * g
                let step = config.learningRate * (m / bc1) / ((v / bc2).squareRoot() + config.epsilon)
                let updated = weights[row][col] - step
                guard m.isFinite, v.isFinite, updated.isFinite else {
                    throw .nonFiniteSolution
                }
                rM[col] = m
                rV[col] = v
                rW[col] = updated
            }
            staged.append((row, rW, rM, rV))
        }

        for entry in staged {
            weights[entry.row] = entry.w
            firstMoment[entry.row] = entry.m
            secondMoment[entry.row] = entry.v
        }
        stepCount = nextStep
    }

    public mutating func lockAndRelease() {
        let zeroRow = Array(repeating: 0.0, count: colCount)
        for row in 0 ..< rowCount where activeMask[row] {
            lockedMask[row] = true
            activeMask[row] = false
            firstMoment[row] = zeroRow
            secondMoment[row] = zeroRow
        }
        stepCount = 0
        phase = lockedCount == rowCount ? .locked : .profile
    }

    private func validateMatrixShape(_ matrix: [[Double]]) throws(AdapterNumericsError) {
        guard matrix.count == rowCount else {
            throw .dimensionMismatch
        }
        for row in matrix where row.count != colCount {
            throw .dimensionMismatch
        }
    }

    private func validateFiniteActiveGradient(_ gradient: [[Double]]) throws(AdapterNumericsError) {
        for row in 0 ..< rowCount where activeMask[row] && !lockedMask[row] {
            for value in gradient[row] {
                guard value.isFinite else {
                    throw .nonFiniteGradient
                }
            }
        }
    }

    private func countTrue(_ flags: [Bool]) -> Int {
        var total = 0
        for flag in flags where flag {
            total += 1
        }
        return total
    }
}

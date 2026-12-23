import Foundation

public struct NGLoRASolverConfig: Sendable, Equatable {
    public let damping: Double
    public let maxConditionNumber: Double
    public let asymmetryTolerance: Double

    public init(
        damping: Double = 1e-3,
        maxConditionNumber: Double = 1e12,
        asymmetryTolerance: Double = 1e-4
    ) {
        self.damping = damping
        self.maxConditionNumber = maxConditionNumber
        self.asymmetryTolerance = asymmetryTolerance
    }

    func validate() throws(AdapterNumericsError) {
        guard damping.isFinite, damping > 0,
              maxConditionNumber.isFinite, maxConditionNumber >= 1.0,
              asymmetryTolerance.isFinite, asymmetryTolerance >= 0
        else {
            throw .invalidDamping
        }
    }
}

public struct NGLoRASolveResult: Sendable, Equatable {
    public let naturalGradient: [Double]
    public let conditionEstimate: Double
    public let bypassedZeroFisher: Bool
    public let fisherTrace: Double

    public init(
        naturalGradient: [Double],
        conditionEstimate: Double,
        bypassedZeroFisher: Bool,
        fisherTrace: Double
    ) {
        self.naturalGradient = naturalGradient
        self.conditionEstimate = conditionEstimate
        self.bypassedZeroFisher = bypassedZeroFisher
        self.fisherTrace = fisherTrace
    }
}

public struct NGLoRAPreconditioner: Sendable {
    public let conditionEstimate: Double
    public let bypassedZeroFisher: Bool
    public let fisherTrace: Double
    private let lower: [[Double]]

    fileprivate init(lower: [[Double]], conditionEstimate: Double, bypassedZeroFisher: Bool, fisherTrace: Double) {
        self.lower = lower
        self.conditionEstimate = conditionEstimate
        self.bypassedZeroFisher = bypassedZeroFisher
        self.fisherTrace = fisherTrace
    }

    public func solve(gradient: [Double]) throws(AdapterNumericsError) -> NGLoRASolveResult {
        if bypassedZeroFisher {
            for value in gradient where !value.isFinite { throw .nonFiniteGradient }
            return NGLoRASolveResult(naturalGradient: gradient, conditionEstimate: 1.0, bypassedZeroFisher: true, fisherTrace: fisherTrace)
        }
        guard gradient.count == lower.count else { throw .dimensionMismatch }
        for value in gradient where !value.isFinite { throw .nonFiniteGradient }
        let solution = try NGLoRASolverCore.solveCholesky(lower: lower, rhs: gradient)
        return NGLoRASolveResult(naturalGradient: solution, conditionEstimate: conditionEstimate, bypassedZeroFisher: false, fisherTrace: fisherTrace)
    }
}

public enum NGLoRASolverCore: Sendable {
    public static func preparePreconditioner(
        fisher: [[Double]],
        stepCount: Int,
        config: NGLoRASolverConfig = NGLoRASolverConfig()
    ) throws(AdapterNumericsError) -> NGLoRAPreconditioner {
        try config.validate()
        let n = fisher.count
        guard n > 0, stepCount >= 0 else { throw n > 0 ? .invalidDamping : .dimensionMismatch }
        try validateInputs(fisher: fisher, gradient: [], dim: n)
        let (symmetric, trace, maxAbsG) = try symmetrizeFisher(fisher, dim: n, tolerance: config.asymmetryTolerance)
        if stepCount == 0 || (abs(trace) <= 1e-30 && maxAbsG <= 1e-30) {
            return NGLoRAPreconditioner(lower: Array(repeating: [], count: n), conditionEstimate: 1.0, bypassedZeroFisher: true, fisherTrace: trace)
        }
        var damped = symmetric
        var maxDiag = 0.0
        for i in 0 ..< n {
            damped[i][i] += config.damping
            if damped[i][i] > maxDiag { maxDiag = damped[i][i] }
        }
        guard maxDiag.isFinite, maxDiag > 0 else { throw .singularFisherMatrix }
        let pivotFloor = max(Double.leastNormalMagnitude, 1e-12 * maxDiag)
        let (lower, condEst) = try choleskyFactor(matrix: damped, pivotFloor: pivotFloor, maxConditionNumber: config.maxConditionNumber)
        return NGLoRAPreconditioner(lower: lower, conditionEstimate: condEst, bypassedZeroFisher: false, fisherTrace: trace)
    }

    public static func solveNaturalGradient(
        fisher: [[Double]],
        gradient: [Double],
        stepCount: Int,
        config: NGLoRASolverConfig = NGLoRASolverConfig()
    ) throws(AdapterNumericsError) -> NGLoRASolveResult {
        guard !gradient.isEmpty, fisher.count == gradient.count else { throw .dimensionMismatch }
        let preconditioner = try preparePreconditioner(fisher: fisher, stepCount: stepCount, config: config)
        return try preconditioner.solve(gradient: gradient)
    }

    public static func updateFisherEMA(
        previous: [[Double]],
        gradient: [Double],
        decay: Double
    ) throws(AdapterNumericsError) -> [[Double]] {
        let n = gradient.count
        guard decay.isFinite, decay >= 0, decay < 1 else {
            throw .invalidDamping
        }
        guard n > 0, previous.count == n else {
            throw .dimensionMismatch
        }
        try validateInputs(fisher: previous, gradient: gradient, dim: n)
        let weight = 1.0 - decay
        var updated = previous
        for i in 0 ..< n {
            for j in 0 ..< n {
                let value = decay * previous[i][j] + (weight * gradient[i]) * gradient[j]
                guard value.isFinite else {
                    throw .nonFiniteSolution
                }
                updated[i][j] = value
            }
        }
        return updated
    }
}

extension NGLoRASolverCore {
    private static func validateInputs(
        fisher: [[Double]],
        gradient: [Double],
        dim: Int
    ) throws(AdapterNumericsError) {
        for value in gradient {
            guard value.isFinite else {
                throw .nonFiniteGradient
            }
        }
        for row in fisher {
            guard row.count == dim else {
                throw .dimensionMismatch
            }
            for value in row {
                guard value.isFinite else {
                    throw .nonFiniteInput
                }
            }
        }
    }

    private static func symmetrizeFisher(
        _ fisher: [[Double]],
        dim: Int,
        tolerance: Double
    ) throws(AdapterNumericsError) -> ([[Double]], Double, Double) {
        var maxAbs = 0.0
        var maxAsymmetry = 0.0
        for i in 0 ..< dim {
            for j in 0 ..< dim {
                let entryAbs = abs(fisher[i][j])
                if entryAbs > maxAbs {
                    maxAbs = entryAbs
                }
                if j > i {
                    let asym = abs(fisher[i][j] - fisher[j][i])
                    if asym > maxAsymmetry {
                        maxAsymmetry = asym
                    }
                }
            }
        }
        guard maxAsymmetry <= tolerance * max(1.0, maxAbs) else {
            throw .asymmetricFisherMatrix
        }
        var symmetric = Array(repeating: Array(repeating: 0.0, count: dim), count: dim)
        var trace = 0.0
        for i in 0 ..< dim {
            for j in 0 ..< dim {
                symmetric[i][j] = 0.5 * fisher[i][j] + 0.5 * fisher[j][i]
            }
            trace += symmetric[i][i]
        }
        return (symmetric, trace, maxAbs)
    }

    private static func choleskyFactor(
        matrix: [[Double]],
        pivotFloor: Double,
        maxConditionNumber: Double
    ) throws(AdapterNumericsError) -> ([[Double]], Double) {
        let n = matrix.count
        var lower = Array(repeating: Array(repeating: 0.0, count: n), count: n)
        var minDiag = Double.greatestFiniteMagnitude
        var maxDiag = 0.0
        for i in 0 ..< n {
            for j in 0 ... i {
                var sum = matrix[i][j]
                for k in 0 ..< j {
                    sum -= lower[i][k] * lower[j][k]
                }
                if i == j {
                    guard sum.isFinite, sum > pivotFloor else {
                        throw .singularFisherMatrix
                    }
                    let diag = sum.squareRoot()
                    lower[i][i] = diag
                    if diag < minDiag { minDiag = diag }
                    if diag > maxDiag { maxDiag = diag }
                } else {
                    let offDiag = sum / lower[j][j]
                    guard offDiag.isFinite else {
                        throw .singularFisherMatrix
                    }
                    lower[i][j] = offDiag
                }
            }
        }
        let ratio = maxDiag / minDiag
        let condEst = ratio * ratio
        guard condEst.isFinite, condEst <= maxConditionNumber else {
            throw .illConditionedFisherMatrix
        }
        return (lower, condEst)
    }

    fileprivate static func solveCholesky(
        lower: [[Double]],
        rhs: [Double]
    ) throws(AdapterNumericsError) -> [Double] {
        let n = rhs.count
        var y = Array(repeating: 0.0, count: n)
        for i in 0 ..< n {
            var sum = rhs[i]
            for k in 0 ..< i {
                sum -= lower[i][k] * y[k]
            }
            let val = sum / lower[i][i]
            guard val.isFinite else {
                throw .nonFiniteSolution
            }
            y[i] = val
        }
        var x = Array(repeating: 0.0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var sum = y[i]
            for k in (i + 1) ..< n {
                sum -= lower[k][i] * x[k]
            }
            let val = sum / lower[i][i]
            guard val.isFinite else {
                throw .nonFiniteSolution
            }
            x[i] = val
        }
        return x
    }
}

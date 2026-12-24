import Foundation

public struct SPLoRAConfig: Sendable, Equatable {
    public let stableRank: Int
    public let plasticRank: Int
    public let minNormFloor: Double
    public let solver: NGLoRASolverConfig

    public init(
        stableRank: Int,
        plasticRank: Int,
        minNormFloor: Double = 1e-12,
        solver: NGLoRASolverConfig = NGLoRASolverConfig()
    ) {
        self.stableRank = stableRank
        self.plasticRank = plasticRank
        self.minNormFloor = minNormFloor
        self.solver = solver
    }

    public func validate() throws(AdapterNumericsError) {
        guard stableRank >= 0, plasticRank >= 0 else {
            throw .dimensionMismatch
        }
        guard minNormFloor.isFinite, minNormFloor > 0.0 else {
            throw .invalidDamping
        }
        try solver.validate()
    }
}

public struct SPLoRASubspaceSplit: Sendable, Equatable {
    public let stableBasis: [[Double]]
    public let plasticBasis: [[Double]]
    public let ambientDim: Int
    public let maxSubspaceRank: Int
    public let wasClamped: Bool
}

public struct SPLoRAStepResult: Sendable, Equatable {
    public let solve: NGLoRASolveResult
    public let projectedUpdate: [Double]
    public let stableLeakNorm: Double
}

public enum SPLoRACore: Sendable {
    public static func splitSubspaces(
        candidates: [[Double]],
        rows: Int,
        cols: Int,
        config: SPLoRAConfig
    ) throws(AdapterNumericsError) -> SPLoRASubspaceSplit {
        try config.validate()
        guard rows > 0, cols > 0 else {
            throw .dimensionMismatch
        }
        let maxSubspaceRank = min(rows, cols)
        let (requestedTotal, sumOverflow) = config.stableRank.addingReportingOverflow(config.plasticRank)
        let wasClamped = sumOverflow || requestedTotal > maxSubspaceRank
        guard let first = candidates.first else {
            return SPLoRASubspaceSplit(
                stableBasis: [],
                plasticBasis: [],
                ambientDim: 0,
                maxSubspaceRank: maxSubspaceRank,
                wasClamped: wasClamped
            )
        }
        let dim = first.count
        guard dim > 0 else {
            throw .dimensionMismatch
        }
        try SPLoRAMath.validateMatrixFinite(candidates, expectedCols: dim)
        let rankCap = min(maxSubspaceRank, dim)
        let ortho = try SPLoRAMath.orthonormalize(candidates, maxRank: rankCap, minNormFloor: config.minNormFloor)
        let stableCount = min(config.stableRank, ortho.count)
        let plasticCount = min(config.plasticRank, ortho.count - stableCount)
        return SPLoRASubspaceSplit(
            stableBasis: Array(ortho[0 ..< stableCount]),
            plasticBasis: Array(ortho[stableCount ..< (stableCount + plasticCount)]),
            ambientDim: dim,
            maxSubspaceRank: maxSubspaceRank,
            wasClamped: wasClamped
        )
    }

    public static func projectUpdate(
        update: [Double],
        stableBasis: [[Double]],
        minNormFloor: Double = 1e-12
    ) throws(AdapterNumericsError) -> (projected: [Double], stableLeakNorm: Double) {
        guard !update.isEmpty else {
            throw .dimensionMismatch
        }
        guard minNormFloor.isFinite, minNormFloor > 0.0 else {
            throw .invalidDamping
        }
        try SPLoRAMath.validateVectorFinite(update)
        if stableBasis.isEmpty {
            return (update, 0.0)
        }
        let dim = update.count
        try SPLoRAMath.validateMatrixFinite(stableBasis, expectedCols: dim)
        let ortho = try SPLoRAMath.orthonormalize(stableBasis, maxRank: dim, minNormFloor: minNormFloor)
        if ortho.isEmpty {
            return (update, 0.0)
        }
        var projected = update
        for _ in 0 ..< 2 {
            for basisVec in ortho {
                let coeff = try SPLoRAMath.dotProduct(basisVec, projected)
                for col in 0 ..< dim {
                    projected[col] -= coeff * basisVec[col]
                }
            }
        }
        for value in projected where !value.isFinite {
            throw .nonFiniteSolution
        }
        var leakCoeffs: [Double] = []
        leakCoeffs.reserveCapacity(ortho.count)
        for basisVec in ortho {
            leakCoeffs.append(try SPLoRAMath.dotProduct(basisVec, projected))
        }
        let leakNorm = try SPLoRAMath.scaledNorm(leakCoeffs)
        guard leakNorm.isFinite else {
            throw .nonFiniteSolution
        }
        return (projected, leakNorm)
    }

    public static func solveStabilizedPlasticStep(
        fisher: [[Double]],
        gradient: [Double],
        stableBasis: [[Double]],
        stepCount: Int,
        config: SPLoRAConfig
    ) throws(AdapterNumericsError) -> SPLoRAStepResult {
        try config.validate()
        guard !gradient.isEmpty, fisher.count == gradient.count else {
            throw .dimensionMismatch
        }
        let (projectedGrad, _) = try projectUpdate(
            update: gradient,
            stableBasis: stableBasis,
            minNormFloor: config.minNormFloor
        )
        let rawSolve = try NGLoRASolverCore.solveNaturalGradient(
            fisher: fisher,
            gradient: projectedGrad,
            stepCount: stepCount,
            config: config.solver
        )
        let (projectedStep, leakNorm) = try projectUpdate(
            update: rawSolve.naturalGradient,
            stableBasis: stableBasis,
            minNormFloor: config.minNormFloor
        )
        let result = NGLoRASolveResult(
            naturalGradient: projectedStep,
            conditionEstimate: rawSolve.conditionEstimate,
            bypassedZeroFisher: rawSolve.bypassedZeroFisher,
            fisherTrace: rawSolve.fisherTrace
        )
        return SPLoRAStepResult(
            solve: result,
            projectedUpdate: projectedStep,
            stableLeakNorm: leakNorm
        )
    }
}

private enum SPLoRAMath: Sendable {
    static func orthonormalize(
        _ candidates: [[Double]],
        maxRank: Int,
        minNormFloor: Double
    ) throws(AdapterNumericsError) -> [[Double]] {
        var basis: [[Double]] = []
        for candidate in candidates {
            if basis.count >= maxRank {
                break
            }
            let initNorm = try scaledNorm(candidate)
            if initNorm <= minNormFloor {
                continue
            }
            let dim = candidate.count
            var vec = Array(repeating: 0.0, count: dim)
            for col in 0 ..< dim {
                vec[col] = candidate[col] / initNorm
            }
            for _ in 0 ..< 2 {
                for bVec in basis {
                    let coeff = try dotProduct(bVec, vec)
                    for col in 0 ..< dim {
                        vec[col] -= coeff * bVec[col]
                    }
                }
            }
            let resNorm = try scaledNorm(vec)
            if resNorm <= minNormFloor {
                continue
            }
            for col in 0 ..< dim {
                vec[col] /= resNorm
            }
            basis.append(vec)
        }
        return basis
    }

    fileprivate static func validateVectorFinite(_ values: [Double]) throws(AdapterNumericsError) {
        for value in values where !value.isFinite {
            throw .nonFiniteInput
        }
    }

    fileprivate static func validateMatrixFinite(_ rows: [[Double]], expectedCols: Int) throws(AdapterNumericsError) {
        for row in rows {
            guard row.count == expectedCols else {
                throw .dimensionMismatch
            }
            try validateVectorFinite(row)
        }
    }

    fileprivate static func dotProduct(_ lhs: [Double], _ rhs: [Double]) throws(AdapterNumericsError) -> Double {
        var total = 0.0
        for index in lhs.indices {
            total += lhs[index] * rhs[index]
        }
        guard total.isFinite else {
            throw .nonFiniteSolution
        }
        return total
    }

    fileprivate static func scaledNorm(_ values: [Double]) throws(AdapterNumericsError) -> Double {
        var maxAbs = 0.0
        for value in values {
            let mag = abs(value)
            if mag > maxAbs {
                maxAbs = mag
            }
        }
        guard maxAbs > 0.0 else {
            return 0.0
        }
        var sumSq = 0.0
        for value in values {
            let ratio = value / maxAbs
            sumSq += ratio * ratio
        }
        let norm = maxAbs * sumSq.squareRoot()
        guard norm.isFinite else {
            throw .nonFiniteSolution
        }
        return norm
    }
}

public struct STAGEConfig: Sendable, Equatable {
    public let damping: Double
    public let maxConditionNumber: Double
    public let asymmetryTolerance: Double
    public let zeroNormFloor: Double

    public init(
        damping: Double = 1e-3,
        maxConditionNumber: Double = 1e12,
        asymmetryTolerance: Double = 1e-4,
        zeroNormFloor: Double = 1e-12
    ) {
        self.damping = damping
        self.maxConditionNumber = maxConditionNumber
        self.asymmetryTolerance = asymmetryTolerance
        self.zeroNormFloor = zeroNormFloor
    }

    public func validate() throws(AdapterNumericsError) {
        guard damping.isFinite, damping > 0.0,
              maxConditionNumber.isFinite, maxConditionNumber >= 1.0,
              asymmetryTolerance.isFinite, asymmetryTolerance >= 0.0,
              zeroNormFloor.isFinite, zeroNormFloor > 0.0
        else {
            throw .invalidDamping
        }
    }
}

public struct STAGESupportExample: Sendable, Equatable {
    public let embedding: [Double]
    public let adapterDelta: [Double]

    public init(embedding: [Double], adapterDelta: [Double]) {
        self.embedding = embedding
        self.adapterDelta = adapterDelta
    }
}

public struct STAGESynthesisResult: Sendable, Equatable {
    public let coefficients: [Double]
    public let synthesizedDelta: [Double]
    public let conditionEstimate: Double
    public let zeroSupportFallback: Bool
}

public enum STAGECore: Sendable {
    private static let solverZeroFloor = 1e-30

    public static func synthesizeWeights(
        query: [Double],
        support: [STAGESupportExample],
        config: STAGEConfig = STAGEConfig()
    ) throws(AdapterNumericsError) -> STAGESynthesisResult {
        try config.validate()
        guard !query.isEmpty else {
            throw .dimensionMismatch
        }
        try SPLoRAMath.validateVectorFinite(query)
        guard let first = support.first else {
            return STAGESynthesisResult(
                coefficients: [],
                synthesizedDelta: [],
                conditionEstimate: 1.0,
                zeroSupportFallback: true
            )
        }
        let embDim = query.count
        let deltaDim = first.adapterDelta.count
        guard deltaDim > 0 else {
            throw .dimensionMismatch
        }
        let maxEmbNorm = try validateSupportAndMaxNorm(support: support, embDim: embDim, deltaDim: deltaDim)
        let m = support.count
        if maxEmbNorm <= config.zeroNormFloor {
            return zeroFallback(supportCount: m, deltaDim: deltaDim)
        }
        let (gram, rhs, trace, maxAbsG) = try buildGramAndRHS(query: query, support: support)
        if abs(trace) <= solverZeroFloor || maxAbsG <= solverZeroFloor {
            return zeroFallback(supportCount: m, deltaDim: deltaDim)
        }
        let solverConfig = NGLoRASolverConfig(
            damping: config.damping,
            maxConditionNumber: config.maxConditionNumber,
            asymmetryTolerance: config.asymmetryTolerance
        )
        let solved = try NGLoRASolverCore.solveNaturalGradient(
            fisher: gram,
            gradient: rhs,
            stepCount: 1,
            config: solverConfig
        )
        if solved.bypassedZeroFisher {
            return zeroFallback(supportCount: m, deltaDim: deltaDim)
        }
        var deltas: [[Double]] = []
        deltas.reserveCapacity(m)
        for example in support {
            deltas.append(example.adapterDelta)
        }
        let combined = try combineAdapterDeltas(deltas: deltas, coefficients: solved.naturalGradient)
        return STAGESynthesisResult(
            coefficients: solved.naturalGradient,
            synthesizedDelta: combined,
            conditionEstimate: solved.conditionEstimate,
            zeroSupportFallback: false
        )
    }

    private static func validateSupportAndMaxNorm(
        support: [STAGESupportExample],
        embDim: Int,
        deltaDim: Int
    ) throws(AdapterNumericsError) -> Double {
        var maxEmbNorm = 0.0
        for example in support {
            guard example.embedding.count == embDim, example.adapterDelta.count == deltaDim else {
                throw .dimensionMismatch
            }
            try SPLoRAMath.validateVectorFinite(example.embedding)
            try SPLoRAMath.validateVectorFinite(example.adapterDelta)
            let norm = try SPLoRAMath.scaledNorm(example.embedding)
            if norm > maxEmbNorm {
                maxEmbNorm = norm
            }
        }
        return maxEmbNorm
    }

    public static func combineAdapterDeltas(
        deltas: [[Double]],
        coefficients: [Double]
    ) throws(AdapterNumericsError) -> [Double] {
        guard let first = deltas.first, deltas.count == coefficients.count else {
            throw .dimensionMismatch
        }
        let dim = first.count
        guard dim > 0 else {
            throw .dimensionMismatch
        }
        try SPLoRAMath.validateVectorFinite(coefficients)
        try SPLoRAMath.validateMatrixFinite(deltas, expectedCols: dim)
        var combined = Array(repeating: 0.0, count: dim)
        for row in deltas.indices {
            let weight = coefficients[row]
            let delta = deltas[row]
            for col in 0 ..< dim {
                combined[col] += weight * delta[col]
            }
        }
        for value in combined where !value.isFinite {
            throw .nonFiniteSolution
        }
        return combined
    }

    private static func buildGramAndRHS(
        query: [Double],
        support: [STAGESupportExample]
    ) throws(AdapterNumericsError) -> (gram: [[Double]], rhs: [Double], trace: Double, maxAbs: Double) {
        let m = support.count
        var gram = Array(repeating: Array(repeating: 0.0, count: m), count: m)
        var rhs = Array(repeating: 0.0, count: m)
        var trace = 0.0
        var maxAbs = 0.0
        for i in 0 ..< m {
            rhs[i] = try SPLoRAMath.dotProduct(support[i].embedding, query)
            for j in i ..< m {
                let entry = try SPLoRAMath.dotProduct(support[i].embedding, support[j].embedding)
                gram[i][j] = entry
                gram[j][i] = entry
                let mag = abs(entry)
                if mag > maxAbs {
                    maxAbs = mag
                }
            }
            trace += gram[i][i]
        }
        return (gram, rhs, trace, maxAbs)
    }

    private static func zeroFallback(supportCount: Int, deltaDim: Int) -> STAGESynthesisResult {
        STAGESynthesisResult(
            coefficients: Array(repeating: 0.0, count: supportCount),
            synthesizedDelta: Array(repeating: 0.0, count: deltaDim),
            conditionEstimate: 1.0,
            zeroSupportFallback: true
        )
    }
}

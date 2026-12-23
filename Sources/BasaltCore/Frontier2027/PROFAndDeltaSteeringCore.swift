import Foundation

public enum RLTrajectoryJSONCodec {
    public static func encode<T: Encodable>(_ value: T) throws -> Data {
        try VerifyJSONCodec.makeEncoder().encode(value)
    }

    public static func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        try VerifyJSONCodec.makeDecoder().decode(type, from: data)
    }
}

public struct PROFPassMetrics: Sendable, Equatable, Codable {
    public let n: Int
    public let c: Int
    public let k: Int
    public let passAtK: Double
    public let passPowerK: Double
}

public struct PROFPairedSignificance: Sendable, Equatable, Codable {
    public let sampleCount: Int
    public let meanDelta: Double
    public let stdDelta: Double
    public let standardError: Double
    public let zScore: Double
    public let twoSidedPValue: Double
    public let isSignificant: Bool
}

public enum PROFEvaluatorCore {
    public static func passAtK(n: Int, c: Int, k: Int) throws(RLTrajectoryMathError) -> Double {
        guard n > 0, k > 0, n >= k, c >= 0, c <= n else {
            throw .invalidPassAtKParameters(n: n, c: c, k: k)
        }
        if c == 0 { return 0.0 }
        if n - c < k { return 1.0 }
        var logMiss = 0.0
        for index in 0 ..< k {
            logMiss += Foundation.log(Double(n - c - index)) - Foundation.log(Double(n - index))
        }
        return max(0.0, min(1.0, -Foundation.expm1(logMiss)))
    }

    public static func passPowerK(n: Int, c: Int, k: Int) throws(RLTrajectoryMathError) -> Double {
        guard n > 0, k > 0, n >= k, c >= 0, c <= n else {
            throw .invalidPassAtKParameters(n: n, c: c, k: k)
        }
        if c == 0 { return 0.0 }
        if c == n { return 1.0 }
        let ratio = Double(c) / Double(n)
        return max(0.0, min(1.0, Foundation.exp(Double(k) * Foundation.log(ratio))))
    }

    public static func evaluate(n: Int, c: Int, k: Int) throws(RLTrajectoryMathError) -> PROFPassMetrics {
        let atK = try passAtK(n: n, c: c, k: k)
        let powK = try passPowerK(n: n, c: c, k: k)
        return PROFPassMetrics(n: n, c: c, k: k, passAtK: atK, passPowerK: powK)
    }

    public static func pairedSignificance(
        baseline: [Double],
        candidate: [Double],
        alpha: Double = 0.05
    ) throws(RLTrajectoryMathError) -> PROFPairedSignificance {
        guard alpha.isFinite, alpha > 0.0, alpha < 1.0 else {
            throw .invalidHyperparameter("alpha must be finite and in (0, 1)")
        }
        guard !baseline.isEmpty else { throw .emptyInput("baseline") }
        guard baseline.count == candidate.count else {
            throw .dimensionMismatch(expected: "\(baseline.count)", actual: "\(candidate.count)")
        }
        try RLVRGroupMath.validateFinite(baseline, field: "baseline")
        try RLVRGroupMath.validateFinite(candidate, field: "candidate")
        var deltas = Array(repeating: 0.0, count: baseline.count)
        for index in baseline.indices {
            let diff = candidate[index] - baseline[index]
            guard diff.isFinite else { throw .nonFiniteInput("pairedDelta") }
            deltas[index] = diff
        }
        let stats = try RLVRGroupMath.centeredMeanAndVariance(deltas, sample: deltas.count >= 2)
        if deltas.count == 1 {
            return PROFPairedSignificance(
                sampleCount: 1,
                meanDelta: stats.mean,
                stdDelta: 0.0,
                standardError: 0.0,
                zScore: 0.0,
                twoSidedPValue: 1.0,
                isSignificant: false
            )
        }
        let se = stats.std / Double(deltas.count).squareRoot()
        let zScore: Double
        let pValue: Double
        if se == 0.0 {
            if stats.mean == 0.0 {
                zScore = 0.0
                pValue = 1.0
            } else {
                zScore = stats.mean > 0.0 ? .infinity : -.infinity
                pValue = 0.0
            }
        } else {
            zScore = stats.mean / se
            pValue = Foundation.erfc(abs(zScore) / 2.0.squareRoot())
        }
        return PROFPairedSignificance(
            sampleCount: deltas.count,
            meanDelta: stats.mean,
            stdDelta: stats.std,
            standardError: se,
            zScore: zScore,
            twoSidedPValue: pValue,
            isSignificant: pValue < alpha
        )
    }
}

public struct DeltaSteeringConfig: Sendable, Equatable, Codable {
    public var absTol: Double
    public var relTol: Double
    public var minFrobeniusNorm: Double
    public var maxScaleThreshold: Double
    public var minScaleThreshold: Double

    public init(
        absTol: Double = 1e-12,
        relTol: Double = 1e-6,
        minFrobeniusNorm: Double = 1e-12,
        maxScaleThreshold: Double = 1e18,
        minScaleThreshold: Double = 1e-18
    ) {
        self.absTol = absTol
        self.relTol = relTol
        self.minFrobeniusNorm = minFrobeniusNorm
        self.maxScaleThreshold = maxScaleThreshold
        self.minScaleThreshold = minScaleThreshold
    }

    public func validate() throws(RLTrajectoryMathError) {
        guard absTol.isFinite, absTol >= 0.0 else {
            throw .invalidHyperparameter("DeltaSteering absTol must be finite and >= 0")
        }
        guard relTol.isFinite, relTol >= 0.0 else {
            throw .invalidHyperparameter("DeltaSteering relTol must be finite and >= 0")
        }
        guard minFrobeniusNorm.isFinite, minFrobeniusNorm >= 0.0 else {
            throw .invalidHyperparameter("DeltaSteering minFrobeniusNorm must be finite and >= 0")
        }
        guard maxScaleThreshold.isFinite, maxScaleThreshold > 1.0 else {
            throw .invalidHyperparameter("DeltaSteering maxScaleThreshold must be finite and > 1")
        }
        guard minScaleThreshold.isFinite, minScaleThreshold > 0.0, minScaleThreshold < 1.0 else {
            throw .invalidHyperparameter("DeltaSteering minScaleThreshold must be finite and in (0, 1)")
        }
    }
}

public struct DeltaSteeringPlan: Sendable, Equatable, Codable {
    public let rows: Int
    public let cols: Int
    public let maxAbs: Double
    public let frobeniusNorm: Double
    public let preScaleFactor: Double
    public let scaleDivisor: Double
    public let shouldShortCircuitZero: Bool
}

public struct DeltaSteeringDecomposition: Sendable, Equatable, Codable {
    public let u: [Double]
    public let v: [Double]
    public let sigma: Double
    public let effectiveRank: Int
    public let explainedVarianceRatio: Double
    public let isZeroDelta: Bool

    public static func zero(rows: Int, cols: Int) -> DeltaSteeringDecomposition {
        DeltaSteeringDecomposition(
            u: Array(repeating: 0.0, count: max(0, rows)),
            v: Array(repeating: 0.0, count: max(0, cols)),
            sigma: 0.0,
            effectiveRank: 0,
            explainedVarianceRatio: 0.0,
            isZeroDelta: true
        )
    }

    public func apply(to vector: [Double], strength: Double = 1.0) throws(RLTrajectoryMathError) -> [Double] {
        guard strength.isFinite else { throw .nonFiniteInput("strength") }
        guard vector.count == v.count else {
            throw .dimensionMismatch(expected: "\(v.count)", actual: "\(vector.count)")
        }
        try RLVRGroupMath.validateFinite(vector, field: "vector")
        if isZeroDelta || sigma == 0.0 || strength == 0.0 {
            return Array(repeating: 0.0, count: u.count)
        }
        var dot = 0.0
        for index in vector.indices {
            dot += v[index] * vector[index]
        }
        let scale = strength * sigma * dot
        guard scale.isFinite else { throw .nonFiniteInput("steeringScale") }
        var out = Array(repeating: 0.0, count: u.count)
        for index in u.indices {
            let value = u[index] * scale
            guard value.isFinite else { throw .nonFiniteInput("steeringOutput") }
            out[index] = value
        }
        return out
    }
}

public enum DeltaSteeringCore {
    public static func frobeniusNorm(_ values: [Double]) throws(RLTrajectoryMathError) -> (maxAbs: Double, norm: Double) {
        try RLVRGroupMath.safeNormWithScale(values, field: "matrix")
    }

    public static func prepareSVD(
        matrix: [Double],
        rows: Int,
        cols: Int,
        config: DeltaSteeringConfig = .init()
    ) throws(RLTrajectoryMathError) -> DeltaSteeringPlan {
        try config.validate()
        guard rows > 0, cols > 0 else { throw .emptyInput("matrix") }
        let (expected, overflow) = rows.multipliedReportingOverflow(by: cols)
        guard !overflow, matrix.count == expected else {
            throw .dimensionMismatch(expected: "\(rows)x\(cols)", actual: "\(matrix.count)")
        }
        let normInfo = try frobeniusNorm(matrix)
        let shortCircuit = normInfo.maxAbs == 0.0 || normInfo.norm <= config.minFrobeniusNorm
        let needsScale = !shortCircuit && (
            normInfo.maxAbs > config.maxScaleThreshold || normInfo.maxAbs < config.minScaleThreshold
        )
        let divisor = needsScale ? normInfo.maxAbs : 1.0
        let rawFactor = needsScale ? (1.0 / normInfo.maxAbs) : 1.0
        let factor = rawFactor.isFinite ? rawFactor : 1.0
        return DeltaSteeringPlan(
            rows: rows,
            cols: cols,
            maxAbs: normInfo.maxAbs,
            frobeniusNorm: normInfo.norm,
            preScaleFactor: factor,
            scaleDivisor: divisor,
            shouldShortCircuitZero: shortCircuit
        )
    }

    public static func filterSingularValues(
        _ singularValues: [Double],
        config: DeltaSteeringConfig = .init()
    ) throws(RLTrajectoryMathError) -> (effectiveRank: Int, explainedVarianceRatio: Double) {
        try config.validate()
        guard !singularValues.isEmpty else { throw .emptyInput("singularValues") }
        try RLVRGroupMath.validateFinite(singularValues, field: "singularValues")
        for value in singularValues where value < 0.0 {
            throw .invalidHyperparameter("singular values must be non-negative")
        }
        let s0 = singularValues.max() ?? 0.0
        if s0 == 0.0 {
            return (0, 0.0)
        }
        let threshold = max(config.absTol, config.relTol * s0)
        var effectiveRank = 0
        var scaledSumSq = 0.0
        for value in singularValues {
            let mag = max(0.0, value)
            if mag > threshold { effectiveRank += 1 }
            let ratio = mag / s0
            scaledSumSq += ratio * ratio
        }
        let explained = scaledSumSq > 0.0 ? (1.0 / scaledSumSq) : 0.0
        return (effectiveRank, min(1.0, max(0.0, explained)))
    }

    public static func buildDecomposition(
        u: [Double],
        v: [Double],
        rawSingularValues: [Double],
        scaleDivisor: Double,
        config: DeltaSteeringConfig = .init()
    ) throws(RLTrajectoryMathError) -> DeltaSteeringDecomposition {
        try config.validate()
        guard !u.isEmpty, !v.isEmpty, !rawSingularValues.isEmpty else {
            throw .emptyInput("svdFactors")
        }
        guard scaleDivisor.isFinite, scaleDivisor > 0.0 else {
            throw .invalidHyperparameter("scaleDivisor must be finite and > 0")
        }
        try RLVRGroupMath.validateFinite(u, field: "u")
        try RLVRGroupMath.validateFinite(v, field: "v")
        try RLVRGroupMath.validateFinite(rawSingularValues, field: "rawSingularValues")
        var singulars = Array(repeating: 0.0, count: rawSingularValues.count)
        for index in rawSingularValues.indices {
            let scaled = rawSingularValues[index] * scaleDivisor
            guard scaled.isFinite else { throw .nonFiniteInput("unscaledSingularValue") }
            singulars[index] = scaled
        }
        let filtered = try filterSingularValues(singulars, config: config)
        if filtered.effectiveRank == 0 || singulars[0] <= config.absTol {
            return .zero(rows: u.count, cols: v.count)
        }
        var pivot = 0
        var pivotMag = 0.0
        for index in v.indices {
            let mag = abs(v[index])
            if mag > pivotMag {
                pivotMag = mag
                pivot = index
            }
        }
        let sign = v[pivot] < 0.0 ? -1.0 : 1.0
        var signedU = Array(repeating: 0.0, count: u.count)
        var signedV = Array(repeating: 0.0, count: v.count)
        for index in u.indices { signedU[index] = u[index] * sign }
        for index in v.indices { signedV[index] = v[index] * sign }
        return DeltaSteeringDecomposition(
            u: signedU,
            v: signedV,
            sigma: singulars[0],
            effectiveRank: filtered.effectiveRank,
            explainedVarianceRatio: filtered.explainedVarianceRatio,
            isZeroDelta: false
        )
    }
}

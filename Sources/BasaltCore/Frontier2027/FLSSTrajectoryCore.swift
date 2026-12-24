import Foundation

package enum RLVRGroupMath {
    package static let minAllowedStdFloor: Double = 1e-12

    package static func validateFinite(_ values: [Double], field: String) throws(RLTrajectoryMathError) {
        for value in values where !value.isFinite {
            throw .nonFiniteInput(field)
        }
    }

    package static func centeredMeanAndVariance(
        _ values: [Double],
        sample: Bool = false
    ) throws(RLTrajectoryMathError) -> (mean: Double, variance: Double, std: Double, maxDev: Double) {
        guard !values.isEmpty else { throw .emptyInput("values") }
        try validateFinite(values, field: "values")
        if values.count == 1 { return (values[0], 0.0, 0.0, 0.0) }
        let minVal = values.min() ?? values[0]
        let maxVal = values.max() ?? values[0]
        let ref = 0.5 * minVal + 0.5 * maxVal
        var shiftedSum = 0.0
        for value in values { shiftedSum += value - ref }
        let mean = ref + shiftedSum / Double(values.count)
        guard mean.isFinite else { throw .nonFiniteInput("groupMean") }
        var maxDev = 0.0
        for value in values {
            let dev = abs(value - mean)
            if dev > maxDev { maxDev = dev }
        }
        guard maxDev.isFinite else { throw .nonFiniteInput("groupDeviation") }
        if maxDev == 0.0 { return (mean, 0.0, 0.0, 0.0) }
        var scaledSumSq = 0.0
        for value in values {
            let ratio = (value - mean) / maxDev
            scaledSumSq += ratio * ratio
        }
        let denom = Double(sample ? (values.count - 1) : values.count)
        let std = maxDev * (scaledSumSq / denom).squareRoot()
        let variance = std * std
        guard std.isFinite else { throw .nonFiniteInput("groupStd") }
        return (mean, variance.isFinite ? variance : .greatestFiniteMagnitude, std, maxDev)
    }

    package static func safeNormWithScale(_ vector: [Double], field: String) throws(RLTrajectoryMathError) -> (maxAbs: Double, norm: Double) {
        try validateFinite(vector, field: field)
        var maxAbs = 0.0
        for value in vector {
            let mag = abs(value)
            if mag > maxAbs { maxAbs = mag }
        }
        if maxAbs == 0.0 { return (0.0, 0.0) }
        var sumSq = 0.0
        for value in vector {
            let ratio = value / maxAbs
            sumSq += ratio * ratio
        }
        let norm = maxAbs * sumSq.squareRoot()
        guard norm.isFinite else { throw .nonFiniteInput("vectorNorm") }
        return (maxAbs, norm)
    }

    package static func normalizeTwoPassDouble(
        _ values: [Double],
        stdFloor: Double = 1e-6
    ) throws(RLTrajectoryMathError) -> (normalized: [Double], mean: Double, variance: Double, std: Double, skipped: Bool) {
        guard stdFloor.isFinite, stdFloor >= minAllowedStdFloor else {
            throw .invalidHyperparameter("stdFloor must be finite and >= 1e-12")
        }
        let stats = try centeredMeanAndVariance(values)
        if values.count == 1 || stats.maxDev == 0.0 || !stats.std.isFinite || stats.std < stdFloor {
            return (Array(repeating: 0.0, count: values.count), stats.mean, stats.variance, stats.std, true)
        }
        var normalized = Array(repeating: 0.0, count: values.count)
        for index in values.indices {
            let z = (values[index] - stats.mean) / stats.std
            guard z.isFinite else { throw .nonFiniteInput("normalizedAdvantage") }
            normalized[index] = z
        }
        return (normalized, stats.mean, stats.variance, stats.std, false)
    }

    package static func buildGDPOArrays(
        channelRows: [[RLVRRewardChannel]],
        minCriterionWeight: Double = 0.0
    ) throws(RLTrajectoryMathError) -> (names: [String], matrix: [[Float]], weights: [Float]) {
        guard !channelRows.isEmpty else { throw .emptyInput("channelRows") }
        var scores: [RLVRScore] = []
        scores.reserveCapacity(channelRows.count)
        for row in channelRows {
            guard !row.isEmpty else { throw .emptyInput("channelRows.row") }
            var filtered: [RLVRRewardChannel] = []
            filtered.reserveCapacity(row.count)
            for channel in row {
                guard channel.value.isFinite else { throw .nonFiniteInput("channel.\(channel.name).value") }
                guard channel.weight.isFinite, channel.weight >= 0 else {
                    throw .invalidHyperparameter("channel weight must be finite and >= 0")
                }
                let effectiveWeight = Double(channel.weight) >= minCriterionWeight ? channel.weight : 0.0
                filtered.append(RLVRRewardChannel(name: channel.name, value: channel.value, weight: effectiveWeight))
            }
            scores.append(RLVRScore(scalar: 0, channels: filtered))
        }
        return RLVRAdvantageMath.resolveGDPOChannels(
            scores: scores,
            penalties: Array(repeating: Float(0), count: scores.count),
            includeLength: false
        )
    }
}

public struct FLSSConfig: Sendable, Equatable, Codable {
    public var targetRank: Int
    public var minNormFloor: Double
    public var cosineThreshold: Double
    public var compressionRatioCap: Double

    public init(
        targetRank: Int = 8,
        minNormFloor: Double = 1e-12,
        cosineThreshold: Double = 0.25,
        compressionRatioCap: Double = 0.2
    ) {
        self.targetRank = targetRank
        self.minNormFloor = minNormFloor
        self.cosineThreshold = cosineThreshold
        self.compressionRatioCap = compressionRatioCap
    }

    public func validate() throws(RLTrajectoryMathError) {
        guard targetRank >= 1 else {
            throw .invalidHyperparameter("FLSS targetRank must be >= 1")
        }
        guard minNormFloor.isFinite, minNormFloor > 0.0 else {
            throw .invalidHyperparameter("FLSS minNormFloor must be finite and > 0")
        }
        guard cosineThreshold.isFinite, cosineThreshold >= -1.0, cosineThreshold <= 1.0 else {
            throw .invalidHyperparameter("FLSS cosineThreshold must be finite and in [-1, 1]")
        }
        guard compressionRatioCap.isFinite, compressionRatioCap > 0.0, compressionRatioCap <= 1.0 else {
            throw .invalidHyperparameter("FLSS compressionRatioCap must be finite and in (0, 1]")
        }
    }
}

public struct FLSSTrajectoryMetrics: Sendable, Equatable, Codable {
    public let stepCount: Int
    public let dimension: Int
    public let stepCosineSimilarities: [Double]
    public let stepTurningAnglesRadians: [Double]
    public let meanCosineSimilarity: Double
    public let pathLength: Double
    public let netDisplacement: Double
    public let tortuosity: Double
    public let skippedZeroSegments: Int
}

public struct FLSSProjectionSummary: Sendable, Equatable, Codable {
    public let dimension: Int
    public let retainedBasisCount: Int
    public let communicationRatio: Double
    public let communicationSavingsFraction: Double
    public let projectedCoefficients: [Double]
    public let reconstructed: [Double]
    public let relativeResidual: Double
}

public enum FLSSTrajectoryCore {
    public static func safeNorm(_ vector: [Double]) throws(RLTrajectoryMathError) -> Double {
        try RLVRGroupMath.safeNormWithScale(vector, field: "vector").norm
    }

    public static func safeCosineSimilarity(
        _ lhs: [Double],
        _ rhs: [Double],
        minNormFloor: Double = 1e-12
    ) throws(RLTrajectoryMathError) -> (cosine: Double, skippedZero: Bool) {
        guard minNormFloor.isFinite, minNormFloor > 0.0 else {
            throw .invalidHyperparameter("minNormFloor must be finite and > 0")
        }
        guard !lhs.isEmpty else { throw .emptyInput("lhs") }
        guard lhs.count == rhs.count else {
            throw .dimensionMismatch(expected: "\(lhs.count)", actual: "\(rhs.count)")
        }
        let normA = try safeNorm(lhs)
        let normB = try safeNorm(rhs)
        if normA <= minNormFloor || normB <= minNormFloor {
            return (0.0, true)
        }
        var dot = 0.0
        for index in lhs.indices {
            dot += (lhs[index] / normA) * (rhs[index] / normB)
        }
        guard dot.isFinite else { throw .nonFiniteInput("cosineSimilarity") }
        return (min(1.0, max(-1.0, dot)), false)
    }

    public static func safeTurningAngleRadians(cosine: Double) throws(RLTrajectoryMathError) -> Double {
        guard cosine.isFinite else { throw .nonFiniteInput("cosine") }
        return Foundation.acos(min(1.0, max(-1.0, cosine)))
    }

    public static func displacementSegments(steps: [[Double]]) throws(RLTrajectoryMathError) -> [[Double]] {
        guard steps.count >= 2 else {
            throw .insufficientTrajectorySteps(required: 2, actual: steps.count)
        }
        let dim = steps[0].count
        guard dim > 0 else { throw .emptyInput("steps[0]") }
        for step in steps {
            guard step.count == dim else {
                throw .dimensionMismatch(expected: "\(dim)", actual: "\(step.count)")
            }
            try RLVRGroupMath.validateFinite(step, field: "step")
        }
        var segments: [[Double]] = []
        segments.reserveCapacity(steps.count - 1)
        for index in 0 ..< (steps.count - 1) {
            var seg = Array(repeating: 0.0, count: dim)
            for col in 0 ..< dim {
                let delta = steps[index + 1][col] - steps[index][col]
                guard delta.isFinite else { throw .nonFiniteInput("segmentDelta") }
                seg[col] = delta
            }
            segments.append(seg)
        }
        return segments
    }

    public static func analyzeTrajectory(
        steps: [[Double]],
        config: FLSSConfig = .init()
    ) throws(RLTrajectoryMathError) -> FLSSTrajectoryMetrics {
        try config.validate()
        let segments = try displacementSegments(steps: steps)
        let dim = steps[0].count
        var pathLength = 0.0
        for seg in segments {
            pathLength += try safeNorm(seg)
        }
        var cosines: [Double] = []
        var angles: [Double] = []
        var skipped = 0
        var validCosSum = 0.0
        var validCount = 0
        if segments.count >= 2 {
            cosines.reserveCapacity(segments.count - 1)
            angles.reserveCapacity(segments.count - 1)
            for index in 0 ..< (segments.count - 1) {
                let res = try safeCosineSimilarity(segments[index], segments[index + 1], minNormFloor: config.minNormFloor)
                cosines.append(res.cosine)
                if res.skippedZero {
                    skipped += 1
                    angles.append(0.0)
                } else {
                    angles.append(try safeTurningAngleRadians(cosine: res.cosine))
                    validCosSum += res.cosine
                    validCount += 1
                }
            }
        }
        var netVec = Array(repeating: 0.0, count: dim)
        let lastIndex = steps.count - 1
        for col in 0 ..< dim {
            netVec[col] = steps[lastIndex][col] - steps[0][col]
        }
        let netDisp = try safeNorm(netVec)
        guard pathLength.isFinite else { throw .nonFiniteInput("pathLength") }
        let tortuosity = netDisp <= config.minNormFloor ? 0.0 : (pathLength / netDisp)
        guard tortuosity.isFinite else { throw .nonFiniteInput("tortuosity") }
        let meanCos = validCount > 0 ? (validCosSum / Double(validCount)) : 0.0
        return FLSSTrajectoryMetrics(
            stepCount: steps.count,
            dimension: dim,
            stepCosineSimilarities: cosines,
            stepTurningAnglesRadians: angles,
            meanCosineSimilarity: meanCos,
            pathLength: pathLength,
            netDisplacement: netDisp,
            tortuosity: tortuosity,
            skippedZeroSegments: skipped
        )
    }
}

extension FLSSTrajectoryCore {
    public static func orthonormalizeBasis(
        candidates: [[Double]],
        maxRank: Int,
        minNormFloor: Double = 1e-12
    ) throws(RLTrajectoryMathError) -> [[Double]] {
        guard maxRank >= 1 else { throw .invalidHyperparameter("maxRank must be >= 1") }
        guard minNormFloor.isFinite, minNormFloor > 0.0 else {
            throw .invalidHyperparameter("minNormFloor must be finite and > 0")
        }
        if candidates.isEmpty { return [] }
        let dim = candidates[0].count
        guard dim > 0 else { throw .emptyInput("candidates[0]") }
        var basis: [[Double]] = []
        for candidate in candidates {
            if basis.count >= maxRank { break }
            guard candidate.count == dim else {
                throw .dimensionMismatch(expected: "\(dim)", actual: "\(candidate.count)")
            }
            if let unit = try orthogonalizeUnit(candidate, against: basis, minNormFloor: minNormFloor) {
                basis.append(unit)
            }
        }
        return basis
    }

    private static func orthogonalizeUnit(
        _ candidate: [Double],
        against basis: [[Double]],
        minNormFloor: Double
    ) throws(RLTrajectoryMathError) -> [Double]? {
        let initNorm = try safeNorm(candidate)
        if initNorm <= minNormFloor { return nil }
        let dim = candidate.count
        var vec = Array(repeating: 0.0, count: dim)
        for col in 0 ..< dim { vec[col] = candidate[col] / initNorm }
        for _ in 0 ..< 2 {
            for bVec in basis {
                var dot = 0.0
                for col in 0 ..< dim { dot += bVec[col] * vec[col] }
                for col in 0 ..< dim { vec[col] -= dot * bVec[col] }
            }
        }
        let resNorm = try safeNorm(vec)
        if resNorm <= minNormFloor { return nil }
        for col in 0 ..< dim { vec[col] /= resNorm }
        return vec
    }

    public static func projectGradient(
        _ gradient: [Double],
        basis: [[Double]],
        config: FLSSConfig = .init()
    ) throws(RLTrajectoryMathError) -> FLSSProjectionSummary {
        try config.validate()
        guard !gradient.isEmpty else { throw .emptyInput("gradient") }
        let gradNorm = try safeNorm(gradient)
        let dim = gradient.count
        if let first = basis.first, first.count != dim {
            throw .dimensionMismatch(expected: "\(dim)", actual: "\(first.count)")
        }
        let ortho = try orthonormalizeBasis(candidates: basis, maxRank: config.targetRank, minNormFloor: config.minNormFloor)
        var coeffs = Array(repeating: 0.0, count: ortho.count)
        var reconstructed = Array(repeating: 0.0, count: dim)
        for bIndex in ortho.indices {
            let bVec = ortho[bIndex]
            var dot = 0.0
            for col in 0 ..< dim { dot += bVec[col] * gradient[col] }
            coeffs[bIndex] = dot
            for col in 0 ..< dim { reconstructed[col] += dot * bVec[col] }
        }
        var residual = Array(repeating: 0.0, count: dim)
        for col in 0 ..< dim { residual[col] = gradient[col] - reconstructed[col] }
        let relResidual: Double
        if gradNorm <= config.minNormFloor {
            relResidual = 0.0
        } else {
            relResidual = try safeNorm(residual) / gradNorm
        }
        let commRatio = Double(ortho.count) / Double(dim)
        let savings = max(0.0, 1.0 - commRatio)
        return FLSSProjectionSummary(
            dimension: dim,
            retainedBasisCount: ortho.count,
            communicationRatio: commRatio,
            communicationSavingsFraction: savings,
            projectedCoefficients: coeffs,
            reconstructed: reconstructed,
            relativeResidual: relResidual
        )
    }
}

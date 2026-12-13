import Foundation

public struct OADsConfig: Sendable, Equatable {
    public let amplificationThreshold: Double
    public let retractionFactor: Double
    public let anchorProjectionStrength: Double
    public let epsilon: Double

    public init(
        amplificationThreshold: Double = 1.5,
        retractionFactor: Double = 0.5,
        anchorProjectionStrength: Double = 1.0,
        epsilon: Double = 1e-8
    ) {
        self.amplificationThreshold = max(1e-6, amplificationThreshold)
        self.retractionFactor = min(max(0.0, retractionFactor), 1.0)
        self.anchorProjectionStrength = min(max(0.0, anchorProjectionStrength), 1.0)
        self.epsilon = max(1e-12, epsilon)
    }
}

public struct OADsRegularizationResult: Sendable, Equatable {
    public let regularizedWeights: [[Double]]
    public let clampedDirectionCount: Int
    public let fisherBefore: Double
    public let fisherAfter: Double

    public init(
        regularizedWeights: [[Double]],
        clampedDirectionCount: Int,
        fisherBefore: Double,
        fisherAfter: Double
    ) {
        self.regularizedWeights = regularizedWeights
        self.clampedDirectionCount = clampedDirectionCount
        self.fisherBefore = fisherBefore
        self.fisherAfter = fisherAfter
    }
}

public enum OADsRegularizerCore {
    public static func regularize(
        pretrained: [[Double]],
        fineTuned: [[Double]],
        anchorDirections: [[Double]],
        config: OADsConfig = OADsConfig()
    ) -> OADsRegularizationResult {
        guard !pretrained.isEmpty,
              pretrained.count == fineTuned.count,
              let cols = pretrained.first?.count,
              cols > 0
        else {
            return OADsRegularizationResult(
                regularizedWeights: fineTuned,
                clampedDirectionCount: 0,
                fisherBefore: 0,
                fisherAfter: 0
            )
        }

        let rows = pretrained.count
        let delta = computeFiniteDelta(pretrained: pretrained, fineTuned: fineTuned, rows: rows, cols: cols)
        let orthonormalAnchors = gramSchmidtOrthonormalize(vectors: anchorDirections, dim: cols)
        let fisherBefore = anchorFisherEnergy(delta: delta, anchors: orthonormalAnchors)
        let projected = projectOutAnchors(
            delta: delta,
            anchors: orthonormalAnchors,
            strength: config.anchorProjectionStrength
        )
        let (clamped, clampedCount) = clampOverAmplifiedColumns(
            pretrained: pretrained,
            projected: projected,
            config: config
        )
        let fisherAfter = anchorFisherEnergy(delta: clamped, anchors: orthonormalAnchors)
        var out = pretrained
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                out[r][c] = pretrained[r][c] + clamped[r][c]
            }
        }
        return OADsRegularizationResult(
            regularizedWeights: out,
            clampedDirectionCount: clampedCount,
            fisherBefore: fisherBefore,
            fisherAfter: fisherAfter
        )
    }

    private static func computeFiniteDelta(
        pretrained: [[Double]],
        fineTuned: [[Double]],
        rows: Int,
        cols: Int
    ) -> [[Double]] {
        var delta = Array(repeating: Array(repeating: 0.0, count: cols), count: rows)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                let d = fineTuned[r][c] - pretrained[r][c]
                delta[r][c] = d.isFinite ? d : 0.0
            }
        }
        return delta
    }

    private static func clampOverAmplifiedColumns(
        pretrained: [[Double]],
        projected: [[Double]],
        config: OADsConfig
    ) -> ([[Double]], Int) {
        var out = projected
        let rows = pretrained.count
        let cols = pretrained[0].count
        var clampedCount = 0
        for c in 0 ..< cols {
            let baseNorm = columnNorm(pretrained, col: c)
            let deltaNorm = columnNorm(out, col: c)
            let ratio = deltaNorm / (baseNorm + config.epsilon)
            if ratio > config.amplificationThreshold {
                clampedCount += 1
                for r in 0 ..< rows {
                    out[r][c] *= config.retractionFactor
                }
            }
        }
        return (out, clampedCount)
    }

    public static func kfacFisherForgettingScore(
        delta: [[Double]],
        inputCovarianceDiag: [Double],
        outputGradSecondMomentDiag: [Double]
    ) -> Double {
        guard !delta.isEmpty, let cols = delta.first?.count else { return 0.0 }
        guard inputCovarianceDiag.count == cols,
              outputGradSecondMomentDiag.count == delta.count
        else { return 0.0 }
        var total = 0.0
        for r in 0 ..< delta.count {
            let g = outputGradSecondMomentDiag[r].isFinite ? max(0.0, outputGradSecondMomentDiag[r]) : 0.0
            for c in 0 ..< cols {
                let s = inputCovarianceDiag[c].isFinite ? max(0.0, inputCovarianceDiag[c]) : 0.0
                let d = delta[r][c].isFinite ? delta[r][c] : 0.0
                total += g * d * d * s
            }
        }
        return total
    }

    private static func gramSchmidtOrthonormalize(vectors: [[Double]], dim: Int) -> [[Double]] {
        var basis: [[Double]] = []
        for raw in vectors where raw.count == dim && raw.allSatisfy(\.isFinite) {
            var v = raw
            for q in basis {
                let dot = zip(v, q).reduce(0.0) { $0 + $1.0 * $1.1 }
                for idx in 0 ..< dim { v[idx] -= dot * q[idx] }
            }
            let norm = sqrt(v.reduce(0.0) { $0 + $1 * $1 })
            if norm > 1e-10 {
                basis.append(v.map { $0 / norm })
            }
        }
        return basis
    }

    private static func projectOutAnchors(
        delta: [[Double]],
        anchors: [[Double]],
        strength: Double
    ) -> [[Double]] {
        guard !anchors.isEmpty, strength > 0 else { return delta }
        var out = delta
        let rows = delta.count
        let cols = delta[0].count
        for r in 0 ..< rows {
            for q in anchors {
                var dot = 0.0
                for c in 0 ..< cols { dot += out[r][c] * q[c] }
                let coeff = strength * dot
                for c in 0 ..< cols { out[r][c] -= coeff * q[c] }
            }
        }
        return out
    }

    private static func anchorFisherEnergy(delta: [[Double]], anchors: [[Double]]) -> Double {
        guard !anchors.isEmpty else {
            return delta.reduce(0.0) { acc, row in acc + row.reduce(0.0) { $0 + $1 * $1 } }
        }
        var total = 0.0
        for row in delta {
            for q in anchors {
                let dot = zip(row, q).reduce(0.0) { $0 + $1.0 * $1.1 }
                total += dot * dot
            }
        }
        return total
    }

    private static func columnNorm(_ matrix: [[Double]], col: Int) -> Double {
        var sumSq = 0.0
        for row in matrix {
            let v = row[col]
            if v.isFinite { sumSq += v * v }
        }
        return sqrt(sumSq)
    }
}

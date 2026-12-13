import Foundation

public struct DeterministicMergeRNG: Sendable {
    private var state: UInt64

    public init(seed: UInt64) {
        self.state = seed == 0 ? 0x9E3779B97F4A7C15 : seed
    }

    public mutating func nextUnitDouble() -> Double {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        z = z ^ (z >> 31)
        return Double(z >> 11) * (1.0 / Double(1 << 53))
    }
}

public enum ExpertMergeMathCore {
    public static func mergeLinear(
        base: [Double],
        experts: [[Double]],
        lambdas: [Double]
    ) throws(ExpertMergingError) -> [Double] {
        try validateBatch(base: base, experts: experts, lambdas: lambdas)
        var out = base
        for (expert, lambda) in zip(experts, lambdas) {
            for idx in 0 ..< base.count {
                out[idx] += lambda * (expert[idx] - base[idx])
            }
        }
        return out
    }

    public static func mergeTIES(
        base: [Double],
        experts: [[Double]],
        lambdas: [Double],
        density: Double = 0.5
    ) throws(ExpertMergingError) -> [Double] {
        try validateBatch(base: base, experts: experts, lambdas: lambdas)
        guard density.isFinite, density > 0, density <= 1.0 else {
            throw .invalidParameter("TIES density must be in (0, 1]")
        }
        let n = base.count
        var trimmed: [[Double]] = []
        trimmed.reserveCapacity(experts.count)
        for (expert, lambda) in zip(experts, lambdas) {
            let delta = (0 ..< n).map { lambda * (expert[$0] - base[$0]) }
            trimmed.append(trimTopFraction(delta, keepFraction: density))
        }
        var out = base
        for idx in 0 ..< n {
            var signedMass = 0.0
            for vec in trimmed { signedMass += vec[idx] }
            if signedMass == 0.0 { continue }
            let electedSign: Double = signedMass > 0 ? 1.0 : -1.0
            var sum = 0.0
            var count = 0
            for vec in trimmed {
                let val = vec[idx]
                if val * electedSign > 0 {
                    sum += val
                    count += 1
                }
            }
            if count > 0 { out[idx] += sum / Double(count) }
        }
        return out
    }

    public static func mergeDARE(
        base: [Double],
        experts: [[Double]],
        lambdas: [Double],
        dropProbability: Double = 0.5,
        seed: UInt64 = 42
    ) throws(ExpertMergingError) -> [Double] {
        try validateBatch(base: base, experts: experts, lambdas: lambdas)
        guard dropProbability.isFinite, dropProbability >= 0, dropProbability < 1.0 else {
            throw .invalidParameter("DARE dropProbability must be in [0, 1)")
        }
        let rescale = 1.0 / (1.0 - dropProbability)
        var rng = DeterministicMergeRNG(seed: seed)
        var out = base
        for (expert, lambda) in zip(experts, lambdas) {
            for idx in 0 ..< base.count {
                if rng.nextUnitDouble() >= dropProbability {
                    out[idx] += lambda * (expert[idx] - base[idx]) * rescale
                }
            }
        }
        return out
    }

    public static func mergeDELLA(
        base: [Double],
        experts: [[Double]],
        lambdas: [Double],
        meanDropProbability: Double = 0.5,
        epsilon: Double = 0.15,
        seed: UInt64 = 42
    ) throws(ExpertMergingError) -> [Double] {
        try validateBatch(base: base, experts: experts, lambdas: lambdas)
        guard meanDropProbability.isFinite, meanDropProbability >= 0, meanDropProbability < 1.0 else {
            throw .invalidParameter("DELLA meanDropProbability must be in [0, 1)")
        }
        guard epsilon.isFinite, epsilon >= 0 else {
            throw .invalidParameter("DELLA epsilon must be non-negative")
        }
        let n = base.count
        var rng = DeterministicMergeRNG(seed: seed)
        var out = base
        for (expert, lambda) in zip(experts, lambdas) {
            let delta = (0 ..< n).map { expert[$0] - base[$0] }
            let sortedIndices = delta.indices.sorted { lhs, rhs in
                let a = abs(delta[lhs])
                let b = abs(delta[rhs])
                if a != b { return a < b }
                return lhs < rhs
            }
            var ranks = [Double](repeating: 0.0, count: n)
            let denom = Double(max(n - 1, 1))
            for (rankPos, idx) in sortedIndices.enumerated() {
                ranks[idx] = Double(rankPos) / denom
            }
            for idx in 0 ..< n {
                let p = min(0.99, max(0.0, meanDropProbability + epsilon * (0.5 - ranks[idx])))
                if rng.nextUnitDouble() >= p {
                    out[idx] += lambda * delta[idx] / (1.0 - p)
                }
            }
        }
        return out
    }
}

extension ExpertMergeMathCore {
    public static func projectOrthogonalNullspace(
        deltaMatrix: [Double],
        rows: Int,
        cols: Int,
        orthonormalBasis: [Double],
        basisRank: Int
    ) throws(ExpertMergingError) -> [Double] {
        guard rows > 0, cols > 0, deltaMatrix.count == rows * cols else {
            throw .invalidDimension("deltaMatrix must have \(rows * cols) elements")
        }
        guard basisRank >= 0, orthonormalBasis.count == cols * basisRank else {
            throw .invalidDimension("orthonormalBasis must be cols x basisRank")
        }
        if basisRank == 0 { return deltaMatrix }
        var projected = deltaMatrix
        for r in 0 ..< rows {
            let rowOff = r * cols
            var coeffs = [Double](repeating: 0.0, count: basisRank)
            for k in 0 ..< basisRank {
                var dot = 0.0
                for c in 0 ..< cols {
                    dot += deltaMatrix[rowOff + c] * orthonormalBasis[c * basisRank + k]
                }
                coeffs[k] = dot
            }
            for c in 0 ..< cols {
                var sub = 0.0
                for k in 0 ..< basisRank {
                    sub += coeffs[k] * orthonormalBasis[c * basisRank + k]
                }
                projected[rowOff + c] -= sub
            }
        }
        return projected
    }

    public static func fisherWeightedConsolidate(
        experts: [[Double]],
        fishers: [[Double]],
        epsilon: Double = 1e-8
    ) throws(ExpertMergingError) -> [Double] {
        guard !experts.isEmpty, experts.count == fishers.count else {
            throw .emptyInput("experts and fishers must be non-empty and match in count")
        }
        guard epsilon.isFinite, epsilon > 0 else {
            throw .invalidParameter("epsilon must be positive")
        }
        let n = experts[0].count
        guard n > 0 else { throw .emptyInput("expert weights must be non-empty") }
        var numer = [Double](repeating: 0.0, count: n)
        var denom = [Double](repeating: 0.0, count: n)
        for (weight, fisher) in zip(experts, fishers) {
            guard weight.count == n, fisher.count == n else {
                throw .invalidDimension("all experts and fishers must share identical length \(n)")
            }
            for idx in 0 ..< n {
                guard weight[idx].isFinite, fisher[idx].isFinite, fisher[idx] >= 0 else {
                    throw .nonFiniteValue("fisher weights must be finite and non-negative")
                }
                let f = fisher[idx] + epsilon
                numer[idx] += f * weight[idx]
                denom[idx] += f
            }
        }
        return (0 ..< n).map { numer[$0] / denom[$0] }
    }

    public static func auditInterference(
        base: [Double],
        expertA: [Double],
        expertB: [Double]
    ) throws(ExpertMergingError) -> ExpertMergeInterferenceReport {
        guard !base.isEmpty, expertA.count == base.count, expertB.count == base.count else {
            throw .invalidDimension("audit vectors must be non-empty and match in length")
        }
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        var baseNorm = 0.0
        var conflicts = 0
        var active = 0
        for idx in 0 ..< base.count {
            let da = expertA[idx] - base[idx]
            let db = expertB[idx] - base[idx]
            dot += da * db
            normA += da * da
            normB += db * db
            baseNorm += base[idx] * base[idx]
            if da != 0 || db != 0 {
                active += 1
                if da * db < 0 { conflicts += 1 }
            }
        }
        let cos = (normA > 0 && normB > 0) ? dot / (Foundation.sqrt(normA) * Foundation.sqrt(normB)) : 0.0
        let conflictRate = active > 0 ? Double(conflicts) / Double(active) : 0.0
        let ratio = baseNorm > 0 ? (Foundation.sqrt(normA) + Foundation.sqrt(normB)) / (2.0 * Foundation.sqrt(baseNorm)) : 0.0
        return ExpertMergeInterferenceReport(cosineOverlap: cos, signConflictRate: conflictRate, layerNormRatio: ratio)
    }

    private static func validateBatch(
        base: [Double],
        experts: [[Double]],
        lambdas: [Double]
    ) throws(ExpertMergingError) {
        guard !base.isEmpty, !experts.isEmpty else {
            throw .emptyInput("base and experts must not be empty")
        }
        guard experts.count == lambdas.count else {
            throw .invalidDimension("experts count must match lambdas count")
        }
        guard base.allSatisfy(\.isFinite), lambdas.allSatisfy(\.isFinite) else {
            throw .nonFiniteValue("base and lambdas must be finite")
        }
        for expert in experts {
            guard expert.count == base.count else {
                throw .invalidDimension("expert vector length mismatch")
            }
            guard expert.allSatisfy(\.isFinite) else {
                throw .nonFiniteValue("expert vector contains non-finite values")
            }
        }
    }

    private static func trimTopFraction(_ values: [Double], keepFraction: Double) -> [Double] {
        let k = max(1, Int((Double(values.count) * keepFraction).rounded(.up)))
        if k >= values.count { return values }
        let sortedMags = values.map { abs($0) }.sorted(by: >)
        let threshold = sortedMags[k - 1]
        return values.map { abs($0) >= threshold ? $0 : 0.0 }
    }
}

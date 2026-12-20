import Foundation

public enum LinearAttentionFeatureMap: String, Sendable, Codable, CaseIterable {
    case eluPlusOne = "elu_plus_one"
    case favorPlus = "favor_plus"
}

public struct LinearAttentionConfiguration: Sendable, Codable, Equatable {
    public let hiddenSize: Int
    public let numHeads: Int
    public let featureMap: LinearAttentionFeatureMap
    public let randomFeatures: Int
    public let eps: Float
    public let seed: UInt64

    public init(
        hiddenSize: Int,
        numHeads: Int,
        featureMap: LinearAttentionFeatureMap = .eluPlusOne,
        randomFeatures: Int = 64,
        eps: Float = 1e-6,
        seed: UInt64 = 42
    ) {
        self.hiddenSize = hiddenSize
        self.numHeads = numHeads
        self.featureMap = featureMap
        self.randomFeatures = randomFeatures
        self.eps = eps
        self.seed = seed
    }

    public var headDim: Int {
        numHeads > 0 ? hiddenSize / numHeads : 0
    }

    public var featureDim: Int {
        switch featureMap {
        case .eluPlusOne:
            return headDim
        case .favorPlus:
            return randomFeatures
        }
    }

    @discardableResult
    public func validated() throws(BasaltError) -> Self {
        guard hiddenSize > 0 else {
            throw .modelConfigurationInvalid(
                path: "linear_attention",
                reason: "hiddenSize must be positive, got \(hiddenSize)"
            )
        }
        guard numHeads > 0 else {
            throw .modelConfigurationInvalid(
                path: "linear_attention",
                reason: "numHeads must be positive, got \(numHeads)"
            )
        }
        guard hiddenSize % numHeads == 0 else {
            throw .modelConfigurationInvalid(
                path: "linear_attention",
                reason: "hiddenSize (\(hiddenSize)) must be divisible by numHeads (\(numHeads))"
            )
        }
        guard eps.isFinite, eps > 0 else {
            throw .modelConfigurationInvalid(
                path: "linear_attention",
                reason: "eps must be finite and positive, got \(eps)"
            )
        }
        try validateRandomFeatures()
        return self
    }

    private func validateRandomFeatures() throws(BasaltError) {
        switch featureMap {
        case .favorPlus:
            guard randomFeatures > 0 else {
                throw .modelConfigurationInvalid(
                    path: "linear_attention",
                    reason: "randomFeatures must be positive for favor_plus, got \(randomFeatures)"
                )
            }
        case .eluPlusOne:
            guard randomFeatures >= 0 else {
                throw .modelConfigurationInvalid(
                    path: "linear_attention",
                    reason: "randomFeatures must be non-negative, got \(randomFeatures)"
                )
            }
        }
    }
}

public enum LinearAttentionCore: Sendable {
    public static func orthogonalRandomFeatures(
        numFeatures: Int,
        headDim: Int,
        seed: UInt64
    ) throws(BasaltError) -> [Float] {
        guard numFeatures > 0 else {
            throw .modelConfigurationInvalid(
                path: "linear_attention",
                reason: "numFeatures must be positive, got \(numFeatures)"
            )
        }
        guard headDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "linear_attention",
                reason: "headDim must be positive, got \(headDim)"
            )
        }
        var rng = DeterministicGaussianRNG(seed: seed)
        var matrix: [Float] = []
        matrix.reserveCapacity(numFeatures * headDim)
        var remaining = numFeatures
        while remaining > 0 {
            let blockRows = min(headDim, remaining)
            let orthonormal = orthonormalizeBlock(rows: blockRows, dim: headDim, rng: &rng)
            for row in orthonormal {
                let radius = rng.nextChiNorm(dim: headDim)
                for value in row {
                    matrix.append(Float(value * radius))
                }
            }
            remaining -= blockRows
        }
        return matrix
    }
}

extension LinearAttentionCore {
    private struct DeterministicGaussianRNG {
        private static let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
        private static let mix1: UInt64 = 0xBF58_476D_1CE4_E5B9
        private static let mix2: UInt64 = 0x94D0_49BB_1331_11EB
        private static let invTwoPow53: Double = 1.0 / Double(UInt64(1) << 53)

        private var state: UInt64
        private var spare: Double?

        init(seed: UInt64) {
            self.state = seed
            self.spare = nil
        }

        mutating func nextUInt64() -> UInt64 {
            state &+= Self.gamma
            var z = state
            z = (z ^ (z >> 30)) &* Self.mix1
            z = (z ^ (z >> 27)) &* Self.mix2
            return z ^ (z >> 31)
        }

        mutating func nextUniform() -> Double {
            (Double(nextUInt64() >> 11) + 0.5) * Self.invTwoPow53
        }

        mutating func nextGaussian() -> Double {
            if let cached = spare {
                spare = nil
                return cached
            }
            let u1 = nextUniform()
            let u2 = nextUniform()
            let radius = Foundation.sqrt(-2.0 * Foundation.log(u1))
            let angle = 2.0 * Double.pi * u2
            spare = radius * Foundation.sin(angle)
            return radius * Foundation.cos(angle)
        }

        mutating func nextChiNorm(dim: Int) -> Double {
            var sumSq = 0.0
            for _ in 0 ..< dim {
                let g = nextGaussian()
                sumSq += g * g
            }
            return Foundation.sqrt(sumSq)
        }
    }

    private static func orthonormalizeBlock(
        rows: Int,
        dim: Int,
        rng: inout DeterministicGaussianRNG
    ) -> [[Double]] {
        var basis: [[Double]] = []
        basis.reserveCapacity(rows)
        for _ in 0 ..< rows {
            var candidate = [Double](repeating: 0.0, count: dim)
            for c in 0 ..< dim {
                candidate[c] = rng.nextGaussian()
            }
            let unit = orthogonalUnitVector(candidate, against: basis)
            basis.append(unit)
        }
        return basis
    }

    private static func orthogonalUnitVector(
        _ raw: [Double],
        against basis: [[Double]]
    ) -> [Double] {
        let projected = reorthogonalize(raw, against: basis)
        if let unit = normalized(projected) {
            return unit
        }
        return fallbackUnitVector(dim: raw.count, against: basis)
    }

    private static func reorthogonalize(
        _ vector: [Double],
        against basis: [[Double]]
    ) -> [Double] {
        var current = vector
        for _ in 0 ..< 2 {
            for prev in basis {
                var dot = 0.0
                for i in 0 ..< current.count {
                    dot += current[i] * prev[i]
                }
                for i in 0 ..< current.count {
                    current[i] -= dot * prev[i]
                }
            }
        }
        return current
    }

    private static func normalized(_ vector: [Double]) -> [Double]? {
        var normSq = 0.0
        for value in vector {
            normSq += value * value
        }
        let norm = Foundation.sqrt(normSq)
        guard norm > 1e-12 else { return nil }
        let invNorm = 1.0 / norm
        return vector.map { $0 * invNorm }
    }

    private static func fallbackUnitVector(dim: Int, against basis: [[Double]]) -> [Double] {
        for axis in 0 ..< dim {
            var probe = [Double](repeating: 0.0, count: dim)
            probe[axis] = 1.0
            if let unit = normalized(reorthogonalize(probe, against: basis)) {
                return unit
            }
        }
        var unit = [Double](repeating: 0.0, count: dim)
        unit[0] = 1.0
        return unit
    }
}

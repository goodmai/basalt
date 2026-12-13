import Foundation

public struct LotAGuardConfig: Sendable, Equatable {
    public let maxZScore: Float
    public let maxResidualEnergyRatio: Float
    public let minReferenceStd: Float
    public let allowedCapabilities: Set<String>

    public init(
        maxZScore: Float = 5.0,
        maxResidualEnergyRatio: Float = 0.45,
        minReferenceStd: Float = 1e-5,
        allowedCapabilities: Set<String>
    ) {
        self.maxZScore = max(0.5, maxZScore)
        self.maxResidualEnergyRatio = min(max(0.0, maxResidualEnergyRatio), 1.0)
        self.minReferenceStd = max(1e-7, minReferenceStd)
        self.allowedCapabilities = allowedCapabilities
    }
}

public struct LotAReferenceProfile: Sendable, Equatable {
    public let mean: [Float]
    public let std: [Float]
    public let safeSubspaceBasis: [[Float]]

    public init(mean: [Float], std: [Float], safeSubspaceBasis: [[Float]]) {
        self.mean = mean
        self.std = std
        self.safeSubspaceBasis = safeSubspaceBasis
    }
}

public struct LotAToolObservation: Sendable, Equatable {
    public let toolName: String
    public let observedCapabilities: Set<String>

    public init(toolName: String, observedCapabilities: Set<String>) {
        self.toolName = toolName
        self.observedCapabilities = observedCapabilities
    }
}

public enum LotARejectionReason: Sendable, Equatable {
    case emptyAllowlist
    case unauthorizedCapability(Set<String>)
    case nonFiniteOrInvalidActivation
    case degenerateReferenceProfile
    case activationOutlierDetected(peakZScore: Float)
    case lowRankSubspaceDrift(residualRatio: Float)
}

public enum LotAGuardVerdict: Sendable, Equatable {
    case allowed(peakZScore: Float, residualEnergyRatio: Float)
    case rejected(reason: LotARejectionReason)
}

public enum LotAGuard {
    public static func verify(
        activation: [Float],
        reference: LotAReferenceProfile,
        observation: LotAToolObservation,
        config: LotAGuardConfig
    ) -> LotAGuardVerdict {
        guard !config.allowedCapabilities.isEmpty else {
            return .rejected(reason: .emptyAllowlist)
        }
        let unauthorized = observation.observedCapabilities.subtracting(config.allowedCapabilities)
        if !unauthorized.isEmpty {
            return .rejected(reason: .unauthorizedCapability(unauthorized))
        }
        guard !activation.isEmpty,
              activation.count == reference.mean.count,
              activation.count == reference.std.count,
              activation.allSatisfy(\.isFinite)
        else {
            return .rejected(reason: .nonFiniteOrInvalidActivation)
        }
        guard reference.mean.allSatisfy(\.isFinite),
              reference.std.allSatisfy({ $0.isFinite && $0 >= config.minReferenceStd })
        else {
            return .rejected(reason: .degenerateReferenceProfile)
        }

        let peakZ = computePeakZScore(activation: activation, reference: reference)
        guard peakZ.isFinite else {
            return .rejected(reason: .nonFiniteOrInvalidActivation)
        }
        if peakZ > config.maxZScore {
            return .rejected(reason: .activationOutlierDetected(peakZScore: peakZ))
        }

        guard let residualRatio = computeResidualEnergyRatio(
            activation: activation,
            mean: reference.mean,
            basis: reference.safeSubspaceBasis
        ) else {
            return .rejected(reason: .degenerateReferenceProfile)
        }
        if residualRatio > config.maxResidualEnergyRatio {
            return .rejected(reason: .lowRankSubspaceDrift(residualRatio: residualRatio))
        }

        return .allowed(peakZScore: peakZ, residualEnergyRatio: residualRatio)
    }

    private static func computePeakZScore(
        activation: [Float],
        reference: LotAReferenceProfile
    ) -> Float {
        var peak: Float = 0
        for index in activation.indices {
            let z = abs(activation[index] - reference.mean[index]) / reference.std[index]
            peak = max(peak, z)
        }
        return peak
    }

    private static func computeResidualEnergyRatio(
        activation: [Float],
        mean: [Float],
        basis: [[Float]]
    ) -> Float? {
        let dim = activation.count
        var centered = Array(repeating: 0.0, count: dim)
        var totalEnergy = 0.0
        for index in 0 ..< dim {
            let diff = Double(activation[index] - mean[index])
            centered[index] = diff
            totalEnergy += diff * diff
        }
        guard totalEnergy > 1e-12 else { return 0.0 }
        guard !basis.isEmpty else { return 0.0 }

        var projectedEnergy = 0.0
        for vec in basis {
            guard vec.count == dim, vec.allSatisfy(\.isFinite) else { return nil }
            var dot = 0.0
            var normSq = 0.0
            for index in 0 ..< dim {
                let b = Double(vec[index])
                dot += centered[index] * b
                normSq += b * b
            }
            guard normSq > 1e-12 else { return nil }
            projectedEnergy += (dot * dot) / normSq
        }
        let residual = max(0.0, totalEnergy - projectedEnergy)
        return Float(min(1.0, residual / totalEnergy))
    }
}

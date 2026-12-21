import Foundation

public enum GANObjectiveKind: String, Sendable, Codable, Equatable, CaseIterable {
    case nonSaturatingBCE
    case hinge
    case wasserstein
}

public struct GANTrainingConfiguration: Sendable, Codable, Equatable {
    public var latentDim: Int
    public var dataDim: Int
    public var hiddenDim: Int
    public var objective: GANObjectiveKind
    public var discriminatorSteps: Int
    public var r1PenaltyWeight: Float
    public var generatorLR: Float
    public var discriminatorLR: Float

    public init(
        latentDim: Int,
        dataDim: Int,
        hiddenDim: Int,
        objective: GANObjectiveKind = .nonSaturatingBCE,
        discriminatorSteps: Int = 1,
        r1PenaltyWeight: Float = 0.0
    ) {
        self.latentDim = latentDim
        self.dataDim = dataDim
        self.hiddenDim = hiddenDim
        self.objective = objective
        self.discriminatorSteps = discriminatorSteps
        self.r1PenaltyWeight = r1PenaltyWeight
        self.generatorLR = 2e-4
        self.discriminatorLR = 2e-4
    }

    public func withLearningRates(
        generator: Float,
        discriminator: Float
    ) -> GANTrainingConfiguration {
        var copy = self
        copy.generatorLR = generator
        copy.discriminatorLR = discriminator
        return copy
    }

    public func validated() throws(BasaltError) -> GANTrainingConfiguration {
        guard latentDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "gan",
                reason: "latentDim must be positive, got \(latentDim)"
            )
        }
        guard dataDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "gan",
                reason: "dataDim must be positive, got \(dataDim)"
            )
        }
        guard hiddenDim > 0 else {
            throw .modelConfigurationInvalid(
                path: "gan",
                reason: "hiddenDim must be positive, got \(hiddenDim)"
            )
        }
        guard discriminatorSteps >= 1 else {
            throw .modelConfigurationInvalid(
                path: "gan",
                reason: "discriminatorSteps must be at least 1, got \(discriminatorSteps)"
            )
        }
        guard r1PenaltyWeight.isFinite, r1PenaltyWeight >= 0 else {
            throw .modelConfigurationInvalid(
                path: "gan",
                reason: "r1PenaltyWeight must be finite and non-negative, got \(r1PenaltyWeight)"
            )
        }
        guard generatorLR.isFinite, generatorLR > 0 else {
            throw .modelConfigurationInvalid(
                path: "gan",
                reason: "generatorLR must be finite and positive, got \(generatorLR)"
            )
        }
        guard discriminatorLR.isFinite, discriminatorLR > 0 else {
            throw .modelConfigurationInvalid(
                path: "gan",
                reason: "discriminatorLR must be finite and positive, got \(discriminatorLR)"
            )
        }
        return self
    }
}

public struct GANStepMetrics: Sendable, Codable, Equatable {
    public let discriminatorLoss: Float
    public let generatorLoss: Float
    public let realScoreMean: Float
    public let fakeScoreMean: Float
    public let r1Penalty: Float

    public init(
        discriminatorLoss: Float,
        generatorLoss: Float,
        realScoreMean: Float,
        fakeScoreMean: Float,
        r1Penalty: Float
    ) {
        self.discriminatorLoss = discriminatorLoss
        self.generatorLoss = generatorLoss
        self.realScoreMean = realScoreMean
        self.fakeScoreMean = fakeScoreMean
        self.r1Penalty = r1Penalty
    }
}

public enum GANLossReference: Sendable {
    public static func softplus(_ x: Double) -> Double {
        Swift.max(x, 0.0) + Foundation.log1p(Foundation.exp(-Swift.abs(x)))
    }

    public static func discriminatorLossReference(
        realLogits: [Double],
        fakeLogits: [Double],
        objective: GANObjectiveKind
    ) throws(BasaltError) -> Double {
        try validateLogits(realLogits, label: "realLogits")
        try validateLogits(fakeLogits, label: "fakeLogits")
        let realCount = Double(realLogits.count)
        let fakeCount = Double(fakeLogits.count)
        switch objective {
        case .nonSaturatingBCE:
            var realSum = 0.0
            for logit in realLogits {
                realSum += softplus(-logit)
            }
            var fakeSum = 0.0
            for logit in fakeLogits {
                fakeSum += softplus(logit)
            }
            return realSum / realCount + fakeSum / fakeCount
        case .hinge:
            var realSum = 0.0
            for logit in realLogits {
                realSum += Swift.max(0.0, 1.0 - logit)
            }
            var fakeSum = 0.0
            for logit in fakeLogits {
                fakeSum += Swift.max(0.0, 1.0 + logit)
            }
            return realSum / realCount + fakeSum / fakeCount
        case .wasserstein:
            var realSum = 0.0
            for logit in realLogits {
                realSum += logit
            }
            var fakeSum = 0.0
            for logit in fakeLogits {
                fakeSum += logit
            }
            return fakeSum / fakeCount - realSum / realCount
        }
    }

    public static func generatorLossReference(
        fakeLogits: [Double],
        objective: GANObjectiveKind
    ) throws(BasaltError) -> Double {
        try validateLogits(fakeLogits, label: "fakeLogits")
        let fakeCount = Double(fakeLogits.count)
        switch objective {
        case .nonSaturatingBCE:
            var sum = 0.0
            for logit in fakeLogits {
                sum += softplus(-logit)
            }
            return sum / fakeCount
        case .hinge, .wasserstein:
            var sum = 0.0
            for logit in fakeLogits {
                sum += logit
            }
            return -(sum / fakeCount)
        }
    }

    private static func validateLogits(
        _ logits: [Double],
        label: String
    ) throws(BasaltError) {
        guard !logits.isEmpty else {
            throw .invalidRequestStructure(details: "gan: \(label) must not be empty")
        }
        for value in logits where !value.isFinite {
            throw .invalidRequestStructure(details: "gan: \(label) contains non-finite value")
        }
    }
}

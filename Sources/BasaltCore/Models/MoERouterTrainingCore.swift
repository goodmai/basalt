import Foundation

public enum MoERouterScoringKind: String, Sendable, Codable, Equatable {
    case softmax
    case sigmoidNormalized = "sigmoid_normalized"
}

public enum MoERouterBalancingMode: Sendable, Codable, Equatable {
    case switchAuxiliaryLoss(alpha: Float)
    case lossFreeBias(updateRate: Float)
    case hybrid(alpha: Float, updateRate: Float)

    public var auxiliaryLossAlpha: Float {
        switch self {
        case .switchAuxiliaryLoss(let alpha), .hybrid(let alpha, _):
            alpha
        case .lossFreeBias:
            0
        }
    }

    public var biasUpdateRate: Float {
        switch self {
        case .lossFreeBias(let updateRate), .hybrid(_, let updateRate):
            updateRate
        case .switchAuxiliaryLoss:
            0
        }
    }
}

public struct MoERouterTrainingConfiguration: Sendable, Codable, Equatable {
    public var hiddenSize: Int
    public var numExperts: Int
    public var topK: Int
    public var scoring: MoERouterScoringKind
    public var balancing: MoERouterBalancingMode
    public var routeScale: Float
    public var latentDim: Int?

    public init(
        hiddenSize: Int,
        numExperts: Int,
        topK: Int,
        scoring: MoERouterScoringKind = .sigmoidNormalized,
        balancing: MoERouterBalancingMode = .lossFreeBias(updateRate: 1e-3),
        latentDim: Int? = nil
    ) {
        self.hiddenSize = hiddenSize
        self.numExperts = numExperts
        self.topK = topK
        self.scoring = scoring
        self.balancing = balancing
        self.routeScale = 1.0
        self.latentDim = latentDim
    }

    public init(_ configure: (inout Self) -> Void) {
        self.hiddenSize = 64
        self.numExperts = 8
        self.topK = 2
        self.scoring = .sigmoidNormalized
        self.balancing = .lossFreeBias(updateRate: 1e-3)
        self.routeScale = 1.0
        self.latentDim = nil
        configure(&self)
    }

    public func withRouteScale(_ routeScale: Float) -> Self {
        var copy = self
        copy.routeScale = routeScale
        return copy
    }

    @discardableResult
    public func validated(path: String = "moe_router_training") throws(BasaltError) -> Self {
        try validateDimensions(path: path)
        try validateBalancing(path: path)
        return self
    }

    private func validateDimensions(path: String) throws(BasaltError) {
        guard hiddenSize > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "hiddenSize must be positive, got \(hiddenSize)"
            )
        }
        guard numExperts > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "numExperts must be positive, got \(numExperts)"
            )
        }
        guard topK > 0, topK <= numExperts else {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "topK must be in 1...\(numExperts), got \(topK)"
            )
        }
        guard routeScale.isFinite, routeScale > 0 else {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "routeScale must be finite and positive, got \(routeScale)"
            )
        }
        if let latentDim, latentDim <= 0 {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "latentDim must be positive when set, got \(latentDim)"
            )
        }
    }

    private func validateBalancing(path: String) throws(BasaltError) {
        switch balancing {
        case .switchAuxiliaryLoss(let alpha):
            guard alpha.isFinite, alpha >= 0 else {
                throw BasaltError.modelConfigurationInvalid(
                    path: path,
                    reason: "switchAuxiliaryLoss alpha must be finite and non-negative, got \(alpha)"
                )
            }
        case .lossFreeBias(let updateRate):
            guard updateRate.isFinite, updateRate >= 0 else {
                throw BasaltError.modelConfigurationInvalid(
                    path: path,
                    reason: "lossFreeBias updateRate must be finite and non-negative, got \(updateRate)"
                )
            }
        case .hybrid(let alpha, let updateRate):
            guard alpha.isFinite, alpha >= 0, updateRate.isFinite, updateRate >= 0 else {
                throw BasaltError.modelConfigurationInvalid(
                    path: path,
                    reason: "hybrid alpha and updateRate must be finite and non-negative"
                )
            }
        }
    }
}

public enum MoERouterTrainingCore: Sendable {
    public static func switchAuxiliaryLoss(
        expertTokenFractions: [Double],
        expertMeanProbabilities: [Double],
        numExperts: Int
    ) throws(BasaltError) -> Double {
        guard numExperts > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "switchAuxiliaryLoss: numExperts must be positive, got \(numExperts)"
            )
        }
        guard expertTokenFractions.count == numExperts, expertMeanProbabilities.count == numExperts else {
            throw BasaltError.invalidRequestStructure(
                details: "switchAuxiliaryLoss: fraction and probability arrays must each have count \(numExperts)"
            )
        }
        var dotProduct = 0.0
        for index in 0 ..< numExperts {
            let fraction = expertTokenFractions[index]
            let probability = expertMeanProbabilities[index]
            guard fraction.isFinite, fraction >= 0, probability.isFinite, probability >= 0 else {
                throw BasaltError.invalidRequestStructure(
                    details: "switchAuxiliaryLoss: fractions and probabilities must be finite and non-negative"
                )
            }
            dotProduct += fraction * probability
        }
        return Double(numExperts) * dotProduct
    }

    public static func lossFreeBiasUpdate(
        currentBias: [Float],
        expertLoads: [Int],
        updateRate: Float,
        zeroCenter: Bool = false
    ) throws(BasaltError) -> [Float] {
        guard !currentBias.isEmpty, currentBias.count == expertLoads.count else {
            throw BasaltError.invalidRequestStructure(
                details: "lossFreeBiasUpdate: currentBias and expertLoads must be non-empty and match in length"
            )
        }
        guard updateRate.isFinite, updateRate >= 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "lossFreeBiasUpdate: updateRate must be finite and non-negative, got \(updateRate)"
            )
        }
        var totalLoad = 0
        for index in 0 ..< expertLoads.count {
            guard currentBias[index].isFinite else {
                throw BasaltError.invalidRequestStructure(
                    details: "lossFreeBiasUpdate: currentBias contains non-finite value"
                )
            }
            guard expertLoads[index] >= 0 else {
                throw BasaltError.invalidRequestStructure(
                    details: "lossFreeBiasUpdate: expertLoads must be non-negative"
                )
            }
            totalLoad += expertLoads[index]
        }
        let expertCount = expertLoads.count
        let meanLoad = Double(totalLoad) / Double(expertCount)
        let gamma = Double(updateRate)
        var updated = [Double](repeating: 0.0, count: expertCount)
        var sum = 0.0
        for index in 0 ..< expertCount {
            let error = meanLoad - Double(expertLoads[index])
            let stepSign: Double = error > 0 ? 1.0 : (error < 0 ? -1.0 : 0.0)
            let nextValue = Double(currentBias[index]) + gamma * stepSign
            updated[index] = nextValue
            sum += nextValue
        }
        if zeroCenter {
            let drift = sum / Double(expertCount)
            for index in 0 ..< expertCount {
                updated[index] -= drift
            }
        }
        return updated.map(Float.init)
    }

    public static func expertTokenFractions(expertLoads: [Int]) -> [Double] {
        guard !expertLoads.isEmpty else { return [] }
        var total = 0
        for load in expertLoads {
            guard load >= 0 else { return [] }
            total += load
        }
        guard total > 0 else {
            return [Double](repeating: 0.0, count: expertLoads.count)
        }
        let denom = Double(total)
        var fractions: [Double] = []
        fractions.reserveCapacity(expertLoads.count)
        for load in expertLoads {
            fractions.append(Double(load) / denom)
        }
        return fractions
    }

    public static func loadImbalanceRatio(expertLoads: [Int]) -> Double {
        guard !expertLoads.isEmpty else { return 1.0 }
        var total = 0
        var peak = 0
        for load in expertLoads {
            guard load >= 0 else { return .nan }
            total += load
            if load > peak { peak = load }
        }
        guard total > 0 else { return 1.0 }
        let meanLoad = Double(total) / Double(expertLoads.count)
        return Double(peak) / meanLoad
    }
}

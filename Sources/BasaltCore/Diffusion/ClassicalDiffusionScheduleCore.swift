import Foundation

public enum BetaScheduleKind: String, Sendable, Codable, CaseIterable {
    case linear
    case cosine
}

public struct DDPMSchedule: Sendable, Codable, Equatable {
    public let numTrainTimesteps: Int
    public let betaStart: Float
    public let betaEnd: Float
    public let kind: BetaScheduleKind

    public init(
        numTrainTimesteps: Int = 1_000,
        betaStart: Float = 0.0001,
        betaEnd: Float = 0.02,
        kind: BetaScheduleKind = .linear
    ) {
        self.numTrainTimesteps = numTrainTimesteps
        self.betaStart = betaStart
        self.betaEnd = betaEnd
        self.kind = kind
    }

    public var betas: [Float] {
        guard numTrainTimesteps > 0 else { return [] }
        switch kind {
        case .linear:
            return Self.linearBetas(
                count: numTrainTimesteps,
                start: betaStart,
                end: betaEnd
            )
        case .cosine:
            return Self.cosineBetas(count: numTrainTimesteps)
        }
    }

    public var alphas: [Float] {
        betas.map { Float(1.0 - Double($0)) }
    }

    public var alphasCumprod: [Float] {
        let stepAlphas = alphas
        var result: [Float] = []
        result.reserveCapacity(stepAlphas.count)
        var product = 1.0
        for alpha in stepAlphas {
            product *= Double(alpha)
            result.append(Float(product))
        }
        return result
    }

    public func validated() throws(BasaltError) -> Self {
        guard numTrainTimesteps >= 1 else {
            throw .invalidRequestStructure(
                details: "DDPMSchedule numTrainTimesteps must be >= 1, got \(numTrainTimesteps)"
            )
        }
        guard betaStart.isFinite, betaEnd.isFinite else {
            throw .invalidRequestStructure(
                details: "DDPMSchedule betaStart and betaEnd must be finite"
            )
        }
        guard betaStart > 0, betaEnd > 0, betaStart < 1, betaEnd < 1 else {
            throw .invalidRequestStructure(
                details: "DDPMSchedule betaStart and betaEnd must lie in (0, 1)"
            )
        }
        guard betaStart <= betaEnd else {
            throw .invalidRequestStructure(
                details: "DDPMSchedule betaStart (\(betaStart)) must be <= betaEnd (\(betaEnd))"
            )
        }
        let cumprod = alphasCumprod
        guard cumprod.count == numTrainTimesteps else {
            throw .invalidRequestStructure(
                details: "DDPMSchedule alphasCumprod length mismatch"
            )
        }
        var previous = Float.infinity
        for value in cumprod {
            guard value.isFinite, value > 0, value <= 1, value < previous else {
                throw .invalidRequestStructure(
                    details: "DDPMSchedule alphasCumprod must be strictly decreasing in (0, 1]"
                )
            }
            previous = value
        }
        return self
    }

    public func ddimTimesteps(inferenceSteps: Int) -> [Int] {
        guard numTrainTimesteps > 0, inferenceSteps > 0 else { return [] }
        let count = min(inferenceSteps, numTrainTimesteps)
        if count == 1 {
            return [numTrainTimesteps - 1]
        }
        var timesteps: [Int] = []
        timesteps.reserveCapacity(count)
        let maxIndex = Double(numTrainTimesteps - 1)
        let denominator = Double(count - 1)
        for index in 0 ..< count {
            let progress = Double(count - 1 - index) / denominator
            timesteps.append(Int((maxIndex * progress).rounded()))
        }
        return timesteps
    }

    private static func linearBetas(count: Int, start: Float, end: Float) -> [Float] {
        if count == 1 {
            return [start]
        }
        var result: [Float] = []
        result.reserveCapacity(count)
        let lo = Double(start)
        let span = Double(end) - lo
        let denom = Double(count - 1)
        for index in 0 ..< count {
            let beta = lo + span * (Double(index) / denom)
            result.append(Float(beta))
        }
        return result
    }

    private static func cosineBetas(count: Int) -> [Float] {
        var result: [Float] = []
        result.reserveCapacity(count)
        let total = Double(count)
        for index in 0 ..< count {
            let a1 = cosineAlphaBar(fraction: Double(index) / total)
            let a2 = cosineAlphaBar(fraction: Double(index + 1) / total)
            let raw = a1 > 0 ? 1.0 - (a2 / a1) : 0.999
            let clipped = min(max(raw, 1e-6), 0.999)
            result.append(Float(clipped))
        }
        return result
    }

    private static func cosineAlphaBar(fraction: Double) -> Double {
        let offset = 0.008
        let angle = ((fraction + offset) / (1.0 + offset)) * (Double.pi * 0.5)
        let cosine = Foundation.cos(angle)
        return cosine * cosine
    }
}

public struct EDMSchedule: Sendable, Codable, Equatable {
    public let sigmaMin: Float
    public let sigmaMax: Float
    public let sigmaData: Float
    public let rho: Float

    public init(
        sigmaMin: Float = 0.002,
        sigmaMax: Float = 80.0,
        sigmaData: Float = 0.5,
        rho: Float = 7.0
    ) {
        self.sigmaMin = sigmaMin
        self.sigmaMax = sigmaMax
        self.sigmaData = sigmaData
        self.rho = rho
    }

    public func validated() throws(BasaltError) -> Self {
        guard sigmaMin.isFinite, sigmaMax.isFinite, sigmaData.isFinite, rho.isFinite else {
            throw .invalidRequestStructure(details: "EDMSchedule parameters must be finite")
        }
        guard sigmaMin > 0, sigmaMax > sigmaMin else {
            throw .invalidRequestStructure(
                details: "EDMSchedule requires 0 < sigmaMin (\(sigmaMin)) < sigmaMax (\(sigmaMax))"
            )
        }
        guard sigmaData > 0, rho > 0 else {
            throw .invalidRequestStructure(
                details: "EDMSchedule requires sigmaData > 0 and rho > 0"
            )
        }
        return self
    }

    public func sigmas(steps: Int) -> [Float] {
        guard steps > 0 else { return [] }
        if steps == 1 {
            return [sigmaMax, 0.0]
        }
        let invRho = 1.0 / Double(rho)
        let maxRoot = Foundation.pow(Double(sigmaMax), invRho)
        let minRoot = Foundation.pow(Double(sigmaMin), invRho)
        let denom = Double(steps - 1)
        var result: [Float] = []
        result.reserveCapacity(steps + 1)
        for index in 0 ..< steps {
            let root = maxRoot + (Double(index) / denom) * (minRoot - maxRoot)
            result.append(Float(Foundation.pow(root, Double(rho))))
        }
        result.append(0.0)
        return result
    }

    public func preconditioning(
        sigma: Float
    ) -> (cSkip: Float, cOut: Float, cIn: Float, cNoise: Float) {
        let s = max(Double(sigma), 0.0)
        let sd = Double(sigmaData)
        let denomSq = s * s + sd * sd
        let denom = denomSq.squareRoot()
        let cSkip = (sd * sd) / denomSq
        let cOut = (s * sd) / denom
        let cIn = 1.0 / denom
        let cNoise = 0.25 * Foundation.log(max(s, Double(Float.leastNormalMagnitude)))
        return (Float(cSkip), Float(cOut), Float(cIn), Float(cNoise))
    }
}

public enum ScoreSDEKind: String, Sendable, Codable, CaseIterable {
    case variancePreserving
    case varianceExploding

    public func drift(
        xScale: Float,
        t: Float = 0.5,
        betaMin: Float = 0.1,
        betaMax: Float = 20.0
    ) -> Float {
        switch self {
        case .variancePreserving:
            let clampedT = min(max(Double(t), 0.0), 1.0)
            let beta = Double(betaMin) + clampedT * Double(betaMax - betaMin)
            return Float(-0.5 * beta * Double(xScale))
        case .varianceExploding:
            return 0.0
        }
    }

    public func diffusion(
        t: Float,
        betaMin: Float = 0.1,
        betaMax: Float = 20.0,
        sigmaMin: Float = 0.01,
        sigmaMax: Float = 50.0
    ) -> Float {
        let clampedT = min(max(Double(t), 0.0), 1.0)
        switch self {
        case .variancePreserving:
            let beta = max(Double(betaMin) + clampedT * Double(betaMax - betaMin), 0.0)
            return Float(beta.squareRoot())
        case .varianceExploding:
            let sMin = max(Double(sigmaMin), 1e-12)
            let sMax = max(Double(sigmaMax), sMin)
            let ratio = sMax / sMin
            let sigma = sMin * Foundation.pow(ratio, clampedT)
            let logRatio = max(Foundation.log(ratio), 0.0)
            return Float(sigma * (2.0 * logRatio).squareRoot())
        }
    }
}

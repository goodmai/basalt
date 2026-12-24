import Foundation

public enum TernaryAndDiTError: Error, Sendable, Equatable, LocalizedError {
    case emptyInput(label: String)
    case countMismatch(label: String, expected: Int, actual: Int)
    case nonFiniteValue(label: String, index: Int)
    case invalidTimestepDelta(dt: Double)
    case invalidScaleCandidates
    case invalidConfig(reason: String)
    case unsupportedDType(detail: String)

    public var errorDescription: String? {
        switch self {
        case .emptyInput(let label):
            "Frontier2027 PTQ: \(label) must not be empty"
        case .countMismatch(let label, let expected, let actual):
            "Frontier2027 PTQ: \(label) count mismatch (expected \(expected), got \(actual))"
        case .nonFiniteValue(let label, let index):
            "Frontier2027 PTQ: non-finite value in \(label) at index \(index)"
        case .invalidTimestepDelta(let dt):
            "Frontier2027 PTQ: timestep delta must be finite and positive (got \(dt))"
        case .invalidScaleCandidates:
            "Frontier2027 PTQ: candidate scales must be non-empty, finite, and positive"
        case .invalidConfig(let reason):
            "Frontier2027 PTQ: invalid configuration (\(reason))"
        case .unsupportedDType(let detail):
            "Frontier2027 PTQ: unsupported dtype (\(detail))"
        }
    }
}

public struct HypernetTernaryWeights: Sendable, Codable, Equatable {
    public var scaleWeight: Double
    public var bias: Double
    public var scaleFloor: Double
    public var steClipThreshold: Double

    public init(
        scaleWeight: Double = 0.0,
        bias: Double = 0.0,
        scaleFloor: Double = 0.0,
        steClipThreshold: Double = 1.0
    ) {
        self.scaleWeight = scaleWeight
        self.bias = bias
        self.scaleFloor = scaleFloor
        self.steClipThreshold = steClipThreshold
    }

    public func validate() throws(TernaryAndDiTError) {
        guard scaleWeight.isFinite, bias.isFinite else {
            throw .invalidConfig(reason: "hypernet parameters must be finite")
        }
        guard scaleFloor.isFinite, scaleFloor >= 0.0 else {
            throw .invalidConfig(reason: "scaleFloor must be finite and non-negative")
        }
        guard steClipThreshold.isFinite, steClipThreshold > 0.0 else {
            throw .invalidConfig(reason: "steClipThreshold must be finite and positive")
        }
    }
}

public struct HypernetTernaryResult: Sendable, Equatable {
    public let codes: [Int8]
    public let threshold: Double
    public let scale: Double
    public let dequantized: [Double]

    public init(codes: [Int8], threshold: Double, scale: Double, dequantized: [Double]) {
        self.codes = codes
        self.threshold = threshold
        self.scale = scale
        self.dequantized = dequantized
    }
}

public enum HypernetTernaryCore {
    public static func softplus(_ x: Double) -> Double {
        if x > 20.0 { return x }
        if x < -20.0 { return Foundation.exp(x) }
        return Foundation.log1p(Foundation.exp(x))
    }

    public static func predictThreshold(
        weights: [Double],
        hypernet: HypernetTernaryWeights = .init()
    ) throws(TernaryAndDiTError) -> Double {
        try hypernet.validate()
        try validateFiniteArray(weights, label: "weights")
        var absSum = 0.0
        for w in weights {
            absSum += Swift.abs(w)
        }
        let meanAbs = absSum / Double(weights.count)
        guard meanAbs.isFinite else {
            throw .nonFiniteValue(label: "meanAbs", index: 0)
        }
        if meanAbs == 0.0 { return 0.0 }
        let gate = Swift.max(hypernet.scaleFloor, softplus(hypernet.scaleWeight * meanAbs + hypernet.bias))
        let threshold = meanAbs * gate
        guard threshold.isFinite else {
            throw .nonFiniteValue(label: "threshold", index: 0)
        }
        return threshold
    }

    public static func quantize(
        weights: [Double],
        hypernet: HypernetTernaryWeights = .init()
    ) throws(TernaryAndDiTError) -> HypernetTernaryResult {
        let threshold = try predictThreshold(weights: weights, hypernet: hypernet)
        var codes = [Int8](repeating: 0, count: weights.count)
        var selectedAbsSum = 0.0
        var nonZeroCount = 0
        for i in weights.indices {
            let w = weights[i]
            if w > threshold {
                codes[i] = 1
                selectedAbsSum += w
                nonZeroCount += 1
            } else if w < -threshold {
                codes[i] = -1
                selectedAbsSum += -w
                nonZeroCount += 1
            }
        }
        if nonZeroCount == 0 {
            return HypernetTernaryResult(
                codes: codes,
                threshold: threshold,
                scale: 0.0,
                dequantized: [Double](repeating: 0.0, count: weights.count)
            )
        }
        let scale = selectedAbsSum / Double(nonZeroCount)
        guard scale.isFinite else {
            throw .nonFiniteValue(label: "scale", index: 0)
        }
        var dequantized = [Double](repeating: 0.0, count: weights.count)
        for i in codes.indices where codes[i] != 0 {
            dequantized[i] = Double(codes[i]) * scale
        }
        return HypernetTernaryResult(
            codes: codes,
            threshold: threshold,
            scale: scale,
            dequantized: dequantized
        )
    }

    public static func steBackward(
        upstreamGrad: [Double],
        weights: [Double],
        clipThreshold: Double = 1.0
    ) throws(TernaryAndDiTError) -> [Double] {
        guard clipThreshold.isFinite, clipThreshold > 0.0 else {
            throw .invalidConfig(reason: "clipThreshold must be finite and positive")
        }
        try validateFiniteArray(weights, label: "weights")
        try validateFiniteArray(upstreamGrad, label: "upstreamGrad")
        guard upstreamGrad.count == weights.count else {
            throw .countMismatch(label: "upstreamGrad", expected: weights.count, actual: upstreamGrad.count)
        }
        var out = [Double](repeating: 0.0, count: weights.count)
        for i in weights.indices where Swift.abs(weights[i]) <= clipThreshold {
            out[i] = upstreamGrad[i]
        }
        return out
    }

    fileprivate static func validateFiniteArray(_ values: [Double], label: String) throws(TernaryAndDiTError) {
        if values.isEmpty { throw .emptyInput(label: label) }
        for i in values.indices where !values[i].isFinite {
            throw .nonFiniteValue(label: label, index: i)
        }
    }
}

public struct TangentVDiTConfig: Sendable, Codable, Equatable {
    public var dt: Double
    public var mseWeight: Double
    public var cosineWeight: Double

    public init(dt: Double = 1e-2, mseWeight: Double = 1.0, cosineWeight: Double = 0.5) {
        self.dt = dt
        self.mseWeight = mseWeight
        self.cosineWeight = cosineWeight
    }

    public func validate() throws(TernaryAndDiTError) {
        guard dt.isFinite, dt > 0.0 else {
            throw .invalidTimestepDelta(dt: dt)
        }
        guard mseWeight.isFinite, mseWeight >= 0.0, cosineWeight.isFinite, cosineWeight >= 0.0 else {
            throw .invalidConfig(reason: "loss weights must be finite and non-negative")
        }
    }
}

public struct TangentTrajectoryPair: Sendable, Equatable {
    public let current: [Double]
    public let next: [Double]

    public init(current: [Double], next: [Double]) {
        self.current = current
        self.next = next
    }
}

public struct TangentVDiTScore: Sendable, Equatable {
    public let velocityMSE: Double
    public let tangentMSE: Double
    public let cosineSimilarity: Double
    public let combinedLoss: Double

    public init(velocityMSE: Double, tangentMSE: Double, cosineSimilarity: Double, combinedLoss: Double) {
        self.velocityMSE = velocityMSE
        self.tangentMSE = tangentMSE
        self.cosineSimilarity = cosineSimilarity
        self.combinedLoss = combinedLoss
    }
}

public struct TangentVDiTScaleChoice: Sendable, Equatable {
    public let scale: Double
    public let score: TangentVDiTScore
    public let candidateIndex: Int

    public init(scale: Double, score: TangentVDiTScore, candidateIndex: Int) {
        self.scale = scale
        self.score = score
        self.candidateIndex = candidateIndex
    }
}

public enum TangentVDiTCore {
    public static func evaluate(
        reference: TangentTrajectoryPair,
        quantized: TangentTrajectoryPair,
        config: TangentVDiTConfig = .init()
    ) throws(TernaryAndDiTError) -> TangentVDiTScore {
        try config.validate()
        let count = try validatePairs(reference: reference, quantized: quantized)
        var velErrSum = 0.0
        var tanErrSum = 0.0
        var dot = 0.0
        var refNormSq = 0.0
        var quantNormSq = 0.0
        for i in 0 ..< count {
            let vDiff = quantized.current[i] - reference.current[i]
            velErrSum += vDiff * vDiff
            let rTan = (reference.next[i] - reference.current[i]) / config.dt
            let qTan = (quantized.next[i] - quantized.current[i]) / config.dt
            let tDiff = qTan - rTan
            tanErrSum += tDiff * tDiff
            dot += rTan * qTan
            refNormSq += rTan * rTan
            quantNormSq += qTan * qTan
        }
        let velocityMSE = velErrSum / Double(count)
        let tangentMSE = tanErrSum / Double(count)
        let cosine = computeCosine(dot: dot, refNormSq: refNormSq, quantNormSq: quantNormSq)
        let combined = config.mseWeight * tangentMSE + config.cosineWeight * (1.0 - cosine)
        guard velocityMSE.isFinite, tangentMSE.isFinite, cosine.isFinite, combined.isFinite else {
            throw .nonFiniteValue(label: "tangentScore", index: 0)
        }
        return TangentVDiTScore(
            velocityMSE: velocityMSE,
            tangentMSE: tangentMSE,
            cosineSimilarity: cosine,
            combinedLoss: combined
        )
    }

    public static func isBetter(
        _ lhs: (scale: Double, score: TangentVDiTScore),
        than rhs: (scale: Double, score: TangentVDiTScore)
    ) -> Bool {
        if lhs.score.combinedLoss != rhs.score.combinedLoss {
            return lhs.score.combinedLoss < rhs.score.combinedLoss
        }
        return lhs.scale < rhs.scale
    }

    public static func selectOptimalScale(
        candidates: [(scale: Double, score: TangentVDiTScore)]
    ) throws(TernaryAndDiTError) -> TangentVDiTScaleChoice {
        guard !candidates.isEmpty else { throw .invalidScaleCandidates }
        for candidate in candidates {
            guard candidate.scale.isFinite, candidate.scale > 0.0,
                  candidate.score.combinedLoss.isFinite else {
                throw .invalidScaleCandidates
            }
        }
        var bestIdx = 0
        for idx in 1 ..< candidates.count {
            if isBetter(candidates[idx], than: candidates[bestIdx]) {
                bestIdx = idx
            }
        }
        let best = candidates[bestIdx]
        return TangentVDiTScaleChoice(scale: best.scale, score: best.score, candidateIndex: bestIdx)
    }

    private static func validatePairs(
        reference: TangentTrajectoryPair,
        quantized: TangentTrajectoryPair
    ) throws(TernaryAndDiTError) -> Int {
        try HypernetTernaryCore.validateFiniteArray(reference.current, label: "reference.current")
        try HypernetTernaryCore.validateFiniteArray(reference.next, label: "reference.next")
        try HypernetTernaryCore.validateFiniteArray(quantized.current, label: "quantized.current")
        try HypernetTernaryCore.validateFiniteArray(quantized.next, label: "quantized.next")
        let count = reference.current.count
        guard reference.next.count == count else {
            throw .countMismatch(label: "reference.next", expected: count, actual: reference.next.count)
        }
        guard quantized.current.count == count else {
            throw .countMismatch(label: "quantized.current", expected: count, actual: quantized.current.count)
        }
        guard quantized.next.count == count else {
            throw .countMismatch(label: "quantized.next", expected: count, actual: quantized.next.count)
        }
        return count
    }

    private static func computeCosine(dot: Double, refNormSq: Double, quantNormSq: Double) -> Double {
        let refNorm = Foundation.sqrt(refNormSq)
        let quantNorm = Foundation.sqrt(quantNormSq)
        if refNorm == 0.0 && quantNorm == 0.0 { return 1.0 }
        if refNorm == 0.0 || quantNorm == 0.0 { return 0.0 }
        return Swift.min(Swift.max(dot / (refNorm * quantNorm), -1.0), 1.0)
    }
}

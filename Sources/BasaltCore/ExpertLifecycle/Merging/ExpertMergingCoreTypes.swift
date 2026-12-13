import Foundation

public enum ExpertMergingError: Error, Sendable, Equatable {
    case invalidDimension(String)
    case nonFiniteValue(String)
    case emptyInput(String)
    case invalidParameter(String)
    case duplicateBucket(String)
    case missingRequiredBucket(String)
    case convergenceFailure(String)
}

public enum TrainedScaleRouterFunction: String, Sendable, Codable, Equatable {
    case softmax
    case sigmoid
}

public enum ExpertMergeTrainedScalePolicy: Sendable, Codable, Equatable {
    case keepRaw
    case renormalize(routedScale: Float)

    private enum CodingKeys: String, CodingKey {
        case kind
        case routedScale = "routed_scale"
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try container.decode(String.self, forKey: .kind)
        switch kind {
        case "keep_raw":
            self = .keepRaw
        case "renormalize":
            let scale = try container.decodeIfPresent(Float.self, forKey: .routedScale) ?? 1.0
            guard scale.isFinite, scale > 0 else {
                throw DecodingError.dataCorruptedError(
                    forKey: .routedScale, in: container, debugDescription: "routed_scale must be finite and positive")
            }
            self = .renormalize(routedScale: scale)
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .kind, in: container, debugDescription: "unknown ExpertMergeTrainedScalePolicy kind \(kind)")
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case .keepRaw:
            try container.encode("keep_raw", forKey: .kind)
        case .renormalize(let routedScale):
            try container.encode("renormalize", forKey: .kind)
            try container.encode(routedScale, forKey: .routedScale)
        }
    }
}

public struct TrainedScaleRoutingResult: Sendable, Equatable {
    public let gates: [Double]
    public let indices: [Int]
    public let gateMass: Double
}

public struct TrainedScaleRule: Sendable, Codable, Equatable {
    public let scoreFunction: TrainedScaleRouterFunction
    public let policy: ExpertMergeTrainedScalePolicy
    public let topK: Int

    public init(
        scoreFunction: TrainedScaleRouterFunction = .softmax,
        policy: ExpertMergeTrainedScalePolicy = .renormalize(routedScale: 1.0),
        topK: Int = 2
    ) throws(ExpertMergingError) {
        guard topK > 0 else {
            throw .invalidParameter("topK must be positive, got \(topK)")
        }
        if case .renormalize(let scale) = policy {
            guard scale.isFinite, scale > 0 else {
                throw .invalidParameter("routedScale must be finite and positive")
            }
        }
        self.scoreFunction = scoreFunction
        self.policy = policy
        self.topK = topK
    }

    public static func qwen3Standard(topK: Int = 2) throws(ExpertMergingError) -> TrainedScaleRule {
        try TrainedScaleRule(scoreFunction: .softmax, policy: .renormalize(routedScale: 1.0), topK: topK)
    }

    public static func unnormalizedRaw(topK: Int = 2) throws(ExpertMergingError) -> TrainedScaleRule {
        try TrainedScaleRule(scoreFunction: .softmax, policy: .keepRaw, topK: topK)
    }

    public static func sigmoidScaled(topK: Int = 2, routedScale: Float = 2.446) throws(ExpertMergingError) -> TrainedScaleRule {
        try TrainedScaleRule(scoreFunction: .sigmoid, policy: .renormalize(routedScale: routedScale), topK: topK)
    }

    public func routeToken(
        logits: [Double],
        retainedIndices: [Int]? = nil
    ) throws(ExpertMergingError) -> TrainedScaleRoutingResult {
        guard !logits.isEmpty else { throw .emptyInput("router logits must not be empty") }
        guard logits.allSatisfy(\.isFinite) else { throw .nonFiniteValue("router logits contain non-finite values") }
        let fullScores = computeFullScores(logits)
        let activeIndices = retainedIndices ?? Array(logits.indices)
        guard activeIndices.count >= topK else {
            throw .invalidParameter("retained expert count \(activeIndices.count) < topK \(topK)")
        }
        var candidates: [(index: Int, score: Double)] = []
        candidates.reserveCapacity(activeIndices.count)
        for idx in activeIndices {
            guard idx >= 0, idx < logits.count else {
                throw .invalidParameter("retained index \(idx) out of bounds 0..<\(logits.count)")
            }
            candidates.append((idx, fullScores[idx]))
        }
        candidates.sort { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            return lhs.index < rhs.index
        }
        let chosen = candidates.prefix(topK)
        let rawValues = chosen.map(\.score)
        let rawIndices = chosen.map(\.index)
        let gates = applyScalePolicy(rawValues)
        return TrainedScaleRoutingResult(gates: gates, indices: rawIndices, gateMass: gates.reduce(0, +))
    }

    private func computeFullScores(_ logits: [Double]) -> [Double] {
        switch scoreFunction {
        case .softmax:
            let maxVal = logits.max() ?? 0.0
            let exps = logits.map { Foundation.exp($0 - maxVal) }
            let denom = max(exps.reduce(0, +), 1e-20)
            return exps.map { $0 / denom }
        case .sigmoid:
            return logits.map { val in
                if val >= 0 {
                    return 1.0 / (1.0 + Foundation.exp(-val))
                }
                let e = Foundation.exp(val)
                return e / (1.0 + e)
            }
        }
    }

    private func applyScalePolicy(_ topValues: [Double]) -> [Double] {
        switch policy {
        case .keepRaw:
            return topValues
        case .renormalize(let routedScale):
            let sum = topValues.reduce(0, +)
            let denom = sum + 1e-20
            let scale = Double(routedScale)
            return topValues.map { scale * ($0 / denom) }
        }
    }
}

public enum ExpertMergeMethod: String, Sendable, Codable, Equatable {
    case linear
    case ties
    case dare
    case della
    case orthogonalNullspace = "orthogonal_nullspace"
    case theseus
    case harc
}

public struct ExpertMergeInterferenceReport: Sendable, Codable, Equatable {
    public let cosineOverlap: Double
    public let signConflictRate: Double
    public let layerNormRatio: Double

    public init(cosineOverlap: Double, signConflictRate: Double, layerNormRatio: Double) {
        self.cosineOverlap = cosineOverlap
        self.signConflictRate = signConflictRate
        self.layerNormRatio = layerNormRatio
    }
}

public struct DonorPortabilityAuditResult: Sendable, Codable, Equatable {
    public let trueDonorGain: Double
    public let wrongTaskDonorGain: Double
    public let portabilityDelta: Double
    public let passed: Bool

    public init(trueDonorGain: Double, wrongTaskDonorGain: Double, minMargin: Double = 0.0) {
        self.trueDonorGain = trueDonorGain
        self.wrongTaskDonorGain = wrongTaskDonorGain
        let delta = trueDonorGain - wrongTaskDonorGain
        self.portabilityDelta = delta
        self.passed = trueDonorGain.isFinite && wrongTaskDonorGain.isFinite && delta > minMargin
    }
}

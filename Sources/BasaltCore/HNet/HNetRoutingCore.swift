import Foundation

public struct HNetBoundaryDecision: Sendable, Equatable, Codable {
    public let probabilities: [Float]
    public let hardMask: [Bool]
    public let chunkIndices: [Int]
    public let compressionRatio: Double

    public init(
        probabilities: [Float],
        hardMask: [Bool],
        chunkIndices: [Int],
        compressionRatio: Double
    ) {
        self.probabilities = probabilities
        self.hardMask = hardMask
        self.chunkIndices = chunkIndices
        self.compressionRatio = compressionRatio
    }
}

public enum HNetRoutingCore: Sendable {
    public static let protectedWeightTokens: [String] = [
        "routing_module.",
        "routing_module",
        "q_proj_layer",
        "k_proj_layer",
        "residual_proj",
        "in_proj_ba",
        "dt_proj",
    ]

    public static func computeBoundaryDecision(
        cosineSimilarities: [Float],
        forceFirstBoundary: Bool = true
    ) -> HNetBoundaryDecision {
        guard !cosineSimilarities.isEmpty else {
            return HNetBoundaryDecision(
                probabilities: [],
                hardMask: [],
                chunkIndices: [],
                compressionRatio: 1.0
            )
        }
        var probabilities: [Float] = []
        var hardMask: [Bool] = []
        var chunkIndices: [Int] = []
        probabilities.reserveCapacity(cosineSimilarities.count)
        hardMask.reserveCapacity(cosineSimilarities.count)
        for index in 0 ..< cosineSimilarities.count {
            let prob: Float
            if index == 0, forceFirstBoundary {
                prob = 1.0
            } else {
                let raw = cosineSimilarities[index]
                let clamped = raw.isFinite ? Swift.max(-1.0, Swift.min(1.0, raw)) : -1.0
                prob = Swift.max(0.0, Swift.min(1.0, 0.5 * (1.0 - clamped)))
            }
            let isBoundary = prob >= 0.5
            probabilities.append(prob)
            hardMask.append(isBoundary)
            if isBoundary {
                chunkIndices.append(index)
            }
        }
        let ratio = chunkIndices.isEmpty
            ? Double(cosineSimilarities.count)
            : Double(cosineSimilarities.count) / Double(chunkIndices.count)
        return HNetBoundaryDecision(
            probabilities: probabilities,
            hardMask: hardMask,
            chunkIndices: chunkIndices,
            compressionRatio: ratio
        )
    }

    package static func isSupportedRatio(_ ratio: Double) -> Bool {
        ratio > 1 && ratio <= Double(Float.greatestFiniteMagnitude)
    }

    public static func computeRatioLoss(
        probabilities: [Float],
        hardMask: [Bool],
        targetRatio: Double
    ) -> Double {
        guard !probabilities.isEmpty,
              probabilities.count == hardMask.count,
              targetRatio.isFinite,
              targetRatio > 1.0
        else {
            return 0.0
        }
        let count = Double(probabilities.count)
        let boundaryFraction = Double(hardMask.reduce(0) { $0 + ($1 ? 1 : 0) }) / count
        let avgProbability = probabilities.reduce(0.0) { $0 + Double($1) } / count
        let n = targetRatio
        return (n / (n - 1.0)) * ((n - 1.0) * boundaryFraction * avgProbability + (1.0 - boundaryFraction) * (1.0 - avgProbability))
    }

    public static func isProtectedHNetWeightKey(
        _ key: String,
        extraSubstrings: [String] = []
    ) -> Bool {
        let lower = key.lowercased()
        for token in protectedWeightTokens {
            if lower.contains(token.lowercased()) {
                return true
            }
        }
        for token in extraSubstrings where !token.isEmpty {
            if lower.contains(token.lowercased()) {
                return true
            }
        }
        return false
    }

    public static func chunkAssignmentIndices(hardMask: [Bool]) -> [Int] {
        var result: [Int] = []
        result.reserveCapacity(hardMask.count)
        var current = -1
        for isBoundary in hardMask {
            if isBoundary {
                current += 1
            }
            result.append(current)
        }
        return result
    }

    public static func emaSmooth1D(
        selectedValues: [Float],
        probabilities: [Float],
        initialState: Float = 0.0
    ) -> (smoothed: [Float], finalState: Float) {
        let count = Swift.min(selectedValues.count, probabilities.count)
        guard count > 0 else {
            return ([], initialState)
        }
        var output: [Float] = []
        output.reserveCapacity(count)
        var state = initialState
        for idx in 0 ..< count {
            let p = probabilities[idx]
            state = p * selectedValues[idx] + (1.0 - p) * state
            output.append(state)
        }
        return (output, state)
    }
}

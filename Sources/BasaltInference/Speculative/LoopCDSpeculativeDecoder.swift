import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct LoopCDConfig: Codable, Equatable, Sendable {
    public enum ReferencePass: String, Codable, Equatable, Sendable {
        case first
        case penultimate
    }

    public var alpha: Float
    public var plausibilityBeta: Float
    public var excludeThinkingBlocks: Bool
    public var referencePass: ReferencePass
    public var poolReleaseInterval: Int

    public init(
        alpha: Float = 0.5,
        plausibilityBeta: Float = 0.1,
        excludeThinkingBlocks: Bool = true,
        referencePass: ReferencePass = .first,
        poolReleaseInterval: Int = 1
    ) {
        self.alpha = max(0, alpha)
        self.plausibilityBeta = min(max(plausibilityBeta, 0), 1)
        self.excludeThinkingBlocks = excludeThinkingBlocks
        self.referencePass = referencePass
        self.poolReleaseInterval = max(1, poolReleaseInterval)
    }

    public static let standard = LoopCDConfig()
    public static let greedyParity = LoopCDConfig(alpha: 0.0, plausibilityBeta: 0.0, excludeThinkingBlocks: true)
}

public struct LoopCDThinkingState: Sendable, Equatable {
    public private(set) var isInsideThinking: Bool
    public private(set) var thinkingTokensObserved: Int = 0
    public private(set) var answerTokensObserved: Int = 0
    private var tailBuffer: String = ""
    private let maxMarkerLength: Int

    public init(startsInsideThinking: Bool = false) {
        self.isInsideThinking = startsInsideThinking
        let markers = MLXInferenceEngine.thinkingOpeners + MLXInferenceEngine.thinkingClosers
        self.maxMarkerLength = max(16, markers.map(\.count).max() ?? 16)
    }

    public mutating func observe(tokenText: String) {
        if isInsideThinking {
            thinkingTokensObserved += 1
        } else {
            answerTokensObserved += 1
        }
        guard !tokenText.isEmpty else { return }
        tailBuffer.append(tokenText)
        advanceMarkers()
        if tailBuffer.count > maxMarkerLength * 2 {
            tailBuffer = String(tailBuffer.suffix(maxMarkerLength))
        }
    }

    private mutating func advanceMarkers() {
        while true {
            let markers = isInsideThinking ? MLXInferenceEngine.thinkingClosers : MLXInferenceEngine.thinkingOpeners
            guard let found = MLXInferenceEngine.firstMarker(markers, in: tailBuffer) else {
                return
            }
            tailBuffer = String(tailBuffer[found.upperBound...])
            isInsideThinking.toggle()
        }
    }
}

public enum LoopCDContrastiveDecoder {
    public static func contrastLogits(
        strong: MLXArray,
        weak: MLXArray,
        config: LoopCDConfig,
        isInsideThinking: Bool
    ) -> MLXArray {
        guard config.alpha > 0, !(config.excludeThinkingBlocks && isInsideThinking) else {
            return strong
        }
        let s32 = strong.asType(.float32)
        let w32 = weak.asType(.float32)
        let shifted = s32 + MLXArray(config.alpha) * (s32 - w32)
        guard config.plausibilityBeta > 0 else {
            return shifted.asType(strong.dtype)
        }
        let probs = MLX.softmax(s32, axis: -1)
        let peak = probs.max(axis: -1, keepDims: true)
        let plausible = probs .>= (peak * MLXArray(config.plausibilityBeta))
        let negInf = MLXArray(-Float.infinity)
        return MLX.which(plausible, shifted, negInf).asType(strong.dtype)
    }

    public static func verifyGreedyBlock(
        draftTokens: [Int],
        strongLogits: MLXArray,
        weakLogits: MLXArray,
        config: LoopCDConfig,
        thinkingState: inout LoopCDThinkingState,
        decodeToken: (Int) -> String
    ) -> DFlashVerificationResult {
        autoreleasepool {
            let sRows = strongLogits.ndim == 3 ? strongLogits[0] : strongLogits
            let wRows = weakLogits.ndim == 3 ? weakLogits[0] : weakLogits
            let limit = min(draftTokens.count, max(0, min(sRows.dim(0), wRows.dim(0)) - 1))

            var accepted = 0
            var emitted: [Int] = []
            emitted.reserveCapacity(limit + 1)

            for index in 0 ..< limit {
                let token = greedyToken(
                    strongRow: sRows[index],
                    weakRow: wRows[index],
                    config: config,
                    isInsideThinking: thinkingState.isInsideThinking
                )
                emitted.append(token)
                thinkingState.observe(tokenText: decodeToken(token))
                if token == draftTokens[index] {
                    accepted += 1
                } else {
                    return DFlashVerificationResult(
                        acceptedDraftCount: accepted,
                        emittedTokens: emitted,
                        cacheTrimCount: max(0, draftTokens.count - accepted)
                    )
                }
            }

            if accepted == limit, limit < min(sRows.dim(0), wRows.dim(0)) {
                let bonus = greedyToken(
                    strongRow: sRows[limit],
                    weakRow: wRows[limit],
                    config: config,
                    isInsideThinking: thinkingState.isInsideThinking
                )
                emitted.append(bonus)
                thinkingState.observe(tokenText: decodeToken(bonus))
            }

            return DFlashVerificationResult(
                acceptedDraftCount: accepted,
                emittedTokens: emitted,
                cacheTrimCount: max(0, draftTokens.count - accepted)
            )
        }
    }

    private static func greedyToken(
        strongRow: MLXArray,
        weakRow: MLXArray,
        config: LoopCDConfig,
        isInsideThinking: Bool
    ) -> Int {
        let adjusted = contrastLogits(
            strong: strongRow,
            weak: weakRow,
            config: config,
            isInsideThinking: isInsideThinking
        )
        let idx = MLX.argMax(adjusted, axis: -1)
        eval(idx)
        return Int(idx.item(Int32.self))
    }
}

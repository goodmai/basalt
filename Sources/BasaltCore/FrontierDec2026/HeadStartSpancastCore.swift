import Foundation

public struct HeadStartConfig: Sendable, Equatable {
    public let draftWidth: Int
    public let minConfidenceToWarmStart: Float
    public let intermediateLayerIndex: Int

    public init(
        draftWidth: Int = 8,
        minConfidenceToWarmStart: Float = 0.55,
        intermediateLayerIndex: Int = 8
    ) {
        self.draftWidth = max(1, draftWidth)
        self.minConfidenceToWarmStart = min(max(0, minConfidenceToWarmStart), 1.0)
        self.intermediateLayerIndex = max(0, intermediateLayerIndex)
    }
}

public struct HeadStartPrediction: Sendable, Equatable {
    public let shouldWarmStart: Bool
    public let predictedAcceptedPrefix: Int
    public let confidence: Float

    public init(shouldWarmStart: Bool, predictedAcceptedPrefix: Int, confidence: Float) {
        self.shouldWarmStart = shouldWarmStart
        self.predictedAcceptedPrefix = predictedAcceptedPrefix
        self.confidence = confidence
    }
}

public struct HeadStartResolution: Sendable, Equatable {
    public let warmStartHit: Bool
    public let committedAcceptedCount: Int
    public let discardedSpeculativeDrafts: Int

    public init(
        warmStartHit: Bool,
        committedAcceptedCount: Int,
        discardedSpeculativeDrafts: Int
    ) {
        self.warmStartHit = warmStartHit
        self.committedAcceptedCount = committedAcceptedCount
        self.discardedSpeculativeDrafts = discardedSpeculativeDrafts
    }
}

public enum HeadStartScheduler {
    public static func predictWarmStart(
        intermediateTokenConfidences: [Float],
        config: HeadStartConfig = HeadStartConfig()
    ) -> HeadStartPrediction {
        guard !intermediateTokenConfidences.isEmpty else {
            return HeadStartPrediction(shouldWarmStart: false, predictedAcceptedPrefix: 0, confidence: 0)
        }
        let width = min(intermediateTokenConfidences.count, config.draftWidth)
        var accepted = 0
        var sumConfidence: Float = 0
        for index in 0 ..< width {
            let conf = intermediateTokenConfidences[index]
            guard conf.isFinite else {
                return HeadStartPrediction(shouldWarmStart: false, predictedAcceptedPrefix: 0, confidence: 0)
            }
            if conf >= config.minConfidenceToWarmStart {
                accepted += 1
                sumConfidence += min(max(conf, 0), 1)
            } else {
                break
            }
        }
        guard accepted > 0 else {
            return HeadStartPrediction(shouldWarmStart: false, predictedAcceptedPrefix: 0, confidence: 0)
        }
        let avgConf = sumConfidence / Float(accepted)
        return HeadStartPrediction(
            shouldWarmStart: true,
            predictedAcceptedPrefix: accepted,
            confidence: avgConf
        )
    }

    public static func resolveVerification(
        prediction: HeadStartPrediction,
        actualAcceptedPrefix: Int
    ) -> HeadStartResolution {
        let safeActual = max(0, actualAcceptedPrefix)
        guard prediction.shouldWarmStart else {
            return HeadStartResolution(
                warmStartHit: false,
                committedAcceptedCount: safeActual,
                discardedSpeculativeDrafts: 0
            )
        }
        let hit = safeActual == prediction.predictedAcceptedPrefix
        return HeadStartResolution(
            warmStartHit: hit,
            committedAcceptedCount: safeActual,
            discardedSpeculativeDrafts: hit ? 0 : 1
        )
    }
}

public struct SpancastSpanMatch: Sendable, Equatable {
    public let anchorIndex: Int
    public let continuationTokens: [Int32]
    public let score: Float

    public init(anchorIndex: Int, continuationTokens: [Int32], score: Float) {
        self.anchorIndex = anchorIndex
        self.continuationTokens = continuationTokens
        self.score = score
    }
}

public struct SpancastTreePlan: Sendable, Equatable {
    public let branches: [SpancastSpanMatch]
    public let totalDraftTokens: Int

    public init(branches: [SpancastSpanMatch], totalDraftTokens: Int) {
        self.branches = branches
        self.totalDraftTokens = totalDraftTokens
    }
}

public enum SpancastTreePlanner {
    public static func planTwoLevelTree(
        prefixTokens: [Int32],
        ngramLength: Int = 3,
        spanLength: Int = 4,
        maxBranches: Int = 4
    ) -> SpancastTreePlan {
        let n = max(1, ngramLength)
        let span = max(1, spanLength)
        let branchCap = max(1, maxBranches)
        guard prefixTokens.count > n else {
            return SpancastTreePlan(branches: [], totalDraftTokens: 0)
        }
        let needleStart = prefixTokens.count - n
        let needle = prefixTokens[needleStart ..< prefixTokens.count]
        var matches: [SpancastSpanMatch] = []
        var seenContinuations: Set<[Int32]> = []
        var cursor = needleStart - 1
        while cursor >= 0 {
            if prefixTokens[cursor ..< (cursor + n)].elementsEqual(needle) {
                let contStart = cursor + n
                let contEnd = min(prefixTokens.count, contStart + span)
                if contStart < contEnd {
                    let continuation = Array(prefixTokens[contStart ..< contEnd])
                    if seenContinuations.insert(continuation).inserted {
                        let recency = Float(cursor + 1) / Float(needleStart)
                        matches.append(SpancastSpanMatch(
                            anchorIndex: cursor,
                            continuationTokens: continuation,
                            score: recency
                        ))
                        if matches.count >= branchCap { break }
                    }
                }
            }
            cursor -= 1
        }
        let total = matches.reduce(0) { $0 + $1.continuationTokens.count }
        return SpancastTreePlan(branches: matches, totalDraftTokens: total)
    }
}

import Foundation

public enum GlimmerBenchmarkEngine: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case basalt
    case llamaCpp = "llama.cpp"
    case magnitude
    case strata

    public static let requiredCompetitors: [GlimmerBenchmarkEngine] = [.llamaCpp, .magnitude, .strata]
}

public enum GlimmerRunOrder: String, Sendable, Codable, Equatable, Hashable {
    case basaltFirst = "A-B"
    case competitorFirst = "B-A"
}

public struct GlimmerEngineRunSample: Sendable, Codable, Equatable {
    public let decodeTokPerSec, prefillTokPerSec, ttftMs: Double
    public let prefillComputeMs: Double?
    public let nonFiniteCount: Int
    public let silentFallback: Bool

    public init(
        decodeTokPerSec: Double, prefillTokPerSec: Double, ttftMs: Double,
        prefillComputeMs: Double? = nil, nonFiniteCount: Int = 0, silentFallback: Bool = false
    ) {
        self.decodeTokPerSec = decodeTokPerSec; self.prefillTokPerSec = prefillTokPerSec
        self.ttftMs = ttftMs; self.prefillComputeMs = prefillComputeMs
        self.nonFiniteCount = nonFiniteCount; self.silentFallback = silentFallback
    }

    public static func fromTimings(
        decodeTokPerSec: Double, uncachedPromptTokens: Int, prefillComputeMs: Double,
        ttftMs: Double, nonFiniteCount: Int = 0, silentFallback: Bool = false
    ) -> GlimmerEngineRunSample? {
        guard decodeTokPerSec.isFinite, decodeTokPerSec > 0, uncachedPromptTokens > 0,
              prefillComputeMs.isFinite, prefillComputeMs > 0,
              ttftMs.isFinite, ttftMs >= prefillComputeMs, nonFiniteCount >= 0
        else { return nil }
        let prefillTokPerSec = Double(uncachedPromptTokens) / (prefillComputeMs / 1000.0)
        guard prefillTokPerSec.isFinite, prefillTokPerSec > 0 else { return nil }
        return GlimmerEngineRunSample(
            decodeTokPerSec: decodeTokPerSec, prefillTokPerSec: prefillTokPerSec, ttftMs: ttftMs,
            prefillComputeMs: prefillComputeMs, nonFiniteCount: nonFiniteCount, silentFallback: silentFallback
        )
    }

    public var hasValidTelemetrySeparation: Bool {
        let valid = decodeTokPerSec.isFinite && decodeTokPerSec > 0 && prefillTokPerSec.isFinite
            && prefillTokPerSec > 0 && ttftMs.isFinite && ttftMs > 0 && nonFiniteCount >= 0
        guard valid else { return false }
        if let prefillMs = prefillComputeMs { return prefillMs.isFinite && prefillMs > 0 && ttftMs >= prefillMs }
        return true
    }
}

public struct GlimmerPairedABRound: Sendable, Codable, Equatable {
    public let roundIndex: Int
    public let order: GlimmerRunOrder
    public let basalt, competitor: GlimmerEngineRunSample

    public init(roundIndex: Int, order: GlimmerRunOrder, basalt: GlimmerEngineRunSample, competitor: GlimmerEngineRunSample) {
        self.roundIndex = roundIndex; self.order = order; self.basalt = basalt; self.competitor = competitor
    }
}

public struct GlimmerBootstrapRatioCI: Sendable, Codable, Equatable {
    public let pointEstimate, lowerBound95, upperBound95: Double
    public let draws, pairCount: Int
    public let seed: UInt64

    public init(pointEstimate: Double, lowerBound95: Double, upperBound95: Double, draws: Int, seed: UInt64, pairCount: Int) {
        self.pointEstimate = pointEstimate; self.lowerBound95 = lowerBound95; self.upperBound95 = upperBound95
        self.draws = draws; self.seed = seed; self.pairCount = pairCount
    }

    public var strictlyExceedsUnity: Bool {
        pointEstimate.isFinite && pointEstimate > 1 && lowerBound95.isFinite && lowerBound95 > 1
            && upperBound95.isFinite && upperBound95 >= lowerBound95
    }

    public static func pairedRatioCI(ratios: [Double], draws: Int = 2_000, seed: UInt64 = 42) -> GlimmerBootstrapRatioCI? {
        guard ratios.count >= 2, (100 ... 20_000).contains(draws), ratios.allSatisfy({ $0.isFinite && $0 > 0 }) else { return nil }
        let logRatios = ratios.map { Foundation.log($0) }
        let n = logRatios.count
        let denom = Double(n)
        var state = seed
        var estimates: [Double] = []
        estimates.reserveCapacity(draws)
        for _ in 0 ..< draws {
            var sum = 0.0
            for _ in 0 ..< n {
                state &+= 0x9e3779b97f4a7c15
                var z = (state ^ (state >> 30)) &* 0xbf58476d1ce4e5b9
                z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
                sum += logRatios[Int((z ^ (z >> 31)) % UInt64(n))]
            }
            estimates.append(Foundation.exp(sum / denom))
        }
        let estimate = Foundation.exp(logRatios.reduce(0.0, +) / denom)
        guard estimate.isFinite, estimates.allSatisfy({ $0.isFinite && $0 > 0 }) else { return nil }
        estimates.sort()
        return GlimmerBootstrapRatioCI(
            pointEstimate: estimate,
            lowerBound95: estimates[Int(Double(draws - 1) * 0.025)],
            upperBound95: estimates[Int(Double(draws - 1) * 0.975)],
            draws: draws, seed: seed, pairCount: n
        )
    }
}

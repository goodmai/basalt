import Foundation

public struct SafeRouteMoEConfig: Sendable, Equatable {
    public let safetyExpertIndices: [Int]
    public let threatScoreThreshold: Float
    public let minRouterEntropy: Float
    public let coldExpertSpikeMultiplier: Float
    public let coldExpertBaselineMaxRate: Float

    public init(
        safetyExpertIndices: [Int],
        threatScoreThreshold: Float = 0.65,
        minRouterEntropy: Float = 0.05,
        coldExpertSpikeMultiplier: Float = 8.0,
        coldExpertBaselineMaxRate: Float = 0.005
    ) {
        self.safetyExpertIndices = safetyExpertIndices
        self.threatScoreThreshold = threatScoreThreshold
        self.minRouterEntropy = max(0, minRouterEntropy)
        self.coldExpertSpikeMultiplier = max(1.0, coldExpertSpikeMultiplier)
        self.coldExpertBaselineMaxRate = max(0, coldExpertBaselineMaxRate)
    }
}

public enum SafeRouteMoEBlockReason: Sendable, Equatable {
    case emptyOrNonFiniteLogits
    case invalidSafetyExpertConfiguration
    case nonFiniteThreatSignals
    case routerEntropyCollapse
    case coldExpertBeaconAnomaly(expertIndex: Int)
}

public enum SafeRouteMoEDecision: Sendable, Equatable {
    case routeNominal(selectedExperts: [Int], entropy: Float)
    case overrideToSafetyExperts(safetyExperts: [Int], peakThreatScore: Float)
    case failClosedBlock(reason: SafeRouteMoEBlockReason)
}

public enum SafeRouteMoEGuard {
    public static func evaluate(
        routerLogits: [Float],
        topK: Int,
        spatialThreatScores: [Float],
        calibrationHitRates: [Float]? = nil,
        config: SafeRouteMoEConfig
    ) -> SafeRouteMoEDecision {
        guard !routerLogits.isEmpty, topK > 0, routerLogits.allSatisfy(\.isFinite) else {
            return .failClosedBlock(reason: .emptyOrNonFiniteLogits)
        }
        guard !config.safetyExpertIndices.isEmpty,
              config.safetyExpertIndices.allSatisfy({ $0 >= 0 && $0 < routerLogits.count })
        else {
            return .failClosedBlock(reason: .invalidSafetyExpertConfiguration)
        }
        guard !spatialThreatScores.isEmpty, spatialThreatScores.allSatisfy(\.isFinite) else {
            return .failClosedBlock(reason: .nonFiniteThreatSignals)
        }

        let probs = softmax(routerLogits)
        let entropy = shannonEntropy(probs)
        guard entropy.isFinite else {
            return .failClosedBlock(reason: .emptyOrNonFiniteLogits)
        }

        let peakThreat = spatialThreatScores.max() ?? 0
        if peakThreat >= config.threatScoreThreshold {
            let overrideSet = Array(config.safetyExpertIndices.prefix(max(1, topK)))
            return .overrideToSafetyExperts(safetyExperts: overrideSet, peakThreatScore: peakThreat)
        }

        let selected = selectTopKIndices(logits: routerLogits, k: min(topK, routerLogits.count))
        if let rates = calibrationHitRates {
            if let anomalous = detectColdBeacon(
                selected: selected,
                probs: probs,
                calibrationRates: rates,
                config: config
            ) {
                return .failClosedBlock(reason: .coldExpertBeaconAnomaly(expertIndex: anomalous))
            }
        }

        if routerLogits.count > 1, entropy < config.minRouterEntropy {
            return .failClosedBlock(reason: .routerEntropyCollapse)
        }

        return .routeNominal(selectedExperts: selected, entropy: entropy)
    }

    private static func detectColdBeacon(
        selected: [Int],
        probs: [Float],
        calibrationRates: [Float],
        config: SafeRouteMoEConfig
    ) -> Int? {
        guard calibrationRates.count == probs.count else { return nil }
        let safetySet = Set(config.safetyExpertIndices)
        for idx in selected where !safetySet.contains(idx) {
            let baseRate = calibrationRates[idx]
            guard baseRate.isFinite else { return idx }
            if baseRate <= config.coldExpertBaselineMaxRate {
                let floorRate = max(baseRate, 1e-4)
                if probs[idx] >= floorRate * config.coldExpertSpikeMultiplier, probs[idx] > 0.2 {
                    return idx
                }
            }
        }
        return nil
    }

    private static func selectTopKIndices(logits: [Float], k: Int) -> [Int] {
        var pairs = logits.enumerated().map { (index: $0.offset, value: $0.element) }
        pairs.sort { lhs, rhs in
            if lhs.value != rhs.value { return lhs.value > rhs.value }
            return lhs.index < rhs.index
        }
        return pairs.prefix(k).map(\.index)
    }

    private static func softmax(_ logits: [Float]) -> [Float] {
        let maxVal = logits.max() ?? 0
        var exps: [Double] = []
        exps.reserveCapacity(logits.count)
        var sum = 0.0
        for val in logits {
            let e = exp(Double(val - maxVal))
            exps.append(e)
            sum += e
        }
        guard sum > 0, sum.isFinite else { return Array(repeating: 0, count: logits.count) }
        return exps.map { Float($0 / sum) }
    }

    private static func shannonEntropy(_ probs: [Float]) -> Float {
        var h = 0.0
        for p in probs where p > 0 {
            h -= Double(p) * log(Double(p))
        }
        return Float(h)
    }
}

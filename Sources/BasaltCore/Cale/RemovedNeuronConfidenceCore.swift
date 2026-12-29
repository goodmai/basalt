import Foundation

public struct RemovedNeuronLayerProbe: Sendable, Codable, Equatable {
    public var layerIndex: Int
    public var keptEnergy: Double
    public var removedEnergy: Double
    public var routerEntropy: Double?

    public init(layerIndex: Int, keptEnergy: Double, removedEnergy: Double, routerEntropy: Double? = nil) {
        self.layerIndex = layerIndex
        self.keptEnergy = keptEnergy
        self.removedEnergy = removedEnergy
        self.routerEntropy = routerEntropy
    }

    public var isValid: Bool {
        guard layerIndex >= 0, keptEnergy.isFinite, keptEnergy >= 0.0,
              removedEnergy.isFinite, removedEnergy >= 0.0 else { return false }
        return routerEntropy.map { $0.isFinite && $0 >= 0.0 } ?? true
    }

    enum CodingKeys: String, CodingKey {
        case layerIndex = "layer_index", keptEnergy = "kept_energy"
        case removedEnergy = "removed_energy", routerEntropy = "router_entropy"
    }
}

public struct RemovedNeuronSensorConfig: Sendable, Codable, Equatable {
    public static let defaultThreshold = 0.25
    public static let defaultEpsilon = 1e-12
    public static let defaultMinValidLayers = 1
    public static let `default` = RemovedNeuronSensorConfig(unchecked: defaultThreshold, defaultMinValidLayers, [:], defaultEpsilon)

    public let abstentionLeakageThreshold: Double
    public let minValidLayers: Int
    public let layerWeights: [Int: Double]
    public let epsilon: Double

    private init(unchecked threshold: Double, _ minValidLayers: Int, _ layerWeights: [Int: Double], _ epsilon: Double) {
        self.abstentionLeakageThreshold = threshold
        self.minValidLayers = minValidLayers
        self.layerWeights = layerWeights
        self.epsilon = epsilon
    }

    public init(
        abstentionLeakageThreshold: Double = Self.defaultThreshold,
        minValidLayers: Int = Self.defaultMinValidLayers,
        layerWeights: [Int: Double] = [:],
        epsilon: Double = Self.defaultEpsilon
    ) throws(BasaltError) {
        guard abstentionLeakageThreshold.isFinite, abstentionLeakageThreshold >= 0.0, abstentionLeakageThreshold <= 1.0 else {
            throw .invalidRequestStructure(details: "cale-m1f: abstentionLeakageThreshold must be finite and in [0, 1]")
        }
        guard minValidLayers >= 1 else { throw .invalidRequestStructure(details: "cale-m1f: minValidLayers must be at least 1") }
        guard epsilon.isFinite, epsilon > 0.0 else { throw .invalidRequestStructure(details: "cale-m1f: epsilon must be finite and > 0") }
        for (layer, weight) in layerWeights {
            guard layer >= 0, weight.isFinite, weight >= 0.0 else {
                throw .invalidRequestStructure(details: "cale-m1f: layerWeights keys must be >= 0 and weights finite and >= 0")
            }
        }
        self.abstentionLeakageThreshold = abstentionLeakageThreshold
        self.minValidLayers = minValidLayers
        self.layerWeights = layerWeights
        self.epsilon = epsilon
    }

    public func weight(forLayer layerIndex: Int) -> Double { layerWeights[layerIndex] ?? 1.0 }

    public static func earlyMidLayerWeights(
        totalLayers: Int, earlyWeight: Double = 2.0, midWeight: Double = 1.5, lateWeight: Double = 0.5
    ) throws(BasaltError) -> [Int: Double] {
        guard totalLayers >= 1, totalLayers <= CaleCheckpointManifestCore.maxLayerCount else {
            throw .invalidRequestStructure(
                details: "cale-m1f: totalLayers must be in 1...\(CaleCheckpointManifestCore.maxLayerCount)"
            )
        }
        guard earlyWeight.isFinite, earlyWeight >= 0.0, midWeight.isFinite, midWeight >= 0.0,
              lateWeight.isFinite, lateWeight >= 0.0 else {
            throw .invalidRequestStructure(details: "cale-m1f: layer emphasis weights must be finite and non-negative")
        }
        let earlyEnd = (totalLayers + 2) / 3
        let midEnd = (2 * totalLayers + 2) / 3
        var weights: [Int: Double] = [:]
        weights.reserveCapacity(totalLayers)
        var totalWeight = 0.0
        for layer in 0 ..< totalLayers {
            let assigned = layer < earlyEnd ? earlyWeight : (layer < midEnd ? midWeight : lateWeight)
            weights[layer] = assigned
            totalWeight += assigned
        }
        guard totalWeight.isFinite, totalWeight > 0.0 else {
            throw .invalidRequestStructure(details: "cale-m1f: assigned layer weights must sum to a positive finite value")
        }
        return weights
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let threshold = try c.decodeIfPresent(Double.self, forKey: .abstentionLeakageThreshold) ?? Self.defaultThreshold
        let minLayers = try c.decodeIfPresent(Int.self, forKey: .minValidLayers) ?? Self.defaultMinValidLayers
        let weights = try c.decodeIfPresent([Int: Double].self, forKey: .layerWeights) ?? [:]
        let eps = try c.decodeIfPresent(Double.self, forKey: .epsilon) ?? Self.defaultEpsilon
        try self.init(abstentionLeakageThreshold: threshold, minValidLayers: minLayers, layerWeights: weights, epsilon: eps)
    }

    enum CodingKeys: String, CodingKey {
        case abstentionLeakageThreshold = "abstention_leakage_threshold", minValidLayers = "min_valid_layers"
        case layerWeights = "layer_weights", epsilon
    }
}

public enum RemovedNeuronAbstentionReason: String, Sendable, Codable, Equatable, CaseIterable {
    case none, leakageAboveThreshold = "leakage_above_threshold", emptyProbes = "empty_probes"
    case insufficientValidLayers = "insufficient_valid_layers", invalidProbe = "invalid_probe"
    case nonFiniteAggregate = "non_finite_aggregate", invalidLayerWeights = "invalid_layer_weights"
}

public struct RemovedNeuronLayerLeakage: Sendable, Codable, Equatable {
    public let layerIndex: Int
    public let leakageRatio: Double
    public let weight: Double
    public let routerEntropy: Double?

    public init(layerIndex: Int, leakageRatio: Double, weight: Double, routerEntropy: Double? = nil) {
        self.layerIndex = layerIndex
        self.leakageRatio = leakageRatio
        self.weight = weight
        self.routerEntropy = routerEntropy
    }

    enum CodingKeys: String, CodingKey {
        case layerIndex = "layer_index", leakageRatio = "leakage_ratio"
        case weight, routerEntropy = "router_entropy"
    }
}

public struct ModelXRayEpistemicPayload: Sendable, Codable, Equatable {
    public static let defaultSensorID = "cale_m1f_removed_neuron"
    public static let defaultAbstentionMessage = "I don't know."

    public let sensorID: String
    public let leakageScore: Double
    public let epistemicConfidence: Double
    public let abstentionThreshold: Double
    public let shouldAbstain: Bool
    public let abstentionReason: RemovedNeuronAbstentionReason
    public let abstentionMessage: String?
    public let validLayerCount: Int
    public let peakLeakageLayer: Int?
    public let meanRouterEntropy: Double?
    public let evidencePair: EvidencePair
    public let evidenceState: BelnapState
    public let perLayerLeakage: [RemovedNeuronLayerLeakage]

    public init(
        leakageScore: Double, abstentionThreshold: Double, shouldAbstain: Bool,
        abstentionReason: RemovedNeuronAbstentionReason, perLayerLeakage: [RemovedNeuronLayerLeakage],
        sensorID: String = Self.defaultSensorID
    ) {
        let threshold = abstentionThreshold.isFinite ? min(max(abstentionThreshold, 0.0), 1.0) : 0.0
        let resolved = Self.resolveState(
            leakageScore: leakageScore, threshold: threshold,
            requestedAbstain: shouldAbstain, requestedReason: abstentionReason
        )
        let summary = Self.summarize(perLayerLeakage)
        self.sensorID = sensorID
        self.leakageScore = resolved.leakage
        self.epistemicConfidence = resolved.confidence
        self.abstentionThreshold = threshold
        self.shouldAbstain = resolved.abstain
        self.abstentionReason = resolved.reason
        self.abstentionMessage = resolved.abstain ? Self.defaultAbstentionMessage : nil
        self.validLayerCount = summary.validLayerCount
        self.peakLeakageLayer = summary.peakLayer
        self.meanRouterEntropy = summary.meanRouterEntropy
        self.evidencePair = resolved.pair
        self.evidenceState = resolved.state
        self.perLayerLeakage = perLayerLeakage
    }

    private static func resolveState(
        leakageScore: Double, threshold: Double,
        requestedAbstain: Bool, requestedReason: RemovedNeuronAbstentionReason
    ) -> (leakage: Double, confidence: Double, abstain: Bool, reason: RemovedNeuronAbstentionReason, pair: EvidencePair, state: BelnapState) {
        let finiteScore = leakageScore.isFinite
        let clamped = finiteScore ? min(max(leakageScore, 0.0), 1.0) : 1.0
        let reason: RemovedNeuronAbstentionReason = !finiteScore
            ? .nonFiniteAggregate
            : (requestedReason != .none ? requestedReason : ((requestedAbstain || clamped >= threshold) ? .leakageAboveThreshold : .none))
        if reason != .none && reason != .leakageAboveThreshold { return (1.0, 0.0, true, reason, .none, .neither) }
        let confidence = 1.0 - clamped
        let pair = EvidencePair(support: confidence, refutation: clamped)
        let state = BelnapState.project(pair, supportThreshold: 1.0 - threshold, refutationThreshold: threshold)
        return (clamped, confidence, requestedAbstain || reason != .none || clamped >= threshold, reason, pair, state)
    }

    private static func summarize(
        _ layers: [RemovedNeuronLayerLeakage]
    ) -> (validLayerCount: Int, peakLayer: Int?, meanRouterEntropy: Double?) {
        var uniqueLayers: Set<Int> = []
        var peakLayer: Int?
        var peakRatio = -1.0
        var entropyCount = 0
        var entropyMean = 0.0
        for entry in layers {
            uniqueLayers.insert(entry.layerIndex)
            if entry.leakageRatio > peakRatio {
                peakRatio = entry.leakageRatio
                peakLayer = entry.layerIndex
            }
            if let entropy = entry.routerEntropy, entropy.isFinite, entropy >= 0.0 {
                entropyCount += 1
                entropyMean += (entropy - entropyMean) / Double(entropyCount)
            }
        }
        return (uniqueLayers.count, peakLayer, entropyCount > 0 ? entropyMean : nil)
    }

    enum CodingKeys: String, CodingKey {
        case sensorID = "sensor_id", leakageScore = "leakage_score"
        case epistemicConfidence = "epistemic_confidence", abstentionThreshold = "abstention_threshold"
        case shouldAbstain = "should_abstain", abstentionReason = "abstention_reason"
        case abstentionMessage = "abstention_message", validLayerCount = "valid_layer_count"
        case peakLeakageLayer = "peak_leakage_layer", meanRouterEntropy = "mean_router_entropy"
        case evidencePair = "evidence_pair", evidenceState = "evidence_state"
        case perLayerLeakage = "per_layer_leakage"
    }
}

public struct RemovedNeuronConfidenceResult: Sendable, Codable, Equatable {
    public let xrayPayload: ModelXRayEpistemicPayload

    public var leakageScore: Double { xrayPayload.leakageScore }
    public var epistemicConfidence: Double { xrayPayload.epistemicConfidence }
    public var shouldAbstain: Bool { xrayPayload.shouldAbstain }
    public var abstentionReason: RemovedNeuronAbstentionReason { xrayPayload.abstentionReason }
    public var abstentionMessage: String? { xrayPayload.abstentionMessage }
    public var perLayerLeakage: [RemovedNeuronLayerLeakage] { xrayPayload.perLayerLeakage }
    public var validLayerCount: Int { xrayPayload.validLayerCount }
    public var peakLeakageLayer: Int? { xrayPayload.peakLeakageLayer }
    public var meanRouterEntropy: Double? { xrayPayload.meanRouterEntropy }

    public init(xrayPayload: ModelXRayEpistemicPayload) { self.xrayPayload = xrayPayload }

    enum CodingKeys: String, CodingKey { case xrayPayload = "xray_payload" }
}

public struct RemovedNeuronCalibrationResult: Sendable, Codable, Equatable {
    public static let failClosed = RemovedNeuronCalibrationResult(
        isValid: false, auroc: 0.0, youdenThreshold: 0.0, youdenJ: 0.0,
        zeroLeakageThreshold: 0.0, zeroLeakageFalseAbstentionRate: 1.0
    )

    public let isValid: Bool
    public let auroc: Double
    public let youdenThreshold: Double
    public let youdenJ: Double
    public let zeroLeakageThreshold: Double
    public let zeroLeakageFalseAbstentionRate: Double

    public init(
        isValid: Bool, auroc: Double, youdenThreshold: Double, youdenJ: Double,
        zeroLeakageThreshold: Double, zeroLeakageFalseAbstentionRate: Double
    ) {
        self.isValid = isValid
        self.auroc = auroc
        self.youdenThreshold = youdenThreshold
        self.youdenJ = youdenJ
        self.zeroLeakageThreshold = zeroLeakageThreshold
        self.zeroLeakageFalseAbstentionRate = zeroLeakageFalseAbstentionRate
    }

    enum CodingKeys: String, CodingKey {
        case isValid = "is_valid", auroc, youdenThreshold = "youden_threshold", youdenJ = "youden_j"
        case zeroLeakageThreshold = "zero_leakage_threshold"
        case zeroLeakageFalseAbstentionRate = "zero_leakage_false_abstention_rate"
    }
}

private struct YoudenCandidate {
    let jNum: Double
    let tp: Int
    let margin: Double
    let threshold: Double

    func beats(_ other: YoudenCandidate) -> Bool {
        if jNum != other.jNum { return jNum > other.jNum }
        if tp != other.tp { return tp > other.tp }
        if margin != other.margin { return margin > other.margin }
        return threshold < other.threshold
    }
}

public enum RemovedNeuronConfidenceCore {
    private struct ProbePassMetrics {
        let orderedLayers: [RemovedNeuronLayerLeakage]
        let activeLayerCount: Int
        let weightedSum: Double
        let weightSum: Double
        let hasInvalidProbe: Bool
        let hasDuplicateLayer: Bool
    }

    public static func evaluate(
        probes: [RemovedNeuronLayerProbe],
        config: RemovedNeuronSensorConfig = .default
    ) -> RemovedNeuronConfidenceResult {
        guard !probes.isEmpty else { return failClosed(.emptyProbes, config, []) }
        let pass = collectProbeMetrics(probes: probes, config: config)
        if pass.hasInvalidProbe { return failClosed(.invalidProbe, config, pass.orderedLayers) }
        guard pass.weightSum.isFinite, pass.weightSum > 0.0 else { return failClosed(.invalidLayerWeights, config, pass.orderedLayers) }
        guard pass.activeLayerCount >= config.minValidLayers else { return failClosed(.insufficientValidLayers, config, pass.orderedLayers) }
        if pass.hasDuplicateLayer { return failClosed(.invalidProbe, config, pass.orderedLayers) }
        let aggregate = pass.weightedSum / pass.weightSum
        guard aggregate.isFinite else { return failClosed(.nonFiniteAggregate, config, pass.orderedLayers) }
        let leakage = min(max(aggregate, 0.0), 1.0)
        let shouldAbstain = leakage >= config.abstentionLeakageThreshold
        return RemovedNeuronConfidenceResult(xrayPayload: ModelXRayEpistemicPayload(
            leakageScore: leakage, abstentionThreshold: config.abstentionLeakageThreshold,
            shouldAbstain: shouldAbstain, abstentionReason: shouldAbstain ? .leakageAboveThreshold : .none,
            perLayerLeakage: pass.orderedLayers
        ))
    }

    private static func collectProbeMetrics(
        probes: [RemovedNeuronLayerProbe], config: RemovedNeuronSensorConfig
    ) -> ProbePassMetrics {
        var perLayer: [RemovedNeuronLayerLeakage] = []
        perLayer.reserveCapacity(probes.count)
        var seenLayers: Set<Int> = []
        var activeLayers: Set<Int> = []
        var weightedSum = 0.0
        var weightSum = 0.0
        var hasInvalid = false
        var hasDuplicate = false
        for probe in probes {
            guard probe.isValid else { hasInvalid = true; continue }
            if !seenLayers.insert(probe.layerIndex).inserted { hasDuplicate = true }
            let denominator = probe.keptEnergy + probe.removedEnergy + config.epsilon
            let rawRatio = probe.removedEnergy / denominator
            guard denominator.isFinite, denominator > 0.0, rawRatio.isFinite else { hasInvalid = true; continue }
            let ratio = min(max(rawRatio, 0.0), 1.0)
            let weight = config.weight(forLayer: probe.layerIndex)
            perLayer.append(RemovedNeuronLayerLeakage(
                layerIndex: probe.layerIndex, leakageRatio: ratio, weight: weight, routerEntropy: probe.routerEntropy
            ))
            if weight > 0.0 {
                activeLayers.insert(probe.layerIndex)
                weightedSum += ratio * weight
                weightSum += weight
            }
        }
        let ordered = perLayer.enumerated().sorted {
            $0.element.layerIndex != $1.element.layerIndex ? $0.element.layerIndex < $1.element.layerIndex : $0.offset < $1.offset
        }.map(\.element)
        return ProbePassMetrics(
            orderedLayers: ordered,
            activeLayerCount: activeLayers.count,
            weightedSum: weightedSum,
            weightSum: weightSum,
            hasInvalidProbe: hasInvalid,
            hasDuplicateLayer: hasDuplicate
        )
    }

    private static func failClosed(
        _ reason: RemovedNeuronAbstentionReason, _ config: RemovedNeuronSensorConfig, _ layers: [RemovedNeuronLayerLeakage]
    ) -> RemovedNeuronConfidenceResult {
        RemovedNeuronConfidenceResult(xrayPayload: ModelXRayEpistemicPayload(
            leakageScore: 1.0, abstentionThreshold: config.abstentionLeakageThreshold,
            shouldAbstain: true, abstentionReason: reason, perLayerLeakage: layers
        ))
    }
}

extension RemovedNeuronConfidenceCore {
    public static func calibrateThreshold(
        inScopeScores: [Double], outOfScopeScores: [Double]
    ) -> RemovedNeuronCalibrationResult {
        let valid: ([Double]) -> Bool = { $0.allSatisfy { $0.isFinite && $0 >= 0.0 && $0 <= 1.0 } }
        guard !inScopeScores.isEmpty, !outOfScopeScores.isEmpty, valid(inScopeScores), valid(outOfScopeScores) else {
            return .failClosed
        }
        let auroc = mannWhitneyAUROC(inScope: inScopeScores, outOfScope: outOfScopeScores)
        let youden = optimalYoudenThreshold(inScope: inScopeScores, outOfScope: outOfScopeScores)
        let strict = strictZeroLeakageThreshold(inScope: inScopeScores, outOfScope: outOfScopeScores)
        return RemovedNeuronCalibrationResult(
            isValid: true, auroc: auroc, youdenThreshold: youden.threshold, youdenJ: youden.youdenJ,
            zeroLeakageThreshold: strict.threshold, zeroLeakageFalseAbstentionRate: strict.falseAbstentionRate
        )
    }

    private static func mannWhitneyAUROC(inScope: [Double], outOfScope: [Double]) -> Double {
        var combined = inScope.map { (score: $0, isOut: false) } + outOfScope.map { (score: $0, isOut: true) }
        combined.sort { $0.score < $1.score }
        var outRankSum = 0.0
        var idx = 0
        while idx < combined.count {
            var end = idx + 1
            while end < combined.count, combined[end].score == combined[idx].score { end += 1 }
            let averageRank = Double(idx + 1 + end) * 0.5
            var outCount = 0
            for pos in idx ..< end where combined[pos].isOut { outCount += 1 }
            outRankSum += Double(outCount) * averageRank
            idx = end
        }
        let nIn = Double(inScope.count)
        let nOut = Double(outOfScope.count)
        return min(max((outRankSum - nOut * (nOut + 1.0) * 0.5) / (nIn * nOut), 0.0), 1.0)
    }

    private static func optimalYoudenThreshold(
        inScope: [Double], outOfScope: [Double]
    ) -> (threshold: Double, youdenJ: Double) {
        let sortedIn = inScope.sorted()
        let sortedOut = outOfScope.sorted()
        var unique: [Double] = []
        for score in (sortedIn + sortedOut).sorted() where unique.last != score { unique.append(score) }
        let nIn = Double(sortedIn.count)
        let nOut = Double(sortedOut.count)
        var best = YoudenCandidate(jNum: 0.0, tp: sortedOut.count, margin: 0.0, threshold: unique[0])
        var inIdx = 0
        var outIdx = 0
        for idx in 0 ..< max(0, unique.count - 1) {
            let low = unique[idx]
            let high = unique[idx + 1]
            while inIdx < sortedIn.count, sortedIn[inIdx] <= low { inIdx += 1 }
            while outIdx < sortedOut.count, sortedOut[outIdx] <= low { outIdx += 1 }
            let tp = sortedOut.count - outIdx
            let fp = sortedIn.count - inIdx
            let mid = 0.5 * (low + high)
            let candidate = YoudenCandidate(
                jNum: Double(tp) * nIn - Double(fp) * nOut, tp: tp,
                margin: high - low, threshold: mid > low ? mid : high
            )
            if candidate.beats(best) { best = candidate }
        }
        return (best.threshold, best.jNum / (nIn * nOut))
    }

    private static func strictZeroLeakageThreshold(
        inScope: [Double], outOfScope: [Double]
    ) -> (threshold: Double, falseAbstentionRate: Double) {
        guard let minOut = outOfScope.min() else { return (0.0, 1.0) }
        let threshold: Double
        if let below = inScope.filter({ $0 < minOut }).max() {
            let mid = 0.5 * (below + minOut)
            threshold = mid > below ? mid : minOut
        } else {
            threshold = minOut
        }
        let falseAbstentions = inScope.reduce(0) { $0 + ($1 >= threshold ? 1 : 0) }
        return (threshold, Double(falseAbstentions) / Double(inScope.count))
    }
}

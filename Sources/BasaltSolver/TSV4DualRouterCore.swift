import BasaltEnvs
import Foundation

public enum MacroCognitiveFamily: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case combinatorialPermutation = "combinatorial_permutation"
    case deterministicTactical = "deterministic_tactical"
    case stochasticEquity = "stochastic_equity"

    public var index: Int {
        switch self {
        case .combinatorialPermutation: 0
        case .deterministicTactical: 1
        case .stochasticEquity: 2
        }
    }

    public var defaultHeadFamily: TSV4OutputHeadFamily {
        switch self {
        case .combinatorialPermutation, .deterministicTactical: .policyValue
        case .stochasticEquity: .cubelessEquity5
        }
    }

    public static func infer(fromEnvToken envToken: UInt8) -> MacroCognitiveFamily {
        switch envToken {
        case UnifiedSolverToken.envRubik: .combinatorialPermutation
        case UnifiedSolverToken.envBackgammon: .stochasticEquity
        default: .deterministicTactical
        }
    }

    public static func infer(fromObservation observation: [UInt8]) -> MacroCognitiveFamily {
        guard let first = observation.first else { return .deterministicTactical }
        return infer(fromEnvToken: first)
    }
}

public enum TSV4OutputHeadFamily: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case policyValue = "policy_value"
    case cubelessEquity5 = "cubeless_equity_5"

    public var index: Int {
        switch self {
        case .policyValue: 0
        case .cubelessEquity5: 1
        }
    }

    public var equityOutputCount: Int {
        switch self {
        case .policyValue: 1
        case .cubelessEquity5: 5
        }
    }
}

public struct TSV4CubelessEquity: Sendable, Equatable, Codable {
    public let pWin: Double
    public let pGammon: Double
    public let pBackgammon: Double
    public let pLoseGammon: Double
    public let pLoseBackgammon: Double

    public init(
        pWin: Double,
        pGammon: Double = 0,
        pBackgammon: Double = 0,
        pLoseGammon: Double = 0,
        pLoseBackgammon: Double = 0
    ) {
        let w = Self.clampUnit(pWin)
        let l = 1.0 - w
        let g = min(w, Self.clampUnit(pGammon))
        let bg = min(g, Self.clampUnit(pBackgammon))
        let lg = min(l, Self.clampUnit(pLoseGammon))
        let lbg = min(lg, Self.clampUnit(pLoseBackgammon))
        self.pWin = w
        self.pGammon = g
        self.pBackgammon = bg
        self.pLoseGammon = lg
        self.pLoseBackgammon = lbg
    }

    public var asVector: [Double] {
        [pWin, pGammon, pBackgammon, pLoseGammon, pLoseBackgammon]
    }

    public var cubelessEquity: Double {
        (2.0 * pWin - 1.0) + (pGammon - pLoseGammon) + (pBackgammon - pLoseBackgammon)
    }

    public static func fromRawLogits(_ logits: [Float]) -> TSV4CubelessEquity {
        guard logits.count >= 5 else { return TSV4CubelessEquity(pWin: 0.5) }
        let pWin = sigmoid(Double(logits[0]))
        let pGammon = pWin * sigmoid(Double(logits[1]))
        let pBackgammon = pGammon * sigmoid(Double(logits[2]))
        let pLoseGammon = (1.0 - pWin) * sigmoid(Double(logits[3]))
        let pLoseBackgammon = pLoseGammon * sigmoid(Double(logits[4]))
        return TSV4CubelessEquity(
            pWin: pWin,
            pGammon: pGammon,
            pBackgammon: pBackgammon,
            pLoseGammon: pLoseGammon,
            pLoseBackgammon: pLoseBackgammon
        )
    }

    private static func sigmoid(_ x: Double) -> Double {
        guard x.isFinite else { return 0.5 }
        return 1.0 / (1.0 + exp(-max(-60.0, min(60.0, x))))
    }

    private static func clampUnit(_ value: Double) -> Double {
        guard value.isFinite else { return 0.0 }
        return min(1.0, max(0.0, value))
    }
}

public struct TSV4DualRouterConfig: Sendable, Equatable, Codable {
    public static let currentSchemaVersion = 4
    public static let defaultSharedExperts = 2
    public static let defaultRoutedExperts = 14
    public static let defaultTokenTopK = 2

    public var schemaVersion: Int
    public var modelType: String
    public var architecture: String
    public var vocabSize: Int
    public var goalVocabSize: Int
    public var observationLength: Int
    public var goalLength: Int
    public var actionCount: Int
    public var latentDimensions: Int
    public var operatorDimensions: Int
    public var attentionHeads: Int
    public var condLayers: Int
    public var goalLayers: Int
    public var moeIntermediateSize: Int
    public var numSharedExperts: Int
    public var numRoutedExperts: Int
    public var tokenTopK: Int
    public var macroFamilyCount: Int
    public var headFamilyCount: Int
    public var rolloutHorizon: Int
    public var biasUpdateRate: Float
    public var maxRouterLoadBias: Float
    public var routerLoadBias: [Float]

    public var requiresExternalAdapters: Bool { schemaVersion < 4 }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case modelType = "model_type"
        case architecture
        case vocabSize = "vocab_size"
        case goalVocabSize = "goal_vocab_size"
        case observationLength = "observation_length"
        case goalLength = "goal_length"
        case actionCount = "action_count"
        case latentDimensions = "latent_dimensions"
        case operatorDimensions = "operator_dimensions"
        case attentionHeads = "attention_heads"
        case condLayers = "cond_layers"
        case goalLayers = "goal_layers"
        case moeIntermediateSize = "moe_intermediate_size"
        case numSharedExperts = "num_shared_experts"
        case numRoutedExperts = "num_routed_experts"
        case tokenTopK = "token_top_k"
        case macroFamilyCount = "macro_family_count"
        case headFamilyCount = "head_family_count"
        case rolloutHorizon = "rollout_horizon"
        case biasUpdateRate = "bias_update_rate"
        case maxRouterLoadBias = "max_router_load_bias"
        case routerLoadBias = "router_load_bias"
    }

    public init(
        latentDimensions: Int = 512,
        operatorDimensions: Int = 128,
        attentionHeads: Int = 8,
        condLayers: Int = 6,
        goalLayers: Int = 3,
        moeIntermediateSize: Int = 1024
    ) {
        self.schemaVersion = Self.currentSchemaVersion
        self.modelType = "basalt-ts-v4-dualrouter"
        self.architecture = "TS-LAJEPA-MoE-v4"
        self.vocabSize = UnifiedSolverToken.vocabSize
        self.goalVocabSize = UnifiedSolverToken.goalVocabSize
        self.observationLength = UnifiedSolverToken.observationLength
        self.goalLength = UnifiedSolverToken.goalLength
        self.actionCount = UnifiedSolverToken.actionCount
        self.latentDimensions = latentDimensions
        self.operatorDimensions = operatorDimensions
        self.attentionHeads = attentionHeads
        self.condLayers = condLayers
        self.goalLayers = goalLayers
        self.moeIntermediateSize = moeIntermediateSize
        self.numSharedExperts = Self.defaultSharedExperts
        self.numRoutedExperts = Self.defaultRoutedExperts
        self.tokenTopK = Self.defaultTokenTopK
        self.macroFamilyCount = MacroCognitiveFamily.allCases.count
        self.headFamilyCount = TSV4OutputHeadFamily.allCases.count
        self.rolloutHorizon = 8
        self.biasUpdateRate = 0.01
        self.maxRouterLoadBias = 0.5
        self.routerLoadBias = [Float](repeating: 0, count: Self.defaultRoutedExperts)
    }
}

extension TSV4DualRouterConfig {
    public func solverModelConfig(isTwoPlayer: Bool = false) -> SolverModelConfig {
        let spec = EnvSpec(
            actionCount: actionCount,
            observationLength: observationLength,
            vocabSize: vocabSize,
            goalLength: goalLength,
            goalVocabSize: goalVocabSize,
            isTwoPlayer: isTwoPlayer
        )
        var config = SolverModelConfig(spec: spec)
        config.latentDimensions = latentDimensions
        config.operatorDimensions = operatorDimensions
        config.attentionHeads = attentionHeads
        config.rolloutHorizon = rolloutHorizon
        return config
    }

    public func validate() throws(SolverConfigError) {
        try solverModelConfig().validate()
        guard schemaVersion >= 4 else {
            throw .invalid("TSV4DualRouterConfig requires schemaVersion >= 4, got \(schemaVersion)")
        }
        guard condLayers > 0, goalLayers > 0, moeIntermediateSize > 0 else {
            throw .invalid("layer counts and moeIntermediateSize must be positive")
        }
        guard numSharedExperts > 0, numRoutedExperts > 0, tokenTopK > 0, tokenTopK <= numRoutedExperts else {
            throw .invalid("expert counts and tokenTopK must be positive with tokenTopK <= numRoutedExperts")
        }
        guard macroFamilyCount == MacroCognitiveFamily.allCases.count,
              headFamilyCount == TSV4OutputHeadFamily.allCases.count else {
            throw .invalid("macroFamilyCount and headFamilyCount must match enum cases")
        }
        guard biasUpdateRate.isFinite, biasUpdateRate > 0, maxRouterLoadBias.isFinite, maxRouterLoadBias > 0 else {
            throw .invalid("biasUpdateRate and maxRouterLoadBias must be finite and positive")
        }
        guard routerLoadBias.count == numRoutedExperts, routerLoadBias.allSatisfy(\.isFinite) else {
            throw .invalid("routerLoadBias must have \(numRoutedExperts) finite entries")
        }
    }

    public func defaultBTXFamilyAssignments() -> [MacroCognitiveFamily] {
        let families = MacroCognitiveFamily.allCases
        guard numRoutedExperts > 0 else { return [] }
        return (0 ..< numRoutedExperts).map { idx in
            let bucket = (idx * families.count) / numRoutedExperts
            return families[min(families.count - 1, bucket)]
        }
    }

    public func encodeConfigJSON(prettyPrinted: Bool = false) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = prettyPrinted ? [.prettyPrinted, .sortedKeys] : [.sortedKeys]
        return try encoder.encode(self)
    }

    public static func decodeConfigJSON(_ data: Data) throws -> TSV4DualRouterConfig {
        try JSONDecoder().decode(Self.self, from: data)
    }
}

public struct TSV4RouterTelemetry: Sendable, Equatable, Codable {
    public let expertCount: Int
    public let totalTokens: Int
    public let totalDispatches: Int
    public let counts: [Int]
    public let utilization: [Double]
    public let activeExpertCount: Int
    public let deadExpertCount: Int
    public let deadExpertFraction: Double
    public let shannonEntropy: Double
    public let normalizedEntropy: Double
    public let gini: Double
    public let maxToMeanRatio: Double
    public let cvSquared: Double
    public let loadBalanceViolation: Double
    public let collapseAlert: Bool

    enum CodingKeys: String, CodingKey {
        case expertCount = "expert_count"
        case totalTokens = "total_tokens"
        case totalDispatches = "total_dispatches"
        case counts
        case utilization
        case activeExpertCount = "active_expert_count"
        case deadExpertCount = "dead_expert_count"
        case deadExpertFraction = "dead_expert_fraction"
        case shannonEntropy = "shannon_entropy"
        case normalizedEntropy = "normalized_entropy"
        case gini
        case maxToMeanRatio = "max_to_mean_ratio"
        case cvSquared = "cv_squared"
        case loadBalanceViolation = "load_balance_violation"
        case collapseAlert = "collapse_alert"
    }
}

public enum TSV4LoadBiasMath: Sendable {
    public static func evaluateTelemetry(
        counts: [Int],
        totalTokens: Int,
        collapseEntropyThreshold: Double = 0.5,
        collapseDeadFractionThreshold: Double = 0.25
    ) -> TSV4RouterTelemetry {
        let clamped = counts.map { max(0, $0) }
        let expertCount = clamped.count
        guard expertCount > 0 else {
            return TSV4RouterTelemetry(
                expertCount: 0, totalTokens: max(0, totalTokens), totalDispatches: 0,
                counts: [], utilization: [], activeExpertCount: 0, deadExpertCount: 0,
                deadExpertFraction: 0, shannonEntropy: 0, normalizedEntropy: 0,
                gini: 0, maxToMeanRatio: 0, cvSquared: 0, loadBalanceViolation: 0, collapseAlert: false
            )
        }
        let totalDispatches = clamped.reduce(0, +)
        let deadCount = clamped.reduce(0) { $0 + ($1 == 0 ? 1 : 0) }
        let activeCount = expertCount - deadCount
        let deadFrac = Double(deadCount) / Double(expertCount)
        guard totalDispatches > 0 else {
            return TSV4RouterTelemetry(
                expertCount: expertCount, totalTokens: max(0, totalTokens), totalDispatches: 0,
                counts: clamped, utilization: [Double](repeating: 0, count: expertCount),
                activeExpertCount: activeCount, deadExpertCount: deadCount, deadExpertFraction: deadFrac,
                shannonEntropy: 0, normalizedEntropy: 0, gini: 0, maxToMeanRatio: 0,
                cvSquared: 0, loadBalanceViolation: 0, collapseAlert: false
            )
        }
        let totalD = Double(totalDispatches)
        let utilization = clamped.map { Double($0) / totalD }
        let entropy = shannonEntropy(utilization)
        let normEntropy = expertCount > 1 ? clampUnit(entropy / log(Double(expertCount))) : 1.0
        let target = 1.0 / Double(expertCount)
        let violation = utilization.reduce(0.0) { max($0, abs($1 - target)) }
        let meanCount = totalD / Double(expertCount)
        let maxToMean = Double(clamped.max() ?? 0) / meanCount
        let cvSq = squaredCV(clamped, mean: meanCount)
        let giniVal = giniCoefficient(clamped, total: totalD)
        let minSamples = max(expertCount * 2, 16)
        let collapse = totalDispatches >= minSamples && expertCount > 1 && (
            normEntropy < collapseEntropyThreshold
                || deadFrac >= collapseDeadFractionThreshold
                || maxToMean >= Double(expertCount) * 0.5
        )
        return TSV4RouterTelemetry(
            expertCount: expertCount, totalTokens: max(0, totalTokens), totalDispatches: totalDispatches,
            counts: clamped, utilization: utilization, activeExpertCount: activeCount,
            deadExpertCount: deadCount, deadExpertFraction: deadFrac, shannonEntropy: entropy,
            normalizedEntropy: normEntropy, gini: giniVal, maxToMeanRatio: maxToMean,
            cvSquared: cvSq, loadBalanceViolation: violation, collapseAlert: collapse
        )
    }

    public static func updateLoadBias(
        bias: [Float],
        counts: [Int],
        stepRate: Float = 0.01,
        maxBias: Float = 0.5
    ) -> [Float] {
        guard !bias.isEmpty, bias.count == counts.count else { return bias }
        let total = counts.reduce(0) { $0 + max(0, $1) }
        guard total > 0 else { return bias }
        let fractions = counts.map { Float(max(0, $0)) / Float(total) }
        return updateLoadBiasFromFractions(
            bias: bias,
            usageFractions: fractions,
            stepRate: stepRate,
            maxBias: maxBias
        )
    }

    public static func updateLoadBiasFromFractions(
        bias: [Float],
        usageFractions: [Float],
        stepRate: Float = 0.01,
        maxBias: Float = 0.5
    ) -> [Float] {
        let n = bias.count
        guard n > 0, usageFractions.count == n, stepRate.isFinite, stepRate > 0, maxBias.isFinite, maxBias > 0 else {
            return bias
        }
        let sumFrac = usageFractions.reduce(Float(0)) { $0 + ($1.isFinite ? max(0, $1) : 0) }
        let target = (sumFrac > 0 ? sumFrac : 1.0) / Float(n)
        var next = [Float](repeating: 0, count: n)
        for i in 0 ..< n {
            let u = usageFractions[i].isFinite ? max(0, usageFractions[i]) : 0
            let err = target - u
            let scaled = max(Float(-1), min(Float(1), err * Float(n)))
            let current = bias[i].isFinite ? bias[i] : 0
            next[i] = current + stepRate * scaled
        }
        return projectZeroMeanBounded(next, maxBias: maxBias)
    }

    public static func projectZeroMeanBounded(_ values: [Float], maxBias: Float) -> [Float] {
        guard !values.isEmpty else { return values }
        let cap = Double(max(Float(0), maxBias))
        let clean = values.map { $0.isFinite ? $0 : Float(0) }
        let mean = clean.reduce(0.0) { $0 + Double($1) } / Double(clean.count)
        if abs(mean) <= 1e-7 && clean.allSatisfy({ abs(Double($0)) <= cap }) {
            return clean
        }
        var lo = Double(clean.min() ?? 0) - cap
        var hi = Double(clean.max() ?? 0) + cap
        for _ in 0 ..< 48 {
            let mid = 0.5 * (lo + hi)
            let s = clean.reduce(0.0) { $0 + max(-cap, min(cap, Double($1) - mid)) }
            if s > 0 { lo = mid } else { hi = mid }
        }
        let shift = 0.5 * (lo + hi)
        return clean.map { Float(max(-cap, min(cap, Double($0) - shift))) }
    }

    private static func shannonEntropy(_ probs: [Double]) -> Double {
        var h = 0.0
        for p in probs where p > 0 { h -= p * log(p) }
        return h.isFinite && h > 0 ? h : 0
    }

    private static func squaredCV(_ counts: [Int], mean: Double) -> Double {
        let denom = Double(counts.count) * mean * mean
        guard denom > 0 else { return 0 }
        let varSum = counts.reduce(0.0) { acc, c in
            let d = Double(c) - mean
            return acc + d * d
        }
        return max(0, varSum / denom)
    }

    private static func giniCoefficient(_ counts: [Int], total: Double) -> Double {
        let sorted = counts.sorted()
        let n = Double(sorted.count)
        var weighted = 0.0
        for (i, c) in sorted.enumerated() {
            weighted += Double(i + 1) * Double(c)
        }
        return clampUnit((2.0 * weighted) / (n * total) - (n + 1.0) / n)
    }

    private static func clampUnit(_ value: Double) -> Double {
        value.isFinite ? min(1.0, max(0.0, value)) : 0.0
    }
}

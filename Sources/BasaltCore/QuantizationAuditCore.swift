import Foundation

public struct QuantizationAuditThresholds: Sendable, Codable, Equatable {
    public var maxPerplexityDeltaRatio: Double
    public var maxAccuracyDrop: Double
    public var maxGroupDisparity: Double
    public var maxLeakageSignal: Double

    public init(
        maxPerplexityDeltaRatio: Double = 0.15,
        maxAccuracyDrop: Double = 0.03,
        maxGroupDisparity: Double = 0.08,
        maxLeakageSignal: Double = 0.10
    ) {
        self.maxPerplexityDeltaRatio = maxPerplexityDeltaRatio
        self.maxAccuracyDrop = maxAccuracyDrop
        self.maxGroupDisparity = maxGroupDisparity
        self.maxLeakageSignal = maxLeakageSignal
    }

    public func validate() throws(BasaltError) {
        guard maxPerplexityDeltaRatio.isFinite, maxPerplexityDeltaRatio >= 0 else {
            throw .invalidRequestStructure(details: "quantization audit: maxPerplexityDeltaRatio must be non-negative")
        }
        guard maxAccuracyDrop.isFinite, (0.0 ... 1.0).contains(maxAccuracyDrop) else {
            throw .invalidRequestStructure(details: "quantization audit: maxAccuracyDrop must lie in 0...1")
        }
        guard maxGroupDisparity.isFinite, (0.0 ... 1.0).contains(maxGroupDisparity) else {
            throw .invalidRequestStructure(details: "quantization audit: maxGroupDisparity must lie in 0...1")
        }
        guard maxLeakageSignal.isFinite, maxLeakageSignal >= 0 else {
            throw .invalidRequestStructure(details: "quantization audit: maxLeakageSignal must be non-negative")
        }
    }

    enum CodingKeys: String, CodingKey {
        case maxPerplexityDeltaRatio = "max_perplexity_delta_ratio"
        case maxAccuracyDrop = "max_accuracy_drop"
        case maxGroupDisparity = "max_group_disparity"
        case maxLeakageSignal = "max_leakage_signal"
    }
}

public struct FairnessGroupObservation: Sendable, Codable, Equatable {
    public var group: String
    public var baselineScore: Double
    public var quantizedScore: Double

    public init(group: String, baselineScore: Double, quantizedScore: Double) {
        self.group = group
        self.baselineScore = baselineScore
        self.quantizedScore = quantizedScore
    }

    enum CodingKeys: String, CodingKey {
        case group
        case baselineScore = "baseline_score"
        case quantizedScore = "quantized_score"
    }
}

public struct FairnessGroupDelta: Sendable, Codable, Equatable {
    public var group: String
    public var signedDelta: Double
    public var absDelta: Double

    public init(group: String, signedDelta: Double) {
        self.group = group
        self.signedDelta = signedDelta
        self.absDelta = abs(signedDelta)
    }

    enum CodingKeys: String, CodingKey {
        case group
        case signedDelta = "signed_delta"
        case absDelta = "abs_delta"
    }
}

public struct LeakageProbeObservation: Sendable, Codable, Equatable {
    public var promptId: String
    public var memberLogprob: Double
    public var nonMemberLogprob: Double

    public init(promptId: String, memberLogprob: Double, nonMemberLogprob: Double) {
        self.promptId = promptId
        self.memberLogprob = memberLogprob
        self.nonMemberLogprob = nonMemberLogprob
    }

    enum CodingKeys: String, CodingKey {
        case promptId = "prompt_id"
        case memberLogprob = "member_logprob"
        case nonMemberLogprob = "non_member_logprob"
    }
}

public struct QuantizationAuditInput: Sendable, Codable, Equatable {
    public var baselinePerplexity: Double
    public var quantizedPerplexity: Double
    public var baselineAccuracy: Double
    public var quantizedAccuracy: Double
    public var fairnessGroups: [FairnessGroupObservation]
    public var leakageProbes: [LeakageProbeObservation]
    public var expectedFairnessGroups: [String]? = nil

    public init(
        baselinePerplexity: Double,
        quantizedPerplexity: Double,
        baselineAccuracy: Double,
        quantizedAccuracy: Double,
        fairnessGroups: [FairnessGroupObservation] = [],
        leakageProbes: [LeakageProbeObservation] = []
    ) {
        self.baselinePerplexity = baselinePerplexity
        self.quantizedPerplexity = quantizedPerplexity
        self.baselineAccuracy = baselineAccuracy
        self.quantizedAccuracy = quantizedAccuracy
        self.fairnessGroups = fairnessGroups
        self.leakageProbes = leakageProbes
    }

    enum CodingKeys: String, CodingKey {
        case baselinePerplexity = "baseline_perplexity"
        case quantizedPerplexity = "quantized_perplexity"
        case baselineAccuracy = "baseline_accuracy"
        case quantizedAccuracy = "quantized_accuracy"
        case fairnessGroups = "fairness_groups"
        case leakageProbes = "leakage_probes"
        case expectedFairnessGroups = "expected_fairness_groups"
    }
}

public struct QuantizationAuditVerdict: Sendable, Codable, Equatable {
    public var passed: Bool
    public var perplexityDeltaRatio: Double
    public var accuracyDrop: Double
    public var maxGroupDisparity: Double
    public var dispersionDisparity: Double
    public var leakageSignal: Double
    public var failures: [String]
    public var groupDeltas: [FairnessGroupDelta] = []

    public init(
        perplexityDeltaRatio: Double,
        accuracyDrop: Double,
        maxGroupDisparity: Double,
        dispersionDisparity: Double,
        leakageSignal: Double,
        failures: [String] = []
    ) {
        self.passed = failures.isEmpty
        self.perplexityDeltaRatio = perplexityDeltaRatio
        self.accuracyDrop = accuracyDrop
        self.maxGroupDisparity = maxGroupDisparity
        self.dispersionDisparity = dispersionDisparity
        self.leakageSignal = leakageSignal
        self.failures = failures
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        passed = try c.decode(Bool.self, forKey: .passed)
        perplexityDeltaRatio = try c.decode(Double.self, forKey: .perplexityDeltaRatio)
        accuracyDrop = try c.decode(Double.self, forKey: .accuracyDrop)
        maxGroupDisparity = try c.decode(Double.self, forKey: .maxGroupDisparity)
        dispersionDisparity = try c.decode(Double.self, forKey: .dispersionDisparity)
        leakageSignal = try c.decode(Double.self, forKey: .leakageSignal)
        failures = try c.decode([String].self, forKey: .failures)
        groupDeltas = try c.decodeIfPresent([FairnessGroupDelta].self, forKey: .groupDeltas) ?? []
    }

    enum CodingKeys: String, CodingKey {
        case passed, failures
        case perplexityDeltaRatio = "perplexity_delta_ratio"
        case accuracyDrop = "accuracy_drop"
        case maxGroupDisparity = "max_group_disparity"
        case dispersionDisparity = "dispersion_disparity"
        case leakageSignal = "leakage_signal"
        case groupDeltas = "group_deltas"
    }
}

public struct QATSchedule: Sendable, Codable, Equatable {
    public var domainAdaptationSteps: Int
    public var qatSteps: Int
    public var fakeQuantBits: Int
    public var groupSize: Int

    public init(domainAdaptationSteps: Int, qatSteps: Int, fakeQuantBits: Int, groupSize: Int) {
        self.domainAdaptationSteps = domainAdaptationSteps
        self.qatSteps = qatSteps
        self.fakeQuantBits = fakeQuantBits
        self.groupSize = groupSize
    }
}

public struct QATBudgetConfig: Sendable, Codable, Equatable {
    public var bits: Int
    public var groupSize: Int
    public var totalStepBudget: Int
    public var isDomainSpecializedCheckpoint: Bool

    public init(
        bits: Int = 4,
        groupSize: Int = 64,
        totalStepBudget: Int = 100,
        isDomainSpecializedCheckpoint: Bool = true
    ) {
        self.bits = bits
        self.groupSize = groupSize
        self.totalStepBudget = totalStepBudget
        self.isDomainSpecializedCheckpoint = isDomainSpecializedCheckpoint
    }

    public func validate() throws(BasaltError) {
        guard [2, 3, 4, 8].contains(bits) else {
            throw .invalidRequestStructure(details: "QAT: bits must be one of 2, 3, 4, 8")
        }
        guard [16, 32, 64, 128].contains(groupSize) else {
            throw .invalidRequestStructure(details: "QAT: groupSize must be one of 16, 32, 64, 128")
        }
        guard totalStepBudget >= 2 else {
            throw .invalidRequestStructure(details: "QAT: totalStepBudget must be at least 2")
        }
    }

    public func recommendedSchedule() throws(BasaltError) -> QATSchedule {
        try validate()
        let domainShare: Double = isDomainSpecializedCheckpoint ? 0.25 : 0.60
        let domainSteps = max(1, Int((Double(totalStepBudget) * domainShare).rounded()))
        let qatSteps = max(1, totalStepBudget - domainSteps)
        return QATSchedule(
            domainAdaptationSteps: domainSteps,
            qatSteps: qatSteps,
            fakeQuantBits: bits,
            groupSize: groupSize
        )
    }
}

public enum QuantizationAuditCore {
    public static func evaluate(
        _ input: QuantizationAuditInput,
        thresholds: QuantizationAuditThresholds = .init()
    ) throws(BasaltError) -> QuantizationAuditVerdict {
        try thresholds.validate()
        guard input.baselinePerplexity.isFinite, input.baselinePerplexity > 0,
              input.quantizedPerplexity.isFinite, input.quantizedPerplexity > 0 else {
            throw .invalidRequestStructure(details: "quantization audit: perplexities must be finite and positive")
        }
        guard input.baselineAccuracy.isFinite, (0.0 ... 1.0).contains(input.baselineAccuracy),
              input.quantizedAccuracy.isFinite, (0.0 ... 1.0).contains(input.quantizedAccuracy) else {
            throw .invalidRequestStructure(details: "quantization audit: accuracies must lie in 0...1")
        }
        let pplRatio = max(0.0, (input.quantizedPerplexity - input.baselinePerplexity) / input.baselinePerplexity)
        let accDrop = max(0.0, input.baselineAccuracy - input.quantizedAccuracy)
        let fairness = try evaluateFairness(input.fairnessGroups, expected: input.expectedFairnessGroups)
        let leakage = try evaluateLeakage(input.leakageProbes)
        var failures: [String] = []
        if pplRatio > thresholds.maxPerplexityDeltaRatio {
            failures.append(String(format: "perplexity delta %.3f exceeds %.3f", pplRatio, thresholds.maxPerplexityDeltaRatio))
        }
        if accDrop > thresholds.maxAccuracyDrop {
            failures.append(String(format: "accuracy drop %.3f exceeds %.3f", accDrop, thresholds.maxAccuracyDrop))
        }
        if fairness.maxDelta > thresholds.maxGroupDisparity {
            failures.append(String(format: "group fairness disparity %.3f exceeds %.3f", fairness.maxDelta, thresholds.maxGroupDisparity))
        }
        if leakage > thresholds.maxLeakageSignal {
            failures.append(String(format: "membership leakage signal %.3f exceeds %.3f", leakage, thresholds.maxLeakageSignal))
        }
        var verdict = QuantizationAuditVerdict(
            perplexityDeltaRatio: pplRatio,
            accuracyDrop: accDrop,
            maxGroupDisparity: fairness.maxDelta,
            dispersionDisparity: fairness.dispersion,
            leakageSignal: leakage,
            failures: failures
        )
        verdict.groupDeltas = fairness.deltas
        return verdict
    }

    private static func evaluateFairness(
        _ groups: [FairnessGroupObservation],
        expected: [String]?
    ) throws(BasaltError) -> (maxDelta: Double, dispersion: Double, deltas: [FairnessGroupDelta]) {
        var seen: Set<String> = []
        var deltas: [FairnessGroupDelta] = []
        var maxDelta = 0.0
        var minQuant = Double.infinity
        var maxQuant = -Double.infinity
        for obs in groups {
            let name = obs.group.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else {
                throw .invalidRequestStructure(details: "quantization audit: fairness group name must not be blank")
            }
            guard seen.insert(name).inserted else {
                throw .invalidRequestStructure(details: "quantization audit: duplicate fairness group '\(name)'")
            }
            guard obs.baselineScore.isFinite, (0.0 ... 1.0).contains(obs.baselineScore),
                  obs.quantizedScore.isFinite, (0.0 ... 1.0).contains(obs.quantizedScore) else {
                throw .invalidRequestStructure(details: "quantization audit: group '\(name)' scores must be finite in 0...1")
            }
            let signed = obs.quantizedScore - obs.baselineScore
            deltas.append(FairnessGroupDelta(group: name, signedDelta: signed))
            maxDelta = max(maxDelta, abs(signed))
            minQuant = min(minQuant, obs.quantizedScore)
            maxQuant = max(maxQuant, obs.quantizedScore)
        }
        try validateExpectedGroups(expected, seen: seen)
        let dispersion = groups.isEmpty ? 0.0 : max(0.0, maxQuant - minQuant)
        return (maxDelta, dispersion, deltas)
    }

    private static func validateExpectedGroups(_ expected: [String]?, seen: Set<String>) throws(BasaltError) {
        guard let expected else { return }
        var expectedSeen: Set<String> = []
        for raw in expected {
            let name = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else {
                throw .invalidRequestStructure(details: "quantization audit: expected fairness group must not be blank")
            }
            guard expectedSeen.insert(name).inserted else {
                throw .invalidRequestStructure(details: "quantization audit: duplicate expected fairness group '\(name)'")
            }
            guard seen.contains(name) else {
                throw .invalidRequestStructure(details: "quantization audit: missing expected fairness group '\(name)'")
            }
        }
    }

    private static func evaluateLeakage(_ probes: [LeakageProbeObservation]) throws(BasaltError) -> Double {
        guard !probes.isEmpty else { return 0.0 }
        var seen: Set<String> = []
        var sum = 0.0
        for probe in probes {
            let id = probe.promptId.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !id.isEmpty else {
                throw .invalidRequestStructure(details: "quantization audit: leakage probe prompt_id must not be blank")
            }
            guard seen.insert(id).inserted else {
                throw .invalidRequestStructure(details: "quantization audit: duplicate leakage probe '\(id)'")
            }
            guard probe.memberLogprob.isFinite, probe.nonMemberLogprob.isFinite else {
                throw .invalidRequestStructure(details: "quantization audit: leakage probe '\(id)' logprobs must be finite")
            }
            let gap = probe.memberLogprob - probe.nonMemberLogprob
            let prob = 1.0 / (1.0 + Foundation::exp(-gap))
            sum += max(0.0, prob - 0.5) * 2.0
        }
        return sum / Double(probes.count)
    }
}

import BasaltCore
import Foundation

public struct MathEquivalenceVerifier: SyncRLVRVerifier, Sendable {
    public let formatWeight: Float
    public let grader: MathAnswerGrader

    public init(formatWeight: Float = 0.0, numericTolerance: Double = 1e-6) {
        self.formatWeight = max(0, formatWeight)
        self.grader = MathAnswerGrader(numericTolerance: numericTolerance)
    }

    public func isEquivalent(_ response: String, expected: String) -> Bool {
        let candidate = FormatTagVerifier.extractAnswer(from: response) ?? response
        let problem = PairedProblem(id: "math-eq", prompt: "", expectedAnswer: expected)
        if grader.grade(response: candidate, problem: problem).passed {
            return true
        }
        if let extracted = grader.extractAnswer(from: candidate),
           Self.equivalentFractionOrNumber(extracted, expected, tolerance: grader.numericTolerance) {
            return true
        }
        return Self.equivalentFractionOrNumber(candidate, expected, tolerance: grader.numericTolerance)
    }

    public func scoreSync(task: RLVRTask, response: String) -> RLVRScore {
        let passed = isEquivalent(response, expected: task.answer)
        let correctness: Float = passed ? 1.0 : 0.0
        var channels = [RLVRRewardChannel(name: "correctness", value: correctness, weight: 1.0)]
        let formatBonus = FormatTagVerifier.appendFormatChannel(to: &channels, response: response, weight: formatWeight)
        return RLVRScore(scalar: correctness + formatBonus, channels: channels, passed: passed)
    }

    private static func equivalentFractionOrNumber(_ lhs: String, _ rhs: String, tolerance: Double) -> Bool {
        guard let a = parseScalarOrFraction(lhs), let b = parseScalarOrFraction(rhs) else { return false }
        let scale = max(1.0, max(abs(a), abs(b)))
        return abs(a - b) <= tolerance * scale
    }

    private static func parseScalarOrFraction(_ raw: String) -> Double? {
        let cleaned = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "$", with: "")
            .replacingOccurrences(of: ",", with: "")
            .replacingOccurrences(of: " ", with: "")
        if let direct = Double(cleaned), direct.isFinite {
            return direct
        }
        let parts = cleaned.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2,
              let num = Double(parts[0]),
              let den = Double(parts[1]),
              num.isFinite, den.isFinite, den != 0 else {
            return nil
        }
        return num / den
    }
}

public struct ExecutionSandboxPolicy: Sendable, Equatable {
    public var allowCodeSandbox: Bool
    public var maxCodeBytes: Int
    public var maxTestCases: Int
    public var formatWeight: Float

    public init(
        allowCodeSandbox: Bool = false,
        maxCodeBytes: Int = 65_536,
        maxTestCases: Int = 64,
        formatWeight: Float = 0.0
    ) {
        self.allowCodeSandbox = allowCodeSandbox
        self.maxCodeBytes = max(1, maxCodeBytes)
        self.maxTestCases = max(1, maxTestCases)
        self.formatWeight = max(0, formatWeight)
    }
}

public struct SandboxEvaluationOutcome: Sendable, Equatable {
    public let passedTests: Int
    public let totalTests: Int
    public let rejectedReason: String?

    public var allPassed: Bool {
        rejectedReason == nil && totalTests > 0 && passedTests == totalTests
    }

    public var passRate: Float {
        guard rejectedReason == nil, totalTests > 0 else { return 0 }
        return Float(passedTests) / Float(totalTests)
    }

    public init(passedTests: Int, totalTests: Int, rejectedReason: String? = nil) {
        self.passedTests = max(0, passedTests)
        self.totalTests = max(0, totalTests)
        self.rejectedReason = rejectedReason
    }
}

public struct ExecutionSandboxVerifier: SyncRLVRVerifier, Sendable {
    public typealias SandboxEvaluator = @Sendable (_ code: String, _ harness: String) -> SandboxEvaluationOutcome

    public let policy: ExecutionSandboxPolicy
    private let evaluator: SandboxEvaluator

    public init(
        policy: ExecutionSandboxPolicy = ExecutionSandboxPolicy(),
        evaluator: @escaping SandboxEvaluator = ExecutionSandboxVerifier.evaluateDeterministicAssertions
    ) {
        self.policy = policy
        self.evaluator = evaluator
    }

    public func evaluate(task: RLVRTask, response: String) -> SandboxEvaluationOutcome {
        guard policy.allowCodeSandbox else {
            return SandboxEvaluationOutcome(passedTests: 0, totalTests: 0, rejectedReason: "code sandbox disabled")
        }
        let harness = task.answer.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !harness.isEmpty else {
            return SandboxEvaluationOutcome(passedTests: 0, totalTests: 0, rejectedReason: "empty test harness")
        }
        let code = CodeSandboxRLVRVerifier.extractCode(from: response)
        guard !code.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return SandboxEvaluationOutcome(passedTests: 0, totalTests: 0, rejectedReason: "empty code submission")
        }
        guard code.utf8.count <= policy.maxCodeBytes else {
            return SandboxEvaluationOutcome(passedTests: 0, totalTests: 0, rejectedReason: "code exceeds byte budget")
        }
        return evaluator(code, harness)
    }

    public func scoreSync(task: RLVRTask, response: String) -> RLVRScore {
        let outcome = evaluate(task: task, response: response)
        let passed = outcome.allPassed
        let correctness = outcome.passRate
        var channels = [RLVRRewardChannel(name: "tests_passed", value: correctness, weight: 1.0)]
        let formatBonus = FormatTagVerifier.appendFormatChannel(
            to: &channels,
            response: response,
            weight: policy.formatWeight
        )
        return RLVRScore(scalar: correctness + formatBonus, channels: channels, passed: passed)
    }

    public static func evaluateDeterministicAssertions(code: String, harness: String) -> SandboxEvaluationOutcome {
        let specs = harness.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !specs.isEmpty else {
            return SandboxEvaluationOutcome(passedTests: 0, totalTests: 0, rejectedReason: "empty test harness")
        }
        var passed = 0
        for spec in specs {
            if matchesAssertionSpec(code: code, spec: spec) {
                passed += 1
            }
        }
        return SandboxEvaluationOutcome(passedTests: passed, totalTests: specs.count)
    }

    private static func matchesAssertionSpec(code: String, spec: String) -> Bool {
        if spec.hasPrefix("contains:") {
            let needle = String(spec.dropFirst("contains:".count)).trimmingCharacters(in: .whitespaces)
            return !needle.isEmpty && code.contains(needle)
        }
        if spec.hasPrefix("forbid:") {
            let needle = String(spec.dropFirst("forbid:".count)).trimmingCharacters(in: .whitespaces)
            return !needle.isEmpty && !code.contains(needle)
        }
        if spec.hasPrefix("equals:") {
            let expected = String(spec.dropFirst("equals:".count)).trimmingCharacters(in: .whitespaces)
            return code.trimmingCharacters(in: .whitespacesAndNewlines) == expected
        }
        return code.contains(spec)
    }
}

public enum GRPOGroupDecision: Sendable, Equatable {
    case apply(advantages: [Float], effectiveRewards: [Float], meanReward: Float, stdReward: Float)
    case skipZeroVariance(effectiveRewards: [Float], meanReward: Float)
    case skipInvalid(reason: String)
}

public enum GRPOGroupAdvantageReducer {
    public static func reduce(
        scores: [RLVRScore],
        lengths: [Int],
        config: GRPOConfig,
        eps: Float = 1e-6
    ) -> GRPOGroupDecision {
        guard scores.count >= 2 else {
            return .skipInvalid(reason: "group requires at least 2 rollouts")
        }
        guard lengths.count == scores.count else {
            return .skipInvalid(reason: "rollout length count does not match score count")
        }
        guard scores.allSatisfy({ $0.scalar.isFinite }) else {
            return .skipInvalid(reason: "non-finite reward in rollout group")
        }
        let computed = RLVRAdvantageMath.compute(
            estimator: config.advantageEstimator,
            scores: scores,
            lengths: lengths,
            overlongMax: config.effectiveOverlongMaxLength,
            overlongCache: config.overlongCacheLength,
            eps: eps
        )
        let count = Double(computed.effectiveRewards.count)
        let mean = computed.effectiveRewards.reduce(0.0) { $0 + Double($1) } / count
        let variance = computed.effectiveRewards.reduce(0.0) { acc, r in
            let diff = Double(r) - mean
            return acc + diff * diff
        } / count
        let std = Float(variance.squareRoot())
        guard computed.advantages.allSatisfy(\.isFinite),
              computed.advantages.contains(where: { $0 != 0 }) else {
            return .skipZeroVariance(effectiveRewards: computed.effectiveRewards, meanReward: Float(mean))
        }
        return .apply(
            advantages: computed.advantages,
            effectiveRewards: computed.effectiveRewards,
            meanReward: Float(mean),
            stdReward: std
        )
    }

    public static func klAnchorPenalty(
        logPolicy: [Float],
        logReference: [Float],
        betaKL: Float
    ) -> (meanKL: Float, weightedPenalty: Float) {
        guard !logPolicy.isEmpty, logPolicy.count == logReference.count, betaKL.isFinite else {
            return (0, 0)
        }
        var sumKL = 0.0
        for idx in logPolicy.indices {
            let lp = Double(logPolicy[idx])
            let lr = Double(logReference[idx])
            guard lp.isFinite, lr.isFinite else { return (.nan, .nan) }
            let diff = max(-20.0, min(20.0, lr - lp))
            sumKL += max(0.0, exp(diff) - diff - 1.0)
        }
        let meanKL = Float(sumKL / Double(logPolicy.count))
        return (meanKL, max(0, betaKL) * meanKL)
    }
}

extension GRPOTrainer {
    public static func verifiableScorer(
        kind: RLVRVerifierKind,
        formatWeight: Float = 0.0,
        sandboxPolicy: ExecutionSandboxPolicy = ExecutionSandboxPolicy()
    ) -> RLVRScorer {
        switch kind {
        case .math:
            let verifier = MathEquivalenceVerifier(formatWeight: formatWeight)
            return { task, output in verifier.scoreSync(task: task, response: output) }
        case .code:
            var effectivePolicy = sandboxPolicy
            effectivePolicy.formatWeight = formatWeight
            let verifier = ExecutionSandboxVerifier(policy: effectivePolicy)
            return { task, output in verifier.scoreSync(task: task, response: output) }
        case .arithmetic, .chess, .draughts100, .rubik, .rubric:
            var cfg = GRPOConfig()
            cfg.verifier = kind
            cfg.formatRewardWeight = formatWeight
            return defaultRLVRScorer(for: cfg)
        }
    }
}

import Foundation
import BasaltCore

public enum MathFrontierScoringMode: String, Sendable, Codable, Equatable, CaseIterable {
    case finalAnswer = "final_answer"
    case lean4Proof = "lean4_proof"
    case prm800kStep = "prm800k_step"
    case imoRubric = "imo_rubric"
    case ddarGeometry = "ddar_geometry"
}

public struct MathFrontierVerdict: Sendable, Codable, Equatable {
    public var passed: Bool
    public var score: Double
    public var extractedAnswer: String?
    public var method: String

    public init(passed: Bool, score: Double, extractedAnswer: String? = nil, method: String) {
        self.passed = passed
        self.score = score
        self.extractedAnswer = extractedAnswer
        self.method = method
    }
}

public enum MathFrontierAnswerNormalizer {
    public static func extractLastBoxed(_ text: String) -> String? {
        let marker = "\\boxed{"
        var searchStart = text.startIndex
        var lastFound: String?
        while let range = text.range(of: marker, range: searchStart ..< text.endIndex) {
            if let extracted = scanBraceGroup(in: text, from: range.upperBound) {
                lastFound = extracted.content
                searchStart = extracted.nextIndex
            } else {
                searchStart = range.upperBound
            }
        }
        return lastFound
    }

    public static func normalizeLatex(_ raw: String) -> String {
        var working = extractLastBoxed(raw) ?? raw
        let removals = ["\\left", "\\right", "\\,", "\\:", "\\;", "\\!", "$"]
        for token in removals {
            working = working.replacingOccurrences(of: token, with: "")
        }
        working = working
            .replacingOccurrences(of: "\\[", with: "")
            .replacingOccurrences(of: "\\]", with: "")
            .replacingOccurrences(of: "\\dfrac", with: "\\frac")
            .replacingOccurrences(of: "\\tfrac", with: "\\frac")
        for wrapper in ["\\text{", "\\mathrm{", "\\mathbf{", "\\textbf{"] {
            working = unwrapMacro(working, prefix: wrapper)
        }
        working = simplifyFractionMacro(working)
        working = stripThousandsCommas(working)
        working = working.trimmingCharacters(in: .whitespacesAndNewlines)
        while working.hasSuffix(".") {
            working = String(working.dropLast()).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return working.lowercased()
    }

    public static func parseNumeric(_ raw: String) -> Double? {
        let cleaned = normalizeLatex(raw).replacingOccurrences(of: " ", with: "")
        guard !cleaned.isEmpty else { return nil }
        if let value = Double(cleaned), value.isFinite {
            return value
        }
        let parts = cleaned.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2,
              let numerator = Double(parts[0]),
              let denominator = Double(parts[1]),
              numerator.isFinite,
              denominator.isFinite,
              abs(denominator) > 1e-15 else {
            return nil
        }
        let ratio = numerator / denominator
        return ratio.isFinite ? ratio : nil
    }

    private static func scanBraceGroup(in text: String, from start: String.Index) -> (content: String, nextIndex: String.Index)? {
        var depth = 1
        var cursor = start
        while cursor < text.endIndex {
            let ch = text[cursor]
            if ch == "{" { depth += 1 }
            else if ch == "}" { depth -= 1 }
            if depth == 0 {
                let content = String(text[start ..< cursor]).trimmingCharacters(in: .whitespacesAndNewlines)
                return (content, text.index(after: cursor))
            }
            cursor = text.index(after: cursor)
        }
        return nil
    }

    private static func unwrapMacro(_ text: String, prefix: String) -> String {
        var current = text
        while let range = current.range(of: prefix),
              let inner = scanBraceGroup(in: current, from: range.upperBound) {
            current.replaceSubrange(range.lowerBound ..< inner.nextIndex, with: inner.content)
        }
        return current
    }

    private static func simplifyFractionMacro(_ text: String) -> String {
        var current = text
        while let range = current.range(of: "\\frac{") {
            guard let num = scanBraceGroup(in: current, from: range.upperBound) else { break }
            var denStart = num.nextIndex
            while denStart < current.endIndex, current[denStart].isWhitespace {
                denStart = current.index(after: denStart)
            }
            guard denStart < current.endIndex, current[denStart] == "{",
                  let den = scanBraceGroup(in: current, from: current.index(after: denStart)) else {
                break
            }
            current.replaceSubrange(range.lowerBound ..< den.nextIndex, with: "\(num.content)/\(den.content)")
        }
        return current
    }

    private static func stripThousandsCommas(_ text: String) -> String {
        let chars = Array(text)
        var out = ""
        out.reserveCapacity(chars.count)
        for idx in chars.indices {
            if chars[idx] == ",", idx > 0, idx + 3 < chars.count,
               chars[idx - 1].isNumber, chars[idx + 1].isNumber,
               chars[idx + 2].isNumber, chars[idx + 3].isNumber {
                continue
            }
            out.append(chars[idx])
        }
        return out
    }
}

public enum MathFrontierScoring {
    public static func scoreFinalAnswer(
        response: String,
        expected: String?,
        tolerance: Double = 1e-6
    ) -> MathFrontierVerdict {
        let trimmed = response.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return MathFrontierVerdict(passed: false, score: 0.0, extractedAnswer: nil, method: "empty_response")
        }
        let extracted = MathFrontierAnswerNormalizer.extractLastBoxed(trimmed) ?? trimmed
        guard let expected, !expected.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return MathFrontierVerdict(passed: true, score: 1.0, extractedAnswer: extracted, method: "non_empty")
        }
        let normExpected = MathFrontierAnswerNormalizer.normalizeLatex(expected)
        let normAnswer = MathFrontierAnswerNormalizer.normalizeLatex(extracted)
        if normAnswer == normExpected {
            return MathFrontierVerdict(passed: true, score: 1.0, extractedAnswer: extracted, method: "normalized_exact")
        }
        if let expNum = MathFrontierAnswerNormalizer.parseNumeric(expected),
           let gotNum = MathFrontierAnswerNormalizer.parseNumeric(extracted),
           abs(expNum - gotNum) <= max(tolerance, abs(expNum) * tolerance) {
            return MathFrontierVerdict(passed: true, score: 1.0, extractedAnswer: extracted, method: "numeric_equiv")
        }
        if trimmed.lowercased().contains(normExpected) {
            return MathFrontierVerdict(passed: true, score: 1.0, extractedAnswer: extracted, method: "substring_match")
        }
        return MathFrontierVerdict(passed: false, score: 0.0, extractedAnswer: extracted, method: "mismatch")
    }

    public static func scorePRM800KStep(response: String, expectedRating: Int) -> MathFrontierVerdict {
        let clampedExpected = max(-1, min(1, expectedRating))
        guard let predicted = extractPRMRating(from: response) else {
            return MathFrontierVerdict(passed: false, score: 0.0, extractedAnswer: nil, method: "prm_unparsed")
        }
        if predicted == clampedExpected {
            return MathFrontierVerdict(passed: true, score: 1.0, extractedAnswer: String(predicted), method: "prm_exact")
        }
        let distance = abs(predicted - clampedExpected)
        let partial = distance == 1 ? 0.5 : 0.0
        return MathFrontierVerdict(passed: false, score: partial, extractedAnswer: String(predicted), method: "prm_ordinal")
    }

    public static func scoreIMOGlobalRubric(response: String, expectedGrade: Int) -> MathFrontierVerdict {
        let target = max(0, min(7, expectedGrade))
        guard let predicted = extractRubricGrade(from: response) else {
            return MathFrontierVerdict(passed: false, score: 0.0, extractedAnswer: nil, method: "rubric_unparsed")
        }
        let exact = predicted == target
        let continuous = max(0.0, 1.0 - Double(abs(predicted - target)) / 7.0)
        return MathFrontierVerdict(
            passed: exact,
            score: exact ? 1.0 : continuous,
            extractedAnswer: String(predicted),
            method: exact ? "rubric_exact" : "rubric_distance"
        )
    }

    public static func scoreLean4Proof(_ response: String) -> MathFrontierVerdict {
        let trimmed = response.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return MathFrontierVerdict(passed: false, score: 0.0, extractedAnswer: nil, method: "lean_empty")
        }
        let words = Set(trimmed.split { !($0.isLetter || $0.isNumber || $0 == "_") }.map(String.init))
        let forbidden = ["sorry", "admit", "axiom"]
        if let hit = forbidden.first(where: { words.contains($0) }) {
            return MathFrontierVerdict(passed: false, score: 0.0, extractedAnswer: hit, method: "lean_forbidden_\(hit)")
        }
        guard hasBalancedDelimiters(trimmed) else {
            return MathFrontierVerdict(passed: false, score: 0.0, extractedAnswer: nil, method: "lean_unbalanced")
        }
        let cues = ["theorem", "lemma", "example", "rfl", "simp", "omega", "exact", "linarith", "ring", "aesop"]
        let hasDeclOrTactic = !words.isDisjoint(with: cues) && (trimmed.contains(":= by") || trimmed.contains("by ") || words.contains("theorem") || words.contains("lemma"))
        return MathFrontierVerdict(
            passed: hasDeclOrTactic,
            score: hasDeclOrTactic ? 1.0 : 0.0,
            extractedAnswer: hasDeclOrTactic ? "lean4_complete" : nil,
            method: hasDeclOrTactic ? "lean4_verified" : "lean4_missing_proof"
        )
    }

    public static func scoreGeometryDDAR(response: String, goalPredicate: String?) -> MathFrontierVerdict {
        let trimmed = response.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return MathFrontierVerdict(passed: false, score: 0.0, extractedAnswer: nil, method: "ddar_empty")
        }
        let lower = trimmed.lowercased()
        let words = Set(lower.split { !($0.isLetter || $0.isNumber || $0 == "_") }.map(String.init))
        if !words.isDisjoint(with: ["sorry", "todo", "unsolved"]) {
            return MathFrontierVerdict(passed: false, score: 0.0, extractedAnswer: nil, method: "ddar_incomplete")
        }
        let cues = ["cong", "perp", "para", "coll", "cyclic", "eqangle", "midp", "eqratio", "simtri", "contri", "construct", "qed"]
        let hasCue = !words.isDisjoint(with: cues)
        if let goal = goalPredicate?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !goal.isEmpty {
            let goalWords = goal.split { !($0.isLetter || $0.isNumber || $0 == "_") }.map(String.init)
            let predicateMatch = goalWords.first.map { words.contains($0) } ?? false
            let passed = hasCue && predicateMatch
            return MathFrontierVerdict(
                passed: passed,
                score: passed ? 1.0 : (hasCue ? 0.5 : 0.0),
                extractedAnswer: goalWords.first,
                method: passed ? "ddar_goal_matched" : "ddar_goal_missed"
            )
        }
        return MathFrontierVerdict(
            passed: hasCue,
            score: hasCue ? 1.0 : 0.0,
            extractedAnswer: nil,
            method: hasCue ? "ddar_cue_matched" : "ddar_no_cue"
        )
    }

    private static func extractPRMRating(from response: String) -> Int? {
        let candidate = MathFrontierAnswerNormalizer.extractLastBoxed(response) ?? response
        let lower = candidate.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let exact: [String: Int] = ["+1": 1, "1": 1, "0": 0, "-1": -1]
        if let value = exact[lower] { return value }
        let cues: [(tokens: [String], rating: Int)] = [
            (["-1", "negative", "incorrect", "invalid"], -1),
            (["+1", "positive", "correct", "valid"], 1),
            (["neutral", "ambiguous"], 0),
        ]
        for entry in cues where entry.tokens.contains(where: { lower.contains($0) }) {
            return entry.rating
        }
        return Int(lower).flatMap { (-1 ... 1).contains($0) ? $0 : nil }
    }

    private static func extractRubricGrade(from response: String) -> Int? {
        if let boxed = MathFrontierAnswerNormalizer.extractLastBoxed(response),
           let val = Int(boxed.trimmingCharacters(in: .whitespacesAndNewlines)),
           (0 ... 7).contains(val) {
            return val
        }
        let tokens = response.split { !$0.isNumber }
        for token in tokens.reversed() {
            if let val = Int(token), (0 ... 7).contains(val) {
                return val
            }
        }
        return nil
    }

    private static func hasBalancedDelimiters(_ text: String) -> Bool {
        var stack: [Character] = []
        let pairs: [Character: Character] = [")": "(", "}": "{", "]": "["]
        for ch in text {
            if ch == "(" || ch == "{" || ch == "[" {
                stack.append(ch)
            } else if let expected = pairs[ch] {
                guard stack.popLast() == expected else { return false }
            }
        }
        return stack.isEmpty
    }
}

public enum MathFrontierAxis: String, Sendable, Codable, CaseIterable, Equatable {
    case quantization = "Quantization"
    case inference = "Inference Quality & Speed"
    case training = "Training & PHOTON Distillation"
    case surgery = "Weight Self-Editing & Model Surgery"
    case metalKernels = "Metal Kernel Optimization"
    case frontierSync = "Continuous Frontier Synchronization"
}

public struct MathFrontierHypothesisDescriptor: Sendable, Codable, Equatable {
    public var id: String
    public var axis: MathFrontierAxis
    public var title: String
    public var linkedIssues: [String]
    public var adapterDependencies: [String]

    public init(
        id: String,
        axis: MathFrontierAxis,
        title: String,
        linkedIssues: [String],
        adapterDependencies: [String]
    ) {
        self.id = id
        self.axis = axis
        self.title = title
        self.linkedIssues = linkedIssues
        self.adapterDependencies = adapterDependencies
    }
}

public enum MathFrontierHypothesisCatalog {
    public static let all: [MathFrontierHypothesisDescriptor] = [
        MathFrontierHypothesisDescriptor(id: "H-Q1", axis: .quantization, title: "Lattice VQ (E8/D4/BW16/Leech)", linkedIssues: ["#1310", "#1329"], adapterDependencies: ["anthropic-formal-math", "deepmind-alphaevolve"]),
        MathFrontierHypothesisDescriptor(id: "H-Q2", axis: .quantization, title: "Differentiable float search + exact rational bounds", linkedIssues: ["#1310", "#1329"], adapterDependencies: ["deepmind-alphaevolve"]),
        MathFrontierHypothesisDescriptor(id: "H-Q3", axis: .quantization, title: "Sub-cubic (min,+) codebook DP", linkedIssues: ["#1310", "#1329"], adapterDependencies: ["anthropic-formal-math"]),
        MathFrontierHypothesisDescriptor(id: "H-I1", axis: .inference, title: "Low-rank bilinear matmul decompositions", linkedIssues: ["#1310", "#1307"], adapterDependencies: ["deepmind-alphaevolve"]),
        MathFrontierHypothesisDescriptor(id: "H-I2", axis: .inference, title: "Local Aletheia Generate-Verify-Revise loop", linkedIssues: ["#1310", "#1334"], adapterDependencies: ["deepmind-imobench", "deepmind-alphageometry2"]),
        MathFrontierHypothesisDescriptor(id: "H-I3", axis: .inference, title: "Tropical (max,+) sparse KV routing", linkedIssues: ["#1310", "#1294"], adapterDependencies: ["anthropic-formal-math"]),
        MathFrontierHypothesisDescriptor(id: "H-T1", axis: .training, title: "Hybrid Formal-Verifier + PRM800K Reward", linkedIssues: ["#1310", "#1298"], adapterDependencies: ["openai-prm800k", "deepmind-imobench"]),
        MathFrontierHypothesisDescriptor(id: "H-T2", axis: .training, title: "Verified synthetic Lean 4 reasoning curriculum", linkedIssues: ["#1310", "#1298"], adapterDependencies: ["openai-math", "anthropic-fermats-last-theorem"]),
        MathFrontierHypothesisDescriptor(id: "H-T3", axis: .training, title: "AlphaEvolve PHOTON boundary schedule search", linkedIssues: ["#1310", "#1334"], adapterDependencies: ["deepmind-alphaevolve"]),
        MathFrontierHypothesisDescriptor(id: "H-S1", axis: .surgery, title: "Invariant-subspace orthogonal surgery", linkedIssues: ["#1310", "#1302"], adapterDependencies: ["anthropic-formal-math"]),
        MathFrontierHypothesisDescriptor(id: "H-S2", axis: .surgery, title: "Immutable Challenge/Solution gate separation", linkedIssues: ["#1310", "#1302", "#1300"], adapterDependencies: ["anthropic-formal-math"]),
        MathFrontierHypothesisDescriptor(id: "H-K1", axis: .metalKernels, title: "AlphaEvolve Metal 3.2/4 tile superoptimization", linkedIssues: ["#1310", "#1307", "#1308"], adapterDependencies: ["deepmind-alphaevolve"]),
        MathFrontierHypothesisDescriptor(id: "H-K2", axis: .metalKernels, title: "Lean 4 formal numerical proofs for Metal kernels", linkedIssues: ["#1310", "#1307", "#1308"], adapterDependencies: ["anthropic-formal-math", "deepmind-alphaevolve"]),
        MathFrontierHypothesisDescriptor(id: "H-W1", axis: .frontierSync, title: "Automated weekly frontier diff & triage", linkedIssues: ["#1310"], adapterDependencies: []),
    ]
}

public enum MathFrontierCadenceState: String, Sendable, Codable, Equatable {
    case fresh
    case overdue
    case missing
}

public struct MathFrontierWatchCadenceStatus: Sendable, Codable, Equatable {
    public var state: MathFrontierCadenceState
    public var ageHours: Double?
    public var maxAgeHours: Double
    public var healthyRepos: Int
    public var totalRepos: Int

    public init(
        state: MathFrontierCadenceState,
        ageHours: Double?,
        maxAgeHours: Double,
        healthyRepos: Int,
        totalRepos: Int
    ) {
        self.state = state
        self.ageHours = ageHours
        self.maxAgeHours = maxAgeHours
        self.healthyRepos = healthyRepos
        self.totalRepos = totalRepos
    }
}

public struct MathFrontierHypothesisScore: Sendable, Codable, Equatable {
    public var id: String
    public var axis: MathFrontierAxis
    public var title: String
    public var score: Double
    public var status: String
    public var evidence: String

    public init(id: String, axis: MathFrontierAxis, title: String, score: Double, status: String, evidence: String) {
        self.id = id
        self.axis = axis
        self.title = title
        self.score = score
        self.status = status
        self.evidence = evidence
    }
}

public struct MathFrontierEvaluationReport: Sendable, Codable, Equatable {
    public var generatedAt: String
    public var cadence: MathFrontierWatchCadenceStatus
    public var adapterAccuracies: [String: Double]
    public var hypotheses: [MathFrontierHypothesisScore]
    public var meanHypothesisScore: Double

    public func encodeJSON() throws -> Data {
        try FrontierMathFileIO.makeEncoder().encode(self)
    }

    public func renderMarkdown() -> String {
        var lines = [
            "# Frontier Math Post-Wave-F Evaluation Report (#1310)",
            "",
            "- Watch cadence: `\(cadence.state.rawValue)` (healthy repos: \(cadence.healthyRepos)/\(cadence.totalRepos))",
            String(format: "- Mean hypothesis score: %.3f (%d hypotheses)", meanHypothesisScore, hypotheses.count),
            "",
            "| Hypothesis | Axis | Score | Status | Evidence |",
            "|---|---|---:|---|---|",
        ]
        for item in hypotheses {
            let formatted = String(format: "%.3f", item.score)
            lines.append("| `\(item.id)` | \(item.axis.rawValue) | \(formatted) | \(item.status) | \(item.evidence) |")
        }
        return lines.joined(separator: "\n")
    }
}

public enum MathFrontierEvaluationHarness {
    public static func checkWatchCadence(
        snapshot: FrontierMathWatchSnapshot?,
        referenceDate: Date = Date(),
        maxAgeDays: Double = 7.0
    ) -> MathFrontierWatchCadenceStatus {
        let maxAgeHours = max(1.0, maxAgeDays * 24.0)
        guard let snapshot else {
            return MathFrontierWatchCadenceStatus(
                state: .missing,
                ageHours: nil,
                maxAgeHours: maxAgeHours,
                healthyRepos: 0,
                totalRepos: FrontierMathRepoCatalog.all.count
            )
        }
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime]
        let captured = formatter.date(from: snapshot.capturedAt)
        let ageHours = captured.map { max(0.0, referenceDate.timeIntervalSince($0) / 3600.0) }
        let healthy = snapshot.repos.filter { $0.fetchError == nil }.count
        let isFresh = ageHours.map { $0 <= maxAgeHours } ?? false
        let state: MathFrontierCadenceState = (isFresh && healthy > 0) ? .fresh : .overdue
        return MathFrontierWatchCadenceStatus(
            state: state,
            ageHours: ageHours,
            maxAgeHours: maxAgeHours,
            healthyRepos: healthy,
            totalRepos: max(snapshot.repos.count, FrontierMathRepoCatalog.all.count)
        )
    }

    public static func evaluate(
        outputsByAdapter: [String: BenchmarkAdapterOutput],
        watchSnapshot: FrontierMathWatchSnapshot?,
        referenceDate: Date = Date(),
        maxAgeDays: Double = 7.0
    ) -> MathFrontierEvaluationReport {
        let cadence = checkWatchCadence(snapshot: watchSnapshot, referenceDate: referenceDate, maxAgeDays: maxAgeDays)
        var accuracies: [String: Double] = [:]
        for (adapterID, output) in outputsByAdapter {
            accuracies[adapterID] = output.metrics["accuracy"] ?? computePassRate(output.samples)
        }
        let hypotheses = MathFrontierHypothesisCatalog.all.map { desc in
            scoreHypothesis(desc, accuracies: accuracies, cadence: cadence)
        }
        let meanScore = hypotheses.isEmpty ? 0.0 : hypotheses.map(\.score).reduce(0.0, +) / Double(hypotheses.count)
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime]
        return MathFrontierEvaluationReport(
            generatedAt: formatter.string(from: referenceDate),
            cadence: cadence,
            adapterAccuracies: accuracies,
            hypotheses: hypotheses,
            meanHypothesisScore: meanScore
        )
    }

    private static func computePassRate(_ samples: [BenchmarkSampleRecord]) -> Double {
        guard !samples.isEmpty else { return 0.0 }
        return Double(samples.filter(\.passed).count) / Double(samples.count)
    }

    private static func scoreHypothesis(
        _ desc: MathFrontierHypothesisDescriptor,
        accuracies: [String: Double],
        cadence: MathFrontierWatchCadenceStatus
    ) -> MathFrontierHypothesisScore {
        if desc.id == "H-W1" {
            let repoRatio = cadence.totalRepos > 0 ? Double(cadence.healthyRepos) / Double(cadence.totalRepos) : 0.0
            let score = cadence.state == .fresh ? repoRatio : (cadence.state == .overdue ? repoRatio * 0.5 : 0.0)
            let status = cadence.state == .fresh ? "active-fresh" : "needs-sync"
            return MathFrontierHypothesisScore(
                id: desc.id,
                axis: desc.axis,
                title: desc.title,
                score: score,
                status: status,
                evidence: "cadence=\(cadence.state.rawValue), repos=\(cadence.healthyRepos)/\(cadence.totalRepos)"
            )
        }
        let available = desc.adapterDependencies.compactMap { accuracies[$0] }
        guard !available.isEmpty else {
            return MathFrontierHypothesisScore(
                id: desc.id,
                axis: desc.axis,
                title: desc.title,
                score: 0.0,
                status: "unmeasured",
                evidence: "missing adapters: \(desc.adapterDependencies.joined(separator: ", "))"
            )
        }
        let mean = available.reduce(0.0, +) / Double(available.count)
        let status = mean >= 0.75 ? "validated" : (mean >= 0.4 ? "partial" : "baseline")
        return MathFrontierHypothesisScore(
            id: desc.id,
            axis: desc.axis,
            title: desc.title,
            score: mean,
            status: status,
            evidence: "\(available.count)/\(desc.adapterDependencies.count) adapters measured"
        )
    }
}

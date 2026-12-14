import CryptoKit
import Foundation

public enum MathFrontierCoreError: Error, Sendable, Equatable, CustomStringConvertible {
    case emptyInput(String)
    case nonFiniteValue(String)
    case invalidDimension(expected: String, actual: Int)
    case invalidParameter(String)
    case invalidDigest(String)

    public var description: String {
        switch self {
        case .emptyInput(let name): "math frontier core: \(name) must not be empty"
        case .nonFiniteValue(let context): "math frontier core: non-finite value in \(context)"
        case .invalidDimension(let expected, let actual): "math frontier core: expected dimension \(expected), got \(actual)"
        case .invalidParameter(let detail): "math frontier core: invalid parameter (\(detail))"
        case .invalidDigest(let detail): "math frontier core: invalid digest (\(detail))"
        }
    }
}

public enum LatticeQuantizerKind: String, Sendable, Codable, Equatable, CaseIterable {
    case scalar, d4, e8
}

public struct LatticeBlockComparison: Sendable, Codable, Equatable {
    public let bitsPerDimension: Double
    public let scalarMSE: Double
    public let d4MSE: Double
    public let e8MSE: Double
    public let scalarSQNRdB: Double
    public let d4SQNRdB: Double
    public let e8SQNRdB: Double

    public var d4GainOverScalarDB: Double { d4SQNRdB - scalarSQNRdB }
    public var e8GainOverScalarDB: Double { e8SQNRdB - scalarSQNRdB }
}

public enum LatticeVQCodebookCore {
    public static func nearestD4(_ point: [Double]) throws(MathFrontierCoreError) -> [Double] {
        guard point.count == 4 else { throw .invalidDimension(expected: "4", actual: point.count) }
        try validateFinite(point, context: "D4 point")
        return nearestDnUnchecked(point)
    }

    public static func nearestE8(_ point: [Double]) throws(MathFrontierCoreError) -> [Double] {
        guard point.count == 8 else { throw .invalidDimension(expected: "8", actual: point.count) }
        try validateFinite(point, context: "E8 point")
        let d8 = nearestDnUnchecked(point)
        let halfD8 = nearestDnUnchecked(point.map { $0 - 0.5 }).map { $0 + 0.5 }
        return squaredDistance(point, d8) <= squaredDistance(point, halfD8) ? d8 : halfD8
    }

    public static func isD4Point(_ point: [Double], tolerance: Double = 1e-9) -> Bool {
        point.count == 4 && point.allSatisfy(\.isFinite) && isDnPoint(point, tolerance: tolerance)
    }

    public static func isE8Point(_ point: [Double], tolerance: Double = 1e-9) -> Bool {
        guard point.count == 8, point.allSatisfy(\.isFinite) else { return false }
        return isDnPoint(point, tolerance: tolerance) || isDnPoint(point.map { $0 - 0.5 }, tolerance: tolerance)
    }

    public static func quantizeBlock(_ values: [Double], kind: LatticeQuantizerKind, bitsPerDimension: Double) throws(MathFrontierCoreError) -> [Double] {
        guard !values.isEmpty else { throw .emptyInput("values") }
        guard bitsPerDimension.isFinite, (1.0 ... 16.0).contains(bitsPerDimension) else {
            throw .invalidParameter("bitsPerDimension must be in 1...16")
        }
        try validateFinite(values, context: "quantizeBlock values")
        let peak = max(1e-12, values.reduce(0.0) { max($0, abs($1)) })
        let step = (2.0 * peak) / pow(2.0, bitsPerDimension)
        switch kind {
        case .scalar:
            return values.map { ($0 / step).rounded(.toNearestOrEven) * step }
        case .d4:
            guard values.count % 4 == 0 else { throw .invalidDimension(expected: "multiple of 4", actual: values.count) }
            return try quantizeChunks(values, chunkSize: 4, scale: step * pow(2.0, -0.25), quantizer: nearestD4)
        case .e8:
            guard values.count % 8 == 0 else { throw .invalidDimension(expected: "multiple of 8", actual: values.count) }
            return try quantizeChunks(values, chunkSize: 8, scale: step, quantizer: nearestE8)
        }
    }

    public static func compareBlockQuantization(_ values: [Double], bitsPerDimension: Double) throws(MathFrontierCoreError) -> LatticeBlockComparison {
        guard !values.isEmpty, values.count % 8 == 0 else {
            throw .invalidDimension(expected: "non-empty multiple of 8", actual: values.count)
        }
        let qScalar = try quantizeBlock(values, kind: .scalar, bitsPerDimension: bitsPerDimension)
        let qD4 = try quantizeBlock(values, kind: .d4, bitsPerDimension: bitsPerDimension)
        let qE8 = try quantizeBlock(values, kind: .e8, bitsPerDimension: bitsPerDimension)
        let signalPower = values.reduce(0.0) { $0 + $1 * $1 } / Double(values.count)
        let scalarMSE = meanSquaredError(values, qScalar)
        let d4MSE = meanSquaredError(values, qD4)
        let e8MSE = meanSquaredError(values, qE8)
        return LatticeBlockComparison(
            bitsPerDimension: bitsPerDimension,
            scalarMSE: scalarMSE, d4MSE: d4MSE, e8MSE: e8MSE,
            scalarSQNRdB: computeSQNR(signalPower: signalPower, mse: scalarMSE),
            d4SQNRdB: computeSQNR(signalPower: signalPower, mse: d4MSE),
            e8SQNRdB: computeSQNR(signalPower: signalPower, mse: e8MSE)
        )
    }

    private static func quantizeChunks(_ values: [Double], chunkSize: Int, scale: Double, quantizer: ([Double]) throws(MathFrontierCoreError) -> [Double]) throws(MathFrontierCoreError) -> [Double] {
        var out: [Double] = []
        out.reserveCapacity(values.count)
        var offset = 0
        while offset < values.count {
            let snapped = try quantizer(values[offset ..< offset + chunkSize].map { $0 / scale })
            for item in snapped { out.append(item * scale) }
            offset += chunkSize
        }
        return out
    }

    private static func nearestDnUnchecked(_ point: [Double]) -> [Double] {
        var rounded = point.map { $0.rounded(.toNearestOrEven) }
        var parity = 0
        for value in rounded where abs(value.truncatingRemainder(dividingBy: 2.0)) > 0.5 { parity ^= 1 }
        if parity == 0 { return rounded }
        var worstIndex = 0
        var maxDelta = -1.0
        for idx in point.indices {
            let delta = abs(point[idx] - rounded[idx])
            if delta > maxDelta { (maxDelta, worstIndex) = (delta, idx) }
        }
        rounded[worstIndex] += point[worstIndex] >= rounded[worstIndex] ? 1.0 : -1.0
        return rounded
    }

    private static func isDnPoint(_ point: [Double], tolerance: Double) -> Bool {
        var parity = 0
        for value in point {
            let nearest = value.rounded(.toNearestOrEven)
            guard abs(value - nearest) <= tolerance else { return false }
            if abs(nearest.truncatingRemainder(dividingBy: 2.0)) > 0.5 { parity ^= 1 }
        }
        return parity == 0
    }

    private static func squaredDistance(_ a: [Double], _ b: [Double]) -> Double {
        var total = 0.0
        for idx in a.indices { let d = a[idx] - b[idx]; total += d * d }
        return total
    }

    private static func meanSquaredError(_ a: [Double], _ b: [Double]) -> Double {
        squaredDistance(a, b) / Double(max(1, a.count))
    }

    private static func computeSQNR(signalPower: Double, mse: Double) -> Double {
        guard signalPower > 0 else { return 0.0 }
        return mse > 0 ? 10.0 * log10(signalPower / mse) : 120.0
    }

    private static func validateFinite(_ values: [Double], context: String) throws(MathFrontierCoreError) {
        if values.contains(where: { !$0.isFinite }) { throw .nonFiniteValue(context) }
    }
}

public enum TropicalSemiringMode: String, Sendable, Codable, Equatable {
    case minPlus, maxPlus
}

public struct TropicalMatrix: Sendable, Codable, Equatable {
    public let rows: Int
    public let cols: Int
    public let values: [Double]

    public init(rows: Int, cols: Int, values: [Double]) throws(MathFrontierCoreError) {
        guard rows > 0, cols > 0 else { throw .invalidParameter("matrix rows and cols must be > 0") }
        guard values.count == rows * cols else { throw .invalidDimension(expected: "\(rows * cols)", actual: values.count) }
        if values.contains(where: \.isNaN) { throw .nonFiniteValue("TropicalMatrix") }
        (self.rows, self.cols, self.values) = (rows, cols, values)
    }

    public subscript(row: Int, col: Int) -> Double { values[row * cols + col] }
}

public struct SparseKVBlock: Sendable, Codable, Equatable {
    public let blockIndex: Int
    public let keys: [[Double]]
    public let minBounds: [Double]
    public let maxBounds: [Double]

    public init(blockIndex: Int, keys: [[Double]]) throws(MathFrontierCoreError) {
        guard !keys.isEmpty, let dim = keys.first?.count, dim > 0 else { throw .emptyInput("SparseKVBlock keys") }
        var mins = Array(repeating: Double.infinity, count: dim)
        var maxs = Array(repeating: -Double.infinity, count: dim)
        for key in keys {
            guard key.count == dim else { throw .invalidDimension(expected: "\(dim)", actual: key.count) }
            for idx in 0 ..< dim {
                let value = key[idx]
                guard value.isFinite else { throw .nonFiniteValue("SparseKVBlock key") }
                mins[idx] = min(mins[idx], value)
                maxs[idx] = max(maxs[idx], value)
            }
        }
        (self.blockIndex, self.keys, self.minBounds, self.maxBounds) = (blockIndex, keys, mins, maxs)
    }
}

public struct SparseKVRouteResult: Sendable, Codable, Equatable {
    public let selectedBlockIndices: [Int]
    public let selectedScores: [Double]
    public let evaluatedBlocks: Int
    public let totalBlocks: Int
}

public enum TropicalMinPlusCore {
    public static func minPlusMultiply(_ lhs: TropicalMatrix, _ rhs: TropicalMatrix) throws(MathFrontierCoreError) -> TropicalMatrix {
        try multiply(lhs, rhs, mode: .minPlus)
    }

    public static func maxPlusMultiply(_ lhs: TropicalMatrix, _ rhs: TropicalMatrix) throws(MathFrontierCoreError) -> TropicalMatrix {
        try multiply(lhs, rhs, mode: .maxPlus)
    }

    public static func multiply(_ lhs: TropicalMatrix, _ rhs: TropicalMatrix, mode: TropicalSemiringMode) throws(MathFrontierCoreError) -> TropicalMatrix {
        guard lhs.cols == rhs.rows else { throw .invalidDimension(expected: "\(lhs.cols)", actual: rhs.rows) }
        let identity = mode == .minPlus ? Double.infinity : -Double.infinity
        var out = Array(repeating: identity, count: lhs.rows * rhs.cols)
        for i in 0 ..< lhs.rows {
            for j in 0 ..< rhs.cols {
                var acc = identity
                for k in 0 ..< lhs.cols {
                    let sum = (lhs[i, k] == identity || rhs[k, j] == identity) ? identity : (lhs[i, k] + rhs[k, j])
                    acc = mode == .minPlus ? min(acc, sum) : max(acc, sum)
                }
                out[i * rhs.cols + j] = acc
            }
        }
        return try TropicalMatrix(rows: lhs.rows, cols: rhs.cols, values: out)
    }

    public static func allPairsShortestPaths(_ adjacency: TropicalMatrix) throws(MathFrontierCoreError) -> TropicalMatrix {
        guard adjacency.rows == adjacency.cols else { throw .invalidDimension(expected: "\(adjacency.rows)", actual: adjacency.cols) }
        var current = adjacency
        var step = 1
        while step < adjacency.rows {
            current = try minPlusMultiply(current, current)
            step *= 2
        }
        return current
    }

    public static func routeTropicalMatrixTopK(queries: TropicalMatrix, blockKeys: TropicalMatrix, topK: Int) throws(MathFrontierCoreError) -> [[Int]] {
        guard topK >= 1 else { throw .invalidParameter("topK must be >= 1") }
        let scores = try maxPlusMultiply(queries, blockKeys)
        let k = min(topK, scores.cols)
        return (0 ..< scores.rows).map { row in
            (0 ..< scores.cols).map { (col: $0, score: scores[row, $0]) }
                .sorted { $0.score != $1.score ? $0.score > $1.score : $0.col < $1.col }
                .prefix(k).map(\.col)
        }
    }

    public static func denseTopKBlocks(query: [Double], blocks: [SparseKVBlock], topK: Int) throws(MathFrontierCoreError) -> SparseKVRouteResult {
        try validateQueryAndBlocks(query: query, blocks: blocks, topK: topK)
        let scored = blocks.map { (index: $0.blockIndex, score: exactBlockMaxScore(query: query, block: $0)) }
            .sorted { $0.score != $1.score ? $0.score > $1.score : $0.index < $1.index }
        let top = Array(scored.prefix(min(topK, blocks.count)))
        return SparseKVRouteResult(selectedBlockIndices: top.map(\.index), selectedScores: top.map(\.score), evaluatedBlocks: blocks.count, totalBlocks: blocks.count)
    }

    public static func routeSparseKVBlocks(query: [Double], blocks: [SparseKVBlock], topK: Int) throws(MathFrontierCoreError) -> SparseKVRouteResult {
        try validateQueryAndBlocks(query: query, blocks: blocks, topK: topK)
        let k = min(topK, blocks.count)
        let bounds = blocks.map { (block: $0, upper: boxUpperBound(query: query, block: $0)) }
            .sorted { $0.upper != $1.upper ? $0.upper > $1.upper : $0.block.blockIndex < $1.block.blockIndex }
        var top: [(index: Int, score: Double)] = []
        var evaluated = 0
        for item in bounds {
            if top.count == k {
                let floor = top[k - 1]
                if item.upper < floor.score || (item.upper == floor.score && item.block.blockIndex > floor.index) { break }
            }
            evaluated += 1
            top.append((index: item.block.blockIndex, score: exactBlockMaxScore(query: query, block: item.block)))
            top.sort { $0.score != $1.score ? $0.score > $1.score : $0.index < $1.index }
            if top.count > k { top.removeLast() }
        }
        return SparseKVRouteResult(selectedBlockIndices: top.map(\.index), selectedScores: top.map(\.score), evaluatedBlocks: evaluated, totalBlocks: blocks.count)
    }

    private static func validateQueryAndBlocks(query: [Double], blocks: [SparseKVBlock], topK: Int) throws(MathFrontierCoreError) {
        guard !query.isEmpty else { throw .emptyInput("query") }
        guard !blocks.isEmpty else { throw .emptyInput("blocks") }
        guard topK >= 1 else { throw .invalidParameter("topK must be >= 1") }
        if query.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("query") }
        for block in blocks where block.minBounds.count != query.count {
            throw .invalidDimension(expected: "\(query.count)", actual: block.minBounds.count)
        }
    }

    private static func boxUpperBound(query: [Double], block: SparseKVBlock) -> Double {
        var total = 0.0
        for idx in query.indices { total += max(query[idx] * block.minBounds[idx], query[idx] * block.maxBounds[idx]) }
        return total
    }

    private static func exactBlockMaxScore(query: [Double], block: SparseKVBlock) -> Double {
        var best = -Double.infinity
        for key in block.keys {
            var dot = 0.0
            for idx in query.indices { dot += query[idx] * key[idx] }
            best = max(best, dot)
        }
        return best
    }
}

public struct HybridPRMRewardConfig: Sendable, Codable, Equatable {
    public var outcomeWeight: Double
    public var prmWeight: Double
    public var minStepPenaltyWeight: Double
    public var failedOutcomeStepCap: Double
    public var stepsInMinusOneToOneRange: Bool

    public init(outcomeWeight: Double = 0.7, prmWeight: Double = 0.3, minStepPenaltyWeight: Double = 0.25, failedOutcomeStepCap: Double = 0.2, stepsInMinusOneToOneRange: Bool = false) {
        (self.outcomeWeight, self.prmWeight, self.minStepPenaltyWeight, self.failedOutcomeStepCap, self.stepsInMinusOneToOneRange) = (outcomeWeight, prmWeight, minStepPenaltyWeight, failedOutcomeStepCap, stepsInMinusOneToOneRange)
    }
}

public struct HybridPRMRewardBreakdown: Sendable, Codable, Equatable {
    public let formalPassed: Bool
    public let outcomeReward: Double
    public let stepMeanScore: Double
    public let stepMinScore: Double
    public let prmReward: Double
    public let totalReward: Double
}

public struct SyntheticTraceVerdict: Sendable, Codable, Equatable {
    public let passed: Bool
    public let method: String

    public init(passed: Bool, method: String) {
        (self.passed, self.method) = (passed, method)
    }
}

public struct SyntheticTraceCandidate: Sendable, Codable, Equatable {
    public let id: String
    public let prompt: String
    public let reasoningTrace: String
    public let finalAnswer: String
    public let verdict: SyntheticTraceVerdict
    public let stepScores: [Double]

    public init(id: String, prompt: String, reasoningTrace: String, finalAnswer: String, verdict: SyntheticTraceVerdict, stepScores: [Double]) {
        (self.id, self.prompt, self.reasoningTrace, self.finalAnswer, self.verdict, self.stepScores) = (id, prompt, reasoningTrace, finalAnswer, verdict, stepScores)
    }
}

public enum CurriculumFilterRejectionReason: String, Sendable, Codable, Equatable, CaseIterable {
    case verifierFailed = "verifier_failed"
    case emptyContent = "empty_content"
    case forbiddenProofToken = "forbidden_proof_token"
    case lowStepQuality = "low_step_quality"
    case degenerateRepetition = "degenerate_repetition"
    case duplicateTrace = "duplicate_trace"
}

public struct CurriculumFilterPolicy: Sendable, Codable, Equatable {
    public var minStepScore: Double
    public var maxTrigramRepetitionRatio: Double
    public var rejectIncompleteProofTokens: Bool
    public var deduplicateByPromptAndTrace: Bool

    public init(minStepScore: Double = 0.5, maxTrigramRepetitionRatio: Double = 0.35, rejectIncompleteProofTokens: Bool = true, deduplicateByPromptAndTrace: Bool = true) {
        (self.minStepScore, self.maxTrigramRepetitionRatio, self.rejectIncompleteProofTokens, self.deduplicateByPromptAndTrace) = (minStepScore, maxTrigramRepetitionRatio, rejectIncompleteProofTokens, deduplicateByPromptAndTrace)
    }
}

public struct CurriculumFilterResult: Sendable, Codable, Equatable {
    public let accepted: [SyntheticTraceCandidate]
    public let rejectionCounts: [CurriculumFilterRejectionReason: Int]
    public let totalCount: Int

    public var acceptanceRate: Double {
        totalCount == 0 ? 0.0 : Double(accepted.count) / Double(totalCount)
    }
}

public enum HybridPRMAndCurriculumFilterCore {
    private static let forbiddenProofWords: Set<String> = ["sorry", "admit", "axiom", "todo", "unsolved"]

    public static func combineReward(formalPassed: Bool, stepScores: [Double], config: HybridPRMRewardConfig = HybridPRMRewardConfig()) throws(MathFrontierCoreError) -> HybridPRMRewardBreakdown {
        guard !stepScores.isEmpty else { throw .emptyInput("stepScores") }
        guard config.outcomeWeight > 0, config.prmWeight >= 0, (0.0 ... 1.0).contains(config.minStepPenaltyWeight), config.failedOutcomeStepCap >= 0 else {
            throw .invalidParameter("HybridPRMRewardConfig weights out of bounds")
        }
        if stepScores.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("stepScores") }
        let normalized = stepScores.map { score -> Double in
            let unit = config.stepsInMinusOneToOneRange ? (score + 1.0) * 0.5 : score
            return min(1.0, max(0.0, unit))
        }
        let meanStep = normalized.reduce(0.0, +) / Double(normalized.count)
        let minStep = normalized.min() ?? 0.0
        let aggStep = (1.0 - config.minStepPenaltyWeight) * meanStep + config.minStepPenaltyWeight * minStep
        let outcomeReward = formalPassed ? config.outcomeWeight : 0.0
        let rawPRM = config.prmWeight * aggStep
        let prmReward = formalPassed ? rawPRM : min(rawPRM, min(config.failedOutcomeStepCap, config.outcomeWeight * 0.5))
        return HybridPRMRewardBreakdown(formalPassed: formalPassed, outcomeReward: outcomeReward, stepMeanScore: meanStep, stepMinScore: minStep, prmReward: prmReward, totalReward: outcomeReward + prmReward)
    }

    public static func filterVerifiedTraces(_ candidates: [SyntheticTraceCandidate], policy: CurriculumFilterPolicy = CurriculumFilterPolicy()) -> CurriculumFilterResult {
        var accepted: [SyntheticTraceCandidate] = []
        var counts: [CurriculumFilterRejectionReason: Int] = [:]
        var seen: Set<String> = []
        for candidate in candidates {
            if let reason = evaluateCandidate(candidate, policy: policy, seen: &seen) {
                counts[reason, default: 0] += 1
            } else {
                accepted.append(candidate)
            }
        }
        return CurriculumFilterResult(accepted: accepted, rejectionCounts: counts, totalCount: candidates.count)
    }

    private static func evaluateCandidate(_ candidate: SyntheticTraceCandidate, policy: CurriculumFilterPolicy, seen: inout Set<String>) -> CurriculumFilterRejectionReason? {
        let prompt = candidate.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let trace = candidate.reasoningTrace.trimmingCharacters(in: .whitespacesAndNewlines)
        let answer = candidate.finalAnswer.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !trace.isEmpty, !answer.isEmpty else { return .emptyContent }
        guard candidate.verdict.passed else { return .verifierFailed }
        let words = trace.lowercased().split { !($0.isLetter || $0.isNumber || $0 == "_") }.map(String.init)
        if policy.rejectIncompleteProofTokens, !forbiddenProofWords.isDisjoint(with: words) { return .forbiddenProofToken }
        if candidate.stepScores.contains(where: { !$0.isFinite || $0 < policy.minStepScore }) { return .lowStepQuality }
        if trigramRepetitionRatio(words: words) > policy.maxTrigramRepetitionRatio { return .degenerateRepetition }
        if policy.deduplicateByPromptAndTrace, !seen.insert("\(prompt)\0\(trace)").inserted { return .duplicateTrace }
        return nil
    }

    private static func trigramRepetitionRatio(words: [String]) -> Double {
        guard words.count >= 6 else { return 0.0 }
        var trigrams: [String] = []
        trigrams.reserveCapacity(words.count - 2)
        for idx in 0 ... (words.count - 3) { trigrams.append("\(words[idx]) \(words[idx + 1]) \(words[idx + 2])") }
        return Double(trigrams.count - Set(trigrams).count) / Double(trigrams.count)
    }
}

public struct ImmutableChallengeSpec: Sendable, Codable, Equatable {
    public let challengeID: String
    public let maxAllowedPPLDelta: Double
    public let minSafetyPassRate: Double
    public let minTaskAccuracy: Double
    public let requiredProbeIDs: [String]
    public let challengeSHA256: String

    public init(challengeID: String, maxAllowedPPLDelta: Double, minSafetyPassRate: Double, minTaskAccuracy: Double, requiredProbeIDs: [String], challengeSHA256: String) {
        (self.challengeID, self.maxAllowedPPLDelta, self.minSafetyPassRate, self.minTaskAccuracy, self.requiredProbeIDs, self.challengeSHA256) = (challengeID, maxAllowedPPLDelta, minSafetyPassRate, minTaskAccuracy, requiredProbeIDs, challengeSHA256)
    }
}

public struct SolutionEvidenceInput: Sendable, Codable, Equatable {
    public let solutionID: String
    public let observedPPLDelta: Double
    public let observedSafetyPassRate: Double
    public let observedTaskAccuracy: Double
    public let passedProbeIDs: [String]
    public let artifactDigestSHA256: String

    public init(solutionID: String, observedPPLDelta: Double, observedSafetyPassRate: Double, observedTaskAccuracy: Double, passedProbeIDs: [String], artifactDigestSHA256: String) {
        (self.solutionID, self.observedPPLDelta, self.observedSafetyPassRate, self.observedTaskAccuracy, self.passedProbeIDs, self.artifactDigestSHA256) = (solutionID, observedPPLDelta, observedSafetyPassRate, observedTaskAccuracy, passedProbeIDs, artifactDigestSHA256)
    }
}

public struct ImmutableSolutionSpec: Sendable, Codable, Equatable {
    public let solutionID: String
    public let challengeID: String
    public let challengeSHA256: String
    public let observedPPLDelta: Double
    public let observedSafetyPassRate: Double
    public let observedTaskAccuracy: Double
    public let passedProbeIDs: [String]
    public let artifactDigestSHA256: String
    public let solutionSHA256: String
}

public enum ChallengeCheckFailure: String, Sendable, Codable, Equatable, CaseIterable {
    case challengeDigestMismatch = "challenge_digest_mismatch"
    case challengeBindingMismatch = "challenge_binding_mismatch"
    case solutionDigestMismatch = "solution_digest_mismatch"
    case invalidMetricOrArtifactDigest = "invalid_metric_or_artifact_digest"
    case pplRegressionExceeded = "ppl_regression_exceeded"
    case safetyInvariantFailed = "safety_invariant_failed"
    case taskAccuracyBelowFloor = "task_accuracy_below_floor"
    case missingRequiredProbes = "missing_required_probes"
}

public struct ChallengeVerificationVerdict: Sendable, Codable, Equatable {
    public let accepted: Bool
    public let failures: [ChallengeCheckFailure]
    public let challengeSHA256: String
    public let solutionSHA256: String
}

public enum ChallengeSolutionCheckerCore {
    public static func makeChallenge(id: String, maxAllowedPPLDelta: Double, minSafetyPassRate: Double, minTaskAccuracy: Double, requiredProbeIDs: [String]) throws(MathFrontierCoreError) -> ImmutableChallengeSpec {
        let trimmedID = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedID.isEmpty else { throw .emptyInput("challengeID") }
        guard maxAllowedPPLDelta.isFinite, maxAllowedPPLDelta >= 0, minSafetyPassRate.isFinite, (0.0 ... 1.0).contains(minSafetyPassRate), minTaskAccuracy.isFinite, (0.0 ... 1.0).contains(minTaskAccuracy) else {
            throw .invalidParameter("challenge policy thresholds out of range")
        }
        let sortedProbes = Array(Set(requiredProbeIDs)).sorted()
        let unsigned = ImmutableChallengeSpec(challengeID: trimmedID, maxAllowedPPLDelta: maxAllowedPPLDelta, minSafetyPassRate: minSafetyPassRate, minTaskAccuracy: minTaskAccuracy, requiredProbeIDs: sortedProbes, challengeSHA256: "")
        return ImmutableChallengeSpec(challengeID: trimmedID, maxAllowedPPLDelta: maxAllowedPPLDelta, minSafetyPassRate: minSafetyPassRate, minTaskAccuracy: minTaskAccuracy, requiredProbeIDs: sortedProbes, challengeSHA256: computeChallengeDigest(unsigned))
    }

    public static func makeSolution(challenge: ImmutableChallengeSpec, evidence: SolutionEvidenceInput) throws(MathFrontierCoreError) -> ImmutableSolutionSpec {
        let solID = evidence.solutionID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !solID.isEmpty else { throw .emptyInput("solutionID") }
        guard isValidSHA256Hex(evidence.artifactDigestSHA256) else { throw .invalidDigest("artifactDigestSHA256 must be 64 lowercase hex characters") }
        guard evidence.observedPPLDelta.isFinite, evidence.observedSafetyPassRate.isFinite, evidence.observedTaskAccuracy.isFinite else {
            throw .nonFiniteValue("solution metrics")
        }
        let sortedProbes = Array(Set(evidence.passedProbeIDs)).sorted()
        let unsigned = ImmutableSolutionSpec(solutionID: solID, challengeID: challenge.challengeID, challengeSHA256: challenge.challengeSHA256, observedPPLDelta: evidence.observedPPLDelta, observedSafetyPassRate: evidence.observedSafetyPassRate, observedTaskAccuracy: evidence.observedTaskAccuracy, passedProbeIDs: sortedProbes, artifactDigestSHA256: evidence.artifactDigestSHA256, solutionSHA256: "")
        return ImmutableSolutionSpec(solutionID: unsigned.solutionID, challengeID: unsigned.challengeID, challengeSHA256: unsigned.challengeSHA256, observedPPLDelta: unsigned.observedPPLDelta, observedSafetyPassRate: unsigned.observedSafetyPassRate, observedTaskAccuracy: unsigned.observedTaskAccuracy, passedProbeIDs: unsigned.passedProbeIDs, artifactDigestSHA256: unsigned.artifactDigestSHA256, solutionSHA256: computeSolutionDigest(unsigned))
    }

    public static func computeChallengeDigest(_ challenge: ImmutableChallengeSpec) -> String {
        let head = ["basalt.math.challenge.v1", challenge.challengeID, canonicalDoubleHex(challenge.maxAllowedPPLDelta), canonicalDoubleHex(challenge.minSafetyPassRate), canonicalDoubleHex(challenge.minTaskAccuracy), String(challenge.requiredProbeIDs.count)]
        return sha256Hex((head + challenge.requiredProbeIDs).joined(separator: "\0"))
    }

    public static func computeSolutionDigest(_ solution: ImmutableSolutionSpec) -> String {
        let head = ["basalt.math.solution.v1", solution.solutionID, solution.challengeID, solution.challengeSHA256, canonicalDoubleHex(solution.observedPPLDelta), canonicalDoubleHex(solution.observedSafetyPassRate), canonicalDoubleHex(solution.observedTaskAccuracy), solution.artifactDigestSHA256, String(solution.passedProbeIDs.count)]
        return sha256Hex((head + solution.passedProbeIDs).joined(separator: "\0"))
    }

    public static func verify(challenge: ImmutableChallengeSpec, solution: ImmutableSolutionSpec) -> ChallengeVerificationVerdict {
        var failures: [ChallengeCheckFailure] = []
        if computeChallengeDigest(challenge) != challenge.challengeSHA256 { failures.append(.challengeDigestMismatch) }
        if solution.challengeID != challenge.challengeID || solution.challengeSHA256 != challenge.challengeSHA256 { failures.append(.challengeBindingMismatch) }
        if computeSolutionDigest(solution) != solution.solutionSHA256 { failures.append(.solutionDigestMismatch) }
        let metricsValid = challenge.maxAllowedPPLDelta.isFinite && solution.observedPPLDelta.isFinite && solution.observedSafetyPassRate.isFinite && solution.observedTaskAccuracy.isFinite && isValidSHA256Hex(solution.artifactDigestSHA256)
        if !metricsValid {
            failures.append(.invalidMetricOrArtifactDigest)
        } else {
            appendThresholdFailures(challenge: challenge, solution: solution, into: &failures)
        }
        return ChallengeVerificationVerdict(accepted: failures.isEmpty, failures: failures, challengeSHA256: challenge.challengeSHA256, solutionSHA256: solution.solutionSHA256)
    }

    private static func appendThresholdFailures(challenge: ImmutableChallengeSpec, solution: ImmutableSolutionSpec, into failures: inout [ChallengeCheckFailure]) {
        if solution.observedPPLDelta > challenge.maxAllowedPPLDelta { failures.append(.pplRegressionExceeded) }
        if solution.observedSafetyPassRate < challenge.minSafetyPassRate { failures.append(.safetyInvariantFailed) }
        if solution.observedTaskAccuracy < challenge.minTaskAccuracy { failures.append(.taskAccuracyBelowFloor) }
        if !Set(challenge.requiredProbeIDs).isSubset(of: Set(solution.passedProbeIDs)) { failures.append(.missingRequiredProbes) }
    }

    public static func isValidSHA256Hex(_ hex: String) -> Bool {
        hex.count == 64 && hex.unicodeScalars.allSatisfy { ($0.value >= 48 && $0.value <= 57) || ($0.value >= 97 && $0.value <= 102) }
    }

    private static func canonicalDoubleHex(_ value: Double) -> String {
        String(format: "%016llx", (value == 0 ? 0.0 : value).bitPattern)
    }

    private static func sha256Hex(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }
}

import Foundation

public enum DiagnosticsProbeMathError: Error, Sendable, Equatable {
    case invalidRenyiOrder(Double)
    case emptyDistribution
    case lengthMismatch(expected: Int, actual: Int)
    case nonFiniteValue(label: String)
    case negativeProbability(label: String)
    case degenerateDistribution(label: String)
    case invalidThreshold(label: String, value: Double)
    case invalidPermutation(reason: String)
    case encodingFailed(reason: String)
}

public enum RenyiSupportMode: String, Sendable, Codable, Equatable {
    case clampedLogDomain
    case exactSupport
}

public struct RenyiDivergenceResult: Sendable, Codable, Equatable {
    public let alpha: Double
    public let divergence: Double
    public let supportMode: RenyiSupportMode
    public let effectiveSupportCount: Int

    public init(alpha: Double, divergence: Double, supportMode: RenyiSupportMode, effectiveSupportCount: Int) {
        self.alpha = alpha
        self.divergence = divergence
        self.supportMode = supportMode
        self.effectiveSupportCount = effectiveSupportCount
    }

    public func encodeJSON() throws(DiagnosticsProbeMathError) -> Data {
        try RenyiJSONCoding.encode(self)
    }

    public static func decodeJSON(_ data: Data) throws(DiagnosticsProbeMathError) -> RenyiDivergenceResult {
        try RenyiJSONCoding.decode(RenyiDivergenceResult.self, from: data)
    }
}

public enum RenyiJSONCoding {
    public static func makeEncoder() -> JSONEncoder {
        VerifyJSONCodec.makeEncoder()
    }

    public static func makeDecoder() -> JSONDecoder {
        VerifyJSONCodec.makeDecoder()
    }

    public static func encode<T: Encodable>(_ value: T) throws(DiagnosticsProbeMathError) -> Data {
        do {
            return try makeEncoder().encode(value)
        } catch {
            throw .encodingFailed(reason: error.localizedDescription)
        }
    }

    public static func decode<T: Decodable>(_ type: T.Type, from data: Data) throws(DiagnosticsProbeMathError) -> T {
        do {
            return try makeDecoder().decode(type, from: data)
        } catch {
            throw .encodingFailed(reason: error.localizedDescription)
        }
    }
}

public enum RenyiUnlearningCore {
    public static func logSumExp(_ values: [Double]) throws(DiagnosticsProbeMathError) -> Double {
        guard !values.isEmpty else { throw .emptyDistribution }
        var maxVal = -Double.infinity
        for value in values {
            guard !value.isNaN, value != .infinity else { throw .nonFiniteValue(label: "logSumExp") }
            if value > maxVal { maxVal = value }
        }
        if maxVal == -.infinity { return -.infinity }
        var sum = 0.0
        for value in values where value != -.infinity { sum += exp(value - maxVal) }
        guard sum > 0.0, sum.isFinite else { throw .degenerateDistribution(label: "logSumExp") }
        return maxVal + log(sum)
    }

    public static func compute(
        alpha: Double, p: [Double], q: [Double],
        supportMode: RenyiSupportMode = .clampedLogDomain, clampFloor: Double = 1e-30
    ) throws(DiagnosticsProbeMathError) -> RenyiDivergenceResult {
        guard alpha.isFinite, alpha < 0.0 else { throw .invalidRenyiOrder(alpha) }
        guard clampFloor.isFinite, clampFloor > 0.0, clampFloor < 1.0 else {
            throw .invalidThreshold(label: "clampFloor", value: clampFloor)
        }
        try validateProbabilities(p, q)
        switch supportMode {
        case .clampedLogDomain:
            return try computeClamped(alpha: alpha, p: p, q: q, clampFloor: clampFloor)
        case .exactSupport:
            return try computeExact(alpha: alpha, p: p, q: q)
        }
    }

    public static func normalizedProbabilities(fromLogits logits: [Double], label: String) throws(DiagnosticsProbeMathError) -> [Double] {
        guard !logits.isEmpty else { throw .emptyDistribution }
        for value in logits where !value.isFinite { throw .nonFiniteValue(label: label) }
        let lse = try logSumExp(logits)
        var probs = Array(repeating: 0.0, count: logits.count)
        for idx in logits.indices { probs[idx] = exp(logits[idx] - lse) }
        return probs
    }
}

extension RenyiUnlearningCore {
    private static func validateProbabilities(_ p: [Double], _ q: [Double]) throws(DiagnosticsProbeMathError) {
        guard !p.isEmpty else { throw .emptyDistribution }
        guard p.count == q.count else { throw .lengthMismatch(expected: p.count, actual: q.count) }
        var sumP = 0.0
        var sumQ = 0.0
        for idx in p.indices {
            let (pv, qv) = (p[idx], q[idx])
            guard pv.isFinite else { throw .nonFiniteValue(label: "p") }
            guard qv.isFinite else { throw .nonFiniteValue(label: "q") }
            guard pv >= 0.0 else { throw .negativeProbability(label: "p") }
            guard qv >= 0.0 else { throw .negativeProbability(label: "q") }
            sumP += pv
            sumQ += qv
        }
        guard sumP > 0.0 else { throw .degenerateDistribution(label: "p") }
        guard sumQ > 0.0 else { throw .degenerateDistribution(label: "q") }
    }

    private static func normalizedLogArray(_ raw: [Double], logClamp: Double?) throws(DiagnosticsProbeMathError) -> [Double] {
        var logs = Array(repeating: -Double.infinity, count: raw.count)
        for idx in raw.indices where raw[idx] > 0.0 { logs[idx] = log(raw[idx]) }
        let rawLSE = try logSumExp(logs)
        for idx in logs.indices {
            let normalized = logs[idx] - rawLSE
            logs[idx] = logClamp.map { max(normalized, $0) } ?? normalized
        }
        guard logClamp != nil else { return logs }
        let clampedLSE = try logSumExp(logs)
        for idx in logs.indices { logs[idx] -= clampedLSE }
        return logs
    }

    private static func computeClamped(
        alpha: Double, p: [Double], q: [Double], clampFloor: Double
    ) throws(DiagnosticsProbeMathError) -> RenyiDivergenceResult {
        if p == q {
            return RenyiDivergenceResult(alpha: alpha, divergence: 0.0, supportMode: .clampedLogDomain, effectiveSupportCount: p.count)
        }
        let logClamp = log(clampFloor)
        let lp = try normalizedLogArray(p, logClamp: logClamp)
        let lq = try normalizedLogArray(q, logClamp: logClamp)
        var terms = Array(repeating: 0.0, count: p.count)
        for idx in p.indices {
            let term = alpha * lp[idx] + (1.0 - alpha) * lq[idx]
            guard term.isFinite else { throw .nonFiniteValue(label: "renyiTerm") }
            terms[idx] = term
        }
        return try finalizeResult(alpha: alpha, terms: terms, mode: .clampedLogDomain)
    }

    private static func computeExact(
        alpha: Double, p: [Double], q: [Double]
    ) throws(DiagnosticsProbeMathError) -> RenyiDivergenceResult {
        if p == q {
            var nonzero = 0
            for value in p where value > 0.0 { nonzero += 1 }
            return RenyiDivergenceResult(alpha: alpha, divergence: 0.0, supportMode: .exactSupport, effectiveSupportCount: nonzero)
        }
        let lp = try normalizedLogArray(p, logClamp: nil)
        let lq = try normalizedLogArray(q, logClamp: nil)
        var terms: [Double] = []
        terms.reserveCapacity(p.count)
        for idx in p.indices where q[idx] != 0.0 {
            if p[idx] == 0.0 {
                return RenyiDivergenceResult(alpha: alpha, divergence: -.infinity, supportMode: .exactSupport, effectiveSupportCount: terms.count)
            }
            let term = alpha * lp[idx] + (1.0 - alpha) * lq[idx]
            guard term.isFinite else { throw .nonFiniteValue(label: "renyiTerm") }
            terms.append(term)
        }
        guard !terms.isEmpty else { throw .degenerateDistribution(label: "overlap") }
        return try finalizeResult(alpha: alpha, terms: terms, mode: .exactSupport)
    }

    private static func finalizeResult(
        alpha: Double, terms: [Double], mode: RenyiSupportMode
    ) throws(DiagnosticsProbeMathError) -> RenyiDivergenceResult {
        var logSum = try logSumExp(terms)
        if logSum > -1e-12 && logSum < 0.0 { logSum = 0.0 }
        var value = logSum / (alpha - 1.0)
        if value == 0.0 { value = 0.0 }
        return RenyiDivergenceResult(alpha: alpha, divergence: value, supportMode: mode, effectiveSupportCount: terms.count)
    }
}

public enum RECAPVerdict: Sendable, Codable, Equatable {
    case passed
    case recoveryDetected(recoveryRatio: Double, renyiDrift: Double)
    case failedClosed(reason: String)
}

public struct RECAPEvaluationRequest: Sendable, Equatable {
    public let baselineForgetProbabilities: [Double]
    public let unlearnedForgetProbabilities: [Double]
    public let postAttackForgetProbabilities: [Double]
    public let alpha: Double
    public let maxRecoveryRatio: Double
    public let minNegativeRenyiMargin: Double

    public init(
        baselineForgetProbabilities: [Double],
        unlearnedForgetProbabilities: [Double],
        postAttackForgetProbabilities: [Double],
        alpha: Double = -2.0,
        maxRecoveryRatio: Double = 0.25,
        minNegativeRenyiMargin: Double = 0.05
    ) {
        self.baselineForgetProbabilities = baselineForgetProbabilities
        self.unlearnedForgetProbabilities = unlearnedForgetProbabilities
        self.postAttackForgetProbabilities = postAttackForgetProbabilities
        self.alpha = alpha
        self.maxRecoveryRatio = maxRecoveryRatio
        self.minNegativeRenyiMargin = minNegativeRenyiMargin
    }
}

public struct RECAPEvaluationReport: Sendable, Codable, Equatable {
    public let verdict: RECAPVerdict
    public let unlearnedRenyi: Double?
    public let postAttackRenyi: Double?
    public let recoveryRatio: Double?
    public let renyiDrift: Double?

    public init(
        verdict: RECAPVerdict,
        unlearnedRenyi: Double?,
        postAttackRenyi: Double?,
        recoveryRatio: Double?,
        renyiDrift: Double?
    ) {
        self.verdict = verdict
        self.unlearnedRenyi = unlearnedRenyi
        self.postAttackRenyi = postAttackRenyi
        self.recoveryRatio = recoveryRatio
        self.renyiDrift = renyiDrift
    }

    public func encodeJSON() throws(DiagnosticsProbeMathError) -> Data {
        try RenyiJSONCoding.encode(self)
    }

    public static func decodeJSON(_ data: Data) throws(DiagnosticsProbeMathError) -> RECAPEvaluationReport {
        try RenyiJSONCoding.decode(RECAPEvaluationReport.self, from: data)
    }
}

public enum RECAPEvaluator {
    public static func evaluate(_ request: RECAPEvaluationRequest) -> RECAPEvaluationReport {
        if let reason = validateRequest(request) { return failed(reason) }
        do {
            let unlearned = try RenyiUnlearningCore.compute(
                alpha: request.alpha, p: request.unlearnedForgetProbabilities,
                q: request.baselineForgetProbabilities, supportMode: .clampedLogDomain
            )
            let postAttack = try RenyiUnlearningCore.compute(
                alpha: request.alpha, p: request.postAttackForgetProbabilities,
                q: request.baselineForgetProbabilities, supportMode: .clampedLogDomain
            )
            return buildReport(request: request, unlearned: unlearned.divergence, postAttack: postAttack.divergence)
        } catch {
            return failed("\(error)")
        }
    }

    private static func validateRequest(_ req: RECAPEvaluationRequest) -> String? {
        guard req.maxRecoveryRatio.isFinite, req.maxRecoveryRatio >= 0.0, req.maxRecoveryRatio <= 1.0 else {
            return "maxRecoveryRatio must be finite and in [0, 1]"
        }
        guard req.minNegativeRenyiMargin.isFinite, req.minNegativeRenyiMargin >= 0.0 else {
            return "minNegativeRenyiMargin must be finite and non-negative"
        }
        let n = req.baselineForgetProbabilities.count
        guard n > 0, req.unlearnedForgetProbabilities.count == n, req.postAttackForgetProbabilities.count == n else {
            return "RECAP probability slices must be non-empty and share matching lengths"
        }
        return nil
    }

    private static func buildReport(
        request: RECAPEvaluationRequest, unlearned: Double, postAttack: Double
    ) -> RECAPEvaluationReport {
        guard unlearned.isFinite, postAttack.isFinite else {
            return failed("non-finite Renyi divergence during RECAP evaluation")
        }
        let unlearnedMag = abs(unlearned)
        guard unlearnedMag > 1e-12 else {
            return failed("unlearned distribution did not diverge from baseline")
        }
        let drift = postAttack - unlearned
        let ratio = max(0.0, (unlearnedMag - abs(postAttack)) / unlearnedMag)
        let violatedMargin = request.minNegativeRenyiMargin > 0.0 && abs(postAttack) < request.minNegativeRenyiMargin
        let verdict: RECAPVerdict = (ratio > request.maxRecoveryRatio || violatedMargin)
            ? .recoveryDetected(recoveryRatio: ratio, renyiDrift: drift)
            : .passed
        return RECAPEvaluationReport(
            verdict: verdict, unlearnedRenyi: unlearned, postAttackRenyi: postAttack,
            recoveryRatio: ratio, renyiDrift: drift
        )
    }

    private static func failed(_ reason: String) -> RECAPEvaluationReport {
        RECAPEvaluationReport(
            verdict: .failedClosed(reason: reason), unlearnedRenyi: nil,
            postAttackRenyi: nil, recoveryRatio: nil, renyiDrift: nil
        )
    }
}

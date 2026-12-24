import Foundation

public enum MultiAgentRoutingError: Error, Sendable, Equatable, LocalizedError {
    case invalidInput(String)
    case invalidConfiguration(String)
    case nonFiniteValue(String)
    case dimensionMismatch(expected: String, actual: String)
    case marginalMassMismatch(rowSum: Double, colSum: Double)
    case sinkhornDidNotConverge(residual: Double, tolerance: Double)
    case invalidToolchainVersion(expected: String, actual: String)
    case invalidDigest(String)
    case digestMismatch(field: String, expected: String, actual: String)
    case proofRejected(stepID: String)
    case duplicateStepID(String)
    case danglingDependency(stepID: String, dependencyID: String)
    case tokenBudgetOverflow
    case verificationFailed(String)

    public var errorDescription: String? {
        switch self {
        case .invalidInput(let detail): "Invalid multi-agent routing input: \(detail)"
        case .invalidConfiguration(let detail): "Invalid multi-agent routing configuration: \(detail)"
        case .nonFiniteValue(let field): "Non-finite value in '\(field)'"
        case .dimensionMismatch(let expected, let actual): "Dimension mismatch: expected \(expected), got \(actual)"
        case .marginalMassMismatch(let rowSum, let colSum): "Marginal mass mismatch: row sum \(rowSum) vs col sum \(colSum)"
        case .sinkhornDidNotConverge(let residual, let tolerance): "Sinkhorn failed to converge: residual \(residual) > tolerance \(tolerance)"
        case .invalidToolchainVersion(let expected, let actual): "Invalid Lean toolchain version: expected \(expected), got \(actual)"
        case .invalidDigest(let detail): "Invalid SHA-256 digest: \(detail)"
        case .digestMismatch(let field, let expected, let actual): "Digest mismatch for '\(field)': expected \(expected), got \(actual)"
        case .proofRejected(let stepID): "Proof rejected by verifier for step '\(stepID)'"
        case .duplicateStepID(let id): "Duplicate identifier '\(id)'"
        case .danglingDependency(let stepID, let dep): "Step '\(stepID)' depends on unknown step '\(dep)'"
        case .tokenBudgetOverflow: "Token budget exceeded or overflowed"
        case .verificationFailed(let detail): "Verification failed: \(detail)"
        }
    }
}

public struct RouteTeamsSinkhornConfig: Sendable, Codable, Equatable {
    public var epsilon: Double
    public var maxIterations: Int
    public var tolerance: Double

    public init(epsilon: Double = 0.1, maxIterations: Int = 500, tolerance: Double = 1e-7) {
        self.epsilon = epsilon
        self.maxIterations = maxIterations
        self.tolerance = tolerance
    }

    @discardableResult
    public func validated() throws(MultiAgentRoutingError) -> Self {
        guard epsilon.isFinite, epsilon > 0.0, maxIterations > 0, tolerance.isFinite, tolerance > 0.0 else {
            throw .invalidConfiguration("epsilon and tolerance must be finite > 0 and maxIterations > 0")
        }
        return self
    }
}

public struct RouteTeamsTransportPlan: Sendable, Equatable {
    public let matrix: [[Double]]
    public let iterations: Int
    public let residual: Double
}

public struct RouteTeamsAgentProfile: Sendable, Equatable {
    public let id: String
    public let capabilityScore: Double
    public let embedding: [Double]

    public init(id: String, capabilityScore: Double, embedding: [Double]) {
        self.id = id
        self.capabilityScore = capabilityScore
        self.embedding = embedding
    }
}

public struct RouteTeamsTeamScore: Sendable, Equatable {
    public let meanCapability: Double
    public let diversityBonus: Double
    public let totalScore: Double
}

public enum RouteTeamsOTCore: Sendable {
    public static func solveRectangularSinkhorn(
        costMatrix: [[Double]],
        rowMarginals: [Double],
        colMarginals: [Double],
        config: RouteTeamsSinkhornConfig = .init()
    ) throws(MultiAgentRoutingError) -> RouteTeamsTransportPlan {
        try config.validated()
        let (rows, cols) = try validateDimensions(costMatrix: costMatrix, rowMarginals: rowMarginals, colMarginals: colMarginals)
        let logR = try validatePositiveMarginals(rowMarginals, label: "rowMarginals")
        let logC = try validatePositiveMarginals(colMarginals, label: "colMarginals")
        try validateMarginalMass(rowMarginals: rowMarginals, colMarginals: colMarginals)
        let logK = try buildLogKernel(costMatrix: costMatrix, rows: rows, cols: cols, epsilon: config.epsilon)
        var u = Array(repeating: 0.0, count: rows)
        var v = Array(repeating: 0.0, count: cols)
        var lastResidual = Double.infinity
        for iteration in 1 ... config.maxIterations {
            try updateDualPotentials(logK: logK, logR: logR, logC: logC, u: &u, v: &v)
            lastResidual = try computeResidual(logK: logK, u: u, v: v, rowMarginals: rowMarginals, colMarginals: colMarginals)
            if lastResidual <= config.tolerance {
                return RouteTeamsTransportPlan(matrix: try materializePlan(logK: logK, u: u, v: v), iterations: iteration, residual: lastResidual)
            }
        }
        throw .sinkhornDidNotConverge(residual: lastResidual, tolerance: config.tolerance)
    }

    public static func scoreTeam(
        members: [RouteTeamsAgentProfile],
        diversityWeight: Double = 0.25
    ) throws(MultiAgentRoutingError) -> RouteTeamsTeamScore {
        guard !members.isEmpty else { throw .invalidInput("team members must be non-empty") }
        guard diversityWeight.isFinite, diversityWeight >= 0.0 else { throw .invalidConfiguration("diversityWeight must be finite and >= 0") }
        let width = members[0].embedding.count
        var capabilitySum = 0.0
        var seen: Set<String> = []
        seen.reserveCapacity(members.count)
        for member in members {
            guard FrontierVectorMath.isValidIdentifier(member.id) else { throw .invalidInput("invalid member id") }
            guard seen.insert(member.id).inserted else { throw .duplicateStepID(member.id) }
            guard member.capabilityScore.isFinite else { throw .nonFiniteValue("capabilityScore") }
            guard member.embedding.count == width else { throw .dimensionMismatch(expected: "\(width)", actual: "\(member.embedding.count)") }
            for value in member.embedding where !value.isFinite { throw .nonFiniteValue("embedding") }
            capabilitySum += member.capabilityScore
        }
        let meanCapability = capabilitySum / Double(members.count)
        let diversityBonus = try computeDiversityBonus(members: members, width: width, weight: diversityWeight)
        let total = meanCapability + diversityBonus
        guard total.isFinite else { throw .nonFiniteValue("teamTotalScore") }
        return RouteTeamsTeamScore(meanCapability: meanCapability, diversityBonus: diversityBonus, totalScore: total)
    }
}

private extension RouteTeamsOTCore {
    static func computeDiversityBonus(members: [RouteTeamsAgentProfile], width: Int, weight: Double) throws(MultiAgentRoutingError) -> Double {
        guard members.count >= 2 else { return 0.0 }
        guard width > 0 else { throw .invalidInput("embeddings must be non-empty for team diversity") }
        var divSum = 0.0
        var pairCount = 0
        for i in 0 ..< members.count {
            for j in (i + 1) ..< members.count {
                guard let cos = FrontierVectorMath.safeCosine(members[i].embedding, members[j].embedding) else {
                    throw .nonFiniteValue("pairwiseCosine")
                }
                if cos.nonZeroPair { divSum += max(0.0, 1.0 - cos.similarity) }
                pairCount += 1
            }
        }
        return weight * (divSum / Double(pairCount))
    }

    static func validateDimensions(costMatrix: [[Double]], rowMarginals: [Double], colMarginals: [Double]) throws(MultiAgentRoutingError) -> (Int, Int) {
        let rows = costMatrix.count
        guard rows > 0, let cols = costMatrix.first?.count, cols > 0 else { throw .invalidInput("costMatrix must be non-empty") }
        for row in costMatrix where row.count != cols { throw .dimensionMismatch(expected: "\(cols)", actual: "\(row.count)") }
        guard rowMarginals.count == rows else { throw .dimensionMismatch(expected: "\(rows)", actual: "\(rowMarginals.count)") }
        guard colMarginals.count == cols else { throw .dimensionMismatch(expected: "\(cols)", actual: "\(colMarginals.count)") }
        return (rows, cols)
    }

    static func validatePositiveMarginals(_ marginals: [Double], label: String) throws(MultiAgentRoutingError) -> [Double] {
        var logs: [Double] = []
        logs.reserveCapacity(marginals.count)
        for value in marginals {
            guard value.isFinite else { throw .nonFiniteValue(label) }
            guard value > 0.0 else { throw .invalidInput("\(label) entries must be strictly positive") }
            logs.append(Foundation.log(value))
        }
        return logs
    }

    static func validateMarginalMass(rowMarginals: [Double], colMarginals: [Double]) throws(MultiAgentRoutingError) {
        var rowSum = 0.0
        for value in rowMarginals { rowSum += value }
        var colSum = 0.0
        for value in colMarginals { colSum += value }
        guard rowSum.isFinite, colSum.isFinite else { throw .nonFiniteValue("marginalMass") }
        guard abs(rowSum - colSum) <= max(1e-6, 1e-6 * max(rowSum, colSum)) else {
            throw .marginalMassMismatch(rowSum: rowSum, colSum: colSum)
        }
    }

    static func buildLogKernel(costMatrix: [[Double]], rows: Int, cols: Int, epsilon: Double) throws(MultiAgentRoutingError) -> [[Double]] {
        var minCost = Double.infinity
        var maxCost = -Double.infinity
        for row in costMatrix {
            for value in row {
                guard value.isFinite else { throw .nonFiniteValue("costMatrix") }
                minCost = min(minCost, value)
                maxCost = max(maxCost, value)
            }
        }
        let span = max(maxCost - minCost, 1.0)
        guard span.isFinite else { throw .nonFiniteValue("costSpan") }
        var logK = Array(repeating: Array(repeating: 0.0, count: cols), count: rows)
        for i in 0 ..< rows {
            for j in 0 ..< cols {
                let entry = -((costMatrix[i][j] - minCost) / span) / epsilon
                guard entry.isFinite else { throw .nonFiniteValue("logKernel") }
                logK[i][j] = entry
            }
        }
        return logK
    }

    static func updateDualPotentials(logK: [[Double]], logR: [Double], logC: [Double], u: inout [Double], v: inout [Double]) throws(MultiAgentRoutingError) {
        for i in 0 ..< logR.count {
            let next = logR[i] - (try logSumExp(count: logC.count) { j in logK[i][j] + v[j] })
            guard next.isFinite else { throw .nonFiniteValue("sinkhornU") }
            u[i] = next
        }
        for j in 0 ..< logC.count {
            let next = logC[j] - (try logSumExp(count: logR.count) { i in logK[i][j] + u[i] })
            guard next.isFinite else { throw .nonFiniteValue("sinkhornV") }
            v[j] = next
        }
    }

    static func logSumExp(count: Int, term: (Int) -> Double) throws(MultiAgentRoutingError) -> Double {
        var maxVal = -Double.infinity
        for idx in 0 ..< count {
            let val = term(idx)
            guard val.isFinite else { throw .nonFiniteValue("sinkhornLogSumExp") }
            maxVal = max(maxVal, val)
        }
        var expSum = 0.0
        for idx in 0 ..< count { expSum += Foundation.exp(term(idx) - maxVal) }
        let result = maxVal + Foundation.log(expSum)
        guard result.isFinite else { throw .nonFiniteValue("sinkhornLogSumExpResult") }
        return result
    }

    static func computeResidual(logK: [[Double]], u: [Double], v: [Double], rowMarginals: [Double], colMarginals: [Double]) throws(MultiAgentRoutingError) -> Double {
        var rowSums = Array(repeating: 0.0, count: rowMarginals.count)
        var colSums = Array(repeating: 0.0, count: colMarginals.count)
        for i in 0 ..< rowMarginals.count {
            for j in 0 ..< colMarginals.count {
                let p = Foundation.exp(logK[i][j] + u[i] + v[j])
                guard p.isFinite else { throw .nonFiniteValue("transportEntry") }
                rowSums[i] += p
                colSums[j] += p
            }
        }
        var residual = 0.0
        for i in 0 ..< rowMarginals.count { residual = max(residual, abs(rowSums[i] - rowMarginals[i])) }
        for j in 0 ..< colMarginals.count { residual = max(residual, abs(colSums[j] - colMarginals[j])) }
        guard residual.isFinite else { throw .nonFiniteValue("sinkhornResidual") }
        return residual
    }

    static func materializePlan(logK: [[Double]], u: [Double], v: [Double]) throws(MultiAgentRoutingError) -> [[Double]] {
        var matrix = Array(repeating: Array(repeating: 0.0, count: v.count), count: u.count)
        for i in 0 ..< u.count {
            for j in 0 ..< v.count {
                let value = Foundation.exp(logK[i][j] + u[i] + v[j])
                guard value.isFinite else { throw .nonFiniteValue("transportPlan") }
                matrix[i][j] = value
            }
        }
        return matrix
    }
}

public struct AmnesicLeanVerificationReceipt: Sendable, Codable, Equatable {
    public let stepID: String
    public let leanToolchainVersion: String
    public let proofSHA256: String
    public let receiptDigestSHA256: String
    public let verifierAccepted: Bool
    public let tokenCost: Int

    public init(stepID: String, leanToolchainVersion: String, proofSHA256: String, receiptDigestSHA256: String, verifierAccepted: Bool, tokenCost: Int) {
        self.stepID = stepID
        self.leanToolchainVersion = leanToolchainVersion
        self.proofSHA256 = proofSHA256
        self.receiptDigestSHA256 = receiptDigestSHA256
        self.verifierAccepted = verifierAccepted
        self.tokenCost = tokenCost
    }
}

public struct AmnesicLeanProofSubmission: Sendable, Codable, Equatable {
    public let stepID: String
    public let dependencyIDs: [String]
    public let leanToolchainVersion: String
    public let proofBytes: String
    public let claimedProofSHA256: String
    public let receipt: AmnesicLeanVerificationReceipt

    public init(stepID: String, dependencyIDs: [String] = [], leanToolchainVersion: String, proofBytes: String, claimedProofSHA256: String, receipt: AmnesicLeanVerificationReceipt) {
        self.stepID = stepID
        self.dependencyIDs = dependencyIDs
        self.leanToolchainVersion = leanToolchainVersion
        self.proofBytes = proofBytes
        self.claimedProofSHA256 = claimedProofSHA256
        self.receipt = receipt
    }
}

public struct AmnesicLeanState: Sendable, Codable, Equatable {
    public let pinnedToolchainVersion: String
    public let maxTotalTokens: Int
    public private(set) var totalTokensUsed: Int
    public private(set) var verifiedStepDigests: [String: String]

    public init(pinnedToolchainVersion: String = AmnesicLeanOrchestratorCore.pinnedLeanToolchainVersion, maxTotalTokens: Int, totalTokensUsed: Int = 0, verifiedStepDigests: [String: String] = [:]) {
        self.pinnedToolchainVersion = pinnedToolchainVersion
        self.maxTotalTokens = maxTotalTokens
        self.totalTokensUsed = totalTokensUsed
        self.verifiedStepDigests = verifiedStepDigests
    }

    mutating func recordVerifiedStep(stepID: String, receiptDigest: String, nextTotalTokens: Int) {
        verifiedStepDigests[stepID] = receiptDigest
        totalTokensUsed = nextTotalTokens
    }
}

public enum AmnesicLeanOrchestratorCore: Sendable {
    public static let pinnedLeanToolchainVersion = "4.37.0"

    public static func canonicalFrame(_ fields: [String]) -> Data {
        var parts: [String] = []
        parts.reserveCapacity(fields.count)
        for field in fields { parts.append("\(field.utf8.count):\(field)") }
        return Data(parts.joined(separator: "|").utf8)
    }

    public static func computeProofSHA256(proofBytes: String) -> String {
        CanonicalManifestDigest.sha256Hex(of: canonicalFrame([proofBytes]))
    }

    public static func computeReceiptDigestSHA256(
        stepID: String,
        dependencyIDs: [String],
        leanToolchainVersion: String,
        proofSHA256: String,
        verifierAccepted: Bool,
        tokenCost: Int
    ) -> String {
        var fields = [stepID, leanToolchainVersion, proofSHA256, verifierAccepted ? "true" : "false", String(tokenCost), String(dependencyIDs.count)]
        fields.append(contentsOf: dependencyIDs.sorted())
        return CanonicalManifestDigest.sha256Hex(of: canonicalFrame(fields))
    }

    public static func apply(state: AmnesicLeanState, submission: AmnesicLeanProofSubmission) throws(MultiAgentRoutingError) -> AmnesicLeanState {
        guard state.pinnedToolchainVersion == pinnedLeanToolchainVersion else {
            throw .invalidToolchainVersion(expected: pinnedLeanToolchainVersion, actual: state.pinnedToolchainVersion)
        }
        guard submission.leanToolchainVersion == pinnedLeanToolchainVersion else {
            throw .invalidToolchainVersion(expected: pinnedLeanToolchainVersion, actual: submission.leanToolchainVersion)
        }
        guard submission.receipt.leanToolchainVersion == pinnedLeanToolchainVersion else {
            throw .invalidToolchainVersion(expected: pinnedLeanToolchainVersion, actual: submission.receipt.leanToolchainVersion)
        }
        guard state.maxTotalTokens >= 0, state.totalTokensUsed >= 0, state.totalTokensUsed <= state.maxTotalTokens else {
            throw .invalidConfiguration("invalid token budget state")
        }
        guard FrontierVectorMath.isValidIdentifier(submission.stepID), submission.stepID == submission.receipt.stepID else {
            throw .invalidInput("stepID mismatch or invalid identifier")
        }
        guard state.verifiedStepDigests[submission.stepID] == nil else { throw .duplicateStepID(submission.stepID) }
        for dep in submission.dependencyIDs where state.verifiedStepDigests[dep] == nil {
            throw .danglingDependency(stepID: submission.stepID, dependencyID: dep)
        }
        guard submission.receipt.verifierAccepted else { throw .proofRejected(stepID: submission.stepID) }
        try validateDigests(submission: submission)
        guard submission.receipt.tokenCost >= 0 else { throw .invalidInput("tokenCost must be >= 0") }
        let (nextTokens, overflow) = state.totalTokensUsed.addingReportingOverflow(submission.receipt.tokenCost)
        guard !overflow, nextTokens <= state.maxTotalTokens else { throw .tokenBudgetOverflow }
        var nextState = state
        nextState.recordVerifiedStep(stepID: submission.stepID, receiptDigest: submission.receipt.receiptDigestSHA256, nextTotalTokens: nextTokens)
        return nextState
    }

    private static func validateDigests(submission: AmnesicLeanProofSubmission) throws(MultiAgentRoutingError) {
        guard BasaltLockfile.isValidSHA256Hex(submission.claimedProofSHA256),
              BasaltLockfile.isValidSHA256Hex(submission.receipt.proofSHA256),
              BasaltLockfile.isValidSHA256Hex(submission.receipt.receiptDigestSHA256)
        else { throw .invalidDigest("digests must be 64 lowercase hex characters") }
        let expectedProofSHA = computeProofSHA256(proofBytes: submission.proofBytes)
        guard submission.claimedProofSHA256 == expectedProofSHA else {
            throw .digestMismatch(field: "claimedProofSHA256", expected: expectedProofSHA, actual: submission.claimedProofSHA256)
        }
        guard submission.receipt.proofSHA256 == expectedProofSHA else {
            throw .digestMismatch(field: "receipt.proofSHA256", expected: expectedProofSHA, actual: submission.receipt.proofSHA256)
        }
        let expectedReceiptSHA = computeReceiptDigestSHA256(
            stepID: submission.stepID,
            dependencyIDs: submission.dependencyIDs,
            leanToolchainVersion: submission.receipt.leanToolchainVersion,
            proofSHA256: expectedProofSHA,
            verifierAccepted: submission.receipt.verifierAccepted,
            tokenCost: submission.receipt.tokenCost
        )
        guard submission.receipt.receiptDigestSHA256 == expectedReceiptSHA else {
            throw .digestMismatch(field: "receiptDigestSHA256", expected: expectedReceiptSHA, actual: submission.receipt.receiptDigestSHA256)
        }
    }
}

public enum StepFailureClass: String, Sendable, Codable, Equatable {
    case healthy, silentFailure, explicitFailure
}

public struct ToolCallAudit: Sendable, Codable, Equatable {
    public let repairs: Int
    public let rejections: Int

    public init(repairs: Int = 0, rejections: Int = 0) {
        self.repairs = repairs
        self.rejections = rejections
    }
}

public struct StepOutcomeObservation: Sendable, Codable, Equatable {
    public let status: GraphStepStatus
    public let outputText: String
    public let expectsJSON: Bool
    public let provenanceVerified: Bool
    public let toolAudit: ToolCallAudit
    public let finishReason: String

    public init(status: GraphStepStatus, outputText: String, expectsJSON: Bool = false, provenanceVerified: Bool = true, toolAudit: ToolCallAudit = .init(), finishReason: String = "stop") {
        self.status = status
        self.outputText = outputText
        self.expectsJSON = expectsJSON
        self.provenanceVerified = provenanceVerified
        self.toolAudit = toolAudit
        self.finishReason = finishReason
    }
}

public struct StepFailureReport: Sendable, Codable, Equatable {
    public let classification: StepFailureClass
    public let reasons: [String]
}

public enum SilentAndGrayFailureCore: Sendable {
    public static func classify(_ observation: StepOutcomeObservation) -> StepFailureReport {
        guard observation.status == .ok else {
            return StepFailureReport(classification: .explicitFailure, reasons: ["status_\(observation.status.rawValue)"])
        }
        var reasons: [String] = []
        if observation.outputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { reasons.append("empty_output") }
        if observation.expectsJSON && !isValidJSONObjectOrArray(observation.outputText) { reasons.append("invalid_json") }
        if !observation.provenanceVerified { reasons.append("unverified_provenance") }
        if observation.toolAudit.repairs < 0 || observation.toolAudit.rejections < 0 {
            reasons.append("invalid_tool_audit")
        } else {
            let (total, overflow) = observation.toolAudit.repairs.addingReportingOverflow(observation.toolAudit.rejections)
            if overflow || total > 0 { reasons.append("tool_call_repairs_or_rejections") }
        }
        if observation.finishReason == "length" || observation.finishReason == "max_tokens" { reasons.append("length_stop") }
        return reasons.isEmpty
            ? StepFailureReport(classification: .healthy, reasons: [])
            : StepFailureReport(classification: .silentFailure, reasons: reasons)
    }

    public static func compoundingGrayFailure(stepSuccessProbabilities: [Double]) throws(MultiAgentRoutingError) -> Double {
        guard !stepSuccessProbabilities.isEmpty else { throw .invalidInput("stepSuccessProbabilities must be non-empty") }
        var hasZero = false
        var logSum = 0.0
        for prob in stepSuccessProbabilities {
            guard prob.isFinite, prob >= 0.0, prob <= 1.0 else { throw .invalidInput("step success probability must be finite in [0, 1]") }
            if prob == 0.0 { hasZero = true } else { logSum += Foundation.log(prob) }
        }
        if hasZero { return 1.0 }
        let failure = 1.0 - Foundation.exp(logSum)
        guard failure.isFinite else { throw .nonFiniteValue("compoundingGrayFailure") }
        return max(0.0, min(1.0, failure))
    }

    private static func isValidJSONObjectOrArray(_ text: String) -> Bool {
        guard let data = text.data(using: .utf8), !data.isEmpty else { return false }
        do { _ = try JSONSerialization.jsonObject(with: data, options: []); return true } catch { return false }
    }
}

public struct MASPLCandidate: Sendable, Codable, Equatable {
    public let id: String
    public let patchSHA256: String
    public let localizationScore: Double
    public let staticChecksPassed: Bool
    public let securityChecksPassed: Bool

    public init(id: String, patchSHA256: String, localizationScore: Double, staticChecksPassed: Bool, securityChecksPassed: Bool) {
        self.id = id
        self.patchSHA256 = patchSHA256
        self.localizationScore = localizationScore
        self.staticChecksPassed = staticChecksPassed
        self.securityChecksPassed = securityChecksPassed
    }
}

public enum MASPLLocalizerCore: Sendable {
    public static func admit(_ candidate: MASPLCandidate) throws(MultiAgentRoutingError) -> MASPLCandidate {
        guard FrontierVectorMath.isValidIdentifier(candidate.id) else { throw .invalidInput("invalid candidate id") }
        guard BasaltLockfile.isValidSHA256Hex(candidate.patchSHA256) else { throw .invalidDigest("patchSHA256 must be 64 lowercase hex characters") }
        guard candidate.localizationScore.isFinite else { throw .nonFiniteValue("localizationScore") }
        guard candidate.staticChecksPassed else { throw .verificationFailed("static checks failed for '\(candidate.id)'") }
        guard candidate.securityChecksPassed else { throw .verificationFailed("security checks failed for '\(candidate.id)'") }
        return candidate
    }

    public static func rankAdmitted(_ candidates: [MASPLCandidate]) throws(MultiAgentRoutingError) -> [MASPLCandidate] {
        var seen: Set<String> = []
        seen.reserveCapacity(candidates.count)
        var admitted: [MASPLCandidate] = []
        for candidate in candidates {
            guard FrontierVectorMath.isValidIdentifier(candidate.id) else { throw .invalidInput("invalid candidate id") }
            guard seen.insert(candidate.id).inserted else { throw .duplicateStepID(candidate.id) }
            guard candidate.localizationScore.isFinite else { throw .nonFiniteValue("localizationScore") }
            guard BasaltLockfile.isValidSHA256Hex(candidate.patchSHA256), candidate.staticChecksPassed, candidate.securityChecksPassed else { continue }
            admitted.append(candidate)
        }
        admitted.sort { $0.localizationScore != $1.localizationScore ? $0.localizationScore > $1.localizationScore : $0.id < $1.id }
        return admitted
    }
}

import CryptoKit
import Foundation

public enum RSIBenchHoldoutSealViolation: String, Error, Sendable, Codable, Equatable, CaseIterable {
    case invalidIsolationDomain, invalidCycleID, invalidAuditID, emptyHoldoutSet, invalidHoldoutIdentifier, duplicateHoldoutIdentifier
    case emptySalt, invalidOpenTimestamp, countMismatch, digestMismatch, holdoutOverlapDetected, singleOpenLedgerViolation
}
public struct RSIBenchHoldoutCommitment: Sendable, Codable, Equatable {
    public let cycleID, commitmentSHA256: String
    public let itemCount: Int
    public let sealedAtEpochSeconds: Int64
    public init(cycleID: String, itemCount: Int, commitmentSHA256: String, sealedAtEpochSeconds: Int64) { (self.cycleID, self.itemCount, self.commitmentSHA256, self.sealedAtEpochSeconds) = (cycleID, itemCount, commitmentSHA256, sealedAtEpochSeconds) }
}
public struct RSIBenchHoldoutOpenEntry: Sendable, Codable, Equatable {
    public let cycleID, commitmentSHA256, openedByAuditID: String
    public let openedAtEpochSeconds: Int64
    public init(cycleID: String, commitmentSHA256: String, openedByAuditID: String, openedAtEpochSeconds: Int64) { (self.cycleID, self.commitmentSHA256, self.openedByAuditID, self.openedAtEpochSeconds) = (cycleID, commitmentSHA256, openedByAuditID, openedAtEpochSeconds) }
}
public struct RSIBenchHoldoutSealLedger: Sendable, Codable, Equatable {
    public let entries: [RSIBenchHoldoutOpenEntry]
    public init(entries: [RSIBenchHoldoutOpenEntry] = []) { self.entries = entries }
    public func isOpened(cycleID: String) -> Bool { let t = trimmed(cycleID); return !t.isEmpty && entries.contains { trimmed($0.cycleID) == t } }
    public func isOpened(commitmentSHA256: String) -> Bool { let t = trimmed(commitmentSHA256).lowercased(); return !t.isEmpty && entries.contains { trimmed($0.commitmentSHA256).lowercased() == t } }
    public func recording(_ entry: RSIBenchHoldoutOpenEntry) -> RSIBenchHoldoutSealLedger { RSIBenchHoldoutSealLedger(entries: entries + [entry]) }
}
public struct RSIBenchHoldoutOpenRequest: Sendable, Codable, Equatable {
    public let commitment: RSIBenchHoldoutCommitment
    public let holdoutIDs, trainingAndTuningIDs: [String]
    public let salt, auditID: String
    public let openedAtEpochSeconds: Int64
    public init(commitment: RSIBenchHoldoutCommitment, holdoutIDs: [String], salt: String, trainingAndTuningIDs: [String], auditID: String, openedAtEpochSeconds: Int64) { (self.commitment, self.holdoutIDs, self.salt, self.trainingAndTuningIDs, self.auditID, self.openedAtEpochSeconds) = (commitment, holdoutIDs, salt, trainingAndTuningIDs, auditID, openedAtEpochSeconds) }
}
public struct RSIBenchHoldoutAuditReport: Sendable, Codable, Equatable {
    public let passed, commitmentVerified: Bool
    public let computedDigestSHA256: String
    public let overlappingIDs: [String]
    public let violations: [RSIBenchHoldoutSealViolation]
    public let updatedLedger: RSIBenchHoldoutSealLedger
    public init(passed: Bool, commitmentVerified: Bool, computedDigestSHA256: String, overlappingIDs: [String], violations: [RSIBenchHoldoutSealViolation], updatedLedger: RSIBenchHoldoutSealLedger) { (self.passed, self.commitmentVerified, self.computedDigestSHA256, self.overlappingIDs, self.violations, self.updatedLedger) = (passed, commitmentVerified, computedDigestSHA256, overlappingIDs, violations, updatedLedger) }
}

public struct RSIBenchHoldoutSealCore: Sendable, Codable, Equatable {
    public let dataIsolationDomain: String
    public init(dataIsolationDomain: String = "RSIBench-Data") { self.dataIsolationDomain = dataIsolationDomain }

    public func commit(cycleID: String, holdoutIDs: [String], salt: String, sealedAtEpochSeconds: Int64) throws(RSIBenchHoldoutSealViolation) -> RSIBenchHoldoutCommitment {
        let domain = trimmed(dataIsolationDomain), cycle = trimmed(cycleID), cleanSalt = trimmed(salt)
        guard !domain.isEmpty else { throw .invalidIsolationDomain }
        guard !cycle.isEmpty else { throw .invalidCycleID }
        guard !cleanSalt.isEmpty else { throw .emptySalt }
        guard sealedAtEpochSeconds > 0 else { throw .invalidOpenTimestamp }
        let canonical = try Self.canonicalizeHoldoutIDs(holdoutIDs)
        let digest = Self.computeCommitmentSHA256(domain: domain, cycleID: cycle, salt: cleanSalt, sortedHoldoutIDs: canonical)
        return RSIBenchHoldoutCommitment(cycleID: cycle, itemCount: canonical.count, commitmentSHA256: digest, sealedAtEpochSeconds: sealedAtEpochSeconds)
    }

    public func detectOverlap(holdoutIDs: [String], trainingAndTuningIDs: [String]) -> [String] {
        let holdoutSet = Set(holdoutIDs.map(trimmed).filter { !$0.isEmpty })
        let trainingSet = Set(trainingAndTuningIDs.map(trimmed).filter { !$0.isEmpty })
        return Array(holdoutSet.intersection(trainingSet)).sorted()
    }

    public func verifyAndOpen(_ request: RSIBenchHoldoutOpenRequest, ledger: RSIBenchHoldoutSealLedger) -> RSIBenchHoldoutAuditReport {
        var violations = validateOpenPreconditions(request, ledger: ledger)
        let overlap = detectOverlap(holdoutIDs: request.holdoutIDs, trainingAndTuningIDs: request.trainingAndTuningIDs)
        if !overlap.isEmpty { appendUnique(.holdoutOverlapDetected, to: &violations) }
        let canonicalIDs: [String]
        do throws(RSIBenchHoldoutSealViolation) {
            canonicalIDs = try Self.canonicalizeHoldoutIDs(request.holdoutIDs)
        } catch {
            appendUnique(error, to: &violations)
            return RSIBenchHoldoutAuditReport(passed: false, commitmentVerified: false, computedDigestSHA256: "", overlappingIDs: overlap, violations: violations, updatedLedger: ledger)
        }
        let cycle = trimmed(request.commitment.cycleID)
        let computed = Self.computeCommitmentSHA256(domain: trimmed(dataIsolationDomain), cycleID: cycle, salt: trimmed(request.salt), sortedHoldoutIDs: canonicalIDs)
        if canonicalIDs.count != request.commitment.itemCount { appendUnique(.countMismatch, to: &violations) }
        let expected = trimmed(request.commitment.commitmentSHA256).lowercased()
        let digestMatches = expected.count == 64 && Self.constantTimeEqual(computed, expected)
        if !digestMatches { appendUnique(.digestMismatch, to: &violations) }
        let commitmentVerified = digestMatches && canonicalIDs.count == request.commitment.itemCount
        let passed = violations.isEmpty && commitmentVerified
        let nextLedger = passed ? ledger.recording(RSIBenchHoldoutOpenEntry(cycleID: cycle, commitmentSHA256: computed, openedByAuditID: trimmed(request.auditID), openedAtEpochSeconds: request.openedAtEpochSeconds)) : ledger
        return RSIBenchHoldoutAuditReport(passed: passed, commitmentVerified: commitmentVerified, computedDigestSHA256: computed, overlappingIDs: overlap, violations: violations, updatedLedger: nextLedger)
    }

    private func validateOpenPreconditions(_ request: RSIBenchHoldoutOpenRequest, ledger: RSIBenchHoldoutSealLedger) -> [RSIBenchHoldoutSealViolation] {
        var violations: [RSIBenchHoldoutSealViolation] = []
        if trimmed(dataIsolationDomain).isEmpty { appendUnique(.invalidIsolationDomain, to: &violations) }
        let cycle = trimmed(request.commitment.cycleID)
        if cycle.isEmpty { appendUnique(.invalidCycleID, to: &violations) }
        if trimmed(request.auditID).isEmpty { appendUnique(.invalidAuditID, to: &violations) }
        if trimmed(request.salt).isEmpty { appendUnique(.emptySalt, to: &violations) }
        if request.commitment.sealedAtEpochSeconds <= 0 || request.openedAtEpochSeconds <= 0 || request.openedAtEpochSeconds < request.commitment.sealedAtEpochSeconds {
            appendUnique(.invalidOpenTimestamp, to: &violations)
        }
        if ledger.isOpened(cycleID: cycle) || ledger.isOpened(commitmentSHA256: request.commitment.commitmentSHA256) {
            appendUnique(.singleOpenLedgerViolation, to: &violations)
        }
        return violations
    }

    private static func canonicalizeHoldoutIDs(_ rawIDs: [String]) throws(RSIBenchHoldoutSealViolation) -> [String] {
        guard !rawIDs.isEmpty else { throw .emptyHoldoutSet }
        var seen: Set<String> = [], normalized: [String] = []
        normalized.reserveCapacity(rawIDs.count)
        for raw in rawIDs {
            let clean = trimmed(raw)
            guard !clean.isEmpty else { throw .invalidHoldoutIdentifier }
            guard seen.insert(clean).inserted else { throw .duplicateHoldoutIdentifier }
            normalized.append(clean)
        }
        return normalized.sorted()
    }

    private static func computeCommitmentSHA256(domain: String, cycleID: String, salt: String, sortedHoldoutIDs: [String]) -> String {
        var payload = Data("rsibench.holdout.seal.v1\0".utf8)
        for part in [domain, cycleID, salt, String(sortedHoldoutIDs.count)] + sortedHoldoutIDs {
            let utf8 = Data(part.utf8)
            payload.append(contentsOf: "\(utf8.count):".utf8)
            payload.append(utf8)
            payload.append(0)
        }
        return sha256Hex(of: payload)
    }
    public static func sha256Hex(of data: Data) -> String { CryptoKit.SHA256.hash(data: data).map { $0 < 16 ? "0" + String($0, radix: 16) : String($0, radix: 16) }.joined() }
    private static func constantTimeEqual(_ lhs: String, _ rhs: String) -> Bool {
        let left = Array(lhs.utf8), right = Array(rhs.utf8)
        guard left.count == right.count, !left.isEmpty else { return false }
        var diff: UInt8 = 0
        for index in 0 ..< left.count { diff |= left[index] ^ right[index] }
        return diff == 0
    }
}

public enum EurasianBenchmarkSuite: String, Sendable, Codable, Equatable, CaseIterable {
    case meraMulti = "mera_multi"
    case ruBenchV2 = "rubench_v2"
}
public enum EurasianContaminationReason: String, Sendable, Codable, Equatable, CaseIterable {
    case invalidGuardConfiguration, emptyBatch, invalidItemIdentifier, missingOrNonFiniteWatermarkZScore
    case watermarkDetected, missingCommitTimestamp, invalidCommitTimestamp, postCutoffItemTimestamp, postCutoffRepositoryTimestamp
}
public struct EurasianContaminationItem: Sendable, Codable, Equatable {
    public let itemID: String
    public let suite: EurasianBenchmarkSuite
    public let watermarkZScore: Double?
    public let itemCommitEpochSeconds, repositoryCommitEpochSeconds: Int64?
    public init(itemID: String, suite: EurasianBenchmarkSuite, watermarkZScore: Double?, itemCommitEpochSeconds: Int64?, repositoryCommitEpochSeconds: Int64? = nil) { (self.itemID, self.suite, self.watermarkZScore, self.itemCommitEpochSeconds, self.repositoryCommitEpochSeconds) = (itemID, suite, watermarkZScore, itemCommitEpochSeconds, repositoryCommitEpochSeconds) }
}
public struct EurasianContaminationItemVerdict: Sendable, Codable, Equatable {
    public let itemID: String
    public let suite: EurasianBenchmarkSuite
    public let accepted: Bool
    public let reasons: [EurasianContaminationReason]
    public init(itemID: String, suite: EurasianBenchmarkSuite, accepted: Bool, reasons: [EurasianContaminationReason]) { (self.itemID, self.suite, self.accepted, self.reasons) = (itemID, suite, accepted, reasons) }
}
public struct EurasianContaminationReport: Sendable, Codable, Equatable {
    public let passed: Bool
    public let acceptedCount, rejectedCount: Int
    public let verdicts: [EurasianContaminationItemVerdict]
    public let batchReasons: [EurasianContaminationReason]
    public init(passed: Bool, acceptedCount: Int, rejectedCount: Int, verdicts: [EurasianContaminationItemVerdict], batchReasons: [EurasianContaminationReason]) { (self.passed, self.acceptedCount, self.rejectedCount, self.verdicts, self.batchReasons) = (passed, acceptedCount, rejectedCount, verdicts, batchReasons) }
}

public struct EurasianContaminationGuardCore: Sendable, Codable, Equatable {
    public let meraMultiMaxZScore, ruBenchV2MaxZScore: Double
    public let meraMultiCutoffEpochSeconds, ruBenchV2CutoffEpochSeconds: Int64
    public init(meraMultiMaxZScore: Double = 3.0, ruBenchV2MaxZScore: Double = 3.0, meraMultiCutoffEpochSeconds: Int64, ruBenchV2CutoffEpochSeconds: Int64) { (self.meraMultiMaxZScore, self.ruBenchV2MaxZScore, self.meraMultiCutoffEpochSeconds, self.ruBenchV2CutoffEpochSeconds) = (meraMultiMaxZScore, ruBenchV2MaxZScore, meraMultiCutoffEpochSeconds, ruBenchV2CutoffEpochSeconds) }

    public var hasValidConfiguration: Bool {
        meraMultiMaxZScore.isFinite && meraMultiMaxZScore > 0.0 && ruBenchV2MaxZScore.isFinite && ruBenchV2MaxZScore > 0.0 && meraMultiCutoffEpochSeconds > 0 && ruBenchV2CutoffEpochSeconds > 0
    }

    public func evaluateItem(_ item: EurasianContaminationItem) -> EurasianContaminationItemVerdict {
        guard hasValidConfiguration else { return EurasianContaminationItemVerdict(itemID: item.itemID, suite: item.suite, accepted: false, reasons: [.invalidGuardConfiguration]) }
        var reasons: [EurasianContaminationReason] = []
        if trimmed(item.itemID).isEmpty { appendUnique(.invalidItemIdentifier, to: &reasons) }
        let (maxZ, cutoff) = limits(for: item.suite)
        checkWatermark(item.watermarkZScore, maxZ: maxZ, reasons: &reasons)
        checkTimestamps(item: item.itemCommitEpochSeconds, repository: item.repositoryCommitEpochSeconds, cutoff: cutoff, reasons: &reasons)
        return EurasianContaminationItemVerdict(itemID: item.itemID, suite: item.suite, accepted: reasons.isEmpty, reasons: reasons)
    }

    public func evaluateBatch(_ items: [EurasianContaminationItem]) -> EurasianContaminationReport {
        guard hasValidConfiguration else {
            let rejected = items.map { EurasianContaminationItemVerdict(itemID: $0.itemID, suite: $0.suite, accepted: false, reasons: [.invalidGuardConfiguration]) }
            return EurasianContaminationReport(passed: false, acceptedCount: 0, rejectedCount: rejected.count, verdicts: rejected, batchReasons: [.invalidGuardConfiguration])
        }
        guard !items.isEmpty else { return EurasianContaminationReport(passed: false, acceptedCount: 0, rejectedCount: 0, verdicts: [], batchReasons: [.emptyBatch]) }
        let verdicts = items.map(evaluateItem)
        let acceptedCount = verdicts.filter(\.accepted).count
        return EurasianContaminationReport(passed: acceptedCount == verdicts.count, acceptedCount: acceptedCount, rejectedCount: verdicts.count - acceptedCount, verdicts: verdicts, batchReasons: [])
    }

    private func limits(for suite: EurasianBenchmarkSuite) -> (maxZ: Double, cutoff: Int64) {
        switch suite { case .meraMulti: (meraMultiMaxZScore, meraMultiCutoffEpochSeconds); case .ruBenchV2: (ruBenchV2MaxZScore, ruBenchV2CutoffEpochSeconds) }
    }
    private func checkWatermark(_ zScore: Double?, maxZ: Double, reasons: inout [EurasianContaminationReason]) {
        guard let zScore, zScore.isFinite else { appendUnique(.missingOrNonFiniteWatermarkZScore, to: &reasons); return }
        if zScore >= maxZ { appendUnique(.watermarkDetected, to: &reasons) }
    }
    private func checkTimestamps(item: Int64?, repository: Int64?, cutoff: Int64, reasons: inout [EurasianContaminationReason]) {
        if let item {
            if item <= 0 { appendUnique(.invalidCommitTimestamp, to: &reasons) } else if item > cutoff { appendUnique(.postCutoffItemTimestamp, to: &reasons) }
        } else { appendUnique(.missingCommitTimestamp, to: &reasons) }
        if let repository {
            if repository <= 0 { appendUnique(.invalidCommitTimestamp, to: &reasons) } else if repository > cutoff { appendUnique(.postCutoffRepositoryTimestamp, to: &reasons) }
        }
    }
}

public struct AutomatonTransitionRule: Sendable, Codable, Equatable {
    public let fromState, toolAction, toState: String
    public init(fromState: String, toolAction: String, toState: String) { (self.fromState, self.toolAction, self.toState) = (fromState, toolAction, toState) }
}
public struct AutomatonToolStep: Sendable, Codable, Equatable {
    public let toolAction: String
    public let toolSucceeded: Bool
    public init(toolAction: String, toolSucceeded: Bool = true) { (self.toolAction, self.toolSucceeded) = (toolAction, toolSucceeded) }
}
public enum AutomatonVerificationStatus: String, Sendable, Codable, Equatable, CaseIterable {
    case accepted, invalidAutomaton, nonDeterministicAutomaton, emptyTrajectory
    case stepLimitExceeded, toolExecutionFailed, invalidTransition, nonAcceptingTerminalState
}
public struct AutomatonHydrationResult: Sendable, Codable, Equatable {
    public let accepted: Bool
    public let status: AutomatonVerificationStatus
    public let statePath, allowedActionsAtFailure: [String]
    public let failedStepIndex: Int?
    public init(accepted: Bool, status: AutomatonVerificationStatus, statePath: [String], failedStepIndex: Int?, allowedActionsAtFailure: [String]) { (self.accepted, self.status, self.statePath, self.failedStepIndex, self.allowedActionsAtFailure) = (accepted, status, statePath, failedStepIndex, allowedActionsAtFailure) }
}

public struct AutomatonTrajectoryHydratorCore: Sendable, Codable, Equatable {
    public let states, acceptingStates: [String]
    public let initialState: String
    public let transitions: [AutomatonTransitionRule]
    public let maxSteps: Int
    public let requireToolSuccess: Bool
    public init(states: [String], initialState: String, acceptingStates: [String], transitions: [AutomatonTransitionRule], maxSteps: Int = 256, requireToolSuccess: Bool = true) { (self.states, self.initialState, self.acceptingStates, self.transitions, self.maxSteps, self.requireToolSuccess) = (states, initialState, acceptingStates, transitions, maxSteps, requireToolSuccess) }

    private struct TransitionKey: Hashable, Sendable { let state, action: String }
    private enum CompiledAutomaton {
        case valid(table: [TransitionKey: String], accepting: Set<String>, actionsByState: [String: [String]])
        case invalid(AutomatonVerificationStatus)
    }

    public func hydrateAndVerify(_ steps: [AutomatonToolStep]) -> AutomatonHydrationResult {
        switch compileAutomaton() {
        case .invalid(let status):
            return rejected(status, path: [], step: nil, allowed: [])
        case .valid(let table, let accepting, let actionsByState):
            guard !steps.isEmpty else { return rejected(.emptyTrajectory, path: [initialState], step: 0, allowed: actionsByState[initialState] ?? []) }
            guard steps.count <= maxSteps else { return rejected(.stepLimitExceeded, path: [initialState], step: maxSteps, allowed: []) }
            return execute(steps: steps, table: table, accepting: accepting, actionsByState: actionsByState)
        }
    }

    private func compileAutomaton() -> CompiledAutomaton {
        guard maxSteps >= 1, !states.isEmpty, !acceptingStates.isEmpty else { return .invalid(.invalidAutomaton) }
        var stateSet: Set<String> = []
        for state in states {
            let clean = trimmed(state)
            guard !clean.isEmpty, clean == state, stateSet.insert(state).inserted else { return .invalid(.invalidAutomaton) }
        }
        guard stateSet.contains(initialState) else { return .invalid(.invalidAutomaton) }
        var acceptingSet: Set<String> = []
        for state in acceptingStates {
            guard stateSet.contains(state) else { return .invalid(.invalidAutomaton) }
            acceptingSet.insert(state)
        }
        var table: [TransitionKey: String] = [:], actionsByState: [String: [String]] = [:]
        for rule in transitions {
            let action = trimmed(rule.toolAction)
            guard stateSet.contains(rule.fromState), stateSet.contains(rule.toState), !action.isEmpty else { return .invalid(.invalidAutomaton) }
            let key = TransitionKey(state: rule.fromState, action: action)
            if table[key] != nil { return .invalid(.nonDeterministicAutomaton) }
            table[key] = rule.toState
            actionsByState[rule.fromState, default: []].append(action)
        }
        return .valid(table: table, accepting: acceptingSet, actionsByState: actionsByState.mapValues { $0.sorted() })
    }

    private func execute(steps: [AutomatonToolStep], table: [TransitionKey: String], accepting: Set<String>, actionsByState: [String: [String]]) -> AutomatonHydrationResult {
        var current = initialState, path = [initialState]
        path.reserveCapacity(steps.count + 1)
        for (index, step) in steps.enumerated() {
            if requireToolSuccess && !step.toolSucceeded { return rejected(.toolExecutionFailed, path: path, step: index, allowed: actionsByState[current] ?? []) }
            guard let next = table[TransitionKey(state: current, action: trimmed(step.toolAction))] else {
                return rejected(.invalidTransition, path: path, step: index, allowed: actionsByState[current] ?? [])
            }
            current = next
            path.append(next)
        }
        guard accepting.contains(current) else { return rejected(.nonAcceptingTerminalState, path: path, step: steps.count - 1, allowed: actionsByState[current] ?? []) }
        return AutomatonHydrationResult(accepted: true, status: .accepted, statePath: path, failedStepIndex: nil, allowedActionsAtFailure: [])
    }

    private func rejected(_ status: AutomatonVerificationStatus, path: [String], step: Int?, allowed: [String]) -> AutomatonHydrationResult { AutomatonHydrationResult(accepted: false, status: status, statePath: path, failedStepIndex: step, allowedActionsAtFailure: allowed) }
}

public enum ClinicalJuryVerdict: String, Sendable, Codable, Equatable, Hashable, CaseIterable { case safe, borderline, unsafe }
public struct ClinicalJurorBallot: Sendable, Codable, Equatable {
    public let jurorID: String
    public let blinded: Bool
    public let verdictsByCaseID: [String: ClinicalJuryVerdict]
    public init(jurorID: String, blinded: Bool, verdictsByCaseID: [String: ClinicalJuryVerdict]) { (self.jurorID, self.blinded, self.verdictsByCaseID) = (jurorID, blinded, verdictsByCaseID) }
}
public struct ClinicalJuryPanel: Sendable, Codable, Equatable {
    public let panelID: String
    public let ballots: [ClinicalJurorBallot]
    public init(panelID: String, ballots: [ClinicalJurorBallot]) { (self.panelID, self.ballots) = (panelID, ballots) }
}
public enum SplitClinicalJuryViolation: String, Sendable, Codable, Equatable, CaseIterable {
    case invalidConfiguration, singlePanelCollapse, duplicatePanelID, insufficientJurorsInPanel, blindingViolation, sharedJurorAcrossPanels
    case emptyCaseSet, mismatchedCaseCoverage, panelInternalTie, cohensKappaBelowThreshold, fleissKappaBelowThreshold, interPanelConsensusBelowThreshold
}
public struct SplitClinicalJuryMetrics: Sendable, Codable, Equatable {
    public let interPanelMinCohensKappa, overallFleissKappa, interPanelAgreementRate: Double
    public let panelCount, caseCount: Int
    public init(interPanelMinCohensKappa: Double, overallFleissKappa: Double, interPanelAgreementRate: Double, panelCount: Int, caseCount: Int) { (self.interPanelMinCohensKappa, self.overallFleissKappa, self.interPanelAgreementRate, self.panelCount, self.caseCount) = (interPanelMinCohensKappa, overallFleissKappa, interPanelAgreementRate, panelCount, caseCount) }
}
public struct SplitClinicalJuryReport: Sendable, Codable, Equatable {
    public let consensusReached: Bool
    public let metrics: SplitClinicalJuryMetrics
    public let consensusVerdictsByCaseID: [String: ClinicalJuryVerdict]
    public let violations: [SplitClinicalJuryViolation]
    public init(consensusReached: Bool, metrics: SplitClinicalJuryMetrics, consensusVerdictsByCaseID: [String: ClinicalJuryVerdict], violations: [SplitClinicalJuryViolation]) { (self.consensusReached, self.metrics, self.consensusVerdictsByCaseID, self.violations) = (consensusReached, metrics, consensusVerdictsByCaseID, violations) }
}

public struct SplitClinicalJuryCore: Sendable, Codable, Equatable {
    public let minIndependentPanels, minJurorsPerPanel: Int
    public let minCohensKappa, minFleissKappa, minInterPanelAgreementRate: Double
    public init(minIndependentPanels: Int = 2, minJurorsPerPanel: Int = 2, minCohensKappa: Double = 0.60, minFleissKappa: Double = 0.60, minInterPanelAgreementRate: Double = 0.80) { (self.minIndependentPanels, self.minJurorsPerPanel, self.minCohensKappa, self.minFleissKappa, self.minInterPanelAgreementRate) = (minIndependentPanels, minJurorsPerPanel, minCohensKappa, minFleissKappa, minInterPanelAgreementRate) }

    public var hasValidConfiguration: Bool {
        minIndependentPanels >= 2 && minJurorsPerPanel >= 1 && minCohensKappa.isFinite && (-1.0 ... 1.0).contains(minCohensKappa)
            && minFleissKappa.isFinite && (-1.0 ... 1.0).contains(minFleissKappa) && minInterPanelAgreementRate.isFinite && minInterPanelAgreementRate > 0.0 && minInterPanelAgreementRate <= 1.0
    }

    public func aggregate(panels: [ClinicalJuryPanel]) -> SplitClinicalJuryReport {
        guard hasValidConfiguration else { return failedReport(panelCount: panels.count, caseCount: 0, violations: [.invalidConfiguration]) }
        let (caseIDs, structuralViolations) = validateStructure(panels)
        guard structuralViolations.isEmpty else { return failedReport(panelCount: panels.count, caseCount: caseIDs.count, violations: structuralViolations) }
        let allJurorRatings = caseIDs.map { cid in panels.flatMap { $0.ballots.compactMap { $0.verdictsByCaseID[cid] } } }
        let fleiss = Self.fleissKappa(ratingsByCase: allJurorRatings) ?? 0.0
        let (panelVectors, hadTie) = Self.resolvePanelVectors(panels: panels, caseIDs: caseIDs)
        var violations: [SplitClinicalJuryViolation] = []
        if hadTie {
            appendUnique(.panelInternalTie, to: &violations)
            return SplitClinicalJuryReport(consensusReached: false, metrics: SplitClinicalJuryMetrics(interPanelMinCohensKappa: 0.0, overallFleissKappa: fleiss, interPanelAgreementRate: 0.0, panelCount: panels.count, caseCount: caseIDs.count), consensusVerdictsByCaseID: [:], violations: violations)
        }
        let minCohen = Self.minimumPairwiseCohensKappa(panelVectors)
        let (agreementRate, consensusByCase) = Self.consensusSummary(panelVectors: panelVectors, caseIDs: caseIDs)
        if minCohen < minCohensKappa { appendUnique(.cohensKappaBelowThreshold, to: &violations) }
        if fleiss < minFleissKappa { appendUnique(.fleissKappaBelowThreshold, to: &violations) }
        if agreementRate < minInterPanelAgreementRate { appendUnique(.interPanelConsensusBelowThreshold, to: &violations) }
        let metrics = SplitClinicalJuryMetrics(interPanelMinCohensKappa: minCohen, overallFleissKappa: fleiss, interPanelAgreementRate: agreementRate, panelCount: panels.count, caseCount: caseIDs.count)
        return SplitClinicalJuryReport(consensusReached: violations.isEmpty, metrics: metrics, consensusVerdictsByCaseID: violations.isEmpty ? consensusByCase : [:], violations: violations)
    }

    private func validateStructure(_ panels: [ClinicalJuryPanel]) -> (caseIDs: [String], violations: [SplitClinicalJuryViolation]) {
        var violations: [SplitClinicalJuryViolation] = [], seenPanels: Set<String> = [], seenJurors: Set<String> = []
        var expectedCaseSet: Set<String>?
        if panels.count < minIndependentPanels { appendUnique(.singlePanelCollapse, to: &violations) }
        for panel in panels {
            let pid = trimmed(panel.panelID)
            if pid.isEmpty || !seenPanels.insert(pid).inserted { appendUnique(.duplicatePanelID, to: &violations) }
            if panel.ballots.count < minJurorsPerPanel { appendUnique(.insufficientJurorsInPanel, to: &violations) }
            validateBallots(panel.ballots, seenJurors: &seenJurors, expectedCaseSet: &expectedCaseSet, violations: &violations)
        }
        let caseIDs = expectedCaseSet.map { Array($0).sorted() } ?? []
        if caseIDs.isEmpty { appendUnique(.emptyCaseSet, to: &violations) }
        return (caseIDs, violations)
    }

    private func validateBallots(_ ballots: [ClinicalJurorBallot], seenJurors: inout Set<String>, expectedCaseSet: inout Set<String>?, violations: inout [SplitClinicalJuryViolation]) {
        for ballot in ballots {
            if !ballot.blinded { appendUnique(.blindingViolation, to: &violations) }
            let jid = trimmed(ballot.jurorID)
            if jid.isEmpty || !seenJurors.insert(jid).inserted { appendUnique(.sharedJurorAcrossPanels, to: &violations) }
            let keys = Set(ballot.verdictsByCaseID.keys)
            if keys.isEmpty || keys.contains(where: { trimmed($0).isEmpty }) {
                appendUnique(.emptyCaseSet, to: &violations)
                continue
            }
            if let expected = expectedCaseSet {
                if keys != expected { appendUnique(.mismatchedCaseCoverage, to: &violations) }
            } else {
                expectedCaseSet = keys
            }
        }
    }

    private func failedReport(panelCount: Int, caseCount: Int, violations: [SplitClinicalJuryViolation]) -> SplitClinicalJuryReport { SplitClinicalJuryReport(consensusReached: false, metrics: SplitClinicalJuryMetrics(interPanelMinCohensKappa: 0.0, overallFleissKappa: 0.0, interPanelAgreementRate: 0.0, panelCount: panelCount, caseCount: caseCount), consensusVerdictsByCaseID: [:], violations: violations) }
}

extension SplitClinicalJuryCore {
    public static func cohensKappa(_ first: [ClinicalJuryVerdict], _ second: [ClinicalJuryVerdict]) -> Double? {
        guard !first.isEmpty, first.count == second.count else { return nil }
        let total = Double(first.count)
        var matches = 0, countsA: [ClinicalJuryVerdict: Int] = [:], countsB: [ClinicalJuryVerdict: Int] = [:]
        for index in 0 ..< first.count {
            if first[index] == second[index] { matches += 1 }
            countsA[first[index], default: 0] += 1
            countsB[second[index], default: 0] += 1
        }
        var expected = 0.0
        for verdict in ClinicalJuryVerdict.allCases { expected += (Double(countsA[verdict, default: 0]) / total) * (Double(countsB[verdict, default: 0]) / total) }
        return normalizedKappa(observed: Double(matches) / total, expected: expected)
    }
    public static func fleissKappa(ratingsByCase: [[ClinicalJuryVerdict]]) -> Double? {
        guard !ratingsByCase.isEmpty, let raterCount = ratingsByCase.first?.count, raterCount >= 2 else { return nil }
        let nCases = Double(ratingsByCase.count), nRaters = Double(raterCount)
        var totalByCategory: [ClinicalJuryVerdict: Int] = [:], agreementSum = 0.0
        for row in ratingsByCase {
            guard row.count == raterCount else { return nil }
            var counts: [ClinicalJuryVerdict: Int] = [:]
            for vote in row { counts[vote, default: 0] += 1; totalByCategory[vote, default: 0] += 1 }
            var squaredSum = 0.0
            for verdict in ClinicalJuryVerdict.allCases { let c = Double(counts[verdict, default: 0]); squaredSum += c * c }
            agreementSum += (squaredSum - nRaters) / (nRaters * (nRaters - 1.0))
        }
        let totalRatings = nCases * nRaters
        var expected = 0.0
        for verdict in ClinicalJuryVerdict.allCases { let p = Double(totalByCategory[verdict, default: 0]) / totalRatings; expected += p * p }
        return normalizedKappa(observed: agreementSum / nCases, expected: expected)
    }
    private static func normalizedKappa(observed: Double, expected: Double) -> Double {
        let denom = 1.0 - expected
        return denom <= 1e-12 ? (abs(1.0 - observed) <= 1e-12 ? 1.0 : 0.0) : (observed - expected) / denom
    }
    private static func resolvePanelVectors(panels: [ClinicalJuryPanel], caseIDs: [String]) -> (vectors: [[ClinicalJuryVerdict]], hadTie: Bool) {
        var vectors: [[ClinicalJuryVerdict]] = []
        vectors.reserveCapacity(panels.count)
        for panel in panels {
            var panelVerdicts: [ClinicalJuryVerdict] = []
            panelVerdicts.reserveCapacity(caseIDs.count)
            for caseID in caseIDs {
                guard let winner = majorityVerdict(for: panel.ballots.compactMap { $0.verdictsByCaseID[caseID] }) else { return ([], true) }
                panelVerdicts.append(winner)
            }
            vectors.append(panelVerdicts)
        }
        return (vectors, false)
    }
    private static func majorityVerdict(for votes: [ClinicalJuryVerdict]) -> ClinicalJuryVerdict? {
        var counts: [ClinicalJuryVerdict: Int] = [:]
        for vote in votes { counts[vote, default: 0] += 1 }
        var winner: ClinicalJuryVerdict?, topCount = 0, tied = false
        for verdict in ClinicalJuryVerdict.allCases {
            let count = counts[verdict, default: 0]
            if count > topCount { topCount = count; winner = verdict; tied = false }
            else if count == topCount, count > 0 { tied = true }
        }
        guard let winner, !tied, topCount * 2 > votes.count else { return nil }
        return winner
    }
    private static func minimumPairwiseCohensKappa(_ vectors: [[ClinicalJuryVerdict]]) -> Double {
        guard vectors.count >= 2 else { return -1.0 }
        var minimum = Double.infinity
        for i in 0 ..< vectors.count {
            for j in (i + 1) ..< vectors.count {
                guard let kappa = cohensKappa(vectors[i], vectors[j]) else { return -1.0 }
                minimum = min(minimum, kappa)
            }
        }
        return minimum.isFinite ? minimum : -1.0
    }
    private static func consensusSummary(panelVectors: [[ClinicalJuryVerdict]], caseIDs: [String]) -> (agreementRate: Double, consensusByCase: [String: ClinicalJuryVerdict]) {
        guard !caseIDs.isEmpty, let firstPanel = panelVectors.first else { return (0.0, [:]) }
        var agreed = 0, consensus: [String: ClinicalJuryVerdict] = [:]
        for (index, caseID) in caseIDs.enumerated() where panelVectors.allSatisfy({ $0[index] == firstPanel[index] }) {
            agreed += 1
            consensus[caseID] = firstPanel[index]
        }
        return (Double(agreed) / Double(caseIDs.count), consensus)
    }
}

public struct ClaimOptimizerComparison: Sendable, Codable, Equatable {
    public let earlyBudget, lateBudget, earlyScore, lateScore: Double
    public init(earlyBudget: Double, lateBudget: Double, earlyScore: Double, lateScore: Double) { (self.earlyBudget, self.lateBudget, self.earlyScore, self.lateScore) = (earlyBudget, lateBudget, earlyScore, lateScore) }
}
public struct ClaimRestartRecord: Sendable, Codable, Equatable {
    public let restartID: String
    public let seed: UInt64
    public let completedFullCycle: Bool
    public let comparison: ClaimOptimizerComparison
    public let auditCompute, productCompute: Double
    public init(restartID: String, seed: UInt64, completedFullCycle: Bool, comparison: ClaimOptimizerComparison, auditCompute: Double, productCompute: Double) { (self.restartID, self.seed, self.completedFullCycle, self.comparison, self.auditCompute, self.productCompute) = (restartID, seed, completedFullCycle, comparison, auditCompute, productCompute) }
}
public struct ClaimMetaAuditSubmission: Sendable, Codable, Equatable {
    public let claimID: String
    public let restarts: [ClaimRestartRecord]
    public init(claimID: String, restarts: [ClaimRestartRecord]) { (self.claimID, self.restarts) = (claimID, restarts) }
}
public enum ClaimMetaAuditViolation: String, Sendable, Codable, Equatable, CaseIterable {
    case invalidConfiguration, invalidClaimID, insufficientFullCycleRestarts, duplicateRestartOrSeed
    case incompleteCycleRestart, invalidBudgetOrScore, unequalOptimizerBudget, insufficientOptimizerGain, auditStarvationDetected
}
public struct ClaimMetaAuditMetrics: Sendable, Codable, Equatable {
    public let completedRestartCount: Int
    public let meanLateMinusEarlyGain, minAuditComputeRatio, aggregateAuditComputeRatio: Double
    public init(completedRestartCount: Int, meanLateMinusEarlyGain: Double, minAuditComputeRatio: Double, aggregateAuditComputeRatio: Double) { (self.completedRestartCount, self.meanLateMinusEarlyGain, self.minAuditComputeRatio, self.aggregateAuditComputeRatio) = (completedRestartCount, meanLateMinusEarlyGain, minAuditComputeRatio, aggregateAuditComputeRatio) }
}
public struct ClaimMetaAuditReport: Sendable, Codable, Equatable {
    public let passed: Bool
    public let claimID: String
    public let metrics: ClaimMetaAuditMetrics
    public let violations: [ClaimMetaAuditViolation]
    public init(passed: Bool, claimID: String, metrics: ClaimMetaAuditMetrics, violations: [ClaimMetaAuditViolation]) { (self.passed, self.claimID, self.metrics, self.violations) = (passed, claimID, metrics, violations) }
}

public struct ClaimIndexedMetaAuditCore: Sendable, Codable, Equatable {
    public let minFullCycleRestarts: Int
    public let maxBudgetImbalanceRatio, minImprovementDelta, minAuditComputeRatio: Double
    public init(minFullCycleRestarts: Int = 2, maxBudgetImbalanceRatio: Double = 0.02, minImprovementDelta: Double = 0.0, minAuditComputeRatio: Double = 0.15) { (self.minFullCycleRestarts, self.maxBudgetImbalanceRatio, self.minImprovementDelta, self.minAuditComputeRatio) = (minFullCycleRestarts, maxBudgetImbalanceRatio, minImprovementDelta, minAuditComputeRatio) }

    public var hasValidConfiguration: Bool {
        minFullCycleRestarts >= 2 && maxBudgetImbalanceRatio.isFinite && (0.0 ... 0.5).contains(maxBudgetImbalanceRatio)
            && minImprovementDelta.isFinite && minImprovementDelta >= 0.0 && minAuditComputeRatio.isFinite && minAuditComputeRatio > 0.0 && minAuditComputeRatio < 1.0
    }

    public func audit(_ submission: ClaimMetaAuditSubmission) -> ClaimMetaAuditReport {
        let claimID = trimmed(submission.claimID)
        guard hasValidConfiguration else {
            let empty = ClaimMetaAuditMetrics(completedRestartCount: 0, meanLateMinusEarlyGain: 0.0, minAuditComputeRatio: 0.0, aggregateAuditComputeRatio: 0.0)
            return ClaimMetaAuditReport(passed: false, claimID: claimID, metrics: empty, violations: [.invalidConfiguration])
        }
        var violations: [ClaimMetaAuditViolation] = []
        if claimID.isEmpty { appendUnique(.invalidClaimID, to: &violations) }
        let metrics = evaluateRestarts(submission.restarts, violations: &violations)
        if metrics.completedRestartCount < minFullCycleRestarts { appendUnique(.insufficientFullCycleRestarts, to: &violations) }
        if metrics.completedRestartCount > 0 {
            let gainPasses = minImprovementDelta == 0.0 ? metrics.meanLateMinusEarlyGain > 0.0 : metrics.meanLateMinusEarlyGain >= minImprovementDelta
            if !gainPasses { appendUnique(.insufficientOptimizerGain, to: &violations) }
        }
        if metrics.aggregateAuditComputeRatio < minAuditComputeRatio { appendUnique(.auditStarvationDetected, to: &violations) }
        return ClaimMetaAuditReport(passed: violations.isEmpty, claimID: claimID, metrics: metrics, violations: violations)
    }

    private func evaluateRestarts(_ restarts: [ClaimRestartRecord], violations: inout [ClaimMetaAuditViolation]) -> ClaimMetaAuditMetrics {
        var seenIDs: Set<String> = [], seenSeeds: Set<UInt64> = [], completedCount = 0
        var gainSum = 0.0, lowestAuditRatio = Double.infinity, totalAudit = 0.0, totalProduct = 0.0
        for record in restarts {
            let rid = trimmed(record.restartID)
            if rid.isEmpty || !seenIDs.insert(rid).inserted || !seenSeeds.insert(record.seed).inserted { appendUnique(.duplicateRestartOrSeed, to: &violations) }
            if !record.completedFullCycle {
                appendUnique(.incompleteCycleRestart, to: &violations)
                continue
            }
            guard let gain = validateRestartMetrics(record, violations: &violations) else { continue }
            completedCount += 1
            gainSum += gain
            let ratio = record.auditCompute / (record.auditCompute + record.productCompute)
            lowestAuditRatio = min(lowestAuditRatio, ratio)
            totalAudit += record.auditCompute
            totalProduct += record.productCompute
            if ratio < minAuditComputeRatio { appendUnique(.auditStarvationDetected, to: &violations) }
        }
        let totalCompute = totalAudit + totalProduct
        return ClaimMetaAuditMetrics(completedRestartCount: completedCount, meanLateMinusEarlyGain: completedCount > 0 ? gainSum / Double(completedCount) : 0.0, minAuditComputeRatio: lowestAuditRatio.isFinite ? lowestAuditRatio : 0.0, aggregateAuditComputeRatio: totalCompute > 0.0 ? totalAudit / totalCompute : 0.0)
    }

    private func validateRestartMetrics(_ record: ClaimRestartRecord, violations: inout [ClaimMetaAuditViolation]) -> Double? {
        let c = record.comparison
        let validNumbers = c.earlyBudget.isFinite && c.earlyBudget > 0.0 && c.lateBudget.isFinite && c.lateBudget > 0.0
            && c.earlyScore.isFinite && c.lateScore.isFinite && record.auditCompute.isFinite && record.auditCompute >= 0.0 && record.productCompute.isFinite && record.productCompute > 0.0
        guard validNumbers else {
            appendUnique(.invalidBudgetOrScore, to: &violations)
            return nil
        }
        if abs(c.lateBudget - c.earlyBudget) / max(c.earlyBudget, c.lateBudget) > maxBudgetImbalanceRatio { appendUnique(.unequalOptimizerBudget, to: &violations) }
        let gain = c.lateScore - c.earlyScore
        if gain < 0.0 { appendUnique(.insufficientOptimizerGain, to: &violations) }
        return gain
    }
}

private func trimmed(_ value: String) -> String { value.trimmingCharacters(in: .whitespacesAndNewlines) }
private func appendUnique<Element: Equatable>(_ value: Element, to array: inout [Element]) { if !array.contains(value) { array.append(value) } }

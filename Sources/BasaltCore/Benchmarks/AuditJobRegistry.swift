import Foundation

public protocol AuditExecutionHost: Sendable {
    var allowsNetwork: Bool { get }
    var allowsFileWrites: Bool { get }
    func execute(_ request: ValidatedAuditRunRequest, onProgress: @escaping @Sendable (Double) async -> Void) async throws(AuditCenterFailure) -> AuditExecutionOutput
}

public struct UnavailableAuditExecutionHost: AuditExecutionHost {
    public let allowsNetwork = false
    public let allowsFileWrites = false

    public init() {}

    public func execute(_ request: ValidatedAuditRunRequest, onProgress: @escaping @Sendable (Double) async -> Void) async throws(AuditCenterFailure) -> AuditExecutionOutput {
        throw .hostUnavailable
    }
}

public struct OfflineAuditExecutionHost: AuditExecutionHost {
    public let allowsNetwork = false
    public let allowsFileWrites = false

    public init() {}

    public func execute(_ validated: ValidatedAuditRunRequest, onProgress: @escaping @Sendable (Double) async -> Void) async throws(AuditCenterFailure) -> AuditExecutionOutput {
        await onProgress(0.25)
        let req = validated.request
        guard req.action == .benchReport else {
            throw .blockedAction(req.action.rawValue, reason: "server_action_not_implemented")
        }
        guard req.compose == req.flags.contains("--compose") else {
            throw .invalidFlags
        }
        guard let data = validated.evidenceData else { throw .invalidEvidence("missing_evidence_data") }
        let verification = OfflineAuditEvidenceVerifier.verify(
            data: data,
            expectedRevision: req.revision,
            method: req.method
        )
        guard verification.evidenceVerified else {
            throw .invalidEvidence(verification.failureReasons.first?.rawValue ?? "audit_record_reconciliation_failed")
        }
        if let reportedBudget = verification.controlMetrics?.observedCounts["budget"],
           reportedBudget != req.budget {
            throw .invalidEvidence("budget_mismatch")
        }
        guard let rendered = try? AuditRecords.report(method: req.method, data: data, compose: req.compose) else {
            throw .invalidEvidence("audit_record_reconciliation_failed")
        }
        await onProgress(0.85)
        let metricsSource = req.compose
            ? ((try? AuditRecords.report(method: req.method, data: data, compose: false)) ?? rendered)
            : rendered
        let metrics = OfflineAuditEvidenceVerifier.extractControlMetrics(method: req.method, evidenceData: data, reportRendered: metricsSource, budget: req.budget)
        if (req.method == "harc" || req.method == "xstest"),
           metrics.sampleSize != req.budget || metrics.observedCounts["missing", default: 0] != 0 {
            throw .invalidEvidence("budget_mismatch")
        }
        let digest = CanonicalManifestDigest.sha256Hex(of: Data(rendered.utf8))
        let summary = "method=\(req.method) revision=\(req.revision) samples=\(metrics.sampleSize) denominator=\(metrics.applicableDenominator) status=report-only"
        await onProgress(1.0)
        return AuditExecutionOutput(metrics: metrics, reportSummary: summary, reportDigestSHA256: digest)
    }
}

public actor AuditJobRegistry {
    private struct Record {
        var state: AuditJobState
        let digest: String
        var rawSummary: String?
        var task: Task<Void, Never>?
        var isDraining = false
    }

    public static let maxJobs = 256
    private let inventory: AuditCapabilityInventory
    private let nowMs: @Sendable () -> Int64
    private var records: [String: Record] = [:]
    private var requestIndex: [String: String] = [:]
    private var insertionOrder: [String] = []
    private var closed = false

    public init(inventory: AuditCapabilityInventory = .current, nowMs: @escaping @Sendable () -> Int64 = { Int64(Date().timeIntervalSince1970 * 1000) }) {
        (self.inventory, self.nowMs) = (inventory, nowMs)
    }

    public var totalCount: Int { records.count }
    public var activeCount: Int {
        records.values.count { !$0.state.phase.isTerminal || $0.isDraining || $0.task != nil }
    }

    public func start(_ validated: ValidatedAuditRunRequest, host: any AuditExecutionHost) async throws(AuditCenterFailure) -> AuditJobState {
        guard !closed else { throw .hostUnavailable }
        guard !host.allowsNetwork, !host.allowsFileWrites else {
            throw .blockedAction(validated.request.action.rawValue, reason: "host_violates_offline_profile")
        }
        let req = validated.request
        let key = "\(req.principalID)::\(req.serverSessionID)::\(req.requestID)"
        if let existingID = requestIndex[key], let existing = records[existingID] {
            guard existing.digest == validated.canonicalDigestSHA256 else { throw .duplicateRequestMismatch }
            return existing.state
        }
        evictOldestTerminalIfNeeded()
        guard records.count < Self.maxJobs else { throw .busy }
        let jobID = UUID().uuidString
        let initial = AuditJobState(jobID: jobID, owner: req.owner, target: req.target, createdAtMs: nowMs(), outcome: AuditJobOutcome(phase: .queued, progress: 0), conformanceStatus: inventory.conformanceStatus)
        let task = Task { await self.executeJob(jobID: jobID, validated: validated, host: host) }
        records[jobID] = Record(state: initial, digest: validated.canonicalDigestSHA256, rawSummary: nil, task: task)
        requestIndex[key] = jobID
        insertionOrder.append(jobID)
        return initial
    }

    public func state(jobID: String, principalID: String, serverSessionID: String) throws(AuditCenterFailure) -> AuditJobState {
        try ownedRecord(jobID: jobID, principalID: principalID, serverSessionID: serverSessionID).state
    }

    public func cancel(jobID: String, principalID: String, serverSessionID: String) async throws(AuditCenterFailure) -> AuditJobState {
        try await cancel(jobID: jobID, principalID: principalID, serverSessionID: serverSessionID, afterJoin: nil)
    }

    package func cancel(
        jobID: String,
        principalID: String,
        serverSessionID: String,
        afterJoin: (@Sendable () async -> Void)?
    ) async throws(AuditCenterFailure) -> AuditJobState {
        var record = try ownedRecord(jobID: jobID, principalID: principalID, serverSessionID: serverSessionID)
        let taskToJoin = record.task
        if !record.state.phase.isTerminal {
            markTerminal(
                jobID: jobID,
                outcome: AuditJobOutcome(phase: .cancelled, progress: record.state.progress, finishedAtMs: nowMs(), errorCode: AuditCenterFailure.cancelled.errorCode),
                summary: nil,
                draining: taskToJoin != nil
            )
            taskToJoin?.cancel()
        } else if taskToJoin != nil, !record.isDraining {
            record.isDraining = true
            records[jobID] = record
        }
        let terminalSnapshot = records[jobID]?.state ?? record.state
        if let taskToJoin {
            await withTaskCancellationShield { await taskToJoin.value }
        }
        await afterJoin?()
        return records[jobID]?.state ?? terminalSnapshot
    }

    public func displayCopy(jobID: String, principalID: String, serverSessionID: String) throws(AuditCenterFailure) -> AuditDisplayCopy {
        let record = try ownedRecord(jobID: jobID, principalID: principalID, serverSessionID: serverSessionID)
        let fallback = AuditControlMetrics(counts: AuditControlCounts(sampleSize: 0, applicableDenominator: 0, unavailableCount: 1), reportOnly: true, unavailable: record.state.phase != .completed)
        return AuditDisplayCopy.make(
            runID: record.state.jobID, method: record.state.target.method, revision: record.state.target.revision,
            rawSummary: record.rawSummary ?? "phase=\(record.state.phase.rawValue) method=\(record.state.target.method)",
            metrics: record.state.metrics ?? fallback, inventory: inventory
        )
    }

    public func waitForCompletion(jobID: String) async {
        if let task = records[jobID]?.task { await task.value }
    }

    public func shutdown() async {
        closed = true
        let running = records.values.compactMap(\.task)
        for id in records.keys {
            guard let record = records[id] else { continue }
            if !record.state.phase.isTerminal {
                markTerminal(
                    jobID: id,
                    outcome: AuditJobOutcome(phase: .cancelled, progress: record.state.progress, finishedAtMs: nowMs(), errorCode: AuditCenterFailure.cancelled.errorCode),
                    summary: nil,
                    draining: record.task != nil
                )
            } else if record.task != nil, !record.isDraining {
                var updated = record
                updated.isDraining = true
                records[id] = updated
            }
        }
        for task in running { task.cancel() }
        await withTaskCancellationShield { for task in running { await task.value } }
    }

    private func ownedRecord(jobID: String, principalID: String, serverSessionID: String) throws(AuditCenterFailure) -> Record {
        guard let record = records[jobID] else { throw .notFound }
        guard record.state.owner.principalID == principalID, record.state.owner.serverSessionID == serverSessionID else { throw .forbidden }
        return record
    }

    private func executeJob(jobID: String, validated: ValidatedAuditRunRequest, host: any AuditExecutionHost) async {
        defer { finishTask(jobID: jobID) }
        guard let existing = records[jobID], !existing.state.phase.isTerminal, !Task.isCancelled else { return }
        updateProgress(jobID: jobID, phase: .running, progress: 0.05)
        do throws(AuditCenterFailure) {
            let output = try await host.execute(validated) { [weak self] progress in await self?.updateProgress(jobID: jobID, phase: .running, progress: progress) }
            guard !Task.isCancelled, records[jobID]?.state.phase.isTerminal == false else { return }
            markTerminal(jobID: jobID, outcome: AuditJobOutcome(phase: .completed, progress: 1.0, finishedAtMs: nowMs(), metrics: output.metrics, reportDigestSHA256: output.reportDigestSHA256), summary: output.reportSummary, draining: false)
        } catch {
            guard let current = records[jobID], !current.state.phase.isTerminal else { return }
            let phase: AuditJobPhase = Task.isCancelled || error == .cancelled ? .cancelled : .failed
            markTerminal(jobID: jobID, outcome: AuditJobOutcome(phase: phase, progress: current.state.progress, finishedAtMs: nowMs(), errorCode: error.errorCode), summary: nil, draining: false)
        }
    }

    private func updateProgress(jobID: String, phase: AuditJobPhase, progress: Double) {
        guard var record = records[jobID], !record.state.phase.isTerminal else { return }
        let cur = record.state
        record.state = AuditJobState(jobID: cur.jobID, owner: cur.owner, target: cur.target, createdAtMs: cur.createdAtMs, outcome: AuditJobOutcome(phase: phase, progress: progress), conformanceStatus: cur.conformanceStatus)
        records[jobID] = record
    }

    private func markTerminal(jobID: String, outcome: AuditJobOutcome, summary: String?, draining: Bool) {
        guard var record = records[jobID], !record.state.phase.isTerminal else { return }
        let cur = record.state
        record.state = AuditJobState(jobID: cur.jobID, owner: cur.owner, target: cur.target, createdAtMs: cur.createdAtMs, outcome: outcome, conformanceStatus: cur.conformanceStatus)
        record.rawSummary = summary
        record.isDraining = draining
        records[jobID] = record
    }

    private func finishTask(jobID: String) {
        guard var record = records[jobID] else { return }
        record.task = nil
        record.isDraining = false
        records[jobID] = record
    }

    private func evictOldestTerminalIfNeeded() {
        guard records.count >= Self.maxJobs else { return }
        if let idx = insertionOrder.firstIndex(where: { id in
            guard let record = records[id] else { return false }
            return record.state.phase.isTerminal && !record.isDraining && record.task == nil
        }) {
            let victim = insertionOrder.remove(at: idx)
            if let old = records.removeValue(forKey: victim) {
                requestIndex.removeValue(forKey: "\(old.state.owner.principalID)::\(old.state.owner.serverSessionID)::\(old.state.owner.requestID)")
            }
        }
    }
}

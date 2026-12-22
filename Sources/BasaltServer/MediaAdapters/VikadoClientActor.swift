import BasaltCore
import CryptoKit
import Darwin
import Foundation

public struct VikadoRecoveryPolicy: Sendable {
    public let maxAttempts: Int
    public let pollDelay: @Sendable (Duration) async throws -> Void

    public init(
        maxAttempts: Int = 5,
        pollDelay: @escaping @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) }
    ) {
        self.maxAttempts = max(1, maxAttempts)
        self.pollDelay = pollDelay
    }
}

public actor VikadoClientActor {
    struct ManagedJob {
        var state: VikadoJobStateMachine
        var progress: Double
        var stagedFileURL: URL?
        var remoteCancelSent: Bool
        var cancelRequested: Bool
        var errorCode: String?
        var errorMessage: String?
    }

    public let config: VikadoConfig
    let transport: any VikadoHTTPTransport
    let stagingRoot: URL
    let cancelTimer: @Sendable (Duration) async throws -> Void
    let onPhaseHook: (@Sendable (VikadoJobPhase, String) async -> Void)?
    let recovery: VikadoRecoveryPolicy
    var jobs: [String: ManagedJob] = [:]
    var observers: [String: [UUID: AsyncStream<VikadoProgressEvent>.Continuation]] = [:]
    var observerPrincipals: [String: [UUID: String]] = [:]
    var revokedPrincipals: Set<String> = []
    var pumpTasks: [String: Task<Void, Never>] = [:]
    var pumpTokens: [String: UUID] = [:]
    var cancelAttempted: Set<String> = []

    public init(
        config: VikadoConfig = .fromEnvironment(),
        transport: any VikadoHTTPTransport = URLSessionVikadoTransport(),
        cancelTimer: @escaping @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) },
        onPhaseHook: (@Sendable (VikadoJobPhase, String) async -> Void)? = nil,
        recovery: VikadoRecoveryPolicy = .init()
    ) {
        self.config = config
        self.transport = transport
        self.stagingRoot = (config.stagingDirectory ?? Self.defaultStagingRoot).standardizedFileURL
        self.cancelTimer = cancelTimer
        self.onPhaseHook = onPhaseHook
        self.recovery = recovery
    }

    public static var defaultStagingRoot: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(path: ".basalt/vikado-staging", directoryHint: .isDirectory)
    }

    public func checkStatus() async -> VikadoStatusSnapshot {
        let endpoint: VikadoEndpointPolicy.ValidatedEndpoint
        do throws(VikadoError) {
            endpoint = try VikadoEndpointPolicy.validate(baseURL: config.baseURL, proxyAuth: config.proxyAuth)
        } catch {
            return VikadoStatusSnapshot(
                configured: false,
                reachable: false,
                compatible: false,
                redactedHost: VikadoEndpointPolicy.redactedHost(of: config.baseURL),
                details: VikadoVersionDetails(incompatibleReason: error.errorCode)
            )
        }
        return await probeStatus(endpoint: endpoint)
    }

    public func jobSummary(jobID: String, accountID: String, serverSessionID: String? = nil) throws(VikadoError) -> VikadoJobSummary {
        makeSummary(try ownedJob(jobID: jobID, accountID: accountID, serverSessionID: serverSessionID))
    }

    public func revokePrincipal(_ principalID: String) {
        revokedPrincipals.insert(principalID)
        for (jobID, mapping) in observerPrincipals {
            for (observerID, ownerPrincipal) in mapping where ownerPrincipal == principalID {
                observers[jobID]?.removeValue(forKey: observerID)?.finish()
                observerPrincipals[jobID]?.removeValue(forKey: observerID)
            }
            if observers[jobID]?.isEmpty == true { observers.removeValue(forKey: jobID) }
            if observerPrincipals[jobID]?.isEmpty == true { observerPrincipals.removeValue(forKey: jobID) }
        }
    }

    public func subscribe(jobID: String, accountID: String, serverSessionID: String? = nil) throws(VikadoError) -> AsyncStream<VikadoProgressEvent> {
        let managed = try ownedJob(jobID: jobID, accountID: accountID, serverSessionID: serverSessionID)
        let observerID = UUID()
        let initial = VikadoProgressEvent(
            jobID: jobID,
            phase: managed.state.phase,
            progress: managed.progress,
            message: managed.errorMessage
        )
        let isTerminal = managed.state.phase.isTerminal
        let stream = AsyncStream<VikadoProgressEvent>(bufferingPolicy: .bufferingNewest(32)) { continuation in
            continuation.yield(initial)
            if isTerminal {
                continuation.finish()
                return
            }
            observers[jobID, default: [:]][observerID] = continuation
            observerPrincipals[jobID, default: [:]][observerID] = accountID
            continuation.onTermination = { _ in
                Task { await self.removeObserver(jobID: jobID, observerID: observerID) }
            }
        }
        if !isTerminal, managed.state.phase == .observeSSE, pumpTasks[jobID] == nil,
           let endpoint = try? VikadoEndpointPolicy.validate(baseURL: config.baseURL, proxyAuth: config.proxyAuth) {
            startEventPump(jobID: jobID, endpoint: endpoint)
        }
        return stream
    }

    public func verifyPostizHandoff(
        _ consent: VikadoToPostizConsent,
        accountID: String
    ) throws(VikadoError) -> VikadoLocalDownloadReceipt {
        let managed = try ownedJob(jobID: consent.vikadoJobID, accountID: accountID)
        guard managed.state.phase == .completed, let receipt = managed.state.localDownloadReceipt else {
            throw .consentRequired(reason: "Vikado job must complete verified download before Postiz handoff")
        }
        try consent.validate(against: receipt)
        return receipt
    }
}

extension VikadoClientActor {
    public func submitRender(
        project: VikadoProjectDocument,
        assets: [VikadoUploadAsset],
        owner: VikadoJobOwner
    ) async throws(VikadoError) -> VikadoJobSummary {
        let endpoint = try await ensureCompatibleEndpoint()
        guard project.renderOptions.quality != .lossless else {
            throw .invalidRequest(reason: "Vikado render quality 'lossless' is not supported by upstream Vikado v1")
        }
        let prepared = try prepareUploads(assets)
        try verifyProjectMatchesUploads(project: project, uploads: prepared)
        let rawJobID = try await transport.createJob(endpoint: endpoint, auth: config.proxyAuth, project: project)
        let jobID = try registerNewJob(rawJobID: rawJobID, owner: owner)
        await onPhaseHook?(.createProject, jobID)
        try await uploadAssetsPhase(jobID: jobID, endpoint: endpoint, uploads: prepared)
        await onPhaseHook?(.uploadAssets, jobID)
        return try await startRenderPhase(jobID: jobID, endpoint: endpoint, project: project)
    }

    public func cancelJob(
        id jobID: String,
        accountID: String,
        sessionID: String
    ) async throws(VikadoError) -> VikadoJobSummary {
        let managed = try ownedJob(jobID: jobID, accountID: accountID)
        guard managed.state.owner.sessionID == sessionID else {
            throw .forbidden(reason: "only the initiating owner session may cancel this Vikado render job")
        }
        if managed.state.phase == .completed { return makeSummary(managed) }
        jobs[jobID]?.cancelRequested = true
        let shouldSendRemote = cancelAttempted.insert(jobID).inserted
        let remotePhase: VikadoJobPhase?
        if shouldSendRemote, let endpoint = try? VikadoEndpointPolicy.validate(baseURL: config.baseURL, proxyAuth: config.proxyAuth) {
            remotePhase = await performBoundedRemoteCancel(jobID: jobID, endpoint: endpoint)
            jobs[jobID]?.remoteCancelSent = true
        } else {
            remotePhase = nil
        }
        guard var current = jobs[jobID] else { throw .notFound(jobID: jobID) }
        let finalPhase = current.state.reconcileCancel(remoteTerminalPhase: remotePhase)
        if finalPhase == .completed {
            current.cancelRequested = false
            current.progress = 1.0
        }
        jobs[jobID] = current
        if finalPhase.isTerminal {
            cancelPumpTask(jobID: jobID)
            broadcast(VikadoProgressEvent(jobID: jobID, phase: finalPhase, progress: current.progress), terminal: true)
        }
        return makeSummary(current)
    }

    public func downloadVerifiedOutput(
        jobID: String,
        accountID: String,
        trustedManifest: VikadoTrustedManifest? = nil
    ) async throws(VikadoError) -> (data: Data, receipt: VikadoLocalDownloadReceipt) {
        let existing = try ownedJob(jobID: jobID, accountID: accountID)
        try ensureDownloadNotCancelled(existing)
        if let cached = try reuseCommittedDownloadIfPresent(existing, jobID: jobID, trustedManifest: trustedManifest) {
            return cached
        }
        let endpoint = try await ensureCompatibleEndpoint()
        try await advanceToDownloadReady(jobID: jobID, accountID: accountID, endpoint: endpoint)
        let ready = try ownedJob(jobID: jobID, accountID: accountID)
        try ensureDownloadNotCancelled(ready)
        if let cached = try reuseCommittedDownloadIfPresent(ready, jobID: jobID, trustedManifest: trustedManifest) {
            return cached
        }
        let payload = try await transport.downloadOutput(
            endpoint: endpoint, auth: config.proxyAuth, jobID: jobID, maxDownloadBytes: config.maxDownloadBytes
        )
        let latest = try ownedJob(jobID: jobID, accountID: accountID)
        try ensureDownloadNotCancelled(latest)
        if let cached = try reuseCommittedDownloadIfPresent(latest, jobID: jobID, trustedManifest: trustedManifest) {
            return cached
        }
        guard latest.state.phase == .verifiedDownload || latest.state.phase == .completed else {
            throw .invalidTransition(from: latest.state.phase.rawValue, to: VikadoJobPhase.completed.rawValue)
        }
        guard payload.jobID == jobID else {
            throw .invalidDownloadedMedia(reason: "downloaded stream belongs to mismatched job '\(payload.jobID)'")
        }
        let receipt = try verifyDownloadPayload(jobID: jobID, payload: payload, trustedManifest: trustedManifest)
        let stagedURL = try writeContainedStagedMP4(jobID: jobID, data: payload.data)
        try commitDownload(jobID: jobID, receipt: receipt, stagedURL: stagedURL)
        return (payload.data, receipt)
    }

    private func ensureDownloadNotCancelled(_ job: ManagedJob) throws(VikadoError) {
        let allowed = job.state.phase == .completed || job.state.phase == .verifiedDownload
        if job.state.phase == .cancelled || (job.cancelRequested && !allowed) { throw .cancelled }
    }

    private func reuseCommittedDownloadIfPresent(
        _ job: ManagedJob, jobID: String, trustedManifest: VikadoTrustedManifest?
    ) throws(VikadoError) -> (data: Data, receipt: VikadoLocalDownloadReceipt)? {
        guard job.state.phase == .completed, let receipt = job.state.localDownloadReceipt else { return nil }
        guard let staged = job.stagedFileURL else {
            throw .downloadIntegrityMismatch(reason: "completed download receipt is missing staged artifact")
        }
        let data = try readContainedStagedFile(at: staged)
        return (data, try verifyCachedDownload(jobID: jobID, data: data, storedReceipt: receipt, trustedManifest: trustedManifest))
    }

    private func advanceToDownloadReady(
        jobID: String, accountID: String, endpoint: VikadoEndpointPolicy.ValidatedEndpoint
    ) async throws(VikadoError) {
        let current = try ownedJob(jobID: jobID, accountID: accountID)
        try ensureDownloadNotCancelled(current)
        if current.state.phase == .verifiedDownload || current.state.phase == .completed { return }
        guard current.state.phase == .observeSSE else {
            throw .invalidTransition(from: current.state.phase.rawValue, to: VikadoJobPhase.verifiedDownload.rawValue)
        }
        let remote = try await transport.jobStatus(endpoint: endpoint, auth: config.proxyAuth, jobID: jobID)
        let latest = try ownedJob(jobID: jobID, accountID: accountID)
        try ensureDownloadNotCancelled(latest)
        if latest.state.phase == .verifiedDownload || latest.state.phase == .completed { return }
        guard remote.jobID == jobID, Self.parseRemoteTerminalPhase(remote.phase) == .completed else {
            throw .invalidTransition(from: remote.phase, to: VikadoJobPhase.verifiedDownload.rawValue)
        }
        try jobs[jobID]?.state.advance(to: .verifiedDownload)
    }

    private func commitDownload(jobID: String, receipt: VikadoLocalDownloadReceipt, stagedURL: URL) throws(VikadoError) {
        guard var updated = jobs[jobID] else { throw .notFound(jobID: jobID) }
        if updated.state.phase != .verifiedDownload && updated.state.phase != .completed {
            try updated.state.advance(to: .verifiedDownload)
        }
        try updated.state.recordDownload(receipt)
        updated.stagedFileURL = stagedURL
        updated.cancelRequested = false
        updated.progress = 1.0
        jobs[jobID] = updated
        cancelPumpTask(jobID: jobID)
        broadcast(VikadoProgressEvent(jobID: jobID, phase: .completed, progress: 1.0), terminal: true)
    }
}

extension VikadoClientActor {
    func uploadAssetsPhase(
        jobID: String,
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        uploads: [(asset: VikadoUploadAsset, sha256: String)]
    ) async throws(VikadoError) {
        try jobs[jobID]?.state.advance(to: .uploadAssets)
        var confirmedBySHA: [String: VikadoUploadConfirmation] = [:]
        for item in uploads {
            guard jobs[jobID]?.cancelRequested != true else { throw .cancelled }
            let digestKey = item.sha256.lowercased()
            let confirmation: VikadoUploadConfirmation
            if let existing = confirmedBySHA[digestKey] {
                confirmation = existing
            } else {
                confirmation = try await transport.uploadAsset(
                    endpoint: endpoint, auth: config.proxyAuth, jobID: jobID, asset: item.asset, sha256Hex: item.sha256
                )
                let matchesStored = confirmation.stored == item.asset.expectedStoredName
                    || confirmation.stored.lowercased() == digestKey
                guard matchesStored else {
                    failJob(jobID: jobID, error: .uploadIntegrityMismatch(reason: "upload.stored mismatch"))
                    throw .uploadIntegrityMismatch(reason: "upload.stored '\(confirmation.stored)' did not match expected asset")
                }
                let expectedBytes = Int64(item.asset.data.count)
                if let remoteBytes = confirmation.byteCount, remoteBytes != expectedBytes {
                    failJob(jobID: jobID, error: .uploadIntegrityMismatch(reason: "uploaded byte count truncated"))
                    throw .uploadIntegrityMismatch(reason: "uploaded byte count \(remoteBytes) != \(expectedBytes)")
                }
                confirmedBySHA[digestKey] = confirmation
            }
            let record = VikadoArtifactIntegrity(
                jobID: jobID, assetID: item.asset.assetID, storedName: confirmation.stored,
                byteCount: Int64(item.asset.data.count), sha256Hex: item.sha256, mp4HeaderVerified: false
            )
            try jobs[jobID]?.state.recordUpload(record)
        }
    }

    func startRenderPhase(
        jobID: String,
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        project: VikadoProjectDocument
    ) async throws(VikadoError) -> VikadoJobSummary {
        guard jobs[jobID]?.cancelRequested != true else { throw .cancelled }
        try jobs[jobID]?.state.advance(to: .startRender)
        let response = try await transport.startRender(endpoint: endpoint, auth: config.proxyAuth, jobID: jobID, project: project)
        guard jobs[jobID]?.cancelRequested != true else { throw .cancelled }
        try jobs[jobID]?.state.advance(to: .observeSSE)
        jobs[jobID]?.progress = Self.sanitizeProgress(response.progress)
        await onPhaseHook?(.startRender, jobID)
        startEventPump(jobID: jobID, endpoint: endpoint)
        guard let current = jobs[jobID] else { throw .notFound(jobID: jobID) }
        return makeSummary(current)
    }
}

extension VikadoClientActor {
    func startEventPump(jobID: String, endpoint: VikadoEndpointPolicy.ValidatedEndpoint) {
        cancelPumpTask(jobID: jobID)
        let token = UUID()
        pumpTokens[jobID] = token
        pumpTasks[jobID] = Task {
            await self.runEventPump(jobID: jobID, token: token, endpoint: endpoint)
        }
    }

    private func runEventPump(jobID: String, token: UUID, endpoint: VikadoEndpointPolicy.ValidatedEndpoint) async {
        defer { clearPumpTask(jobID: jobID, token: token) }
        do {
            let stream = try await transport.jobEvents(endpoint: endpoint, auth: config.proxyAuth, jobID: jobID)
            var sawDone = false
            for try await event in stream {
                guard !Task.isCancelled, pumpTokens[jobID] == token else { return }
                guard event.jobID == jobID else { continue }
                applyRemoteEvent(jobID: jobID, event: event)
                if event.phase.isTerminal || event.phase == .verifiedDownload { sawDone = true; break }
            }
            if !sawDone, !Task.isCancelled, pumpTokens[jobID] == token {
                await reconcileAfterEventStreamDrop(jobID: jobID, token: token, endpoint: endpoint)
            }
        } catch {
            if !Task.isCancelled, pumpTokens[jobID] == token {
                await reconcileAfterEventStreamDrop(jobID: jobID, token: token, endpoint: endpoint)
            }
        }
    }

    func applyRemoteEvent(jobID: String, event: VikadoProgressEvent) {
        guard event.jobID == jobID, var managed = jobs[jobID], !managed.state.phase.isTerminal else { return }
        managed.progress = max(Self.sanitizeProgress(managed.progress), Self.sanitizeProgress(event.progress))
        if event.phase == .failed {
            try? managed.state.advance(to: .failed)
            managed.errorMessage = event.message
            jobs[jobID] = managed
            broadcast(
                VikadoProgressEvent(jobID: jobID, phase: .failed, progress: managed.progress, message: event.message, timestampMs: event.timestampMs),
                terminal: true
            )
            return
        }
        if event.phase == .cancelled {
            let resolved = managed.state.reconcileCancel(remoteTerminalPhase: .cancelled)
            jobs[jobID] = managed
            broadcast(
                VikadoProgressEvent(jobID: jobID, phase: resolved, progress: managed.progress, message: event.message, timestampMs: event.timestampMs),
                terminal: true
            )
            return
        }
        if event.phase == .verifiedDownload || event.phase == .completed {
            managed.cancelRequested = false
            managed.progress = 1.0
            try? managed.state.advance(to: .verifiedDownload)
            jobs[jobID] = managed
            broadcast(
                VikadoProgressEvent(jobID: jobID, phase: .verifiedDownload, progress: 1.0, message: event.message, timestampMs: event.timestampMs),
                terminal: false
            )
            return
        }
        jobs[jobID] = managed
        broadcast(
            VikadoProgressEvent(jobID: jobID, phase: event.phase, progress: managed.progress, message: event.message, timestampMs: event.timestampMs),
            terminal: false
        )
    }

    func reconcileAfterEventStreamDrop(jobID: String, token: UUID, endpoint: VikadoEndpointPolicy.ValidatedEndpoint) async {
        for attempt in 0 ..< recovery.maxAttempts {
            guard !Task.isCancelled, pumpTokens[jobID] == token, let current = jobs[jobID], !current.state.phase.isTerminal else { return }
            let outcome = await pollRemoteStatus(jobID: jobID, token: token, endpoint: endpoint, cancelRequested: current.cancelRequested)
            if outcome { return }
            if attempt + 1 < recovery.maxAttempts { try? await recovery.pollDelay(.milliseconds(250)) }
        }
        if !Task.isCancelled, pumpTokens[jobID] == token, let current = jobs[jobID], !current.state.phase.isTerminal {
            clearPumpTask(jobID: jobID, token: token)
            finishObservers(jobID: jobID)
        }
    }

    private func pollRemoteStatus(
        jobID: String,
        token: UUID,
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        cancelRequested: Bool
    ) async -> Bool {
        do throws(VikadoError) {
            let remote = try await transport.jobStatus(endpoint: endpoint, auth: config.proxyAuth, jobID: jobID)
            guard pumpTokens[jobID] == token, let latest = jobs[jobID], !latest.state.phase.isTerminal else { return true }
            guard remote.jobID == jobID else { return false }
            let mapped = mapRemotePhase(remote.phase)
            applyRemoteEvent(
                jobID: jobID,
                event: VikadoProgressEvent(jobID: jobID, phase: mapped, progress: remote.progress, message: remote.error)
            )
            return mapped.isTerminal || mapped == .verifiedDownload
        } catch {
            if case .notFound = error {
                guard pumpTokens[jobID] == token, let latest = jobs[jobID], !latest.state.phase.isTerminal else { return true }
                if latest.cancelRequested || cancelRequested {
                    applyRemoteEvent(jobID: jobID, event: VikadoProgressEvent(jobID: jobID, phase: .cancelled, progress: latest.progress, message: "deleted"))
                } else {
                    failJob(jobID: jobID, error: error)
                }
                return true
            }
            return false
        }
    }

    func performBoundedRemoteCancel(jobID: String, endpoint: VikadoEndpointPolicy.ValidatedEndpoint) async -> VikadoJobPhase? {
        let timeout = Duration.milliseconds(Int64((config.cancelTimeoutSeconds * 1000).rounded()))
        let transportRef = transport
        let authRef = config.proxyAuth
        let timerRef = cancelTimer
        return await withTaskCancellationShield {
            await withTaskGroup(of: VikadoJobPhase?.self) { group in
                group.addTask {
                    guard let response = try? await transportRef.cancelJob(endpoint: endpoint, auth: authRef, jobID: jobID),
                          response.jobID == jobID else {
                        return nil
                    }
                    return Self.parseRemoteTerminalPhase(response.phase)
                }
                group.addTask {
                    try? await timerRef(timeout)
                    return nil
                }
                let first = await group.next() ?? nil
                group.cancelAll()
                return first
            }
        }
    }
}

import BasaltCore
import Darwin
import Foundation

extension VikadoClientActor {
    func verifyDownloadPayload(
        jobID: String,
        payload: VikadoDownloadPayload,
        trustedManifest: VikadoTrustedManifest?
    ) throws(VikadoError) -> VikadoLocalDownloadReceipt {
        guard !payload.data.isEmpty else { throw .invalidDownloadedMedia(reason: "downloaded MP4 payload is empty") }
        let actualBytes = Int64(payload.data.count)
        guard actualBytes <= config.maxDownloadBytes else {
            throw .invalidDownloadedMedia(reason: "downloaded MP4 exceeds maxDownloadBytes")
        }
        guard VikadoMP4Inspector.hasValidMP4Structure(payload.data) else {
            throw .invalidDownloadedMedia(reason: "downloaded file failed MP4 ftyp/moov structure verification")
        }
        let actualSHA256 = CanonicalManifestDigest.sha256Hex(of: payload.data)
        let manifest = trustedManifest ?? payload.serverManifest
        let verification: VikadoManifestVerification
        if let manifest {
            let expectedHash = manifest.expectedSHA256.lowercased()
            guard actualBytes == manifest.expectedByteCount && actualSHA256 == expectedHash else {
                throw .manifestMismatch(reason: "downloaded MP4 did not match trusted manifest (\(actualBytes) vs \(manifest.expectedByteCount))")
            }
            verification = .verified(expectedSHA256: expectedHash, expectedByteCount: manifest.expectedByteCount)
        } else {
            verification = .notProvidedByServer
        }
        return VikadoLocalDownloadReceipt(
            jobID: jobID, byteCount: actualBytes, localSHA256: actualSHA256,
            mp4HeaderVerified: true, manifestVerification: verification
        )
    }

    func verifyCachedDownload(
        jobID: String,
        data: Data,
        storedReceipt: VikadoLocalDownloadReceipt,
        trustedManifest: VikadoTrustedManifest?
    ) throws(VikadoError) -> VikadoLocalDownloadReceipt {
        guard storedReceipt.jobID == jobID, storedReceipt.mp4HeaderVerified else {
            throw .downloadIntegrityMismatch(reason: "cached download receipt identity mismatch")
        }
        let actualBytes = Int64(data.count)
        guard actualBytes > 0, actualBytes <= config.maxDownloadBytes else {
            throw .invalidDownloadedMedia(reason: "cached MP4 size out of bounds")
        }
        guard VikadoMP4Inspector.hasValidMP4Structure(data) else {
            throw .invalidDownloadedMedia(reason: "cached MP4 failed ftyp/moov structure verification")
        }
        let actualSHA = CanonicalManifestDigest.sha256Hex(of: data)
        guard actualBytes == storedReceipt.byteCount, actualSHA == storedReceipt.localSHA256.lowercased() else {
            throw .downloadIntegrityMismatch(reason: "cached MP4 bytes no longer match stored receipt")
        }
        if case .verified(let expSHA, let expBytes) = storedReceipt.manifestVerification,
           actualSHA != expSHA.lowercased() || actualBytes != expBytes {
            throw .manifestMismatch(reason: "cached MP4 no longer matches stored verified manifest")
        }
        guard let trustedManifest else { return storedReceipt }
        let expSHA = trustedManifest.expectedSHA256.lowercased()
        guard actualBytes == trustedManifest.expectedByteCount, actualSHA == expSHA else {
            throw .manifestMismatch(reason: "cached MP4 does not match requested trusted manifest")
        }
        return VikadoLocalDownloadReceipt(
            jobID: jobID, byteCount: actualBytes, localSHA256: actualSHA,
            mp4HeaderVerified: true, manifestVerification: .verified(expectedSHA256: expSHA, expectedByteCount: trustedManifest.expectedByteCount)
        )
    }

    func writeContainedStagedMP4(jobID: String, data: Data) throws(VikadoError) -> URL {
        guard !jobID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequest(reason: "invalid Vikado job ID for staging")
        }
        let filename = "\(CanonicalManifestDigest.sha256Hex(of: Data(jobID.utf8))).mp4"
        do {
            try FileManager.default.createDirectory(at: stagingRoot, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        } catch {
            throw .providerFailed(status: 500, reason: "unable to prepare staging directory")
        }
        let dirFD = Darwin.open(stagingRoot.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard dirFD >= 0 else { throw .invalidDownloadedMedia(reason: "staging root must be a real non-symlink directory") }
        defer { _ = Darwin.close(dirFD) }
        let tempName = ".tmp-\(UUID().uuidString).mp4"
        let fd = Darwin.openat(dirFD, tempName, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0o600)
        guard fd >= 0 else { throw .providerFailed(status: 500, reason: "cannot open staged MP4 file") }
        let descriptor = PosixFileDescriptor(rawValue: fd)
        do throws(BasaltError) {
            let st = try descriptor.stat()
            guard (st.st_mode & S_IFMT) == S_IFREG else { throw .invalidRequestStructure(details: "staged file is not regular") }
            try descriptor.writeAll(data, path: tempName)
            guard Darwin.fsync(descriptor.rawValue) == 0 else { throw .invalidRequestStructure(details: "fsync failed") }
            descriptor.close()
        } catch {
            descriptor.close()
            _ = Darwin.unlinkat(dirFD, tempName, 0)
            throw .providerFailed(status: 500, reason: "failed writing staged MP4")
        }
        guard Darwin.renameat(dirFD, tempName, dirFD, filename) == 0 else {
            _ = Darwin.unlinkat(dirFD, tempName, 0)
            throw .providerFailed(status: 500, reason: "failed finalizing staged MP4")
        }
        return stagingRoot.appending(component: filename).standardizedFileURL
    }

    func readContainedStagedFile(at url: URL) throws(VikadoError) -> Data {
        let canonicalRoot = stagingRoot.resolvingSymlinksInPath().standardizedFileURL.path
        let canonicalFile = url.resolvingSymlinksInPath().standardizedFileURL.path
        guard canonicalFile.hasPrefix(canonicalRoot + "/") else {
            throw .invalidDownloadedMedia(reason: "staged artifact escaped root")
        }
        do throws(BasaltError) {
            return try PosixIO.readRegularFile(path: url.path, maxBytes: Int(min(config.maxDownloadBytes, Int64(Int.max))), allowSymlinks: false)
        } catch {
            throw .invalidDownloadedMedia(reason: "unable to read staged MP4 without following symlinks")
        }
    }
}

extension VikadoClientActor {
    func registerNewJob(rawJobID: String, owner: VikadoJobOwner) throws(VikadoError) -> String {
        let trimmedID = rawJobID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedID.isEmpty, trimmedID == rawJobID else {
            throw .providerFailed(status: 502, reason: "Vikado createJob returned an empty or malformed job identifier")
        }
        guard jobs[trimmedID] == nil, observers[trimmedID] == nil else {
            throw .invalidTransition(from: "existing", to: "createProject")
        }
        jobs[trimmedID] = ManagedJob(
            state: VikadoJobStateMachine(jobID: trimmedID, owner: owner),
            progress: 0.0,
            stagedFileURL: nil,
            remoteCancelSent: false,
            cancelRequested: false,
            errorCode: nil,
            errorMessage: nil
        )
        return trimmedID
    }

    func ownedJob(jobID: String, accountID: String, serverSessionID: String? = nil) throws(VikadoError) -> ManagedJob {
        guard !revokedPrincipals.contains(accountID) else { throw .forbidden(reason: "account_revoked") }
        guard let managed = jobs[jobID] else { throw .notFound(jobID: jobID) }
        guard managed.state.owner.accountID == accountID else { throw .forbidden(reason: "account does not own Vikado job") }
        if let serverSessionID, !managed.state.phase.isTerminal, managed.state.owner.sessionID != serverSessionID {
            throw .forbidden(reason: "session does not own live Vikado job")
        }
        return managed
    }

    func failJob(jobID: String, error: VikadoError) {
        guard var managed = jobs[jobID] else { return }
        try? managed.state.advance(to: .failed)
        managed.errorCode = error.errorCode
        managed.errorMessage = error.localizedDescription
        jobs[jobID] = managed
        cancelPumpTask(jobID: jobID)
        broadcast(VikadoProgressEvent(jobID: jobID, phase: .failed, progress: managed.progress, message: error.errorCode), terminal: true)
    }

    func cancelPumpTask(jobID: String) {
        pumpTokens.removeValue(forKey: jobID)
        pumpTasks.removeValue(forKey: jobID)?.cancel()
    }

    func clearPumpTask(jobID: String, token: UUID) {
        guard pumpTokens[jobID] == token else { return }
        pumpTokens.removeValue(forKey: jobID)
        pumpTasks.removeValue(forKey: jobID)
    }

    func finishObservers(jobID: String) {
        guard let listeners = observers.removeValue(forKey: jobID) else { return }
        observerPrincipals.removeValue(forKey: jobID)
        for continuation in listeners.values { continuation.finish() }
    }

    func removeObserver(jobID: String, observerID: UUID) {
        observers[jobID]?.removeValue(forKey: observerID)
        observerPrincipals[jobID]?.removeValue(forKey: observerID)
        if observers[jobID]?.isEmpty == true { observers.removeValue(forKey: jobID) }
        if observerPrincipals[jobID]?.isEmpty == true { observerPrincipals.removeValue(forKey: jobID) }
    }

    func broadcast(_ event: VikadoProgressEvent, terminal: Bool) {
        guard let listeners = observers[event.jobID] else { return }
        for continuation in listeners.values {
            continuation.yield(event)
            if terminal { continuation.finish() }
        }
        if terminal {
            observers.removeValue(forKey: event.jobID)
            observerPrincipals.removeValue(forKey: event.jobID)
        }
    }

    func makeSummary(_ managed: ManagedJob) -> VikadoJobSummary {
        VikadoJobSummary(
            jobID: managed.state.jobID, owner: managed.state.owner, phase: managed.state.phase, progress: managed.progress,
            artifacts: VikadoJobArtifacts(uploadedArtifacts: managed.state.uploadedArtifacts, localDownloadReceipt: managed.state.localDownloadReceipt),
            diagnostics: VikadoJobDiagnostics(
                remoteCancelSent: managed.remoteCancelSent, activeObserverCount: observers[managed.state.jobID]?.count ?? 0,
                errorCode: managed.errorCode, errorMessage: managed.errorMessage
            )
        )
    }

    func mapRemotePhase(_ raw: String) -> VikadoJobPhase {
        switch raw.lowercased() {
        case "completed", "done", "ready": .verifiedDownload
        case "cancelled", "canceled", "deleted": .cancelled
        case "failed", "error": .failed
        default: .observeSSE
        }
    }

    static func parseRemoteTerminalPhase(_ raw: String) -> VikadoJobPhase? {
        switch raw.lowercased() {
        case "completed", "done": .completed
        case "failed", "error": .failed
        case "cancelled", "canceled", "deleted": .cancelled
        default: nil
        }
    }

    static func sanitizeProgress(_ raw: Double) -> Double {
        raw.isFinite ? min(max(raw, 0.0), 1.0) : 0.0
    }
}

extension VikadoClientActor {
    func probeStatus(endpoint: VikadoEndpointPolicy.ValidatedEndpoint) async -> VikadoStatusSnapshot {
        do throws(VikadoError) {
            let healthy = try await transport.healthz(endpoint: endpoint, auth: config.proxyAuth)
            guard healthy else {
                return VikadoStatusSnapshot(
                    configured: true, reachable: false, compatible: false,
                    redactedHost: endpoint.redactedHost, details: VikadoVersionDetails(incompatibleReason: "unhealthy")
                )
            }
            let info = try await transport.version(endpoint: endpoint, auth: config.proxyAuth)
            do throws(VikadoError) {
                try config.compatibility.validate(serverVersion: info.packageVersion, projectSchemaVersion: info.projectSchemaVersion)
                return VikadoStatusSnapshot(
                    configured: true, reachable: true, compatible: true, redactedHost: endpoint.redactedHost,
                    details: VikadoVersionDetails(serverVersion: info.packageVersion, projectSchemaVersion: info.projectSchemaVersion)
                )
            } catch {
                return VikadoStatusSnapshot(
                    configured: true, reachable: true, compatible: false, redactedHost: endpoint.redactedHost,
                    details: VikadoVersionDetails(
                        serverVersion: info.packageVersion, projectSchemaVersion: info.projectSchemaVersion, incompatibleReason: error.errorCode
                    )
                )
            }
        } catch {
            return VikadoStatusSnapshot(
                configured: true, reachable: false, compatible: false,
                redactedHost: endpoint.redactedHost, details: VikadoVersionDetails(incompatibleReason: error.errorCode)
            )
        }
    }

    func ensureCompatibleEndpoint() async throws(VikadoError) -> VikadoEndpointPolicy.ValidatedEndpoint {
        let endpoint = try VikadoEndpointPolicy.validate(baseURL: config.baseURL, proxyAuth: config.proxyAuth)
        let healthy = try await transport.healthz(endpoint: endpoint, auth: config.proxyAuth)
        guard healthy else { throw .providerUnavailable(reason: "Vikado /api/v1/healthz did not return ok") }
        let info = try await transport.version(endpoint: endpoint, auth: config.proxyAuth)
        try config.compatibility.validate(serverVersion: info.packageVersion, projectSchemaVersion: info.projectSchemaVersion)
        return endpoint
    }

    func prepareUploads(_ assets: [VikadoUploadAsset]) throws(VikadoError) -> [(asset: VikadoUploadAsset, sha256: String)] {
        var prepared: [(VikadoUploadAsset, String)] = []
        var seenIDs: Set<String> = []
        for asset in assets {
            let trimmedID = asset.assetID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedID.isEmpty else {
                throw .invalidRequest(reason: "upload asset ID must be non-empty")
            }
            guard seenIDs.insert(trimmedID).inserted else {
                throw .invalidRequest(reason: "duplicate upload asset ID '\(trimmedID)'")
            }
            let byteCount = Int64(asset.data.count)
            guard byteCount > 0 else { throw .uploadIntegrityMismatch(reason: "asset '\(trimmedID)' is empty") }
            guard byteCount <= config.maxUploadBytes else {
                throw .uploadTooLarge(byteCount: byteCount, maxBytes: config.maxUploadBytes)
            }
            let digest = CanonicalManifestDigest.sha256Hex(of: asset.data)
            if let expected = asset.expectedSHA256, expected.lowercased() != digest {
                throw .uploadIntegrityMismatch(reason: "asset '\(trimmedID)' SHA-256 mismatch before upload")
            }
            prepared.append((asset, digest))
        }
        return prepared
    }

    func verifyProjectMatchesUploads(
        project: VikadoProjectDocument,
        uploads: [(asset: VikadoUploadAsset, sha256: String)]
    ) throws(VikadoError) {
        var byID: [String: (asset: VikadoUploadAsset, sha256: String)] = [:]
        for item in uploads {
            let id = item.asset.assetID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !id.isEmpty, byID[id] == nil else {
                throw .invalidRequest(reason: "blank or duplicate upload asset ID '\(id)'")
            }
            byID[id] = item
        }
        var projectByID: [String: VikadoAssetRef] = [:]
        var projectBySHA: [String: VikadoAssetRef] = [:]
        for ref in project.assets {
            let refID = ref.id.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !refID.isEmpty, projectByID[refID] == nil else {
                throw .invalidRequest(reason: "blank or duplicate project asset ID '\(refID)'")
            }
            projectByID[refID] = ref
            projectBySHA[ref.sha256Hex.lowercased()] = ref
            guard let item = byID[refID] else {
                throw .uploadIntegrityMismatch(reason: "missing upload bytes for project asset '\(refID)'")
            }
            guard Int64(item.asset.data.count) == ref.byteCount,
                  item.sha256.lowercased() == ref.sha256Hex.lowercased() else {
                throw .uploadIntegrityMismatch(reason: "upload bytes do not match project asset '\(refID)'")
            }
        }
        for (id, item) in byID where projectByID[id] == nil {
            guard let canonical = projectBySHA[item.sha256.lowercased()],
                  Int64(item.asset.data.count) == canonical.byteCount else {
                throw .uploadIntegrityMismatch(reason: "extraneous upload '\(id)' does not match any project asset")
            }
        }
    }
}

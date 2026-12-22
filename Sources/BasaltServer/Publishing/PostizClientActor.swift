import BasaltCore
import Foundation

public actor PostizClientActor {
    public let configuration: PostizConfiguration
    private let transport: any PostizHTTPTransport
    private let secretProvider: any PostizSecretProvider
    let ledgerStore: any PostizLedgerPersistence
    private let mediaStore: any PostizAuthorizedMediaStore
    let clock: @Sendable () -> Int64
    private var loaded = false
    var reservationsByID: [String: PostizReservationRecord] = [:]
    var reservationIDByScopeKey: [String: String] = [:]
    private var inFlightScopeKeys: Set<String> = []

    public init(
        configuration: PostizConfiguration,
        transport: any PostizHTTPTransport = URLSessionPostizTransport(),
        secretProvider: any PostizSecretProvider = PostizKeychainSecretProvider(),
        ledgerStore: (any PostizLedgerPersistence)? = nil,
        mediaStore: (any PostizAuthorizedMediaStore)? = nil,
        clock: @escaping @Sendable () -> Int64 = { Int64(Date().timeIntervalSince1970 * 1000) }
    ) {
        self.configuration = configuration
        self.transport = transport
        self.secretProvider = secretProvider
        self.ledgerStore = ledgerStore ?? FilePostizLedgerStore(url: configuration.ledgerURL)
        self.mediaStore = mediaStore ?? InMemoryPostizAuthorizedMediaStore()
        self.clock = clock
    }

    public func status() async -> PostizStatusResponse {
        let host = PostizEndpointPolicy.redactedHostDisplay(configuration.pinnedBaseURL)
        guard let apiKey = secretProvider.readAPIKey() else {
            return PostizStatusResponse(
                configured: false,
                reachable: false,
                compatible: false,
                redactedHost: host,
                defaultMode: configuration.defaultMode.wireType,
                allowImmediateMCPPublish: configuration.allowImmediateMCPPublish
            )
        }
        do {
            let response = try await transport.send(
                PostizHTTPRequest(method: "GET", path: "/integrations"),
                pinnedBaseURL: configuration.pinnedBaseURL,
                apiKey: apiKey
            )
            let compatible = response.statusCode == 200 && (try? JSONDecoder().decode([PostizIntegration].self, from: response.body)) != nil
            return PostizStatusResponse(
                configured: true,
                reachable: response.statusCode == 200,
                compatible: compatible,
                redactedHost: host,
                defaultMode: configuration.defaultMode.wireType,
                allowImmediateMCPPublish: configuration.allowImmediateMCPPublish
            )
        } catch {
            return PostizStatusResponse(
                configured: true,
                reachable: false,
                compatible: false,
                redactedHost: host,
                defaultMode: configuration.defaultMode.wireType,
                allowImmediateMCPPublish: configuration.allowImmediateMCPPublish
            )
        }
    }

    public func listIntegrations() async throws(PostizError) -> [PostizIntegration] {
        let apiKey = try requireAPIKey()
        let response = try await sendSimple(PostizHTTPRequest(method: "GET", path: "/integrations"), apiKey: apiKey)
        try checkHTTPStatus(response)
        return try decodeJSON([PostizIntegration].self, from: response.body, code: "invalid_integrations_payload")
    }

    public func uploadAuthorizedArtifact(
        _ request: PostizMediaArtifactUploadRequest,
        principalID: String
    ) async throws(PostizError) -> PostizUploadedMedia {
        let normalizedID = try PostizPayloadBuilder.validateArtifactID(request.artifactID)
        let expectedMime = PostizPayloadBuilder.normalizeMimeType(request.expectedContentType)
        guard PostizPayloadBuilder.allowedMediaMimeTypes.contains(expectedMime) else {
            throw .unsupportedMediaType(expectedMime)
        }
        let artifact = try await mediaStore.resolveArtifact(artifactID: normalizedID, principalID: principalID)
        let storedMime = PostizPayloadBuilder.normalizeMimeType(artifact.contentType)
        guard PostizPayloadBuilder.allowedMediaMimeTypes.contains(storedMime) else {
            throw .unsupportedMediaType(storedMime)
        }
        guard storedMime == expectedMime else { throw .mediaContentTypeMismatch }
        return try await uploadMedia(PostizMediaUploadInput(
            data: artifact.data,
            filename: artifact.filename,
            mimeType: storedMime,
            alt: request.alt
        ))
    }

    public func uploadMedia(_ input: PostizMediaUploadInput) async throws(PostizError) -> PostizUploadedMedia {
        try PostizPayloadBuilder.validateMediaPreUpload(
            byteCount: input.data.count,
            mimeType: input.mimeType,
            filename: input.filename,
            maxBytes: configuration.maxUploadBytes
        )
        let apiKey = try requireAPIKey()
        let boundary = "BasaltPostizBoundary-\(UUID().uuidString)"
        let request = PostizHTTPRequest(
            method: "POST",
            path: "/upload",
            headers: ["Content-Type": "multipart/form-data; boundary=\(boundary)"],
            body: Self.buildMultipartUpload(input, boundary: boundary)
        )
        let response = try await sendSimple(request, apiKey: apiKey)
        try checkHTTPStatus(response)
        let wire = try decodeJSON(WireMediaResponse.self, from: response.body, code: "invalid_upload_response")
        var status = wire.status ?? "ready"
        if input.verifyReadiness && !PostizPayloadBuilder.isMediaReady(status) {
            status = try await verifyMediaReadiness(mediaID: wire.id, maxPolls: input.maxReadinessPolls, apiKey: apiKey)
        }
        var uploaded = PostizUploadedMedia(
            id: wire.id,
            path: wire.path,
            byteCount: input.data.count,
            sha256: CanonicalManifestDigest.sha256Hex(of: input.data),
            status: status,
            mimeType: input.mimeType
        )
        uploaded.name = wire.name ?? input.filename
        return uploaded
    }

    public func publish(_ request: PostizPublishRequest) async throws(PostizError) -> PostizPublishResult {
        var effectiveRequest = request
        let effectiveMinCadence = max(configuration.minCadenceMinutes, request.options.minCadenceMinutes ?? 0)
        effectiveRequest.options.minCadenceMinutes = effectiveMinCadence > 0 ? effectiveMinCadence : nil
        if effectiveRequest.options.dryRun {
            let preview = try PostizPayloadBuilder.buildDryRunPreview(
                request: effectiveRequest,
                pinnedBaseURL: configuration.pinnedBaseURL
            )
            return PostizPublishResult(dryRun: true, replayed: false, reservation: nil, preview: preview)
        }
        let prepared = try PostizPayloadBuilder.prepare(effectiveRequest, pinnedBaseURL: configuration.pinnedBaseURL)
        try PostizPayloadBuilder.verifyAuthorization(
            mode: effectiveRequest.mode,
            integrationIDs: prepared.integrationIDs,
            canonicalPayloadSHA256: prepared.canonicalPayloadSHA256,
            proof: effectiveRequest.authorization
        )
        try ensureLoaded()
        let scope = PostizReservationScope(
            pinnedBaseURL: configuration.pinnedBaseURL.absoluteString,
            principalID: effectiveRequest.accountID,
            serverSessionID: effectiveRequest.serverSessionID,
            canonicalPayloadSHA256: prepared.canonicalPayloadSHA256,
            idempotencyKey: prepared.idempotencyKey,
            contentFingerprint: prepared.contentFingerprint
        )
        if let replay = try checkExistingReservation(scope: scope) { return replay }
        let apiKey = try requireAPIKey()
        let claim = try reserveBeforeSend(
            scope: scope,
            mode: effectiveRequest.mode,
            integrationIDs: prepared.integrationIDs,
            minCadenceMinutes: effectiveMinCadence
        )
        switch claim {
        case .replayed(let result):
            return result
        case .reserved(let reservation):
            inFlightScopeKeys.insert(scope.scopeKey)
            defer { inFlightScopeKeys.remove(scope.scopeKey) }
            return try await executePublishSend(reservation: reservation, request: effectiveRequest, prepared: prepared, apiKey: apiKey)
        }
    }
}

extension PostizClientActor {
    public func reconcile(
        reservationID: String,
        principalID: String,
        serverSessionID: String = "default"
    ) async throws(PostizError) -> PostizReservationRecord {
        try ensureLoaded()
        guard let existing = reservationsByID[reservationID],
              existing.principalID == principalID,
              PostizReservationScope.matchesPinnedBaseURL(existing.pinnedBaseURL, configured: configuration.pinnedBaseURL) else {
            throw .reservationNotFound(reservationID: reservationID)
        }
        let expectedUpdatedAt = existing.updatedAtMs
        _ = try Self.nextUpdatedAtMs(after: expectedUpdatedAt, now: clock())
        let window = PostizPayloadBuilder.reconcileWindow(for: currentRecord(existing), nowMs: clock())
        let remotePosts = try await listPosts(startDate: window.startDate, endDate: window.endDate)
        guard let current = reservationsByID[reservationID],
              current.principalID == principalID,
              PostizReservationScope.matchesPinnedBaseURL(current.pinnedBaseURL, configured: configuration.pinnedBaseURL),
              current.updatedAtMs == expectedUpdatedAt else {
            throw .duplicateInFlight(reservationID: reservationID)
        }
        let updatedReceipts = Self.reconciledReceipts(for: current, remotePosts: remotePosts)
        guard updatedReceipts != current.receipts else {
            return current
        }
        let nextUpdatedAt = try Self.nextUpdatedAtMs(after: expectedUpdatedAt, now: clock())
        let updated = current.updating(receipts: updatedReceipts, updatedAtMs: nextUpdatedAt)
        try await persistShielded(updated, expectedUpdatedAtMs: expectedUpdatedAt)
        return updated
    }

    public func listPosts(startDate: String?, endDate: String?) async throws(PostizError) -> [PostizRemotePostSummary] {
        let apiKey = try requireAPIKey()
        let window = try PostizPayloadBuilder.resolveListPostsWindow(
            startDate: startDate,
            endDate: endDate,
            nowMs: clock()
        )
        let query = [
            URLQueryItem(name: "startDate", value: window.startDate),
            URLQueryItem(name: "endDate", value: window.endDate),
        ]
        let response = try await sendSimple(PostizHTTPRequest(method: "GET", path: "/posts", queryItems: query), apiKey: apiKey)
        try checkHTTPStatus(response)
        return try PostizPayloadBuilder.parseRemotePosts(response.body)
    }

    public func deletePost(id: String) async throws(PostizError) {
        let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("/"), !trimmed.contains("..") else {
            throw .invalidRequest(reason: "invalid post id")
        }
        let apiKey = try requireAPIKey()
        let response = try await sendSimple(PostizHTTPRequest(method: "DELETE", path: "/posts/\(trimmed)"), apiKey: apiKey)
        try checkHTTPStatus(response)
    }

    public func analytics(integrationID: String, days: Int = 7) async throws(PostizError) -> [PostizAnalyticsEntry] {
        let trimmed = integrationID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("/"), !trimmed.contains("..") else {
            throw .invalidRequest(reason: "invalid integration id")
        }
        let boundedDays = min(max(1, days), 90)
        let apiKey = try requireAPIKey()
        let request = PostizHTTPRequest(
            method: "GET",
            path: "/analytics/\(trimmed)",
            queryItems: [URLQueryItem(name: "date", value: String(boundedDays))]
        )
        let response = try await sendSimple(request, apiKey: apiKey)
        try checkHTTPStatus(response)
        return try decodeJSON([PostizAnalyticsEntry].self, from: response.body, code: "invalid_analytics_payload")
    }

    public func reservation(id: String) throws(PostizError) -> PostizReservationRecord? {
        try ensureLoaded()
        guard let record = reservationsByID[id],
              PostizReservationScope.matchesPinnedBaseURL(record.pinnedBaseURL, configured: configuration.pinnedBaseURL) else {
            return nil
        }
        return record
    }
}

extension PostizClientActor {
    private func ensureLoaded() throws(PostizError) {
        guard !loaded else { return }
        let entries = try ledgerStore.loadAll()
        for entry in entries {
            reservationsByID[entry.reservationID] = entry
            reservationIDByScopeKey[entry.scopeKey] = entry.reservationID
        }
        loaded = true
    }

    private func requireAPIKey() throws(PostizError) -> String {
        guard let key = secretProvider.readAPIKey(), !key.isEmpty else { throw .notConfigured }
        return key
    }

    private func checkExistingReservation(scope: PostizReservationScope) throws(PostizError) -> PostizPublishResult? {
        if inFlightScopeKeys.contains(scope.scopeKey) {
            let existingID = reservationIDByScopeKey[scope.scopeKey] ?? "in_flight"
            throw .duplicateInFlight(reservationID: existingID)
        }
        guard let existingID = reservationIDByScopeKey[scope.scopeKey],
              let existing = reservationsByID[existingID] else { return nil }
        return try resolveExistingReservation(existing, scope: scope)
    }

    private func resolveExistingReservation(
        _ existing: PostizReservationRecord,
        scope: PostizReservationScope
    ) throws(PostizError) -> PostizPublishResult {
        guard existing.canonicalPayloadSHA256 == scope.canonicalPayloadSHA256 else {
            throw .duplicatePayloadMismatch(reservationID: existing.reservationID)
        }
        if existing.blocksAutomaticReplay {
            throw .unresolvedRequiresReconcile(reservationID: existing.reservationID)
        }
        if existing.allSent {
            return PostizPublishResult(dryRun: false, replayed: true, reservation: existing, preview: nil)
        }
        if existing.allFailed {
            throw PostizPayloadBuilder.terminalFailureError(
                for: existing,
                maxRetryAfterSeconds: configuration.maxRetryAfterSeconds
            )
        }
        throw .unresolvedRequiresReconcile(reservationID: existing.reservationID)
    }

    private enum ClaimOutcome {
        case reserved(PostizReservationRecord)
        case replayed(PostizPublishResult)
    }

    private func reserveBeforeSend(
        scope: PostizReservationScope,
        mode: PostizPublishMode,
        integrationIDs: [String],
        minCadenceMinutes: Int
    ) throws(PostizError) -> ClaimOutcome {
        let now = clock()
        _ = try Self.nextUpdatedAtMs(after: now, now: now)
        let reservation = PostizReservationRecord(
            reservationID: "res-\(UUID().uuidString.lowercased())",
            scope: scope,
            mode: mode,
            receipts: integrationIDs.map { PostizIntegrationReceipt(integrationID: $0, status: .reserved) },
            createdAtMs: now,
            updatedAtMs: now
        )
        if let claimed = try ledgerStore.atomicClaim(reservation, minCadenceMinutes: minCadenceMinutes) {
            reservationsByID[claimed.reservationID] = claimed
            reservationIDByScopeKey[claimed.scopeKey] = claimed.reservationID
            return .replayed(try resolveExistingReservation(claimed, scope: scope))
        }
        reservationsByID[reservation.reservationID] = reservation
        reservationIDByScopeKey[scope.scopeKey] = reservation.reservationID
        return .reserved(reservation)
    }
}

extension PostizClientActor {
    private func executePublishSend(
        reservation: PostizReservationRecord,
        request: PostizPublishRequest,
        prepared: PostizPreparedPublish,
        apiKey: String
    ) async throws(PostizError) -> PostizPublishResult {
        let wireBody = try PostizPayloadBuilder.buildCreatePostBody(
            request: request,
            prepared: prepared,
            nowMs: clock()
        )
        let httpRequest = PostizHTTPRequest(
            method: "POST",
            path: "/posts",
            headers: ["Content-Type": "application/json", "Idempotency-Key": prepared.idempotencyKey],
            body: wireBody
        )
        do {
            let response = try await transport.send(httpRequest, pinnedBaseURL: configuration.pinnedBaseURL, apiKey: apiKey)
            return try await finalizePublishResponse(response, reservation: reservation)
        } catch let postizError as PostizError {
            throw postizError
        } catch {
            await markReservationUnresolved(reservation)
            throw .transportUncertain(reservationID: reservation.reservationID)
        }
    }

    private func finalizePublishResponse(
        _ response: PostizHTTPResponse,
        reservation: PostizReservationRecord
    ) async throws(PostizError) -> PostizPublishResult {
        if (200 ... 299).contains(response.statusCode) {
            let postReceipts = PostizPayloadBuilder.mergeReceipts(requested: reservation.receipts, body: response.body)
            return try await persistMergedPublishReceipts(postReceipts, initial: reservation)
        }
        if response.statusCode == 429 {
            let retry = parseRetryAfter(response)
            await recordFailedStatus(reservation, code: "rate_limited")
            throw .rateLimited(retryAfterSeconds: retry)
        }
        if (400 ... 499).contains(response.statusCode) {
            let code = "http_\(response.statusCode)"
            await recordFailedStatus(reservation, code: code)
            throw .upstreamRejected(status: response.statusCode, redactedCode: code)
        }
        await markReservationUnresolved(reservation)
        throw .transportUncertain(reservationID: reservation.reservationID)
    }

    private func recordFailedStatus(_ reservation: PostizReservationRecord, code: String) async {
        guard let nextUpdatedAt = try? Self.nextUpdatedAtMs(after: reservation.updatedAtMs, now: clock()) else { return }
        let failed = reservation.updating(
            receipts: reservation.receipts.map { PostizIntegrationReceipt(integrationID: $0.integrationID, status: .failed(redactedCode: code)) },
            updatedAtMs: nextUpdatedAt
        )
        try? await persistShielded(failed, expectedUpdatedAtMs: reservation.updatedAtMs)
    }

    func markReservationUnresolved(_ reservation: PostizReservationRecord) async {
        guard let nextUpdatedAt = try? Self.nextUpdatedAtMs(after: reservation.updatedAtMs, now: clock()) else { return }
        let preserved = reservation.receipts.map { item in
            switch item.status {
            case .sent, .failed: return item
            default: return PostizIntegrationReceipt(integrationID: item.integrationID, status: .unresolved)
            }
        }
        let unresolved = reservation.updating(receipts: preserved, updatedAtMs: nextUpdatedAt)
        let store = ledgerStore
        let outcome: Result<PostizReservationRecord?, PostizError> = withTaskCancellationShield {
            do throws(PostizError) {
                return .success(try store.appendIfUnchanged(unresolved, expectedUpdatedAtMs: reservation.updatedAtMs))
            } catch {
                return .failure(error)
            }
        }
        switch outcome {
        case .success(let conflict?):
            reservationsByID[conflict.reservationID] = conflict
            reservationIDByScopeKey[conflict.scopeKey] = conflict.reservationID
        case .success(nil):
            reservationsByID[unresolved.reservationID] = unresolved
            reservationIDByScopeKey[unresolved.scopeKey] = unresolved.reservationID
        case .failure:
            break
        }
    }

    private func persistShielded(_ record: PostizReservationRecord, expectedUpdatedAtMs: Int64) async throws(PostizError) {
        let store = ledgerStore
        let outcome: Result<PostizReservationRecord?, PostizError> = withTaskCancellationShield {
            do throws(PostizError) {
                return .success(try store.appendIfUnchanged(record, expectedUpdatedAtMs: expectedUpdatedAtMs))
            } catch {
                return .failure(error)
            }
        }
        switch outcome {
        case .failure(let error):
            throw error
        case .success(let newer?):
            reservationsByID[newer.reservationID] = newer
            reservationIDByScopeKey[newer.scopeKey] = newer.reservationID
            throw .duplicateInFlight(reservationID: newer.reservationID)
        case .success(nil):
            reservationsByID[record.reservationID] = record
            reservationIDByScopeKey[record.scopeKey] = record.reservationID
        }
    }

    private func currentRecord(_ fallback: PostizReservationRecord) -> PostizReservationRecord {
        reservationsByID[fallback.reservationID] ?? fallback
    }
}

extension PostizClientActor {
    private struct WireMediaResponse: Decodable {
        let id: String
        let path: String
        let name: String?
        let status: String?
    }

    private struct WireMediaStatus: Decodable {
        let status: String
    }

    private func sendSimple(_ request: PostizHTTPRequest, apiKey: String) async throws(PostizError) -> PostizHTTPResponse {
        do {
            return try await transport.send(request, pinnedBaseURL: configuration.pinnedBaseURL, apiKey: apiKey)
        } catch let postizError as PostizError {
            throw postizError
        } catch {
            throw .upstreamRejected(status: 502, redactedCode: "upstream_transport_failed")
        }
    }

    private func checkHTTPStatus(_ response: PostizHTTPResponse) throws(PostizError) {
        guard !(200 ... 299).contains(response.statusCode) else { return }
        if response.statusCode == 429 {
            throw .rateLimited(retryAfterSeconds: parseRetryAfter(response))
        }
        throw .upstreamRejected(status: response.statusCode, redactedCode: "http_\(response.statusCode)")
    }

    private func parseRetryAfter(_ response: PostizHTTPResponse) -> Int {
        guard let raw = response.headerValue(named: "Retry-After"),
              let parsed = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
              parsed > 0 else {
            return min(60, configuration.maxRetryAfterSeconds)
        }
        return min(parsed, configuration.maxRetryAfterSeconds)
    }

    private func verifyMediaReadiness(mediaID: String, maxPolls: Int, apiKey: String) async throws(PostizError) -> String {
        var lastStatus = "processing"
        for _ in 0 ..< maxPolls {
            let response = try await sendSimple(PostizHTTPRequest(method: "GET", path: "/media/\(mediaID)/status"), apiKey: apiKey)
            try checkHTTPStatus(response)
            let decoded = try decodeJSON(WireMediaStatus.self, from: response.body, code: "invalid_media_status")
            lastStatus = decoded.status
            if PostizPayloadBuilder.isMediaReady(lastStatus) { return lastStatus }
            if lastStatus.lowercased() == "failed" || lastStatus.lowercased() == "error" {
                throw .mediaNotReady(mediaID: mediaID, status: lastStatus)
            }
        }
        throw .mediaNotReady(mediaID: mediaID, status: lastStatus)
    }

    private func decodeJSON<T: Decodable>(_ type: T.Type, from data: Data, code: String) throws(PostizError) -> T {
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            throw .upstreamRejected(status: 502, redactedCode: code)
        }
    }

    static func nextUpdatedAtMs(after current: Int64, now: Int64) throws(PostizError) -> Int64 {
        let (incremented, overflow) = current.addingReportingOverflow(1)
        guard !overflow else {
            throw .storageFailure(redactedCode: "cas_version_exhausted")
        }
        return max(now, incremented)
    }

    private static func reconciledReceipts(
        for record: PostizReservationRecord,
        remotePosts: [PostizRemotePostSummary]
    ) -> [PostizIntegrationReceipt] {
        record.receipts.map { receipt in
            switch receipt.status {
            case .sent, .failed:
                return receipt
            case .reserved, .unresolved:
                let matches = remotePosts.filter {
                    PostizPayloadBuilder.matchesRemotePost($0, integrationID: receipt.integrationID, record: record)
                }
                if matches.count == 1 {
                    let postID = matches[0].id.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !postID.isEmpty, postID.utf8.count <= 256 {
                        return PostizIntegrationReceipt(integrationID: receipt.integrationID, status: .sent(postID: postID))
                    }
                }
                return receipt
            }
        }
    }

    private static func buildMultipartUpload(_ input: PostizMediaUploadInput, boundary: String) -> Data {
        var body = Data()
        body.append(Data("--\(boundary)\r\n".utf8))
        let safeFilename = input.filename.replacingOccurrences(of: "\"", with: "_")
        body.append(Data("Content-Disposition: form-data; name=\"file\"; filename=\"\(safeFilename)\"\r\n".utf8))
        body.append(Data("Content-Type: \(input.mimeType)\r\n\r\n".utf8))
        body.append(input.data)
        body.append(Data("\r\n".utf8))
        if let alt = input.alt, !alt.isEmpty {
            body.append(Data("--\(boundary)\r\n".utf8))
            body.append(Data("Content-Disposition: form-data; name=\"alt\"\r\n\r\n".utf8))
            body.append(Data(alt.utf8))
            body.append(Data("\r\n".utf8))
        }
        body.append(Data("--\(boundary)--\r\n".utf8))
        return body
    }
}

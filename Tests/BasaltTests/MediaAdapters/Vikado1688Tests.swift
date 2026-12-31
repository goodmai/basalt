@testable import BasaltApp
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltServer
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing

private func makeValidMP4Bytes(payload: [UInt8] = [0x01, 0x02, 0x03, 0x04]) -> Data {
    var data = Data()
    let ftyp: [UInt8] = [
        0x00, 0x00, 0x00, 0x10,
        0x66, 0x74, 0x79, 0x70,
        0x69, 0x73, 0x6F, 0x6D,
        0x00, 0x00, 0x02, 0x00,
    ]
    let moovSize = UInt32(8 + payload.count)
    let moovHeader: [UInt8] = [
        UInt8((moovSize >> 24) & 0xFF),
        UInt8((moovSize >> 16) & 0xFF),
        UInt8((moovSize >> 8) & 0xFF),
        UInt8(moovSize & 0xFF),
        0x6D, 0x6F, 0x6F, 0x76,
    ]
    data.append(contentsOf: ftyp)
    data.append(contentsOf: moovHeader)
    data.append(contentsOf: payload)
    return data
}

private func makeFixtureAsset(id: String = "v1", filename: String = "clip.mp4") -> (ref: VikadoAssetRef, upload: VikadoUploadAsset) {
    let mp4 = makeValidMP4Bytes()
    let sha = CanonicalManifestDigest.sha256Hex(of: mp4)
    let ref = VikadoAssetRef(id: id, kind: .video, filename: filename, sha256Hex: sha, byteCount: Int64(mp4.count), durationSeconds: 4.0)
    let upload = VikadoUploadAsset(assetID: id, filename: filename, contentType: "video/mp4", data: mp4, expectedSHA256: sha)
    return (ref, upload)
}

private actor MockVikadoTransport: VikadoHTTPTransport {
    var healthy = true
    var versionInfo = VikadoVersionInfo(packageVersion: "0.1.0", projectSchemaVersion: 1)
    var nextJobID = "job-1"
    var overrideStoredName: String?
    var overrideUploadedByteCount: Int64?
    var remoteJobPhase = "completed"
    var cancelReturnPhase = "cancelled"
    var downloadData: Data = makeValidMP4Bytes(payload: [0x10, 0x20, 0x30, 0x40])
    var downloadJobIDOverride: String?
    var serverManifest: VikadoTrustedManifest?
    var statusQueue: [Result<VikadoRemoteJobResponse, VikadoError>] = []
    var callCounts: [String: Int] = [:]
    var eventContinuations: [String: (token: Int, continuation: AsyncThrowingStream<VikadoProgressEvent, any Error>.Continuation)] = [:]
    var eventStreamCounts: [String: Int] = [:]
    var eventRegistrationWaiters: [String: [(minCount: Int, continuation: CheckedContinuation<Void, Never>)]] = [:]
    var pendingEvents: [String: [VikadoProgressEvent]] = [:]
    var pendingFinish: Set<String> = []
    var downloadHandler: (@Sendable (String) async throws(VikadoError) -> VikadoDownloadPayload)?
    var cancelHandler: (@Sendable (String) async throws(VikadoError) -> VikadoRemoteJobResponse)?

    private func bump(_ op: String) { callCounts[op, default: 0] += 1 }

    func healthz(endpoint: VikadoEndpointPolicy.ValidatedEndpoint, auth: VikadoProxyAuth?) async throws(VikadoError) -> Bool {
        bump("healthz")
        return healthy
    }

    func version(endpoint: VikadoEndpointPolicy.ValidatedEndpoint, auth: VikadoProxyAuth?) async throws(VikadoError) -> VikadoVersionInfo {
        bump("version")
        return versionInfo
    }

    func createJob(endpoint: VikadoEndpointPolicy.ValidatedEndpoint, auth: VikadoProxyAuth?, project: VikadoProjectDocument) async throws(VikadoError) -> String {
        bump("createJob")
        return nextJobID
    }

    func uploadAsset(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String,
        asset: VikadoUploadAsset,
        sha256Hex: String
    ) async throws(VikadoError) -> VikadoUploadConfirmation {
        bump("uploadAsset")
        return VikadoUploadConfirmation(
            stored: overrideStoredName ?? asset.filename,
            byteCount: overrideUploadedByteCount ?? Int64(asset.data.count)
        )
    }

    func startRender(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String,
        project: VikadoProjectDocument
    ) async throws(VikadoError) -> VikadoRemoteJobResponse {
        bump("startRender")
        return VikadoRemoteJobResponse(jobID: jobID, phase: "rendering", progress: 0.1)
    }

    func jobStatus(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String
    ) async throws(VikadoError) -> VikadoRemoteJobResponse {
        bump("jobStatus")
        if !statusQueue.isEmpty {
            return try statusQueue.removeFirst().get()
        }
        return VikadoRemoteJobResponse(jobID: jobID, phase: remoteJobPhase, progress: remoteJobPhase == "completed" ? 1.0 : 0.5)
    }

    func jobEvents(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String
    ) async throws(VikadoError) -> AsyncThrowingStream<VikadoProgressEvent, any Error> {
        bump("jobEvents")
        let token = eventStreamCounts[jobID, default: 0] + 1
        eventStreamCounts[jobID] = token
        let (stream, continuation) = AsyncThrowingStream<VikadoProgressEvent, any Error>.makeStream()
        eventContinuations[jobID] = (token, continuation)
        continuation.onTermination = { _ in
            Task { await self.clearEventContinuation(jobID: jobID, token: token) }
        }
        if let queued = pendingEvents.removeValue(forKey: jobID) {
            for event in queued { continuation.yield(event) }
        }
        if pendingFinish.remove(jobID) != nil {
            eventContinuations.removeValue(forKey: jobID)
            continuation.finish()
        }
        resumeRegistrationWaiters(jobID: jobID, count: token)
        return stream
    }

    func cancelJob(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String
    ) async throws(VikadoError) -> VikadoRemoteJobResponse {
        bump("cancelJob")
        if let cancelHandler {
            return try await cancelHandler(jobID)
        }
        return VikadoRemoteJobResponse(jobID: jobID, phase: cancelReturnPhase, progress: cancelReturnPhase == "completed" ? 1.0 : 0.2)
    }

    func downloadOutput(
        endpoint: VikadoEndpointPolicy.ValidatedEndpoint,
        auth: VikadoProxyAuth?,
        jobID: String,
        maxDownloadBytes: Int64
    ) async throws(VikadoError) -> VikadoDownloadPayload {
        bump("downloadOutput")
        _ = maxDownloadBytes
        if let downloadHandler {
            return try await downloadHandler(jobID)
        }
        return VikadoDownloadPayload(jobID: downloadJobIDOverride ?? jobID, data: downloadData, serverManifest: serverManifest)
    }
}

extension MockVikadoTransport {
    func setNextJobID(_ id: String) { nextJobID = id }
    func setVersion(_ info: VikadoVersionInfo) { versionInfo = info }
    func setOverrideStoredName(_ name: String?) { overrideStoredName = name }
    func setOverrideUploadedByteCount(_ count: Int64?) { overrideUploadedByteCount = count }
    func setCancelReturnPhase(_ phase: String) { cancelReturnPhase = phase }
    func setRemoteJobPhase(_ phase: String) { remoteJobPhase = phase }
    func enqueueStatus(_ result: Result<VikadoRemoteJobResponse, VikadoError>) { statusQueue.append(result) }
    func setDownloadData(_ data: Data) { downloadData = data }
    func setDownloadJobIDOverride(_ id: String?) { downloadJobIDOverride = id }
    func setServerManifest(_ manifest: VikadoTrustedManifest?) { serverManifest = manifest }
    func setDownloadHandler(_ handler: (@Sendable (String) async throws(VikadoError) -> VikadoDownloadPayload)?) {
        downloadHandler = handler
    }
    func setCancelHandler(_ handler: (@Sendable (String) async throws(VikadoError) -> VikadoRemoteJobResponse)?) {
        cancelHandler = handler
    }
    func count(_ op: String) -> Int { callCounts[op, default: 0] }
    func totalCalls() -> Int { callCounts.values.reduce(0, +) }

    func waitForEventStreamRegistration(jobID: String, minCount: Int = 1) async {
        if eventStreamCounts[jobID, default: 0] >= minCount { return }
        await withCheckedContinuation { continuation in
            eventRegistrationWaiters[jobID, default: []].append((minCount, continuation))
        }
    }

    func emitEvent(jobID: String, event: VikadoProgressEvent) {
        if let entry = eventContinuations[jobID] {
            entry.continuation.yield(event)
        } else {
            pendingEvents[jobID, default: []].append(event)
        }
    }

    func finishEvents(jobID: String) {
        if let entry = eventContinuations.removeValue(forKey: jobID) {
            entry.continuation.finish()
        } else {
            pendingFinish.insert(jobID)
        }
    }

    func clearEventContinuation(jobID: String, token: Int) {
        guard eventContinuations[jobID]?.token == token else { return }
        eventContinuations.removeValue(forKey: jobID)
    }

    func resumeRegistrationWaiters(jobID: String, count: Int) {
        guard let waiters = eventRegistrationWaiters[jobID], !waiters.isEmpty else { return }
        var remaining: [(minCount: Int, continuation: CheckedContinuation<Void, Never>)] = []
        for waiter in waiters {
            if waiter.minCount <= count {
                waiter.continuation.resume()
            } else {
                remaining.append(waiter)
            }
        }
        if remaining.isEmpty {
            eventRegistrationWaiters.removeValue(forKey: jobID)
        } else {
            eventRegistrationWaiters[jobID] = remaining
        }
    }
}

private actor SignalGate {
    private var waiters: [CheckedContinuation<Void, Never>] = []
    private var opened = false

    func wait() async {
        if opened { return }
        await withCheckedContinuation { waiters.append($0) }
    }

    func open() {
        opened = true
        let pending = waiters
        waiters.removeAll()
        for waiter in pending { waiter.resume() }
    }
}

@Suite("Vikado Core, Compatibility & Endpoint Policy (#1688)")
struct Vikado1688CoreTests {
    @Test("Compatibility policy pins exact 0.1.0 package version separately from project schema version 1")
    func exactVersionAndSchemaDrift() throws {
        let policy = VikadoCompatibilityPolicy.current
        try policy.validate(serverVersion: "0.1.0", projectSchemaVersion: 1)

        do {
            try policy.validate(serverVersion: "0.2.0", projectSchemaVersion: 1)
            Issue.record("Expected packageVersionDrift for untested 0.2.0")
        } catch let error {
            #expect(error.httpStatusCode == 422)
            #expect(error.errorCode == "schemaDrift")
            if case .packageVersionDrift(let actual, let pinned) = error {
                #expect(actual == "0.2.0")
                #expect(pinned == "0.1.0")
            } else {
                Issue.record("Expected packageVersionDrift, got \(error)")
            }
        }

        do {
            try policy.validate(serverVersion: "0.1.0", projectSchemaVersion: 2)
            Issue.record("Expected projectSchemaDrift for schema 2")
        } catch let error {
            #expect(error.httpStatusCode == 422)
            #expect(error.errorCode == "schemaDrift")
            if case .projectSchemaDrift(let actual, let pinned) = error {
                #expect(actual == 2)
                #expect(pinned == 1)
            } else {
                Issue.record("Expected projectSchemaDrift, got \(error)")
            }
        }

        let extended = VikadoCompatibilityPolicy(
            pinnedServerVersion: "0.1.0",
            pinnedProjectSchemaVersion: 1,
            allowedPairs: [VikadoVersionPair(serverVersion: "0.2.0", projectSchemaVersion: 2)]
        )
        try extended.validate(serverVersion: "0.2.0", projectSchemaVersion: 2)
        #expect(throws: VikadoError.self) {
            try extended.validate(serverVersion: "0.2.0", projectSchemaVersion: 1)
        }
    }

    @Test("Endpoint policy enforces loopback-first and authenticated HTTPS proxy while blocking SSRF ranges")
    func endpointPolicySSRFMatrix() throws {
        let loopback = try VikadoEndpointPolicy.validate(baseURL: URL(string: "http://127.0.0.1:8787")!, proxyAuth: nil)
        #expect(loopback.isLoopback)
        _ = try VikadoEndpointPolicy.validate(baseURL: URL(string: "http://localhost:8787")!, proxyAuth: nil)

        let auth = VikadoProxyAuth(headerName: "X-Vikado-Proxy-Token", headerValue: "secret-proxy-value")
        let remote = try VikadoEndpointPolicy.validate(baseURL: URL(string: "https://render.example.com")!, proxyAuth: auth)
        #expect(!remote.isLoopback)
        #expect(!auth.redactedSummary.contains("secret-proxy-value"))

        let blockedURLs = [
            "file:///tmp/render",
            "http://169.254.169.254/latest/meta-data",
            "https://10.0.0.5:8787",
            "https://172.16.4.2",
            "https://192.168.1.50",
            "https://[fd12:3456::1]",
            "https://[fe80::1]",
            "http://render.example.com",
        ]
        for raw in blockedURLs {
            #expect(throws: VikadoError.self) {
                _ = try VikadoEndpointPolicy.validate(baseURL: URL(string: raw)!, proxyAuth: auth)
            }
        }
        #expect(throws: VikadoError.self) {
            _ = try VikadoEndpointPolicy.validate(baseURL: URL(string: "https://render.example.com")!, proxyAuth: nil)
        }
    }

    @Test("Local project export requires zero network calls and deduplicates assets with 9:16 reel metadata")
    func localProjectExportZeroNetwork() async throws {
        let transport = MockVikadoTransport()
        let fixture = makeFixtureAsset()
        let duplicate = VikadoAssetRef(
            id: "v1-dup",
            kind: .video,
            filename: "dup.mp4",
            sha256Hex: fixture.ref.sha256Hex,
            byteCount: fixture.ref.byteCount,
            durationSeconds: 4.0
        )
        let srt = "1\n00:00:00,000 --> 00:00:02,500\nHello Basalt\n"
        var sheetState = VikadoRenderSheetState(preset: .reel9x16, quality: .high)
        let bytes = try sheetState.exportLocally(
            projectID: "proj-local",
            projectName: "Reel Export",
            assets: [fixture.ref, duplicate],
            srtContent: srt
        )
        let obj = try #require(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
        #expect(obj["schemaVersion"] as? Int == 1)
        #expect(obj["width"] as? Int == 1080)
        #expect(obj["height"] as? Int == 1920)
        #expect((obj["createdAt"] as? String)?.isEmpty == false)
        #expect((obj["updatedAt"] as? String)?.isEmpty == false)
        let assets = try #require(obj["assets"] as? [[String: Any]])
        #expect(assets.count == 1)
        #expect(assets[0]["hash"] as? String == fixture.ref.sha256Hex.lowercased())
        #expect(assets[0]["hasAudio"] as? Bool == false)
        let tracks = try #require(obj["tracks"] as? [[String: Any]])
        #expect((tracks.first?["name"] as? String)?.isEmpty == false)
        let subtitles = try #require(obj["subtitles"] as? [String: Any])
        #expect(subtitles["id"] as? String == "subtitles-0")
        #expect(subtitles["style"] is [String: Any])
        let cues = try #require(subtitles["cues"] as? [[String: Any]])
        #expect(cues.count == 1)
        #expect(await transport.totalCalls() == 0)
    }

    @Test("Postiz transfer consent rejects unconfirmed, mismatched, or empty-integration handoffs")
    func postizConsentEnforcement() throws {
        let mp4 = makeValidMP4Bytes()
        let sha = CanonicalManifestDigest.sha256Hex(of: mp4)
        let receipt = VikadoLocalDownloadReceipt(
            jobID: "job-42",
            byteCount: Int64(mp4.count),
            localSHA256: sha,
            mp4HeaderVerified: true,
            manifestVerification: .notProvidedByServer
        )
        let unconfirmed = VikadoToPostizConsent(
            vikadoJobID: "job-42",
            artifactSHA256: sha,
            postizIntegrationIDs: ["int-1"],
            mode: .draft,
            confirmedByUser: false,
            confirmedAtMs: 100
        )
        #expect(throws: VikadoError.self) { try unconfirmed.validate(against: receipt) }

        let wrongHash = VikadoToPostizConsent(
            vikadoJobID: "job-42",
            artifactSHA256: String(repeating: "a", count: 64),
            postizIntegrationIDs: ["int-1"],
            mode: .schedule,
            confirmedByUser: true,
            confirmedAtMs: 100
        )
        #expect(throws: VikadoError.self) { try wrongHash.validate(against: receipt) }

        let valid = VikadoToPostizConsent(
            vikadoJobID: "job-42",
            artifactSHA256: sha,
            postizIntegrationIDs: ["int-1"],
            mode: .draft,
            confirmedByUser: true,
            confirmedAtMs: 100
        )
        try valid.validate(against: receipt)
    }
}

@Suite("Vikado Actor Lifecycle, Integrity & H7 Concurrency (#1688)")
struct Vikado1688ActorTests {
    private func tempStagingDir() -> URL {
        FileManager.default.temporaryDirectory
            .appending(path: "vikado-test-\(UUID().uuidString)", directoryHint: .isDirectory)
    }

    @Test("Upload.stored confirmation and truncated upload rejection abort before startRender")
    func uploadStoredAndTruncatedChecks() async throws {
        let staging = tempStagingDir()
        defer { try? FileManager.default.removeItem(at: staging) }
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p1", name: "Demo", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-1", sessionID: "sess-1", requestID: "req-1")

        let badStoreTransport = MockVikadoTransport()
        await badStoreTransport.setOverrideStoredName("wrong-name.mp4")
        let badStoreActor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: badStoreTransport
        )
        do {
            _ = try await badStoreActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
            Issue.record("Expected 422 uploadIntegrityMismatch on upload.stored mismatch")
        } catch let error {
            #expect(error.httpStatusCode == 422)
            #expect(await badStoreTransport.count("startRender") == 0)
        }

        let truncTransport = MockVikadoTransport()
        await truncTransport.setOverrideUploadedByteCount(4)
        let truncActor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: truncTransport
        )
        do {
            _ = try await truncActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
            Issue.record("Expected 422 on truncated upload byte count")
        } catch let error {
            #expect(error.httpStatusCode == 422)
            #expect(await truncTransport.count("startRender") == 0)
        }
    }

    @Test("Stock MP4 returns notProvidedByServer receipt, trusted manifest verifies or fails 422, and interrupted MP4 fails 502")
    func downloadReceiptAndManifestVerification() async throws {
        let staging = tempStagingDir()
        defer { try? FileManager.default.removeItem(at: staging) }
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p2", name: "Demo", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-1", sessionID: "sess-1", requestID: "req-2")

        let stockActor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: MockVikadoTransport()
        )
        let summary = try await stockActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        let (_, stockReceipt) = try await stockActor.downloadVerifiedOutput(jobID: summary.jobID, accountID: owner.accountID)
        #expect(stockReceipt.mp4HeaderVerified)
        #expect(stockReceipt.manifestVerification == .notProvidedByServer)
        #expect(!stockReceipt.isReferenceVerified)

        let expectedBytes = makeValidMP4Bytes(payload: [0x10, 0x20, 0x30, 0x40])
        let expectedSHA = CanonicalManifestDigest.sha256Hex(of: expectedBytes)
        let manifestActor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: MockVikadoTransport()
        )
        let mSummary = try await manifestActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        do {
            _ = try await manifestActor.downloadVerifiedOutput(
                jobID: mSummary.jobID,
                accountID: owner.accountID,
                trustedManifest: VikadoTrustedManifest(expectedSHA256: String(repeating: "0", count: 64), expectedByteCount: Int64(expectedBytes.count))
            )
            Issue.record("Expected 422 manifestMismatch against supplied trusted manifest")
        } catch let error {
            #expect(error.httpStatusCode == 422)
            #expect(error.errorCode == "integrityMismatch")
        }

        let (_, verifiedReceipt) = try await manifestActor.downloadVerifiedOutput(
            jobID: mSummary.jobID,
            accountID: owner.accountID,
            trustedManifest: VikadoTrustedManifest(expectedSHA256: expectedSHA, expectedByteCount: Int64(expectedBytes.count))
        )
        #expect(verifiedReceipt.isReferenceVerified)

        let corruptTransport = MockVikadoTransport()
        await corruptTransport.setDownloadData(Data([0x00, 0x00, 0x00, 0x08, 0x66, 0x74, 0x79, 0x70]))
        let corruptActor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: corruptTransport
        )
        let cSummary = try await corruptActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        do {
            _ = try await corruptActor.downloadVerifiedOutput(jobID: cSummary.jobID, accountID: owner.accountID)
            Issue.record("Expected 502 invalidDownloadedMedia for interrupted MP4")
        } catch let error {
            #expect(error.httpStatusCode == 502)
        }
    }
}

extension Vikado1688ActorTests {
    @Test("H7: Dropping SSE listener 1 keeps listener 2 and remote render alive, and reconnect reconciles same jobID")
    func sseDisconnectAndTwoConcurrentListeners() async throws {
        let staging = tempStagingDir()
        defer { try? FileManager.default.removeItem(at: staging) }
        let transport = MockVikadoTransport()
        await transport.setRemoteJobPhase("rendering")
        let actor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: transport
        )
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-sse", name: "SSE", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-sse", sessionID: "sess-sse", requestID: "req-sse")
        let summary = try await actor.submitRender(project: doc, assets: [fixture.upload], owner: owner)

        let stream1 = try await actor.subscribe(jobID: summary.jobID, accountID: owner.accountID)
        let stream2 = try await actor.subscribe(jobID: summary.jobID, accountID: owner.accountID)

        var iter1 = stream1.makeAsyncIterator()
        let initial1 = await iter1.next()
        #expect(initial1?.jobID == summary.jobID)

        let listener1Task = Task {
            for await _ in stream1 {}
        }
        listener1Task.cancel()
        await listener1Task.value

        #expect(await transport.count("cancelJob") == 0)

        var iter2 = stream2.makeAsyncIterator()
        _ = await iter2.next()
        await transport.waitForEventStreamRegistration(jobID: summary.jobID)
        await transport.emitEvent(
            jobID: summary.jobID,
            event: VikadoProgressEvent(jobID: summary.jobID, phase: .observeSSE, progress: 0.75, message: "encoding")
        )
        let live2 = await iter2.next()
        #expect(live2?.progress == 0.75)
        #expect(await transport.count("cancelJob") == 0)

        let reconnected = try await actor.subscribe(jobID: summary.jobID, accountID: owner.accountID)
        var iter3 = reconnected.makeAsyncIterator()
        let reconciled = await iter3.next()
        #expect(reconciled?.jobID == summary.jobID)
        #expect(reconciled?.progress == 0.75)

        await transport.finishEvents(jobID: summary.jobID)
    }

    @Test("H7: Owner cancel between upload and render aborts startRender; cancel racing remote completion reconciles completed once")
    func ownerCancelBetweenPhasesAndCompletionRace() async throws {
        let staging = tempStagingDir()
        defer { try? FileManager.default.removeItem(at: staging) }
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-cancel", name: "Cancel", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-c", sessionID: "sess-c", requestID: "req-c")

        let enteredUpload = SignalGate()
        let releaseUpload = SignalGate()
        let phaseTransport = MockVikadoTransport()
        let phaseActor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: phaseTransport,
            cancelTimer: { _ in let s = AsyncStream<Void>.makeStream(); for await _ in s.stream {} },
            onPhaseHook: { phase, _ in
                if phase == .uploadAssets {
                    await enteredUpload.open()
                    await releaseUpload.wait()
                }
            }
        )
        let submitTask = Task {
            try await phaseActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        }
        await enteredUpload.wait()
        let cancelled = try await phaseActor.cancelJob(id: "job-1", accountID: owner.accountID, sessionID: owner.sessionID)
        #expect(cancelled.phase == .cancelled)
        await releaseUpload.open()
        do {
            _ = try await submitTask.value
            Issue.record("Expected cancelled error before startRender")
        } catch let error as VikadoError {
            #expect(error == .cancelled)
        }
        #expect(await phaseTransport.count("startRender") == 0)
        #expect(await phaseTransport.count("cancelJob") == 1)

        let raceTransport = MockVikadoTransport()
        await raceTransport.setCancelReturnPhase("completed")
        let raceActor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: raceTransport,
            cancelTimer: { _ in let s = AsyncStream<Void>.makeStream(); for await _ in s.stream {} }
        )
        let raceSummary = try await raceActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        await #expect(throws: VikadoError.self) {
            _ = try await raceActor.cancelJob(id: raceSummary.jobID, accountID: owner.accountID, sessionID: "wrong-session")
        }
        #expect(await raceTransport.count("cancelJob") == 0)

        let first = try await raceActor.cancelJob(id: raceSummary.jobID, accountID: owner.accountID, sessionID: owner.sessionID)
        let second = try await raceActor.cancelJob(id: raceSummary.jobID, accountID: owner.accountID, sessionID: owner.sessionID)
        #expect(first.phase == .completed)
        #expect(second.phase == .completed)
        #expect(await raceTransport.count("cancelJob") == 1)
    }
}

@Suite("Vikado REST Auth, Principal Isolation, Revocation & Opt-In MCP (#1688)")
struct Vikado1688RESTAndMCPTests {
    private actor AccountState {
        var revoked: Set<String> = []
        func revoke(_ id: String) { revoked.insert(id) }
        func isActive(_ id: String) -> Bool { !revoked.contains(id) }
    }

    private func buildApp(
        client: VikadoClientActor,
        masterKey: String?,
        accountState: AccountState,
        principalMap: [String: VikadoTrustedPrincipal] = [:]
    ) -> Application<RouterResponder<BasicRequestContext>> {
        let router = Router(context: BasicRequestContext.self)
        if let masterKey, !masterKey.isEmpty {
            router.add(middleware: APIKeyAuthenticator(
                apiKey: masterKey,
                virtualKeys: [VirtualKey(key: "vk-secret", id: "guest")],
                telemetryKey: "tel-secret"
            ))
        }
        let map = principalMap
        let resolver: (@Sendable (Request) async -> VikadoTrustedPrincipal?)? = map.isEmpty ? nil : { @Sendable req in
            let token = req.headers[.authorization] ?? ""
            return map[token]
        }
        let controller = VikadoController(
            client: client,
            masterKeyConfigured: masterKey?.isEmpty == false,
            allowedOrigins: ["http://127.0.0.1:8080"],
            loopbackPort: 8080,
            principalResolver: resolver,
            accountValidator: { await accountState.isActive($0) }
        )
        controller.add(to: router.group("/api/v1"))
        return Application(router: router)
    }

    @Test("H1: Enforces master key fail-closed, rejects virtual/telemetry/cross-site/revoked, and sets Cache-Control: no-store")
    func restAuthOriginAndNoStoreMatrix() async throws {
        let transport = MockVikadoTransport()
        let actor = VikadoClientActor(transport: transport)
        let accounts = AccountState()

        let noKeyApp = buildApp(client: actor, masterKey: nil, accountState: accounts)
        try await noKeyApp.test(.router) { client in
            try await client.execute(uri: "/api/v1/adapters/vikado/status", method: .get) { res in
                #expect(res.status == .unauthorized)
                #expect(res.headers[.cacheControl] == "no-store")
            }
        }
        #expect(await transport.totalCalls() == 0)

        let app = buildApp(
            client: actor,
            masterKey: "master-secret",
            accountState: accounts,
            principalMap: ["Bearer master-secret": VikadoTrustedPrincipal(principalID: "acct-master", serverSessionID: "srv-master")]
        )
        try await app.test(.router) { client in
            try await client.execute(
                uri: "/api/v1/adapters/vikado/status",
                method: .get,
                headers: [.authorization: "Bearer vk-secret"]
            ) { res in
                #expect(res.status == .forbidden)
            }
            try await client.execute(
                uri: "/api/v1/adapters/vikado/status",
                method: .get,
                headers: [.authorization: "Bearer tel-secret"]
            ) { res in
                #expect(res.status == .forbidden)
            }
            var crossSiteHeaders: HTTPFields = [.authorization: "Bearer master-secret"]
            crossSiteHeaders[HTTPField.Name("Sec-Fetch-Site")!] = "cross-site"
            try await client.execute(uri: "/api/v1/adapters/vikado/status", method: .get, headers: crossSiteHeaders) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            let evilOrigin: HTTPFields = [
                .authorization: "Bearer master-secret",
                .origin: "https://evil.example.com",
            ]
            try await client.execute(uri: "/api/v1/adapters/vikado/status", method: .get, headers: evilOrigin) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            try await client.execute(
                uri: "/api/v1/adapters/vikado/status",
                method: .get,
                headers: [.authorization: "Bearer master-secret"]
            ) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.cacheControl] == "no-store")
            }
        }
    }
}

extension Vikado1688RESTAndMCPTests {
    @Test("H1: Two active accounts stay isolated with server-derived principals and revocation immediately closes active SSE")
    func twoAccountsIsolationAndRevocationMidSSE() async throws {
        let transport = MockVikadoTransport()
        let actor = VikadoClientActor(transport: transport)
        let accounts = AccountState()
        let principalA = VikadoTrustedPrincipal(principalID: "acct-A", serverSessionID: "srv-A")
        let principalB = VikadoTrustedPrincipal(principalID: "acct-B", serverSessionID: "srv-B")

        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-iso", name: "Iso", assets: [fixture.ref])
        let submitted = try await actor.submitRender(
            project: doc,
            assets: [fixture.upload],
            owner: VikadoJobOwner(accountID: principalA.principalID, sessionID: principalA.serverSessionID, requestID: "r1")
        )

        let app = buildApp(
            client: actor,
            masterKey: "master-secret",
            accountState: accounts,
            principalMap: ["Bearer master-secret": principalB]
        )
        try await app.test(.router) { client in
            var spoofHeaders: HTTPFields = [.authorization: "Bearer master-secret"]
            spoofHeaders[HTTPField.Name("x-basalt-account-id")!] = principalA.principalID
            spoofHeaders[HTTPField.Name("x-basalt-session-id")!] = principalA.serverSessionID
            try await client.execute(uri: "/api/v1/adapters/vikado/jobs/\(submitted.jobID)", method: .get, headers: spoofHeaders) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: "/api/v1/adapters/vikado/jobs/\(submitted.jobID)", method: .delete, headers: spoofHeaders) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: "/api/v1/adapters/vikado/jobs/\(submitted.jobID)/download", method: .get, headers: spoofHeaders) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
            }
        }

        let activeStream = try await actor.subscribe(jobID: submitted.jobID, accountID: principalA.principalID)
        var iterator = activeStream.makeAsyncIterator()
        _ = await iterator.next()
        await accounts.revoke(principalA.principalID)
        await actor.revokePrincipal(principalA.principalID)
        let afterRevoke = await iterator.next()
        #expect(afterRevoke == nil)
        await #expect(throws: VikadoError.self) {
            _ = try await actor.subscribe(jobID: submitted.jobID, accountID: principalA.principalID)
        }
    }

    @Test("Opt-in MCP handler defaults disabled and exports project with zero network calls when enabled")
    func optInMCPAdapterTools() async throws {
        let transport = MockVikadoTransport()
        let actor = VikadoClientActor(transport: transport)
        let disabled = MCPVikadoHandler(enabled: false, client: actor)
        #expect(MCPVikadoHandler.descriptors(enabled: false).isEmpty)
        do {
            _ = try await disabled.dispatch(name: MCPVikadoToolName.vikadoStatus.rawValue, arguments: nil)
            Issue.record("Expected methodNotFound when --enable-media-adapter-tools is false")
        } catch let failure {
            #expect(failure.code == -32601)
        }

        let enabled = MCPVikadoHandler(enabled: true, client: actor)
        #expect(MCPVikadoHandler.descriptors(enabled: true).count == 3)
        let statusResult = try await enabled.dispatch(name: MCPVikadoToolName.vikadoStatus.rawValue, arguments: nil)
        #expect(statusResult.isError == nil)
    }

    @Test("H18/H19/H20/M6/M9: uncertain cancel stays non-terminal, asset mismatch rejected, maxDownloadBytes independent, idle SSE closes on revoke, partial manifest headers 400")
    func h18ToM9Regressions() async throws {
        var machine = VikadoJobStateMachine(
            jobID: "j-uncertain",
            owner: VikadoJobOwner(accountID: "acct-a", sessionID: "sess-a", requestID: "req-1")
        )
        try machine.advance(to: .uploadAssets)
        try machine.advance(to: .startRender)
        try machine.advance(to: .observeSSE)
        #expect(machine.reconcileCancel(remoteTerminalPhase: nil) == .observeSSE)
        #expect(machine.reconcileCancel(remoteTerminalPhase: .cancelled) == .cancelled)

        let transport = MockVikadoTransport()
        let staging = FileManager.default.temporaryDirectory.appendingPathComponent("vikado-reg-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: staging) }
        let actor = VikadoClientActor(
            config: VikadoConfig(maxUploadBytes: 64, defaults: VikadoConfigDefaults(stagingDirectory: staging), maxDownloadBytes: 4096),
            transport: transport
        )
        let fixture = makeFixtureAsset()
        let mismatchedDoc = try VikadoProjectBuilder.buildProject(
            id: "p-mismatch",
            name: "Mismatch",
            assets: [VikadoAssetRef(id: "other-id", kind: .video, filename: fixture.ref.filename, sha256Hex: fixture.ref.sha256Hex, byteCount: fixture.ref.byteCount, durationSeconds: 1.0)]
        )
        await #expect(throws: VikadoError.self) {
            _ = try await actor.submitRender(project: mismatchedDoc, assets: [fixture.upload], owner: VikadoJobOwner(accountID: "acct-a", sessionID: "sess-a", requestID: "r-mis"))
        }

        let validDoc = try VikadoProjectBuilder.buildProject(id: "p-valid", name: "Valid", assets: [fixture.ref])
        let maxActor = VikadoClientActor(
            config: VikadoConfig(maxUploadBytes: 1024, defaults: VikadoConfigDefaults(stagingDirectory: staging), maxDownloadBytes: 16_384),
            transport: transport
        )
        let registry = ProPrincipalRegistry(principals: [TrustedPrincipal(principalID: "acct-a", serverSessionID: "sess-a", isActive: true)])
        let owner = VikadoJobOwner(accountID: "acct-a", sessionID: "sess-a", requestID: "r-sse")
        let submitted = try await maxActor.submitRender(project: validDoc, assets: [fixture.upload], owner: owner)

        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: APIKeyAuthenticator(apiKey: "master-secret", virtualKeys: [], telemetryKey: nil))
        VikadoController(
            client: maxActor,
            masterKeyConfigured: true,
            allowedOrigins: ["http://127.0.0.1:8080"],
            loopbackPort: 8080,
            principalResolver: { _ in VikadoTrustedPrincipal(principalID: "acct-a", serverSessionID: "sess-a") },
            accountValidator: { await registry.isActive($0) }
        )
        .withPrincipalRegistry(registry)
        .add(to: router.group("/api/v1"))
        try await Application(router: router).test(.router) { client in
            var partialHeaders: HTTPFields = [.authorization: "Bearer master-secret"]
            partialHeaders[HTTPField.Name("x-vikado-expected-sha256")!] = fixture.ref.sha256Hex
            try await client.execute(uri: "/api/v1/adapters/vikado/jobs/\(submitted.jobID)/download", method: .get, headers: partialHeaders) { res in
                #expect(res.status == .badRequest)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            let revokeTask = Task {
                await registry.waitForWatcher(principalID: "acct-a")
                await registry.revoke("acct-a")
            }
            try await client.execute(uri: "/api/v1/adapters/vikado/jobs/\(submitted.jobID)/events", method: .get, headers: [.authorization: "Bearer master-secret"]) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.contentType] == "text/event-stream")
                #expect(res.headers[.cacheControl] == "no-store")
            }
            await revokeTask.value
        }
        #expect(await transport.count("cancelJob") == 0)
    }
}

@Suite("Vikado Wave 21 Astra Regressions (#1688)")
struct Vikado1688Wave21AstraTests {
    private func tempDir(_ label: String) -> URL {
        FileManager.default.temporaryDirectory
            .appending(path: "vikado-\(label)-\(UUID().uuidString)", directoryHint: .isDirectory)
    }

    @Test("C8: duplicate assetID is rejected before createJob on actor and REST, and canonical SHA deduplication succeeds")
    func c8DuplicateAssetIDAndCanonicalDedup() async throws {
        let staging = tempDir("c8")
        defer { try? FileManager.default.removeItem(at: staging) }
        let transport = MockVikadoTransport()
        let actor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: transport
        )
        let first = makeFixtureAsset(id: "dup-id", filename: "a.mp4")
        let second = makeFixtureAsset(id: "dup-id", filename: "b.mp4")
        let doc = try VikadoProjectBuilder.buildProject(id: "p-c8", name: "C8", assets: [first.ref])
        let owner = VikadoJobOwner(accountID: "acct-c8", sessionID: "sess-c8", requestID: "req-c8")

        do {
            _ = try await actor.submitRender(project: doc, assets: [first.upload, second.upload], owner: owner)
            Issue.record("Expected typed VikadoError for duplicate assetID")
        } catch let error {
            #expect(error.httpStatusCode == 400)
        }
        #expect(await transport.count("createJob") == 0)

        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: APIKeyAuthenticator(apiKey: "master-secret", virtualKeys: [], telemetryKey: nil))
        VikadoController(
            client: actor,
            masterKeyConfigured: true,
            principalResolver: { _ in VikadoTrustedPrincipal(principalID: "acct-c8", serverSessionID: "sess-c8") }
        ).add(to: router.group("/api/v1"))
        let b64 = first.upload.data.base64EncodedString()
        let reqBody = try JSONEncoder().encode(VikadoRenderSubmissionRequest(
            project: doc,
            assets: [
                .init(assetID: "dup-id", filename: "a.mp4", contentType: "video/mp4", base64Data: b64),
                .init(assetID: "dup-id", filename: "b.mp4", contentType: "video/mp4", base64Data: b64),
            ]
        ))
        try await Application(router: router).test(.router) { client in
            try await client.execute(
                uri: "/api/v1/adapters/vikado/jobs/render",
                method: .post,
                headers: [.authorization: "Bearer master-secret", .contentType: "application/json"],
                body: ByteBuffer(bytes: reqBody)
            ) { res in
                #expect(res.status == .badRequest)
            }
        }
        #expect(await transport.count("createJob") == 0)

        let canonAlias = VikadoUploadAsset(
            assetID: "dup-alias", filename: "alias.mp4", contentType: "video/mp4",
            data: first.upload.data, expectedSHA256: first.ref.sha256Hex
        )
        let summary = try await actor.submitRender(project: doc, assets: [first.upload, canonAlias], owner: owner)
        #expect(summary.phase == .observeSSE)
        #expect(await transport.count("createJob") == 1)
        #expect(await transport.count("uploadAsset") == 1)
    }

    private func makeStockProtocolHost(sha: String, mp4: Data) -> String {
        StubURLProtocol.host { req, body in
            let path = req.url?.path ?? ""
            let method = req.httpMethod ?? "GET"
            if path == "/api/v1/healthz" { return (200, [:], Data("ok".utf8)) }
            if path == "/api/v1/version" { return (200, [:], Data("0.1.0".utf8)) }
            if method == "POST", path == "/api/v1/jobs" {
                return (201, ["Content-Type": "application/json"], Data(#"{"job_id":"stock-1"}"#.utf8))
            }
            if method == "POST", path == "/api/v1/jobs/stock-1/assets" {
                let ok = String(decoding: body ?? Data(), as: UTF8.self).contains("name=\"\(sha)\"")
                return ok
                    ? (200, ["Content-Type": "application/json"], Data(#"{"stored":["\#(sha)"]}"#.utf8))
                    : (400, [:], Data(#"{"code":"BAD_ASSET_KEY","message":"bad"}"#.utf8))
            }
            if method == "POST", path == "/api/v1/jobs/stock-1/render" {
                let obj = (try? JSONSerialization.jsonObject(with: body ?? Data())) as? [String: Any]
                let projectObj = obj?["project"] as? [String: Any]
                let ok = projectObj?["schemaVersion"] as? Int == 1 && obj?["options"] != nil
                return ok
                    ? (202, ["Content-Type": "application/json"], Data(#"{"job_id":"stock-1"}"#.utf8))
                    : (422, [:], Data(#"{"code":"BAD_ENVELOPE","message":"bad"}"#.utf8))
            }
            if method == "GET", path == "/api/v1/jobs/stock-1" {
                return (200, ["Content-Type": "application/json"], Data(#"{"job_id":"stock-1","status":"done","progress":1.0}"#.utf8))
            }
            if method == "GET", path == "/api/v1/jobs/stock-1/events" {
                let sse = "data: {\"job_id\":\"stock-1\",\"status\":\"rendering\",\"progress\":0.5}\n\n"
                return (200, ["Content-Type": "text/event-stream"], Data(sse.utf8))
            }
            if method == "DELETE", path == "/api/v1/jobs/stock-1" { return (204, [:], Data()) }
            if method == "GET", path == "/api/v1/jobs/stock-1/download" { return (200, ["Content-Type": "video/mp4"], mp4) }
            return (404, [:], Data())
        }
    }
}

extension Vikado1688Wave21AstraTests {
    @Test("H15/H16/M6: URLSessionVikadoTransport speaks stock vikado-server protocol, rejects foreign job_id, reconciles EOF, and enforces maxDownloadBytes")
    func h15H16M6StockWireProtocol() async throws {
        let fixture = makeFixtureAsset()
        let mp4 = makeValidMP4Bytes(payload: [0x21, 0x22, 0x23, 0x24])
        let sha = fixture.ref.sha256Hex.lowercased()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-stock", name: "Stock", assets: [fixture.ref])
        let host = makeStockProtocolHost(sha: sha, mp4: mp4)
        let testEndpoint = VikadoEndpointPolicy.ValidatedEndpoint(baseURL: URL(string: "https://\(host)")!, isLoopback: false, redactedHost: host)
        let transport = URLSessionVikadoTransport(session: URLSession(configuration: StubURLProtocol.configuration))

        #expect(try await transport.healthz(endpoint: testEndpoint, auth: nil))
        let ver = try await transport.version(endpoint: testEndpoint, auth: nil)
        #expect(ver == VikadoVersionInfo(packageVersion: "0.1.0", projectSchemaVersion: 1))
        let badVer = try URLSessionVikadoTransport.parseVersionResponse(Data("0.2.0".utf8))
        #expect(badVer.packageVersion == "0.2.0" && badVer.projectSchemaVersion == 0)

        let jobID = try await transport.createJob(endpoint: testEndpoint, auth: nil, project: doc)
        #expect(jobID == "stock-1")
        let conf = try await transport.uploadAsset(endpoint: testEndpoint, auth: nil, jobID: jobID, asset: fixture.upload, sha256Hex: sha)
        #expect(conf.stored == sha)
        let started = try await transport.startRender(endpoint: testEndpoint, auth: nil, jobID: jobID, project: doc)
        #expect(started.jobID == "stock-1" && started.phase == "queued")
        let status = try await transport.jobStatus(endpoint: testEndpoint, auth: nil, jobID: jobID)
        #expect(status.phase == "done" && status.progress == 1.0)
        let cancelled = try await transport.cancelJob(endpoint: testEndpoint, auth: nil, jobID: jobID)
        #expect(cancelled.phase == "cancelled")

        let foreignData = Data(#"{"job_id":"other-job","status":"done","progress":1.0}"#.utf8)
        #expect(URLSessionVikadoTransport.decodeRemoteStatus(from: foreignData, expectedJobID: "stock-1") == nil)
        #expect(throws: VikadoError.self) {
            _ = try URLSessionVikadoTransport.decodeSSEEvent(foreignData, expectedJobID: "stock-1")
        }
        let errSSE = Data(#"{"job_id":"stock-1","status":"failed","progress":0.4,"error":{"code":"FFMPEG_FAILED","message":"boom"}}"#.utf8)
        let failedEvent = try URLSessionVikadoTransport.decodeSSEEvent(errSSE, expectedJobID: "stock-1")
        #expect(failedEvent.phase == .failed && failedEvent.message == "FFMPEG_FAILED: boom")

        await #expect(throws: VikadoError.self) {
            _ = try await transport.downloadOutput(endpoint: testEndpoint, auth: nil, jobID: jobID, maxDownloadBytes: Int64(mp4.count - 1))
        }
        let okPayload = try await transport.downloadOutput(endpoint: testEndpoint, auth: nil, jobID: jobID, maxDownloadBytes: Int64(mp4.count))
        #expect(okPayload.data == mp4)

        let stream = try await transport.jobEvents(endpoint: testEndpoint, auth: nil, jobID: jobID)
        var events: [VikadoProgressEvent] = []
        for try await ev in stream { events.append(ev) }
        #expect(events.count == 1 && events[0].progress == 0.5)
    }

    @Test("H17/H18: cached download rejects tamper or conflicting manifest; completed cancel and nil ACK + late verifiedDownload stay downloadable")
    func h17H18CachedTamperAndCancelDownload() async throws {
        let staging = tempDir("h17h18")
        defer { try? FileManager.default.removeItem(at: staging) }
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-h17", name: "H17", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-h", sessionID: "sess-h", requestID: "req-h")
        let mp4 = makeValidMP4Bytes(payload: [0x10, 0x20, 0x30, 0x40])

        let transport = MockVikadoTransport()
        await transport.setDownloadData(mp4)
        let actor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: transport
        )
        let sub = try await actor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        _ = try await actor.downloadVerifiedOutput(jobID: sub.jobID, accountID: owner.accountID)

        await #expect(throws: VikadoError.self) {
            _ = try await actor.downloadVerifiedOutput(
                jobID: sub.jobID,
                accountID: owner.accountID,
                trustedManifest: VikadoTrustedManifest(expectedSHA256: String(repeating: "f", count: 64), expectedByteCount: Int64(mp4.count))
            )
        }
        let stagedURL = staging.appending(component: "\(CanonicalManifestDigest.sha256Hex(of: Data(sub.jobID.utf8))).mp4")
        try makeValidMP4Bytes(payload: [0x99, 0x88, 0x77, 0x66]).write(to: stagedURL)
        await #expect(throws: VikadoError.self) {
            _ = try await actor.downloadVerifiedOutput(jobID: sub.jobID, accountID: owner.accountID)
        }

        let completedCancelTransport = MockVikadoTransport()
        await completedCancelTransport.setCancelReturnPhase("completed")
        await completedCancelTransport.setDownloadData(mp4)
        let completedCancelActor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: completedCancelTransport,
            cancelTimer: { _ in let s = AsyncStream<Void>.makeStream(); for await _ in s.stream {} }
        )
        let cSub = try await completedCancelActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        let cRes = try await completedCancelActor.cancelJob(id: cSub.jobID, accountID: owner.accountID, sessionID: owner.sessionID)
        #expect(cRes.phase == .completed)
        let (cData, cReceipt) = try await completedCancelActor.downloadVerifiedOutput(jobID: cSub.jobID, accountID: owner.accountID)
        #expect(cData == mp4 && cReceipt.mp4HeaderVerified)

        let uncertainTransport = MockVikadoTransport()
        await uncertainTransport.setCancelReturnPhase("unknown")
        await uncertainTransport.setDownloadData(mp4)
        let uncertainActor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: uncertainTransport,
            cancelTimer: { _ in }
        )
        let uSub = try await uncertainActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        let uRes = try await uncertainActor.cancelJob(id: uSub.jobID, accountID: owner.accountID, sessionID: owner.sessionID)
        #expect(uRes.phase == .observeSSE)
        await uncertainActor.applyRemoteEvent(
            jobID: uSub.jobID,
            event: VikadoProgressEvent(jobID: uSub.jobID, phase: .verifiedDownload, progress: 1.0)
        )
        let (uData, uReceipt) = try await uncertainActor.downloadVerifiedOutput(jobID: uSub.jobID, accountID: owner.accountID)
        #expect(uData == mp4 && uReceipt.mp4HeaderVerified)
    }
}

extension Vikado1688Wave21AstraTests {
    @Test("H16: graceful SSE EOF reconciles terminal status via jobStatus")
    func h16GracefulEOFReconciles() async throws {
        let staging = tempDir("h16eof")
        defer { try? FileManager.default.removeItem(at: staging) }
        let transport = MockVikadoTransport()
        await transport.setRemoteJobPhase("done")
        let actor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: transport
        )
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-eof", name: "EOF", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-eof", sessionID: "sess-eof", requestID: "req-eof")
        let sub = try await actor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        let stream = try await actor.subscribe(jobID: sub.jobID, accountID: owner.accountID)
        var iter = stream.makeAsyncIterator()
        _ = await iter.next()
        await transport.waitForEventStreamRegistration(jobID: sub.jobID)
        await transport.finishEvents(jobID: sub.jobID)
        let next = await iter.next()
        #expect(next?.phase == .verifiedDownload)
        #expect(await transport.count("jobStatus") >= 1)
    }

    @Test("M9/H47: empty manifest header returns 400 and REST download verifies MP4 without fabricating manifest")
    func m9H47Validation() async throws {
        let actor = VikadoClientActor(transport: MockVikadoTransport())
        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: APIKeyAuthenticator(apiKey: "master-secret", virtualKeys: [], telemetryKey: nil))
        VikadoController(
            client: actor,
            masterKeyConfigured: true,
            principalResolver: { _ in VikadoTrustedPrincipal(principalID: "acct-m", serverSessionID: "sess-m") }
        ).add(to: router.group("/api/v1"))
        try await Application(router: router).test(.router) { client in
            var emptyHeader: HTTPFields = [.authorization: "Bearer master-secret"]
            emptyHeader[HTTPField.Name("x-vikado-expected-sha256")!] = ""
            try await client.execute(uri: "/api/v1/adapters/vikado/jobs/job-1/download", method: .get, headers: emptyHeader) { res in
                #expect(res.status == .badRequest)
            }
        }

        let validMP4 = makeValidMP4Bytes(payload: [0x0A, 0x0B, 0x0C, 0x0D])
        let validSHA = CanonicalManifestDigest.sha256Hex(of: validMP4)
        let host = StubURLProtocol.host { req, _ in
            switch req.url?.path ?? "" {
            case "/api/v1/adapters/vikado/jobs/empty/download":
                (200, [:], Data())
            case "/api/v1/adapters/vikado/jobs/trunc/download":
                (200, [:], Data([0x00, 0x00, 0x00, 0x08, 0x66, 0x74, 0x79, 0x70]))
            case "/api/v1/adapters/vikado/jobs/badsha/download":
                (200, ["x-vikado-local-sha256": String(repeating: "0", count: 64)], validMP4)
            default:
                (200, ["x-vikado-local-sha256": validSHA, "x-vikado-manifest-verified": "verified"], validMP4)
            }
        }
        let client = VikadoRESTClient(
            endpoint: EngineEndpoint(base: URL(string: "https://\(host)")!),
            session: URLSession(configuration: StubURLProtocol.configuration)
        )
        await #expect(throws: VikadoAppError.self) { _ = try await client.download(id: "empty") }
        await #expect(throws: VikadoAppError.self) { _ = try await client.download(id: "trunc") }
        await #expect(throws: VikadoAppError.self) { _ = try await client.download(id: "badsha") }
        let noRef = try await client.download(id: "ok")
        #expect(noRef.mp4HeaderVerified && !noRef.manifestVerified && noRef.manifestVerification == .notProvidedByServer)
        let withRef = try await client.download(
            id: "ok",
            trustedManifest: VikadoTrustedManifest(expectedSHA256: validSHA, expectedByteCount: Int64(validMP4.count))
        )
        #expect(withRef.manifestVerified && withRef.mp4HeaderVerified)
    }

    @Test("M13: InlineVideoIO rejects missing, unreadable, and oversized raw clips, and VikadoController enforces 20 MiB raw cap")
    func m13ClipPreparationValidation() async throws {
        let missingPart = GeneratedVideoPart(assetID: "m1", prompt: "x", model: "m")
        if case .success = await InlineVideoIO.prepareVikadoClip(part: missingPart) {
            Issue.record("Expected missing path failure")
        }
        var nonExistent = GeneratedVideoPart(assetID: "m2", prompt: "x", model: "m")
        nonExistent.filePath = "/tmp/definitely-missing-\(UUID().uuidString).mp4"
        if case .success = await InlineVideoIO.prepareVikadoClip(part: nonExistent) {
            Issue.record("Expected unreadable file failure")
        }
        let oversizedURL = tempDir("m13-big").appendingPathExtension("mp4")
        defer { try? FileManager.default.removeItem(at: oversizedURL) }
        try Data(count: InlineVideoIO.maxVikadoRawClipBytes + 1).write(to: oversizedURL)
        var oversized = GeneratedVideoPart(assetID: "m3", prompt: "x", model: "m")
        oversized.filePath = oversizedURL.path
        if case .success = await InlineVideoIO.prepareVikadoClip(part: oversized) {
            Issue.record("Expected oversized raw clip failure")
        }
        #expect(VikadoController.maxRawAssetBytes == InlineVideoIO.maxVikadoRawClipBytes)
    }
}

extension Vikado1688Wave21AstraTests {
    @Test("H46: stale cancel and download responses from job A never overwrite job B")
    @MainActor
    func h46GenerationScopedMutations() async throws {
        let gates = H46Gates()
        let router = makeH46Router(gates: gates, failJobB: false)
        let fixture = makeFixtureAsset()
        try await Application(router: router, server: BasaltHTTPServer.http1(), configuration: .init(address: .hostname("127.0.0.1", port: 0))).test(.live) { live in
            let port = try #require(live.port)
            try await Task { @MainActor in
                defer { await gates.releaseAll() }
                let vm = makeH46ViewModel(port: port, projectID: "p-h46", asset: fixture.ref, gates: gates)
                await vm.triggerRender()
                try #require(vm.state.activeJob?.jobID == "job-A")
                await gates.downloadEntered.wait()

                let cancelTask = Task { @MainActor in await vm.cancelActiveRender() }
                await gates.cancelEntered.wait()

                await vm.triggerRender()
                try #require(vm.state.activeJob?.jobID == "job-B")

                await gates.releaseAll()
                await cancelTask.value
                await gates.oldObserverDone.wait()

                #expect(vm.state.activeJob?.jobID == "job-B")
                #expect(vm.state.activeJob?.localDownloadReceipt == nil)
                #expect(vm.state.errorMessage == nil)
                vm.detachObserver()
            }.value
        }
    }
}

extension Vikado1688Wave21AstraTests {
    @Test("M36: failed job B submission releases in-flight job A cancel and download without hanging or overwriting error")
    @MainActor
    func m36JobBFailureDoesNotHang() async throws {
        let gates = H46Gates()
        let router = makeH46Router(gates: gates, failJobB: true)
        let fixture = makeFixtureAsset()
        try await Application(router: router, server: BasaltHTTPServer.http1(), configuration: .init(address: .hostname("127.0.0.1", port: 0))).test(.live) { live in
            let port = try #require(live.port)
            try await Task { @MainActor in
                defer { await gates.releaseAll() }
                let vm = makeH46ViewModel(port: port, projectID: "p-m36", asset: fixture.ref, gates: gates)
                await vm.triggerRender()
                try #require(vm.state.activeJob?.jobID == "job-A")
                await gates.downloadEntered.wait()

                let cancelTask = Task { @MainActor in await vm.cancelActiveRender() }
                await gates.cancelEntered.wait()

                await vm.triggerRender()
                #expect(vm.state.errorMessage == VikadoAppError.http(500, "Request failed.").localizedDescription)

                await gates.releaseAll()
                await cancelTask.value
                await gates.oldObserverDone.wait()

                #expect(vm.state.activeJob?.phase != .cancelled && vm.state.activeJob?.phase != .completed)
                #expect(vm.state.activeJob?.localDownloadReceipt == nil)
                #expect(vm.state.errorMessage == VikadoAppError.http(500, "Request failed.").localizedDescription)
                vm.detachObserver()
            }.value
        }
    }

    @MainActor
    private func makeH46ViewModel(port: Int, projectID: String, asset: VikadoAssetRef, gates: H46Gates) -> VikadoRenderViewModel {
        let client = VikadoRESTClient(endpoint: EngineEndpoint(base: URL(string: "http://localhost:\(port)")!))
        let model = VikadoRenderViewModel(client: client, projectID: projectID, projectName: projectID, assets: [asset])
        model.onObserverFinished = { finishedID in
            if finishedID == "job-A" {
                Task { await gates.oldObserverDone.open() }
            }
        }
        return model
    }

    private func makeH46Router(gates: H46Gates, failJobB: Bool) -> Router<BasicRequestContext> {
        let mp4 = makeValidMP4Bytes(payload: [0x55, 0x66, 0x77, 0x88])
        let sha = CanonicalManifestDigest.sha256Hex(of: mp4)
        let owner = VikadoJobOwner(accountID: "acct", sessionID: "sess", requestID: "req")
        let router = Router(context: BasicRequestContext.self)
        router.post("/api/v1/adapters/vikado/jobs/render") { _, _ in
            let idx = await gates.counter.next()
            if idx == 1 || !failJobB {
                let snap = VikadoAppJobSnapshot(jobID: idx == 1 ? "job-A" : "job-B", owner: owner, phase: .observeSSE, progress: 0.1)
                return Response(status: .accepted, body: .init(byteBuffer: ByteBuffer(bytes: try JSONEncoder().encode(snap))))
            }
            return Response(status: .internalServerError, body: .init(byteBuffer: ByteBuffer(string: "job-b-failed")))
        }
        router.delete("/api/v1/adapters/vikado/jobs/job-A") { _, _ in
            await gates.cancelEntered.open()
            await gates.releaseCancel.wait()
            let snap = VikadoAppJobSnapshot(jobID: "job-A", owner: owner, phase: .cancelled, progress: 0.1)
            return Response(status: .ok, body: .init(byteBuffer: ByteBuffer(bytes: try JSONEncoder().encode(snap))))
        }
        router.get("/api/v1/adapters/vikado/jobs/job-A/events") { _, _ in
            let ev = VikadoAppProgressEvent(jobID: "job-A", phase: .verifiedDownload, progress: 1.0, message: nil, timestampMs: 1)
            let line = "data: \(String(decoding: try JSONEncoder().encode(ev), as: UTF8.self))\n\n"
            return Response(status: .ok, headers: [.contentType: "text/event-stream"], body: .init(byteBuffer: ByteBuffer(string: line)))
        }
        router.get("/api/v1/adapters/vikado/jobs/job-A/download") { _, _ in
            await gates.downloadEntered.open()
            await gates.releaseDownload.wait()
            return Response(status: .ok, headers: [HTTPField.Name("x-vikado-local-sha256")!: sha], body: .init(byteBuffer: ByteBuffer(bytes: mp4)))
        }
        router.get("/api/v1/adapters/vikado/jobs/job-B/events") { _, _ in
            let ev = VikadoAppProgressEvent(jobID: "job-B", phase: .observeSSE, progress: 0.42, message: nil, timestampMs: 2)
            let line = "data: \(String(decoding: try JSONEncoder().encode(ev), as: UTF8.self))\n\n"
            return Response(status: .ok, headers: [.contentType: "text/event-stream"], body: .init(byteBuffer: ByteBuffer(string: line)))
        }
        return router
    }
}

private struct H46Gates: Sendable {
    let cancelEntered = SignalGate()
    let releaseCancel = SignalGate()
    let downloadEntered = SignalGate()
    let releaseDownload = SignalGate()
    let oldObserverDone = SignalGate()
    let counter = H46Counter()

    func releaseAll() async {
        await withTaskCancellationShield {
            await releaseCancel.open()
            await releaseDownload.open()
        }
    }
}

private actor H46Counter {
    private var value = 0
    func next() -> Int { value += 1; return value }
}

@Suite("Vikado Wave 21 Polish Regressions (#1688)")
struct Vikado1688Wave21PolishTests {
    private func tempDir(_ label: String) -> URL {
        FileManager.default.temporaryDirectory
            .appending(path: "vikado-polish-\(label)-\(UUID().uuidString)", directoryHint: .isDirectory)
    }

    private func makeMinimalWAVBytes(sampleRate: UInt32 = 8000, frameCount: UInt32 = 2000) -> Data {
        func appendLE16(_ out: inout Data, _ v: UInt16) {
            out.append(UInt8(v & 0xFF)); out.append(UInt8((v >> 8) & 0xFF))
        }
        func appendLE32(_ out: inout Data, _ v: UInt32) {
            out.append(UInt8(v & 0xFF)); out.append(UInt8((v >> 8) & 0xFF))
            out.append(UInt8((v >> 16) & 0xFF)); out.append(UInt8((v >> 24) & 0xFF))
        }
        let dataSize = frameCount * 2
        var wav = Data()
        wav.append(Data("RIFF".utf8)); appendLE32(&wav, 36 + dataSize); wav.append(Data("WAVE".utf8))
        wav.append(Data("fmt ".utf8)); appendLE32(&wav, 16); appendLE16(&wav, 1); appendLE16(&wav, 1)
        appendLE32(&wav, sampleRate); appendLE32(&wav, sampleRate * 2); appendLE16(&wav, 2); appendLE16(&wav, 16)
        wav.append(Data("data".utf8)); appendLE32(&wav, dataSize); wav.append(Data(count: Int(dataSize)))
        return wav
    }

    @Test("C9: non-finite and out-of-range progress rejected on decode, clamped and monotonic on broadcast, safePercent never traps")
    func c9ProgressValidationClampingAndMonotonic() async throws {
        for bad in ["1e20", "-0.1", "1.5", "null"] {
            let payload = Data("{\"job_id\":\"j1\",\"status\":\"rendering\",\"progress\":\(bad)}".utf8)
            #expect(URLSessionVikadoTransport.decodeRemoteStatus(from: payload, expectedJobID: "j1") == nil)
            #expect(throws: VikadoError.self) {
                _ = try URLSessionVikadoTransport.decodeSSEEvent(payload, expectedJobID: "j1")
            }
        }
        #expect(VikadoRenderSheet.safePercent(.nan) == 0)
        #expect(VikadoRenderSheet.safePercent(.infinity) == 0)
        #expect(VikadoRenderSheet.safePercent(-1.0) == 0)
        #expect(VikadoRenderSheet.safePercent(1e20) == 100)
        #expect(VikadoRenderSheet.safePercent(0.556) == 56)

        let staging = tempDir("c9")
        defer { try? FileManager.default.removeItem(at: staging) }
        let transport = MockVikadoTransport()
        await transport.setRemoteJobPhase("rendering")
        let actor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: transport,
            recovery: VikadoRecoveryPolicy(pollDelay: { _ in })
        )
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-c9", name: "C9", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-c9", sessionID: "sess-c9", requestID: "req-c9")
        let sub = try await actor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        let stream = try await actor.subscribe(jobID: sub.jobID, accountID: owner.accountID)
        var iter = stream.makeAsyncIterator()
        _ = await iter.next()

        await actor.applyRemoteEvent(jobID: sub.jobID, event: VikadoProgressEvent(jobID: sub.jobID, phase: .observeSSE, progress: 0.8))
        let first = await iter.next()
        #expect(first?.progress == 0.8)

        await actor.applyRemoteEvent(jobID: sub.jobID, event: VikadoProgressEvent(jobID: sub.jobID, phase: .observeSSE, progress: 0.3))
        let regressed = await iter.next()
        #expect(regressed?.progress == 0.8)

        await actor.applyRemoteEvent(jobID: sub.jobID, event: VikadoProgressEvent(jobID: sub.jobID, phase: .observeSSE, progress: .nan))
        let afterNaN = await iter.next()
        #expect(afterNaN?.progress == 0.8)

        await actor.applyRemoteEvent(jobID: sub.jobID, event: VikadoProgressEvent(jobID: sub.jobID, phase: .failed, progress: 1e20, message: "err"))
        let failed = await iter.next()
        #expect(failed?.phase == .failed)
        #expect(failed?.progress == 1.0)
        #expect(await iter.next() == nil)
    }
}

extension Vikado1688Wave21PolishTests {
    @Test("H66: DELETE=204 returns cancelled, empty 200 returns unknown, jobStatus 404 throws notFound, and cancel+EOF+404 closes as cancelled")
    func h66Delete204AndEOF404Cancelled() async throws {
        let host = StubURLProtocol.host { req, _ in
            let method = req.httpMethod ?? "GET"
            let path = req.url?.path ?? ""
            if method == "DELETE", path == "/api/v1/jobs/j-204" { return (204, [:], Data()) }
            if method == "DELETE", path == "/api/v1/jobs/j-200" { return (200, [:], Data()) }
            if method == "GET", path == "/api/v1/jobs/j-404" { return (404, [:], Data()) }
            return (500, [:], Data())
        }
        let endpoint = VikadoEndpointPolicy.ValidatedEndpoint(baseURL: URL(string: "https://\(host)")!, isLoopback: false, redactedHost: host)
        let wire = URLSessionVikadoTransport(session: URLSession(configuration: StubURLProtocol.configuration))
        #expect(try await wire.cancelJob(endpoint: endpoint, auth: nil, jobID: "j-204").phase == "cancelled")
        #expect(try await wire.cancelJob(endpoint: endpoint, auth: nil, jobID: "j-200").phase == "unknown")
        do {
            _ = try await wire.jobStatus(endpoint: endpoint, auth: nil, jobID: "j-404")
            Issue.record("Expected VikadoError.notFound on HTTP 404")
        } catch let error {
            #expect(error == .notFound(jobID: "j-404"))
        }

        let staging = tempDir("h66")
        defer { try? FileManager.default.removeItem(at: staging) }
        let mock = MockVikadoTransport()
        await mock.setCancelReturnPhase("unknown")
        await mock.enqueueStatus(.failure(.notFound(jobID: "job-1")))
        let actor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: mock,
            cancelTimer: { _ in },
            recovery: VikadoRecoveryPolicy(pollDelay: { _ in })
        )
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-h66", name: "H66", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-66", sessionID: "sess-66", requestID: "req-66")
        let sub = try await actor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        let stream = try await actor.subscribe(jobID: sub.jobID, accountID: owner.accountID)
        var iter = stream.makeAsyncIterator()
        _ = await iter.next()

        let pending = try await actor.cancelJob(id: sub.jobID, accountID: owner.accountID, sessionID: owner.sessionID)
        #expect(pending.phase == .observeSSE)
        await mock.waitForEventStreamRegistration(jobID: sub.jobID)
        await mock.finishEvents(jobID: sub.jobID)
        let resolved = await iter.next()
        #expect(resolved?.phase == .cancelled)
        #expect(await iter.next() == nil)
    }

    @Test("H67: SSE EOF polls rendering->done deterministically and exhaustion ends observer without failing job")
    func h67EOFRecoveryPollingAndExhaustion() async throws {
        let staging = tempDir("h67")
        defer { try? FileManager.default.removeItem(at: staging) }
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-h67", name: "H67", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-67", sessionID: "sess-67", requestID: "req-67")

        let pollMock = MockVikadoTransport()
        await pollMock.enqueueStatus(.success(VikadoRemoteJobResponse(jobID: "job-1", phase: "rendering", progress: 0.4)))
        await pollMock.enqueueStatus(.success(VikadoRemoteJobResponse(jobID: "job-1", phase: "done", progress: 1.0)))
        let pollActor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: pollMock,
            recovery: VikadoRecoveryPolicy(maxAttempts: 3, pollDelay: { _ in })
        )
        let sub = try await pollActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        let stream = try await pollActor.subscribe(jobID: sub.jobID, accountID: owner.accountID)
        var iter = stream.makeAsyncIterator()
        _ = await iter.next()
        await pollMock.waitForEventStreamRegistration(jobID: sub.jobID)
        await pollMock.finishEvents(jobID: sub.jobID)
        let mid = await iter.next()
        #expect(mid?.phase == .observeSSE && mid?.progress == 0.4)
        let done = await iter.next()
        #expect(done?.phase == .verifiedDownload && done?.progress == 1.0)

        let exhaustMock = MockVikadoTransport()
        await exhaustMock.setRemoteJobPhase("rendering")
        let exhaustActor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: exhaustMock,
            recovery: VikadoRecoveryPolicy(maxAttempts: 2, pollDelay: { _ in })
        )
        let eSub = try await exhaustActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        let eStream = try await exhaustActor.subscribe(jobID: eSub.jobID, accountID: owner.accountID)
        var eIter = eStream.makeAsyncIterator()
        _ = await eIter.next()
        await exhaustMock.waitForEventStreamRegistration(jobID: eSub.jobID)
        await exhaustMock.finishEvents(jobID: eSub.jobID)
        var lastEvent: VikadoProgressEvent?
        while let ev = await eIter.next() { lastEvent = ev }
        #expect(lastEvent?.phase != .failed)
        #expect(await exhaustMock.count("jobStatus") == 2)
        let summaryAfter = try await exhaustActor.jobSummary(jobID: eSub.jobID, accountID: owner.accountID)
        #expect(summaryAfter.phase == .observeSSE)

        await exhaustMock.setRemoteJobPhase("done")
        let reconnected = try await exhaustActor.subscribe(jobID: eSub.jobID, accountID: owner.accountID)
        var rIter = reconnected.makeAsyncIterator()
        #expect(await rIter.next()?.phase == .observeSSE)
        await exhaustMock.waitForEventStreamRegistration(jobID: eSub.jobID, minCount: 2)
        await exhaustMock.finishEvents(jobID: eSub.jobID)
        #expect(await rIter.next()?.phase == .verifiedDownload)
        let (downloaded, receipt) = try await exhaustActor.downloadVerifiedOutput(jobID: eSub.jobID, accountID: owner.accountID)
        #expect(!downloaded.isEmpty && receipt.mp4HeaderVerified)
        #expect(await exhaustMock.count("createJob") == 1)
        #expect(await exhaustMock.count("downloadOutput") == 1)
    }
}

extension Vikado1688Wave21PolishTests {
    @Test("H68: CLI probes real WAV duration/audio, rejects unreadable media, and silent video keeps hasAudio=false")
    func h68ProbeMediaDurationAndAudio() async throws {
        let dir = tempDir("h68")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let wavURL = dir.appending(component: "tone.wav")
        try makeMinimalWAVBytes(sampleRate: 8000, frameCount: 2000).write(to: wavURL)
        let probed = try await MediaAdapterCommand.probeMediaMetadata(url: wavURL, kind: .audio)
        #expect(abs(probed.durationSeconds - 0.25) < 0.05)
        #expect(probed.hasAudio)

        let garbageURL = dir.appending(component: "broken.mp4")
        try Data("not-a-media-file".utf8).write(to: garbageURL)
        do {
            _ = try await MediaAdapterCommand.probeMediaMetadata(url: garbageURL, kind: .video)
            Issue.record("Expected error for unreadable video file")
        } catch {}

        let mp4 = makeValidMP4Bytes()
        let sha = CanonicalManifestDigest.sha256Hex(of: mp4)
        let silentRef = VikadoAssetRef(id: "v-silent", kind: .video, filename: "silent.mp4", sha256Hex: sha, byteCount: Int64(mp4.count), durationSeconds: 2.0).withAudio(false)
        let silentDoc = try VikadoProjectBuilder.buildProject(id: "p-silent", name: "Silent", assets: [silentRef])
        #expect(!silentDoc.renderOptions.includeAudio)
    }

    @Test("H69 & H15: lossless is rejected everywhere and offline export matches upstream envelope project JSON")
    func h69LosslessAndH15OfflineExport() async throws {
        let fixture = makeFixtureAsset()
        #expect(throws: VikadoError.self) {
            _ = try VikadoProjectBuilder.buildProject(id: "p-loss", name: "Lossless", quality: .lossless, assets: [fixture.ref])
        }
        let doc = try VikadoProjectBuilder.buildProject(id: "p-exp", name: "Export", quality: .high, assets: [fixture.ref], srtContent: "1\n00:00:00,000 --> 00:00:01,500\nHi\n")
        let losslessDoc = VikadoProjectDocument(
            id: "p-loss-raw", name: "Raw", assets: [fixture.ref], tracks: doc.tracks,
            options: VikadoDocumentOptions(renderOptions: VikadoRenderOptions(quality: .lossless))
        )
        #expect(throws: VikadoError.self) { _ = try VikadoProjectBuilder.exportLocalProjectJSON(losslessDoc) }
        #expect(throws: VikadoError.self) { _ = try VikadoProjectBuilder.encodeUpstreamRenderEnvelope(losslessDoc) }

        let mock = MockVikadoTransport()
        let actor = VikadoClientActor(transport: mock)
        let owner = VikadoJobOwner(accountID: "acct-l", sessionID: "sess-l", requestID: "req-l")
        await #expect(throws: VikadoError.self) {
            _ = try await actor.submitRender(project: losslessDoc, assets: [fixture.upload], owner: owner)
        }
        #expect(await mock.count("createJob") == 0)

        let offlineBytes = try VikadoProjectBuilder.exportLocalProjectJSON(doc)
        let envelopeBytes = try VikadoProjectBuilder.encodeUpstreamRenderEnvelope(doc)
        let offlineObj = try #require(JSONSerialization.jsonObject(with: offlineBytes) as? NSDictionary)
        let envObj = try #require(JSONSerialization.jsonObject(with: envelopeBytes) as? [String: Any])
        let envProject = try #require(envObj["project"] as? NSDictionary)
        #expect(offlineObj == envProject)
    }

    @Test("M6: control perform and SSE reader reject responses exceeding byte limits")
    func m6ControlAndSSEByteLimits() async throws {
        let oversizedControl = Data(repeating: 0x41, count: Int(URLSessionVikadoTransport.maxControlResponseBytes) + 1)
        let oversizedSSELine = Data(("data: " + String(repeating: "x", count: URLSessionVikadoTransport.maxSSELineBytes + 32) + "\n\n").utf8)
        let host = StubURLProtocol.host { req, _ in
            if req.url?.path == "/api/v1/version" {
                return (200, ["Content-Type": "text/plain"], oversizedControl)
            }
            if req.url?.path == "/api/v1/jobs/big/events" {
                return (200, ["Content-Type": "text/event-stream"], oversizedSSELine)
            }
            return (404, [:], Data())
        }
        let endpoint = VikadoEndpointPolicy.ValidatedEndpoint(baseURL: URL(string: "https://\(host)")!, isLoopback: false, redactedHost: host)
        let wire = URLSessionVikadoTransport(session: URLSession(configuration: StubURLProtocol.configuration))
        await #expect(throws: VikadoError.self) {
            _ = try await wire.version(endpoint: endpoint, auth: nil)
        }
        let stream = try await wire.jobEvents(endpoint: endpoint, auth: nil, jobID: "big")
        do {
            for try await _ in stream {}
            Issue.record("Expected SSE line limit error")
        } catch let error as VikadoError {
            #expect(error.httpStatusCode == 502)
        }
    }
}

private actor RecordedDuration {
    var value: Duration?
    func set(_ duration: Duration) { value = duration }
}

private actor ActorBox {
    var value: VikadoClientActor?
    func set(_ actor: VikadoClientActor) { value = actor }
}

private actor CapturedStream {
    var stream: AsyncStream<VikadoProgressEvent>?
    func set(_ value: AsyncStream<VikadoProgressEvent>) { stream = value }
}

private actor DownloadSlot {
    var count = 0
    func next() -> Int { count += 1; return count }
}

@Suite("Vikado Wave 21 Final Regressions (#1688)")
struct Vikado1688Wave21FinalTests {
    private func tempDir(_ label: String) -> URL {
        FileManager.default.temporaryDirectory
            .appending(path: "vikado-final-\(label)-\(UUID().uuidString)", directoryHint: .isDirectory)
    }

    @Test("H79: duplicate and blank createJob identifiers are rejected without replacing original owner or listeners")
    func h79DuplicateAndBlankJobIDRejected() async throws {
        let staging = tempDir("h79")
        defer { try? FileManager.default.removeItem(at: staging) }
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-h79", name: "H79", assets: [fixture.ref])
        let owner1 = VikadoJobOwner(accountID: "acct-1", sessionID: "sess-1", requestID: "req-1")
        let owner2 = VikadoJobOwner(accountID: "acct-2", sessionID: "sess-2", requestID: "req-2")
        let transport = MockVikadoTransport()
        await transport.setNextJobID("   ")
        let actor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: transport
        )
        await #expect(throws: VikadoError.self) {
            _ = try await actor.submitRender(project: doc, assets: [fixture.upload], owner: owner1)
        }
        #expect(await transport.count("uploadAsset") == 0)

        await transport.setNextJobID("dup-job-1")
        let first = try await actor.submitRender(project: doc, assets: [fixture.upload], owner: owner1)
        let listener = try await actor.subscribe(jobID: first.jobID, accountID: owner1.accountID)
        var iter = listener.makeAsyncIterator()
        #expect(await iter.next()?.jobID == "dup-job-1")
        await transport.waitForEventStreamRegistration(jobID: first.jobID)

        do {
            _ = try await actor.submitRender(project: doc, assets: [fixture.upload], owner: owner2)
            Issue.record("Expected duplicate jobID rejection")
        } catch let error {
            #expect(error.httpStatusCode == 409)
        }
        #expect(await transport.count("uploadAsset") == 1)
        #expect(await transport.count("startRender") == 1)
        let firstSummary = try await actor.jobSummary(jobID: first.jobID, accountID: owner1.accountID)
        #expect(firstSummary.accountID == owner1.accountID && firstSummary.sessionID == owner1.sessionID)
        await #expect(throws: VikadoError.self) {
            _ = try await actor.jobSummary(jobID: first.jobID, accountID: owner2.accountID)
        }
        await #expect(throws: VikadoError.self) {
            _ = try await actor.cancelJob(id: first.jobID, accountID: owner2.accountID, sessionID: owner2.sessionID)
        }
        await transport.emitEvent(
            jobID: first.jobID,
            event: VikadoProgressEvent(jobID: first.jobID, phase: .observeSSE, progress: 0.65)
        )
        #expect(await iter.next()?.progress == 0.65)
        let cancelled = try await actor.cancelJob(id: first.jobID, accountID: owner1.accountID, sessionID: owner1.sessionID)
        #expect(cancelled.phase == .cancelled)
        #expect(await iter.next()?.phase == .cancelled)
    }

    @Test("H81: event pump delivers identical ordered events whether producer emits before or after registration")
    func h81EventPumpRegistrationBothOrders() async throws {
        let staging = tempDir("h81")
        defer { try? FileManager.default.removeItem(at: staging) }
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-h81", name: "H81", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-81", sessionID: "sess-81", requestID: "req-81")
        let events = [
            VikadoProgressEvent(jobID: "job-81", phase: .observeSSE, progress: 0.35),
            VikadoProgressEvent(jobID: "job-81", phase: .observeSSE, progress: 0.75),
        ]

        for emitBefore in [true, false] {
            let transport = MockVikadoTransport()
            await transport.setNextJobID("job-81")
            await transport.setRemoteJobPhase("done")
            let captured = CapturedStream()
            let actorBox = ActorBox()
            let actor = VikadoClientActor(
                config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
                transport: transport,
                onPhaseHook: { phase, jobID in
                    if emitBefore, phase == .uploadAssets, let target = await actorBox.value {
                        if let early = try? await target.subscribe(jobID: jobID, accountID: owner.accountID) {
                            await captured.set(early)
                        }
                    }
                },
                recovery: VikadoRecoveryPolicy(maxAttempts: 2, pollDelay: { _ in })
            )
            await actorBox.set(actor)
            if emitBefore {
                for ev in events { await transport.emitEvent(jobID: "job-81", event: ev) }
                await transport.finishEvents(jobID: "job-81")
            }
            let sub = try await actor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
            let stream: AsyncStream<VikadoProgressEvent>
            if emitBefore {
                stream = try #require(await captured.stream)
            } else {
                stream = try await actor.subscribe(jobID: sub.jobID, accountID: owner.accountID)
            }
            var iter = stream.makeAsyncIterator()
            _ = await iter.next()
            if !emitBefore {
                await transport.waitForEventStreamRegistration(jobID: "job-81")
                for ev in events { await transport.emitEvent(jobID: "job-81", event: ev) }
                await transport.finishEvents(jobID: "job-81")
            }
            var received: [(VikadoJobPhase, Double)] = []
            while let ev = await iter.next() {
                received.append((ev.phase, ev.progress))
                if ev.phase == .verifiedDownload { break }
            }
            #expect(received.count == 3)
            #expect(received[0] == (.observeSSE, 0.35))
            #expect(received[1] == (.observeSSE, 0.75))
            #expect(received[2] == (.verifiedDownload, 1.0))
        }
    }
}

extension Vikado1688Wave21FinalTests {
    @Test("H80: two concurrent downloads preserve winner receipt and staged bytes without overwriting")
    func h80ConcurrentDownloadsPreserveWinner() async throws {
        let staging = tempDir("h80")
        defer { try? FileManager.default.removeItem(at: staging) }
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-h80", name: "H80", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-80", sessionID: "sess-80", requestID: "req-80")
        let mp4First = makeValidMP4Bytes(payload: [0x11, 0x22, 0x33, 0x44])
        let mp4Second = makeValidMP4Bytes(payload: [0xAA, 0xBB, 0xCC, 0xDD])
        let firstEntered = SignalGate()
        let secondEntered = SignalGate()
        let releaseFirst = SignalGate()
        let releaseSecond = SignalGate()
        let slot = DownloadSlot()

        let transport = MockVikadoTransport()
        await transport.setDownloadHandler { jobID in
            let idx = await slot.next()
            if idx == 1 {
                await firstEntered.open()
                await releaseFirst.wait()
                return VikadoDownloadPayload(jobID: jobID, data: mp4First)
            }
            await secondEntered.open()
            await releaseSecond.wait()
            return VikadoDownloadPayload(jobID: jobID, data: mp4Second)
        }
        let actor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
            transport: transport
        )
        let sub = try await actor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        let task1 = Task { try await actor.downloadVerifiedOutput(jobID: sub.jobID, accountID: owner.accountID) }
        await firstEntered.wait()
        let task2 = Task { try await actor.downloadVerifiedOutput(jobID: sub.jobID, accountID: owner.accountID) }
        await secondEntered.wait()
        await releaseFirst.open()
        let res1 = try await task1.value
        await releaseSecond.open()
        let res2 = try await task2.value
        let diskURL = staging.appending(component: "\(CanonicalManifestDigest.sha256Hex(of: Data(sub.jobID.utf8))).mp4")
        let diskBytes = try Data(contentsOf: diskURL)
        #expect(res1.data == mp4First && res2.data == mp4First && diskBytes == mp4First)
        #expect(res1.receipt == res2.receipt)
        await #expect(throws: VikadoError.self) {
            _ = try await actor.downloadVerifiedOutput(
                jobID: sub.jobID,
                accountID: owner.accountID,
                trustedManifest: VikadoTrustedManifest(
                    expectedSHA256: CanonicalManifestDigest.sha256Hex(of: mp4Second),
                    expectedByteCount: Int64(mp4Second.count)
                )
            )
        }
        #expect(try Data(contentsOf: diskURL) == mp4First)
    }

    @Test("H80: download rejects late commit and writes no staged file when cancelled or revoked during await")
    func h80DownloadRejectsCancelAndRevokeDuringAwait() async throws {
        let staging = tempDir("h80-guard")
        defer { try? FileManager.default.removeItem(at: staging) }
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-h80g", name: "H80G", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-80g", sessionID: "sess-80g", requestID: "req-80g")
        let mp4First = makeValidMP4Bytes(payload: [0x11, 0x22, 0x33, 0x44])
        let neverTimer: @Sendable (Duration) async throws -> Void = { _ in
            let s = AsyncStream<Void>.makeStream()
            for await _ in s.stream {}
        }
        let instantTimer: @Sendable (Duration) async throws -> Void = { _ in }

        for scenario in ["cancel-confirmed", "cancel-timeout", "revoke"] {
            let gEntered = SignalGate()
            let gRelease = SignalGate()
            let gTransport = MockVikadoTransport()
            let gID = "job-\(scenario)"
            await gTransport.setNextJobID(gID)
            if scenario == "cancel-timeout" { await gTransport.setCancelReturnPhase("unknown") }
            await gTransport.setDownloadHandler { jobID in
                await gEntered.open()
                await gRelease.wait()
                return VikadoDownloadPayload(jobID: jobID, data: mp4First)
            }
            let gActor = VikadoClientActor(
                config: VikadoConfig(defaults: VikadoConfigDefaults(stagingDirectory: staging)),
                transport: gTransport,
                cancelTimer: scenario == "cancel-timeout" ? instantTimer : neverTimer
            )
            _ = try await gActor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
            let dlTask = Task { try await gActor.downloadVerifiedOutput(jobID: gID, accountID: owner.accountID) }
            await gEntered.wait()
            if scenario == "revoke" {
                await gActor.revokePrincipal(owner.accountID)
            } else {
                _ = try await gActor.cancelJob(id: gID, accountID: owner.accountID, sessionID: owner.sessionID)
            }
            await gRelease.open()
            do {
                _ = try await dlTask.value
                Issue.record("Expected error for \(scenario) during download await")
            } catch let error as VikadoError {
                #expect(error.httpStatusCode == (scenario == "revoke" ? 403 : 409))
            }
            #expect(!FileManager.default.fileExists(atPath: staging.appending(component: "\(CanonicalManifestDigest.sha256Hex(of: Data(gID.utf8))).mp4").path))
        }
    }

    @Test("H82: non-finite cancelTimeoutSeconds falls back to default and never traps Duration conversion")
    func h82NonFiniteCancelTimeoutNeverTraps() async throws {
        for bad in [Double.nan, .infinity, -.infinity] {
            let defaults = VikadoConfigDefaults(cancelTimeoutSeconds: bad)
            #expect(defaults.cancelTimeoutSeconds == VikadoConfig.defaultCancelTimeoutSeconds)
        }
        let recorded = RecordedDuration()
        let cancelGate = SignalGate()
        defer {
            await withTaskCancellationShield {
                await cancelGate.open()
            }
        }
        let transport = MockVikadoTransport()
        await transport.setCancelHandler { (jobID: String) async throws(VikadoError) -> VikadoRemoteJobResponse in
            await withTaskCancellationHandler {
                await cancelGate.wait()
            } onCancel: {
                Task { await cancelGate.open() }
            }
            if Task.isCancelled { throw .cancelled }
            return VikadoRemoteJobResponse(jobID: jobID, phase: "cancelled", progress: 0.2)
        }
        let actor = VikadoClientActor(
            config: VikadoConfig(defaults: VikadoConfigDefaults(cancelTimeoutSeconds: .nan)),
            transport: transport,
            cancelTimer: { duration in
                await recorded.set(duration)
            }
        )
        let fixture = makeFixtureAsset()
        let doc = try VikadoProjectBuilder.buildProject(id: "p-h82", name: "H82", assets: [fixture.ref])
        let owner = VikadoJobOwner(accountID: "acct-82", sessionID: "sess-82", requestID: "req-82")
        let sub = try await actor.submitRender(project: doc, assets: [fixture.upload], owner: owner)
        let cancelled = try await actor.cancelJob(id: sub.jobID, accountID: owner.accountID, sessionID: owner.sessionID)
        #expect(cancelled.phase == .observeSSE)
        #expect(await recorded.value == .milliseconds(5000))
    }
}

extension Vikado1688Wave21FinalTests {
    @Test("H95: VikadoRESTClient SSE preserves 401 unauthorized and 403 forbidden status")
    func h95SSEPreservesAuthErrors() async throws {
        let host = StubURLProtocol.host { req, _ in
            switch req.url?.path ?? "" {
            case "/api/v1/adapters/vikado/jobs/j401/events":
                (401, ["Content-Type": "text/plain"], Data("unauthorized".utf8))
            case "/api/v1/adapters/vikado/jobs/j403/events":
                (403, ["Content-Type": "text/plain"], Data("revoked".utf8))
            default:
                (404, [:], Data())
            }
        }
        let stubClient = VikadoRESTClient(
            endpoint: EngineEndpoint(base: URL(string: "https://\(host)")!),
            session: URLSession(configuration: StubURLProtocol.configuration),
            maxControlBytes: 64
        )
        do {
            for try await _ in stubClient.events(id: "j401") {}
            Issue.record("Expected unauthorized error on SSE 401")
        } catch let error as VikadoAppError {
            #expect(error == .unauthorized)
        }
        do {
            for try await _ in stubClient.events(id: "j403") {}
            Issue.record("Expected forbidden error on SSE 403")
        } catch let error as VikadoAppError {
            #expect(error == .forbidden("revoked"))
        }
    }

    @Test("H95: SSE 401/403 clears auth state without remote cancel and blocks late stale status")
    @MainActor
    func h95SSEAuthLossClearsStateAndBlocksLateStatus() async throws {
        for statusCode in [401, 403] {
            try await assertH95AuthLoss(statusCode: statusCode)
        }
    }

    @MainActor
    private func assertH95AuthLoss(statusCode: Int) async throws {
        let fixture = makeFixtureAsset()
        let gates = H95Gates()
        let owner = VikadoJobOwner(accountID: "acct", sessionID: "sess", requestID: "req")
        let router = makeH95Router(owner: owner, statusCode: statusCode, gates: gates)
        try await Application(router: router, server: BasaltHTTPServer.http1(), configuration: .init(address: .hostname("127.0.0.1", port: 0))).test(.live) { live in
            let port = try #require(live.port)
            await Task { @MainActor in
                defer { await withTaskCancellationShield { await gates.releaseStatus.open(); await gates.releaseSSE.open() } }
                let client = VikadoRESTClient(endpoint: EngineEndpoint(base: URL(string: "http://localhost:\(port)")!))
                let observerDone = SignalGate()
                let vm = makeSeededH95ViewModel(client: client, asset: fixture.ref, observerDone: observerDone)
                await vm.triggerRender()
                await gates.sseEntered.wait()
                let statusTask = Task { @MainActor in await vm.refreshStatus() }
                await gates.statusEntered.wait()
                await gates.releaseSSE.open()
                await observerDone.wait()
                await gates.releaseStatus.open()
                await statusTask.value
                #expect(vm.state.status == nil)
                #expect(vm.state.activeJob == nil)
                #expect(vm.state.confirmedPostizConsent == nil)
                #expect(!vm.state.postizConfirmedByUser)
                #expect(vm.state.errorMessage != nil)
                #expect(await gates.cancelCounter.next() == 1)
            }.value
        }
    }

    @MainActor
    private func makeSeededH95ViewModel(
        client: VikadoRESTClient,
        asset: VikadoAssetRef,
        observerDone: SignalGate
    ) -> VikadoRenderViewModel {
        let model = VikadoRenderViewModel(client: client, projectID: "p-h95", projectName: "H95", assets: [asset])
        model.state.status = VikadoAppStatus(configured: true, reachable: true, compatible: true, redactedHost: "localhost")
        model.state.postizConfirmedByUser = true
        model.state.confirmedPostizConsent = VikadoToPostizConsent(
            vikadoJobID: "job-auth", artifactSHA256: String(repeating: "a", count: 64),
            postizIntegrationIDs: ["int-1"], mode: .draft, confirmedByUser: true, confirmedAtMs: 1
        )
        model.onObserverFinished = { _ in Task { await observerDone.open() } }
        return model
    }

    private func makeH95Router(
        owner: VikadoJobOwner,
        statusCode: Int,
        gates: H95Gates
    ) -> Router<BasicRequestContext> {
        let router = Router(context: BasicRequestContext.self)
        router.get("/api/v1/adapters/vikado/status") { _, _ in
            await gates.statusEntered.open()
            await gates.releaseStatus.wait()
            let okStatus = VikadoAppStatus(configured: true, reachable: true, compatible: true, redactedHost: "localhost")
            return Response(status: .ok, body: .init(byteBuffer: ByteBuffer(bytes: try JSONEncoder().encode(okStatus))))
        }
        router.post("/api/v1/adapters/vikado/jobs/render") { _, _ in
            let receipt = VikadoLocalDownloadReceipt(
                jobID: "job-auth", byteCount: 16, localSHA256: String(repeating: "a", count: 64),
                mp4HeaderVerified: true, manifestVerification: .notProvidedByServer
            )
            let snap = VikadoAppJobSnapshot(
                jobID: "job-auth", owner: owner, phase: .observeSSE, progress: 0.5,
                artifacts: VikadoJobArtifacts(localDownloadReceipt: receipt)
            )
            return Response(status: .accepted, body: .init(byteBuffer: ByteBuffer(bytes: try JSONEncoder().encode(snap))))
        }
        router.get("/api/v1/adapters/vikado/jobs/job-auth/events") { _, _ in
            await gates.sseEntered.open()
            await gates.releaseSSE.wait()
            return Response(status: .init(code: statusCode), body: .init(byteBuffer: ByteBuffer(string: "denied")))
        }
        router.delete("/api/v1/adapters/vikado/jobs/job-auth") { _, _ in
            _ = await gates.cancelCounter.next()
            return Response(status: .ok)
        }
        return router
    }
}

private struct H95Gates: Sendable {
    let statusEntered = SignalGate()
    let releaseStatus = SignalGate()
    let sseEntered = SignalGate()
    let releaseSSE = SignalGate()
    let cancelCounter = H46Counter()
}

extension Vikado1688Wave21FinalTests {
    @Test("M33: SSEParser bounds lines and multi-line events, VikadoRESTClient and ProObservabilityClient reject flooding, and slow consumer keeps newest events")
    func m33BoundedSSEEventsAndSlowConsumer() async throws {
        var tight = SSEParser(maxLineBytes: 32, maxEventBytes: 64, maxDataLines: 4)
        #expect(throws: SSEParserError.tooManyDataLines) {
            _ = try tight.feedBounded(Array(String(repeating: "data: a\n", count: 5).utf8))
        }
        #expect(throws: SSEParserError.eventTooLarge) {
            let threeLines = "data: " + String(repeating: "b", count: 25) + "\n"
            _ = try tight.feedBounded(Array(String(repeating: threeLines, count: 3).utf8))
        }
        #expect(throws: SSEParserError.lineTooLong) {
            _ = try tight.feedBounded(Array(("data: " + String(repeating: "c", count: 40) + "\n").utf8))
        }
        var tolerant = SSEParser(maxLineBytes: 32, maxEventBytes: 64, maxDataLines: 4)
        let recovered = tolerant.feed(Array((String(repeating: "data: x\n", count: 5) + "\ndata: ok\n\n").utf8))
        #expect(recovered == [SSEEvent(data: "ok")])

        let floodedSSE = Data((String(repeating: "data: 1\n", count: VikadoRESTClient.defaultMaxSSEDataLines + 2) + "\n").utf8)
        let manyEvents = (0 ..< 80).compactMap { idx -> String? in
            let ev = VikadoAppProgressEvent(jobID: "slow", phase: .observeSSE, progress: Double(idx) / 80.0, message: "m\(idx)", timestampMs: Int64(idx))
            guard let json = try? JSONEncoder().encode(ev) else { return nil }
            return "data: \(String(decoding: json, as: UTF8.self))\n\n"
        }.joined()
        let host = StubURLProtocol.host { req, _ in
            switch req.url?.path ?? "" {
            case "/api/v1/adapters/vikado/jobs/flood/events", "/admin/api/pro/observability/stream":
                (200, ["Content-Type": "text/event-stream", "Cache-Control": "no-store"], floodedSSE)
            case "/api/v1/adapters/vikado/jobs/slow/events":
                (200, ["Content-Type": "text/event-stream"], Data(manyEvents.utf8))
            default:
                (404, [:], Data())
            }
        }
        let session = URLSession(configuration: StubURLProtocol.configuration)
        let endpoint = EngineEndpoint(base: URL(string: "https://\(host)")!, token: "admin-tok")
        let vikadoClient = VikadoRESTClient(endpoint: endpoint, session: session)
        do {
            for try await _ in vikadoClient.events(id: "flood") {}
            Issue.record("Expected Vikado SSE multi-line cap failure")
        } catch let error as VikadoAppError {
            #expect(error == .invalidResponse)
        }

        let proRouter = Router(context: BasicRequestContext.self)
        proRouter.get("/admin/api/pro/observability/stream") { _, _ in
            Response(
                status: .ok,
                headers: [.contentType: "text/event-stream", .cacheControl: "no-store"],
                body: .init(byteBuffer: ByteBuffer(bytes: floodedSSE))
            )
        }
        try await Application(router: proRouter, server: BasaltHTTPServer.http1(), configuration: .init(address: .hostname("127.0.0.1", port: 0))).test(.live) { live in
            let port = try #require(live.port)
            let proClient = ProObservabilityClient.http(EngineEndpoint(base: URL(string: "http://localhost:\(port)")!, token: "admin-tok"))
            do {
                for try await _ in proClient.read.streamEvents("m") {}
                Issue.record("Expected ProObservability SSE multi-line cap failure")
            } catch let error as ProObservabilityClientError {
                #expect(error == .malformed)
            }
        }

        let producerDone = SignalGate()
        let slowReq = endpoint.request("api/v1/adapters/vikado/jobs/slow/events", method: "GET", body: nil)
        let slowStream = VikadoRESTClient.streamEvents(from: slowReq, session: session, maxControlBytes: 1024) {
            Task { await producerDone.open() }
        }
        await producerDone.wait()
        var received: [VikadoAppProgressEvent] = []
        for try await event in slowStream { received.append(event) }
        #expect(received.count == VikadoRESTClient.defaultMaxSSEQueueDepth)
        #expect(received.first?.timestampMs == Int64(80 - VikadoRESTClient.defaultMaxSSEQueueDepth))
        #expect(received.last?.timestampMs == 79)
    }

    @Test("M34: VikadoRESTClient enforces separate byte budgets for JSON control/error payloads and MP4 downloads")
    func m34SeparateControlAndDownloadBudgets() async throws {
        let validMP4 = makeValidMP4Bytes(payload: Array(repeating: 0x42, count: 128))
        let oversizedMP4 = makeValidMP4Bytes(payload: Array(repeating: 0x43, count: 600))
        let host = StubURLProtocol.host { req, _ in
            switch req.url?.path ?? "" {
            case "/api/v1/adapters/vikado/status":
                (200, ["Content-Type": "application/json"], Data(repeating: 0x7B, count: 128))
            case "/api/v1/adapters/vikado/jobs/err/download":
                (500, ["Content-Type": "text/plain"], Data(repeating: 0x45, count: 128))
            case "/api/v1/adapters/vikado/jobs/ok/download":
                (200, ["Content-Type": "video/mp4"], validMP4)
            case "/api/v1/adapters/vikado/jobs/big/download":
                (200, ["Content-Type": "video/mp4"], oversizedMP4)
            default:
                (404, [:], Data())
            }
        }
        let client = VikadoRESTClient(
            endpoint: EngineEndpoint(base: URL(string: "https://\(host)")!),
            session: URLSession(configuration: StubURLProtocol.configuration),
            maxControlBytes: 64,
            maxDownloadBytes: 512
        )
        do {
            _ = try await client.status()
            Issue.record("Expected control byte budget error")
        } catch let error {
            #expect(error == .invalidResponse)
        }
        do {
            _ = try await client.download(id: "err")
            Issue.record("Expected error body byte budget error")
        } catch let error {
            #expect(error == .invalidResponse)
        }
        let ok = try await client.download(id: "ok")
        #expect(ok.data == validMP4 && ok.mp4HeaderVerified)
        do {
            _ = try await client.download(id: "big")
            Issue.record("Expected MP4 download byte budget error")
        } catch let error {
            if case .integrityMismatch = error {} else {
                Issue.record("Expected integrityMismatch on oversized MP4, got \(error)")
            }
        }
    }

    @Test("M35: local export leaves localExportSHA256 unchanged on cancel, write error, and mismatch until verified write succeeds")
    @MainActor
    func m35LocalExportCommitsOnlyAfterVerifiedWrite() throws {
        let dir = tempDir("m35")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let targetURL = dir.appending(component: "project.vikado.json")
        let fixture = makeFixtureAsset()
        let vm = VikadoRenderViewModel(client: nil, projectID: "p-m35", projectName: "M35", assets: [fixture.ref])

        vm.exportProjectLocally(pickDestination: { _ in nil }, writeAndRead: { data, _ in data })
        #expect(vm.state.localExportSHA256 == nil && vm.state.localExportedJSON == nil)

        struct WriteFailure: LocalizedError { var errorDescription: String? { "disk full" } }
        vm.exportProjectLocally(pickDestination: { _ in targetURL }, writeAndRead: { _, _ in throw WriteFailure() })
        #expect(vm.state.localExportSHA256 == nil && vm.state.localExportedJSON == nil)
        #expect(vm.state.errorMessage == "disk full")

        vm.exportProjectLocally(pickDestination: { _ in targetURL }, writeAndRead: { _, _ in Data("corrupted".utf8) })
        #expect(vm.state.localExportSHA256 == nil && vm.state.localExportedJSON == nil)
        #expect(vm.state.errorMessage == "Export verification failed")

        var expectedWritten = Data()
        vm.exportProjectLocally(pickDestination: { _ in targetURL }, writeAndRead: { data, url in
            try PosixIO.writeAtomic(data: data, to: url)
            let readBack = try PosixIO.readRegularFile(path: url.path, maxBytes: max(1, data.count))
            expectedWritten = readBack
            return readBack
        })
        let expectedSHA = CanonicalManifestDigest.sha256Hex(of: expectedWritten)
        #expect(vm.state.localExportSHA256 == expectedSHA)
        #expect(vm.state.localExportedJSON == String(decoding: expectedWritten, as: UTF8.self))
        #expect(vm.state.errorMessage == nil)

        vm.exportProjectLocally(pickDestination: { _ in nil }, writeAndRead: { data, _ in data })
        #expect(vm.state.localExportSHA256 == expectedSHA)
    }
}

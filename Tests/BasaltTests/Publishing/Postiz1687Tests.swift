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
import Synchronization
import Testing

private actor RecordingPostizTransport: PostizHTTPTransport {
    struct RecordedCall: Sendable {
        let method: String
        let path: String
        let queryItems: [URLQueryItem]
        let baseURL: URL
        let apiKey: String
        let headers: [String: String]
        let body: Data?
    }

    private(set) var calls: [RecordedCall] = []
    private var handler: @Sendable (PostizHTTPRequest, Int) async throws -> PostizHTTPResponse

    init(handler: @escaping @Sendable (PostizHTTPRequest, Int) async throws -> PostizHTTPResponse) {
        self.handler = handler
    }

    func send(_ request: PostizHTTPRequest, pinnedBaseURL: URL, apiKey: String) async throws -> PostizHTTPResponse {
        let index = calls.count
        calls.append(RecordedCall(
            method: request.method,
            path: request.path,
            queryItems: request.queryItems,
            baseURL: pinnedBaseURL,
            apiKey: apiKey,
            headers: request.headers,
            body: request.body
        ))
        return try await handler(request, index)
    }

    func count() -> Int { calls.count }
    func postCount() -> Int { calls.filter { $0.method == "POST" }.count }
    func recordedCalls() -> [RecordedCall] { calls }
}

private actor AsyncGate {
    private var enteredWaiter: CheckedContinuation<Void, Never>?
    private var releaseWaiter: CheckedContinuation<Void, Never>?
    private var didEnter = false
    private var didRelease = false

    func arriveAndWait() async {
        didEnter = true
        enteredWaiter?.resume()
        enteredWaiter = nil
        if didRelease { return }
        await withCheckedContinuation { continuation in
            releaseWaiter = continuation
        }
    }

    func waitForArrival() async {
        if didEnter { return }
        await withCheckedContinuation { continuation in
            enteredWaiter = continuation
        }
    }

    func release() {
        didEnter = true
        didRelease = true
        enteredWaiter?.resume()
        enteredWaiter = nil
        releaseWaiter?.resume()
        releaseWaiter = nil
    }
}

private final class FailingAppendLedger: PostizLedgerPersistence, Sendable {
    private let backing: FilePostizLedgerStore
    private let failOnAppendNumber: Int
    private let writes: Atomic<Int>

    init(url: URL, failOnAppendNumber: Int) {
        self.backing = FilePostizLedgerStore(url: url)
        self.failOnAppendNumber = failOnAppendNumber
        self.writes = Atomic(0)
    }

    func loadAll() throws(PostizError) -> [PostizReservationRecord] {
        try backing.loadAll()
    }

    func append(_ record: PostizReservationRecord) throws(PostizError) {
        let next = writes.add(1, ordering: .relaxed).newValue
        if next == failOnAppendNumber {
            throw .storageFailure(redactedCode: "injected_write_failure")
        }
        try backing.append(record)
    }
}

@Suite("Postiz #1687 Value Core, Provider Settings, CLI & AppCore")
struct Postiz1687CoreTests {
    private static func platformOptions(_ ids: [String]) -> PostizPublishOptions {
        var map: [String: PostizProviderSettings] = [:]
        for id in ids { map[id] = .telegram }
        return PostizPublishOptions(providerSettings: map)
    }

    @Test("Default mode is draft and reasoning/control tokens are stripped safely including Unicode")
    func draftDefaultAndSanitizer() throws {
        let req = PostizPublishRequest(
            integrationIDs: ["int-b", "int-a", "int-a"],
            text: "<think>hidden İ chain</think><|channel>meta|>İstanbul release!<think>unclosed",
            options: Self.platformOptions(["int-a", "int-b"])
        )
        #expect(req.mode == .draft)
        let prepared = try PostizPayloadBuilder.prepare(req, pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
        #expect(prepared.integrationIDs == ["int-a", "int-b"])
        #expect(prepared.segments.count == 1)
        #expect(prepared.segments[0].content == "İstanbul release!")
    }

    @Test("All Postiz provider settings encode __type and validate constraints")
    func providerSettingsSchemas() throws {
        let cases: [PostizProviderSettings] = [
            .linkedin(postAsImagesCarousel: true, carouselName: "Deck", url: "https://example.com"),
            .linkedinPage(postAsImagesCarousel: false, carouselName: nil, url: nil),
            .x(whoCanReplyPost: "everyone", community: nil, madeWithAI: true, paidPartnership: false),
            .telegram,
            .bluesky,
            .youtube(title: "Basalt Release", visibility: "unlisted", selfDeclaredMadeForKids: "no", tags: ["mlx"], madeWithAI: true),
            .instagram(postType: "post", madeWithAI: false, collaborators: ["basalt"]),
            .tiktok(
                privacyLevel: "PUBLIC_TO_EVERYONE",
                contentPostingMethod: "DIRECT_POST",
                duet: true,
                stitch: true,
                comment: true,
                autoAddMusic: false,
                brandContentToggle: false,
                brandOrganicToggle: false,
                videoMadeWithAI: true
            ),
            .generic(type: "mastodon", extra: ["visibility": "public"]),
        ]
        for item in cases {
            try item.validate()
            let data = try JSONEncoder().encode(item)
            let obj = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
            #expect(obj["__type"] as? String == item.providerType)
            let decoded = try JSONDecoder().decode(PostizProviderSettings.self, from: data)
            #expect(decoded == item)
        }
        #expect(throws: PostizError.invalidRequest(reason: "youtube title must be 2 to 100 characters")) {
            try PostizProviderSettings.youtube(title: "X", visibility: "public", selfDeclaredMadeForKids: "no", tags: nil, madeWithAI: nil).validate()
        }
    }

    @Test("Endpoint policy enforces pinned origins, SSRF blocks, and cross-origin redirect credential stripping")
    func endpointPolicyAndRedirects() throws {
        let cloud = try PostizEndpointPolicy.validatePinnedBaseURL("https://api.postiz.com/public/v1")
        #expect(PostizEndpointPolicy.redactedHostDisplay(cloud) == "https://api.postiz.com")
        _ = try PostizEndpointPolicy.validatePinnedBaseURL("http://localhost:4007/api/public/v1")
        _ = try PostizEndpointPolicy.validatePinnedBaseURL("http://127.0.0.1:4007/api/public/v1")
        let blocked = [
            "file:///etc/passwd",
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.1/api",
            "https://172.16.5.4/api",
            "https://192.168.1.5/api",
            "https://[fc00::1]/api",
            "https://[fe80::1]/api",
            "http://api.postiz.com/public/v1",
        ]
        for bad in blocked {
            #expect(throws: PostizError.self) {
                _ = try PostizEndpointPolicy.validatePinnedBaseURL(bad)
            }
        }
        var crossOriginReq = URLRequest(url: URL(string: "https://cdn.other-host.example/posts")!)
        crossOriginReq.setValue("secret-postiz-token", forHTTPHeaderField: "Authorization")
        crossOriginReq.setValue("sid=1", forHTTPHeaderField: "Cookie")
        let sanitized = try #require(PostizEndpointPolicy.sanitizeRedirectRequest(crossOriginReq, originalOrigin: cloud))
        #expect(sanitized.value(forHTTPHeaderField: "Authorization") == nil)
        #expect(sanitized.value(forHTTPHeaderField: "Cookie") == nil)
        let ssrfRedirect = URLRequest(url: URL(string: "https://169.254.169.254/metadata")!)
        #expect(PostizEndpointPolicy.sanitizeRedirectRequest(ssrfRedirect, originalOrigin: cloud) == nil)
    }

    @Test("CLI binding and AppCore share reducer default to draft and require explicit schedule/now confirmation")
    func cliAndAppReducerGuards() throws {
        let scheduleTime = "2026-12-25T15:00:00Z"
        let draftReq = try PostizCLIBinding.buildRequest(
            input: PostizCLIBinding.PostInput(integrationIDs: ["ch-1"], text: "Hello draft"),
            options: Self.platformOptions(["ch-1"])
        )
        #expect(draftReq.mode == .draft)
        #expect(throws: PostizError.authorizationRequired(mode: "schedule")) {
            _ = try PostizCLIBinding.buildRequest(
                input: PostizCLIBinding.PostInput(integrationIDs: ["ch-1"], text: "Hello", modeOption: .schedule, scheduledAt: scheduleTime, confirmSchedule: false),
                options: Self.platformOptions(["ch-1"])
            )
        }
        let confirmedSchedule = try PostizCLIBinding.buildRequest(
            input: PostizCLIBinding.PostInput(integrationIDs: ["ch-1"], text: "Hello", modeOption: .schedule, scheduledAt: scheduleTime, confirmSchedule: true),
            options: Self.platformOptions(["ch-1"])
        )
        #expect(confirmedSchedule.authorization?.confirmed == true)
        var shareState = PostizShareState(text: "Release notes")
        shareState.selectedIntegrationIDs = ["ch-1"]
        shareState.providerSettings = ["ch-1": .telegram]
        #expect(shareState.modeChoice == .draft)
        let draftPlan = PostizShareReducer.planSubmit(state: &shareState)
        guard case .sendNow = draftPlan else { Issue.record("Expected direct send for draft"); return }
        shareState.modeChoice = .schedule
        shareState.scheduledAtISO8601 = scheduleTime
        let schedPlan = PostizShareReducer.planSubmit(state: &shareState)
        guard case .requireConfirmation(let modal) = schedPlan else { Issue.record("Expected confirmation modal"); return }
        #expect(shareState.pendingConfirmation == modal)
        let finalized = try #require(PostizShareReducer.buildConfirmedRequest(state: &shareState))
        #expect(finalized.authorization?.authorizationDigest == modal.authorizationDigest)
    }
}

@Suite("Postiz #1687 Actor Shell, Reservations, Reconcile, Media & MCP")
struct Postiz1687ActorTests {
    private func makeLedgerURL() -> URL {
        FileManager.default.temporaryDirectory
            .appending(path: "postiz-test-\(UUID().uuidString)")
            .appending(path: "postiz-ledger.jsonl")
    }

    private static let fixedNowMs: Int64 = 1_766_400_000_000
    private static let fixedNowISO = "2025-12-22T10:40:00Z"

    private static func platformOptions(_ ids: [String], dryRun: Bool = false) -> PostizPublishOptions {
        var map: [String: PostizProviderSettings] = [:]
        for id in ids { map[id] = .telegram }
        return PostizPublishOptions(dryRun: dryRun, providerSettings: map)
    }

    private func makeActor(
        transport: any PostizHTTPTransport,
        ledgerURL: URL? = nil,
        apiKey: String? = "pz_live_secret_12345",
        maxUploadBytes: Int = PostizPayloadBuilder.defaultMaxUploadBytes,
        minCadenceMinutes: Int = 0,
        ledgerStore: (any PostizLedgerPersistence)? = nil
    ) throws -> PostizClientActor {
        let url = ledgerURL ?? makeLedgerURL()
        let config = try PostizConfiguration(
            pinnedBaseURLString: "https://api.postiz.com/public/v1",
            allowImmediateMCPPublish: false,
            maxUploadBytes: maxUploadBytes,
            maxRetryAfterSeconds: 60,
            minCadenceMinutes: minCadenceMinutes,
            ledgerURL: url
        )
        let env = apiKey.map { ["POSTIZ_API_KEY": $0] } ?? [:]
        return PostizClientActor(
            configuration: config,
            transport: transport,
            secretProvider: PostizEnvironmentSecretProvider(environment: env),
            ledgerStore: ledgerStore ?? FilePostizLedgerStore(url: url),
            clock: { Self.fixedNowMs }
        )
    }

    @Test("Unconfirmed schedule and immediate publish fail with 422 and zero outbound calls; confirmed succeeds")
    func authorizationMatrix() async throws {
        let transport = RecordingPostizTransport { _, _ in
            PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-1"}]"#.utf8))
        }
        let actor = try makeActor(transport: transport)
        let schedMode = PostizPublishMode.schedule(scheduledAtISO8601: "2026-12-25T10:00:00Z")
        let unconfirmedSchedule = PostizPublishRequest(integrationIDs: ["ch-1"], text: "Scheduled post", mode: schedMode, options: Self.platformOptions(["ch-1"]))
        do {
            _ = try await actor.publish(unconfirmedSchedule)
            Issue.record("Expected authorizationRequired")
        } catch let error {
            #expect(error == .authorizationRequired(mode: "schedule"))
            #expect(error.httpStatus == 422)
        }
        let unconfirmedNow = PostizPublishRequest(integrationIDs: ["ch-1"], text: "Immediate post", mode: .now, options: Self.platformOptions(["ch-1"]))
        do {
            _ = try await actor.publish(unconfirmedNow)
            Issue.record("Expected authorizationRequired")
        } catch let error {
            #expect(error == .authorizationRequired(mode: "now"))
            #expect(error.httpStatus == 422)
        }
        #expect(await transport.count() == 0)
        let prepared = try PostizPayloadBuilder.prepare(unconfirmedSchedule, pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
        var confirmed = unconfirmedSchedule
        confirmed.authorization = PostizAuthorizationProof(confirmed: true, authorizationDigest: prepared.authorizationDigest)
        let result = try await actor.publish(confirmed)
        #expect(result.reservation?.allSent == true)
        #expect(await transport.postCount() == 1)
    }

    @Test("2-of-3 partial receipt marks third integration unresolved and blocks replay across crash/restart until read-only reconcile")
    func partialReceiptAndCrashRestartReconcile() async throws {
        let ledgerURL = makeLedgerURL()
        let transport = RecordingPostizTransport { request, _ in
            if request.method == "POST" && request.path == "/posts" {
                let body = #"[{"integration":"ch-1","postId":"p-1"},{"integration":"ch-2","postId":"p-2"}]"#
                return PostizHTTPResponse(statusCode: 200, body: Data(body.utf8))
            }
            let listBody = #"{"posts":[{"id":"p-3","integrationID":"ch-3","content":"Multi-channel launch","state":"DRAFT","publishDate":"\#(Self.fixedNowISO)"}]}"#
            return PostizHTTPResponse(statusCode: 200, body: Data(listBody.utf8))
        }
        let actor1 = try makeActor(transport: transport, ledgerURL: ledgerURL)
        var req = PostizPublishRequest(integrationIDs: ["ch-1", "ch-2", "ch-3"], text: "Multi-channel launch", mode: .draft, options: Self.platformOptions(["ch-1", "ch-2", "ch-3"]))
        req.idempotencyKey = "idem-2of3"
        let first = try await actor1.publish(req)
        let reservation = try #require(first.reservation)
        #expect(reservation.hasUnresolved == true)
        #expect(reservation.receipts.contains(PostizIntegrationReceipt(integrationID: "ch-1", status: .sent(postID: "p-1"))))
        #expect(reservation.receipts.contains(PostizIntegrationReceipt(integrationID: "ch-2", status: .sent(postID: "p-2"))))
        #expect(reservation.receipts.contains(PostizIntegrationReceipt(integrationID: "ch-3", status: .unresolved)))
        let rawLedger = try String(contentsOf: ledgerURL, encoding: .utf8)
        #expect(!rawLedger.contains("pz_live_secret_12345"))
        let actorAfterRestart = try makeActor(transport: transport, ledgerURL: ledgerURL)
        do {
            _ = try await actorAfterRestart.publish(req)
            Issue.record("Expected unresolvedRequiresReconcile")
        } catch let error {
            #expect(error == .unresolvedRequiresReconcile(reservationID: reservation.reservationID))
            #expect(error.httpStatus == 409)
        }
        #expect(await transport.postCount() == 1)
        let reconciled = try await actorAfterRestart.reconcile(reservationID: reservation.reservationID, principalID: "master")
        #expect(reconciled.allSent == true)
        #expect(reconciled.receipts.contains(PostizIntegrationReceipt(integrationID: "ch-3", status: .sent(postID: "p-3"))))
        #expect(await transport.postCount() == 1)
    }

    @Test("Receipt write failure after send leaves reservation unresolved and blocks replay")
    func receiptWriteFailureBlocksReplay() async throws {
        let ledgerURL = makeLedgerURL()
        let transport = RecordingPostizTransport { _, _ in
            PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-1"}]"#.utf8))
        }
        let failingLedger = FailingAppendLedger(url: ledgerURL, failOnAppendNumber: 2)
        let actor = try makeActor(transport: transport, ledgerURL: ledgerURL, ledgerStore: failingLedger)
        var req = PostizPublishRequest(integrationIDs: ["ch-1"], text: "Persist failure test", mode: .draft, options: Self.platformOptions(["ch-1"]))
        req.idempotencyKey = "idem-write-fail"
        do {
            _ = try await actor.publish(req)
            Issue.record("Expected storageFailure")
        } catch let error {
            #expect(error == .storageFailure(redactedCode: "receipt_persist_failed"))
        }
        do {
            _ = try await actor.publish(req)
            Issue.record("Expected unresolvedRequiresReconcile")
        } catch let error {
            #expect(error.httpStatus == 409)
            #expect(error.redactedCode == "unresolved_reconcile_required")
        }
        #expect(await transport.postCount() == 1)
    }

    @Test("Concurrent duplicate reservation sends exactly once and rejects second with 409")
    func concurrentDuplicateSingleSend() async throws {
        let gate = AsyncGate()
        let transport = RecordingPostizTransport { _, index in
            guard index == 0 else {
                Issue.record("Unexpected extra POST at index \(index)")
                return PostizHTTPResponse(statusCode: 500, body: Data())
            }
            await gate.arriveAndWait()
            return PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-once"}]"#.utf8))
        }
        let actor = try makeActor(transport: transport)
        var req = PostizPublishRequest(integrationIDs: ["ch-1"], text: "Concurrent test", mode: .draft, options: Self.platformOptions(["ch-1"]))
        req.idempotencyKey = "idem-concurrent"
        let firstTask = Task { () throws -> PostizPublishResult in
            do {
                let result = try await actor.publish(req)
                await gate.release()
                return result
            } catch {
                await gate.release()
                throw error
            }
        }
        await gate.waitForArrival()
        do {
            _ = try await actor.publish(req)
            Issue.record("Expected duplicateInFlight")
        } catch let error {
            #expect(error.httpStatus == 409)
            #expect(error.redactedCode == "duplicate_in_flight")
        }
        await gate.release()
        let firstResult = try await firstTask.value
        #expect(firstResult.reservation?.allSent == true)
        #expect(await transport.postCount() == 1)
    }
}

extension Postiz1687ActorTests {
    @Test("Restart with a different serverSessionID still blocks replay of unresolved reservation and reconciles")
    func restartWithDifferentServerSessionID() async throws {
        let ledgerURL = makeLedgerURL()
        let transport = RecordingPostizTransport { request, _ in
            if request.method == "POST" && request.path == "/posts" {
                return PostizHTTPResponse(statusCode: 200, body: Data(#"[]"#.utf8))
            }
            let listBody = #"{"posts":[{"id":"p-cross","integrationID":"ch-1","content":"Cross-session post","state":"DRAFT","publishDate":"\#(Self.fixedNowISO)"}]}"#
            return PostizHTTPResponse(statusCode: 200, body: Data(listBody.utf8))
        }
        let actor1 = try makeActor(transport: transport, ledgerURL: ledgerURL)
        var req = PostizPublishRequest(integrationIDs: ["ch-1"], text: "Cross-session post", mode: .draft, options: Self.platformOptions(["ch-1"]))
        req.accountID = "master"
        req.serverSessionID = "sess-alpha"
        req.idempotencyKey = "idem-cross-session"
        let first = try await actor1.publish(req)
        let reservation = try #require(first.reservation)
        #expect(reservation.hasUnresolved == true)

        let actor2 = try makeActor(transport: transport, ledgerURL: ledgerURL)
        var reqAfterRestart = req
        reqAfterRestart.serverSessionID = "sess-beta"
        do {
            _ = try await actor2.publish(reqAfterRestart)
            Issue.record("Expected unresolvedRequiresReconcile across session restart")
        } catch let error {
            #expect(error == .unresolvedRequiresReconcile(reservationID: reservation.reservationID))
            #expect(error.httpStatus == 409)
        }
        #expect(await transport.postCount() == 1)
        let reconciled = try await actor2.reconcile(
            reservationID: reservation.reservationID,
            principalID: "master",
            serverSessionID: "sess-beta"
        )
        #expect(reconciled.allSent == true)
        #expect(reconciled.receipts == [PostizIntegrationReceipt(integrationID: "ch-1", status: .sent(postID: "p-cross"))])
    }

    @Test("Two pre-loaded clients sharing one ledger file send at most once via atomic flock claim")
    func twoPreloadedClientsAtomicClaimSinglePost() async throws {
        let ledgerURL = makeLedgerURL()
        let postGate = AsyncGate()
        let transport = RecordingPostizTransport { _, index in
            guard index == 0 else {
                Issue.record("Unexpected extra POST at index \(index)")
                return PostizHTTPResponse(statusCode: 500, body: Data())
            }
            await postGate.arriveAndWait()
            return PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-atomic"}]"#.utf8))
        }
        let clientA = try makeActor(transport: transport, ledgerURL: ledgerURL)
        let clientB = try makeActor(transport: transport, ledgerURL: ledgerURL)
        _ = try await clientA.reservation(id: "missing-a")
        _ = try await clientB.reservation(id: "missing-b")
        var reqA = PostizPublishRequest(integrationIDs: ["ch-1"], text: "Atomic shared ledger", mode: .draft, options: Self.platformOptions(["ch-1"]))
        reqA.accountID = "master"
        reqA.serverSessionID = "sess-a"
        reqA.idempotencyKey = "idem-shared-ledger"
        var reqB = reqA
        reqB.serverSessionID = "sess-b"
        let taskA = Task { () throws -> PostizPublishResult in
            do {
                let result = try await clientA.publish(reqA)
                await postGate.release()
                return result
            } catch {
                await postGate.release()
                throw error
            }
        }
        await postGate.waitForArrival()
        var conflicts = 0
        do {
            _ = try await clientB.publish(reqB)
        } catch let err where err.httpStatus == 409 {
            conflicts += 1
        } catch {
            await postGate.release()
            _ = try? await taskA.value
            throw error
        }
        await postGate.release()
        _ = try await taskA.value
        #expect(conflicts == 1)
        #expect(await transport.postCount() == 1)
    }

    @Test("Partial sent plus failed receipt blocks automatic replay to already-sent channels")
    func partialSentPlusFailedBlocksReplay() async throws {
        let ledgerURL = makeLedgerURL()
        let transport = RecordingPostizTransport { _, _ in
            let body = #"[{"integration":"ch-1","postId":"p-sent"},{"integration":"ch-2","error":"upstream_denied"}]"#
            return PostizHTTPResponse(statusCode: 200, body: Data(body.utf8))
        }
        let actor = try makeActor(transport: transport, ledgerURL: ledgerURL)
        var req = PostizPublishRequest(integrationIDs: ["ch-1", "ch-2"], text: "Partial failure test", mode: .draft, options: Self.platformOptions(["ch-1", "ch-2"]))
        req.idempotencyKey = "idem-sent-failed"
        let first = try await actor.publish(req)
        let reservation = try #require(first.reservation)
        #expect(reservation.hasSent == true)
        #expect(reservation.allSent == false)
        #expect(reservation.blocksAutomaticReplay == true)
        do {
            _ = try await actor.publish(req)
            Issue.record("Expected unresolvedRequiresReconcile on sent+failed replay")
        } catch let error {
            #expect(error == .unresolvedRequiresReconcile(reservationID: reservation.reservationID))
            #expect(error.httpStatus == 409)
        }
        #expect(await transport.postCount() == 1)
    }

    @Test("Reconcile keeps ambiguous duplicate drafts unresolved and verifies scheduledAt match")
    func reconcileAmbiguityAndScheduleCheck() async throws {
        let ledgerURL = makeLedgerURL()
        let dupTransport = RecordingPostizTransport { request, _ in
            if request.method == "POST" {
                return PostizHTTPResponse(statusCode: 200, body: Data(#"[]"#.utf8))
            }
            let body = #"{"posts":[{"id":"d-1","integrationID":"ch-1","content":"Same draft","state":"DRAFT","publishDate":"\#(Self.fixedNowISO)"},{"id":"d-2","integrationID":"ch-1","content":"Same draft","state":"DRAFT","publishDate":"\#(Self.fixedNowISO)"}]}"#
            return PostizHTTPResponse(statusCode: 200, body: Data(body.utf8))
        }
        let dupActor = try makeActor(transport: dupTransport, ledgerURL: ledgerURL)
        var dupReq = PostizPublishRequest(integrationIDs: ["ch-1"], text: "Same draft", mode: .draft, options: Self.platformOptions(["ch-1"]))
        dupReq.idempotencyKey = "idem-ambiguous-draft"
        let dupRes = try #require(try await dupActor.publish(dupReq).reservation)
        let dupReconciled = try await dupActor.reconcile(reservationID: dupRes.reservationID, principalID: "master")
        #expect(dupReconciled.receipts == [PostizIntegrationReceipt(integrationID: "ch-1", status: .unresolved)])

        let schedTime = "2026-12-25T15:00:00Z"
        let wrongTimeLedger = makeLedgerURL()
        let schedTransport = RecordingPostizTransport { request, _ in
            if request.method == "POST" {
                return PostizHTTPResponse(statusCode: 200, body: Data(#"[]"#.utf8))
            }
            let body = #"{"posts":[{"id":"s-wrong","integrationID":"ch-1","content":"Scheduled item","state":"QUEUE","publishDate":"2026-12-24T15:00:00Z"}]}"#
            return PostizHTTPResponse(statusCode: 200, body: Data(body.utf8))
        }
        let schedActor = try makeActor(transport: schedTransport, ledgerURL: wrongTimeLedger)
        var schedReq = PostizPublishRequest(integrationIDs: ["ch-1"], text: "Scheduled item", mode: .schedule(scheduledAtISO8601: schedTime), options: Self.platformOptions(["ch-1"]))
        schedReq.idempotencyKey = "idem-sched-mismatch"
        let prepared = try PostizPayloadBuilder.prepare(schedReq, pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
        schedReq.authorization = PostizAuthorizationProof(confirmed: true, authorizationDigest: prepared.authorizationDigest)
        let schedRes = try #require(try await schedActor.publish(schedReq).reservation)
        let schedReconciled = try await schedActor.reconcile(reservationID: schedRes.reservationID, principalID: "master")
        #expect(schedReconciled.receipts == [PostizIntegrationReceipt(integrationID: "ch-1", status: .unresolved)])
        let listCall = try #require(await schedTransport.recordedCalls().first { $0.method == "GET" && $0.path == "/posts" })
        #expect(listCall.queryItems.contains { $0.name == "startDate" && $0.value?.hasSuffix("Z") == true })
        #expect(listCall.queryItems.contains { $0.name == "endDate" && $0.value?.hasSuffix("Z") == true })
    }
}

extension Postiz1687ActorTests {
    @Test("C6 overflow cadence, H10 non-downgradable cadence under lock, H6 CAS stale write guard, H8 instant match, and H11 real platform __type")
    func c6H10H6H8H11Regressions() async throws {
        var overflowOptions = PostizPublishOptions(dryRun: true, providerSettings: ["ch-1": .telegram])
        overflowOptions.minCadenceMinutes = .max
        let overflowReq = PostizPublishRequest(
            integrationIDs: ["ch-1"],
            text: "Overflow check",
            mode: .schedule(scheduledAtISO8601: "2026-12-25T15:00:00Z"),
            options: overflowOptions
        )
        #expect(throws: PostizError.invalidRequest(reason: "minCadenceMinutes exceeds maximum supported range")) {
            _ = try PostizPayloadBuilder.buildDryRunPreview(request: overflowReq, pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
        }
        #expect(throws: PostizError.self) {
            _ = try PostizPayloadBuilder.prepare(PostizPublishRequest(integrationIDs: ["ch-1"], text: "Missing type"), pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
        }
        #expect(throws: PostizError.self) {
            try PostizProviderSettings.generic(type: "generic", extra: [:]).validate()
        }

        let cadenceLedger = makeLedgerURL()
        let cadenceTransport = RecordingPostizTransport { _, _ in
            PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-cad-1"}]"#.utf8))
        }
        let cadenceActor1 = try makeActor(transport: cadenceTransport, ledgerURL: cadenceLedger, minCadenceMinutes: 60)
        let cadenceActor2 = try makeActor(transport: cadenceTransport, ledgerURL: cadenceLedger, minCadenceMinutes: 60)
        var firstSched = PostizPublishRequest(
            integrationIDs: ["ch-1"],
            text: "First scheduled",
            mode: .schedule(scheduledAtISO8601: "2026-12-25T15:00:00Z"),
            options: PostizPublishOptions(providerSettings: ["ch-1": .linkedin(postAsImagesCarousel: nil, carouselName: nil, url: nil)])
        )
        firstSched.idempotencyKey = "idem-cad-1"
        let p1 = try PostizPayloadBuilder.prepare(firstSched, pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
        firstSched.authorization = PostizAuthorizationProof(confirmed: true, authorizationDigest: p1.authorizationDigest)
        _ = try await cadenceActor1.publish(firstSched)
        let postCall = try #require(await cadenceTransport.recordedCalls().first { $0.method == "POST" })
        let postBody = String(decoding: try #require(postCall.body), as: UTF8.self)
        #expect(postBody.contains(#""__type":"linkedin""#))
        #expect(!postBody.contains(#""__type":"generic""#))

        var downgradeOptions = PostizPublishOptions(providerSettings: ["ch-1": .telegram])
        downgradeOptions.minCadenceMinutes = 1
        var secondSched = PostizPublishRequest(
            integrationIDs: ["ch-1"],
            text: "Too close scheduled",
            mode: .schedule(scheduledAtISO8601: "2026-12-25T15:30:00Z"),
            options: downgradeOptions
        )
        secondSched.idempotencyKey = "idem-cad-2"
        let p2 = try PostizPayloadBuilder.prepare(secondSched, pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
        secondSched.authorization = PostizAuthorizationProof(confirmed: true, authorizationDigest: p2.authorizationDigest)
        do {
            _ = try await cadenceActor2.publish(secondSched)
            Issue.record("Expected cadenceViolation despite client downgrade")
        } catch let error {
            #expect(error == .cadenceViolation(minMinutes: 60))
        }
        #expect(await cadenceTransport.postCount() == 1)

        let casStore = FilePostizLedgerStore(url: makeLedgerURL())
        let scope = PostizReservationScope(
            pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL.absoluteString,
            principalID: "master",
            serverSessionID: "s1",
            canonicalPayloadSHA256: "abc",
            idempotencyKey: "k-cas",
            contentFingerprint: "fp"
        )
        let initial = PostizReservationRecord(reservationID: "r-cas", scope: scope, mode: .draft, receipts: [PostizIntegrationReceipt(integrationID: "ch-1", status: .reserved)], createdAtMs: 100, updatedAtMs: 100)
        try casStore.append(initial)
        let winner = initial.updating(receipts: [PostizIntegrationReceipt(integrationID: "ch-1", status: .sent(postID: "p-win"))], updatedAtMs: 200)
        #expect(try casStore.appendIfUnchanged(winner, expectedUpdatedAtMs: 100) == nil)
        let stale = initial.updating(receipts: [PostizIntegrationReceipt(integrationID: "ch-1", status: .unresolved)], updatedAtMs: 150)
        let rejected = try #require(try casStore.appendIfUnchanged(stale, expectedUpdatedAtMs: 100))
        #expect(rejected.updatedAtMs == 200)

        let tzTransport = RecordingPostizTransport { request, _ in
            if request.method == "POST" { return PostizHTTPResponse(statusCode: 200, body: Data(#"[]"#.utf8)) }
            let body = #"{"posts":[{"id":"tz-ok","integrationID":"ch-1","content":"TZ item","state":"QUEUE","publishDate":"2026-12-25T17:00:00+02:00"}]}"#
            return PostizHTTPResponse(statusCode: 200, body: Data(body.utf8))
        }
        let tzActor = try makeActor(transport: tzTransport, ledgerURL: makeLedgerURL())
        var tzReq = PostizPublishRequest(integrationIDs: ["ch-1"], text: "TZ item", mode: .schedule(scheduledAtISO8601: "2026-12-25T15:00:00Z"), options: Self.platformOptions(["ch-1"]))
        tzReq.idempotencyKey = "idem-tz-ok"
        let tzPrep = try PostizPayloadBuilder.prepare(tzReq, pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
        tzReq.authorization = PostizAuthorizationProof(confirmed: true, authorizationDigest: tzPrep.authorizationDigest)
        let tzRes = try #require(try await tzActor.publish(tzReq).reservation)
        let tzRec = try await tzActor.reconcile(reservationID: tzRes.reservationID, principalID: "master")
        #expect(tzRec.receipts == [PostizIntegrationReceipt(integrationID: "ch-1", status: .sent(postID: "tz-ok"))])
    }
}

@Suite("Postiz #1687 Media Pre-Upload, Dry-Run & MCP Opt-In")
struct Postiz1687MediaAndMCPTests {
    private func makeActor(
        transport: any PostizHTTPTransport,
        maxUploadBytes: Int = PostizPayloadBuilder.defaultMaxUploadBytes
    ) throws -> PostizClientActor {
        let url = FileManager.default.temporaryDirectory
            .appending(path: "postiz-media-\(UUID().uuidString)")
            .appending(path: "postiz-ledger.jsonl")
        let config = try PostizConfiguration(
            pinnedBaseURLString: "https://api.postiz.com/public/v1",
            allowImmediateMCPPublish: false,
            maxUploadBytes: maxUploadBytes,
            maxRetryAfterSeconds: 60,
            ledgerURL: url
        )
        return PostizClientActor(
            configuration: config,
            transport: transport,
            secretProvider: PostizEnvironmentSecretProvider(environment: ["POSTIZ_API_KEY": "pz_live_secret_12345"]),
            ledgerStore: FilePostizLedgerStore(url: url)
        )
    }

    @Test("Pre-upload enforces size/MIME cap, multipart framing, media readiness, dry-run zero egress, and redacted errors")
    func mediaDryRunAndRedactedErrors() async throws {
        let transport = RecordingPostizTransport { request, _ in
            if request.path == "/upload" {
                return PostizHTTPResponse(statusCode: 200, body: Data(#"{"id":"m-1","path":"https://cdn.postiz.com/m-1.png","status":"processing"}"#.utf8))
            }
            if request.path == "/media/m-1/status" {
                return PostizHTTPResponse(statusCode: 200, body: Data(#"{"status":"ready"}"#.utf8))
            }
            return PostizHTTPResponse(statusCode: 429, headers: ["Retry-After": "999"], body: Data("pz_live_secret_12345".utf8))
        }
        let actor = try makeActor(transport: transport, maxUploadBytes: 2048)
        let dryReq = PostizPublishRequest(integrationIDs: ["ch-1"], text: "Dry run check", mode: .now, options: PostizPublishOptions(dryRun: true, providerSettings: ["ch-1": .telegram]))
        let dryRes = try await actor.publish(dryReq)
        #expect(dryRes.dryRun == true)
        #expect(dryRes.preview?.outboundCalls == 0)
        #expect(await transport.count() == 0)
        do {
            _ = try await actor.uploadMedia(PostizMediaUploadInput(data: Data(repeating: 1, count: 4096), filename: "big.png", mimeType: "image/png"))
            Issue.record("Expected mediaTooLarge")
        } catch let error {
            #expect(error.httpStatus == 413)
        }
        #expect(await transport.count() == 0)
        let uploaded = try await actor.uploadMedia(PostizMediaUploadInput(data: Data([0x89, 0x50, 0x4E, 0x47]), filename: "ok.png", mimeType: "image/png"))
        #expect(uploaded.status == "ready")
        let uploadCall = try #require(await transport.recordedCalls().first)
        #expect(uploadCall.headers["Content-Type"]?.hasPrefix("multipart/form-data; boundary=") == true)
        do {
            _ = try await actor.publish(PostizPublishRequest(integrationIDs: ["ch-1"], text: "Rate limited", mode: .draft, options: PostizPublishOptions(providerSettings: ["ch-1": .telegram])))
            Issue.record("Expected rateLimited")
        } catch let error {
            #expect(error == .rateLimited(retryAfterSeconds: 60))
            #expect(!error.redactedCode.contains("pz_live_secret_12345"))
        }
    }

    @Test("MCP tools are disabled by default and block immediate publish even when enabled")
    func mcpOptInAndImmediateBlock() async throws {
        let transport = RecordingPostizTransport { _, _ in
            PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-mcp"}]"#.utf8))
        }
        let actor = try makeActor(transport: transport)
        let disabledDispatcher = PostizMCPDispatcher(client: actor, config: PostizMCPConfig())
        #expect(disabledDispatcher.descriptors().isEmpty)
        do {
            _ = try await disabledDispatcher.call(name: "postiz_create_draft", args: ["integrationIDs": ["ch-1"], "text": "Hi"])
            Issue.record("Expected disabled failure")
        } catch let failure {
            #expect(failure.code == -32601)
        }
        let enabledDispatcher = PostizMCPDispatcher(client: actor, config: PostizMCPConfig(enabled: true, allowImmediatePublish: false))
        #expect(!enabledDispatcher.descriptors().contains { $0.name == "postiz_publish_now" })
        do {
            _ = try await enabledDispatcher.call(name: "postiz_publish_now", args: ["integrationIDs": ["ch-1"], "text": "Now"])
            Issue.record("Expected immediate publish block")
        } catch let failure {
            #expect(failure.message.contains("immediate_mcp_publish_disabled"))
        }
        #expect(await transport.count() == 0)
        _ = try await enabledDispatcher.call(name: "postiz_create_draft", args: ["integrationIDs": ["ch-1"], "text": "Safe draft", "providerSettings": ["ch-1": ["__type": "telegram"]]])
        #expect(await transport.postCount() == 1)
    }
}

@Suite("Postiz #1687 REST Controller, Real RequestGuardMiddleware & AuthorizedMediaStore")
struct Postiz1687RESTTests {
    private let masterKey = "master-\(UUID().uuidString)"
    private let virtualKey = "vk-\(UUID().uuidString)"
    private let telemetryKey = "tel-\(UUID().uuidString)"

    private func makeRouter(
        transport: any PostizHTTPTransport,
        mediaStore: any PostizAuthorizedMediaStore,
        masterKeyConfigured: Bool = true,
        maxUploadBytes: Int = PostizPayloadBuilder.defaultMaxUploadBytes,
        activePrincipal: Bool = true
    ) throws -> Router<BasicRequestContext> {
        let ledgerURL = FileManager.default.temporaryDirectory
            .appending(path: "postiz-rest-\(UUID().uuidString)")
            .appending(path: "ledger.jsonl")
        let config = try PostizConfiguration(
            pinnedBaseURLString: "https://api.postiz.com/public/v1",
            maxUploadBytes: maxUploadBytes,
            ledgerURL: ledgerURL
        )
        let actor = PostizClientActor(
            configuration: config,
            transport: transport,
            secretProvider: PostizEnvironmentSecretProvider(environment: ["POSTIZ_API_KEY": "pz_secret_key_xyz"]),
            mediaStore: mediaStore
        )
        let router = Router()
        router.add(middleware: RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080, allowedOrigins: ["http://127.0.0.1:8080"]))
        if masterKeyConfigured {
            router.add(middleware: APIKeyAuthenticator(
                apiKey: masterKey,
                virtualKeys: [VirtualKey(key: virtualKey, id: "guest")],
                telemetryKey: telemetryKey
            ))
        }
        let controller = PostizController(
            client: actor,
            masterKey: masterKeyConfigured ? masterKey : nil,
            serverSessionID: "sess-1",
            allowedOrigins: ["http://127.0.0.1:8080"],
            isPrincipalActive: { _ in activePrincipal }
        )
        controller.add(to: router.group("/api/v1"))
        return router
    }

    @Test("Auth, origin, principal revocation, and Cache-Control: no-store matrix fail closed with zero transport calls")
    func authOriginAndNoStoreMatrix() async throws {
        let transport = RecordingPostizTransport { _, _ in PostizHTTPResponse(statusCode: 200, body: Data("[]".utf8)) }
        let store = InMemoryPostizAuthorizedMediaStore()
        let unconfiguredRouter = try makeRouter(transport: transport, mediaStore: store, masterKeyConfigured: false)
        try await Application(router: unconfiguredRouter).test(.router) { client in
            try await client.execute(uri: "/api/v1/publish/postiz/status", method: .get) { res in
                #expect(res.status == .unauthorized)
                #expect(res.headers[.cacheControl] == "no-store")
            }
        }
        let router = try makeRouter(transport: transport, mediaStore: store)
        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: "/api/v1/publish/postiz/status", method: .get, headers: [.authorization: "Bearer \(virtualKey)"]) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: "/api/v1/publish/postiz/status", method: .get, headers: [.authorization: "Bearer \(telemetryKey)"]) { res in
                #expect(res.status == .forbidden)
            }
            try await client.execute(
                uri: "/api/v1/publish/postiz/status",
                method: .get,
                headers: [.authorization: "Bearer \(masterKey)", HTTPField.Name("Sec-Fetch-Site")!: "cross-site"]
            ) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            try await client.execute(
                uri: "/api/v1/publish/postiz/status",
                method: .get,
                headers: [.authorization: "Bearer \(masterKey)", .origin: "https://evil.example"]
            ) { res in
                #expect(res.status == .forbidden)
            }
        }
        let revokedRouter = try makeRouter(transport: transport, mediaStore: store, activePrincipal: false)
        try await Application(router: revokedRouter).test(.router) { client in
            try await client.execute(uri: "/api/v1/publish/postiz/status", method: .get, headers: [.authorization: "Bearer \(masterKey)"]) { res in
                #expect(res.status == .forbidden)
                #expect(res.headers[.cacheControl] == "no-store")
            }
        }
        #expect(await transport.count() == 0)
    }

    @Test("POST /api/v1/publish/postiz/media enforces JSON-only AuthorizedMediaStore through real RequestGuardMiddleware")
    func mediaArtifactIngestionMatrix() async throws {
        let principalID = PostizController.principalID(forMasterKey: masterKey)
        let validID = UUID().uuidString.lowercased()
        let foreignID = UUID().uuidString.lowercased()
        let bigID = UUID().uuidString.lowercased()
        let store = InMemoryPostizAuthorizedMediaStore(artifacts: [
            PostizAuthorizedArtifact(artifactID: validID, ownerPrincipalID: principalID, filename: "img.png", contentType: "image/png", data: Data([0x89, 0x50, 0x4E, 0x47])),
            PostizAuthorizedArtifact(artifactID: foreignID, ownerPrincipalID: "other-principal", filename: "other.png", contentType: "image/png", data: Data([1, 2, 3])),
            PostizAuthorizedArtifact(artifactID: bigID, ownerPrincipalID: principalID, filename: "big.png", contentType: "image/png", data: Data(repeating: 9, count: 4096)),
        ])
        let transport = RecordingPostizTransport { request, _ in
            #expect(request.path == "/upload")
            #expect(request.headers["Content-Type"]?.hasPrefix("multipart/form-data; boundary=") == true)
            return PostizHTTPResponse(statusCode: 200, body: Data(#"{"id":"med-1","path":"https://cdn.postiz.com/img.png","status":"ready"}"#.utf8))
        }
        let router = try makeRouter(transport: transport, mediaStore: store, maxUploadBytes: 2048)
        let headers: HTTPFields = [.authorization: "Bearer \(masterKey)", .contentType: "application/json"]
        let cases: [(HTTPFields, String, HTTPResponse.Status)] = [
            ([.authorization: "Bearer \(masterKey)", .contentType: "multipart/form-data; boundary=abc"], "--abc--", .unsupportedMediaType),
            (headers, #"{"artifactID":"../../etc/passwd","expectedContentType":"image/png"}"#, .badRequest),
            (headers, #"{"artifactID":"\#(UUID().uuidString.lowercased())","expectedContentType":"image/png"}"#, .notFound),
            (headers, #"{"artifactID":"\#(foreignID)","expectedContentType":"image/png"}"#, .forbidden),
            (headers, #"{"artifactID":"\#(validID)","expectedContentType":"text/html"}"#, .unsupportedMediaType),
            (headers, #"{"artifactID":"\#(validID)","expectedContentType":"image/jpeg"}"#, .unprocessableContent),
            (headers, #"{"artifactID":"\#(bigID)","expectedContentType":"image/png"}"#, .contentTooLarge),
        ]
        try await Application(router: router).test(.router) { client in
            for (reqHeaders, bodyText, expectedStatus) in cases {
                try await client.execute(uri: "/api/v1/publish/postiz/media", method: .post, headers: reqHeaders, body: ByteBuffer(string: bodyText)) { res in
                    #expect(res.status == expectedStatus)
                    if expectedStatus != .unsupportedMediaType || reqHeaders[.contentType] == "application/json" {
                        #expect(res.headers[.cacheControl] == "no-store")
                    }
                }
            }
            #expect(await transport.count() == 0)
            try await client.execute(
                uri: "/api/v1/publish/postiz/media",
                method: .post,
                headers: headers,
                body: ByteBuffer(string: #"{"artifactID":"\#(validID)","expectedContentType":"image/png"}"#)
            ) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            #expect(await transport.postCount() == 1)
        }
    }

    @Test("All 8 Postiz REST routes enforce redacted status, origin pin, reconcile, and Cache-Control: no-store including DELETE")
    func fullRestRouteSurface() async throws {
        let transport = RecordingPostizTransport { request, _ in
            switch (request.method, request.path) {
            case ("GET", "/integrations"):
                return PostizHTTPResponse(statusCode: 200, body: Data(#"[{"id":"ch-1","name":"X","identifier":"x","disabled":false}]"#.utf8))
            case ("POST", "/posts"):
                return PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-99"}]"#.utf8))
            case ("GET", "/posts"):
                return PostizHTTPResponse(statusCode: 200, body: Data(#"{"posts":[{"id":"p-99","integrationID":"ch-1","content":"Hello","state":"DRAFT"}]}"#.utf8))
            case ("DELETE", "/posts/p-99"):
                return PostizHTTPResponse(statusCode: 200, body: Data(#"{}"#.utf8))
            case ("GET", "/analytics/ch-1"):
                return PostizHTTPResponse(statusCode: 200, body: Data(#"[{"label":"views","data":[{"total":"42","date":"2026-12-22"}]}]"#.utf8))
            default:
                return PostizHTTPResponse(statusCode: 404, body: Data())
            }
        }
        let router = try makeRouter(transport: transport, mediaStore: InMemoryPostizAuthorizedMediaStore())
        let headers: HTTPFields = [.authorization: "Bearer \(masterKey)", .contentType: "application/json"]
        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: "/api/v1/publish/postiz/status", method: .get, headers: headers) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.cacheControl] == "no-store")
                #expect(!String(decoding: Data(buffer: res.body), as: UTF8.self).contains("pz_secret_key_xyz"))
            }
            try await client.execute(
                uri: "/api/v1/publish/postiz/posts",
                method: .post,
                headers: headers,
                body: ByteBuffer(string: #"{"baseURL":"https://evil.example","integrationIDs":["ch-1"],"text":"Hi"}"#)
            ) { res in
                #expect(res.status == .badRequest)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            let payload = try JSONEncoder().encode(PostizPublishRequest(integrationIDs: ["ch-1"], text: "Hello", options: PostizPublishOptions(providerSettings: ["ch-1": .telegram])))
            let reservationID = try await client.execute(uri: "/api/v1/publish/postiz/posts", method: .post, headers: headers, body: ByteBuffer(bytes: payload)) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.cacheControl] == "no-store")
                let decoded = try JSONDecoder().decode(PostizPublishResult.self, from: Data(buffer: res.body))
                return try #require(decoded.reservation?.reservationID)
            }
            try await client.execute(uri: "/api/v1/publish/postiz/reconcile/\(reservationID)", method: .post, headers: headers, body: ByteBuffer(string: "{}")) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: "/api/v1/publish/postiz/posts", method: .get, headers: headers) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: "/api/v1/publish/postiz/posts/p-99", method: .delete, headers: headers) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: "/api/v1/publish/postiz/analytics/ch-1?date=7", method: .get, headers: headers) { res in
                #expect(res.status == .ok)
                #expect(res.headers[.cacheControl] == "no-store")
            }
        }
    }
}

@Suite("Postiz #1687 Wave 21 Review Fixes (H55-H57, M20-M22)")
struct Postiz1687Wave21Tests {
    private static let fixedNowMs: Int64 = 1_766_400_000_000
    private static let fixedNowISO = "2025-12-22T10:40:00Z"

    private func makeTempDir() -> URL {
        FileManager.default.temporaryDirectory
            .appending(path: "postiz-w21-\(UUID().uuidString)")
    }

    private func makeActor(
        transport: any PostizHTTPTransport,
        ledgerURL: URL? = nil,
        ledgerStore: (any PostizLedgerPersistence)? = nil
    ) throws -> PostizClientActor {
        let url = ledgerURL ?? makeTempDir().appending(path: "ledger.jsonl")
        let config = try PostizConfiguration(
            pinnedBaseURLString: "https://api.postiz.com/public/v1",
            allowImmediateMCPPublish: false,
            maxRetryAfterSeconds: 60,
            ledgerURL: url
        )
        return PostizClientActor(
            configuration: config,
            transport: transport,
            secretProvider: PostizEnvironmentSecretProvider(environment: ["POSTIZ_API_KEY": "pz_live_secret_w21"]),
            ledgerStore: ledgerStore ?? FilePostizLedgerStore(url: url),
            clock: { Self.fixedNowMs }
        )
    }

    private func makeRecord(
        id: String,
        scopeSuffix: String,
        status: PostizIntegrationReceiptStatus,
        updatedAtMs: Int64
    ) -> PostizReservationRecord {
        let scope = PostizReservationScope(
            pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL.absoluteString,
            principalID: "master",
            serverSessionID: "sess-w21",
            canonicalPayloadSHA256: "sha-\(scopeSuffix)",
            idempotencyKey: "idem-\(scopeSuffix)",
            contentFingerprint: "fp-\(scopeSuffix)"
        )
        return PostizReservationRecord(
            reservationID: id,
            scope: scope,
            mode: .draft,
            receipts: [PostizIntegrationReceipt(integrationID: "ch-1", status: status)],
            createdAtMs: 1_000,
            updatedAtMs: updatedAtMs
        )
    }

    @Test("H55: draft, schedule, and now serialize required ISO-8601 date and tag objects")
    func createPostWireSchemaAllModes() async throws {
        let transport = RecordingPostizTransport { _, _ in
            PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-ok"}]"#.utf8))
        }
        let actor = try makeActor(transport: transport)
        let scheduleAt = "2026-12-25T15:00:00Z"
        let cases: [(PostizPublishMode, String, String)] = [
            (.draft, "draft", Self.fixedNowISO),
            (.schedule(scheduledAtISO8601: scheduleAt), "schedule", scheduleAt),
            (.now, "now", Self.fixedNowISO),
        ]
        for (index, entry) in cases.enumerated() {
            var options = PostizPublishOptions(providerSettings: ["ch-1": .telegram])
            options.tags = ["release", "mlx"]
            var req = PostizPublishRequest(
                integrationIDs: ["ch-1"],
                text: "Schema check \(index)",
                mode: entry.0,
                options: options
            )
            req.idempotencyKey = "idem-h55-\(index)"
            if entry.0.requiresExplicitAuthorization {
                let prepared = try PostizPayloadBuilder.prepare(req, pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
                req.authorization = PostizAuthorizationProof(confirmed: true, authorizationDigest: prepared.authorizationDigest)
            }
            _ = try await actor.publish(req)
        }
        let calls = await transport.recordedCalls()
        #expect(calls.count == 3)
        for (index, entry) in cases.enumerated() {
            let body = try #require(calls[index].body)
            let json = try #require(JSONSerialization.jsonObject(with: body) as? [String: Any])
            #expect(json["type"] as? String == entry.1)
            let dateValue = try #require(json["date"] as? String)
            #expect(dateValue == entry.2)
            #expect(dateValue.hasSuffix("Z"))
            _ = try PostizPayloadBuilder.validateISO8601(dateValue)
            let tags = try #require(json["tags"] as? [[String: String]])
            #expect(tags == [["label": "release", "value": "release"], ["label": "mlx", "value": "mlx"]])
        }
    }

    @Test("H56: duplicate integration receipts and postId plus error stay unresolved")
    func ambiguousReceiptsStayUnresolved() async throws {
        let payloads: [String] = [
            #"[{"integration":"ch-1","postId":"p-1"},{"integration":"ch-1","postId":"p-2"}]"#,
            #"[{"integration":"ch-1","postId":"p-1"},{"integrationId":"ch-1","postId":"p-2"}]"#,
            #"[{"integration":"ch-1","integrationId":"ch-2","postId":"p-1"}]"#,
            #"[{"integration":"ch-1","postId":"p-1","error":"upstream_warning"}]"#,
            #"[{"integration":"ch-1","postId":"p-1","id":"p-2"}]"#,
        ]
        for (index, bodyText) in payloads.enumerated() {
            let transport = RecordingPostizTransport { _, _ in
                PostizHTTPResponse(statusCode: 200, body: Data(bodyText.utf8))
            }
            let actor = try makeActor(transport: transport)
            var req = PostizPublishRequest(
                integrationIDs: ["ch-1"],
                text: "Ambiguous receipt \(index)",
                mode: .draft,
                options: PostizPublishOptions(providerSettings: ["ch-1": .telegram])
            )
            req.idempotencyKey = "idem-h56-\(index)"
            let reservation = try #require(try await actor.publish(req).reservation)
            #expect(reservation.receipts == [PostizIntegrationReceipt(integrationID: "ch-1", status: .unresolved)])
            #expect(reservation.blocksAutomaticReplay == true)
        }
    }

    @Test("H57: near-cap ledger rejects claim before external send and compaction preserves unresolved and active")
    func ledgerCapacityHeadroomAndSafeCompaction() async throws {
        let nearCapURL = makeTempDir().appending(path: "near-cap.jsonl")
        let smallStore = FilePostizLedgerStore(url: nearCapURL, maxBytes: 4_096, outcomeHeadroomBytes: 1_024)
        var filled = 0
        for index in 0 ..< 20 {
            let rec = makeRecord(id: "r-fill-\(index)", scopeSuffix: "fill-\(index)", status: .sent(postID: String(repeating: "x", count: 80)), updatedAtMs: Int64(index))
            do {
                try smallStore.append(rec)
                filled += 1
            } catch {
                break
            }
        }
        #expect(filled > 0)
        let sizeBefore = try #require(try FileManager.default.attributesOfItem(atPath: nearCapURL.path)[.size] as? Int)
        #expect(sizeBefore <= smallStore.maxBytes)

        let transport = RecordingPostizTransport { _, _ in
            PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-never"}]"#.utf8))
        }
        let nearCapActor = try makeActor(transport: transport, ledgerURL: nearCapURL, ledgerStore: smallStore)
        var blockedReq = PostizPublishRequest(
            integrationIDs: ["ch-1"],
            text: "Should fail before send",
            mode: .draft,
            options: PostizPublishOptions(providerSettings: ["ch-1": .telegram])
        )
        blockedReq.idempotencyKey = "idem-h57-blocked"
        do {
            _ = try await nearCapActor.publish(blockedReq)
            Issue.record("Expected ledger_capacity_exceeded before external send")
        } catch let error {
            #expect(error == .storageFailure(redactedCode: "ledger_capacity_exceeded"))
        }
        #expect(await transport.postCount() == 0)
        let sizeAfter = try #require(try FileManager.default.attributesOfItem(atPath: nearCapURL.path)[.size] as? Int)
        #expect(sizeAfter == sizeBefore)
        #expect(try smallStore.loadAll().count == filled)

        let compactURL = makeTempDir().appending(path: "compact.jsonl")
        let compactStore = FilePostizLedgerStore(url: compactURL)
        for step in 0 ..< 12 {
            try compactStore.append(makeRecord(id: "r-hist", scopeSuffix: "hist", status: .reserved, updatedAtMs: Int64(step)))
        }
        try compactStore.append(makeRecord(id: "r-hist", scopeSuffix: "hist", status: .sent(postID: "p-done"), updatedAtMs: 99))
        try compactStore.append(makeRecord(id: "r-unres", scopeSuffix: "unres", status: .unresolved, updatedAtMs: 50))
        try compactStore.append(makeRecord(id: "r-active", scopeSuffix: "active", status: .reserved, updatedAtMs: 60))
        let preCompactSize = try #require(try FileManager.default.attributesOfItem(atPath: compactURL.path)[.size] as? Int)
        let postCompactSize = try compactStore.compact()
        #expect(postCompactSize < preCompactSize)
        let compacted = try compactStore.loadAll()
        #expect(compacted.count == 3)
        #expect(compacted.contains { $0.reservationID == "r-hist" && $0.allSent })
        #expect(compacted.contains { $0.reservationID == "r-unres" && $0.hasUnresolved })
        #expect(compacted.contains { $0.reservationID == "r-active" && $0.hasReserved })
    }
}

extension Postiz1687Wave21Tests {
    @Test("M20: pre-existing parent directory mode is preserved and newly created dir gets 0700")
    func parentDirectoryPermissionsPreserved() throws {
        let existingParent = makeTempDir()
        try FileManager.default.createDirectory(at: existingParent, withIntermediateDirectories: true)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: existingParent.path)
        defer { try? FileManager.default.removeItem(at: existingParent) }

        let directStore = FilePostizLedgerStore(url: existingParent.appending(path: "direct.jsonl"))
        try directStore.append(makeRecord(id: "r-m20-1", scopeSuffix: "m20-1", status: .reserved, updatedAtMs: 1))
        let existingMode = try #require(try FileManager.default.attributesOfItem(atPath: existingParent.path)[.posixPermissions] as? Int)
        #expect((existingMode & 0o777) == 0o755)

        let newChildDir = existingParent.appending(path: "newly-created")
        let nestedStore = FilePostizLedgerStore(url: newChildDir.appending(path: "nested.jsonl"))
        try nestedStore.append(makeRecord(id: "r-m20-2", scopeSuffix: "m20-2", status: .reserved, updatedAtMs: 2))
        let parentAfterNested = try #require(try FileManager.default.attributesOfItem(atPath: existingParent.path)[.posixPermissions] as? Int)
        let childMode = try #require(try FileManager.default.attributesOfItem(atPath: newChildDir.path)[.posixPermissions] as? Int)
        #expect((parentAfterNested & 0o777) == 0o755)
        #expect((childMode & 0o777) == 0o700)
    }

    @Test("M21: listPosts and MCP postiz_list_posts always send UTC ISO-8601 startDate and endDate")
    func listPostsAlwaysEmitsUTCDateWindow() async throws {
        let transport = RecordingPostizTransport { _, _ in
            PostizHTTPResponse(statusCode: 200, body: Data(#"{"posts":[]}"#.utf8))
        }
        let actor = try makeActor(transport: transport)
        _ = try await actor.listPosts(startDate: nil, endDate: nil)
        _ = try await actor.listPosts(startDate: "2025-12-01T00:00:00Z", endDate: nil)
        _ = try await actor.listPosts(startDate: nil, endDate: "2025-12-20T00:00:00Z")
        let dispatcher = PostizMCPDispatcher(client: actor, config: PostizMCPConfig(enabled: true))
        _ = try await dispatcher.call(name: "postiz_list_posts", args: nil)

        let calls = await transport.recordedCalls()
        #expect(calls.count == 4)
        for call in calls {
            let start = try #require(call.queryItems.first { $0.name == "startDate" }?.value)
            let end = try #require(call.queryItems.first { $0.name == "endDate" }?.value)
            #expect(start.hasSuffix("Z"))
            #expect(end.hasSuffix("Z"))
            let startDate = try PostizPayloadBuilder.validateISO8601(start)
            let endDate = try PostizPayloadBuilder.validateISO8601(end)
            #expect(startDate <= endDate)
        }
    }

    @Test("M22: full failure returns terminal failure error honestly on retry without duplicateInFlight or auto-retry")
    func terminalFailureReturnedHonestlyOnRetry() async throws {
        let ledgerURL = makeTempDir().appending(path: "m22.jsonl")
        let transport = RecordingPostizTransport { _, index in
            if index == 0 {
                return PostizHTTPResponse(statusCode: 429, headers: ["Retry-After": "45"], body: Data("slow down".utf8))
            }
            return PostizHTTPResponse(statusCode: 422, body: Data("rejected".utf8))
        }
        let actor = try makeActor(transport: transport, ledgerURL: ledgerURL)
        var req429 = PostizPublishRequest(
            integrationIDs: ["ch-1"],
            text: "Rate limit retry test",
            mode: .draft,
            options: PostizPublishOptions(providerSettings: ["ch-1": .telegram])
        )
        req429.idempotencyKey = "idem-m22-429"
        do {
            _ = try await actor.publish(req429)
            Issue.record("Expected initial rateLimited")
        } catch let error {
            #expect(error == .rateLimited(retryAfterSeconds: 45))
        }
        do {
            _ = try await actor.publish(req429)
            Issue.record("Expected terminal rateLimited on retry")
        } catch let error {
            #expect(error.redactedCode == "rate_limited")
            #expect(error.httpStatus == 429)
        }
        let restarted = try makeActor(transport: transport, ledgerURL: ledgerURL)
        do {
            _ = try await restarted.publish(req429)
            Issue.record("Expected terminal rateLimited after restart")
        } catch let error {
            #expect(error.redactedCode == "rate_limited")
            #expect(error.httpStatus == 429)
        }
        #expect(await transport.postCount() == 1)

        var req422 = PostizPublishRequest(
            integrationIDs: ["ch-1"],
            text: "Rejected retry test",
            mode: .draft,
            options: PostizPublishOptions(providerSettings: ["ch-1": .telegram])
        )
        req422.idempotencyKey = "idem-m22-422"
        do {
            _ = try await actor.publish(req422)
            Issue.record("Expected initial http_422")
        } catch let error {
            #expect(error == .upstreamRejected(status: 422, redactedCode: "http_422"))
        }
        do {
            _ = try await actor.publish(req422)
            Issue.record("Expected terminal http_422 on retry")
        } catch let error {
            #expect(error == .upstreamRejected(status: 422, redactedCode: "http_422"))
        }
        #expect(await transport.postCount() == 2)
    }
}

@Suite("Postiz #1687 Wave 21 Final Fixes (H75, H76, H83, H84)")
struct Postiz1687Wave21FinalTests {
    private static let fixedNowMs: Int64 = 1_766_400_000_000
    private static let fixedNowISO = "2025-12-22T10:40:00Z"
    private static let originA = "https://postiz-a.example/public/v1"
    private static let originB = "https://postiz-b.example/public/v1"

    private func makeLedgerURL() -> URL {
        FileManager.default.temporaryDirectory
            .appending(path: "postiz-w21f-\(UUID().uuidString)")
            .appending(path: "ledger.jsonl")
    }

    private func makeActor(
        baseURL: String = Postiz1687Wave21FinalTests.originA,
        transport: any PostizHTTPTransport,
        ledgerURL: URL,
        ledgerStore: (any PostizLedgerPersistence)? = nil,
        clock: @escaping @Sendable () -> Int64 = { Postiz1687Wave21FinalTests.fixedNowMs }
    ) throws -> PostizClientActor {
        let config = try PostizConfiguration(
            pinnedBaseURLString: baseURL,
            allowImmediateMCPPublish: false,
            maxRetryAfterSeconds: 60,
            ledgerURL: ledgerURL
        )
        return PostizClientActor(
            configuration: config,
            transport: transport,
            secretProvider: PostizEnvironmentSecretProvider(environment: ["POSTIZ_API_KEY": "pz_live_secret_w21f"]),
            ledgerStore: ledgerStore ?? FilePostizLedgerStore(url: ledgerURL),
            clock: clock
        )
    }

    private func makeDraftRequest(key: String, text: String) -> PostizPublishRequest {
        var req = PostizPublishRequest(
            integrationIDs: ["ch-1"],
            text: text,
            mode: .draft,
            options: PostizPublishOptions(providerSettings: ["ch-1": .telegram])
        )
        req.idempotencyKey = key
        return req
    }

    @Test("H75: cross-origin reconcile makes zero requests and preserves ledger; legacy missing pinnedBaseURL fails closed")
    func crossOriginReconcileBlocked() async throws {
        let ledgerURL = makeLedgerURL()
        let transportA = RecordingPostizTransport { request, _ in
            if request.method == "POST" {
                return PostizHTTPResponse(statusCode: 200, body: Data(#"[]"#.utf8))
            }
            let body = #"{"posts":[{"id":"p-origin-a","integrationID":"ch-1","content":"Origin A post","state":"DRAFT","publishDate":"\#(Self.fixedNowISO)"}]}"#
            return PostizHTTPResponse(statusCode: 200, body: Data(body.utf8))
        }
        let actorA = try makeActor(baseURL: Self.originA, transport: transportA, ledgerURL: ledgerURL)
        let reserved = try #require(try await actorA.publish(makeDraftRequest(key: "idem-h75", text: "Origin A post")).reservation)
        let ledgerBefore = try Data(contentsOf: ledgerURL)

        let transportB = RecordingPostizTransport { _, _ in
            let body = #"{"posts":[{"id":"p-wrong-b","integrationID":"ch-1","content":"Origin A post","state":"DRAFT","publishDate":"\#(Self.fixedNowISO)"}]}"#
            return PostizHTTPResponse(statusCode: 200, body: Data(body.utf8))
        }
        let actorB = try makeActor(baseURL: Self.originB, transport: transportB, ledgerURL: ledgerURL)
        #expect(try await actorB.reservation(id: reserved.reservationID) == nil)
        do {
            _ = try await actorB.reconcile(reservationID: reserved.reservationID, principalID: "master")
            Issue.record("Expected reservationNotFound on cross-origin reconcile")
        } catch let error {
            #expect(error == .reservationNotFound(reservationID: reserved.reservationID))
        }
        #expect(await transportB.count() == 0)
        #expect(try Data(contentsOf: ledgerURL) == ledgerBefore)

        let actorA2 = try makeActor(baseURL: "https://POSTIZ-A.EXAMPLE:443/public/v1/", transport: transportA, ledgerURL: ledgerURL)
        let reconciled = try await actorA2.reconcile(reservationID: reserved.reservationID, principalID: "master")
        #expect(reconciled.receipts == [PostizIntegrationReceipt(integrationID: "ch-1", status: .sent(postID: "p-origin-a"))])
        #expect(await transportA.postCount() == 1)

        let legacyJSON = #"{"reservationID":"r-legacy","scope":{"principalID":"master","serverSessionID":"s1","canonicalPayloadSHA256":"abc","idempotencyKey":"k-leg","contentFingerprint":"fp"},"mode":{"draft":{}},"receipts":[{"integrationID":"ch-1","status":{"unresolved":{}}}],"createdAtMs":100,"updatedAtMs":100}"#
        let legacyDecoded = try JSONDecoder().decode(PostizReservationRecord.self, from: Data(legacyJSON.utf8))
        #expect(legacyDecoded.pinnedBaseURL.isEmpty)
        #expect(!PostizReservationScope.matchesPinnedBaseURL(legacyDecoded.pinnedBaseURL, Self.originA))
    }

    @Test("H76: empty reconcile during in-flight POST keeps reservation stable on single actor and shared ledger")
    func emptyReconcilePreservesInFlightReservation() async throws {
        try await verifyInFlightReconcile(sharedLedgerClient: false, expectedPostID: "p-h76-single")
        try await verifyInFlightReconcile(sharedLedgerClient: true, expectedPostID: "p-h76-shared")
    }

    private func verifyInFlightReconcile(sharedLedgerClient: Bool, expectedPostID: String) async throws {
        let ledgerURL = makeLedgerURL()
        let gate = AsyncGate()
        let transport = RecordingPostizTransport { request, _ in
            if request.method == "POST" {
                await gate.arriveAndWait()
                return PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"\#(expectedPostID)"}]"#.utf8))
            }
            return PostizHTTPResponse(statusCode: 200, body: Data(#"{"posts":[]}"#.utf8))
        }
        let publisher = try makeActor(transport: transport, ledgerURL: ledgerURL)
        let reconciler = sharedLedgerClient ? try makeActor(transport: transport, ledgerURL: ledgerURL) : publisher
        let req = makeDraftRequest(key: "idem-\(expectedPostID)", text: "In-flight check")
        let publishTask = Task { try await publisher.publish(req) }
        await gate.waitForArrival()

        let store = FilePostizLedgerStore(url: ledgerURL)
        let initialRecords = try store.loadAll()
        let active = try #require(initialRecords.last)
        #expect(active.hasReserved)
        let reconciled = try await reconciler.reconcile(reservationID: active.reservationID, principalID: "master")
        #expect(reconciled.receipts == active.receipts)
        #expect(reconciled.updatedAtMs == active.updatedAtMs)
        #expect(try store.loadAll().count == initialRecords.count)

        await gate.release()
        let published = try await publishTask.value
        let finalReservation = try #require(published.reservation)
        #expect(finalReservation.receipts == [PostizIntegrationReceipt(integrationID: "ch-1", status: .sent(postID: expectedPostID))])
        #expect(await transport.postCount() == 1)
    }
}

extension Postiz1687Wave21FinalTests {
    @Test("H83: overflow outcomeHeadroomBytes and concurrent reserved headroom reject before POST")
    func ledgerHeadroomOverflowAndConcurrentReserved() async throws {
        let transport = RecordingPostizTransport { _, _ in
            PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-never"}]"#.utf8))
        }
        for maxBytes in [4_096, Int.max] {
            let url = makeLedgerURL()
            let store = FilePostizLedgerStore(url: url, maxBytes: maxBytes, outcomeHeadroomBytes: Int.max)
            let actor = try makeActor(transport: transport, ledgerURL: url, ledgerStore: store)
            do {
                _ = try await actor.publish(makeDraftRequest(key: "idem-h83-\(maxBytes)", text: "Overflow test"))
                Issue.record("Expected ledger_capacity_exceeded for outcomeHeadroomBytes Int.max")
            } catch let error {
                #expect(error == .storageFailure(redactedCode: "ledger_capacity_exceeded"))
            }
        }
        #expect(await transport.postCount() == 0)

        let sharedURL = makeLedgerURL()
        let smallStore = FilePostizLedgerStore(url: sharedURL, maxBytes: 4_096, outcomeHeadroomBytes: 1_024)
        let first = makeReservedRecord(id: "r-h83-1", key: "k-h83-1", updatedAtMs: 100)
        let second = makeReservedRecord(id: "r-h83-2", key: "k-h83-2", updatedAtMs: 100)
        #expect(try smallStore.atomicClaim(first, minCadenceMinutes: 0) == nil)
        #expect(try smallStore.atomicClaim(second, minCadenceMinutes: 0) == nil)
        let thirdActor = try makeActor(transport: transport, ledgerURL: sharedURL, ledgerStore: smallStore)
        do {
            _ = try await thirdActor.publish(makeDraftRequest(key: "idem-h83-3", text: "Third concurrent"))
            Issue.record("Expected ledger_capacity_exceeded preserving outstanding reserved headroom")
        } catch let error {
            #expect(error == .storageFailure(redactedCode: "ledger_capacity_exceeded"))
        }
        #expect(await transport.postCount() == 0)
        let finalized = first.updating(receipts: [PostizIntegrationReceipt(integrationID: "ch-1", status: .sent(postID: "p-fit"))], updatedAtMs: 101)
        #expect(try smallStore.appendIfUnchanged(finalized, expectedUpdatedAtMs: 100) == nil)
    }

    @Test("H84: exhausted updatedAtMs Int64.max is rejected before HTTP or ledger I/O")
    func casVersionExhaustedRejectedBeforeIO() async throws {
        let transport = RecordingPostizTransport { _, _ in
            PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-never"}]"#.utf8))
        }
        let reconcileURL = makeLedgerURL()
        let store = FilePostizLedgerStore(url: reconcileURL)
        let maxed = makeReservedRecord(id: "r-h84-max", key: "k-h84-max", updatedAtMs: Int64.max)
        try store.append(maxed)
        let reconcileActor = try makeActor(transport: transport, ledgerURL: reconcileURL, ledgerStore: store)
        do {
            _ = try await reconcileActor.reconcile(reservationID: maxed.reservationID, principalID: "master")
            Issue.record("Expected cas_version_exhausted before reconcile I/O")
        } catch let error {
            #expect(error == .storageFailure(redactedCode: "cas_version_exhausted"))
        }
        #expect(await transport.count() == 0)

        let publishURL = makeLedgerURL()
        let publishActor = try makeActor(transport: transport, ledgerURL: publishURL, clock: { Int64.max })
        do {
            _ = try await publishActor.publish(makeDraftRequest(key: "idem-h84-pub", text: "Exhausted clock"))
            Issue.record("Expected cas_version_exhausted before publish I/O")
        } catch let error {
            #expect(error == .storageFailure(redactedCode: "cas_version_exhausted"))
        }
        #expect(await transport.count() == 0)
        #expect(try FilePostizLedgerStore(url: publishURL).loadAll().isEmpty)
    }

    @Test("H87: Reconcile rejects whitespace/blank remote post IDs and conflicting integrationID vs integration.id")
    func reconcileRejectsBlankIDAndConflictingChannel() async throws {
        let ledgerURL = makeLedgerURL()
        let stage = RecordingPostizStage()
        let transport = RecordingPostizTransport { request, _ in
            if request.method == "POST" && request.path == "/posts" {
                let body = #"[{"integration":"ch-1","postId":"p-1"},{"integration":"ch-2","postId":"p-2"}]"#
                return PostizHTTPResponse(statusCode: 200, body: Data(body.utf8))
            }
            let mode = await stage.value
            let listBody: String
            switch mode {
            case 0:
                listBody = #"{"posts":[{"id":"   ","integrationID":"ch-3","content":"H87 launch","state":"DRAFT","publishDate":"\#(Self.fixedNowISO)"}]}"#
            case 1:
                listBody = #"{"posts":[{"id":"p-3","integrationID":"ch-3","integration":{"id":"ch-4"},"content":"H87 launch","state":"DRAFT","publishDate":"\#(Self.fixedNowISO)"}]}"#
            default:
                listBody = #"{"posts":[{"id":"p-3","integrationID":"ch-3","integration":{"id":"ch-3"},"content":"H87 launch","state":"DRAFT","publishDate":"\#(Self.fixedNowISO)"}]}"#
            }
            return PostizHTTPResponse(statusCode: 200, body: Data(listBody.utf8))
        }
        let actor = try makeActor(transport: transport, ledgerURL: ledgerURL)
        var req = PostizPublishRequest(integrationIDs: ["ch-1", "ch-2", "ch-3"], text: "H87 launch", mode: .draft, options: PostizPublishOptions(providerSettings: ["ch-1": .telegram, "ch-2": .telegram, "ch-3": .telegram]))
        req.idempotencyKey = "idem-h87"
        let first = try await actor.publish(req)
        let reservation = try #require(first.reservation)
        let blankAttempt = try await actor.reconcile(reservationID: reservation.reservationID, principalID: "master")
        #expect(!blankAttempt.allSent && blankAttempt.receipts.contains(PostizIntegrationReceipt(integrationID: "ch-3", status: .unresolved)))
        await stage.set(1)
        let conflictAttempt = try await actor.reconcile(reservationID: reservation.reservationID, principalID: "master")
        #expect(!conflictAttempt.allSent && conflictAttempt.receipts.contains(PostizIntegrationReceipt(integrationID: "ch-3", status: .unresolved)))
        await stage.set(2)
        let validAttempt = try await actor.reconcile(reservationID: reservation.reservationID, principalID: "master")
        #expect(validAttempt.allSent)
        #expect(validAttempt.receipts.contains(PostizIntegrationReceipt(integrationID: "ch-1", status: .sent(postID: "p-1"))))
        #expect(validAttempt.receipts.contains(PostizIntegrationReceipt(integrationID: "ch-2", status: .sent(postID: "p-2"))))
        #expect(validAttempt.receipts.contains(PostizIntegrationReceipt(integrationID: "ch-3", status: .sent(postID: "p-3"))))
        #expect(await transport.postCount() == 1)
    }

    private actor RecordingPostizStage {
        var value: Int = 0
        func set(_ next: Int) { value = next }
    }

    private func makeReservedRecord(id: String, key: String, updatedAtMs: Int64) -> PostizReservationRecord {
        let scope = PostizReservationScope(
            pinnedBaseURL: Self.originA,
            principalID: "master",
            serverSessionID: "sess-w21f",
            canonicalPayloadSHA256: "sha-\(key)",
            idempotencyKey: key,
            contentFingerprint: "fp-\(key)"
        )
        return PostizReservationRecord(
            reservationID: id,
            scope: scope,
            mode: .draft,
            receipts: [PostizIntegrationReceipt(integrationID: "ch-1", status: .reserved)],
            createdAtMs: 1_000,
            updatedAtMs: updatedAtMs
        )
    }
}

private actor FakePostizUIClient: PostizPublishingClientProtocol {
    private var integrationsHandler: @Sendable () async throws -> [PostizIntegration]
    private var publishHandler: @Sendable (PostizPublishRequest) async throws -> PostizPublishResult
    private var reconcileHandler: @Sendable (String) async throws -> PostizReservationRecord
    private(set) var publishCalls = 0
    private(set) var reconcileCalls = 0

    init(
        integrationsHandler: @escaping @Sendable () async throws -> [PostizIntegration] = { [] },
        publishHandler: @escaping @Sendable (PostizPublishRequest) async throws -> PostizPublishResult = { _ in
            PostizPublishResult(dryRun: false, replayed: false, reservation: nil, preview: nil)
        },
        reconcileHandler: @escaping @Sendable (String) async throws -> PostizReservationRecord
    ) {
        self.integrationsHandler = integrationsHandler
        self.publishHandler = publishHandler
        self.reconcileHandler = reconcileHandler
    }

    func setIntegrationsHandler(_ handler: @escaping @Sendable () async throws -> [PostizIntegration]) {
        integrationsHandler = handler
    }

    func status() async throws -> PostizStatusResponse {
        PostizStatusResponse(configured: true, reachable: true, compatible: true, redactedHost: "https://api.postiz.com")
    }

    func integrations() async throws -> [PostizIntegration] {
        try await integrationsHandler()
    }

    func uploadArtifact(_ request: PostizMediaArtifactUploadRequest) async throws -> PostizUploadedMedia {
        throw PostizClientError.invalidResponse
    }

    func publish(_ request: PostizPublishRequest) async throws -> PostizPublishResult {
        publishCalls += 1
        return try await publishHandler(request)
    }

    func reconcile(reservationID: String) async throws -> PostizReservationRecord {
        reconcileCalls += 1
        return try await reconcileHandler(reservationID)
    }
}

@Suite("Postiz #1687 Wave 21 Astra Fixes (H93, M31, H94, M32)")
struct Postiz1687Wave21AstraFixTests {
    private static func makeReservation(id: String) -> PostizReservationRecord {
        let scope = PostizReservationScope(
            pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL.absoluteString,
            principalID: "master",
            serverSessionID: "sess-astra",
            canonicalPayloadSHA256: "sha-\(id)",
            idempotencyKey: "idem-\(id)",
            contentFingerprint: "fp-\(id)"
        )
        return PostizReservationRecord(
            reservationID: id,
            scope: scope,
            mode: .draft,
            receipts: [PostizIntegrationReceipt(integrationID: "ch-a", status: .sent(postID: "p-\(id)"))],
            createdAtMs: 1_000,
            updatedAtMs: 1_000
        )
    }

    private func makeActor(transport: any PostizHTTPTransport) throws -> PostizClientActor {
        let ledgerURL = FileManager.default.temporaryDirectory
            .appending(path: "postiz-astra-\(UUID().uuidString)")
            .appending(path: "ledger.jsonl")
        let config = try PostizConfiguration(
            pinnedBaseURLString: "https://api.postiz.com/public/v1",
            allowImmediateMCPPublish: false,
            maxRetryAfterSeconds: 60,
            ledgerURL: ledgerURL
        )
        return PostizClientActor(
            configuration: config,
            transport: transport,
            secretProvider: PostizEnvironmentSecretProvider(environment: ["POSTIZ_API_KEY": "pz_live_secret_astra"]),
            ledgerStore: FilePostizLedgerStore(url: ledgerURL)
        )
    }

    @Test("H93: default stripReasoning removes all reasoning block variants including unclosed and nested before preview and send")
    func stripReasoningVariantsAndOptInRaw() async throws {
        let cases: [String] = [
            "<|thought|>PRIVATE<|thought|>OK",
            "<|thought|>PRIVATE<|/thought|>OK",
            "<thought>PRIVATE</thought>OK",
            "<think>PRIVATE</think>OK",
            "<|channel>thought PRIVATE<channel|>OK",
            "OK<|thought|>PRIVATE",
            "OK<thought>PRIVATE",
            "OK<think>PRIVATE",
            "OK<|channel>thought PRIVATE",
            "<think>outer <think>inner PRIVATE</think> still PRIVATE</think>OK",
            "<thought>outer <thought>inner PRIVATE</thought> still PRIVATE</thought>OK",
            "<|thought|>outer <|thought|>inner PRIVATE<|/thought|> still PRIVATE<|/thought|>OK",
            "<|channel>thought outer <|channel>thought inner PRIVATE<channel|> still PRIVATE<channel|>OK",
        ]
        let transport = RecordingPostizTransport { _, _ in
            PostizHTTPResponse(statusCode: 200, body: Data(#"[{"integration":"ch-1","postId":"p-clean"}]"#.utf8))
        }
        let actor = try makeActor(transport: transport)
        for (index, rawText) in cases.enumerated() {
            var req = PostizPublishRequest(
                integrationIDs: ["ch-1"],
                text: rawText,
                mode: .draft,
                options: PostizPublishOptions(providerSettings: ["ch-1": .telegram])
            )
            req.idempotencyKey = "idem-h93-\(index)"
            let preview = try PostizPayloadBuilder.buildDryRunPreview(request: req, pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
            #expect(preview.segments.allSatisfy { !$0.content.contains("PRIVATE") })
            #expect(preview.segments.first?.content == "OK")
            _ = try await actor.publish(req)
        }
        let calls = await transport.recordedCalls()
        #expect(calls.count == cases.count)
        for call in calls {
            let bodyText = String(decoding: try #require(call.body), as: UTF8.self)
            #expect(!bodyText.contains("PRIVATE"))
        }
        var rawReq = PostizPublishRequest(
            integrationIDs: ["ch-1"],
            text: "<|thought|>PRIVATE<|thought|>OK",
            mode: .draft,
            options: PostizPublishOptions(stripReasoning: false, providerSettings: ["ch-1": .telegram])
        )
        rawReq.idempotencyKey = "idem-h93-raw"
        let rawPreview = try PostizPayloadBuilder.buildDryRunPreview(request: rawReq, pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
        #expect(rawPreview.segments[0].content == "<|thought|>PRIVATE<|thought|>OK")
        _ = try await actor.publish(rawReq)
        let rawCall = try #require(await transport.recordedCalls().last)
        #expect(String(decoding: try #require(rawCall.body), as: UTF8.self).contains("PRIVATE"))
    }

    @Test("M31: splitThread rejects non-positive maxSegmentLength, preserves newlines, and hard-splits CJK/emoji on Character boundaries")
    func splitThreadBoundsNewlinesAndUnicode() throws {
        for badLength in [0, -5] {
            let badReq = PostizPublishRequest(
                integrationIDs: ["ch-1"],
                text: "Hello world",
                options: PostizPublishOptions(splitThread: true, maxSegmentLength: badLength, providerSettings: ["ch-1": .telegram])
            )
            #expect(throws: PostizError.invalidRequest(reason: "maxSegmentLength must be greater than 0")) {
                _ = try PostizPayloadBuilder.prepare(badReq, pinnedBaseURL: PostizEndpointPolicy.cloudDefaultURL)
            }
            #expect(PostizPayloadBuilder.splitThread("Hello", maxLength: badLength).isEmpty)
        }
        let exact32 = String(repeating: "a", count: 32)
        #expect(PostizPayloadBuilder.splitThread(exact32, maxLength: 32) == [exact32])
        let len33 = String(repeating: "a", count: 33)
        let split33 = PostizPayloadBuilder.splitThread(len33, maxLength: 32)
        #expect(split33 == [exact32, "a"])
        #expect(split33.allSatisfy { $0.count <= 32 })

        let cjk = PostizPayloadBuilder.splitThread(String(repeating: "漢", count: 10), maxLength: 4)
        #expect(cjk == ["漢漢漢漢", "漢漢漢漢", "漢漢"])
        #expect(cjk.allSatisfy { $0.count <= 4 })

        let emoji = PostizPayloadBuilder.splitThread(String(repeating: "🚀", count: 5), maxLength: 2)
        #expect(emoji == ["🚀🚀", "🚀🚀", "🚀"])
        #expect(emoji.allSatisfy { $0.count <= 2 })

        let zwj = PostizPayloadBuilder.splitThread(String(repeating: "👨‍👩‍👧‍👦", count: 3), maxLength: 2)
        #expect(zwj == ["👨‍👩‍👧‍👦👨‍👩‍👧‍👦", "👨‍👩‍👧‍👦"])
        #expect(zwj.allSatisfy { $0.count <= 2 })

        let multiline = PostizPayloadBuilder.splitThread("line1 word\nline2\nline3\nline4 longwordhere", maxLength: 20)
        #expect(multiline == ["line1 word\nline2", "line3\nline4", "longwordhere"])
        #expect(multiline.allSatisfy { $0.count <= 20 })
    }
}

extension Postiz1687Wave21AstraFixTests {
    @Test("H94: HTTP 403 on integrations reload clears session state, preserves draft, blocks publish until reconnect")
    @MainActor
    func authFailure403OnIntegrationsClearsAndBlocks() async {
        let chA = PostizIntegration(id: "ch-a", name: "Channel A", identifier: "telegram")
        let chB = PostizIntegration(id: "ch-b", name: "Channel B", identifier: "telegram")
        let res = Self.makeReservation(id: "res-a")
        let client = FakePostizUIClient(integrationsHandler: { [chA] }, reconcileHandler: { _ in res })
        let vm = PostizShareViewModel(text: "keep draft", client: client)
        await vm.loadIntegrations()
        vm.state.selectedIntegrationIDs = ["ch-a"]
        vm.state.providerSettings = ["ch-a": .telegram]
        vm.state.lastResult = PostizPublishResult(dryRun: false, replayed: false, reservation: res, preview: nil)
        vm.state.pendingConfirmation = PostizShareConfirmation(mode: .now, integrationIDs: ["ch-a"], authorizationDigest: "d", canonicalPayloadSHA256: "c")

        await client.setIntegrationsHandler { throw PostizClientError.http(status: 403, code: "forbidden") }
        await vm.loadIntegrations()
        #expect(vm.state.integrations.isEmpty)
        #expect(vm.state.selectedIntegrationIDs.isEmpty)
        #expect(vm.state.providerSettings.isEmpty)
        #expect(vm.state.lastResult == nil)
        #expect(vm.state.pendingConfirmation == nil)
        #expect(vm.state.text == "keep draft")
        #expect(vm.requiresReconnect == true)
        #expect(vm.state.isBusy == false)

        vm.state.selectedIntegrationIDs = ["ch-a"]
        vm.state.providerSettings = ["ch-a": .telegram]
        await vm.submit(dryRun: false)
        #expect(await client.publishCalls == 0)

        await client.setIntegrationsHandler { [chB] }
        await vm.loadIntegrations()
        #expect(vm.requiresReconnect == false)
        #expect(vm.state.integrations == [chB])
        await vm.submit(dryRun: false)
        #expect(await client.publishCalls == 1)
    }

    @Test("H94: HTTP 401 on reconcile clears session state, preserves draft, and blocks publish")
    @MainActor
    func authFailure401OnReconcileClearsAndBlocks() async {
        let chA = PostizIntegration(id: "ch-a", name: "Channel A", identifier: "telegram")
        let res = Self.makeReservation(id: "res-401")
        let client = FakePostizUIClient(
            integrationsHandler: { [chA] },
            reconcileHandler: { _ in throw PostizClientError.http(status: 401, code: "unauthorized") }
        )
        let vm = PostizShareViewModel(text: "draft intact", client: client)
        await vm.loadIntegrations()
        vm.state.selectedIntegrationIDs = ["ch-a"]
        vm.state.providerSettings = ["ch-a": .telegram]
        vm.state.lastResult = PostizPublishResult(dryRun: false, replayed: false, reservation: res, preview: nil)
        vm.state.pendingConfirmation = PostizShareConfirmation(mode: .now, integrationIDs: ["ch-a"], authorizationDigest: "d", canonicalPayloadSHA256: "c")

        await vm.reconcile(reservationID: "res-401")
        #expect(vm.state.integrations.isEmpty)
        #expect(vm.state.selectedIntegrationIDs.isEmpty)
        #expect(vm.state.providerSettings.isEmpty)
        #expect(vm.state.lastResult == nil)
        #expect(vm.state.pendingConfirmation == nil)
        #expect(vm.state.text == "draft intact")
        #expect(vm.requiresReconnect == true)
        #expect(vm.state.isBusy == false)

        vm.state.selectedIntegrationIDs = ["ch-a"]
        vm.state.providerSettings = ["ch-a": .telegram]
        await vm.submit(dryRun: false)
        await vm.confirmPending()
        #expect(await client.publishCalls == 0)
    }

    @Test("M32: gated Publish B rejects concurrent Reconcile A and preserves epoch and receipt")
    @MainActor
    func gatedPublishRejectsConcurrentReconcile() async {
        let gate = AsyncGate()
        let res = Self.makeReservation(id: "res-b")
        let expected = PostizPublishResult(dryRun: false, replayed: false, reservation: res, preview: nil)
        let client = FakePostizUIClient(
            publishHandler: { _ in
                await gate.arriveAndWait()
                return expected
            },
            reconcileHandler: { _ in Self.makeReservation(id: "res-a") }
        )
        let vm = PostizShareViewModel(text: "Publish B", client: client)
        vm.state.selectedIntegrationIDs = ["ch-a"]
        vm.state.providerSettings = ["ch-a": .telegram]

        let publishTask = Task { @MainActor in
            await vm.submit(dryRun: false)
            await gate.release()
        }
        await gate.waitForArrival()
        #expect(vm.state.isBusy == true)
        await vm.reconcile(reservationID: "res-a")
        #expect(await client.reconcileCalls == 0)
        #expect(vm.state.isBusy == true)
        await gate.release()
        await publishTask.value
        #expect(vm.state.isBusy == false)
        #expect(vm.state.lastResult == expected)
        #expect(await client.publishCalls == 1)
    }

    @Test("M32: cancelled loadIntegrations drops stale late reply and late 403 while releasing isBusy")
    @MainActor
    func cancelledLoadIntegrationsDropsStaleReplies() async {
        let chA = PostizIntegration(id: "ch-a", name: "Channel A", identifier: "telegram")
        let chStale = PostizIntegration(id: "ch-stale", name: "Stale", identifier: "telegram")
        let gate1 = AsyncGate()
        let client = FakePostizUIClient(
            integrationsHandler: {
                await gate1.arriveAndWait()
                return [chStale]
            },
            reconcileHandler: { _ in Self.makeReservation(id: "res-noop") }
        )
        let vm = PostizShareViewModel(text: "draft", client: client)
        let staleTask = Task { @MainActor in
            await vm.loadIntegrations()
            await gate1.release()
        }
        await gate1.waitForArrival()
        staleTask.cancel()
        await gate1.release()
        await staleTask.value
        #expect(vm.state.integrations.isEmpty)
        #expect(vm.state.errorMessage == nil)
        #expect(vm.state.isBusy == false)

        await client.setIntegrationsHandler { [chA] }
        await vm.loadIntegrations()
        #expect(vm.state.integrations == [chA])

        let gate2 = AsyncGate()
        await client.setIntegrationsHandler {
            await gate2.arriveAndWait()
            throw PostizClientError.http(status: 403, code: "stale_forbidden")
        }
        let cancelledAuthTask = Task { @MainActor in
            await vm.loadIntegrations()
            await gate2.release()
        }
        await gate2.waitForArrival()
        cancelledAuthTask.cancel()
        await gate2.release()
        await cancelledAuthTask.value
        #expect(vm.state.integrations == [chA])
        #expect(vm.requiresReconnect == false)
        #expect(vm.state.isBusy == false)
    }
}

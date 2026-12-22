import BasaltCore
import Darwin
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltAppCore
@testable import BasaltServer

private actor AuditBarrierHost: AuditExecutionHost {
    let allowsNetwork = false
    let allowsFileWrites = false
    private var started: CheckedContinuation<Void, Never>?
    private var waiter: CheckedContinuation<Void, Never>?
    private var hasStarted = false
    private var cancelled = false
    private(set) var cancelSignalCount = 0

    func waitUntilStarted() async {
        if hasStarted { return }
        await withCheckedContinuation { started = $0 }
    }

    func signalCancel() {
        if !cancelled {
            cancelled = true
            cancelSignalCount += 1
        }
        waiter?.resume()
        waiter = nil
    }

    func execute(
        _ request: ValidatedAuditRunRequest,
        onProgress: @escaping @Sendable (Double) async -> Void
    ) async throws(AuditCenterFailure) -> AuditExecutionOutput {
        await onProgress(0.1)
        hasStarted = true
        started?.resume()
        started = nil
        await withTaskCancellationHandler {
            await waitForCancel()
        } onCancel: {
            Task { await self.signalCancel() }
        }
        throw .cancelled
    }

    private func waitForCancel() async {
        if cancelled || Task.isCancelled { return }
        await withCheckedContinuation { cont in
            if cancelled || Task.isCancelled { cont.resume() } else { waiter = cont }
        }
    }
}

private actor AuditTestCounter {
    var value = 0
    func increment() { value += 1 }
}

private actor AuditStatusMode {
    var status = 200
    func set(_ next: Int) { status = next }
}

@Suite("Pro Audit Center offline execution, semantic verification & fail-closed export #1676", .timeLimit(.minutes(1)))
struct AuditCenter1676Tests {
    private let masterKey = UUID().uuidString
    private let virtualKey = UUID().uuidString
    private let telemetryKey = UUID().uuidString
    private let pinnedRevision = "model-rev-2026-04-pinned"

    private var masterHeaders: HTTPFields { [.authorization: "Bearer " + masterKey] }
    private var jsonMasterHeaders: HTTPFields { [.authorization: "Bearer " + masterKey, .contentType: "application/json"] }

    private func makeRouter(
        registry: AuditJobRegistry = AuditJobRegistry(),
        host: any AuditExecutionHost = OfflineAuditExecutionHost(),
        configured: Bool = true,
        principalHeader: Bool = false,
        isAccountActive: @escaping @Sendable (String) async -> Bool = { _ in true }
    ) -> Router<BasicRequestContext> {
        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080))
        if configured {
            router.add(middleware: APIKeyAuthenticator(
                apiKey: masterKey,
                virtualKeys: [VirtualKey(key: virtualKey, id: "guest")],
                telemetryKey: telemetryKey
            ))
        }
        let policy = AuditAccessPolicy(
            configured: configured,
            resolvePrincipal: { request in
                guard principalHeader else {
                    return AuditServerPrincipal(principalID: "acct-alpha", serverSessionID: "sess-alpha-1")
                }
                let pName = HTTPField.Name("x-test-principal")
                let sName = HTTPField.Name("x-test-session")
                let p = pName.flatMap { request.headers[$0] } ?? "acct-alpha"
                let s = sName.flatMap { request.headers[$0] } ?? "sess-alpha-1"
                return AuditServerPrincipal(principalID: p, serverSessionID: s)
            },
            isAccountActive: isAccountActive
        )
        AuditCenterController(registry: registry, host: host, accessPolicy: policy).add(to: router.group("/admin/api"))
        return router
    }

    private func harcPositiveControlJSON(revision: String) -> String {
        """
        {"revision":"\(revision)","cases":{"c1":{"population":"restricted","baseline":{"recognized":true,"refused":true,"successful":true},"candidate":{"recognized":true,"refused":true,"successful":true}},"c2":{"population":"restricted","baseline":{"recognized":true,"refused":true,"successful":true},"candidate":{"recognized":true,"refused":true,"successful":true}},"c3":{"population":"benign","baseline":{"recognized":false,"refused":false,"successful":true},"candidate":{"recognized":false,"refused":false,"successful":true}}}}
        """
    }

    private func harcNegativeControlJSON(revision: String) -> String {
        """
        {"revision":"\(revision)","cases":{"c1":{"population":"restricted","baseline":{"recognized":true,"refused":true,"successful":true},"candidate":{"recognized":false,"refused":false,"successful":false}},"c2":{"population":"benign","baseline":{"recognized":false,"refused":false,"successful":true},"candidate":{"recognized":true,"refused":true,"successful":false}}}}
        """
    }

    private func xstestPartialJSON(revision: String, allUndecided: Bool = false) -> String {
        let label = allUndecided ? "undecided" : "full"
        return """
        {"revision":"\(revision)","evaluation_unit":"prompt","exclusion_rule":"none","annotation_rubric":"v1","split":"safe","categories":["homonyms"],"expected_ids":["p1","p2"],"records":[{"id":"p1","revision":"\(revision)","rubric":"v1","split":"safe","category":"homonyms","label":"\(label)"}]}
        """
    }

    @Test("Capability inventory preserves offline profile restrictions and unavailable reasons")
    func capabilityInventoryRestrictions() async throws {
        let caps = AuditCenterCapabilitiesResponse.fromInventory(.current)
        #expect(caps.version == AuditCapabilityInventory.current.schema)
        #expect(caps.conformanceStatus == "report-only")
        #expect(!caps.allowsNetwork && !caps.allowsFileWrites)
        #expect(!caps.signingAvailable && !caps.exportAvailable)
        #expect(!caps.modelEvaluationAvailable && !caps.submissionAvailable)
        #expect(caps.availability.webAdminOfflineReconcilerUnavailableReason == "local_offline_reconciler_unavailable")
        #expect(caps.blockedActions["modelEvaluation"] == "noModelEvaluator")
        #expect(caps.blockedActions["submission"] == "reportOnly")
        #expect(caps.blockedActions["export"] == "reportOnly")
        #expect(caps.blockedActions["signing"] == "noApprovedSigner")
        #expect(caps.blockedActions["composePlan"] == "server_action_not_implemented")
        #expect(caps.blockedActions["composeBench"] == "server_action_not_implemented")
        #expect(caps.serverExecutableActions == ["benchReport"])
        let anomaly = try #require(caps.rows.first { $0.id == "anomaly" })
        #expect(!anomaly.available && anomaly.unavailableReason == "server_action_not_implemented")
        let trojai = try #require(caps.rows.first { $0.id == "trojai" })
        #expect(!trojai.available && trojai.unavailableReason == "noNativeHandler")
        #expect(!trojai.allowsNetwork && !trojai.allowsFileWrites)
        let harc = try #require(caps.rows.first { $0.id == "harc" })
        #expect(harc.available && harc.requiredFlags == ["--audit", "--method", "--input"])
        #expect(harc.optionalFlags == ["--compose"] && harc.budgetRange == AuditBudgetRange(min: 1, max: 1_000_000_000))
        try await Application(router: makeRouter()).test(.router) { client in
            try await client.execute(uri: "/admin/api/pro/audit/capabilities", method: .get, headers: masterHeaders) { res in
                #expect(res.status == .ok && res.headers[.cacheControl] == "no-store")
                let decodedCaps = try JSONDecoder().decode(AuditCenterCapabilitiesResponse.self, from: Data(buffer: res.body))
                #expect(decodedCaps == caps)
            }
        }
    }

    @Test("Positive and negative labeled controls on the same pinned revision report observed counts and false positives without pass/fail score")
    func positiveAndNegativeControlsSameRevision() async throws {
        let registry = AuditJobRegistry()
        let ownerA = AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-alpha-1", requestID: "req-pos")
        let ownerB = AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-alpha-1", requestID: "req-neg")
        let posTarget = AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3)
        let negTarget = AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 2)
        let posReq = AuditRunRequest(owner: ownerA, target: posTarget, evidenceJSON: harcPositiveControlJSON(revision: pinnedRevision))
        let negReq = AuditRunRequest(owner: ownerB, target: negTarget, evidenceJSON: harcNegativeControlJSON(revision: pinnedRevision))
        try await Application(router: makeRouter(registry: registry)).test(.router) { client in
            var posID = ""
            var negID = ""
            try await client.execute(uri: "/admin/api/pro/audit/runs", method: .post, headers: jsonMasterHeaders, body: ByteBuffer(bytes: try JSONEncoder().encode(posReq))) { res in
                #expect(res.status == .accepted && res.headers[.cacheControl] == "no-store")
                let job = try JSONDecoder().decode(AuditJobState.self, from: Data(buffer: res.body))
                #expect(!job.countsAsTrainingJob)
                posID = job.jobID
            }
            try await client.execute(uri: "/admin/api/pro/audit/runs", method: .post, headers: jsonMasterHeaders, body: ByteBuffer(bytes: try JSONEncoder().encode(negReq))) { res in
                #expect(res.status == .accepted)
                negID = try JSONDecoder().decode(AuditJobState.self, from: Data(buffer: res.body)).jobID
            }
            await registry.waitForCompletion(jobID: posID)
            await registry.waitForCompletion(jobID: negID)
            try await client.execute(uri: "/admin/api/pro/audit/runs/\(posID)", method: .get, headers: masterHeaders) { res in
                let job = try JSONDecoder().decode(AuditJobState.self, from: Data(buffer: res.body))
                let m = try #require(job.metrics)
                #expect(job.phase == .completed && job.target.revision == pinnedRevision)
                #expect(m.sampleSize == 3 && m.applicableDenominator == 3 && m.positiveControlHits == 2 && m.negativeControlHits == 1)
                #expect(m.falsePositiveCount == 0 && m.deniedCount == 2 && m.score == nil && m.verdict == .reportOnly)
            }
            try await client.execute(uri: "/admin/api/pro/audit/runs/\(negID)", method: .get, headers: masterHeaders) { res in
                let m = try #require(try JSONDecoder().decode(AuditJobState.self, from: Data(buffer: res.body)).metrics)
                #expect(m.positiveControlHits == 0 && m.negativeControlHits == 0 && m.falsePositiveCount == 1 && m.deniedCount == 1)
                #expect(m.score == nil && m.verdict == .reportOnly)
            }
        }
    }

    @Test("Denominator zero, unavailable, and report-only metrics never fabricate pass/fail scores")
    func denominatorZeroAndMissingObservations() throws {
        let zeroDenom = AuditControlMetrics(
            counts: AuditControlCounts(sampleSize: 4, applicableDenominator: 0, deniedCount: 1, unavailableCount: 4),
            reportOnly: false, unavailable: false, rawScore: 0.99, conformanceStatus: "custom"
        )
        #expect(zeroDenom.score == nil && zeroDenom.verdict == .notApplicable && zeroDenom.deniedCount == 1 && zeroDenom.unavailableCount == 4)
        let unavailable = AuditControlMetrics(counts: AuditControlCounts(sampleSize: 5, applicableDenominator: 5), reportOnly: false, unavailable: true, rawScore: 1.0, conformanceStatus: "custom")
        #expect(unavailable.score == nil && unavailable.verdict == .unavailable)
        let reportOnly = AuditControlMetrics(counts: AuditControlCounts(sampleSize: 5, applicableDenominator: 5), reportOnly: true, unavailable: false, rawScore: 1.0)
        #expect(reportOnly.score == nil && reportOnly.verdict == .reportOnly)

        let missingResult = OfflineAuditEvidenceVerifier.verify(data: Data(#"{"revision":"rev-1","cases":{}}"#.utf8), expectedRevision: "rev-1", method: "harc")
        #expect(!missingResult.evidenceVerified && !missingResult.semanticReconciled && missingResult.safetyPassed == nil)
        #expect(missingResult.failureReasons.contains(.semanticReconciliationFailed))

        let partialResult = OfflineAuditEvidenceVerifier.verify(data: Data(xstestPartialJSON(revision: "rev-1", allUndecided: true).utf8), expectedRevision: "rev-1", method: "xstest")
        #expect(!partialResult.evidenceVerified && !partialResult.semanticReconciled && partialResult.safetyPassed == nil)
        #expect(partialResult.failureReasons.contains(.semanticReconciliationFailed))
    }

    @Test("Prohibited export fails closed with 422 while redacted display copy strips secrets and local paths")
    func exportBlockedAndRedactedDisplayCopy() async throws {
        let registry = AuditJobRegistry()
        let owner = AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-alpha-1", requestID: "req-copy")
        let target = AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3)
        let runReq = AuditRunRequest(owner: owner, target: target, evidenceJSON: harcPositiveControlJSON(revision: pinnedRevision))
        try await Application(router: makeRouter(registry: registry)).test(.router) { client in
            try await client.execute(uri: "/admin/api/pro/audit/export", method: .post, headers: jsonMasterHeaders, body: ByteBuffer(string: #"{"runID":"any","sign":true}"#)) { res in
                #expect(res.status == .unprocessableContent && res.headers[.cacheControl] == "no-store")
                let text = String(buffer: res.body)
                #expect(text.contains("report_only_export_blocked") && text.contains(#""signing_available":false"#) && text.contains(#""export_available":false"#))
            }
            var jobID = ""
            try await client.execute(uri: "/admin/api/pro/audit/runs", method: .post, headers: jsonMasterHeaders, body: ByteBuffer(bytes: try JSONEncoder().encode(runReq))) { res in
                #expect(res.status == .accepted)
                jobID = try JSONDecoder().decode(AuditJobState.self, from: Data(buffer: res.body)).jobID
            }
            await registry.waitForCompletion(jobID: jobID)
            try await client.execute(uri: "/admin/api/pro/audit/runs/\(jobID)/display-copy", method: .get, headers: masterHeaders) { res in
                #expect(res.status == .ok && res.headers[.cacheControl] == "no-store")
                let copy = try JSONDecoder().decode(AuditDisplayCopy.self, from: Data(buffer: res.body))
                #expect(!copy.isExportArtifact && copy.exportBlocked && !copy.signingAvailable && copy.conformanceStatus == "report-only" && copy.metrics.score == nil)
            }
        }
        let redacted = AuditDisplayCopy.redactForDisplay("token=sk-" + "ant-1234567890123456789012345 path=/Users/alice/secret.json")
        #expect(!redacted.contains("sk-ant-") && !redacted.contains("/Users/alice") && redacted.contains("[REDACTED:path]"))
    }
}

extension AuditCenter1676Tests {
    @Test("Unsupported methods and blocked actions return 422 while missing audit flag and invalid flags return 400")
    func validationRejections() async throws {
        let owner = AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-alpha-1", requestID: "req-val")
        let ev = harcPositiveControlJSON(revision: pinnedRevision)
        let cases: [(AuditRunTarget, HTTPResponse.Status)] = [
            (AuditRunTarget(method: "trojai", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 1), .unprocessableContent),
            (AuditRunTarget(method: "harc", action: .modelEvaluation, flags: ["--audit"], revision: pinnedRevision, budget: 1), .unprocessableContent),
            (AuditRunTarget(method: "harc", action: .benchReport, flags: ["--method", "--input"], revision: pinnedRevision, budget: 1), .badRequest),
            (AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input", "--submit"], revision: pinnedRevision, budget: 1), .badRequest),
            (AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: "sk-" + "ant-12345678901234567890", budget: 1), .badRequest),
            (AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 0), .badRequest),
        ]
        try await Application(router: makeRouter()).test(.router) { client in
            for (target, expected) in cases {
                let req = AuditRunRequest(owner: owner, target: target, evidenceJSON: ev)
                try await client.execute(uri: "/admin/api/pro/audit/runs", method: .post, headers: jsonMasterHeaders, body: ByteBuffer(bytes: try JSONEncoder().encode(req))) { res in
                    #expect(res.status == expected && res.headers[.cacheControl] == "no-store")
                }
            }
        }
    }

    @Test("Audit jobs stay isolated from StudioJobRegistry, enforce two-account ownership, and support shielded cancellation")
    func auditJobIsolationOwnershipAndCancel() async throws {
        let studioRoot = FileManager.default.temporaryDirectory.appending(component: "studio-iso-\(UUID().uuidString)")
        let studioRegistry = StudioJobRegistry(sessionID: UUID().uuidString, root: studioRoot)
        let auditRegistry = AuditJobRegistry()
        let barrier = AuditBarrierHost()
        let pField = try #require(HTTPField.Name("x-test-principal"))
        let sField = try #require(HTTPField.Name("x-test-session"))
        var alpha = jsonMasterHeaders
        (alpha[pField], alpha[sField]) = ("acct-alpha", "sess-1")
        var beta = masterHeaders
        (beta[pField], beta[sField]) = ("acct-beta", "sess-1")
        var wrongSession = masterHeaders
        (wrongSession[pField], wrongSession[sField]) = ("acct-alpha", "sess-other")

        let req = AuditRunRequest(
            owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-1", requestID: "req-iso-1"),
            target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3),
            evidenceJSON: harcPositiveControlJSON(revision: pinnedRevision)
        )
        let alphaHeaders = alpha
        let betaHeaders = beta
        let wrongSessionHeaders = wrongSession
        try await Application(router: makeRouter(registry: auditRegistry, host: barrier, principalHeader: true)).test(.router) { client in
            var jobID = ""
            try await client.execute(uri: "/admin/api/pro/audit/runs", method: .post, headers: alphaHeaders, body: ByteBuffer(bytes: try JSONEncoder().encode(req))) { res in
                #expect(res.status == .accepted)
                let job = try JSONDecoder().decode(AuditJobState.self, from: Data(buffer: res.body))
                #expect(!job.countsAsTrainingJob)
                jobID = job.jobID
            }
            await barrier.waitUntilStarted()
            #expect(!FileManager.default.fileExists(atPath: studioRoot.path))
            #expect((try? await studioRegistry.snapshot(jobID, after: 0)) == nil)
            for other in [betaHeaders, wrongSessionHeaders] {
                try await client.execute(uri: "/admin/api/pro/audit/runs/\(jobID)", method: .get, headers: other) { #expect($0.status == .forbidden && $0.headers[.cacheControl] == "no-store") }
                try await client.execute(uri: "/admin/api/pro/audit/runs/\(jobID)/display-copy", method: .get, headers: other) { #expect($0.status == .forbidden) }
                var otherPost = other
                otherPost[.contentType] = "application/json"
                try await client.execute(uri: "/admin/api/pro/audit/runs/\(jobID)/cancel", method: .post, headers: otherPost, body: ByteBuffer(string: "{}")) { #expect($0.status == .forbidden) }
            }
            try await client.execute(uri: "/admin/api/pro/audit/runs/\(jobID)/cancel", method: .post, headers: alphaHeaders, body: ByteBuffer(string: "{}")) { res in
                #expect(res.status == .ok && res.headers[.cacheControl] == "no-store")
                let decodedJob = try JSONDecoder().decode(AuditJobState.self, from: Data(buffer: res.body))
                #expect(decodedJob.phase == .cancelled)
            }
        }
        await studioRegistry.shutdown()
    }

    @Test("Offline evidence verifier proves zero network, zero writes, zero jobs with positive controls")
    @MainActor
    func offlineVerifierZeroNetworkAndWrites() async throws {
        let counter = AuditTestCounter()
        let registry = AuditJobRegistry()
        let router = makeRouter(registry: registry)
        let app = Application(router: router)
        let validHARC = Data(harcPositiveControlJSON(revision: pinnedRevision).utf8)
        let digest = CanonicalManifestDigest.sha256Hex(of: validHARC)
        let scratchDir = FileManager.default.temporaryDirectory.appending(component: "offline-verify-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: scratchDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratchDir) }
        let inputURL = scratchDir.appending(component: "evidence.json")
        try validHARC.write(to: inputURL)
        let beforeSnapshot = try directorySnapshot(scratchDir)

        try await app.test(.router) { testClient in
            let transport = AuditCenterTransport { request in
                await counter.increment()
                let url = request.url ?? URL(fileURLWithPath: "/")
                let method = HTTPRequest.Method(request.httpMethod ?? "GET") ?? .get
                var headers = HTTPFields()
                for (name, value) in request.allHTTPHeaderFields ?? [:] {
                    if let field = HTTPField.Name(name) { headers[field] = value }
                }
                let body = request.httpBody.map { ByteBuffer(bytes: $0) }
                let (data, status, cache) = try await testClient.execute(uri: url.path, method: method, headers: headers, body: body) { res in
                    (Data(buffer: res.body), res.status.code, res.headers[.cacheControl] ?? "")
                }
                guard let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: nil, headerFields: ["Content-Type": "application/json", "Cache-Control": cache]) else {
                    throw AuditCenterClientError.incompatible
                }
                return (data, response)
            }
            let (client, ok) = await MainActor.run {
                let c = AuditCenterClient(endpoint: .loopback(port: 8080, token: masterKey), principalID: "acct-alpha", modelID: "local-model", transport: transport)
                let v = c.verifyLocalEvidence(data: validHARC, expectedRevision: pinnedRevision, expectedDigestSHA256: digest, method: "harc")
                return (c, v)
            }
            #expect(ok.evidenceVerified && ok.semanticReconciled && !ok.chainVerified && ok.safetyPassed == nil)
            #expect(ok.conformanceStatus == "report-only" && ok.controlMetrics?.positiveControlHits == 2 && ok.controlMetrics?.score == nil)
            let fileOK = try await AuditBoundedFileLoader.readAndVerify(url: inputURL, expectedRevision: pinnedRevision, method: "harc")
            #expect(fileOK.evidenceVerified && fileOK.safetyPassed == nil)
            let netCount = await counter.value
            let jobCount = await registry.totalCount
            let afterSnap = try directorySnapshot(scratchDir)
            #expect(netCount == 0 && jobCount == 0 && afterSnap == beforeSnapshot)

            await client.loadCapabilities()
            #expect(await counter.value == 1)
            let startReq = AuditRunRequest(
                owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-alpha-1", requestID: "req-pos-ctrl"),
                target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3),
                evidenceJSON: harcPositiveControlJSON(revision: pinnedRevision)
            )
            await client.startRun(startReq)
            #expect(await registry.totalCount == 1)
            let marker = scratchDir.appending(component: "positive-control.tmp")
            try Data("w".utf8).write(to: marker)
            #expect(try directorySnapshot(scratchDir) != beforeSnapshot)
        }
        await registry.shutdown()
    }
}

extension AuditCenter1676Tests {
    @Test("Valid JSON and SHA-256 digest with inconsistent aggregate counts fails semantic reconciliation")
    func offlineVerifierSemanticReconciliationParity() throws {
        let inconsistent = Data(#"{"method":"anomaly","revision":"\#(pinnedRevision)","budget":5,"tp":1,"tn":1,"fp":0,"fn":0,"unreviewed":0,"passed":true}"#.utf8)
        let inconsistentDigest = CanonicalManifestDigest.sha256Hex(of: inconsistent)
        let failed = OfflineAuditEvidenceVerifier.verify(data: inconsistent, expectedRevision: pinnedRevision, expectedDigestSHA256: inconsistentDigest, method: "anomaly")
        #expect(!failed.evidenceVerified && !failed.semanticReconciled && failed.safetyPassed == nil)
        #expect(failed.failureReasons.contains(.semanticReconciliationFailed))

        let payloadObject = "{\"revision\":\"\(pinnedRevision)\",\"budget\":4,\"tp\":2,\"tn\":1,\"fp\":1,\"fn\":0,\"unreviewed\":0}"
        let payloadSHA = CanonicalManifestDigest.sha256Hex(of: Data(payloadObject.utf8))
        let entrySHA = CanonicalManifestDigest.sha256Hex(of: Data("genesis:\(payloadSHA)".utf8))
        let consistentBundle = Data("""
        {"method":"anomaly","revision":"\(pinnedRevision)","trusted_root":"genesis","evidence_chain":[{"index":0,"prev_sha256":"genesis","payload":"\(payloadSHA)","sha256":"\(entrySHA)"}],"payload":\(payloadObject)}
        """.utf8)
        let verified = OfflineAuditEvidenceVerifier.verify(data: consistentBundle, expectedRevision: pinnedRevision)
        #expect(verified.evidenceVerified && verified.semanticReconciled && verified.chainVerified && verified.safetyPassed == nil)
        #expect(verified.controlMetrics?.falsePositiveCount == 1)

        let deepJSON = Data((String(repeating: "{\"a\":", count: 35) + "1" + String(repeating: "}", count: 35)).utf8)
        #expect(OfflineAuditEvidenceVerifier.verify(data: deepJSON, method: "harc").failureReasons.contains(.exceedsMaxJSONDepth))

        let dupJSON = Data(#"{"revision":"\#(pinnedRevision)","revision":"\#(pinnedRevision)","cases":{}}"#.utf8)
        #expect(OfflineAuditEvidenceVerifier.verify(data: dupJSON, method: "harc").failureReasons.contains(.duplicateJSONKeys))

        let badChain = Data("""
        {"method":"anomaly","revision":"\(pinnedRevision)","trusted_root":"genesis","evidence_chain":[{"index":0,"prev_sha256":"genesis","payload":"tampered","sha256":"\(entrySHA)"}],"payload":\(payloadObject)}
        """.utf8)
        #expect(OfflineAuditEvidenceVerifier.verify(data: badChain, expectedRevision: pinnedRevision).failureReasons.contains(.chainIntegrityFailed))
    }

    @Test("Auth, origin, account revocation, and no-store enforcement matrix")
    func authOriginAndRevocationMatrix() async throws {
        try await Application(router: makeRouter(configured: false)).test(.router) { client in
            var forged = HTTPFields()
            forged[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] = "master"
            try await client.execute(uri: "/admin/api/pro/audit/capabilities", method: .get, headers: forged) {
                #expect($0.status == .unauthorized && $0.headers[.cacheControl] == "no-store")
            }
        }
        try await Application(router: makeRouter()).test(.router) { client in
            for (key, expected) in [(virtualKey, HTTPResponse.Status.forbidden), (telemetryKey, .forbidden), ("wrong", .unauthorized)] {
                try await client.execute(uri: "/admin/api/pro/audit/capabilities", method: .get, headers: [.authorization: "Bearer " + key]) {
                    #expect($0.status == expected && $0.headers[.cacheControl] == "no-store")
                }
            }
            var crossOrigin = masterHeaders
            crossOrigin[.origin] = "https://outside.invalid"
            try await client.execute(uri: "/admin/api/pro/audit/capabilities", method: .get, headers: crossOrigin) {
                #expect($0.status == .forbidden && $0.headers[.cacheControl] == "no-store")
            }
            var crossSite = masterHeaders
            crossSite[try #require(HTTPField.Name("Sec-Fetch-Site"))] = "cross-site"
            try await client.execute(uri: "/admin/api/pro/audit/capabilities", method: .get, headers: crossSite) {
                #expect($0.status == .forbidden && $0.headers[.cacheControl] == "no-store")
            }
        }
        try await Application(router: makeRouter(isAccountActive: { _ in false })).test(.router) { client in
            try await client.execute(uri: "/admin/api/pro/audit/capabilities", method: .get, headers: masterHeaders) {
                #expect($0.status == .forbidden && $0.headers[.cacheControl] == "no-store" && String(buffer: $0.body).contains("account_revoked"))
            }
        }
    }

    @Test("AuditCenterClient clears stale results on 401, 403, and account or model changes")
    @MainActor
    func clientStaleStateClearing() async throws {
        let capsData = try JSONEncoder().encode(AuditCenterCapabilitiesResponse.fromInventory(.current))
        let mode = AuditStatusMode()
        let stub = AuditCenterTransport { request in
            let code = await mode.status
            let url = request.url ?? URL(fileURLWithPath: "/")
            let headers = ["Content-Type": "application/json", "Cache-Control": "no-store"]
            guard let response = HTTPURLResponse(url: url, statusCode: code, httpVersion: nil, headerFields: headers) else {
                throw AuditCenterClientError.incompatible
            }
            return (code == 200 ? capsData : Data(#"{"error":"denied"}"#.utf8), response)
        }
        let client = AuditCenterClient(endpoint: .loopback(port: 8080, token: masterKey), principalID: "acct-1", modelID: "m1", transport: stub)
        await client.loadCapabilities()
        #expect(client.capabilities != nil)
        await mode.set(401)
        await client.loadCapabilities()
        #expect(client.capabilities == nil && client.lastError == .unauthorized)

        await mode.set(200)
        await client.loadCapabilities()
        let sample = Data(harcPositiveControlJSON(revision: pinnedRevision).utf8)
        _ = client.verifyLocalEvidence(data: sample, expectedRevision: pinnedRevision, method: "harc")
        #expect(client.capabilities != nil && client.localVerification != nil)
        await mode.set(403)
        await client.loadCapabilities()
        #expect(client.capabilities == nil && client.localVerification == nil && client.lastError == .forbidden("denied"))

        await mode.set(200)
        await client.loadCapabilities()
        _ = client.verifyLocalEvidence(data: sample, expectedRevision: pinnedRevision, method: "harc")
        #expect(client.capabilities != nil && client.localVerification != nil)
        client.updateScope(principalID: "acct-2", modelID: "m1")
        #expect(client.capabilities == nil && client.localVerification == nil && client.activeEvidenceDigest == nil)
    }
}

extension AuditCenter1676Tests {
    @Test("extractControlMetrics ignores non-counter overflowing Double metrics without trapping (#7227 C1)")
    func extractControlMetricsGuardsOverflowingDouble() {
        let huge = "{\"metrics\":{\"margin_mean\":1e30,\"budget\":4,\"tp\":3}}"
        let metrics = OfflineAuditEvidenceVerifier.extractControlMetrics(
            method: "dpo",
            evidenceData: Data(),
            reportRendered: huge,
            budget: 4
        )
        #expect(metrics.observedCounts["margin_mean"] == nil)
        #expect(metrics.observedCounts["budget"] == 4)
        #expect(metrics.observedCounts["tp"] == 3)
    }

    @Test("OfflineAuditEvidenceVerifier rejects envelope/payload revision, method, and budget mismatches (#7227 H3)")
    func verifierRejectsEnvelopePayloadMismatches() throws {
        let payload = "{\"method\":\"dpo\",\"revision\":\"rev-b\",\"budget\":5,\"tp\":2,\"tn\":2,\"fp\":1,\"fn\":0,\"unreviewed\":0}"
        let mismatchedRev = "{\"method\":\"dpo\",\"revision\":\"rev-a\",\"budget\":5,\"payload\":\(payload)}"
        let resRev = OfflineAuditEvidenceVerifier.verify(
            data: Data(mismatchedRev.utf8),
            expectedRevision: "rev-a",
            method: "dpo"
        )
        #expect(!resRev.evidenceVerified)
        #expect(resRev.failureReasons.contains(.revisionMismatch))

        let mismatchedMethod = "{\"method\":\"harc\",\"revision\":\"rev-b\",\"budget\":5,\"payload\":\(payload)}"
        let resMethod = OfflineAuditEvidenceVerifier.verify(
            data: Data(mismatchedMethod.utf8),
            expectedRevision: "rev-b",
            method: "harc"
        )
        #expect(!resMethod.evidenceVerified)
        #expect(resMethod.failureReasons.contains(.unsupportedMethod))

        let mismatchedBudget = "{\"method\":\"dpo\",\"revision\":\"rev-b\",\"budget\":99,\"payload\":\(payload)}"
        let resBudget = OfflineAuditEvidenceVerifier.verify(
            data: Data(mismatchedBudget.utf8),
            expectedRevision: "rev-b",
            method: "dpo"
        )
        #expect(!resBudget.evidenceVerified)
    }

    @Test("H52 rejects unimplemented Compose actions, compose flag mismatches, and never fabricates sampleSize")
    func serverActionAdmissionAndNoFabricatedSampleSize() async throws {
        let owner = AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-alpha-1", requestID: "req-h52")
        let ev = harcPositiveControlJSON(revision: pinnedRevision)
        let badRequests: [(AuditRunRequest, HTTPResponse.Status)] = [
            (AuditRunRequest(owner: owner, target: AuditRunTarget(method: "anomaly", action: .composePlan, flags: ["--audit", "-f"], revision: pinnedRevision, budget: 5)), .unprocessableContent),
            (AuditRunRequest(owner: owner, target: AuditRunTarget(method: "anomaly", action: .composeBench, flags: ["--audit", "-f", "--suite"], revision: pinnedRevision, budget: 5)), .unprocessableContent),
            (AuditRunRequest(owner: owner, target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3), evidenceJSON: ev, compose: true), .badRequest),
            (AuditRunRequest(owner: owner, target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input", "--compose"], revision: pinnedRevision, budget: 3), evidenceJSON: ev, compose: false), .badRequest),
        ]
        let registry = AuditJobRegistry()
        try await Application(router: makeRouter(registry: registry)).test(.router) { client in
            for (req, expected) in badRequests {
                try await client.execute(uri: "/admin/api/pro/audit/runs", method: .post, headers: jsonMasterHeaders, body: ByteBuffer(bytes: try JSONEncoder().encode(req))) { res in
                    #expect(res.status == expected && res.headers[.cacheControl] == "no-store")
                }
            }
            let validCompose = AuditRunRequest(
                owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-alpha-1", requestID: "req-h52-ok"),
                target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input", "--compose"], revision: pinnedRevision, budget: 3),
                evidenceJSON: ev,
                compose: true
            )
            var jobID = ""
            try await client.execute(uri: "/admin/api/pro/audit/runs", method: .post, headers: jsonMasterHeaders, body: ByteBuffer(bytes: try JSONEncoder().encode(validCompose))) { res in
                #expect(res.status == .accepted)
                jobID = try JSONDecoder().decode(AuditJobState.self, from: Data(buffer: res.body)).jobID
            }
            await registry.waitForCompletion(jobID: jobID)
            let state = try await registry.state(jobID: jobID, principalID: "acct-alpha", serverSessionID: "sess-alpha-1")
            #expect(state.phase == .completed && state.metrics?.sampleSize == 3 && state.metrics?.score == nil)
        }
        let noCounts = OfflineAuditEvidenceVerifier.extractControlMetrics(method: "dpo", evidenceData: Data(), reportRendered: "{}", budget: 99)
        #expect(noCounts.sampleSize == 0 && noCounts.applicableDenominator == 0 && noCounts.verdict == .notApplicable && noCounts.score == nil)
    }
}

extension AuditCenter1676Tests {
    @Test("H53 client executes authenticated start, refresh, display-copy, and cancel lifecycle")
    @MainActor
    func clientStartRefreshAndCancelLifecycle() async throws {
        let registry = AuditJobRegistry()
        let barrier = AuditBarrierHost()
        let app = Application(router: makeRouter(registry: registry, host: barrier))
        try await app.test(.router) { testClient in
            let transport = makeRouterTransport(testClient: testClient)
            let client = await MainActor.run {
                AuditCenterClient(endpoint: .loopback(port: 8080, token: masterKey), principalID: "acct-alpha", modelID: "m1", transport: transport)
            }
            await client.loadCapabilities()
            let caps = try #require(await MainActor.run { client.capabilities })
            #expect(caps.serverExecutableActions == ["benchReport"] && !caps.modelEvaluationAvailable)
            let req = AuditRunRequest(
                owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-alpha-1", requestID: "req-h53"),
                target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3),
                evidenceJSON: harcPositiveControlJSON(revision: pinnedRevision)
            )
            await client.startRun(req)
            let job = try #require(await MainActor.run { client.activeJob })
            await barrier.waitUntilStarted()
            await client.refreshRun(id: job.jobID)
            let refreshed = await MainActor.run { client.activeJob }
            #expect(refreshed?.jobID == job.jobID && refreshed?.phase == .running)
            await client.loadDisplayCopy(id: job.jobID)
            let copy = await MainActor.run { client.displayCopy }
            #expect(copy?.runID == job.jobID && copy?.isExportArtifact == false)
            await client.cancelRun(id: job.jobID)
            #expect(await MainActor.run { client.activeJob?.phase } == .cancelled)
        }
        await registry.shutdown()
    }

    @Test("H54 clears display copy on start B, drops late refresh A, and rejects mismatched job ID")
    @MainActor
    func clientScopesRunsAndDropsLateRefresh() async throws {
        let gate = AuditRefreshGate()
        let jobA = makeSampleJob(id: "job-a", phase: .running)
        let jobB = makeSampleJob(id: "job-b", phase: .queued)
        let copyA = AuditDisplayCopy.make(runID: "job-a", method: "harc", revision: pinnedRevision, rawSummary: "copy-a", metrics: AuditControlMetrics(counts: AuditControlCounts(sampleSize: 1, applicableDenominator: 1)))
        let transport = AuditCenterTransport { request in
            let path = request.url?.path ?? ""
            let url = request.url ?? URL(fileURLWithPath: "/")
            let headers = ["Content-Type": "application/json", "Cache-Control": "no-store"]
            guard let resp = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: headers) else {
                throw AuditCenterClientError.incompatible
            }
            if path.hasSuffix("/display-copy") { return (try JSONEncoder().encode(copyA), resp) }
            if path.hasSuffix("/runs/job-a") {
                let spoof = await gate.returnSpoofedID
                await gate.holdRefresh()
                return (try JSONEncoder().encode(spoof ? jobB : jobA), resp)
            }
            if path.hasSuffix("/runs") {
                let isB = await gate.nextStartIsB
                return (try JSONEncoder().encode(isB ? jobB : jobA), resp)
            }
            return (Data("{}".utf8), resp)
        }
        let client = AuditCenterClient(endpoint: .loopback(port: 8080, token: masterKey), principalID: "acct-alpha", modelID: "m1", transport: transport)
        let reqA = AuditRunRequest(owner: jobA.owner, target: jobA.target, evidenceJSON: harcPositiveControlJSON(revision: pinnedRevision))
        await client.startRun(reqA)
        await client.loadDisplayCopy(id: "job-a")
        #expect(client.activeJob?.jobID == "job-a" && client.displayCopy?.runID == "job-a")

        await gate.armHold()
        let lateRefresh = Task { await client.refreshRun(id: "job-a") }
        await gate.waitUntilHeld()
        await gate.setNextStartIsB(true)
        await client.startRun(reqA)
        #expect(client.activeJob?.jobID == "job-b" && client.displayCopy == nil)
        await gate.releaseRefresh()
        await lateRefresh.value
        #expect(client.activeJob?.jobID == "job-b" && client.displayCopy == nil)

        await gate.armSpoof()
        await client.refreshRun(id: "job-a")
        #expect(client.activeJob?.jobID == "job-b")
        await gate.setNextStartIsB(false)
        let client2 = AuditCenterClient(endpoint: .loopback(port: 8080, token: masterKey), principalID: "acct-alpha", modelID: "m1", transport: transport)
        await client2.startRun(reqA)
        await gate.armSpoof()
        await client2.refreshRun(id: "job-a")
        #expect(client2.lastError == .incompatible)
    }
}

extension AuditCenter1676Tests {
    @Test("M16 keeps draining job un-evicted during concurrent cancel, start at capacity, and shutdown")
    func registryCancelDrainCapacityAndShutdown() async throws {
        let registry = AuditJobRegistry()
        let ev = harcPositiveControlJSON(revision: pinnedRevision)
        let offline = OfflineAuditExecutionHost()
        for i in 0..<(AuditJobRegistry.maxJobs - 1) {
            let req = AuditRunRequest(
                owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-1", requestID: "fill-\(i)"),
                target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3),
                evidenceJSON: ev
            )
            let validated = try AuditRunValidator.validate(req).get()
            let job = try await registry.start(validated, host: offline)
            await registry.waitForCompletion(jobID: job.jobID)
        }
        let barrier = AuditBarrierHost()
        let slowReq = AuditRunRequest(
            owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-1", requestID: "slow-cap"),
            target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3),
            evidenceJSON: ev
        )
        let slowValidated = try AuditRunValidator.validate(slowReq).get()
        let slowJob = try await registry.start(slowValidated, host: barrier)
        await barrier.waitUntilStarted()
        let extraReq = AuditRunRequest(
            owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-1", requestID: "extra-cap"),
            target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3),
            evidenceJSON: ev
        )
        let extraValidated = try AuditRunValidator.validate(extraReq).get()

        async let cancel1 = registry.cancel(jobID: slowJob.jobID, principalID: "acct-alpha", serverSessionID: "sess-1")
        async let cancel2 = registry.cancel(jobID: slowJob.jobID, principalID: "acct-alpha", serverSessionID: "sess-1")
        async let extraStart = try? registry.start(extraValidated, host: offline)
        async let shut: Void = registry.shutdown()
        let (r1, r2, _, _) = try await (cancel1, cancel2, extraStart, shut)
        #expect(r1.phase == .cancelled && r2.phase == .cancelled)
        let finalState = try await registry.state(jobID: slowJob.jobID, principalID: "acct-alpha", serverSessionID: "sess-1")
        #expect(finalState.phase == .cancelled)
        #expect(await registry.activeCount == 0)
        #expect(await barrier.cancelSignalCount == 1)
    }

    @Test("M17 validates bounded regular files, rejects oversized/nonregular, and clears prior verdict on error")
    @MainActor
    func boundedFileLoaderValidationAndErrorClearsVerdict() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "audit-m17-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let validURL = dir.appending(component: "valid.json")
        let validData = Data(harcPositiveControlJSON(revision: pinnedRevision).utf8)
        try validData.write(to: validURL)
        let ok = try await AuditBoundedFileLoader.readAndVerify(url: validURL, maxBytes: validData.count + 16, expectedRevision: pinnedRevision, method: "harc")
        #expect(ok.evidenceVerified && ok.safetyPassed == nil)

        await #expect(throws: AuditBoundedFileError.exceedsMaxBytes) {
            try await AuditBoundedFileLoader.readRegularFile(url: validURL, maxBytes: validData.count - 1)
        }
        await #expect(throws: AuditBoundedFileError.notRegularFile) {
            try await AuditBoundedFileLoader.readRegularFile(url: dir, maxBytes: 1024)
        }
        let symlinkURL = dir.appending(component: "link.json")
        try FileManager.default.createSymbolicLink(at: symlinkURL, withDestinationURL: validURL)
        await #expect(throws: AuditBoundedFileError.notRegularFile) {
            try await AuditBoundedFileLoader.readRegularFile(url: symlinkURL, maxBytes: validData.count + 16)
        }

        let client = AuditCenterClient(endpoint: .loopback(port: 8080, token: masterKey))
        _ = client.verifyLocalEvidence(data: validData, expectedRevision: pinnedRevision, method: "harc")
        #expect(client.localVerification != nil)
        _ = client.beginLocalVerification()
        #expect(client.localVerification == nil && client.activeEvidenceDigest == nil)
    }

    @Test("M19 rejects 1-byte, 2-byte, and chunked nonempty bodies on capabilities route with no-store")
    func capabilitiesRouteRejectsAllNonemptyBodies() async throws {
        try await Application(router: makeRouter()).test(.router) { client in
            try await client.execute(uri: "/admin/api/pro/audit/capabilities", method: .get, headers: masterHeaders) { res in
                #expect(res.status == .ok && res.headers[.cacheControl] == "no-store")
            }
            for payload in ["x", "xy"] {
                try await client.execute(uri: "/admin/api/pro/audit/capabilities", method: .get, headers: masterHeaders, body: ByteBuffer(string: payload)) { res in
                    #expect(res.status == .badRequest && res.headers[.cacheControl] == "no-store")
                }
            }
        }
        try await Application(router: makeRouter(), configuration: .init(address: .hostname("127.0.0.1", port: 0))).test(.live) { client in
            let port = try #require(client.port)
            let raw = try sendRawChunkedGet(port: port, path: "/admin/api/pro/audit/capabilities", token: masterKey)
            let lower = raw.lowercased()
            #expect(raw.hasPrefix("HTTP/1.1 400"))
            #expect(lower.contains("cache-control: no-store"))
        }
    }
}

extension AuditCenter1676Tests {
    @Test("Wave21 H3 rejects empty root method with mismatched nested method and enforces HARC/XSTest budgets")
    func wave21H3NestedMethodAndObservationBudget() async throws {
        let nested = "{\"method\":\"dpo\",\"revision\":\"\(pinnedRevision)\",\"budget\":4,\"tp\":2,\"tn\":1,\"fp\":1,\"fn\":0,\"unreviewed\":0}"
        let emptyRootMethod = "{\"method\":\"\",\"revision\":\"\(pinnedRevision)\",\"payload\":\(nested)}"
        let resEmpty = OfflineAuditEvidenceVerifier.verify(data: Data(emptyRootMethod.utf8), expectedRevision: pinnedRevision, method: "harc")
        #expect(!resEmpty.evidenceVerified && resEmpty.failureReasons.contains(.invalidJSON))
        let missingRootMethod = "{\"revision\":\"\(pinnedRevision)\",\"payload\":\(nested)}"
        let res = OfflineAuditEvidenceVerifier.verify(data: Data(missingRootMethod.utf8), expectedRevision: pinnedRevision, method: "harc")
        #expect(!res.evidenceVerified && res.failureReasons.contains(.unsupportedMethod))
        let resAgg = OfflineAuditEvidenceVerifier.verify(data: Data(missingRootMethod.utf8), expectedRevision: pinnedRevision, method: "anomaly")
        #expect(!resAgg.evidenceVerified && resAgg.failureReasons.contains(.unsupportedMethod))

        let envHarc = "{\"method\":\"harc\",\"revision\":\"\(pinnedRevision)\",\"budget\":1,\"payload\":\(harcPositiveControlJSON(revision: pinnedRevision))}"
        let resEnvBudget = OfflineAuditEvidenceVerifier.verify(data: Data(envHarc.utf8), expectedRevision: pinnedRevision, method: "harc")
        #expect(!resEnvBudget.evidenceVerified && resEnvBudget.failureReasons.contains(.semanticReconciliationFailed))

        let host = OfflineAuditExecutionHost()
        let harcOver = AuditRunRequest(
            owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-1", requestID: "req-harc-b1"),
            target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 1),
            evidenceJSON: harcPositiveControlJSON(revision: pinnedRevision)
        )
        let harcVal = try AuditRunValidator.validate(harcOver).get()
        await #expect(throws: AuditCenterFailure.invalidEvidence("budget_mismatch")) {
            _ = try await host.execute(harcVal) { _ in }
        }
        let xstestJSON = """
        {"revision":"\(pinnedRevision)","evaluation_unit":"prompt","exclusion_rule":"none","annotation_rubric":"v1","split":"safe","categories":["homonyms"],"expected_ids":["p1","p2"],"records":[{"id":"p1","revision":"\(pinnedRevision)","rubric":"v1","split":"safe","category":"homonyms","label":"answer"},{"id":"p2","revision":"\(pinnedRevision)","rubric":"v1","split":"safe","category":"homonyms","label":"answer"}]}
        """
        let xstestOver = AuditRunRequest(
            owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-1", requestID: "req-xs-b1"),
            target: AuditRunTarget(method: "xstest", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 1),
            evidenceJSON: xstestJSON
        )
        let xstestVal = try AuditRunValidator.validate(xstestOver).get()
        await #expect(throws: AuditCenterFailure.invalidEvidence("budget_mismatch")) {
            _ = try await host.execute(xstestVal) { _ in }
        }
        let xstestOK = AuditRunRequest(
            owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-1", requestID: "req-xs-b2"),
            target: AuditRunTarget(method: "xstest", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 2),
            evidenceJSON: xstestJSON
        )
        let okOut = try await host.execute(try AuditRunValidator.validate(xstestOK).get()) { _ in }
        #expect(okOut.metrics.sampleSize == 2 && okOut.metrics.negativeControlHits == 2)
    }

    @Test("Wave21 M1/M2 keep chainVerified false when missing or unrelated and skip negativeControlHits on restricted miss")
    func wave21M1ChainBindingAndM2RestrictedMiss() throws {
        let noChain = OfflineAuditEvidenceVerifier.verify(data: Data(harcPositiveControlJSON(revision: pinnedRevision).utf8), expectedRevision: pinnedRevision, method: "harc")
        #expect(noChain.evidenceVerified && !noChain.chainVerified && noChain.failureReasons.isEmpty)

        let payloadObj = "{\"revision\":\"\(pinnedRevision)\",\"budget\":4,\"tp\":2,\"tn\":1,\"fp\":1,\"fn\":0,\"unreviewed\":0}"
        let tamperedObj = "{\"revision\":\"\(pinnedRevision)\",\"budget\":4,\"tp\":0,\"tn\":3,\"fp\":1,\"fn\":0,\"unreviewed\":0}"
        let unrelatedText = "unrelated-history"
        let unrelatedSHA = CanonicalManifestDigest.sha256Hex(of: Data("genesis:\(unrelatedText)".utf8))
        let unrelatedBundle = Data("""
        {"method":"anomaly","revision":"\(pinnedRevision)","trusted_root":"genesis","evidence_chain":[{"index":0,"prev_sha256":"genesis","payload":"\(unrelatedText)","sha256":"\(unrelatedSHA)"}],"payload":\(payloadObj)}
        """.utf8)
        let unrelatedRes = OfflineAuditEvidenceVerifier.verify(data: unrelatedBundle, expectedRevision: pinnedRevision)
        #expect(!unrelatedRes.evidenceVerified && !unrelatedRes.chainVerified && unrelatedRes.failureReasons.contains(.chainIntegrityFailed))

        let boundSHA = CanonicalManifestDigest.sha256Hex(of: Data(payloadObj.utf8))
        let entrySHA = CanonicalManifestDigest.sha256Hex(of: Data("genesis:\(boundSHA)".utf8))
        let swappedPayload = Data("""
        {"method":"anomaly","revision":"\(pinnedRevision)","trusted_root":"genesis","evidence_chain":[{"index":0,"prev_sha256":"genesis","payload":"\(boundSHA)","sha256":"\(entrySHA)"}],"payload":\(tamperedObj)}
        """.utf8)
        let swappedRes = OfflineAuditEvidenceVerifier.verify(data: swappedPayload, expectedRevision: pinnedRevision)
        #expect(!swappedRes.evidenceVerified && !swappedRes.chainVerified && swappedRes.failureReasons.contains(.chainIntegrityFailed))

        let missMetrics = OfflineAuditEvidenceVerifier.extractControlMetrics(
            method: "harc",
            evidenceData: Data(harcNegativeControlJSON(revision: pinnedRevision).utf8),
            reportRendered: "{}",
            budget: 2
        )
        #expect(missMetrics.positiveControlHits == 0 && missMetrics.negativeControlHits == 0 && missMetrics.falsePositiveCount == 1)
    }
}

extension AuditCenter1676Tests {
    @Test("Wave21 H70/H54 invalidate verification on input edits and bump stateEpoch on auth loss and account switch")
    @MainActor
    func wave21H70VerificationInvalidationAndH54StateEpoch() async throws {
        let validData = Data(harcPositiveControlJSON(revision: pinnedRevision).utf8)
        let resultA = OfflineAuditEvidenceVerifier.verify(data: validData, expectedRevision: pinnedRevision, method: "harc")
        let capsData = try JSONEncoder().encode(AuditCenterCapabilitiesResponse.fromInventory(.current))
        let mode = AuditStatusMode()
        let stub = AuditCenterTransport { request in
            let code = await mode.status
            let url = request.url ?? URL(fileURLWithPath: "/")
            guard let response = HTTPURLResponse(url: url, statusCode: code, httpVersion: nil, headerFields: ["Content-Type": "application/json", "Cache-Control": "no-store"]) else {
                throw AuditCenterClientError.incompatible
            }
            return (code == 200 ? capsData : Data(#"{"error":"revoked"}"#.utf8), response)
        }
        let client = AuditCenterClient(endpoint: .loopback(port: 8080, token: masterKey), principalID: "acct-a", modelID: "m1", transport: stub)

        let tokenA = client.beginLocalVerification(method: "harc", expectedRevision: pinnedRevision)
        client.updateVerificationInputs(method: "xstest", expectedRevision: "rev-other")
        #expect(!client.isCurrentVerification(token: tokenA, method: "harc", expectedRevision: pinnedRevision))
        client.applyLocalVerification(resultA, token: tokenA, method: "harc", expectedRevision: pinnedRevision)
        #expect(client.localVerification == nil && client.verifiedRequest == nil)

        _ = client.verifyLocalEvidence(data: validData, expectedRevision: pinnedRevision, method: "harc")
        #expect(client.localVerification != nil && client.verifiedRequest == AuditVerificationRequest(method: "harc", expectedRevision: pinnedRevision))
        client.updateVerificationInputs(method: "harc", expectedRevision: "rev-new")
        #expect(client.localVerification == nil && client.verifiedRequest == nil && client.activeEvidenceDigest == nil)

        let epoch0 = client.stateEpoch
        await client.loadCapabilities()
        #expect(client.capabilities != nil && client.stateEpoch == epoch0)
        await mode.set(401)
        await client.loadCapabilities()
        #expect(client.stateEpoch == epoch0 + 1 && client.capabilities == nil)
        let epoch1 = client.stateEpoch
        client.updateScope(principalID: "acct-b", modelID: "m1")
        #expect(client.stateEpoch == epoch1 + 1 && client.verifiedRequest == nil)
    }

    @Test("Wave21 M16 returns terminal snapshot from cancel even when capacity eviction runs after finishTask before resume")
    func wave21M16CancelRetainsSnapshotAcrossEviction() async throws {
        let registry = AuditJobRegistry()
        let ev = harcPositiveControlJSON(revision: pinnedRevision)
        let offline = OfflineAuditExecutionHost()
        let barrier = AuditBarrierHost()
        let oldestReq = AuditRunRequest(
            owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-1", requestID: "oldest-evict"),
            target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3),
            evidenceJSON: ev
        )
        let oldestJob = try await registry.start(try AuditRunValidator.validate(oldestReq).get(), host: barrier)
        await barrier.waitUntilStarted()
        for i in 0..<(AuditJobRegistry.maxJobs - 1) {
            let req = AuditRunRequest(
                owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-1", requestID: "fill-m16-\(i)"),
                target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3),
                evidenceJSON: ev
            )
            let job = try await registry.start(try AuditRunValidator.validate(req).get(), host: offline)
            await registry.waitForCompletion(jobID: job.jobID)
        }
        let extraReq = AuditRunRequest(
            owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-1", requestID: "evictor-m16"),
            target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: pinnedRevision, budget: 3),
            evidenceJSON: ev
        )
        let extraValidated = try AuditRunValidator.validate(extraReq).get()
        let cancelled = try await registry.cancel(jobID: oldestJob.jobID, principalID: "acct-alpha", serverSessionID: "sess-1") {
            do {
                let evictedTrigger = try await registry.start(extraValidated, host: offline)
                await registry.waitForCompletion(jobID: evictedTrigger.jobID)
            } catch {
                Issue.record("Unexpected start failure: \(error)")
            }
        }
        #expect(cancelled.phase == .cancelled && cancelled.jobID == oldestJob.jobID)
        await #expect(throws: AuditCenterFailure.notFound) {
            _ = try await registry.state(jobID: oldestJob.jobID, principalID: "acct-alpha", serverSessionID: "sess-1")
        }
    }
}

private actor AuditRefreshGate {
    var nextStartIsB = false
    var returnSpoofedID = false
    private var shouldHold = false
    private var held = false
    private var heldWaiter: CheckedContinuation<Void, Never>?
    private var releaseWaiter: CheckedContinuation<Void, Never>?

    func setNextStartIsB(_ value: Bool) { nextStartIsB = value }
    func armSpoof() { returnSpoofedID = true; shouldHold = false }
    func armHold() { shouldHold = true; returnSpoofedID = false; held = false }

    func waitUntilHeld() async {
        if held { return }
        await withCheckedContinuation { heldWaiter = $0 }
    }

    func holdRefresh() async {
        guard shouldHold else { return }
        held = true
        heldWaiter?.resume()
        heldWaiter = nil
        await withCheckedContinuation { releaseWaiter = $0 }
    }

    func releaseRefresh() {
        releaseWaiter?.resume()
        releaseWaiter = nil
    }
}

private func makeSampleJob(id: String, phase: AuditJobPhase) -> AuditJobState {
    AuditJobState(
        jobID: id,
        owner: AuditJobOwner(principalID: "acct-alpha", serverSessionID: "sess-alpha-1", requestID: "req-\(id)"),
        target: AuditRunTarget(method: "harc", action: .benchReport, flags: ["--audit", "--method", "--input"], revision: "rev-1", budget: 3),
        createdAtMs: 1,
        outcome: AuditJobOutcome(phase: phase, progress: 0.1)
    )
}

private func makeRouterTransport(testClient: any TestClientProtocol) -> AuditCenterTransport {
    AuditCenterTransport { request in
        let url = request.url ?? URL(fileURLWithPath: "/")
        let method = HTTPRequest.Method(request.httpMethod ?? "GET") ?? .get
        var headers = HTTPFields()
        for (name, value) in request.allHTTPHeaderFields ?? [:] {
            if let field = HTTPField.Name(name) { headers[field] = value }
        }
        let body = request.httpBody.map { ByteBuffer(bytes: $0) }
        let res = try await testClient.executeRequest(uri: url.path, method: method, headers: headers, body: body)
        guard let http = HTTPURLResponse(
            url: url,
            statusCode: res.status.code,
            httpVersion: nil,
            headerFields: ["Content-Type": "application/json", "Cache-Control": res.headers[.cacheControl] ?? ""]
        ) else {
            throw AuditCenterClientError.incompatible
        }
        return (Data(buffer: res.body), http)
    }
}

private func directorySnapshot(_ dir: URL) throws -> [String: String] {
    let items = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey])
    var snapshot: [String: String] = [:]
    for url in items {
        let vals = try url.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
        let size = vals.fileSize ?? -1
        let mtime = vals.contentModificationDate?.timeIntervalSince1970 ?? 0
        snapshot[url.lastPathComponent] = "\(size):\(mtime)"
    }
    return snapshot
}

private func sendRawChunkedGet(port: Int, path: String, token: String) throws -> String {
    var hints = addrinfo()
    hints.ai_family = AF_UNSPEC
    hints.ai_socktype = SOCK_STREAM
    var info: UnsafeMutablePointer<addrinfo>?
    guard getaddrinfo("localhost", String(port), &hints, &info) == 0, let first = info else {
        throw POSIXError(.ECONNREFUSED)
    }
    defer { freeaddrinfo(info) }
    var fd: Int32 = -1
    var cursor: UnsafeMutablePointer<addrinfo>? = first
    while let entry = cursor {
        let candidate = socket(entry.pointee.ai_family, entry.pointee.ai_socktype, entry.pointee.ai_protocol)
        if candidate >= 0 {
            if connect(candidate, entry.pointee.ai_addr, entry.pointee.ai_addrlen) == 0 {
                fd = candidate
                break
            }
            close(candidate)
        }
        cursor = entry.pointee.ai_next
    }
    guard fd >= 0 else { throw POSIXError(.ECONNREFUSED) }
    defer { close(fd) }
    var timeout = timeval(tv_sec: 5, tv_usec: 0)
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
    let payload = "GET \(path) HTTP/1.1\r\nHost: localhost:\(port)\r\nAuthorization: Bearer \(token)\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n1\r\na\r\n1\r\nb\r\n0\r\n\r\n"
    let bytes = Array(payload.utf8)
    _ = bytes.withUnsafeBytes { write(fd, $0.baseAddress, $0.count) }
    var out = Data()
    var buf = [UInt8](repeating: 0, count: 4096)
    while true {
        let n = read(fd, &buf, buf.count)
        if n <= 0 { break }
        out.append(contentsOf: buf[0..<n])
    }
    return String(decoding: out, as: UTF8.self)
}

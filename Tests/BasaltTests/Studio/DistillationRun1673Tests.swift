import BasaltAppCore
import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltServer

private func makeScratchDir() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appending(component: "distill-1673-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

private func hexSHA(_ label: String) -> String {
    CanonicalManifestDigest.sha256Hex(of: Data(label.utf8))
}

private func makeValidSpec(
    connectorID: String = "local-studio",
    connectorKind: DistillationConnectorKind = .local,
    destination: String = "local",
    localCorpusSHA: String? = nil
) -> DistillationRunSpec {
    DistillationRunSpec(
        models: DistillationModelBinding(
            teacherID: "mlx-community/gemma-4-27B-it-qat-4bit",
            teacherRevision: "rev-teacher-1",
            studentID: "goodmai/gemma-4-12b-it-PHOTON-4x-MLX",
            studentRevision: "rev-student-1",
            tokenizerCompatibilityDigest: hexSHA("tok-v1")
        ),
        schedule: DistillationSchedule(steps: 16, batchSize: 4, learningRate: 1e-4, dilocoInnerSteps: 8),
        corpus: DistillationCorpusBinding(
            corpusMixID: "sci-mix-v1",
            corpusMixManifestSHA256: hexSHA("mix-v1"),
            selectedRowsFingerprintSHA256: hexSHA("rows-v1"),
            localCorpusContentSHA256: localCorpusSHA
        ),
        resourceEnvelope: DistillationResourceEnvelope(
            estimatedVRAMGiB: 24.0,
            estimatedTransferBytes: 4096,
            estimatedDurationSeconds: 120,
            accelerator: "h100"
        ),
        handoff: DistillationHandoffBinding(
            connectorID: connectorID,
            connectorKind: connectorKind,
            transferManifestDigest: hexSHA("transfer-v1"),
            destinationEndpoint: destination
        )
    )
}

private actor FakeDistillationHost: DistillationRunHost {
    var statuses: [DistillationConnectorStatus]
    var compatible = true
    var incompatibleReason: String?
    var expectedTokenizerDigest = hexSHA("tok-v1")
    var corpusDriftReason: String?
    var localCorpusRoot: URL?
    var localCorpusRelativePath: String?
    var loseAckOnSubmit = false
    var submitAckPhase: DistillationRunPhase = .running
    var pollAck: DistillationProviderAck?
    var cancelAck: DistillationProviderAck?
    var pullSource: DistillationPullSource?
    var localLoadPasses = true
    var submitError: DistillationRunError?
    var onSubmitHook: (@Sendable () -> Void)?
    var cancelGateEnabled = false
    var cancelEntered = false
    var cancelWaiters: [CheckedContinuation<Void, Never>] = []
    var cancelReleaseWaiters: [CheckedContinuation<Void, Never>] = []
    var pullBarrierTarget = 0
    var pullBarrierArrived = 0
    var pullBarrierWaiters: [CheckedContinuation<Void, Never>] = []

    var validateCalls = 0
    var corpusVerifyCalls = 0
    var submitCalls = 0
    var pollCalls = 0
    var cancelCalls = 0
    var pullCalls = 0
    var localLoadCalls = 0
    var compatibilityTransferBytes: Int64?

    init(statuses: [DistillationConnectorStatus] = DistillationConnectorStatus.libraryOnlyStatuses(localAvailable: true)) {
        self.statuses = statuses
    }

    func configureCompatibility(
        compatible: Bool,
        reason: String? = nil,
        tokenizerDigest: String = hexSHA("tok-v1"),
        estimatedTransferBytes: Int64? = nil
    ) {
        self.compatible = compatible
        self.incompatibleReason = reason
        self.expectedTokenizerDigest = tokenizerDigest
        self.compatibilityTransferBytes = estimatedTransferBytes
    }

    func configureCorpusDrift(reason: String?) {
        self.corpusDriftReason = reason
    }

    func configureLocalCorpus(root: URL, relativePath: String) {
        self.localCorpusRoot = root
        self.localCorpusRelativePath = relativePath
    }

    func configureSubmit(loseAck: Bool, phase: DistillationRunPhase = .running, error: DistillationRunError? = nil, hook: (@Sendable () -> Void)? = nil) {
        self.loseAckOnSubmit = loseAck
        self.submitAckPhase = phase
        self.submitError = error
        self.onSubmitHook = hook
    }

    func enableCancelGate() {
        cancelGateEnabled = true
        cancelEntered = false
        cancelWaiters = []
        cancelReleaseWaiters = []
    }

    func waitForCancelEntry() async {
        if cancelEntered { return }
        await withCheckedContinuation { cancelWaiters.append($0) }
    }

    func releaseCancel() {
        cancelGateEnabled = false
        let waiters = cancelReleaseWaiters
        cancelReleaseWaiters = []
        for waiter in waiters { waiter.resume() }
    }

    func enablePullBarrier(count: Int) {
        pullBarrierTarget = count
        pullBarrierArrived = 0
        pullBarrierWaiters = []
    }

    var submitAckSequence: UInt64? = 2

    func configureSubmitAckSequence(_ sequence: UInt64?) {
        submitAckSequence = sequence
    }

    func configurePoll(_ ack: DistillationProviderAck?) {
        self.pollAck = ack
    }

    func configureCancel(_ ack: DistillationProviderAck?) {
        self.cancelAck = ack
    }

    func configurePull(source: DistillationPullSource?, localLoadPasses: Bool = true) {
        self.pullSource = source
        self.localLoadPasses = localLoadPasses
    }

    func connectorStatuses() async -> [DistillationConnectorStatus] {
        statuses
    }

    func validateCompatibility(for spec: DistillationRunSpec) async throws(DistillationRunError) -> DistillationHostCompatibility {
        validateCalls += 1
        return DistillationHostCompatibility(
            compatible: compatible,
            reason: incompatibleReason,
            tokenizerCompatibilityDigest: expectedTokenizerDigest,
            estimatedTransferBytes: compatibilityTransferBytes ?? spec.resourceEnvelope.estimatedTransferBytes,
            executionSteps: DistillationExecutionStep.defaultPlan(for: spec.connectorKind)
        )
    }

    func verifyCorpusIntegrity(for spec: DistillationRunSpec) async throws(DistillationRunError) {
        corpusVerifyCalls += 1
        if let reason = corpusDriftReason {
            throw .corpusDrift(reason)
        }
        if let root = localCorpusRoot, let rel = localCorpusRelativePath, let expected = spec.localCorpusContentSHA256 {
            try DistillationArtifactStager.verifyLocalFileSHA256(relativePath: rel, in: root, expectedSHA256: expected)
        }
    }

    func submitRun(
        _ request: DistillationLaunchRequest,
        preview: DistillationValidationPreview
    ) async throws(DistillationRunError) -> DistillationProviderAck {
        submitCalls += 1
        onSubmitHook?()
        if let submitError { throw submitError }
        if loseAckOnSubmit {
            throw .providerFailed("acknowledgement_lost")
        }
        return DistillationProviderAck(
            providerRunID: "prov-\(request.requestID)",
            phase: submitAckPhase,
            progress: DistillationProgressSummary(step: 1, totalSteps: request.spec.schedule.steps, loss: 1.5),
            sequence: submitAckSequence
        )
    }

    func pollRun(providerRunID: String, connectorID: String) async throws(DistillationRunError) -> DistillationProviderAck {
        pollCalls += 1
        if let pollAck { return pollAck }
        return DistillationProviderAck(
            providerRunID: providerRunID,
            phase: .running,
            progress: DistillationProgressSummary(step: 4, totalSteps: 16, loss: 1.1),
            sequence: 3
        )
    }

    func cancelRun(providerRunID: String, connectorID: String) async throws(DistillationRunError) -> DistillationProviderAck {
        cancelCalls += 1
        if cancelCalls == 1 && cancelGateEnabled {
            cancelEntered = true
            let waiters = cancelWaiters
            cancelWaiters = []
            for waiter in waiters { waiter.resume() }
            await withCheckedContinuation { cancelReleaseWaiters.append($0) }
        }
        if let cancelAck { return cancelAck }
        return DistillationProviderAck(providerRunID: providerRunID, phase: .cancelled, sequence: 5)
    }

    func pullArtifact(
        providerRunID: String,
        connectorID: String,
        stagingRoot: URL
    ) async throws(DistillationRunError) -> DistillationPullSource {
        pullCalls += 1
        if pullBarrierTarget > 0 {
            pullBarrierArrived += 1
            if pullBarrierArrived < pullBarrierTarget {
                await withCheckedContinuation { pullBarrierWaiters.append($0) }
            } else {
                let waiters = pullBarrierWaiters
                pullBarrierWaiters = []
                pullBarrierTarget = 0
                for waiter in waiters { waiter.resume() }
            }
        }
        guard let pullSource else { throw .providerFailed("missing_artifact") }
        return pullSource
    }

    func verifyLocalLoad(stagedFileURL: URL, expectedSHA256: String) async throws(DistillationRunError) -> Bool {
        localLoadCalls += 1
        return localLoadPasses
    }
}

private func makeDistillationRouter(
    registry: DistillationRunRegistryActor,
    masterKey: String?,
    virtualKeys: [VirtualKey] = [],
    telemetryKey: String? = nil,
    resolvePrincipal: @escaping @Sendable (Request) -> String? = DistillationRunsController.defaultPrincipal,
    accountActive: @escaping @Sendable (String) async -> Bool = { _ in true }
) -> Router<BasicRequestContext> {
    let router = Router(context: BasicRequestContext.self)
    router.add(middleware: RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080, allowedOrigins: []))
    if let masterKey, !masterKey.isEmpty {
        router.add(middleware: APIKeyAuthenticator(apiKey: masterKey, virtualKeys: virtualKeys, telemetryKey: telemetryKey))
    }
    let admin = router.group("/admin")
    admin.add(middleware: WebAdminGuardMiddleware(bindPort: 8080, allowedOrigins: []))
    DistillationRunsController(
        registry: registry,
        configured: masterKey?.isEmpty == false,
        serverSessionID: "session-test-0001",
        resolvePrincipal: resolvePrincipal,
        accountActive: accountActive
    ).add(to: admin.group("/api"))
    return router
}

@Suite("Advanced distillation runs and Colab/DiLoCo handoff (#1673)")
struct DistillationRun1673Tests {
    private let prefix = "/admin/api/studio/distillation"
    private let masterKey = "master-secret-key-1673"

    private func authHeaders(_ key: String? = nil) -> HTTPFields {
        var headers: HTTPFields = [.contentType: "application/json"]
        if let token = key ?? Optional(masterKey) {
            headers[.authorization] = "Bearer \(token)"
        }
        return headers
    }

    private func encodeBuffer<T: Encodable>(_ value: T) throws -> ByteBuffer {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return ByteBuffer(bytes: try encoder.encode(value))
    }

    @Test("Missing host reports connectors unavailable and returns 503 on validate and launch")
    func missingHostReturns503() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let registry = DistillationRunRegistryActor(host: UnavailableDistillationRunHost(), stagingRoot: root)
        let router = makeDistillationRouter(registry: registry, masterKey: masterKey)
        let spec = makeValidSpec()
        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: prefix + "/connectors", method: .get, headers: authHeaders()) { response in
                #expect(response.status == .ok)
                #expect(response.headers[.cacheControl] == "no-store")
                let list = try JSONDecoder().decode(DistillationConnectorListResponse.self, from: Data(buffer: response.body))
                #expect(list.connectors.allSatisfy { !$0.available })
            }
            try await client.execute(uri: prefix + "/validate", method: .post, headers: authHeaders(), body: try encodeBuffer(spec)) { response in
                #expect(response.status == .serviceUnavailable)
                #expect(response.headers[.cacheControl] == "no-store")
            }
            let digest = try spec.canonicalLaunchConfirmDigest()
            let launch = DistillationLaunchRequest(requestID: "req-missing-host-1", spec: spec, launchConfirmDigest: digest, confirmLaunch: true)
            try await client.execute(uri: prefix + "/runs", method: .post, headers: authHeaders(), body: try encodeBuffer(launch)) { response in
                #expect(response.status == .serviceUnavailable)
                #expect(response.headers[.cacheControl] == "no-store")
            }
        }
    }

    @Test("Library-only host marks remote connectors unavailable and rejects remote validate with 503")
    func libraryOnlyHostBlocksRemote() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = FakeDistillationHost(statuses: DistillationConnectorStatus.libraryOnlyStatuses(localAvailable: true))
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let router = makeDistillationRouter(registry: registry, masterKey: masterKey)
        let colabSpec = makeValidSpec(connectorID: "colab-handoff", connectorKind: .colab, destination: "https://colab.example.com")
        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: prefix + "/connectors", method: .get, headers: authHeaders()) { response in
                let list = try JSONDecoder().decode(DistillationConnectorListResponse.self, from: Data(buffer: response.body))
                #expect(list.connectors.first(where: { $0.kind == .local })?.available == true)
                #expect(list.connectors.first(where: { $0.kind == .colab })?.available == false)
                #expect(list.connectors.first(where: { $0.kind == .diloco })?.available == false)
            }
            try await client.execute(uri: prefix + "/validate", method: .post, headers: authHeaders(), body: try encodeBuffer(colabSpec)) { response in
                #expect(response.status == .serviceUnavailable)
                #expect(response.headers[.cacheControl] == "no-store")
            }
        }
        #expect(await host.submitCalls == 0)
    }

    @Test("Incompatible teacher, student or tokenizer returns 422 and unconfirmed launch fails closed")
    func incompatibleRecipeAndConfirmationGuard() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = FakeDistillationHost()
        await host.configureCompatibility(compatible: false, reason: "vocab_mismatch")
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let router = makeDistillationRouter(registry: registry, masterKey: masterKey)
        let spec = makeValidSpec()
        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: prefix + "/validate", method: .post, headers: authHeaders(), body: try encodeBuffer(spec)) { response in
                #expect(response.status == .unprocessableContent)
                #expect(response.headers[.cacheControl] == "no-store")
            }
            await host.configureCompatibility(compatible: true, tokenizerDigest: hexSHA("other-tok"))
            try await client.execute(uri: prefix + "/validate", method: .post, headers: authHeaders(), body: try encodeBuffer(spec)) { response in
                #expect(response.status == .unprocessableContent)
            }
            await host.configureCompatibility(compatible: true, tokenizerDigest: hexSHA("tok-v1"))
            let digest = try spec.canonicalLaunchConfirmDigest()
            let unconfirmed = DistillationLaunchRequest(requestID: "req-unconfirmed-1", spec: spec, launchConfirmDigest: digest, confirmLaunch: false)
            try await client.execute(uri: prefix + "/runs", method: .post, headers: authHeaders(), body: try encodeBuffer(unconfirmed)) { response in
                #expect(response.status == .unprocessableContent)
            }
            let wrongDigest = DistillationLaunchRequest(requestID: "req-wrong-digest-1", spec: spec, launchConfirmDigest: hexSHA("stale"), confirmLaunch: true)
            try await client.execute(uri: prefix + "/runs", method: .post, headers: authHeaders(), body: try encodeBuffer(wrongDigest)) { response in
                #expect(response.status == .unprocessableContent)
            }
        }
        #expect(await host.submitCalls == 0)
    }

    @Test("Corpus mix drift and live local file SHA-256 mutation reject launch with 409 corpus_drift before work")
    func corpusDriftRejectsLaunchWith409() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let corpusURL = root.appending(component: "mix.jsonl")
        let originalBytes = Data("{\"text\":\"row1\"}\n".utf8)
        try originalBytes.write(to: corpusURL)
        let originalSHA = CanonicalManifestDigest.sha256Hex(of: originalBytes)

        let host = FakeDistillationHost()
        await host.configureLocalCorpus(root: root, relativePath: "mix.jsonl")
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let router = makeDistillationRouter(registry: registry, masterKey: masterKey)
        let spec = makeValidSpec(localCorpusSHA: originalSHA)

        try await Application(router: router).test(.router) { client in
            let preview = try await client.execute(uri: prefix + "/validate", method: .post, headers: authHeaders(), body: try encodeBuffer(spec)) { response in
                try #require(response.status == .ok)
                return try JSONDecoder().decode(DistillationValidationPreview.self, from: Data(buffer: response.body))
            }
            try Data("{\"text\":\"mutated\"}\n".utf8).write(to: corpusURL)
            let launch = DistillationLaunchRequest(
                requestID: "req-corpus-drift-1",
                spec: spec,
                launchConfirmDigest: preview.launchConfirmDigest,
                confirmLaunch: true
            )
            try await client.execute(uri: prefix + "/runs", method: .post, headers: authHeaders(), body: try encodeBuffer(launch)) { response in
                #expect(response.status == .conflict)
                #expect(response.headers[.cacheControl] == "no-store")
                let err = try JSONDecoder().decode(ErrorResponse.self, from: Data(buffer: response.body))
                #expect(err.error == "corpus_drift")
            }
        }
        #expect(await host.submitCalls == 0)
    }
}

extension DistillationRun1673Tests {
    @Test("Duplicate submission replays idempotently while mismatched payload returns 409")
    func duplicateIdempotencyAndMismatch409() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = FakeDistillationHost()
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let router = makeDistillationRouter(registry: registry, masterKey: masterKey)
        let specA = makeValidSpec()
        var mutableSpecB = makeValidSpec()
        mutableSpecB.schedule.steps = 32
        let specB = mutableSpecB
        let digestA = try specA.canonicalLaunchConfirmDigest()
        let digestB = try specB.canonicalLaunchConfirmDigest()

        try await Application(router: router).test(.router) { client in
            let reqA = DistillationLaunchRequest(requestID: "req-idem-0001", spec: specA, launchConfirmDigest: digestA, confirmLaunch: true)
            let first = try await client.execute(uri: prefix + "/runs", method: .post, headers: authHeaders(), body: try encodeBuffer(reqA)) { response in
                try #require(response.status == .accepted)
                return try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: response.body))
            }
            let replay = try await client.execute(uri: prefix + "/runs", method: .post, headers: authHeaders(), body: try encodeBuffer(reqA)) { response in
                try #require(response.status == .accepted)
                return try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: response.body))
            }
            #expect(first.runID == replay.runID)
            let reqMismatch = DistillationLaunchRequest(requestID: "req-idem-0001", spec: specB, launchConfirmDigest: digestB, confirmLaunch: true)
            try await client.execute(uri: prefix + "/runs", method: .post, headers: authHeaders(), body: try encodeBuffer(reqMismatch)) { response in
                #expect(response.status == .conflict)
                #expect(response.headers[.cacheControl] == "no-store")
                let err = try JSONDecoder().decode(ErrorResponse.self, from: Data(buffer: response.body))
                #expect(err.error == "duplicate_request_mismatch")
            }
        }
        #expect(await host.submitCalls == 1)
    }

    @Test("Lost acknowledgement enters uncertain without double submit and reconciles on GET status")
    func lostAckRecoveryAndReconcile() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = DistillationReceiptStore(directory: root.appending(component: "receipts"))
        let host = FakeDistillationHost()
        await host.configureSubmit(loseAck: true)
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root, receiptStore: store)
        let router = makeDistillationRouter(registry: registry, masterKey: masterKey)
        let spec = makeValidSpec()
        let digest = try spec.canonicalLaunchConfirmDigest()
        let req = DistillationLaunchRequest(requestID: "req-lost-ack-001", spec: spec, launchConfirmDigest: digest, confirmLaunch: true)

        try await Application(router: router).test(.router) { client in
            let uncertain = try await client.execute(uri: prefix + "/runs", method: .post, headers: authHeaders(), body: try encodeBuffer(req)) { response in
                try #require(response.status == .accepted)
                return try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: response.body))
            }
            #expect(uncertain.phase == .uncertain)
            let retry = try await client.execute(uri: prefix + "/runs", method: .post, headers: authHeaders(), body: try encodeBuffer(req)) { response in
                try #require(response.status == .accepted)
                return try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: response.body))
            }
            #expect(retry.runID == uncertain.runID && retry.phase == .uncertain)
            #expect(await host.submitCalls == 1)

            await host.configurePoll(DistillationProviderAck(
                providerRunID: "prov-reconciled-1",
                phase: .running,
                progress: DistillationProgressSummary(step: 7, totalSteps: 16, loss: 0.9),
                sequence: 4
            ))
            let reconciled = try await client.execute(uri: prefix + "/runs/\(uncertain.runID)", method: .get, headers: authHeaders()) { response in
                try #require(response.status == .ok)
                return try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: response.body))
            }
            #expect(reconciled.phase == .running)
            #expect(reconciled.providerRunID == "prov-reconciled-1")
            #expect(reconciled.progress.step == 7)
        }
    }

    @Test("Persisted receipt restores status across registry restart and ignores stale status updates")
    func persistedReceiptRestorationAndCancelPreservesPriorCheckpoint() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let priorSHA = hexSHA("prior-checkpoint-v0")
        let receiptDir = root.appending(component: "receipts")
        let store = DistillationReceiptStore(directory: receiptDir)
        let host = FakeDistillationHost()
        let owner = DistillationRunOwner(principalID: "principal-alpha-01", serverSessionID: "session-test-0001")
        let spec = makeValidSpec()
        let digest = try spec.canonicalLaunchConfirmDigest()
        let req = DistillationLaunchRequest(requestID: "req-persist-0001", spec: spec, launchConfirmDigest: digest, confirmLaunch: true)

        let firstRegistry = DistillationRunRegistryActor(
            host: host, stagingRoot: root, receiptStore: store, initialCheckpointSHA256: priorSHA
        )
        let created = try await firstRegistry.launch(req, owner: owner)
        #expect(created.priorCheckpointSHA256 == priorSHA)

        let restartedRegistry = DistillationRunRegistryActor(
            host: host, stagingRoot: root, receiptStore: store, initialCheckpointSHA256: priorSHA
        )
        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-1", phase: .running, progress: DistillationProgressSummary(step: 0, totalSteps: 16), sequence: 1))
        let staleChecked = try await restartedRegistry.status(runID: created.runID, owner: owner)
        #expect(staleChecked.sequence == created.sequence)

        let cancelled = try await restartedRegistry.cancel(runID: created.runID, owner: owner)
        #expect(cancelled.phase == .cancelled)
        #expect(await restartedRegistry.activeCheckpointSHA256(for: owner.principalID) == priorSHA)
        #expect(cancelled.priorCheckpointSHA256 == priorSHA)
    }
}

extension DistillationRun1673Tests {
    @Test("Pull rejects SHA-256 mismatch, byte mismatch, traversal, symlink and failed local load while preserving prior checkpoint")
    func pullSecurityAndIntegrityRejections() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let priorSHA = hexSHA("prior-safe-ckpt")
        let goodBytes = Data("valid-checkpoint-weights-1673".utf8)
        let goodSHA = CanonicalManifestDigest.sha256Hex(of: goodBytes)

        let host = FakeDistillationHost()
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root, initialCheckpointSHA256: priorSHA)
        let owner = DistillationRunOwner(principalID: "principal-sec-001", serverSessionID: "session-test-0001")
        let spec = makeValidSpec()
        let digest = try spec.canonicalLaunchConfirmDigest()
        let req = DistillationLaunchRequest(requestID: "req-pull-sec-001", spec: spec, launchConfirmDigest: digest, confirmLaunch: true)

        await host.configureSubmit(loseAck: false, phase: .running)
        let running = try await registry.launch(req, owner: owner)
        await host.configurePoll(DistillationProviderAck(
            providerRunID: try #require(running.providerRunID),
            phase: .completed,
            progress: DistillationProgressSummary(step: 16, totalSteps: 16, loss: 0.4),
            expectedByteCount: Int64(goodBytes.count),
            expectedSHA256: goodSHA,
            sequence: 5
        ))
        let completed = try await registry.status(runID: running.runID, owner: owner)
        let pullToken = try #require(completed.pullConfirmToken)
        let confirm = DistillationPullConfirmation(
            pullConfirmToken: pullToken, runID: completed.runID, expectedByteCount: Int64(goodBytes.count), expectedSHA256: goodSHA
        )

        await host.configurePull(source: .data(relativePath: "ckpt.bin", bytes: Data("tampered-checkpoint-weights-1".utf8)))
        await #expect(throws: DistillationRunError.integrityMismatch("sha256_mismatch")) {
            _ = try await registry.pull(confirm, owner: owner)
        }

        await host.configurePull(source: .data(relativePath: "../escape.bin", bytes: goodBytes))
        await #expect(throws: DistillationRunError.pathViolation("unsafe_path_component")) {
            _ = try await registry.pull(confirm, owner: owner)
        }

        let outside = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: outside) }
        let outsideFile = outside.appending(component: "secret.bin")
        try goodBytes.write(to: outsideFile)
        try FileManager.default.createSymbolicLink(at: root.appending(component: "link.bin"), withDestinationURL: outsideFile)
        await host.configurePull(source: .file(relativePath: "link.bin"))
        await #expect(throws: DistillationRunError.pathViolation("symlink_or_unreadable_artifact")) {
            _ = try await registry.pull(confirm, owner: owner)
        }

        try FileManager.default.createSymbolicLink(at: root.appending(component: "linkeddir"), withDestinationURL: outside)
        await host.configurePull(source: .file(relativePath: "linkeddir/secret.bin"))
        await #expect(throws: DistillationRunError.pathViolation("symlink_or_missing_parent_directory")) {
            _ = try await registry.pull(confirm, owner: owner)
        }

        await host.configurePull(source: .data(relativePath: "staged/ckpt.bin", bytes: goodBytes), localLoadPasses: false)
        await #expect(throws: DistillationRunError.integrityMismatch("local_load_verification_failed")) {
            _ = try await registry.pull(confirm, owner: owner)
        }
        #expect(await registry.activeCheckpointSHA256(for: owner.principalID) == priorSHA)
    }

    private func launchCompletedRun(
        host: FakeDistillationHost,
        client: some TestClientProtocol,
        bytes: Data,
        sha: String
    ) async throws -> DistillationRunReceipt {
        let spec = makeValidSpec()
        let req = DistillationLaunchRequest(
            requestID: "req-pub-flow-001", spec: spec, launchConfirmDigest: try spec.canonicalLaunchConfirmDigest(), confirmLaunch: true
        )
        let launched = try await client.execute(uri: prefix + "/runs", method: .post, headers: authHeaders(), body: try encodeBuffer(req)) {
            try #require($0.status == .accepted)
            return try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: $0.body))
        }
        await host.configurePoll(DistillationProviderAck(
            providerRunID: try #require(launched.providerRunID), phase: .completed,
            progress: DistillationProgressSummary(step: 16, totalSteps: 16, loss: 0.3),
            expectedByteCount: Int64(bytes.count), expectedSHA256: sha, sequence: 4
        ))
        return try await client.execute(uri: prefix + "/runs/\(launched.runID)", method: .get, headers: authHeaders()) {
            try #require($0.status == .ok)
            return try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: $0.body))
        }
    }

    @Test("Pull and publish require independent confirmations and typed server-verified staged receipt")
    func independentPullAndPublishConfirmations() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let priorSHA = hexSHA("prior-ckpt-pub")
        let goodBytes = Data("verified-student-adapter-bytes".utf8)
        let goodSHA = CanonicalManifestDigest.sha256Hex(of: goodBytes)
        let host = FakeDistillationHost()
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root, initialCheckpointSHA256: priorSHA)
        let router = makeDistillationRouter(registry: registry, masterKey: masterKey)

        try await Application(router: router).test(.router) { client in
            let completed = try await launchCompletedRun(host: host, client: client, bytes: goodBytes, sha: goodSHA)
            let pullToken = try #require(completed.pullConfirmToken)
            await host.configurePull(source: .data(relativePath: "stage/model.safetensors", bytes: goodBytes), localLoadPasses: true)
            let pullBody = DistillationPullConfirmation(
                pullConfirmToken: pullToken, runID: completed.runID, expectedByteCount: Int64(goodBytes.count), expectedSHA256: goodSHA
            )
            let stagedReceipt = try await client.execute(uri: prefix + "/runs/\(completed.runID)/pull", method: .post, headers: authHeaders(), body: try encodeBuffer(pullBody)) {
                try #require($0.status == .ok)
                #expect($0.headers[.cacheControl] == "no-store")
                return try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: $0.body))
            }
            let staged = try #require(stagedReceipt.stagedArtifact)
            #expect(stagedReceipt.publishedCheckpointSHA256 == nil)
            #expect(await registry.activeCheckpointSHA256(for: stagedReceipt.owner.principalID) == priorSHA)

            var unverified = staged.verifiedReceipt
            unverified.localLoadPassed = false
            for bad in [
                DistillationPublishConfirmation(publishConfirmToken: pullToken, runID: completed.runID, verifiedReceipt: staged.verifiedReceipt),
                DistillationPublishConfirmation(publishConfirmToken: staged.publishConfirmToken, runID: completed.runID, verifiedReceipt: unverified),
            ] {
                try await client.execute(uri: prefix + "/runs/\(completed.runID)/publish", method: .post, headers: authHeaders(), body: try encodeBuffer(bad)) {
                    #expect($0.status == .unprocessableContent)
                }
            }
            let validPub = DistillationPublishConfirmation(publishConfirmToken: staged.publishConfirmToken, runID: completed.runID, verifiedReceipt: staged.verifiedReceipt)
            let published = try await client.execute(uri: prefix + "/runs/\(completed.runID)/publish", method: .post, headers: authHeaders(), body: try encodeBuffer(validPub)) {
                try #require($0.status == .ok)
                #expect($0.headers[.cacheControl] == "no-store")
                return try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: $0.body))
            }
            #expect(published.publishedCheckpointSHA256 == goodSHA && published.priorCheckpointSHA256 == priorSHA)
            #expect(await registry.activeCheckpointSHA256(for: published.owner.principalID) == goodSHA)
        }
    }
}

extension DistillationRun1673Tests {
    private func assertBlockedRoutes(
        _ routes: [(HTTPRequest.Method, String)],
        on client: some TestClientProtocol,
        headers: HTTPFields,
        expected: HTTPResponse.Status
    ) async throws {
        for (method, path) in routes {
            let body = method == .post ? ByteBuffer(string: "{}") : nil
            try await client.execute(uri: prefix + path, method: method, headers: headers, body: body) {
                #expect($0.status == expected)
                #expect($0.headers[.cacheControl] == "no-store")
            }
        }
    }

    @Test("Auth, origin, Sec-Fetch-Site, revoked account and no-store matrix blocks all 7 routes before host mutation")
    func securityMatrixAcrossAllRoutes() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = FakeDistillationHost()
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let virtualKey = "vk-guest-secret-1673"
        let telemetryKey = "telemetry-secret-1673"
        let routes: [(HTTPRequest.Method, String)] = [
            (.get, "/connectors"), (.post, "/validate"), (.post, "/runs"),
            (.get, "/runs/run-12345678"), (.post, "/runs/run-12345678/cancel"),
            (.post, "/runs/run-12345678/pull"), (.post, "/runs/run-12345678/publish"),
        ]
        var mutableForged: HTTPFields = [.contentType: "application/json"]
        mutableForged[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] = "master"
        let forged = mutableForged
        try await Application(router: makeDistillationRouter(registry: registry, masterKey: nil)).test(.router) { client in
            try await assertBlockedRoutes(routes, on: client, headers: forged, expected: .unauthorized)
        }
        let router = makeDistillationRouter(
            registry: registry, masterKey: masterKey,
            virtualKeys: [VirtualKey(key: virtualKey, id: "guest")], telemetryKey: telemetryKey
        )
        try await Application(router: router).test(.router) { client in
            try await assertBlockedRoutes(routes, on: client, headers: authHeaders(virtualKey), expected: .forbidden)
            try await assertBlockedRoutes(routes, on: client, headers: authHeaders(telemetryKey), expected: .forbidden)
            var crossSite = authHeaders()
            if let field = HTTPField.Name("Sec-Fetch-Site") { crossSite[field] = "cross-site" }
            try await assertBlockedRoutes(routes, on: client, headers: crossSite, expected: .forbidden)
            var badOrigin = authHeaders()
            badOrigin[.origin] = "https://evil.example"
            try await assertBlockedRoutes(routes, on: client, headers: badOrigin, expected: .forbidden)
            var plain = authHeaders()
            plain[.contentType] = "text/plain"
            try await client.execute(uri: prefix + "/validate", method: .post, headers: plain, body: ByteBuffer(string: "{}")) {
                #expect($0.status == .unsupportedMediaType && $0.headers[.cacheControl] == "no-store")
            }
        }
        let revokedCheck: [(HTTPRequest.Method, String)] = [(HTTPRequest.Method.get, "/connectors")]
        try await Application(router: makeDistillationRouter(registry: registry, masterKey: masterKey, accountActive: { _ in false })).test(.router) { client in
            try await assertBlockedRoutes(revokedCheck, on: client, headers: authHeaders(), expected: .forbidden)
        }
        let validateCalls = await host.validateCalls
        let submitCalls = await host.submitCalls
        let cancelCalls = await host.cancelCalls
        let pullCalls = await host.pullCalls
        #expect(validateCalls == 0 && submitCalls == 0 && cancelCalls == 0 && pullCalls == 0)
    }

    @Test("Two-account isolation blocks Account B from reading, cancelling, pulling, publishing or replaying Account A runs")
    func twoAccountIsolation() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = FakeDistillationHost()
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let router = makeDistillationRouter(registry: registry, masterKey: masterKey, resolvePrincipal: { request in
            HTTPField.Name("x-test-principal").flatMap { request.headers[values: $0].first } ?? "principal-account-a"
        })
        let spec = makeValidSpec()
        let launch = DistillationLaunchRequest(
            requestID: "req-iso-0001", spec: spec, launchConfirmDigest: try spec.canonicalLaunchConfirmDigest(), confirmLaunch: true
        )
        let keyHeaders = authHeaders()
        @Sendable func headersFor(_ principal: String) -> HTTPFields {
            var h = keyHeaders
            if let field = HTTPField.Name("x-test-principal") { h[field] = principal }
            return h
        }
        try await Application(router: router).test(.router) { client in
            let created = try await client.execute(uri: prefix + "/runs", method: .post, headers: headersFor("principal-account-a"), body: try encodeBuffer(launch)) {
                try #require($0.status == .accepted)
                return try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: $0.body))
            }
            let bHeaders = headersFor("principal-account-b")
            try await client.execute(uri: prefix + "/runs/\(created.runID)", method: .get, headers: bHeaders) {
                #expect($0.status == .forbidden && $0.headers[.cacheControl] == "no-store")
            }
            let pullAttempt = DistillationPullConfirmation(pullConfirmToken: "pull_forged", runID: created.runID, expectedByteCount: 32, expectedSHA256: hexSHA("x"))
            let forgedReceipt = VerifiedStagedCheckpointReceipt(
                runID: created.runID, owner: DistillationRunOwner(principalID: "principal-account-b", serverSessionID: "session-test-0001"),
                stagedSHA256: hexSHA("x"), byteCount: 32, localLoadPassed: true, issuedAtMs: 1
            )
            let pubAttempt = DistillationPublishConfirmation(publishConfirmToken: "pub_forged", runID: created.runID, verifiedReceipt: forgedReceipt)
            let postAttempts: [(String, ByteBuffer)] = [
                ("/runs/\(created.runID)/cancel", ByteBuffer(string: "{}")),
                ("/runs", try encodeBuffer(launch)),
                ("/runs/\(created.runID)/pull", try encodeBuffer(pullAttempt)),
                ("/runs/\(created.runID)/publish", try encodeBuffer(pubAttempt)),
            ]
            for (path, body) in postAttempts {
                try await client.execute(uri: prefix + path, method: .post, headers: bHeaders, body: body) {
                    #expect($0.status == .forbidden && $0.headers[.cacheControl] == "no-store")
                }
            }
        }
        let cancelCount = await host.cancelCalls
        let pullCount = await host.pullCalls
        #expect(cancelCount == 0 && pullCount == 0)
    }
}

private actor FakeClientTransport: DistillationRunTransport {
    let registry: DistillationRunRegistryActor
    let owner: DistillationRunOwner
    var forcedError: DistillationClientError?
    var validateCalls = 0
    var launchCalls = 0
    var lookupCalls = 0
    var fetchCalls = 0
    var forcedLaunchError: DistillationClientError?
    var validateGateActive = false
    var validateEntered = false
    var validateEntryWaiters: [CheckedContinuation<Void, Never>] = []
    var validateReleaseWaiters: [CheckedContinuation<Void, Never>] = []

    init(registry: DistillationRunRegistryActor, owner: DistillationRunOwner) {
        self.registry = registry
        self.owner = owner
    }

    func setForcedError(_ error: DistillationClientError?) {
        self.forcedError = error
    }

    func setForcedLaunchError(_ error: DistillationClientError?) {
        self.forcedLaunchError = error
    }

    func enableValidateGate() {
        validateGateActive = true
        validateEntered = false
        validateEntryWaiters = []
        validateReleaseWaiters = []
    }

    func waitForValidateEntry() async {
        if validateEntered { return }
        await withCheckedContinuation { validateEntryWaiters.append($0) }
    }

    func releaseValidate() {
        validateGateActive = false
        let waiters = validateReleaseWaiters
        validateReleaseWaiters = []
        for waiter in waiters { waiter.resume() }
    }

    func fetchConnectors() async throws(DistillationClientError) -> [DistillationConnectorStatus] {
        if let forcedError { throw forcedError }
        return await registry.connectors()
    }

    func validate(_ spec: DistillationRunSpec) async throws(DistillationClientError) -> DistillationValidationPreview {
        validateCalls += 1
        if validateGateActive {
            validateEntered = true
            let waiters = validateEntryWaiters
            validateEntryWaiters = []
            for waiter in waiters { waiter.resume() }
            await withCheckedContinuation { validateReleaseWaiters.append($0) }
        }
        if let forcedError { throw forcedError }
        do { return try await registry.validate(spec) } catch { throw .incompatibleRecipe }
    }

    func launch(_ request: DistillationLaunchRequest) async throws(DistillationClientError) -> DistillationRunReceipt {
        launchCalls += 1
        if let forcedError { throw forcedError }
        if let forcedLaunchError {
            _ = try? await registry.launch(request, owner: owner)
            throw forcedLaunchError
        }
        do { return try await registry.launch(request, owner: owner) } catch { throw .conflict }
    }

    func lookupLaunch(requestID: String, launchConfirmDigest: String) async throws(DistillationClientError) -> DistillationRunReceipt {
        lookupCalls += 1
        if let forcedError { throw forcedError }
        do {
            return try await registry.lookupByRequest(requestID: requestID, launchConfirmDigest: launchConfirmDigest, owner: owner)
        } catch .forbiddenOwnership {
            throw .forbidden
        } catch .duplicateRequestMismatch {
            throw .duplicateRequestMismatch
        } catch .notFound {
            throw .notFound
        } catch {
            throw .invalidRequest
        }
    }

    func fetchRun(runID: String) async throws(DistillationClientError) -> DistillationRunReceipt {
        fetchCalls += 1
        if let forcedError { throw forcedError }
        do { return try await registry.status(runID: runID, owner: owner) } catch { throw .notFound }
    }

    func cancelRun(runID: String) async throws(DistillationClientError) -> DistillationRunReceipt {
        if let forcedError { throw forcedError }
        do { return try await registry.cancel(runID: runID, owner: owner) } catch { throw .conflict }
    }

    func pullRun(_ confirmation: DistillationPullConfirmation) async throws(DistillationClientError) -> DistillationRunReceipt {
        if let forcedError { throw forcedError }
        do { return try await registry.pull(confirmation, owner: owner) } catch { throw .integrityMismatch }
    }

    func publishRun(_ confirmation: DistillationPublishConfirmation) async throws(DistillationClientError) -> DistillationRunReceipt {
        if let forcedError { throw forcedError }
        do { return try await registry.publish(confirmation, owner: owner) } catch { throw .confirmationRequired }
    }
}

extension DistillationRun1673Tests {
    @Test("Mode switch, validate and reconnect never launch or upload weights, and 401/403 clears stale client state")
    @MainActor
    func clientModeSwitchReconnectAndAuthLoss() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = FakeDistillationHost()
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let owner = DistillationRunOwner(principalID: "principal-ui-0001", serverSessionID: "session-test-0001")
        let transport = FakeClientTransport(registry: registry, owner: owner)
        let spec = makeValidSpec()
        let vm = DistillationRunViewModel(mode: .advanced, spec: spec, transport: transport)

        await vm.loadConnectors()
        await vm.validate()
        vm.switchMode(.simple)
        vm.switchMode(.advanced)
        #expect(await transport.launchCalls == 0)
        #expect(vm.preview != nil)

        await vm.confirmAndLaunch(confirmLaunch: false)
        #expect(await transport.launchCalls == 0)
        #expect(vm.lastError == .confirmationRequired)

        await vm.confirmAndLaunch(confirmLaunch: true)
        let runID = try #require(vm.activeRun?.runID)
        #expect(await transport.launchCalls == 1)

        vm.switchMode(.simple)
        vm.switchMode(.advanced)
        await vm.reconnect()
        #expect(vm.activeRun?.runID == runID)
        #expect(await transport.launchCalls == 1)
        #expect(await transport.fetchCalls == 1)

        await transport.setForcedError(.unauthorized)
        await vm.reconnect()
        #expect(vm.lastError == .unauthorized)
        #expect(vm.connectors.isEmpty && vm.preview == nil && vm.activeRun == nil && vm.pendingRequestID == nil)

        await transport.setForcedError(.forbidden)
        await vm.loadConnectors()
        #expect(vm.lastError == .forbidden)
        #expect(vm.connectors.isEmpty && vm.preview == nil && vm.activeRun == nil)

        let redacted = DistillationEndpointRedactor.redact("https://user:secret@colab.example.com:8443/run?token=abc")
        #expect(redacted == "https://colab.example.com:8443")
        #expect(DistillationEndpointRedactor.redact("/Users/alice/private/ckpt") == "[redacted-local-path]")
    }

    @Test("H29: rejects query, fragment, userinfo and malformed escapes while binding canonical path and connector")
    func h29EndpointValidationAndCanonicalDigest() throws {
        var specA = makeValidSpec(connectorID: "colab-a", connectorKind: .colab, destination: "https://colab.example.com/team-a")
        var specB = specA
        specB.handoff.destinationEndpoint = "https://colab.example.com/team-b"
        var specC = specA
        specC.handoff.connectorID = "colab-c"
        var specEncodedSlash = specA
        specEncodedSlash.handoff.destinationEndpoint = "https://colab.example.com/team%2fa"
        var specEncodedSlashUpper = specA
        specEncodedSlashUpper.handoff.destinationEndpoint = "https://colab.example.com/team%2Fa"
        var specLiteralSlash = specA
        specLiteralSlash.handoff.destinationEndpoint = "https://colab.example.com/team/a"
        var specUnreserved = specA
        specUnreserved.handoff.destinationEndpoint = "https://colab.example.com/%74eam-a"
        #expect(try specA.canonicalLaunchConfirmDigest() != specB.canonicalLaunchConfirmDigest())
        #expect(try specA.canonicalLaunchConfirmDigest() != specC.canonicalLaunchConfirmDigest())
        #expect(try specA.canonicalLaunchConfirmDigest() == specUnreserved.canonicalLaunchConfirmDigest())
        #expect(try specEncodedSlash.canonicalLaunchConfirmDigest() == specEncodedSlashUpper.canonicalLaunchConfirmDigest())
        #expect(try specEncodedSlash.canonicalLaunchConfirmDigest() != specLiteralSlash.canonicalLaunchConfirmDigest())
        #expect(DistillationEndpointRedactor.redact(specA.destinationEndpoint) == "https://colab.example.com")
        for invalid in [
            "https://colab.example.com/run?team=a",
            "https://colab.example.com/run?team=b",
            "https://colab.example.com/run?",
            "https://colab.example.com/run#frag",
            "https://colab.example.com/run#",
            "https://user:pass@colab.example.com/run",
            "https://@colab.example.com/run",
            "https://colab.example.com/bad%ZZpath",
            "https://colab.example.com/a\\b",
        ] {
            specA.handoff.destinationEndpoint = invalid
            #expect(throws: DistillationRunError.invalidRequest("remote_destination_must_be_https_redacted")) {
                try specA.validate()
            }
        }
    }

    @Test("H30: failed initial or second receipt persist fails explicitly without double submit")
    func h30DurablePersistFailures() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let owner = DistillationRunOwner(principalID: "principal-h30", serverSessionID: "sess-h30")
        let readOnlyDir = root.appending(component: "readonly-receipts")
        try FileManager.default.createDirectory(at: readOnlyDir, withIntermediateDirectories: true)
        try FileManager.default.setAttributes([.posixPermissions: 0o500], ofItemAtPath: readOnlyDir.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: readOnlyDir.path) }
        let roHost = FakeDistillationHost()
        let roRegistry = DistillationRunRegistryActor(host: roHost, stagingRoot: root, receiptStore: DistillationReceiptStore(directory: readOnlyDir))
        let spec = makeValidSpec()
        let roReq = DistillationLaunchRequest(requestID: "req-ro-0001", spec: spec, launchConfirmDigest: try spec.canonicalLaunchConfirmDigest(), confirmLaunch: true)
        await #expect(throws: DistillationRunError.conflict("receipt_persist_failed")) {
            _ = try await roRegistry.launch(roReq, owner: owner)
        }
        #expect(await roHost.submitCalls == 0)

        let secondDir = root.appending(component: "second-persist")
        try FileManager.default.createDirectory(at: secondDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: secondDir.path) }
        let host = FakeDistillationHost()
        await host.configureSubmit(loseAck: true, hook: {
            try? FileManager.default.setAttributes([.posixPermissions: 0o500], ofItemAtPath: secondDir.path)
        })
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root, receiptStore: DistillationReceiptStore(directory: secondDir))
        let req = DistillationLaunchRequest(requestID: "req-second-01", spec: spec, launchConfirmDigest: try spec.canonicalLaunchConfirmDigest(), confirmLaunch: true)
        await #expect(throws: DistillationRunError.conflict("receipt_persist_failed")) {
            _ = try await registry.launch(req, owner: owner)
        }
        let replay = try await registry.launch(req, owner: owner)
        #expect(replay.phase == .queued)
        #expect(await host.submitCalls == 1)
    }
}

extension DistillationRun1673Tests {
    @Test("H31: accepts initial seq 0, blocks late nil/duplicate/older acks, guards UInt64.max and terminal freeze")
    func h31ProviderSequenceOrdering() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let owner = DistillationRunOwner(principalID: "principal-h31", serverSessionID: "sess-h31")
        let host = FakeDistillationHost()
        await host.configureSubmitAckSequence(0)
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let spec = makeValidSpec()
        let req = DistillationLaunchRequest(requestID: "req-h31-0001", spec: spec, launchConfirmDigest: try spec.canonicalLaunchConfirmDigest(), confirmLaunch: true)
        let initial = try await registry.launch(req, owner: owner)
        #expect(initial.metadata.providerSequence == 0)

        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h31-0001", phase: .running, progress: DistillationProgressSummary(step: 2, totalSteps: 16), sequence: 0))
        let dupZero = try await registry.status(runID: initial.runID, owner: owner)
        #expect(dupZero.progress.step == 1)

        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h31-0001", phase: .running, progress: DistillationProgressSummary(step: 5, totalSteps: 16), sequence: 2))
        let seqTwo = try await registry.status(runID: initial.runID, owner: owner)
        #expect(seqTwo.metadata.providerSequence == 2 && seqTwo.progress.step == 5)

        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h31-0001", phase: .queued, progress: DistillationProgressSummary(step: 0, totalSteps: 16), sequence: nil))
        let lateNil = try await registry.status(runID: initial.runID, owner: owner)
        #expect(lateNil.phase == .running && lateNil.metadata.providerSequence == 2)

        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h31-0001", phase: .running, progress: DistillationProgressSummary(step: 9, totalSteps: 16), sequence: UInt64.max))
        let atMax = try await registry.status(runID: initial.runID, owner: owner)
        #expect(atMax.metadata.providerSequence == UInt64.max)

        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h31-0001", phase: .completed, progress: DistillationProgressSummary(step: 16, totalSteps: 16), sequence: UInt64.max))
        let blockedAtMax = try await registry.status(runID: initial.runID, owner: owner)
        #expect(blockedAtMax.phase == .running)
    }

    @Test("H32: concurrent cancel coalesces into one provider call and preserves non-terminal running ack")
    func h32CancelCoalescingAndNonTerminalAck() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let owner = DistillationRunOwner(principalID: "principal-h32", serverSessionID: "sess-h32")
        let host = FakeDistillationHost()
        await host.configureCancel(DistillationProviderAck(providerRunID: "prov-req-h32-0001", phase: .running, sequence: 3))
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let spec = makeValidSpec()
        let req = DistillationLaunchRequest(requestID: "req-h32-0001", spec: spec, launchConfirmDigest: try spec.canonicalLaunchConfirmDigest(), confirmLaunch: true)
        let launched = try await registry.launch(req, owner: owner)
        await host.enableCancelGate()

        let firstTask = Task { try await registry.cancel(runID: launched.runID, owner: owner) }
        await host.waitForCancelEntry()
        let secondTask = Task { try await registry.cancel(runID: launched.runID, owner: owner) }
        while await registry.cancelWaiterCount(for: launched.runID) < 2 {
            await Task.yield()
        }
        await host.releaseCancel()
        let first = try await firstTask.value
        let second = try await secondTask.value
        #expect(first.phase == .running && second.phase == .running)
        #expect(await host.cancelCalls == 1)

        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h32-0001", phase: .completed, progress: DistillationProgressSummary(step: 16, totalSteps: 16), sequence: 4))
        let completed = try await registry.status(runID: launched.runID, owner: owner)
        #expect(completed.phase == .completed)
    }

    @Test("H33 and H34: file isolation, concurrent pull token stability, and reverse filename publication restore")
    func h33AndH34IsolationConcurrentPullAndRestore() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let bytes = Data("checkpoint-h33-bytes".utf8)
        let sha = CanonicalManifestDigest.sha256Hex(of: bytes)
        try bytes.write(to: root.appending(component: "ckpt.bin"))
        let isolatedFile = try DistillationArtifactStager.verifyAndStage(
            source: .file(relativePath: "ckpt.bin"), in: root, expectedByteCount: Int64(bytes.count), expectedSHA256: sha, isolationPrefix: "runs/r1/a1"
        )
        #expect(isolatedFile.relativePath == "runs/r1/a1/ckpt.bin")
        #expect(FileManager.default.fileExists(atPath: root.appending(component: "ckpt.bin").path))
        #expect(throws: DistillationRunError.conflict("staging_target_already_exists")) {
            _ = try DistillationArtifactStager.verifyAndStage(
                source: .file(relativePath: "ckpt.bin"), in: root, expectedByteCount: Int64(bytes.count), expectedSHA256: sha, isolationPrefix: "runs/r1/a1"
            )
        }

        let owner = DistillationRunOwner(principalID: "principal-h33", serverSessionID: "sess-h33")
        let host = FakeDistillationHost()
        await host.configurePull(source: .file(relativePath: "ckpt.bin"), localLoadPasses: true)
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let spec = makeValidSpec()
        let req = DistillationLaunchRequest(requestID: "req-h33-0001", spec: spec, launchConfirmDigest: try spec.canonicalLaunchConfirmDigest(), confirmLaunch: true)
        let launched = try await registry.launch(req, owner: owner)
        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h33-0001", phase: .completed, expectedByteCount: Int64(bytes.count), expectedSHA256: sha, sequence: 5))
        let completed = try await registry.status(runID: launched.runID, owner: owner)
        let pullConfirm = DistillationPullConfirmation(pullConfirmToken: try #require(completed.pullConfirmToken), runID: completed.runID, expectedByteCount: Int64(bytes.count), expectedSHA256: sha)
        await host.enablePullBarrier(count: 2)
        async let pullOne = registry.pull(pullConfirm, owner: owner)
        async let pullTwo = registry.pull(pullConfirm, owner: owner)
        let (r1, r2) = try await (pullOne, pullTwo)
        #expect(r1.stagedArtifact?.publishConfirmToken == r2.stagedArtifact?.publishConfirmToken)
        #expect(r1.stagedArtifact?.relativePath == r2.stagedArtifact?.relativePath)

        let store = DistillationReceiptStore(directory: root.appending(component: "order-receipts"))
        let shaFirst = String(repeating: "a", count: 64)
        let shaSecond = String(repeating: "b", count: 64)
        try store.save(DistillationRunReceipt(
            identity: DistillationRunIdentity(runID: "distill-zzzz", providerRunID: "p-1", requestID: "req-z", launchConfirmDigest: shaFirst, connector: DistillationConnectorRef(connectorID: "local-studio", connectorKind: .local), owner: owner),
            redactedDestination: "local", phase: .completed, progress: DistillationProgressSummary(step: 1, totalSteps: 1, updatedAtMs: 100),
            checkpoints: DistillationCheckpointState(publishedCheckpointSHA256: shaFirst),
            metadata: DistillationReceiptMetadata(sequence: 2, providerSequence: 1, publicationOrder: 1, updatedAtMs: 100)
        ))
        try store.save(DistillationRunReceipt(
            identity: DistillationRunIdentity(runID: "distill-aaaa", providerRunID: "p-2", requestID: "req-a", launchConfirmDigest: shaSecond, connector: DistillationConnectorRef(connectorID: "local-studio", connectorKind: .local), owner: owner),
            redactedDestination: "local", phase: .completed, progress: DistillationProgressSummary(step: 1, totalSteps: 1, updatedAtMs: 200),
            checkpoints: DistillationCheckpointState(publishedCheckpointSHA256: shaSecond),
            metadata: DistillationReceiptMetadata(sequence: 2, providerSequence: 1, publicationOrder: 2, updatedAtMs: 200)
        ))
        let reloaded = DistillationRunRegistryActor(host: UnavailableDistillationRunHost(), stagingRoot: root, receiptStore: store)
        #expect(await reloaded.activeCheckpointSHA256(for: owner.principalID) == shaSecond)
    }
}

extension DistillationRun1673Tests {
    @Test("H35: uncertain launch reconciles via owner-bound lookup without second submit or falling back to prior run")
    @MainActor
    func h35UncertainLaunchLookupWithAndWithoutPriorRun() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = FakeDistillationHost()
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let owner = DistillationRunOwner(principalID: "principal-h35", serverSessionID: "session-test-0001")
        let transport = FakeClientTransport(registry: registry, owner: owner)
        let spec = makeValidSpec()

        let vmNoPrior = DistillationRunViewModel(spec: spec, transport: transport, requestIDFactory: { "req-h35-first" })
        await vmNoPrior.validate()
        await transport.setForcedLaunchError(.transportLostAck)
        await vmNoPrior.confirmAndLaunch(confirmLaunch: true, expectedDigest: vmNoPrior.preview?.launchConfirmDigest)
        #expect(vmNoPrior.activeRun?.phase == .uncertain && vmNoPrior.activeRun?.runID == "req-h35-first")
        await vmNoPrior.reconnect()
        let launchCount1 = await transport.launchCalls
        let lookupCount1 = await transport.lookupCalls
        #expect(launchCount1 == 1 && lookupCount1 == 1)
        #expect(vmNoPrior.activeRun?.runID.hasPrefix("distill-") == true)

        await transport.setForcedLaunchError(nil)
        let vmWithPrior = DistillationRunViewModel(spec: spec, transport: transport, requestIDFactory: { "req-h35-prior" })
        await vmWithPrior.validate()
        await vmWithPrior.confirmAndLaunch(confirmLaunch: true)
        let priorID = try #require(vmWithPrior.activeRun?.runID)
        var nextSpec = spec
        nextSpec.schedule.steps = 32
        vmWithPrior.updateSpec(nextSpec)
        await vmWithPrior.validate()
        await transport.setForcedLaunchError(.transportLostAck)
        await vmWithPrior.confirmAndLaunch(confirmLaunch: true)
        #expect(vmWithPrior.activeRun?.phase == .uncertain)
        #expect(vmWithPrior.activeRun?.runID != priorID)
        await vmWithPrior.reconnect()
        #expect(vmWithPrior.activeRun?.runID != priorID)
        let launchCount2 = await transport.launchCalls
        let lookupCount2 = await transport.lookupCalls
        #expect(launchCount2 == 3 && lookupCount2 == 2)
    }

    @Test("H36: server-normalized transfer bytes remain launchable and draft edits drop stale validations")
    @MainActor
    func h36NormalizedTransferEstimateAndStaleValidateDrop() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = FakeDistillationHost()
        await host.configureCompatibility(compatible: true, estimatedTransferBytes: 8192)
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let owner = DistillationRunOwner(principalID: "principal-h36", serverSessionID: "session-test-0001")
        let transport = FakeClientTransport(registry: registry, owner: owner)
        var draft = makeValidSpec()
        draft.resourceEnvelope.estimatedTransferBytes = 0
        let vm = DistillationRunViewModel(spec: draft, transport: transport)

        await vm.validate()
        #expect(vm.preview?.estimatedTransferBytes == 8192)
        #expect(vm.canLaunch)
        await vm.confirmAndLaunch(confirmLaunch: true, expectedDigest: hexSHA("wrong"))
        let wrongLaunchCount = await transport.launchCalls
        #expect(vm.lastError == .confirmationRequired && wrongLaunchCount == 0)
        await vm.confirmAndLaunch(confirmLaunch: true, expectedDigest: vm.preview?.launchConfirmDigest)
        let okLaunchCount = await transport.launchCalls
        #expect(okLaunchCount == 1 && vm.activeRun?.phase == .running)

        var edited = draft
        edited.schedule.steps = 64
        await transport.enableValidateGate()
        let pendingValidate = Task { await vm.validate() }
        await transport.waitForValidateEntry()
        vm.updateSpec(edited)
        await transport.releaseValidate()
        await pendingValidate.value
        #expect(vm.preview == nil && !vm.canLaunch && !vm.isWorking)
    }

    @Test("H35 HTTP route: lookup by request and digest enforces owner, digest match and no-store")
    func h35LookupRouteSecurity() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let host = FakeDistillationHost()
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let router = makeDistillationRouter(registry: registry, masterKey: masterKey, resolvePrincipal: { request in
            HTTPField.Name("x-test-principal").flatMap { request.headers[values: $0].first } ?? "principal-a"
        })
        let spec = makeValidSpec()
        let digest = try spec.canonicalLaunchConfirmDigest()
        let launch = DistillationLaunchRequest(requestID: "req-http-lookup", spec: spec, launchConfirmDigest: digest, confirmLaunch: true)
        let baseAuth = authHeaders()
        @Sendable func headers(_ principal: String) -> HTTPFields {
            var h = baseAuth
            if let f = HTTPField.Name("x-test-principal") { h[f] = principal }
            return h
        }
        try await Application(router: router).test(.router) { client in
            let created = try await client.execute(uri: prefix + "/runs", method: .post, headers: headers("principal-a"), body: try encodeBuffer(launch)) {
                try #require($0.status == .accepted)
                return try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: $0.body))
            }
            try await client.execute(uri: prefix + "/requests/req-http-lookup/digest/\(digest)", method: .get, headers: headers("principal-a")) {
                #expect($0.status == .ok && $0.headers[.cacheControl] == "no-store")
                let found = try JSONDecoder().decode(DistillationRunReceipt.self, from: Data(buffer: $0.body))
                #expect(found.runID == created.runID)
            }
            try await client.execute(uri: prefix + "/requests/req-http-lookup/digest/\(hexSHA("other"))", method: .get, headers: headers("principal-a")) {
                #expect($0.status == .conflict && $0.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: prefix + "/requests/req-http-lookup/digest/\(digest)", method: .get, headers: headers("principal-b")) {
                #expect($0.status == .forbidden && $0.headers[.cacheControl] == "no-store")
            }
            try await client.execute(uri: prefix + "/requests/req-missing-001/digest/\(digest)", method: .get, headers: headers("principal-a")) {
                #expect($0.status == .notFound && $0.headers[.cacheControl] == "no-store")
            }
        }
    }
}

extension DistillationRun1673Tests {
    @Test("H59: authenticated restart recovery across new serverSessionID invalidates stale live tokens and rejects tampered or foreign records")
    func h59AuthenticatedRestartRecoveryAcrossSessions() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let receiptDir = root.appending(component: "h59-receipts")
        let key = DistillationReceiptStore.generateAuthKey()
        let store = DistillationReceiptStore(directory: receiptDir, authKey: key)
        let bytes = Data("h59-recovered-checkpoint".utf8)
        let sha = CanonicalManifestDigest.sha256Hex(of: bytes)
        let host = FakeDistillationHost()
        await host.configurePull(source: .data(relativePath: "ckpt.bin", bytes: bytes), localLoadPasses: true)

        let owner1 = DistillationRunOwner(principalID: "principal-alice", serverSessionID: "session-restart-1")
        let owner2 = DistillationRunOwner(principalID: "principal-alice", serverSessionID: "session-restart-2")
        let owner3 = DistillationRunOwner(principalID: "principal-alice", serverSessionID: "session-restart-3")
        let foreign = DistillationRunOwner(principalID: "principal-bob", serverSessionID: "session-restart-2")
        let spec = makeValidSpec()
        let digest = try spec.canonicalLaunchConfirmDigest()
        let req = DistillationLaunchRequest(requestID: "req-h59-0001", spec: spec, launchConfirmDigest: digest, confirmLaunch: true)

        let reg1 = DistillationRunRegistryActor(host: host, stagingRoot: root, receiptStore: store)
        let launched = try await reg1.launch(req, owner: owner1)
        await host.configurePoll(DistillationProviderAck(
            providerRunID: try #require(launched.providerRunID), phase: .completed, expectedByteCount: Int64(bytes.count), expectedSHA256: sha, sequence: 3
        ))
        let completed = try await reg1.status(runID: launched.runID, owner: owner1)
        let oldPullToken = try #require(completed.pullConfirmToken)

        let reg2 = DistillationRunRegistryActor(host: host, stagingRoot: root, receiptStore: store)
        await #expect(throws: DistillationRunError.confirmationRequired("pull_confirm_token_mismatch")) {
            _ = try await reg2.pull(DistillationPullConfirmation(pullConfirmToken: oldPullToken, runID: completed.runID, expectedByteCount: Int64(bytes.count), expectedSHA256: sha), owner: owner2)
        }
        await #expect(throws: DistillationRunError.forbiddenOwnership) {
            _ = try await reg2.status(runID: completed.runID, owner: foreign)
        }
        let recovered = try await reg2.status(runID: completed.runID, owner: owner2)
        #expect(recovered.owner == owner2)
        let freshPullToken = try #require(recovered.pullConfirmToken)
        #expect(freshPullToken != oldPullToken)
        let stagedReceipt = try await reg2.pull(
            DistillationPullConfirmation(pullConfirmToken: freshPullToken, runID: completed.runID, expectedByteCount: Int64(bytes.count), expectedSHA256: sha),
            owner: owner2
        )
        let oldStaged = try #require(stagedReceipt.stagedArtifact)

        let reg3 = DistillationRunRegistryActor(host: host, stagingRoot: root, receiptStore: store)
        await #expect(throws: DistillationRunError.confirmationRequired("publish_confirm_token_mismatch")) {
            _ = try await reg3.publish(
                DistillationPublishConfirmation(publishConfirmToken: oldStaged.publishConfirmToken, runID: completed.runID, verifiedReceipt: oldStaged.verifiedReceipt),
                owner: owner3
            )
        }
        let reauthorized = try await reg3.status(runID: completed.runID, owner: owner3)
        let freshStaged = try #require(reauthorized.stagedArtifact)
        #expect(freshStaged.publishConfirmToken != oldStaged.publishConfirmToken && freshStaged.verifiedReceipt.owner == owner3)
        let published = try await reg3.publish(
            DistillationPublishConfirmation(publishConfirmToken: freshStaged.publishConfirmToken, runID: completed.runID, verifiedReceipt: freshStaged.verifiedReceipt),
            owner: owner3
        )
        #expect(published.publishedCheckpointSHA256 == sha)

        let wrongKeyStore = DistillationReceiptStore(directory: receiptDir, authKey: DistillationReceiptStore.generateAuthKey())
        #expect(wrongKeyStore.load(runID: completed.runID) == nil)
        let receiptURL = receiptDir.appending(component: "\(completed.runID).json")
        var rawBytes = try Data(contentsOf: receiptURL)
        rawBytes[0] ^= 0x01
        try rawBytes.write(to: receiptURL)
        #expect(store.load(runID: completed.runID) == nil)
        try JSONEncoder().encode(completed).write(to: receiptURL)
        #expect(store.load(runID: completed.runID) == nil)
    }

    @Test("H60: completed without metadata stays reconcilable until valid manifest arrives and never unlocks pull early")
    func h60CompletedWithoutMetadataReconciles() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let bytes = Data("h60-manifest-bytes".utf8)
        let sha = CanonicalManifestDigest.sha256Hex(of: bytes)
        let host = FakeDistillationHost()
        await host.configurePull(source: .data(relativePath: "ckpt.bin", bytes: bytes), localLoadPasses: true)
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let owner = DistillationRunOwner(principalID: "principal-h60", serverSessionID: "session-h60")
        let spec = makeValidSpec()
        let digest = try spec.canonicalLaunchConfirmDigest()

        let reqA = DistillationLaunchRequest(requestID: "req-h60-case-a", spec: spec, launchConfirmDigest: digest, confirmLaunch: true)
        let launchedA = try await registry.launch(reqA, owner: owner)
        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h60-case-a", phase: .running, expectedByteCount: Int64(bytes.count), expectedSHA256: sha, sequence: 3))
        let runningWithManifest = try await registry.status(runID: launchedA.runID, owner: owner)
        #expect(runningWithManifest.pullConfirmToken == nil && runningWithManifest.artifactReadiness == .awaitingManifest)
        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h60-case-a", phase: .completed, sequence: 4))
        let completedFromPriorManifest = try await registry.status(runID: launchedA.runID, owner: owner)
        #expect(completedFromPriorManifest.phase == .completed && completedFromPriorManifest.artifactReadiness == .readyToPull)
        #expect(completedFromPriorManifest.pullConfirmToken != nil)

        let reqB = DistillationLaunchRequest(requestID: "req-h60-case-b", spec: spec, launchConfirmDigest: digest, confirmLaunch: true)
        let launchedB = try await registry.launch(reqB, owner: owner)
        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h60-case-b", phase: .completed, sequence: 3))
        let missingManifest = try await registry.status(runID: launchedB.runID, owner: owner)
        #expect(missingManifest.phase == .completed && missingManifest.pullConfirmToken == nil)
        #expect(missingManifest.needsManifestReconciliation && !missingManifest.isTerminalForPolling)
        await #expect(throws: DistillationRunError.integrityMismatch("pull_manifest_incomplete")) {
            _ = try await registry.pull(DistillationPullConfirmation(pullConfirmToken: "pull_forged", runID: launchedB.runID, expectedByteCount: Int64(bytes.count), expectedSHA256: sha), owner: owner)
        }

        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h60-case-b", phase: .running, expectedByteCount: Int64(bytes.count), expectedSHA256: sha, sequence: 4))
        let noRegress = try await registry.status(runID: launchedB.runID, owner: owner)
        #expect(noRegress.phase == .completed && noRegress.pullConfirmToken == nil)

        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h60-case-b", phase: .completed, expectedByteCount: 0, expectedSHA256: sha, sequence: 5))
        let badSize = try await registry.status(runID: launchedB.runID, owner: owner)
        #expect(badSize.pullConfirmToken == nil && badSize.needsManifestReconciliation)

        await host.configurePoll(DistillationProviderAck(providerRunID: "prov-req-h60-case-b", phase: .completed, expectedByteCount: Int64(bytes.count), expectedSHA256: sha, sequence: 6))
        let unlocked = try await registry.status(runID: launchedB.runID, owner: owner)
        #expect(unlocked.isTerminalForPolling && unlocked.artifactReadiness == .readyToPull)
        let pullToken = try #require(unlocked.pullConfirmToken)
        let staged = try await registry.pull(DistillationPullConfirmation(pullConfirmToken: pullToken, runID: launchedB.runID, expectedByteCount: Int64(bytes.count), expectedSHA256: sha), owner: owner)
        #expect(staged.artifactReadiness == .staged)
    }
}

extension DistillationRun1673Tests {
    @Test("H77: failed recovery persist preserves owner, request index, recovered marker and hides tokens until retry succeeds")
    func h77AtomicRecoveryRollbackAndRetry() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let receiptDir = root.appending(component: "h77-receipts")
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: receiptDir.path) }
        let store = DistillationReceiptStore(directory: receiptDir, authKey: DistillationReceiptStore.generateAuthKey())
        let bytes = Data("h77-atomic-recovery-bytes".utf8)
        let sha = CanonicalManifestDigest.sha256Hex(of: bytes)
        let host = FakeDistillationHost()
        let owner1 = DistillationRunOwner(principalID: "principal-h77", serverSessionID: "session-h77-1")
        let owner2 = DistillationRunOwner(principalID: "principal-h77", serverSessionID: "session-h77-2")
        let foreign = DistillationRunOwner(principalID: "principal-other", serverSessionID: "session-h77-2")
        let spec = makeValidSpec()
        let digest = try spec.canonicalLaunchConfirmDigest()
        let req = DistillationLaunchRequest(requestID: "req-h77-0001", spec: spec, launchConfirmDigest: digest, confirmLaunch: true)

        let reg1 = DistillationRunRegistryActor(host: host, stagingRoot: root, receiptStore: store)
        let launched = try await reg1.launch(req, owner: owner1)
        await host.configurePoll(DistillationProviderAck(
            providerRunID: try #require(launched.providerRunID), phase: .completed, expectedByteCount: Int64(bytes.count), expectedSHA256: sha, sequence: 3
        ))
        let completed = try await reg1.status(runID: launched.runID, owner: owner1)
        let oldPullToken = try #require(completed.pullConfirmToken)

        let reg2 = DistillationRunRegistryActor(host: host, stagingRoot: root, receiptStore: store)
        try FileManager.default.setAttributes([.posixPermissions: 0o500], ofItemAtPath: receiptDir.path)
        await #expect(throws: DistillationRunError.conflict("receipt_persist_failed")) {
            _ = try await reg2.status(runID: completed.runID, owner: owner2)
        }
        #expect(store.load(runID: completed.runID)?.owner == owner1)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: receiptDir.path)

        let failedLookup = try await reg2.lookupByRequest(requestID: req.requestID, launchConfirmDigest: digest, owner: owner2)
        #expect(failedLookup.owner == owner1 && failedLookup.pullConfirmToken == nil)
        let oldLookup = try await reg2.lookupByRequest(requestID: req.requestID, launchConfirmDigest: digest, owner: owner1)
        #expect(oldLookup.owner == owner1 && oldLookup.pullConfirmToken == nil)
        await #expect(throws: DistillationRunError.forbiddenOwnership) {
            _ = try await reg2.status(runID: completed.runID, owner: foreign)
        }
        let replay = try await reg2.launch(req, owner: owner2)
        #expect(replay.runID == completed.runID && replay.pullConfirmToken == nil)
        #expect(await host.submitCalls == 1)

        let recovered = try await reg2.status(runID: completed.runID, owner: owner2)
        let freshToken = try #require(recovered.pullConfirmToken)
        #expect(recovered.owner == owner2 && freshToken != oldPullToken)
        let reboundLookup = try await reg2.lookupByRequest(requestID: req.requestID, launchConfirmDigest: digest, owner: owner2)
        #expect(reboundLookup.owner == owner2 && reboundLookup.pullConfirmToken == freshToken)
        await #expect(throws: DistillationRunError.forbiddenOwnership) {
            _ = try await reg2.status(runID: completed.runID, owner: owner1)
        }
        await #expect(throws: DistillationRunError.forbiddenOwnership) {
            _ = try await reg2.lookupByRequest(requestID: req.requestID, launchConfirmDigest: digest, owner: owner1)
        }
        #expect(await host.submitCalls == 1)
    }

    @Test("H78: completed run without manifest keeps reconnect available while hiding cancel and enabling pull after manifest arrives")
    @MainActor
    func h78ReconnectAvailableUntilManifestArrives() async throws {
        let root = try makeScratchDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let bytes = Data("h78-completed-artifact".utf8)
        let sha = CanonicalManifestDigest.sha256Hex(of: bytes)
        let host = FakeDistillationHost()
        await host.configurePull(source: .data(relativePath: "ckpt.bin", bytes: bytes), localLoadPasses: true)
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: root)
        let owner = DistillationRunOwner(principalID: "principal-h78", serverSessionID: "session-h78")
        let transport = FakeClientTransport(registry: registry, owner: owner)
        let vm = DistillationRunViewModel(spec: makeValidSpec(), transport: transport)

        await vm.validate()
        await vm.confirmAndLaunch(confirmLaunch: true)
        #expect(vm.canReconnect && vm.canCancel && !vm.canPull)
        #expect(await transport.launchCalls == 1)

        let h78ProviderID = try #require(vm.activeRun?.providerRunID)
        await host.configurePoll(DistillationProviderAck(providerRunID: h78ProviderID, phase: .completed, sequence: 3))
        await vm.reconnect()
        let incomplete = try #require(vm.activeRun)
        #expect(incomplete.phase == .completed && incomplete.needsManifestReconciliation)
        #expect(!incomplete.isTerminalForPolling && incomplete.pullConfirmToken == nil)
        #expect(vm.canReconnect && !vm.canCancel && !vm.canPull)

        await vm.confirmAndPull(token: "", expectedByteCount: Int64(bytes.count), expectedSHA256: sha)
        #expect(vm.lastError == .confirmationRequired)

        await host.configurePoll(DistillationProviderAck(
            providerRunID: h78ProviderID, phase: .completed, expectedByteCount: Int64(bytes.count), expectedSHA256: sha, sequence: 4
        ))
        await vm.reconnect()
        let ready = try #require(vm.activeRun)
        #expect(ready.phase == .completed && ready.isTerminalForPolling && ready.artifactReadiness == .readyToPull)
        #expect(!vm.canReconnect && !vm.canCancel && vm.canPull)
        let h78Launch = await transport.launchCalls
        let h78Fetch = await transport.fetchCalls
        #expect(h78Launch == 1 && h78Fetch == 2)

        let pullToken = try #require(ready.pullConfirmToken)
        await vm.confirmAndPull(token: pullToken, expectedByteCount: Int64(bytes.count), expectedSHA256: sha)
        #expect(vm.activeRun?.artifactReadiness == .staged && !vm.canPull && vm.canPublish)
        #expect(await transport.launchCalls == 1)
    }
}

extension DistillationRun1673Tests {
    @Test("H100 and C20: rejects synthetic token prefixes in accelerator, allows H100 and valid https, and truncates logs by UTF-8 bytes")
    func h100SecretGuardsAndC20LogByteTruncation() throws {
        var spec = makeValidSpec(connectorID: "colab-handoff", connectorKind: .colab, destination: "https://colab.example.com/task-run")
        spec.resourceEnvelope.accelerator = "H100"
        try spec.validate()
        for badAccelerator in ["hf_synthetic0000", "wandb_synthetic0000", "sk-synthetic0000000000"] {
            var bad = spec
            bad.resourceEnvelope.accelerator = badAccelerator
            #expect(throws: DistillationRunError.invalidRequest("invalid_accelerator")) {
                try bad.validate()
            }
        }
        var badURL = spec
        badURL.handoff.destinationEndpoint = "https://colab.example.com/hf_synthetic0000"
        #expect(throws: DistillationRunError.invalidRequest("remote_destination_must_be_https_redacted")) {
            try badURL.validate()
        }
        #expect(DistillationEndpointRedactor.redactLogText("hello", maxBytes: -1) == "")
        #expect(DistillationEndpointRedactor.redactLogText("hello", maxBytes: 0) == "")
        let cyrillic = DistillationEndpointRedactor.redactLogText("Привет", maxBytes: 5)
        #expect(cyrillic == "Пр" && cyrillic.utf8.count == 4 && cyrillic.utf8.count <= 5)
        let emojiCut = DistillationEndpointRedactor.redactLogText("a😀b", maxBytes: 4)
        #expect(emojiCut == "a" && emojiCut.utf8.count == 1)
        let emojiFit = DistillationEndpointRedactor.redactLogText("a😀b", maxBytes: 5)
        #expect(emojiFit == "a😀" && emojiFit.utf8.count == 5)
        let zwjCut = DistillationEndpointRedactor.redactLogText("👨‍👩‍👧‍👦ok", maxBytes: 10)
        #expect(zwjCut == "" && zwjCut.utf8.count == 0)
    }
}

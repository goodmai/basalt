@testable import BasaltCLI
import BasaltCore
import Darwin
import Foundation
import Testing

private struct DistillationTestDirs {
    let root: URL
    let corpora: URL
    let runs: URL
    let staging: URL

    init() throws {
        let base = FileManager.default.temporaryDirectory.appending(component: "live-distill-\(UUID().uuidString)")
        let corpora = base.appending(component: "corpora")
        let runs = base.appending(component: "runs")
        let staging = base.appending(component: "staging")
        for dir in [corpora, runs, staging] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        self.root = base
        self.corpora = corpora
        self.runs = runs
        self.staging = staging
    }

    func cleanup() {
        try? FileManager.default.removeItem(at: root)
    }

    func writeCorpus(name: String, content: String) throws -> String {
        let url = corpora.appending(component: name)
        let data = Data(content.utf8)
        try data.write(to: url)
        return CanonicalManifestDigest.sha256Hex(of: data)
    }
}

private actor StepGate {
    private var entered = false
    private var cancelled = false
    private var entryWaiters: [CheckedContinuation<Void, Never>] = []
    private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

    func pause() async {
        entered = true
        let waiters = entryWaiters
        entryWaiters = []
        for waiter in waiters { waiter.resume() }
        await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                if cancelled {
                    continuation.resume()
                } else {
                    releaseWaiters.append(continuation)
                }
            }
        } onCancel: {
            Task { await self.release() }
        }
    }

    func waitUntilEntered() async {
        if entered { return }
        await withCheckedContinuation { entryWaiters.append($0) }
    }

    func release() {
        cancelled = true
        let waiters = releaseWaiters
        releaseWaiters = []
        for waiter in waiters { waiter.resume() }
    }
}

private func digestFor(_ label: String) -> String {
    CanonicalManifestDigest.sha256Hex(of: Data(label.utf8))
}

private func makeLocalSpec(
    corpusMixID: String = "sci-mix-v1",
    localCorpusSHA: String? = nil,
    steps: Int = 4,
    connectorID: String = "local-studio",
    connectorKind: DistillationConnectorKind = .local,
    destination: String = "local"
) -> DistillationRunSpec {
    DistillationRunSpec(
        models: DistillationModelBinding(
            teacherID: "mlx-community/gemma-4-27B-it-qat-4bit",
            teacherRevision: "rev-teacher-1",
            studentID: "goodmai/gemma-4-12b-it-PHOTON-4x-MLX",
            studentRevision: "rev-student-1",
            tokenizerCompatibilityDigest: digestFor("tok-v1")
        ),
        schedule: DistillationSchedule(steps: steps, batchSize: 2, learningRate: 1e-4),
        corpus: DistillationCorpusBinding(
            corpusMixID: corpusMixID,
            corpusMixManifestSHA256: digestFor("mix-v1"),
            selectedRowsFingerprintSHA256: digestFor("rows-v1"),
            localCorpusContentSHA256: localCorpusSHA
        ),
        resourceEnvelope: DistillationResourceEnvelope(
            estimatedVRAMGiB: 16.0,
            estimatedTransferBytes: 0,
            estimatedDurationSeconds: 60,
            accelerator: "m4-pro"
        ),
        handoff: DistillationHandoffBinding(
            connectorID: connectorID,
            connectorKind: connectorKind,
            transferManifestDigest: digestFor("transfer-v1"),
            destinationEndpoint: destination
        )
    )
}

@Suite("LiveDistillationRunHost local studio wiring and safety")
struct LiveDistillationRunHostTests {
    @Test("connectorStatuses tracks orchestrator loaded state while keeping remote connectors unavailable")
    func connectorStatusesReflectLoadedState() async throws {
        let dirs = try DistillationTestDirs()
        defer { dirs.cleanup() }
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        let host = LiveDistillationRunHost(orchestrator: orchestrator, corporaRoot: dirs.corpora, runsRoot: dirs.runs)

        let unloaded = await host.connectorStatuses()
        let localUnloaded = try #require(unloaded.first { $0.connectorID == "local-studio" })
        #expect(!localUnloaded.available)
        #expect(localUnloaded.unavailableReason == "distillation_host_not_configured")
        for remote in unloaded where remote.kind.isRemote {
            #expect(!remote.available)
            #expect(remote.unavailableReason == "remote_connector_unavailable")
        }

        try await orchestrator.loadModel(path: "org/local-model")
        let loaded = await host.connectorStatuses()
        let localLoaded = try #require(loaded.first { $0.connectorID == "local-studio" })
        #expect(localLoaded.available)
        #expect(localLoaded.unavailableReason == nil)
        for remote in loaded where remote.kind.isRemote {
            #expect(!remote.available)
            #expect(remote.unavailableReason == "remote_connector_unavailable")
        }
    }

    private func awaitTerminal(
        registry: DistillationRunRegistryActor,
        initial: DistillationRunReceipt,
        owner: DistillationRunOwner
    ) async throws -> DistillationRunReceipt {
        var receipt = initial
        var attempts = 0
        while !receipt.phase.isTerminal && attempts < 10_000 {
            await Task.yield()
            receipt = try await registry.status(runID: initial.runID, owner: owner)
            attempts += 1
        }
        return receipt
    }

    @Test("Full validate, launch, poll, pull, verifyLocalLoad, and publish lifecycle succeeds with 0600 artifact")
    func fullLocalLifecycleSucceeds() async throws {
        let dirs = try DistillationTestDirs()
        defer { dirs.cleanup() }
        let corpusText = "{\"text\":\"hello\"}\n{\"text\":\"world\"}\n"
        let corpusSHA = try dirs.writeCorpus(name: "sci-mix-v1.jsonl", content: corpusText)
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/teacher-student")
        let host = LiveDistillationRunHost(orchestrator: orchestrator, corporaRoot: dirs.corpora, runsRoot: dirs.runs)
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: dirs.staging)
        let owner = DistillationRunOwner(principalID: "principal-test-01", serverSessionID: "session-test-01")
        let spec = makeLocalSpec(corpusMixID: "sci-mix-v1", localCorpusSHA: corpusSHA, steps: 4)

        let preview = try await registry.validate(spec)
        #expect(preview.estimatedTransferBytes == Int64(corpusText.utf8.count))
        #expect(preview.executionSteps == DistillationExecutionStep.defaultPlan(for: .local))

        let request = DistillationLaunchRequest(
            requestID: "req-local-full-01",
            spec: preview.spec,
            launchConfirmDigest: preview.launchConfirmDigest,
            confirmLaunch: true
        )
        let launched = try await registry.launch(request, owner: owner)
        #expect(launched.providerRunID != nil)

        let receipt = try await awaitTerminal(registry: registry, initial: launched, owner: owner)
        #expect(receipt.phase == .completed)
        let providerRunID = try #require(receipt.providerRunID)
        let expectedBytes = try #require(receipt.expectedByteCount)
        let expectedSHA = try #require(receipt.expectedSHA256)
        let pullToken = try #require(receipt.pullConfirmToken)
        #expect(expectedBytes > 0)
        #expect(receipt.progress.step == 4)

        let artifactURL = dirs.runs.appending(component: providerRunID).appending(component: "checkpoint-manifest.json")
        var info = Darwin.stat()
        #expect(Darwin.lstat(artifactURL.path, &info) == 0)
        #expect((info.st_mode & 0o777) == 0o600)

        let pulled = try await registry.pull(
            DistillationPullConfirmation(pullConfirmToken: pullToken, runID: receipt.runID, expectedByteCount: expectedBytes, expectedSHA256: expectedSHA),
            owner: owner
        )
        let staged = try #require(pulled.stagedArtifact)
        #expect(staged.localLoadVerified)
        let published = try await registry.publish(
            DistillationPublishConfirmation(publishConfirmToken: staged.publishConfirmToken, runID: receipt.runID, verifiedReceipt: staged.verifiedReceipt),
            owner: owner
        )
        #expect(published.publishedCheckpointSHA256 == expectedSHA)
        #expect(await registry.activeCheckpointSHA256(for: owner.principalID) == expectedSHA)
    }

    @Test("launch followed by cancel cooperatively stops execution and reaches cancelled phase")
    func launchThenCancelReachesCancelled() async throws {
        let dirs = try DistillationTestDirs()
        defer { dirs.cleanup() }
        let corpusSHA = try dirs.writeCorpus(name: "cancel-mix.jsonl", content: "{\"text\":\"step\"}\n")
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "org/local-model")
        let gate = StepGate()
        let host = LiveDistillationRunHost(
            orchestrator: orchestrator,
            corporaRoot: dirs.corpora,
            runsRoot: dirs.runs,
            stepHook: { step in
                if step == 1 {
                    await gate.pause()
                }
            }
        )
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: dirs.staging)
        let owner = DistillationRunOwner(principalID: "principal-cancel-01", serverSessionID: "session-cancel-01")
        let spec = makeLocalSpec(corpusMixID: "cancel-mix.jsonl", localCorpusSHA: corpusSHA, steps: 8)
        let preview = try await registry.validate(spec)
        let request = DistillationLaunchRequest(
            requestID: "req-local-cancel-01",
            spec: preview.spec,
            launchConfirmDigest: preview.launchConfirmDigest,
            confirmLaunch: true
        )

        let launched = try await registry.launch(request, owner: owner)
        await gate.waitUntilEntered()
        let cancelled = try await registry.cancel(runID: launched.runID, owner: owner)
        #expect(cancelled.phase == .cancelled)
        #expect(cancelled.expectedSHA256 == nil)
    }

    @Test("Path traversal, symlink escape, hardlink, and corpus drift are rejected fail-closed")
    func pathContainmentAndCorpusIntegrityRejected() async throws {
        let dirs = try DistillationTestDirs()
        defer { dirs.cleanup() }
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "org/local-model")
        let host = LiveDistillationRunHost(orchestrator: orchestrator, corporaRoot: dirs.corpora, runsRoot: dirs.runs)

        let traversalSpec = makeLocalSpec(corpusMixID: "../escape")
        await #expect(throws: DistillationRunError.pathViolation("invalid_corpus_reference")) {
            _ = try await host.validateCompatibility(for: traversalSpec)
        }

        let outside = dirs.root.appending(component: "secret.jsonl")
        try Data("{\"text\":\"secret\"}\n".utf8).write(to: outside)
        let symlink = dirs.corpora.appending(component: "escape-link.jsonl")
        try FileManager.default.createSymbolicLink(at: symlink, withDestinationURL: outside)
        let symlinkSpec = makeLocalSpec(corpusMixID: "escape-link")
        await #expect(throws: DistillationRunError.pathViolation("symlink_or_unreadable_file")) {
            _ = try await host.validateCompatibility(for: symlinkSpec)
        }

        let hardlinkTarget = dirs.root.appending(component: "hard.jsonl")
        try Data("{\"text\":\"hard\"}\n".utf8).write(to: hardlinkTarget)
        let hardlink = dirs.corpora.appending(component: "hard-mix.jsonl")
        #expect(Darwin.link(hardlinkTarget.path, hardlink.path) == 0)
        let hardlinkSpec = makeLocalSpec(corpusMixID: "hard-mix")
        await #expect(throws: DistillationRunError.pathViolation("file_hardlink_rejected")) {
            try await host.verifyCorpusIntegrity(for: hardlinkSpec)
        }

        _ = try dirs.writeCorpus(name: "drift-mix.jsonl", content: "{\"text\":\"actual\"}\n")
        let driftSpec = makeLocalSpec(corpusMixID: "drift-mix", localCorpusSHA: digestFor("expected-different"))
        await #expect(throws: DistillationRunError.corpusDrift("local_corpus_file_sha256_drift")) {
            try await host.verifyCorpusIntegrity(for: driftSpec)
        }

        _ = try dirs.writeCorpus(name: "bad-jsonl.jsonl", content: "not-json\n")
        let badJSONLSpec = makeLocalSpec(corpusMixID: "bad-jsonl")
        await #expect(throws: DistillationRunError.corpusDrift("invalid_corpus_jsonl")) {
            try await host.verifyCorpusIntegrity(for: badJSONLSpec)
        }

        let stagedLink = dirs.staging.appending(component: "staged-link.json")
        try FileManager.default.createSymbolicLink(at: stagedLink, withDestinationURL: outside)
        await #expect(throws: DistillationRunError.pathViolation("symlink_or_unreadable_staged_artifact")) {
            _ = try await host.verifyLocalLoad(stagedFileURL: stagedLink, expectedSHA256: digestFor("x"))
        }

        let wrongManifest = dirs.staging.appending(component: "wrong-manifest.json")
        let wrongData = Data("{\"hello\":\"world\"}".utf8)
        try wrongData.write(to: wrongManifest)
        let wrongSHA = CanonicalManifestDigest.sha256Hex(of: wrongData)
        #expect(try await host.verifyLocalLoad(stagedFileURL: wrongManifest, expectedSHA256: digestFor("mismatch")) == false)
        #expect(try await host.verifyLocalLoad(stagedFileURL: wrongManifest, expectedSHA256: wrongSHA) == false)
    }

    @Test("Remote colab and diloco connectors are rejected as unavailable")
    func remoteConnectorsRejected() async throws {
        let dirs = try DistillationTestDirs()
        defer { dirs.cleanup() }
        _ = try dirs.writeCorpus(name: "remote-mix.jsonl", content: "{\"text\":\"ok\"}\n")
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "org/local-model")
        let host = LiveDistillationRunHost(orchestrator: orchestrator, corporaRoot: dirs.corpora, runsRoot: dirs.runs)
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: dirs.staging)

        let colabSpec = makeLocalSpec(
            corpusMixID: "remote-mix",
            connectorID: "colab-handoff",
            connectorKind: .colab,
            destination: "https://colab.example.com/handoff"
        )
        let dilocoSpec = makeLocalSpec(
            corpusMixID: "remote-mix",
            connectorID: "diloco-handoff",
            connectorKind: .diloco,
            destination: "https://diloco.example.com/handoff"
        )

        for spec in [colabSpec, dilocoSpec] {
            await #expect(throws: DistillationRunError.hostUnavailable) {
                _ = try await registry.validate(spec)
            }
            await #expect(throws: DistillationRunError.hostUnavailable) {
                _ = try await host.validateCompatibility(for: spec)
            }
            await #expect(throws: DistillationRunError.hostUnavailable) {
                try await host.verifyCorpusIntegrity(for: spec)
            }
        }
    }
}

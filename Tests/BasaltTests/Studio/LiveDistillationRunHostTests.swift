@testable import BasaltCLI
import BasaltCore
import Darwin
import Foundation
import Testing

private struct DistillationTestDirs {
    let root: URL
    let corpora: URL
    let staging: URL

    init() throws {
        let base = FileManager.default.temporaryDirectory.appending(component: "live-distill-\(UUID().uuidString)")
        let corpora = base.appending(component: "corpora")
        let staging = base.appending(component: "staging")
        for dir in [corpora, staging] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        self.root = base
        self.corpora = corpora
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

@Suite("LiveDistillationRunHost honest fail-closed behavior and DJ-16 corpus checks")
struct LiveDistillationRunHostTests {
    @Test("connectorStatuses reports local-studio unavailable because trainer is not wired and keeps remote connectors unavailable")
    func connectorStatusesReportTrainerNotWired() async throws {
        let dirs = try DistillationTestDirs()
        defer { dirs.cleanup() }
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let host = LiveDistillationRunHost(orchestrator: orchestrator, corporaRoot: dirs.corpora)

        let unloaded = await host.connectorStatuses()
        let localUnloaded = try #require(unloaded.first { $0.connectorID == "local-studio" })
        #expect(!localUnloaded.available)
        #expect(localUnloaded.unavailableReason == "distillation_trainer_not_wired")
        for remote in unloaded where remote.kind.isRemote {
            #expect(!remote.available)
            #expect(remote.unavailableReason == "remote_connector_unavailable")
        }

        try await orchestrator.loadModel(path: "org/local-model")
        let loaded = await host.connectorStatuses()
        let localLoaded = try #require(loaded.first { $0.connectorID == "local-studio" })
        #expect(!localLoaded.available)
        #expect(localLoaded.unavailableReason == "distillation_trainer_not_wired")
        for remote in loaded where remote.kind.isRemote {
            #expect(!remote.available)
            #expect(remote.unavailableReason == "remote_connector_unavailable")
        }
    }

    @Test("validateCompatibility, execution methods, and verifyLocalLoad fail closed without simulated loss or fake checkpoints")
    func executionAndVerificationFailClosed() async throws {
        let dirs = try DistillationTestDirs()
        defer { dirs.cleanup() }
        let corpusText = "{\"text\":\"hello\"}\n{\"text\":\"world\"}\n"
        let corpusSHA = try dirs.writeCorpus(name: "sci-mix-v1.jsonl", content: corpusText)
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let host = LiveDistillationRunHost(orchestrator: orchestrator, corporaRoot: dirs.corpora)
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: dirs.staging)
        let owner = DistillationRunOwner(principalID: "principal-test-01", serverSessionID: "session-test-01")
        let spec = makeLocalSpec(corpusMixID: "sci-mix-v1", localCorpusSHA: corpusSHA, steps: 4)

        let unloadedCompat = try await host.validateCompatibility(for: spec)
        #expect(!unloadedCompat.compatible)
        #expect(unloadedCompat.reason == "model_not_loaded")
        #expect(unloadedCompat.estimatedTransferBytes == 0)

        try await orchestrator.loadModel(path: "org/teacher-student")
        let loadedCompat = try await host.validateCompatibility(for: spec)
        #expect(!loadedCompat.compatible)
        #expect(loadedCompat.reason == "distillation_trainer_not_wired")
        #expect(loadedCompat.estimatedTransferBytes == Int64(corpusText.utf8.count))
        #expect(loadedCompat.executionSteps == DistillationExecutionStep.defaultPlan(for: .local))

        await #expect(throws: DistillationRunError.hostUnavailable) {
            _ = try await registry.validate(spec)
        }

        let preview = try DistillationValidationPreview.make(
            spec: spec,
            executionSteps: DistillationExecutionStep.defaultPlan(for: .local)
        )
        let request = DistillationLaunchRequest(
            requestID: "req-local-fail-closed-01",
            spec: preview.spec,
            launchConfirmDigest: preview.launchConfirmDigest,
            confirmLaunch: true
        )
        await #expect(throws: DistillationRunError.hostUnavailable) {
            _ = try await registry.launch(request, owner: owner)
        }
        await #expect(throws: DistillationRunError.hostUnavailable) {
            _ = try await host.submitRun(request, preview: preview)
        }
        await #expect(throws: DistillationRunError.hostUnavailable) {
            _ = try await host.pollRun(providerRunID: "local-1", connectorID: "local-studio")
        }
        await #expect(throws: DistillationRunError.hostUnavailable) {
            _ = try await host.cancelRun(providerRunID: "local-1", connectorID: "local-studio")
        }
        await #expect(throws: DistillationRunError.hostUnavailable) {
            _ = try await host.pullArtifact(providerRunID: "local-1", connectorID: "local-studio", stagingRoot: dirs.staging)
        }

        let fakeManifestURL = dirs.staging.appending(component: "checkpoint-manifest.json")
        let fakeManifestData = Data("{\"version\":1,\"stepsCompleted\":4,\"totalSteps\":4,\"finalLoss\":0.5}".utf8)
        try fakeManifestData.write(to: fakeManifestURL)
        let fakeManifestSHA = CanonicalManifestDigest.sha256Hex(of: fakeManifestData)
        #expect(try await host.verifyLocalLoad(stagedFileURL: fakeManifestURL, expectedSHA256: fakeManifestSHA) == false)

        let outside = dirs.root.appending(component: "outside.json")
        try fakeManifestData.write(to: outside)
        let stagedLink = dirs.staging.appending(component: "staged-link.json")
        try FileManager.default.createSymbolicLink(at: stagedLink, withDestinationURL: outside)
        #expect(try await host.verifyLocalLoad(stagedFileURL: stagedLink, expectedSHA256: fakeManifestSHA) == false)
    }
}

extension LiveDistillationRunHostTests {
    @Test("Path traversal, symlink root, symlink escape, hardlink, and corpus drift are rejected fail-closed")
    func pathContainmentAndCorpusIntegrityRejected() async throws {
        let dirs = try DistillationTestDirs()
        defer { dirs.cleanup() }
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/local-model")
        let host = LiveDistillationRunHost(orchestrator: orchestrator, corporaRoot: dirs.corpora)

        let traversalSpec = makeLocalSpec(corpusMixID: "../escape")
        await #expect(throws: DistillationRunError.pathViolation("invalid_corpus_reference")) {
            _ = try await host.validateCompatibility(for: traversalSpec)
        }
        await #expect(throws: DistillationRunError.pathViolation("invalid_corpus_reference")) {
            try await host.verifyCorpusIntegrity(for: traversalSpec)
        }

        let linkedRoot = dirs.root.appending(component: "corpora-link")
        try FileManager.default.createSymbolicLink(at: linkedRoot, withDestinationURL: dirs.corpora)
        let linkedRootHost = LiveDistillationRunHost(orchestrator: orchestrator, corporaRoot: linkedRoot)
        let validSHA = try dirs.writeCorpus(name: "good-mix.jsonl", content: "{\"text\":\"ok\"}\n")
        let validSpec = makeLocalSpec(corpusMixID: "good-mix", localCorpusSHA: validSHA)
        await #expect(throws: DistillationRunError.pathViolation("corpus_root_unavailable_or_symlink")) {
            try await linkedRootHost.verifyCorpusIntegrity(for: validSpec)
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

        try await host.verifyCorpusIntegrity(for: validSpec)
    }

    @Test("Remote colab and diloco connectors are rejected as unavailable")
    func remoteConnectorsRejected() async throws {
        let dirs = try DistillationTestDirs()
        defer { dirs.cleanup() }
        _ = try dirs.writeCorpus(name: "remote-mix.jsonl", content: "{\"text\":\"ok\"}\n")
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/local-model")
        let host = LiveDistillationRunHost(orchestrator: orchestrator, corporaRoot: dirs.corpora)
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

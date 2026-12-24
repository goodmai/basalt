@testable import BasaltCLI
import BasaltCore
import Darwin
import Foundation
import Testing

private struct Distill1673Dirs {
    let root: URL
    let corpora: URL
    let staging: URL
    let artifacts: URL
    let configURL: URL

    init() throws {
        let base = FileManager.default.temporaryDirectory.appending(component: "distill-host-1673-\(UUID().uuidString)")
        let corpora = base.appending(component: "corpora")
        let staging = base.appending(component: "staging")
        let artifacts = base.appending(component: "artifacts")
        for dir in [corpora, staging, artifacts] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        self.root = base
        self.corpora = corpora
        self.staging = staging
        self.artifacts = artifacts
        self.configURL = base.appending(component: "distillation_connectors.json")
    }

    func cleanup() {
        try? FileManager.default.removeItem(at: root)
    }

    func writeCorpus(name: String, content: String) throws -> String {
        let data = Data(content.utf8)
        try data.write(to: corpora.appending(component: name))
        return CanonicalManifestDigest.sha256Hex(of: data)
    }

    func writeMinimalSafetensors(name: String, tensorBytes: [UInt8] = [0, 0, 128, 63]) throws -> (url: URL, data: Data, sha256: String) {
        let headerString = "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,\(tensorBytes.count)]}}"
        let header = Data(headerString.utf8)
        var length = UInt64(header.count).littleEndian
        var payload = Data(bytes: &length, count: 8)
        payload.append(header)
        payload.append(contentsOf: tensorBytes)
        let url = artifacts.appending(component: name)
        try payload.write(to: url)
        return (url, payload, CanonicalManifestDigest.sha256Hex(of: payload))
    }

    func writeJSON(_ text: String, relativePath: String) throws -> URL {
        let url = root.appending(path: relativePath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(text.utf8).write(to: url)
        return url
    }

    func writeValidRemotePair() throws {
        _ = try writeJSON(
            validColabTrainerJSON(
                endpoint: "https://colab.example.com/handoff/run-secret-path",
                allowedHosts: ["colab.example.com"],
                allowLoopback: false
            ),
            relativePath: "configs/colab.json"
        )
        let diloco = "{\"version\":1,\"innerSteps\":16,\"peers\":[{\"peerID\":\"peer-a\",\"endpointURL\":\"https://diloco.example.com/sync/a\",\"weight\":1.0}]}"
        _ = try writeJSON(diloco, relativePath: "configs/diloco.json")
        let connectors = "{\"colab\":{\"enabled\":true,\"endpointURL\":\"https://colab.example.com/handoff/run-secret-path\",\"allowedHosts\":[\"colab.example.com\"],\"allowInsecureLoopbackHTTP\":false,\"hmacSecretEnvName\":\"BASALT_COLAB_SECRET\",\"trainerConfigPath\":\"./configs/colab.json\",\"telemetrySpoolPath\":\"./spools/colab.jsonl\"},\"diloco\":{\"enabled\":true,\"endpointURL\":\"https://diloco.example.com/handoff/node-0\",\"allowedHosts\":[\"diloco.example.com\"],\"allowInsecureLoopbackHTTP\":false,\"peerManifestPath\":\"configs/diloco.json\"}}"
        _ = try writeJSON(connectors, relativePath: "distillation_connectors.json")
    }
}

private actor ContinuationGate {
    private var entered = false
    private var enteredWaiters: [CheckedContinuation<Void, Never>] = []
    private var releaseOpen = false
    private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

    func signalEntered() {
        entered = true
        let waiters = enteredWaiters
        enteredWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }

    func waitUntilEntered() async {
        if entered { return }
        await withCheckedContinuation { enteredWaiters.append($0) }
    }

    func openRelease() {
        releaseOpen = true
        let waiters = releaseWaiters
        releaseWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }

    func waitForRelease() async throws(DistillationRunError) {
        if Task.isCancelled { throw .providerFailed("cancelled") }
        if releaseOpen { return }
        await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                if releaseOpen || Task.isCancelled {
                    continuation.resume()
                } else {
                    releaseWaiters.append(continuation)
                }
            }
        } onCancel: {
            Task { await self.openRelease() }
        }
        if Task.isCancelled { throw .providerFailed("cancelled") }
    }
}

private func hexDigest(_ label: String) -> String {
    CanonicalManifestDigest.sha256Hex(of: Data(label.utf8))
}

private func makeSpec1673(
    corpusMixID: String = "sci-mix",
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
            tokenizerCompatibilityDigest: hexDigest("tok-v1")
        ),
        schedule: DistillationSchedule(steps: steps, batchSize: 2, learningRate: 1e-4),
        corpus: DistillationCorpusBinding(
            corpusMixID: corpusMixID,
            corpusMixManifestSHA256: hexDigest("mix-v1"),
            selectedRowsFingerprintSHA256: hexDigest("rows-v1"),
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
            transferManifestDigest: hexDigest("transfer-v1"),
            destinationEndpoint: destination
        )
    )
}

private func makeLaunchRequest(
    spec: DistillationRunSpec,
    requestID: String
) throws -> (DistillationLaunchRequest, DistillationValidationPreview) {
    let preview = try DistillationValidationPreview.make(spec: spec)
    let request = DistillationLaunchRequest(
        requestID: requestID,
        spec: preview.spec,
        launchConfirmDigest: preview.launchConfirmDigest,
        confirmLaunch: true
    )
    return (request, preview)
}

private func validColabTrainerJSON(
    endpoint: String = "http://127.0.0.1:8787/v1/telemetry",
    checkpointDir: String = "/content/swift_trainer/checkpoints",
    allowedHosts: [String] = ["127.0.0.1", "localhost", "::1"],
    allowLoopback: Bool = true
) -> String {
    let hostsJSON = allowedHosts.map { "\"\($0)\"" }.joined(separator: ",")
    return "{\"runID\":\"photon-colab-run-1\",\"mode\":\"train\",\"totalSteps\":100,\"checkpointInterval\":25,\"telemetryInterval\":5,\"learningRate\":0.0001,\"batchSize\":4,\"seqLength\":512,\"transport\":{\"endpointURL\":\"\(endpoint)\",\"allowedHosts\":[\(hostsJSON)],\"hmacSecretEnvName\":\"BASALT_TELEMETRY_SECRET\",\"allowInsecureLoopbackHTTP\":\(allowLoopback)},\"paths\":{\"checkpointDirectory\":\"\(checkpointDir)\",\"spoolPath\":\"/content/swift_trainer/telemetry_spool.jsonl\"}}"
}

private struct PullPublishRequest {
    let registry: DistillationRunRegistryActor
    let host: LiveDistillationRunHost
    let launched: DistillationRunReceipt
    let providerID: String
    let owner: DistillationRunOwner
    let expectedByteCount: Int64
    let expectedSHA256: String
    let stagingRoot: URL
}

private func pollUntilTerminal(
    host: LiveDistillationRunHost,
    providerRunID: String
) async throws -> DistillationProviderAck {
    for _ in 0 ..< 100_000 {
        let ack = try await host.pollRun(providerRunID: providerRunID, connectorID: "local-studio")
        if ack.phase.isTerminal { return ack }
        await Task.yield()
    }
    throw DistillationRunError.conflict("poll_did_not_terminate")
}

private func pullAndPublish(_ ctx: PullPublishRequest) async throws {
    let completed = try await ctx.registry.status(runID: ctx.launched.runID, owner: ctx.owner)
    #expect(completed.phase == .completed)
    let pullToken = try #require(completed.pullConfirmToken)
    let pulled = try await ctx.registry.pull(
        DistillationPullConfirmation(
            pullConfirmToken: pullToken,
            runID: ctx.launched.runID,
            expectedByteCount: ctx.expectedByteCount,
            expectedSHA256: ctx.expectedSHA256
        ),
        owner: ctx.owner
    )
    let staged = try #require(pulled.stagedArtifact)
    #expect(staged.localLoadVerified && staged.sha256 == ctx.expectedSHA256)
    let repeatPull = try await ctx.host.pullArtifact(providerRunID: ctx.providerID, connectorID: "local-studio", stagingRoot: ctx.stagingRoot)
    guard case .file(let relPath) = repeatPull else {
        Issue.record("Expected .file pull source")
        return
    }
    let stagedDirectURL = ctx.stagingRoot.appending(path: relPath)
    #expect(FileManager.default.fileExists(atPath: stagedDirectURL.path))
    #expect(try await ctx.host.verifyLocalLoad(stagedFileURL: stagedDirectURL, expectedSHA256: ctx.expectedSHA256))
    let published = try await ctx.registry.publish(
        DistillationPublishConfirmation(
            publishConfirmToken: staged.publishConfirmToken,
            runID: ctx.launched.runID,
            verifiedReceipt: staged.verifiedReceipt
        ),
        owner: ctx.owner
    )
    #expect(published.publishedCheckpointSHA256 == ctx.expectedSHA256)
}

@Suite("LiveDistillationRunHost #1673 local lifecycle and DJ-16 containment")
struct LiveDistillationRunHost1673Tests {
    @Test("connectorStatuses tracks executor and model state and redacts remote endpoints")
    func connectorStatusesRedactionAndAvailability() async throws {
        let dirs = try Distill1673Dirs()
        defer { dirs.cleanup() }
        try dirs.writeValidRemotePair()
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let artifact = try dirs.writeMinimalSafetensors(name: "adapter.safetensors")
        let host = LiveDistillationRunHost(
            orchestrator: orchestrator,
            corporaRoot: dirs.corpora,
            localExecutor: { _, _, _ in
                LocalDistillationRunResult(artifactFileURL: artifact.url, finalLoss: 0.42, stepsCompleted: 4, totalSteps: 4)
            },
            connectorsConfigURL: dirs.configURL,
            remoteProbe: { kind, _ in kind == .colab }
        )
        let unloaded = await host.connectorStatuses()
        let localUnloaded = try #require(unloaded.first { $0.connectorID == "local-studio" })
        #expect(!localUnloaded.available && localUnloaded.unavailableReason == "model_not_loaded")

        try await orchestrator.loadModel(path: "org/local-model")
        let loaded = await host.connectorStatuses()
        let localLoaded = try #require(loaded.first { $0.connectorID == "local-studio" })
        #expect(localLoaded.available && localLoaded.unavailableReason == nil)
        let colab = try #require(loaded.first { $0.connectorID == "colab-handoff" })
        #expect(colab.available && colab.redactedEndpoint == "https://colab.example.com")
        #expect(colab.redactedEndpoint?.contains("run-secret-path") == false)
        let diloco = try #require(loaded.first { $0.connectorID == "diloco-handoff" })
        #expect(!diloco.available && diloco.unavailableReason == "remote_connector_unavailable")
        #expect(diloco.redactedEndpoint == "https://diloco.example.com")
    }

    @Test("Local submit, poll progress, pullArtifact staging, verifyLocalLoad, and registry publish lifecycle")
    func localLifecycleEndToEnd() async throws {
        let dirs = try Distill1673Dirs()
        defer { dirs.cleanup() }
        let corpusSHA = try dirs.writeCorpus(name: "sci-mix.jsonl", content: "{\"text\":\"alpha\"}\n{\"text\":\"beta\"}\n")
        let artifact = try dirs.writeMinimalSafetensors(name: "adapter.safetensors")
        let gate = ContinuationGate()
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/local-model")
        let localExec: LocalDistillationExecutor = { request, _, progress async throws(DistillationRunError) in
            await progress(DistillationProgressSummary(step: 2, totalSteps: request.spec.schedule.steps, loss: 0.75, redactedMessage: "mid-run"))
            await gate.signalEntered()
            try await gate.waitForRelease()
            return LocalDistillationRunResult(
                artifactFileURL: artifact.url, artifactFileName: "adapter.safetensors", finalLoss: 0.25,
                stepsCompleted: request.spec.schedule.steps, totalSteps: request.spec.schedule.steps, message: "done"
            )
        }
        let host = LiveDistillationRunHost(
            orchestrator: orchestrator,
            corporaRoot: dirs.corpora,
            localExecutor: localExec,
            connectorsConfigURL: dirs.configURL
        )
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: dirs.staging)
        let owner = DistillationRunOwner(principalID: "principal-1673-a", serverSessionID: "session-1673-a")
        let spec = makeSpec1673(corpusMixID: "sci-mix", localCorpusSHA: corpusSHA, steps: 4)
        let preview = try await registry.validate(spec)
        let request = DistillationLaunchRequest(
            requestID: "req-1673-local-run-01", spec: preview.spec,
            launchConfirmDigest: preview.launchConfirmDigest, confirmLaunch: true
        )
        let launched = try await registry.launch(request, owner: owner)
        let providerID = try #require(launched.providerRunID)
        await gate.waitUntilEntered()
        let midStatus = try await registry.status(runID: launched.runID, owner: owner)
        #expect(midStatus.phase == .running && midStatus.progress.step == 2 && midStatus.progress.loss == 0.75)
        await gate.openRelease()
        let done = try await pollUntilTerminal(host: host, providerRunID: providerID)
        #expect(done.phase == .completed && done.expectedSHA256 == artifact.sha256)
        try await pullAndPublish(PullPublishRequest(
            registry: registry, host: host, launched: launched, providerID: providerID,
            owner: owner, expectedByteCount: Int64(artifact.data.count), expectedSHA256: artifact.sha256,
            stagingRoot: dirs.staging
        ))
    }

    @Test("cancelRun cancels active task deterministically and invalid artifacts fail honestly")
    func cancelAndInvalidArtifactPaths() async throws {
        let dirs = try Distill1673Dirs()
        defer { dirs.cleanup() }
        let corpusSHA = try dirs.writeCorpus(name: "cancel-mix.jsonl", content: "{\"text\":\"x\"}\n")
        let gate = ContinuationGate()
        let badArtifact = dirs.artifacts.appending(component: "broken.safetensors")
        try Data("not-a-safetensors-file".utf8).write(to: badArtifact)
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/local-model")
        let cancelExec: LocalDistillationExecutor = { req, _, _ async throws(DistillationRunError) in
            await gate.signalEntered()
            try await gate.waitForRelease()
            return LocalDistillationRunResult(artifactFileURL: badArtifact, finalLoss: 0.1, stepsCompleted: req.spec.schedule.steps, totalSteps: req.spec.schedule.steps)
        }
        let cancelHost = LiveDistillationRunHost(
            orchestrator: orchestrator, corporaRoot: dirs.corpora,
            localExecutor: cancelExec,
            connectorsConfigURL: dirs.configURL
        )
        let spec = makeSpec1673(corpusMixID: "cancel-mix", localCorpusSHA: corpusSHA, steps: 4)
        let (request, preview) = try makeLaunchRequest(spec: spec, requestID: "req-1673-cancel-01")
        let ack = try await cancelHost.submitRun(request, preview: preview)
        await gate.waitUntilEntered()
        let cancelled = try await cancelHost.cancelRun(providerRunID: ack.providerRunID, connectorID: "local-studio")
        let repeated = try await cancelHost.cancelRun(providerRunID: ack.providerRunID, connectorID: "local-studio")
        #expect(cancelled.phase == .cancelled && repeated.sequence == cancelled.sequence)
        await #expect(throws: DistillationRunError.conflict("run_not_completed")) {
            _ = try await cancelHost.pullArtifact(providerRunID: ack.providerRunID, connectorID: "local-studio", stagingRoot: dirs.staging)
        }
        let badHost = LiveDistillationRunHost(
            orchestrator: orchestrator, corporaRoot: dirs.corpora,
            localExecutor: { req, _, _ in
                LocalDistillationRunResult(artifactFileURL: badArtifact, finalLoss: 0.1, stepsCompleted: req.spec.schedule.steps, totalSteps: req.spec.schedule.steps)
            },
            connectorsConfigURL: dirs.configURL
        )
        let (badReq, badPreview) = try makeLaunchRequest(spec: spec, requestID: "req-1673-bad-art-01")
        let badAck = try await badHost.submitRun(badReq, preview: badPreview)
        let failed = try await pollUntilTerminal(host: badHost, providerRunID: badAck.providerRunID)
        #expect(failed.phase == .failed && failed.progress?.redactedMessage == "artifact_validation_failed")
    }

    @Test("verifyLocalLoad accepts tracked staged safetensors/manifest and rejects unstaged, drift, symlinks, and hardlinks")
    func verifyLocalLoadAndDJ16Rejection() async throws {
        let dirs = try Distill1673Dirs()
        defer { dirs.cleanup() }
        let corpusSHA = try dirs.writeCorpus(name: "drift-mix.jsonl", content: "{\"text\":\"ok\"}\n")
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/local-model")
        let artifact = try dirs.writeMinimalSafetensors(name: "valid.safetensors")
        let host = LiveDistillationRunHost(
            orchestrator: orchestrator, corporaRoot: dirs.corpora,
            localExecutor: { _, _, _ in
                LocalDistillationRunResult(artifactFileURL: artifact.url, finalLoss: 0.2, stepsCompleted: 2, totalSteps: 2)
            },
            connectorsConfigURL: dirs.configURL
        )
        #expect(try await host.verifyLocalLoad(stagedFileURL: artifact.url, expectedSHA256: artifact.sha256) == false)
        let registry = DistillationRunRegistryActor(host: host, stagingRoot: dirs.staging)
        let owner = DistillationRunOwner(principalID: "principal-verify-a", serverSessionID: "session-verify-a")
        let preview = try await registry.validate(makeSpec1673(corpusMixID: "drift-mix", localCorpusSHA: corpusSHA, steps: 2))
        let launched = try await registry.launch(
            DistillationLaunchRequest(requestID: "req-verify-1673", spec: preview.spec, launchConfirmDigest: preview.launchConfirmDigest, confirmLaunch: true),
            owner: owner
        )
        let providerID = try #require(launched.providerRunID)
        let done = try await pollUntilTerminal(host: host, providerRunID: providerID)
        #expect(done.phase == .completed)
        let pulled = try await host.pullArtifact(providerRunID: providerID, connectorID: "local-studio", stagingRoot: dirs.staging)
        guard case .file(let relPath) = pulled else {
            Issue.record("Expected staged file pull source")
            return
        }
        let stagedURL = dirs.staging.appending(path: relPath)
        #expect(try await host.verifyLocalLoad(stagedFileURL: stagedURL, expectedSHA256: artifact.sha256))
        #expect(try await host.verifyLocalLoad(stagedFileURL: stagedURL, expectedSHA256: hexDigest("wrong")) == false)
        let manifestData = Data("{\"version\":1,\"format\":\"basalt-distill-manifest-v1\",\"runID\":\"local-run-01\",\"weightsSHA256\":\"\(artifact.sha256)\",\"byteCount\":\(artifact.data.count),\"stepsCompleted\":4,\"totalSteps\":4}".utf8)
        let manifestURL = dirs.staging.appending(component: "valid-manifest.json")
        try manifestData.write(to: manifestURL)
        #expect(try await host.verifyLocalLoad(stagedFileURL: manifestURL, expectedSHA256: CanonicalManifestDigest.sha256Hex(of: manifestData)) == false)
        let incompleteData = Data("{\"version\":1,\"stepsCompleted\":4,\"totalSteps\":4}".utf8)
        let incompleteURL = dirs.staging.appending(component: "incomplete.json")
        try incompleteData.write(to: incompleteURL)
        #expect(try await host.verifyLocalLoad(stagedFileURL: incompleteURL, expectedSHA256: CanonicalManifestDigest.sha256Hex(of: incompleteData)) == false)
        let linkURL = dirs.staging.appending(component: "linked.safetensors")
        try FileManager.default.createSymbolicLink(at: linkURL, withDestinationURL: artifact.url)
        #expect(try await host.verifyLocalLoad(stagedFileURL: linkURL, expectedSHA256: artifact.sha256) == false)
        let hardSrc = dirs.root.appending(component: "hard-src.safetensors")
        try artifact.data.write(to: hardSrc)
        let hardDst = dirs.staging.appending(component: "hard-dst.safetensors")
        #expect(Darwin.link(hardSrc.path, hardDst.path) == 0)
        #expect(try await host.verifyLocalLoad(stagedFileURL: hardDst, expectedSHA256: artifact.sha256) == false)
        await #expect(throws: DistillationRunError.corpusDrift("local_corpus_file_sha256_drift")) {
            try await host.verifyCorpusIntegrity(for: makeSpec1673(corpusMixID: "drift-mix", localCorpusSHA: hexDigest("different")))
        }
        let (symReq, symPreview) = try makeLaunchRequest(spec: makeSpec1673(corpusMixID: "drift-mix", localCorpusSHA: corpusSHA), requestID: "req-1673-symlink-stage")
        let run = try await host.submitRun(symReq, preview: symPreview)
        _ = try await pollUntilTerminal(host: host, providerRunID: run.providerRunID)
        let linkedStage = dirs.root.appending(component: "stage-link")
        try FileManager.default.createSymbolicLink(at: linkedStage, withDestinationURL: dirs.staging)
        await #expect(throws: DistillationRunError.pathViolation("staging_root_unavailable_or_symlink")) {
            _ = try await host.pullArtifact(providerRunID: run.providerRunID, connectorID: "local-studio", stagingRoot: linkedStage)
        }
    }
}

@Suite("LiveDistillationRunHost #1673 Colab and DiLoCo handoff validation")
struct LiveDistillationRemoteHandoff1673Tests {
    @Test("Reachable pinned HTTPS Colab and DiLoCo handoff configs validate compatibility and detect endpoint mismatch")
    func remoteHandoffCompatibilityAndMismatch() async throws {
        let dirs = try Distill1673Dirs()
        defer { dirs.cleanup() }
        let corpusSHA = try dirs.writeCorpus(name: "remote-mix.jsonl", content: "{\"text\":\"ok\"}\n")
        try dirs.writeValidRemotePair()
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orchestrator.loadModel(path: "org/local-model")
        let host = LiveDistillationRunHost(
            orchestrator: orchestrator, corporaRoot: dirs.corpora,
            connectorsConfigURL: dirs.configURL, remoteProbe: { _, _ in true }
        )
        let colabSpec = makeSpec1673(
            corpusMixID: "remote-mix", localCorpusSHA: corpusSHA,
            connectorID: "colab-handoff", connectorKind: .colab,
            destination: "https://colab.example.com/handoff"
        )
        #expect(try await host.validateCompatibility(for: colabSpec).compatible)
        try await host.verifyCorpusIntegrity(for: colabSpec)

        let dilocoSpec = makeSpec1673(
            corpusMixID: "remote-mix", localCorpusSHA: corpusSHA,
            connectorID: "diloco-handoff", connectorKind: .diloco,
            destination: "https://diloco.example.com/handoff"
        )
        #expect(try await host.validateCompatibility(for: dilocoSpec).compatible)

        let mismatchSpec = makeSpec1673(
            corpusMixID: "remote-mix", localCorpusSHA: corpusSHA,
            connectorID: "colab-handoff", connectorKind: .colab,
            destination: "https://other.example.com/handoff"
        )
        let mismatch = try await host.validateCompatibility(for: mismatchSpec)
        #expect(!mismatch.compatible && mismatch.reason == "remote_endpoint_mismatch")
    }

    @Test("Insecure HTTP, wildcards, secrets, absolute paths, and invalid peer manifests fail closed with no leaks")
    func remoteHandoffRejectsUnsafeConfigs() async throws {
        let dirs = try Distill1673Dirs()
        defer { dirs.cleanup() }
        try dirs.writeValidRemotePair()
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let host = LiveDistillationRunHost(
            orchestrator: orchestrator, corporaRoot: dirs.corpora,
            connectorsConfigURL: dirs.configURL, remoteProbe: { _, _ in true }
        )
        let badConfigs = [
            "{\"colab\":{\"enabled\":true,\"endpointURL\":\"http://colab.example.com/handoff\",\"allowedHosts\":[\"colab.example.com\"],\"allowInsecureLoopbackHTTP\":true,\"trainerConfigPath\":\"configs/colab.json\"}}",
            "{\"colab\":{\"enabled\":true,\"endpointURL\":\"http://127.0.0.1:8787/handoff\",\"allowedHosts\":[\"127.0.0.1\"],\"allowInsecureLoopbackHTTP\":false,\"trainerConfigPath\":\"configs/colab.json\"}}",
            "{\"colab\":{\"enabled\":true,\"endpointURL\":\"https://colab.example.com/handoff?token=sk-1234567890abcdef\",\"allowedHosts\":[\"colab.example.com\"],\"trainerConfigPath\":\"configs/colab.json\"}}",
            "{\"colab\":{\"enabled\":true,\"endpointURL\":\"https://colab.example.com/handoff\",\"allowedHosts\":[\"*\"],\"trainerConfigPath\":\"configs/colab.json\"}}",
            "{\"colab\":{\"enabled\":true,\"endpointURL\":\"https://colab.example.com/handoff\",\"allowedHosts\":[\"colab.example.com\"],\"hmacSecretEnvName\":\"sk-1234567890abcdef\",\"trainerConfigPath\":\"configs/colab.json\"}}",
            "{\"colab\":{\"enabled\":true,\"endpointURL\":\"https://colab.example.com/handoff\",\"allowedHosts\":[\"colab.example.com\"],\"trainerConfigPath\":\"../configs/colab.json\"}}",
            "{\"diloco\":{\"enabled\":true,\"endpointURL\":\"https://diloco.example.com/handoff\",\"allowedHosts\":[\"diloco.example.com\"],\"peerManifestPath\":\"/Users/alice/diloco.json\"}}",
        ]
        for json in badConfigs {
            try Data(json.utf8).write(to: dirs.configURL)
            let statuses = await host.connectorStatuses()
            for remote in statuses where remote.kind.isRemote {
                #expect(!remote.available && remote.unavailableReason == "remote_connector_unavailable" && remote.redactedEndpoint == nil)
            }
        }
    }

    @Test("Unsafe trainer paths, invalid DiLoCo peer manifests, and symlinked configs fail closed")
    func remoteHandoffRejectsBadTargetsAndSymlinks() async throws {
        let dirs = try Distill1673Dirs()
        defer { dirs.cleanup() }
        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine())
        let host = LiveDistillationRunHost(
            orchestrator: orchestrator, corporaRoot: dirs.corpora,
            connectorsConfigURL: dirs.configURL, remoteProbe: { _, _ in true }
        )
        _ = try dirs.writeJSON(validColabTrainerJSON(checkpointDir: "/Users/alice/checkpoints"), relativePath: "configs/bad-trainer.json")
        _ = try dirs.writeJSON(
            "{\"version\":1,\"innerSteps\":999,\"peers\":[{\"peerID\":\"p1\",\"endpointURL\":\"https://diloco.example.com/p1\"}]}",
            relativePath: "configs/bad-diloco.json"
        )
        _ = try dirs.writeJSON(
            "{\"colab\":{\"enabled\":true,\"endpointURL\":\"https://colab.example.com/h\",\"allowedHosts\":[\"colab.example.com\"],\"trainerConfigPath\":\"configs/bad-trainer.json\"},\"diloco\":{\"enabled\":true,\"endpointURL\":\"https://diloco.example.com/h\",\"allowedHosts\":[\"diloco.example.com\"],\"peerManifestPath\":\"configs/bad-diloco.json\"}}",
            relativePath: "distillation_connectors.json"
        )
        let badStatuses = await host.connectorStatuses()
        for remote in badStatuses where remote.kind.isRemote {
            #expect(!remote.available && remote.redactedEndpoint == nil)
        }
        let external = dirs.root.appending(component: "ext-connectors.json")
        _ = try dirs.writeJSON(validColabTrainerJSON(), relativePath: "configs/ok-trainer.json")
        try Data("{\"colab\":{\"enabled\":true,\"endpointURL\":\"https://colab.example.com/h\",\"allowedHosts\":[\"colab.example.com\"],\"trainerConfigPath\":\"configs/ok-trainer.json\"}}".utf8).write(to: external)
        try FileManager.default.removeItem(at: dirs.configURL)
        try FileManager.default.createSymbolicLink(at: dirs.configURL, withDestinationURL: external)
        let symlinkStatuses = await host.connectorStatuses()
        for remote in symlinkStatuses where remote.kind.isRemote {
            #expect(!remote.available && remote.redactedEndpoint == nil)
        }
        let linkTarget = dirs.root.appending(component: "ok-trainer-link.json")
        try FileManager.default.createSymbolicLink(at: linkTarget, withDestinationURL: dirs.root.appending(path: "configs/ok-trainer.json"))
        try FileManager.default.removeItem(at: dirs.configURL)
        try Data("{\"colab\":{\"enabled\":true,\"endpointURL\":\"https://colab.example.com/h\",\"allowedHosts\":[\"colab.example.com\"],\"trainerConfigPath\":\"ok-trainer-link.json\"}}".utf8).write(to: dirs.configURL)
        let linkedCfgStatuses = await host.connectorStatuses()
        for remote in linkedCfgStatuses where remote.kind.isRemote {
            #expect(!remote.available && remote.redactedEndpoint == nil)
        }
    }
}

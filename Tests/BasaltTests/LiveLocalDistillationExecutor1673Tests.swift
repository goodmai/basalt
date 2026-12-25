@testable import BasaltCLI
import BasaltCore
import Foundation
import Testing

private struct Exec1673Dirs {
    let root: URL
    let corpora: URL
    let staging: URL

    init() throws {
        let base = FileManager.default.temporaryDirectory.appending(component: "distill-live-exec-1673-\(UUID().uuidString)")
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
        let data = Data(content.utf8)
        try data.write(to: corpora.appending(component: name))
        return CanonicalManifestDigest.sha256Hex(of: data)
    }

    func runLeaves() -> [String] {
        let dir = staging.appending(component: "local-exec")
        return (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
    }
}

private actor Exec1673Gate {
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

    func waitForRelease() async throws(BasaltError) {
        if Task.isCancelled { throw .cancelled }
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
        if Task.isCancelled { throw .cancelled }
    }
}

private enum FakeTrainingBehavior: Sendable {
    case writeValidAdapter(midStep: Int, midLoss: Double, finalLoss: Float, gate: Exec1673Gate?)
    case failWith(BasaltError)
    case returnBadLoss(Float)
    case writeCorruptSafetensors
    case returnWrongAdapterDir(String)
}

private actor FakeLabDistillEngine: InferenceEngine, ModelLab {
    private var loaded = false
    private var behavior: FakeTrainingBehavior
    private(set) var callCount = 0
    private(set) var lastRequest: CorpusTrainRequest?
    private(set) var sawSnapshotFile = false
    private(set) var enteredLease = false
    private(set) var releasedLease = false

    init(behavior: FakeTrainingBehavior) {
        self.behavior = behavior
    }

    var isLoaded: Bool { loaded }
    var activeAdapter: String? { nil }

    func useAdapter(_ name: String?) async throws(BasaltError) {}
    func load(modelPath: String) async throws(BasaltError) { loaded = true }
    func unload() async { loaded = false }

    func generate(request: GenerationRequest) async throws(BasaltError) -> GenerationResponse {
        GenerationResponse(
            generatedText: "ok",
            promptTokens: 1,
            completionTokens: 1,
            tokensPerSecond: 1,
            generationTime: 0,
            timeToFirstToken: 0,
            memory: .init(peakBytes: 0, activeBytes: 0, cacheBytes: 0),
            finishReason: .stop
        )
    }

    func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        throw .inferenceError("stream_unused")
    }

    func anatomy() async throws(BasaltError) -> ModelAnatomy { throw .invalidRequestStructure(details: "unused") }
    func tensors(matching filter: String?) async throws(BasaltError) -> [TensorInfo] { [] }
    func tensor(_ request: TensorRequest) async throws(BasaltError) -> TensorReport { throw .invalidRequestStructure(details: "unused") }
    func promptCacheReport(namespace: String?) async -> PromptCacheReport { PromptCacheReport(budget: 0, bytes: 0, evictions: 0, namespaces: []) }
    func trace(_ request: TraceRequest) async throws(BasaltError) -> TraceReport { TraceReport(tokens: [], position: 0, layers: [], final: []) }
    func intervene(_ intervention: Intervention) async throws(BasaltError) -> OverlayInfo { throw .invalidRequestStructure(details: "unused") }
    func applyDelta(_ delta: WeightDelta) async throws(BasaltError) -> OverlayInfo { throw .invalidRequestStructure(details: "unused") }
    func overlays() async -> [OverlayInfo] { [] }
    func undo(_ overlay: OverlayID) async throws(BasaltError) { throw .invalidRequestStructure(details: "unused") }
    func compare(_ request: CompareRequest) async throws(BasaltError) -> CompareReport { CompareReport(rows: []) }

    func trainCorpus(_ request: CorpusTrainRequest, lease: StepLease?) async throws(BasaltError) -> CorpusTrainReport {
        callCount += 1
        lastRequest = request
        sawSnapshotFile = FileManager.default.fileExists(atPath: request.corpus.source)
        let ticket = try await lease?.enter()
        if ticket != nil {
            enteredLease = true
        }
        defer {
            if let ticket, let lease {
                await withTaskCancellationShield {
                    await lease.leave(ticket)
                }
                releasedLease = true
            }
        }
        return try await executeBehavior(request: request, lease: lease)
    }

    private func executeBehavior(
        request: CorpusTrainRequest,
        lease: StepLease?
    ) async throws(BasaltError) -> CorpusTrainReport {
        switch behavior {
        case .failWith(let error):
            throw error
        case .returnBadLoss(let badLoss):
            guard let output = request.output else { throw .inferenceError("missing_output") }
            try writeSafetensors(to: URL(fileURLWithPath: output))
            var report = CorpusTrainReport()
            report.keptRows = 2
            report.heldOutRows = 1
            report.losses = [badLoss]
            report.adapterDirectory = output
            return report
        case .writeCorruptSafetensors:
            guard let output = request.output else { throw .inferenceError("missing_output") }
            let dir = URL(fileURLWithPath: output)
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try? Data("not-safetensors".utf8).write(to: dir.appending(component: "adapters.safetensors"))
            var report = CorpusTrainReport()
            report.keptRows = 2
            report.heldOutRows = 1
            report.losses = [0.4]
            report.adapterDirectory = output
            return report
        case .returnWrongAdapterDir(let wrong):
            var report = CorpusTrainReport()
            report.keptRows = 2
            report.heldOutRows = 1
            report.losses = [0.4]
            report.adapterDirectory = wrong
            return report
        case .writeValidAdapter(let midStep, let midLoss, let finalLoss, let gate):
            return try await runValidAdapter(
                request: request, lease: lease,
                midStep: midStep, midLoss: midLoss, finalLoss: finalLoss, gate: gate
            )
        }
    }

    private func runValidAdapter(
        request: CorpusTrainRequest,
        lease: StepLease?,
        midStep: Int,
        midLoss: Double,
        finalLoss: Float,
        gate: Exec1673Gate?
    ) async throws(BasaltError) -> CorpusTrainReport {
        if let progress = lease?.progress {
            await progress(midStep, midLoss)
        }
        if let gate {
            await gate.signalEntered()
            try await gate.waitForRelease()
        }
        guard let output = request.output else { throw .inferenceError("missing_output") }
        try writeSafetensors(to: URL(fileURLWithPath: output))
        var report = CorpusTrainReport()
        report.keptRows = 2
        report.heldOutRows = 1
        report.losses = [Float(midLoss), finalLoss]
        report.nllBefore = 1.2
        report.nllAfter = 0.7
        report.adapterDirectory = output
        var prov = AdapterProvenance(
            corpus: request.corpus,
            datasetRepo: nil,
            baseModelFingerprint: "fp-test",
            method: request.effectiveMethod
        )
        prov.iterations = request.iterations
        report.provenance = prov
        return report
    }

    private func writeSafetensors(to dir: URL) throws(BasaltError) {
        let tensorBytes: [UInt8] = [0, 0, 128, 63]
        let header = Data("{\"lora_a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}".utf8)
        var length = UInt64(header.count).littleEndian
        var payload = Data(bytes: &length, count: 8)
        payload.append(header)
        payload.append(contentsOf: tensorBytes)
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try payload.write(to: dir.appending(component: "adapters.safetensors"))
        } catch {
            throw .inferenceError("fixture_write_failed")
        }
    }
}

private func digestHex(_ label: String) -> String {
    CanonicalManifestDigest.sha256Hex(of: Data(label.utf8))
}

private struct SpecParams {
    var teacherID: String = "org/student"
    var teacherRevision: String = "rev-s1"
    var studentID: String = "org/student"
    var studentRevision: String = "rev-s1"
    var corpusMixID: String = "sci-mix"
    var localCorpusSHA: String? = nil
    var steps: Int = 4
    var batchSize: Int = 2
    var dilocoInnerSteps: Int? = nil
    var connectorID: String = "local-studio"
    var connectorKind: DistillationConnectorKind = .local
    var destination: String = "local"
}

private func makeExecLaunch(
    _ params: SpecParams = SpecParams(),
    requestID: String = "req-live-exec-1673-01"
) throws -> (DistillationLaunchRequest, DistillationValidationPreview) {
    let spec = DistillationRunSpec(
        models: DistillationModelBinding(
            teacherID: params.teacherID,
            teacherRevision: params.teacherRevision,
            studentID: params.studentID,
            studentRevision: params.studentRevision,
            tokenizerCompatibilityDigest: digestHex("tok-1673")
        ),
        schedule: DistillationSchedule(
            steps: params.steps,
            batchSize: params.batchSize,
            learningRate: 1e-4,
            dilocoInnerSteps: params.dilocoInnerSteps
        ),
        corpus: DistillationCorpusBinding(
            corpusMixID: params.corpusMixID,
            corpusMixManifestSHA256: digestHex("mix-1673"),
            selectedRowsFingerprintSHA256: digestHex("rows-1673"),
            localCorpusContentSHA256: params.localCorpusSHA
        ),
        resourceEnvelope: DistillationResourceEnvelope(
            estimatedVRAMGiB: 16.0,
            estimatedTransferBytes: 0,
            estimatedDurationSeconds: 60,
            accelerator: "m4-pro"
        ),
        handoff: DistillationHandoffBinding(
            connectorID: params.connectorID,
            connectorKind: params.connectorKind,
            transferManifestDigest: digestHex("xfer-1673"),
            destinationEndpoint: params.destination
        )
    )
    let preview = try DistillationValidationPreview.make(spec: spec)
    let request = DistillationLaunchRequest(
        requestID: requestID,
        spec: preview.spec,
        launchConfirmDigest: preview.launchConfirmDigest,
        confirmLaunch: true
    )
    return (request, preview)
}

private func pollExecTerminal(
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

private func assertRedacted(_ value: String?) {
    guard let value else { return }
    #expect(!value.contains("/"))
    #expect(!value.contains("alice"))
    #expect(!value.contains("sk-"))
}

private func assertRedactedError(_ error: DistillationRunError) {
    switch error {
    case .hostUnavailable, .forbiddenOwnership, .duplicateRequestMismatch, .notFound:
        return
    case .invalidRequest(let reason),
         .incompatibleRecipe(let reason),
         .confirmationRequired(let reason),
         .corpusDrift(let reason),
         .conflict(let reason),
         .integrityMismatch(let reason),
         .pathViolation(let reason),
         .providerFailed(let reason):
        assertRedacted(reason)
    }
}

@Suite("LiveLocalDistillationExecutor #1673 containment, ModelLab execution, and redaction")
struct LiveLocalDistillationExecutor1673Tests {
    @Test("Missing, traversal, and symlinked corpus paths and symlinked staging root fail closed")
    func rejectsUnsafeCorpusAndStagingPaths() async throws {
        let dirs = try Exec1673Dirs()
        defer { dirs.cleanup() }
        let validSHA = try dirs.writeCorpus(
            name: "safe.jsonl",
            content: "{\"text\":\"row-one\"}\n{\"text\":\"row-two\"}\n"
        )
        let outsideFile = dirs.root.appending(component: "escape.jsonl")
        try Data("{\"text\":\"a\"}\n{\"text\":\"b\"}\n".utf8).write(to: outsideFile)
        try FileManager.default.createSymbolicLink(
            at: dirs.corpora.appending(component: "linked.jsonl"),
            withDestinationURL: outsideFile
        )
        let linkedStage = dirs.root.appending(component: "stage-symlink")
        try FileManager.default.createSymbolicLink(at: linkedStage, withDestinationURL: dirs.staging)

        let engine = FakeLabDistillEngine(behavior: .writeValidAdapter(midStep: 1, midLoss: 0.5, finalLoss: 0.3, gate: nil))
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "org/student"); await orchestrator.setModelId("org/student")
        let executor = LiveLocalDistillationExecutor.make(orchestrator: orchestrator, corporaRoot: dirs.corpora, stagingRoot: dirs.staging)

        for mixID in ["missing-mix", "linked"] {
            let (req, preview) = try makeExecLaunch(SpecParams(corpusMixID: mixID), requestID: "req-path-check-01")
            do {
                _ = try await executor(req, preview) { _ in }
                Issue.record("Expected pathViolation for mixID \(mixID)")
            } catch {
                assertRedactedError(error)
                guard case .pathViolation = error else {
                    Issue.record("Expected pathViolation, got \(error)")
                    return
                }
            }
        }
        for traversalID in ["../escape", "sub/file"] {
            #expect(throws: DistillationRunError.pathViolation("invalid_corpus_reference")) {
                _ = try LocalDistillIO.corpusRelativePath(for: traversalID)
            }
            #expect(throws: DistillationRunError.invalidRequest("invalid_corpus_mix_id")) {
                _ = try makeExecLaunch(SpecParams(corpusMixID: traversalID), requestID: "req-path-check-02")
            }
        }
        let symlinkExec = LiveLocalDistillationExecutor.make(orchestrator: orchestrator, corporaRoot: dirs.corpora, stagingRoot: linkedStage)
        let (stageReq, stagePreview) = try makeExecLaunch(SpecParams(corpusMixID: "safe", localCorpusSHA: validSHA), requestID: "req-stage-symlink-01")
        await #expect(throws: DistillationRunError.pathViolation("staging_root_unavailable_or_symlink")) {
            _ = try await symlinkExec(stageReq, stagePreview) { _ in }
        }
        #expect(await engine.callCount == 0)
    }

    @Test("Invalid JSONL, single-row corpus, SHA-256 mismatch, and unsupported schedules fail closed")
    func rejectsBadCorpusAndIncompatibleSpecs() async throws {
        let dirs = try Exec1673Dirs()
        defer { dirs.cleanup() }
        let badJSONLSHA = try dirs.writeCorpus(name: "broken.jsonl", content: "not-json\n{\"text\":\"ok\"}\n")
        let oneRowSHA = try dirs.writeCorpus(name: "single.jsonl", content: "{\"text\":\"only-one\"}\n")
        let validSHA = try dirs.writeCorpus(name: "valid.jsonl", content: "{\"text\":\"a\"}\n{\"text\":\"b\"}\n")
        let engine = FakeLabDistillEngine(behavior: .writeValidAdapter(midStep: 1, midLoss: 0.5, finalLoss: 0.3, gate: nil))
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "org/student"); await orchestrator.setModelId("org/student")
        let executor = LiveLocalDistillationExecutor.make(orchestrator: orchestrator, corporaRoot: dirs.corpora, stagingRoot: dirs.staging)

        let (badJSONReq, badJSONPreview) = try makeExecLaunch(SpecParams(corpusMixID: "broken", localCorpusSHA: badJSONLSHA))
        await #expect(throws: DistillationRunError.corpusDrift("invalid_corpus_jsonl")) {
            _ = try await executor(badJSONReq, badJSONPreview) { _ in }
        }
        let (oneRowReq, oneRowPreview) = try makeExecLaunch(SpecParams(corpusMixID: "single", localCorpusSHA: oneRowSHA))
        await #expect(throws: DistillationRunError.corpusDrift("corpus_insufficient_rows")) {
            _ = try await executor(oneRowReq, oneRowPreview) { _ in }
        }
        let (shaReq, shaPreview) = try makeExecLaunch(SpecParams(corpusMixID: "valid", localCorpusSHA: digestHex("wrong")))
        await #expect(throws: DistillationRunError.corpusDrift("local_corpus_file_sha256_drift")) {
            _ = try await executor(shaReq, shaPreview) { _ in }
        }
        let (dilocoReq, dilocoPreview) = try makeExecLaunch(SpecParams(corpusMixID: "valid", localCorpusSHA: validSHA, dilocoInnerSteps: 4))
        await #expect(throws: DistillationRunError.incompatibleRecipe("diloco_unsupported_locally")) {
            _ = try await executor(dilocoReq, dilocoPreview) { _ in }
        }
        let (batchReq, batchPreview) = try makeExecLaunch(SpecParams(corpusMixID: "valid", localCorpusSHA: validSHA, batchSize: 128))
        await #expect(throws: DistillationRunError.incompatibleRecipe("batch_size_unsupported_locally")) {
            _ = try await executor(batchReq, batchPreview) { _ in }
        }
        let (stepReq, stepPreview) = try makeExecLaunch(SpecParams(corpusMixID: "valid", localCorpusSHA: validSHA, steps: 20_000))
        await #expect(throws: DistillationRunError.incompatibleRecipe("steps_out_of_range")) {
            _ = try await executor(stepReq, stepPreview) { _ in }
        }
        let (tsReq, tsPreview) = try makeExecLaunch(SpecParams(teacherID: "org/teacher", corpusMixID: "valid", localCorpusSHA: validSHA))
        await #expect(throws: DistillationRunError.incompatibleRecipe("teacher_student_distill_unsupported_locally")) {
            _ = try await executor(tsReq, tsPreview) { _ in }
        }
        let (mmReq, mmPreview) = try makeExecLaunch(SpecParams(teacherID: "org/other", studentID: "org/other", corpusMixID: "valid", localCorpusSHA: validSHA))
        await #expect(throws: DistillationRunError.incompatibleRecipe("loaded_student_model_mismatch")) {
            _ = try await executor(mmReq, mmPreview) { _ in }
        }
        let (okReq, okPreview) = try makeExecLaunch(SpecParams(corpusMixID: "valid", localCorpusSHA: validSHA))
        let tampered = DistillationValidationPreview(
            spec: okPreview.spec,
            launchConfirmDigest: digestHex("tampered"),
            estimatedTransferBytes: 0,
            redactedDestination: "local",
            executionSteps: okPreview.executionSteps
        )
        await #expect(throws: DistillationRunError.confirmationRequired("launch_confirm_digest_mismatch")) {
            _ = try await executor(okReq, tampered) { _ in }
        }
        #expect(await engine.callCount == 0)
    }
}

private func verifyPullAndManifest(
    host: LiveDistillationRunHost,
    done: DistillationProviderAck,
    requestID: String,
    dirs: Exec1673Dirs
) async throws {
    let pull = try await host.pullArtifact(
        providerRunID: done.providerRunID,
        connectorID: "local-studio",
        stagingRoot: dirs.staging
    )
    guard case .file(let relPath) = pull else {
        Issue.record("Expected staged file pull source")
        return
    }
    let stagedURL = dirs.staging.appending(path: relPath)
    let expectedSHA = try #require(done.expectedSHA256)
    #expect(try await host.verifyLocalLoad(stagedFileURL: stagedURL, expectedSHA256: expectedSHA))
    let leaf = try #require(dirs.runLeaves().first)
    let runDir = dirs.staging.appending(path: "local-exec/\(leaf)")
    #expect(!FileManager.default.fileExists(atPath: runDir.appending(component: "corpus.jsonl").path))
    let manifestData = try Data(contentsOf: runDir.appending(component: "manifest.json"))
    let manifest = try JSONDecoder().decode(DistillationCheckpointManifest.self, from: manifestData)
    #expect(manifest.isValid)
    #expect(manifest.format == "basalt-distill-manifest-v1")
    #expect(manifest.runID == requestID)
    #expect(manifest.weightsSHA256 == expectedSHA)
    #expect(manifest.byteCount == done.expectedByteCount)
    #expect(manifest.stepsCompleted == 4 && manifest.totalSteps == 4)
}

@Suite("LiveLocalDistillationExecutor #1673 lifecycle and cancellation")
struct LiveLocalDistillationLifecycle1673Tests {
    @Test("End-to-end LiveDistillationRunHost submit, progress, pullArtifact, verifyLocalLoad, and manifest write succeed")
    func endToEndHostPullVerifyAndManifest() async throws {
        let dirs = try Exec1673Dirs()
        defer { dirs.cleanup() }
        let corpusSHA = try dirs.writeCorpus(name: "sci-mix.jsonl", content: "{\"text\":\"alpha\"}\n{\"text\":\"beta\"}\n")
        let gate = Exec1673Gate()
        let engine = FakeLabDistillEngine(behavior: .writeValidAdapter(midStep: 2, midLoss: 0.5, finalLoss: 0.25, gate: gate))
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "org/student"); await orchestrator.setModelId("org/student")
        let executor = LiveLocalDistillationExecutor.make(orchestrator: orchestrator, corporaRoot: dirs.corpora, stagingRoot: dirs.staging)
        let host = LiveDistillationRunHost(orchestrator: orchestrator, corporaRoot: dirs.corpora, localExecutor: executor, connectorsConfigURL: dirs.root.appending(component: "distillation_connectors.json"))
        let (request, preview) = try makeExecLaunch(SpecParams(corpusMixID: "sci-mix", localCorpusSHA: corpusSHA, steps: 4), requestID: "req-e2e-live-1673-01")
        let launched = try await host.submitRun(request, preview: preview)
        await gate.waitUntilEntered()
        let mid = try await host.pollRun(providerRunID: launched.providerRunID, connectorID: "local-studio")
        #expect(mid.phase == .running && mid.progress?.step == 2 && mid.progress?.loss == 0.5)
        assertRedacted(mid.progress?.redactedMessage)
        await gate.openRelease()
        let done = try await pollExecTerminal(host: host, providerRunID: launched.providerRunID)
        #expect(done.phase == .completed)
        #expect(done.progress?.step == 4 && done.progress?.totalSteps == 4 && done.progress?.loss == 0.25)
        assertRedacted(done.progress?.redactedMessage)
        let sawSnapshot = await engine.sawSnapshotFile
        let enteredLease = await engine.enteredLease
        let releasedLease = await engine.releasedLease
        #expect(sawSnapshot)
        #expect(enteredLease)
        #expect(releasedLease)
        try await verifyPullAndManifest(host: host, done: done, requestID: request.requestID, dirs: dirs)
    }

    @Test("Mid-run cancelRun terminates deterministically and removes corpus snapshot")
    func midRunCancellationCleansUp() async throws {
        let dirs = try Exec1673Dirs()
        defer { dirs.cleanup() }
        let corpusSHA = try dirs.writeCorpus(name: "cancel-mix.jsonl", content: "{\"text\":\"one\"}\n{\"text\":\"two\"}\n")
        let gate = Exec1673Gate()
        let engine = FakeLabDistillEngine(behavior: .writeValidAdapter(midStep: 1, midLoss: 0.8, finalLoss: 0.4, gate: gate))
        let orchestrator = ModelOrchestratorActor(engine: engine)
        try await orchestrator.loadModel(path: "org/student"); await orchestrator.setModelId("org/student")
        let executor = LiveLocalDistillationExecutor.make(orchestrator: orchestrator, corporaRoot: dirs.corpora, stagingRoot: dirs.staging)
        let host = LiveDistillationRunHost(orchestrator: orchestrator, corporaRoot: dirs.corpora, localExecutor: executor, connectorsConfigURL: dirs.root.appending(component: "distillation_connectors.json"))
        let (request, preview) = try makeExecLaunch(SpecParams(corpusMixID: "cancel-mix", localCorpusSHA: corpusSHA, steps: 4), requestID: "req-cancel-live-1673-01")
        let launched = try await host.submitRun(request, preview: preview)
        await gate.waitUntilEntered()
        let cancelled = try await host.cancelRun(providerRunID: launched.providerRunID, connectorID: "local-studio")
        #expect(cancelled.phase == .cancelled)
        assertRedacted(cancelled.progress?.redactedMessage)
        #expect(dirs.runLeaves().isEmpty)
    }
}

extension LiveLocalDistillationExecutor1673Tests {
    @Test("Engine errors, non-finite losses, corrupt safetensors, and unexpected adapter dir fail closed without leaks")
    func redactsEngineFailuresAndRejectsInvalidOutputs() async throws {
        let dirs = try Exec1673Dirs()
        defer { dirs.cleanup() }
        let corpusSHA = try dirs.writeCorpus(
            name: "err-mix.jsonl",
            content: "{\"text\":\"first\"}\n{\"text\":\"second\"}\n"
        )
        let cases: [(FakeTrainingBehavior, DistillationRunError)] = [
            (.failWith(.inferenceError("boom at /Users/alice/secret/sk-1234567890abcdef")), .providerFailed("local_training_failed")),
            (.failWith(.serverBusy(retryAfterSeconds: 2)), .conflict("server_busy")),
            (.returnBadLoss(.nan), .providerFailed("local_training_invalid_loss")),
            (.writeCorruptSafetensors, .integrityMismatch("invalid_adapter_safetensors")),
            (.returnWrongAdapterDir("/Users/alice/escape"), .pathViolation("unexpected_adapter_directory")),
        ]
        for (index, pair) in cases.enumerated() {
            let engine = FakeLabDistillEngine(behavior: pair.0)
            let orchestrator = ModelOrchestratorActor(engine: engine)
            try await orchestrator.loadModel(path: "org/student"); await orchestrator.setModelId("org/student")
            let executor = LiveLocalDistillationExecutor.make(
                orchestrator: orchestrator,
                corporaRoot: dirs.corpora,
                stagingRoot: dirs.staging
            )
            let (request, preview) = try makeExecLaunch(
                SpecParams(corpusMixID: "err-mix", localCorpusSHA: corpusSHA, steps: 2),
                requestID: "req-err-live-1673-\(index)"
            )
            do {
                _ = try await executor(request, preview) { _ in }
                Issue.record("Expected failure for case \(index)")
            } catch {
                assertRedactedError(error)
                #expect(error == pair.1)
            }
        }
    }
}

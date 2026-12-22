import BasaltCore
import Darwin
import Foundation
import Testing
@testable import BasaltServer

actor StudioHostFixture: StudioTrainingHost {
    enum Behavior: Sendable {
        case complete, busy, pending, saving, releasing, stale, failure, nonFinite, gateAbort
        case emptyTrain, emptyValidation, switching, hardware, baseline
    }

    private let behavior: Behavior
    nonisolated let entered = AsyncStream<Void>.makeStream()
    nonisolated let resume = AsyncStream<Void>.makeStream()
    private(set) var inspected = 0
    private(set) var reservations = 0
    private(set) var runs = 0
    private(set) var releases: [String] = []
    private(set) var delayed: (@Sendable (Int, Double) async -> Void)?

    init(_ behavior: Behavior = .complete) {
        self.behavior = behavior
    }

    nonisolated func wait() async { for await _ in entered.stream {} }
    nonisolated func unblock() { resume.continuation.finish() }

    private func pause() async {
        entered.continuation.finish()
        for await _ in resume.stream {}
    }

    func inspectStudio(
        _ recipe: StudioTrainingRecipe, root: URL, sessionID: String
    ) async throws(BasaltError) -> StudioInspection {
        inspected += 1
        #expect(root.lastPathComponent == "corpora")
        return StudioInspection(
            recipe: recipe, sessionID: sessionID, fingerprint: try CanonicalManifestDigest.sha256Hex(of: recipe),
            tokenizerRevision: "test",
            counts: .init(
                accepted: 4, malformed: 1, duplicates: 1, filtered: 0,
                trainCount: behavior == .emptyTrain ? 0 : (behavior == .emptyValidation ? 4 : 3),
                validationCount: behavior == .emptyTrain ? 4 : (behavior == .emptyValidation ? 0 : 1)
            ),
            histogram: [4, 0, 0, 0]
        )
    }

    func reserveStudio(_ start: StudioStart) async throws(BasaltError) {
        reservations += 1
        if behavior == .busy { throw .serverBusy(retryAfterSeconds: 1) }
        if behavior == .pending { await pause() }
    }

    func releaseStudio(_ requestID: String, sessionID: String) async {
        #expect(Task.isCancelled == false)
        releases.append(requestID + sessionID)
        if behavior == .releasing { await pause() }
    }

    func trainStudio(
        _ start: StudioStart, root: URL, staging: URL, onCancel: @escaping @Sendable () -> Void,
        progress: @escaping @Sendable (Int, Double) async -> Void
    ) async throws(BasaltError) {
        runs += 1
        delayed = progress
        #expect(root.lastPathComponent == "corpora")
        #expect(FileManager.default.fileExists(atPath: staging.path) == false)
        if behavior == .stale { throw .invalidRequestStructure(details: StudioAdmission.staleInspection) }
        if behavior == .switching { throw .modelSwitching(from: "before", to: "after") }
        if behavior == .hardware { throw .inferenceHardwareFailure(reason: "private details") }
        if behavior == .baseline {
            await progress(0, 3)
            await progress(0, 2)
        }
        for step in 1...start.recipe.hyperparameters.steps {
            await progress(step, behavior == .nonFinite ? .nan : 1 / Double(step))
        }
        if behavior == .baseline { await progress(start.recipe.hyperparameters.steps, 0.125) }
        if behavior == .gateAbort { onCancel() }
        if behavior == .saving { await withTaskCancellationShield { await pause() } }
        do { try Self.writeAdapter(staging) }
        catch { throw .inferenceError("fixture storage failed") }
        if behavior == .failure { throw .inferenceError("Private path \(staging.path)") }
    }

    nonisolated static func privateRoot() throws -> URL {
        let root = try TrainingScratch.make()
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: root.path)
        return root
    }

    nonisolated static func writeAdapter(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        for file in ["adapters.safetensors", "adapter_config.json", "adapter_provenance.json"] {
            try Data("fixture".utf8).write(to: url.appending(component: file))
        }
    }

    nonisolated static func recipe(steps: Int = 2) -> StudioTrainingRecipe {
        let hp = StudioHyperparameters(
            learningRate: 0.0001, rank: 8, alpha: 16, steps: steps,
            batch: FineTuningBatch(size: 1, gradAccum: 1, evalEvery: steps, sequenceLength: 512)
        )
        let source = CorpusSourceEntry(id: "source", kind: .localJSONL, locator: "train.v1.jsonl", weight: 1)
        return StudioTrainingRecipe(modelID: "local", method: .lora, hyperparameters: hp, corpus: .init(entries: [source]))
    }

    nonisolated static func command(_ preview: StudioInspection, id: String = UUID().uuidString) -> StudioStart {
        StudioStart(recipe: preview.recipe, fingerprint: preview.fingerprint, requestID: id, sessionID: preview.sessionID)
    }

    nonisolated static func finished(_ id: String, in jobs: StudioJobRegistry) async throws -> StudioJobSnapshot {
        let subscription = try await jobs.subscribe(id, after: 0)
        for await _ in subscription.updates {}
        return try await jobs.snapshot(id, after: 0)
    }
}

@Suite("The Studio registry owns reservations, progress and publication", TrainingScratch(), .timeLimit(.minutes(1)))
struct StudioJobTests {
    private func setup(_ mode: StudioHostFixture.Behavior, steps: Int = 2) async throws
        -> (URL, StudioJobRegistry, StudioHostFixture, StudioStart) {
        let root = try StudioHostFixture.privateRoot()
        let jobs = StudioJobRegistry(sessionID: UUID().uuidString, root: root)
        let host = StudioHostFixture(mode)
        let preview = try await jobs.inspect(StudioHostFixture.recipe(steps: steps), host: host)
        return (root.appending(component: "studio"), jobs, host, StudioHostFixture.command(preview))
    }

    @Test("Concurrent retries share one pending reservation, reject mismatches and recover after publication")
    func retry() async throws {
        let (root, jobs, host, request) = try await setup(.pending)
        let first = Task { try await jobs.start(request, host: host) }
        defer {
            host.unblock()
            await jobs.shutdown()
        }
        await host.wait()
        async let retry = jobs.start(request, host: host)
        let conflict = StudioStart(
            recipe: request.recipe, fingerprint: "different", requestID: request.requestID, sessionID: request.sessionID
        )
        await #expect(throws: StudioJobError.stale) { _ = try await jobs.start(conflict, host: host) }
        let other = StudioStart(
            recipe: request.recipe, fingerprint: request.fingerprint, requestID: UUID().uuidString, sessionID: request.sessionID
        )
        await #expect(throws: StudioJobError.busy) { _ = try await jobs.start(other, host: host) }
        host.unblock()
        let queued = try await first.value
        let replay = try await retry
        #expect(queued.phase == .queued)
        #expect(queued.sequence == 1)
        #expect(replay.jobID == queued.jobID)
        let final = try await StudioHostFixture.finished(queued.jobID, in: jobs)
        #expect(final.phase == .succeeded)
        #expect(final.events.map(\.phase) == [.queued, .running, .running, .running, .succeeded])
        #expect(final.loss == 0.5)
        #expect(final.events.map(\.elapsedSeconds) == final.events.map(\.elapsedSeconds).sorted())
        #expect(try await jobs.start(request, host: host) == final)
        await #expect(throws: StudioJobError.stale) { _ = try await jobs.start(conflict, host: host) }
        #expect(await host.reservations == 1)
        #expect(await host.runs == 1)
        #expect(await host.releases == [request.requestID + request.sessionID])
        let artifact = try #require(final.artifactID)
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path) == [artifact])
        let published = root.appending(component: artifact)
        #expect(try #require(PosixIO.lstat(path: published.path)).st_mode & 0o777 == 0o700)
        let weights = published.appending(component: "adapters.safetensors")
        #expect(try #require(PosixIO.lstat(path: weights.path)).st_mode & 0o777 == 0o600)
    }

    @Test("Disconnecting leaves training intact and cancelled shielded saves cannot publish")
    func cancelDuringSave() async throws {
        let (root, jobs, host, request) = try await setup(.saving)
        defer { host.unblock(); await jobs.shutdown() }
        let job = try await jobs.start(request, host: host)
        await host.wait()
        let subscription = try await jobs.subscribe(job.jobID, after: 0)
        await jobs.unsubscribe(subscription.id)
        let current = try await jobs.snapshot(job.jobID, after: 1)
        #expect(current.phase == .running)
        #expect(current.events.map(\.sequence) == [2, 3, 4])
        let stopping = try await jobs.cancel(job.jobID)
        #expect(stopping.phase == .cancelling)
        #expect(try await jobs.cancel(job.jobID) == stopping)
        host.unblock()
        let final = try await StudioHostFixture.finished(job.jobID, in: jobs)
        #expect(final.phase == .cancelled)
        #expect(final.failure == .cancelled)
        #expect(final.artifactID == nil)
        #expect(try await jobs.cancel(job.jobID) == final)
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path).isEmpty)
        #expect(await host.releases.count == 1)
    }

    @Test("Cancellation after the publication decision waits for the real terminal status")
    func cancelAfterCommit() async throws {
        let (root, jobs, host, request) = try await setup(.releasing)
        defer { host.unblock(); await jobs.shutdown() }
        let job = try await jobs.start(request, host: host)
        await host.wait()
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path).count == 1)
        let (waiting, signal) = AsyncStream<Bool>.makeStream()
        let cancellation = Task {
            defer { signal.finish() }
            return try await jobs.cancel(job.jobID) { signal.yield(true) }
        }
        var events = waiting.makeAsyncIterator()
        let blocked = await events.next()
        #expect(blocked == true)
        host.unblock()
        let final = try await cancellation.value
        #expect(final.phase == .succeeded)
        #expect(final.artifactID != nil)
        #expect(final.events.contains { $0.phase == .cancelling } == false)
    }

    @Test("Shutdown rejects an admission completing after cancellation and releases it once")
    func shutdownPending() async throws {
        let (_, jobs, host, request) = try await setup(.pending)
        let admission = Task { try await jobs.start(request, host: host) }
        await host.wait()
        async let draining: Void = jobs.shutdown()
        await jobs.shutdown()
        await draining
        await #expect(throws: StudioJobError.unavailable) { _ = try await admission.value }
        await #expect(throws: StudioJobError.unavailable) { _ = try await jobs.start(request, host: host) }
        #expect(await host.runs == 0)
        #expect(await host.releases == [request.requestID + request.sessionID])
    }

    @Test("Events roll at 128 and a late callback cannot change an old job or corrupt its successor")
    func history() async throws {
        let (_, jobs, host, request) = try await setup(.complete, steps: 140)
        defer { await jobs.shutdown() }
        let queued = try await jobs.start(request, host: host)
        let final = try await StudioHostFixture.finished(queued.jobID, in: jobs)
        #expect(final.sequence == 143)
        #expect(final.events.map(\.sequence) == Array(16...143))
        let empty = try await jobs.snapshot(queued.jobID, after: 143)
        #expect(empty.events.isEmpty && empty.step == 140 && empty.phase == .succeeded)
        let tail = try await jobs.snapshot(queued.jobID, after: 141)
        #expect(tail.events.map(\.sequence) == [142, 143])
        let late = try #require(await host.delayed)
        let next = StudioStart(
            recipe: request.recipe, fingerprint: request.fingerprint, requestID: UUID().uuidString, sessionID: request.sessionID
        )
        let second = try await jobs.start(next, host: host)
        await late(5, .nan)
        let after = try await StudioHostFixture.finished(second.jobID, in: jobs)
        #expect(after.phase == .succeeded)
        #expect(after.artifactID != final.artifactID)
        #expect(try await jobs.snapshot(queued.jobID, after: 0) == final)
    }
}

extension StudioJobTests {
    @Test("Failures, stale inputs, invalid progress and gate cancellation leave an existing adapter unchanged",
          arguments: [StudioHostFixture.Behavior.failure, .stale, .nonFinite, .gateAbort, .hardware, .switching])
    func refused(_ mode: StudioHostFixture.Behavior) async throws {
        let (root, jobs, host, request) = try await setup(mode)
        defer { await jobs.shutdown() }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        let old = root.appending(component: "previous")
        try StudioHostFixture.writeAdapter(old)
        let job = try await jobs.start(request, host: host)
        let final = try await StudioHostFixture.finished(job.jobID, in: jobs)
        #expect(final.phase == (mode == .gateAbort ? .cancelled : .failed))
        let expected: StudioFailureCode = switch mode {
        case .hardware, .switching: .unavailable
        case .stale: .stale
        case .gateAbort: .cancelled
        case .complete, .busy, .pending, .saving, .releasing, .failure, .nonFinite, .emptyTrain, .emptyValidation, .baseline: .training
        }
        #expect(final.failure == expected)
        #expect(final.artifactID == nil)
        #expect(final.events.allSatisfy { $0.loss?.isFinite != false })
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path) == ["previous"])
        let bytes = try Data(contentsOf: old.appending(component: "adapters.safetensors"))
        #expect(bytes == Data("fixture".utf8))
        #expect(try String(decoding: JSONEncoder().encode(final), as: UTF8.self).contains(root.path) == false)
        #expect(await host.releases.count == 1)
    }

    @Test("An exclusive publish never replaces a concurrently created destination or follows a staging symlink")
    func exclusive() throws {
        let root = try StudioHostFixture.privateRoot()
        let collision = try StudioArtifact(root: root)
        let destination = root.appending(component: "studio").appending(component: collision.artifactID)
        try StudioHostFixture.writeAdapter(collision.staging)
        try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: false)
        #expect(throws: BasaltError.self) { try collision.publish() }
        collision.discardStaging()
        #expect(try FileManager.default.contentsOfDirectory(atPath: destination.path).isEmpty)
        let linked = try StudioArtifact(root: root)
        try FileManager.default.createSymbolicLink(at: linked.staging, withDestinationURL: destination)
        #expect(throws: BasaltError.self) { try linked.publish() }
        linked.discardStaging()
        #expect(PosixIO.isDirectoryNoFollow(path: destination.path))
    }
}

extension StudioJobTests {
    @Test("The generation deadline can fire while Studio waits for a protected save")
    func shutdownSaving() async throws {
        let (root, jobs, host, request) = try await setup(.saving)
        defer { host.unblock(); await jobs.shutdown() }
        let queued = try await jobs.start(request, host: host)
        await host.wait()
        let current = try await jobs.snapshot(queued.jobID, after: 0)
        let subscription = try await jobs.subscribe(queued.jobID, after: current.sequence)
        let gate = GenerationGate()
        let ticket = try await gate.admit()
        let (aborted, signal) = AsyncStream<Bool>.makeStream()
        await gate.onCancel(ticket) { signal.yield(true); signal.finish() }
        let hostEngine = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker(), gate: gate)
        let service = GenerationDrainService(orchestrator: hostEngine, deadline: .zero, studio: jobs)
        let drain = Task { await service.drain() }
        var signals = subscription.updates.makeAsyncIterator()
        let changed = await signals.next()
        #expect(changed == current.sequence + 1)
        #expect(try await jobs.snapshot(queued.jobID, after: 0).phase == .cancelling)
        var notifications = aborted.makeAsyncIterator()
        let generationStopped = await notifications.next()
        #expect(generationStopped == true)
        await gate.release(ticket)
        host.unblock()
        await drain.value
        #expect(try await jobs.snapshot(queued.jobID, after: 0).phase == .cancelled)
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path).isEmpty)
        #expect(await host.releases == [request.requestID + request.sessionID])
    }
}

extension StudioJobTests {
    @Test("Baseline and repeated evaluations preserve every finite observation including the last step")
    func baselineAndRepeatedSteps() async throws {
        let (_, jobs, host, request) = try await setup(.baseline)
        defer { await jobs.shutdown() }
        let queued = try await jobs.start(request, host: host)
        let final = try await StudioHostFixture.finished(queued.jobID, in: jobs)
        #expect(final.phase == .succeeded)
        #expect(final.failure == nil)
        #expect(final.step == final.totalSteps)
        #expect(final.loss == 0.125)
        let measured = final.events.filter { $0.phase == .running && $0.loss != nil }
        #expect(measured.map(\.step) == [0, 0, 1, 2, 2])
        #expect(measured.compactMap(\.loss) == [3, 2, 1, 0.5, 0.125])
        #expect(final.events.map(\.sequence) == Array(1...8))
    }

    @Test("Negative, decreasing and excessive steps stop training without publishing", arguments: [-1, 0, 3])
    func refusedSteps(_ step: Int) async throws {
        let (_, jobs, _, request) = try await setup(.complete)
        defer { await jobs.shutdown() }
        var job = StudioJob(id: UUID().uuidString, start: request, signature: "test")
        let began = job.begin()
        try #require(began)
        job.progress(step: 1, loss: 0.5)
        job.progress(step: step, loss: 0.25)
        job.progress(step: 2, loss: 0.125)
        #expect(job.decision == .stopping(.training))
        let allowed = job.claimPublication()
        #expect(allowed == false)
        job.finish(artifactID: nil, error: .cancelled)
        #expect(job.snapshot().phase == .failed)
        #expect(job.snapshot().failure == .training)
        #expect(job.snapshot().step == 1)
        #expect(job.snapshot().loss == 0.5)
    }

    @Test("Inspection history evicts the oldest distinct fingerprint even after inspecting it twice")
    func previewFIFO() async throws {
        let (_, jobs, host, first) = try await setup(.busy, steps: 1)
        defer { await jobs.shutdown() }
        let second = try await jobs.inspect(StudioHostFixture.recipe(), host: host)
        _ = try await jobs.inspect(first.recipe, host: host)
        for step in 3...256 {
            _ = try await jobs.inspect(StudioHostFixture.recipe(steps: step), host: host)
        }
        await #expect(throws: StudioJobError.busy) { _ = try await jobs.start(first, host: host) }
        let latest = try await jobs.inspect(StudioHostFixture.recipe(steps: 257), host: host)
        await #expect(throws: StudioJobError.stale) { _ = try await jobs.start(first, host: host) }
        for retained in [second, latest] {
            let request = StudioHostFixture.command(retained)
            await #expect(throws: StudioJobError.busy) { _ = try await jobs.start(request, host: host) }
        }
        #expect(await host.inspected == 258)
        #expect(await host.reservations == 3)
        #expect(await host.runs == 0)
    }

    @Test("Read-only weights and configuration can publish with or without provenance", arguments: [false, true])
    func allowedAdapterFiles(_ provenance: Bool) throws {
        let parent = try StudioHostFixture.privateRoot()
        let root = parent.appending(component: ".basalt")
        let output = try StudioArtifact(root: root)
        let staging = output.staging.deletingLastPathComponent()
        #expect(try #require(PosixIO.lstat(path: staging.path)).st_mode & 0o777 == 0o700)
        try StudioHostFixture.writeAdapter(output.staging)
        let fm = FileManager.default
        if !provenance { try fm.removeItem(at: output.staging.appending(component: "adapter_provenance.json")) }
        let names = try fm.contentsOfDirectory(atPath: output.staging.path)
        for name in names {
            try fm.setAttributes([.posixPermissions: 0o400], ofItemAtPath: output.staging.appending(component: name).path)
        }
        try output.publish()
        output.discardStaging(published: true)
        let published = root.appending(component: "studio").appending(component: output.artifactID)
        #expect(try fm.contentsOfDirectory(atPath: published.path).sorted() == names.sorted())
        #expect(try #require(PosixIO.lstat(path: root.path)).st_mode & 0o777 == 0o700)
        for name in names {
            let item = published.appending(component: name)
            #expect(try #require(PosixIO.lstat(path: item.path)).st_mode & 0o777 == 0o600)
            #expect(try Data(contentsOf: item) == Data("fixture".utf8))
        }
    }

    @Test("The staging manifest rejects unknown, missing, empty, linked and nonregular entries",
          arguments: ["unexpected", "missing", "empty", "symlink", "hardlink", "fifo"])
    func invalidAdapterFiles(_ scenario: String) throws {
        let root = try StudioHostFixture.privateRoot()
        let output = try StudioArtifact(root: root)
        let staging = output.staging.deletingLastPathComponent()
        #expect(try #require(PosixIO.lstat(path: staging.path)).st_mode & 0o777 == 0o700)
        let fm = FileManager.default
        try StudioHostFixture.writeAdapter(output.staging)
        let untouched = root.appending(component: "untouched")
        try Data("outside".utf8).write(to: untouched)
        try fm.setAttributes([.posixPermissions: 0o400], ofItemAtPath: untouched.path)
        let weights = output.staging.appending(component: "adapters.safetensors")
        if scenario != "unexpected" { try fm.removeItem(at: weights) }
        switch scenario {
        case "unexpected": try Data("extra".utf8).write(to: output.staging.appending(component: ".extra"))
        case "missing": break
        case "empty": try Data().write(to: weights)
        case "symlink": try fm.createSymbolicLink(at: weights, withDestinationURL: untouched)
        case "hardlink": try fm.linkItem(at: untouched, to: weights)
        case "fifo": try #require(Darwin.mkfifo(weights.path, 0o600) == 0)
        default: Issue.record("Unexpected scenario")
        }
        #expect(throws: BasaltError.self) { try output.publish() }
        output.discardStaging()
        #expect(try fm.contentsOfDirectory(atPath: root.appending(component: "studio").path).isEmpty)
        #expect(try #require(PosixIO.lstat(path: untouched.path)).st_mode & 0o777 == 0o400)
        #expect(try Data(contentsOf: untouched) == Data("outside".utf8))
    }
}

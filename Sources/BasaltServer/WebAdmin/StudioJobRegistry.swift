import BasaltCore
import Foundation

private struct StudioPreviews: Sendable {
    private struct Entry: Sendable {
        let digest: String
        let canStart: Bool
    }

    private var entries: [String: Entry] = [:]
    private var order: [String] = []

    mutating func record(_ preview: StudioInspection, digest: String) {
        let key = preview.fingerprint
        if entries[key] == nil {
            if order.count == 256 { entries.removeValue(forKey: order.removeFirst()) }
            order.append(key)
        }
        entries[key] = Entry(digest: digest, canStart: preview.trainCount > 0 && preview.validationCount > 0)
    }

    func validate(_ fingerprint: String, digest: String) throws(StudioJobError) {
        guard let entry = entries[fingerprint], entry.digest == digest else { throw .stale }
        guard entry.canStart else { throw .invalid }
    }
}

actor StudioJobRegistry {
    private typealias Admission = Result<StudioJobSnapshot, StudioJobError>
    private typealias Inspection = Result<StudioInspection, StudioJobError>
    private struct Reservation {
        let jobID: String
        let requestID: UUID
        let signature: String
        let task: Task<Admission, Never>
    }

    nonisolated let sessionID: String
    private let root: URL
    private var corpus: URL { root.appending(component: "corpora") }
    private let files = StudioArtifactIO()
    private var closed = false
    private var checking: (id: UUID, task: Task<Inspection, Never>)?
    private var previews = StudioPreviews()
    private var pending: Reservation?
    private var active: (id: String, task: Task<Void, Never>)?
    private var requests: [UUID: String] = [:]
    private var jobs: [String: StudioJob] = [:]
    private var observers: [UUID: AsyncStream<Int>.Continuation] = [:]

    init(sessionID: String, root: URL) {
        self.sessionID = sessionID
        self.root = root
    }

    func inspect(_ recipe: StudioTrainingRecipe, host: any StudioTrainingHost) async throws(StudioJobError) -> StudioInspection {
        guard !closed, !Task.isCancelled else { throw .unavailable }
        guard checking == nil, active == nil, pending == nil else { throw .busy }
        let id = UUID()
        let task = Task { [corpus, sessionID] () -> Inspection in
            do throws(BasaltError) {
                return .success(try await host.inspectStudio(recipe, root: corpus, sessionID: sessionID))
            } catch {
                return .failure(.admission(error))
            }
        }
        checking = (id, task)
        let result = await withTaskCancellationHandler { await task.value } onCancel: { task.cancel() }
        guard checking?.id == id else { throw .unavailable }
        checking = nil
        guard !closed, !Task.isCancelled else { throw .unavailable }
        let preview = try result.get()
        guard preview.sessionID == sessionID, !preview.fingerprint.isEmpty else { throw .stale }
        previews.record(preview, digest: try Self.signature(preview.recipe))
        return preview
    }

    func start(_ request: StudioStart, host: any StudioTrainingHost) async throws(StudioJobError) -> StudioJobSnapshot {
        let key = try StudioJob.canonicalUUID(request.requestID)
        _ = try StudioJob.canonicalUUID(request.sessionID)
        guard request.sessionID == sessionID else { throw .stale }
        let signature = try Self.signature(request)
        if let id = requests[key], let job = jobs[id] {
            guard signature == job.signature else { throw .stale }
            return job.snapshot()
        }
        guard !closed else { throw .unavailable }
        if let pending {
            guard pending.requestID == key else { throw .busy }
            guard pending.signature == signature else { throw .stale }
            return try await pending.task.value.get()
        }
        guard checking == nil, active == nil else { throw .busy }
        guard requests.count < 256 else { throw .exhausted }
        try previews.validate(request.fingerprint, digest: Self.signature(request.recipe))
        let id = UUID().uuidString
        let task = Task { await self.admit(request, id: id, host: host) }
        pending = Reservation(jobID: id, requestID: key, signature: signature, task: task)
        return try await task.value.get()
    }

    private static func signature<T: Encodable>(_ value: T) throws(StudioJobError) -> String {
        do { return try CanonicalManifestDigest.sha256Hex(of: value) }
        catch { throw .invalid }
    }

    private func admit(_ request: StudioStart, id: String, host: any StudioTrainingHost) async -> Admission {
        defer { if pending?.jobID == id { pending = nil } }
        guard !closed, pending?.jobID == id else { return .failure(.unavailable) }
        do throws(BasaltError) {
            try await host.reserveStudio(request)
        } catch {
            return .failure(.admission(error))
        }
        guard !closed, !Task.isCancelled, let reservation = pending, reservation.jobID == id else {
            await withTaskCancellationShield { await host.releaseStudio(request.requestID, sessionID: sessionID) }
            return .failure(.unavailable)
        }
        let job = StudioJob(id: id, start: request, signature: reservation.signature)
        requests[reservation.requestID] = id
        jobs[id] = job
        active = (id, Task { await self.execute(request, id: id, host: host) })
        return .success(job.snapshot())
    }

    func shutdown() async {
        closed = true
        let inspection = checking?.task
        let reservation = pending?.task
        let worker = active
        inspection?.cancel()
        reservation?.cancel()
        if let worker { stop(worker.id, reason: .cancelled) }
        await withTaskCancellationShield {
            _ = await inspection?.value
            _ = await reservation?.value
            await worker?.task.value
        }
    }
}

extension StudioJobRegistry {
    private func execute(_ request: StudioStart, id: String, host: any StudioTrainingHost) async {
        let result = await train(request, id: id, host: host)
        await withTaskCancellationShield {
            await host.releaseStudio(request.requestID, sessionID: request.sessionID)
        }
        guard active?.id == id else { return }
        jobs[id]?.finish(artifactID: result.artifact, error: result.failure)
        active = nil
        notify(id)
    }

    private func train(
        _ request: StudioStart, id: String, host: any StudioTrainingHost
    ) async -> (artifact: String?, failure: StudioFailureCode?) {
        guard active?.id == id, jobs[id]?.begin() == true else { return (nil, .cancelled) }
        notify(id)
        guard let output = await files.prepare(root: root) else { return (nil, .storage) }
        var published = false
        defer {
            await withTaskCancellationShield { await files.discardStaging(output, published: published) }
        }
        guard active?.id == id, let worker = active?.task, !Task.isCancelled else { return (nil, .cancelled) }
        do throws(BasaltError) {
            try await host.trainStudio(
                request, root: corpus, staging: output.staging,
                onCancel: { worker.cancel() },
                progress: { [weak self] step, loss in await self?.record(id, step: step, loss: loss) }
            )
        } catch {
            return (nil, Task.isCancelled ? .cancelled : StudioJobError.training(error))
        }
        guard active?.id == id, !closed, !Task.isCancelled else { return (nil, .cancelled) }
        guard jobs[id]?.claimPublication() == true else { return (nil, .training) }
        published = await withTaskCancellationShield { await files.publish(output) }
        return published ? (output.artifactID, nil) : (nil, .storage)
    }

    private func record(_ id: String, step: Int, loss: Double) {
        guard let active, active.id == id, !active.task.isCancelled,
              jobs[id]?.decision == .open else { return }
        jobs[id]?.progress(step: step, loss: loss)
        if jobs[id]?.decision != .open { active.task.cancel() }
        notify(id)
    }

    private func stop(_ id: String, reason: StudioFailureCode) {
        guard let active, active.id == id, jobs[id]?.decision == .open else { return }
        jobs[id]?.stop(reason)
        active.task.cancel()
        notify(id)
    }

    func cancel(
        _ id: String, onPublicationWait: @Sendable () -> Void = {}
    ) async throws(StudioJobError) -> StudioJobSnapshot {
        if let active, active.id == id, jobs[id]?.decision == .publishing {
            onPublicationWait()
            await withTaskCancellationShield { await active.task.value }
        } else {
            stop(id, reason: .cancelled)
        }
        return try snapshot(id, after: 0)
    }
}

extension StudioJobRegistry {
    struct Subscription: Sendable {
        let id: UUID
        let updates: AsyncStream<Int>
    }

    func snapshot(_ id: String, after cursor: Int) throws(StudioJobError) -> StudioJobSnapshot {
        guard let job = jobs[id] else { throw .missing }
        guard (0...job.latest.sequence).contains(cursor) else { throw .invalid }
        return job.snapshot(after: cursor)
    }

    func subscribe(_ id: String, after cursor: Int) throws(StudioJobError) -> Subscription {
        let current = try snapshot(id, after: cursor)
        guard current.phase.isTerminal || observers.count < 32 else { throw .busy }
        let token = UUID()
        let (updates, sink) = AsyncStream<Int>.makeStream(bufferingPolicy: .bufferingNewest(1))
        if current.sequence > cursor || current.phase.isTerminal { sink.yield(current.sequence) }
        if current.phase.isTerminal {
            sink.finish()
        } else {
            sink.onTermination = { [weak self] reason in
                if case .cancelled = reason { Task { await self?.unsubscribe(token) } }
            }
            observers[token] = sink
        }
        return Subscription(id: token, updates: updates)
    }

    func heartbeat(_ token: UUID) {
        guard let active, let latest = jobs[active.id]?.latest else { return }
        observers[token]?.yield(latest.sequence)
    }

    func unsubscribe(_ token: UUID) {
        observers.removeValue(forKey: token)?.finish()
    }

    private func notify(_ id: String) {
        guard let latest = jobs[id]?.latest else { return }
        for sink in observers.values {
            sink.yield(latest.sequence)
            if latest.phase.isTerminal { sink.finish() }
        }
        if latest.phase.isTerminal { observers.removeAll() }
    }
}

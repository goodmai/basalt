import BasaltCore
import BasaltInference
import Darwin
import Foundation
import Testing
@testable import BasaltServer

@Suite("Simple selection validation and durable compare-and-swap", TrainingScratch())
struct SimpleSelectionTests {
    @Test(arguments: [
        #"{"action":"rollback","version":"empty","version":"other"}"#,
        #"{"action":"preview","kind":"adapter","modelID":"a","id":"../../bad","version":"empty"}"#,
        #"{"action":"preview","kind":"model","modelID":"a","id":"b","version":"empty"}"#,
        #"{"action":"preview","kind":"compose","modelID":"/tmp/path","id":"abc","version":"empty"}"#,
        #"{"action":"rollback","version":"empty","current":"forged"}"#,
        #"{"action":"confirm","version":"empty","token":"invalid"}"#,
        #"{"action":"resolve","version":"empty","token":"extra"}"#,
        #"{"action":"resolve","current":"forged"}"#,
        #"{"action":"cancel","token":"invalid"}"#
    ])
    func invalid(_ body: String) {
        #expect(throws: SimpleSelectionFailure.invalid) {
            _ = try SimpleSelectionRequest(Data(body.utf8))
        }
    }

    private func ticket(_ base: SimpleSelectionState) -> SimpleSelectionBook.Ticket {
        let selection = SimpleSelection(
            kind: .model, modelID: "a", id: "a", revision: String(repeating: "a", count: 64)
        )
        return .init(
            session: "one", base: base, proposed: selection,
            rollback: false, modelEpoch: 1, settingsRevision: 1
        )
    }

    @Test("Preview is session-bound and discarded on registry replacement")
    func isolation() throws {
        let file = SimpleSelectionFile(root: try TrainingScratch.make(), key: "key")
        let base = try file.read()
        var book = SimpleSelectionBook()
        let preview = try book.issue(ticket(base))
        #expect(throws: SimpleSelectionFailure.stale) {
            _ = try book.lookup(preview.token, session: "two", base: base)
        }
        book.replacePreset(nil)
        #expect(throws: SimpleSelectionFailure.stale) {
            _ = try book.lookup(preview.token, session: "one", base: base)
        }
        #expect(try file.read() == base)
    }

    @Test("Competing writes use the observed version and undo restores an empty default once")
    func competingWriters() throws {
        let root = try TrainingScratch.make()
        let first = SimpleSelectionFile(root: root, key: "same")
        let second = SimpleSelectionFile(root: root, key: "same")
        let before = try first.read()
        let stale = ticket(try second.read())
        let after = try first.commit(ticket(before))
        #expect(throws: SimpleSelectionFailure.stale) { _ = try second.commit(stale) }
        #expect(try second.read() == after)
        #expect(try SimpleSelectionFile(root: root, key: "other").read() == before)
        let undo = SimpleSelectionBook.Ticket(
            session: "two", base: after, proposed: nil, rollback: true, modelEpoch: nil, settingsRevision: 1
        )
        let reverted = try second.commit(undo)
        #expect(reverted.version != before.version)
        #expect(reverted.current == nil)
        #expect(!reverted.canRollback)
        #expect(try first.read() == reverted)
    }

    @Test("Malformed or redirected files cannot replace the last known state", arguments: [false, true])
    func storageFailure(_ link: Bool) throws {
        let root = try TrainingScratch.make()
        let file = SimpleSelectionFile(root: root, key: "test")
        let stale = ticket(try file.read())
        let destination = root.appending(path: file.path)
        let outside = root.appending(component: "outside")
        let payload = Data("{}".utf8)
        try FileManager.default.createDirectory(
            at: destination.deletingLastPathComponent(), withIntermediateDirectories: false,
            attributes: [.posixPermissions: 0o700]
        )
        if link {
            try payload.write(to: outside)
            try FileManager.default.createSymbolicLink(at: destination, withDestinationURL: outside)
        } else {
            try payload.write(to: destination)
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: destination.path)
        }
        #expect(throws: SimpleSelectionFailure.storage) { _ = try file.commit(stale) }
        #expect(try Data(contentsOf: destination) == payload)
    }
}

extension SimpleSelectionTests {
    @Test("The oldest confirmation expires and committing discards all sibling previews")
    func boundedTickets() throws {
        let file = SimpleSelectionFile(root: try TrainingScratch.make(), key: "key")
        let current = try file.read()
        let proposed = ticket(current)
        var book = SimpleSelectionBook()
        let first = try book.issue(proposed)
        let next = try book.issue(proposed)
        for _ in 0 ..< 31 { _ = try book.issue(proposed) }
        #expect(throws: SimpleSelectionFailure.stale) {
            _ = try book.lookup(first.token, session: "one", base: current)
        }
        #expect(try book.lookup(next.token, session: "one", base: current) == proposed)
        book.discard(current, session: "another")
        #expect(try book.lookup(next.token, session: "one", base: current) == proposed)
        book.discard(current, session: "one")
        #expect(throws: SimpleSelectionFailure.stale) {
            _ = try book.lookup(next.token, session: "one", base: current)
        }
    }

    @Test("Untrusted directories fail closed at the home and account boundary", arguments: [false, true])
    func storageModes(_ inner: Bool) throws {
        let root = try TrainingScratch.make()
        let file = SimpleSelectionFile(root: root, key: "key")
        let before = try file.read()
        let target = inner ? root.appending(component: "simple") : root
        if inner { try FileManager.default.createDirectory(at: target, withIntermediateDirectories: false) }
        try FileManager.default.setAttributes([.posixPermissions: inner ? 0o755 : 0o772], ofItemAtPath: target.path)
        #expect(throws: SimpleSelectionFailure.storage) { _ = try file.read() }
        #expect(throws: SimpleSelectionFailure.storage) { _ = try file.commit(ticket(before)) }
        #expect(!FileManager.default.fileExists(atPath: root.appending(path: file.path).path))
    }

    @Test("Cancellation, lock contention and invalid lock objects cannot change a choice")
    func busyAndCancelled() throws {
        let root = try TrainingScratch.make()
        let file = SimpleSelectionFile(root: root, key: "key")
        let initial = try file.read()
        let command = ticket(initial)
        let permit = SelectionPermit()
        permit.revoke()
        #expect(throws: SimpleSelectionFailure.stale) { _ = try file.commit(command) { permit.valid } }
        let lock = root.appending(component: ".simple.lock")
        #expect(!FileManager.default.fileExists(atPath: lock.path))
        let fd = Darwin.open(lock.path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0o600)
        try #require(fd >= 0)
        defer { _ = Darwin.close(fd) }
        try #require(flock(fd, LOCK_EX | LOCK_NB) == 0)
        #expect(throws: SimpleSelectionFailure.stale) { _ = try file.commit(command) }
        try #require(flock(fd, LOCK_UN) == 0)
        try FileManager.default.removeItem(at: lock)
        try FileManager.default.createDirectory(at: lock, withIntermediateDirectories: false)
        #expect(throws: SimpleSelectionFailure.storage) { _ = try file.commit(command) }
        #expect(try file.read() == initial)
    }

    @Test("A pre-cancelled selection does not execute its I/O callback")
    func cancelledIO() async {
        let worker = SimpleSelectionIO()
        let result = await Task {
            withUnsafeCurrentTask { $0?.cancel() }
            do throws(SimpleSelectionFailure) {
                _ = try await worker.perform { _ in
                    Issue.record("A cancelled operation reached disk")
                    return false
                }
                return false
            } catch {
                return error == SimpleSelectionFailure.stale
            }
        }.value
        #expect(result)
    }

    @Test("Adapter blob links participate in both registration and recheck")
    func linkedWeights() throws {
        let root = try TrainingScratch.make()
        let repo = root.appending(component: "models--org--adapter")
        let checkpoint = repo.appending(path: "snapshots/123")
        let blobs = repo.appending(component: "blobs")
        try FileManager.default.createDirectory(at: checkpoint, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: false)
        let file = blobs.appending(component: "payload")
        let link = checkpoint.appending(component: "adapters.safetensors")
        try Data([1]).write(to: file)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: file)
        try Data("{}".utf8).write(to: checkpoint.appending(component: "adapter_config.json"))
        let before = AdapterContentDigest.directorySHA256(at: checkpoint)
        let canonical = try #require(HubPathContainment.canonicalPath(checkpoint.path))
        let physical = URL(fileURLWithPath: canonical, isDirectory: true)
        #expect(AdapterContentDigest.verifiedSHA256(at: physical) { true } == before)
        #expect(AdapterContentDigest.verifiedSHA256(at: checkpoint) { true } == before)
        #expect(AdapterContentDigest.verifiedSHA256(at: checkpoint) { false } == nil)
        try Data([2]).write(to: file, options: .atomic)
        let after = try #require(AdapterContentDigest.verifiedSHA256(at: checkpoint) { true })
        #expect(after != before)
        try FileManager.default.removeItem(at: link)
        let other = root.appending(component: "outside")
        try Data([3]).write(to: other)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: other)
        #expect(AdapterContentDigest.verifiedSHA256(at: checkpoint) { true } == nil)
    }
}

extension SimpleSelectionTests {
    @Test("An otherwise eligible Compose graph cannot silently activate a CLI adapter")
    func graphAdapters() {
        var spec = ComposeSpec(name: "desk", models: ["chat": .init(source: .local("org/base"))], answer: "chat")
        let revision = BasaltProvenance.sha256Hex("fixture")
        let route = AnswerRoute(model: "chat", adapter: "cli")
        #expect(!SimpleComposePreset(spec: spec, revision: revision).usesAdapter)
        spec.routes = [route]
        #expect(SimpleComposePreset(spec: spec, revision: revision).usesAdapter)
        spec.routes = []
        var step = GraphStepSpec(id: "answer", type: .model)
        step.model = "chat"
        step.adapter = "cli"
        spec.graphs[ComposeSpec.defaultPipeline] = ComposeGraphSpec(steps: [step], output: step.id)
        #expect(SimpleComposePreset(spec: spec, revision: revision).usesAdapter)
        step.adapter = nil
        step.routes = [route]
        spec.graphs[ComposeSpec.defaultPipeline] = ComposeGraphSpec(steps: [step], output: step.id)
        #expect(SimpleComposePreset(spec: spec, revision: revision).usesAdapter)
        step.routes = []
        spec.graphs[ComposeSpec.defaultPipeline] = ComposeGraphSpec(steps: [step], output: step.id)
        #expect(!SimpleComposePreset(spec: spec, revision: revision).usesAdapter)
    }
}

extension SimpleSelectionTests {
    @Test("Cancelling a queued operation resumes even if the worker has not started", .timeLimit(.minutes(1)))
    func queuedCancellation() async throws {
        let (queued, signal) = AsyncStream<BlockOperation>.makeStream()
        let worker = SimpleSelectionIO { item in
            signal.yield(item)
            signal.finish()
        }
        let job = Task {
            do throws(SimpleSelectionFailure) {
                _ = try await worker.perform { _ in
                    Issue.record("A cancelled operation started a scan")
                    return false
                }
                return false
            } catch {
                return error == .stale
            }
        }
        var events = queued.makeAsyncIterator()
        let operation = try #require(await events.next())
        job.cancel()
        #expect(await job.value)
        #expect(operation.isCancelled)
    }
}

import BasaltCore
import Foundation
import Testing
@testable import BasaltAppCore

struct LocalStudioFixture: Sendable {
    let scope: LocalStudioScope
    let inspection: StudioInspection
    let start: StudioStart
    let id: UUID
    let jobID = "CAFEAACE-0000-4000-8000-000000000003"
    let artifact = "DECACAFE-0000-4000-8000-000000000004"

    init() throws {
        let endpoint = EngineEndpoint.loopback(port: 4000, token: "fixture")
        scope = try #require(LocalStudioClient(endpoint: endpoint, epoch: 1)).scope
        id = try #require(UUID(uuidString: "BEEFCAFE-0000-4000-8000-000000000002"))
        let recipe = try #require(LocalStudioDraft().recipe(modelID: "org/model"))
        inspection = StudioInspection(
            recipe: recipe, sessionID: "ABCDEFAB-0000-4000-8000-000000000001",
            fingerprint: "fixture", tokenizerRevision: "sha256:" + String(repeating: "a1", count: 32),
            counts: StudioCorpusCounts(accepted: 8, malformed: 1, duplicates: 2, filtered: 3, trainCount: 7, validationCount: 1),
            histogram: [2, 6, 0, 0]
        )
        start = StudioStart(
            recipe: recipe, fingerprint: inspection.fingerprint, requestID: id.uuidString, sessionID: inspection.sessionID
        )
    }

    func job(
        _ sequence: Int, _ phase: StudioJobPhase, owner: StudioStart? = nil,
        jobID: String? = nil, history: [StudioJobEvent]? = nil
    ) -> StudioJobSnapshot {
        let event = StudioJobEvent(
            sequence: sequence, step: min(2, sequence - 1), loss: sequence == 1 ? nil : 0.125,
            elapsedSeconds: Double(sequence), phase: phase
        )
        return StudioJobSnapshot(
            jobID: jobID ?? self.jobID, start: owner ?? start, latest: event,
            artifactID: phase == .succeeded ? artifact : nil,
            failure: phase == .failed ? .training : nil, events: history ?? [event]
        )
    }

    func prepared(scope: LocalStudioScope? = nil) -> LocalStudioState {
        var state = LocalStudioState(mode: .advanced)
        state.dispatch(.bind(scope ?? self.scope))
        state.dispatch(.intent(.inspect))
        state.reply(.inspected(inspection))
        state.dispatch(.intent(.validate))
        state.reply(.validated(inspection.recipe.corpus))
        return state
    }

    func running(scope: LocalStudioScope? = nil) -> LocalStudioState {
        var state = prepared(scope: scope)
        state.dispatch(.intent(.start(generation: state.generation, id: id)))
        state.reply(.snapshot(job(1, .queued)))
        return state
    }
}

extension LocalStudioState {
    @discardableResult
    mutating func dispatch(_ action: LocalStudioAction) -> [LocalStudioEffect] {
        Self.reduce(&self, action)
    }

    @discardableResult
    mutating func reply(_ value: LocalStudioReply) -> [LocalStudioEffect] {
        dispatch(.response(generation, value))
    }
}

@Suite("Native Studio uses the reviewed recipe and the current account only")
struct LocalStudioTests {
    @Test("Local inputs are basenames and every weight is positive")
    func inputs() throws {
        var draft = LocalStudioDraft()
        for bad in ["../a.jsonl", "a\\b.jsonl", "/etc/x.jsonl", ".jsonl", "a\u{0}b.jsonl", "x.pdf"] {
            draft.filename = bad
            #expect(draft.recipe(modelID: "local") == nil)
        }
        draft.filename = "train.v1.jsonl"
        draft.includeLean = true
        draft.leanPercent = 25
        let recipe = try #require(draft.recipe(modelID: "local"))
        #expect(recipe.corpus.entries.map(\.weight) == [0.75, 0.25])
        #expect(recipe.corpus.entries.map(\.kind) == [.localJSONL, .leanMathRepo])
        var mix = recipe.corpus
        mix.deduplicate = false
        #expect(LocalStudioDraft.valid(mix) == false)
        for value in [Double.nan, .infinity, -1, 0] {
            mix = recipe.corpus
            mix.entries[0].weight = value
            #expect(LocalStudioDraft.valid(mix) == false)
        }
        draft.leanFilename = draft.filename
        #expect(draft.recipe(modelID: "local") == nil)
        draft.includeLean = false
        draft.steps = 10_001
        #expect(draft.recipe(modelID: "local") == nil)
    }

    @Test("Neither preflight nor validation starts training, and edits invalidate both confirmations")
    func admission() throws {
        let fixture = try LocalStudioFixture()
        var state = LocalStudioState(mode: .simple)
        state.dispatch(.bind(fixture.scope))
        state.dispatch(.intent(.inspect))
        #expect(state.stage == .editing)
        state.dispatch(.mode(.advanced))
        state.dispatch(.intent(.inspect))
        let generation = state.generation
        state.dispatch(.model("/private/models/weights"))
        state.reply(.inspected(fixture.inspection))
        #expect(state.stage == .review(fixture.inspection))
        state.dispatch(.intent(.start(generation: generation, id: fixture.id)))
        #expect(state.stage == .review(fixture.inspection))
        state.dispatch(.intent(.validate))
        var wrong = fixture.inspection.recipe.corpus
        wrong.entries[0].locator = "other.jsonl"
        state.reply(.validated(wrong))
        #expect(state.stage == .editing && state.problem == .malformed)
        state = fixture.prepared()
        let old = state.generation
        var edited = state.draft
        edited.steps += 1
        state.dispatch(.edit(edited))
        state.dispatch(.response(old, .inspected(fixture.inspection)))
        state.dispatch(.intent(.start(generation: old, id: fixture.id)))
        #expect(state.stage == .editing)
    }

    @Test("Double submit is ignored and a lost acknowledgement can retry only the same UUID and fingerprint")
    func retry() throws {
        let fixture = try LocalStudioFixture()
        var state = fixture.prepared()
        let original = state.dispatch(.intent(.start(generation: state.generation, id: fixture.id)))
        #expect(original.count == 1 && state.stage == .submitting(fixture.start))
        let duplicate = state.dispatch(.intent(.start(generation: state.generation, id: UUID())))
        #expect(duplicate.isEmpty)
        state.reply(.failure(.unavailable))
        #expect(state.stage == .uncertain(fixture.start))
        state.dispatch(.mode(.pro))
        let retry = state.dispatch(.intent(.retry(generation: state.generation)))
        guard case .perform(_, _, .start(let request)) = try #require(retry.first) else {
            Issue.record("A retry must send the original request")
            return
        }
        #expect(request == fixture.start)
        state.reply(.snapshot(fixture.job(1, .queued, jobID: "../bad")))
        #expect(state.stage == .uncertain(fixture.start))
    }

    @Test("A stop request keeps the real job until the server confirms the terminal outcome",
          arguments: [StudioJobPhase.cancelled, .failed, .succeeded])
    func stop(phase: StudioJobPhase) throws {
        let fixture = try LocalStudioFixture()
        var state = fixture.running()
        let old = state.generation
        state.dispatch(.mode(.simple))
        state.dispatch(.intent(.stop(generation: old)))
        #expect(state.stage == .tracking(fixture.job(1, .queued), resumed: false))
        state.dispatch(.mode(.pro))
        state.dispatch(.intent(.stop(generation: old)))
        state.dispatch(.response(old, .snapshot(fixture.job(3, .succeeded))))
        #expect(state.stage == .stopping(fixture.job(1, .queued)))
        if phase != .succeeded {
            state.reply(.snapshot(fixture.job(2, .cancelling)))
            #expect(state.stage.canStop == false)
        }
        let terminal = fixture.job(3, phase)
        state.reply(.snapshot(terminal))
        state.reply(.snapshot(fixture.job(4, .succeeded)))
        #expect(state.stage == .finished(terminal))
        state.dispatch(.reset)
        #expect(state.stage == .editing)
    }

    @Test("Foreign and late snapshots cannot replace the selected job after a credential change")
    func isolation() throws {
        let fixture = try LocalStudioFixture()
        var state = fixture.running()
        let generation = state.generation
        let expected = fixture.job(2, .running)
        state.reply(.snapshot(expected))
        let start = fixture.start
        let foreign = StudioStart(
            recipe: start.recipe, fingerprint: start.fingerprint, requestID: start.requestID, sessionID: fixture.jobID
        )
        let other = StudioStart(
            recipe: start.recipe, fingerprint: start.fingerprint, requestID: fixture.jobID, sessionID: start.sessionID
        )
        for bad in [
            fixture.job(3, .succeeded, owner: foreign), fixture.job(3, .succeeded, owner: other),
            fixture.job(3, .succeeded, jobID: fixture.inspection.sessionID), fixture.job(1, .queued)
        ] {
            var copy = state
            copy.reply(.snapshot(bad))
            #expect(copy.stage == .offline(expected) && copy.problem == .malformed)
        }
        let endpoint = EngineEndpoint.loopback(port: 4000, token: "another")
        let updated = try #require(LocalStudioClient(endpoint: endpoint, epoch: 1))
        let effects = state.dispatch(.bind(updated.scope))
        #expect(effects.count == 1)
        state.dispatch(.response(generation, .snapshot(fixture.job(4, .succeeded))))
        #expect(state.stage == .editing && state.scope == updated.scope)
    }

    @Test("A failed stop can be reconciled, and repeated empty streams cannot spin")
    func offline() throws {
        let fixture = try LocalStudioFixture()
        var state = fixture.running()
        state.dispatch(.intent(.stop(generation: state.generation)))
        state.reply(.failure(.unavailable))
        let job = fixture.job(1, .queued)
        #expect(state.stage == .offline(job))
        state.dispatch(.intent(.reconnect))
        #expect(state.stage == .recovering(job))
        state.reply(.snapshot(fixture.job(1, .queued, history: [])))
        state.reply(.failure(.unavailable))
        #expect(state.stage == .offline(job))
        state.dispatch(.intent(.reconnect))
        state.reply(.snapshot(fixture.job(200, .succeeded)))
        #expect(state.stage == .finished(fixture.job(200, .succeeded)))
    }

    @Test("An overloaded read or cancellation preserves reconnect and cancel for the same job")
    func retryAvailableWhenThrottled() throws {
        let fixture = try LocalStudioFixture()
        var state = fixture.running()
        let job = fixture.job(1, .queued)
        state.reply(.failure(.exhausted))
        #expect(state.stage == .offline(job) && state.problem == .unavailable)
        state.dispatch(.intent(.reconnect))
        #expect(state.stage == .recovering(job))
        state.reply(.failure(.exhausted))
        #expect(state.stage == .offline(job))
        state.dispatch(.intent(.stop(generation: state.generation)))
        #expect(state.stage == .stopping(job))
        state.reply(.failure(.exhausted))
        #expect(state.stage == .offline(job))
    }
}

import BasaltCore
import Foundation
import Testing
@testable import BasaltAppCore

@Suite("Native Studio checks every snapshot before advancing the cursor")
struct LocalStudioJobTests {
    private func event(
        _ sequence: Int, step: Int = 1, elapsed: Double = 2,
        phase: StudioJobPhase = .running, loss: Double? = 0.125
    ) -> StudioJobEvent {
        StudioJobEvent(sequence: sequence, step: step, loss: loss, elapsedSeconds: elapsed, phase: phase)
    }

    private func snapshot(
        _ fixture: LocalStudioFixture, _ latest: StudioJobEvent, events: [StudioJobEvent]? = nil,
        artifact: String? = nil, failure: StudioFailureCode? = nil
    ) -> StudioJobSnapshot {
        StudioJobSnapshot(
            jobID: fixture.jobID, start: fixture.start, latest: latest, artifactID: artifact, failure: failure,
            events: events ?? [latest]
        )
    }

    @Test("Start, status, cancellation and event requests require canonical uppercase UUIDs")
    func canonical() throws {
        let fixture = try LocalStudioFixture()
        let endpoint = EngineEndpoint.loopback(port: 4000, token: "fixture")
        let client = try #require(LocalStudioClient(endpoint: endpoint, epoch: 1))
        let start = fixture.start
        for (request, session) in [
            (start.requestID.lowercased(), start.sessionID), (start.requestID, start.sessionID.lowercased()),
            (start.requestID + " ", start.sessionID), ("not-an-id", start.sessionID)
        ] {
            let other = StudioStart(
                recipe: start.recipe, fingerprint: start.fingerprint, requestID: request, sessionID: session
            )
            #expect(throws: LocalStudioProblem.invalid) { _ = try client.request(for: .start(other)) }
            #expect(!fixture.job(1, .queued, owner: other).matches(other))
        }
        let wrong = fixture.job(1, .queued, jobID: fixture.jobID.lowercased())
        #expect(!wrong.matches(start))
        let requests: [LocalStudioCommand] = [.status(wrong), .stop(wrong), .events(wrong)]
        for request in requests {
            #expect(throws: LocalStudioProblem.invalid) { _ = try client.request(for: request) }
        }
        #expect(fixture.job(1, .queued).matches(start))
        _ = try client.request(for: .start(start))
    }

    @Test("Bad metrics, invalid phases and untrusted artifact IDs do not reach the progress panel")
    func sound() throws {
        let fixture = try LocalStudioFixture()
        for bad in [
            event(-1), event(0), event(1), event(2, step: -1), event(2, step: 3), event(2, elapsed: -1),
            event(2, elapsed: .nan), event(2, elapsed: .infinity), event(2, phase: .queued),
            event(2, loss: .nan), event(2, loss: -.infinity)
        ] {
            #expect(!snapshot(fixture, bad).sound)
        }
        let done = event(4, step: 2, phase: .succeeded)
        let failed = event(4, phase: .failed)
        let cancelled = event(4, phase: .cancelled)
        #expect(snapshot(fixture, done, artifact: fixture.artifact).sound)
        let noLoss = event(4, step: 2, phase: .succeeded, loss: nil)
        #expect(snapshot(fixture, noLoss, artifact: "adapter-Я").sound)
        #expect(snapshot(fixture, noLoss, artifact: "adapter-id").sound)
        #expect(snapshot(fixture, failed, failure: .storage).sound)
        #expect(snapshot(fixture, cancelled, failure: .cancelled).sound)
        #expect(!snapshot(fixture, done).sound)
        #expect(!snapshot(fixture, done, artifact: "../hidden").sound)
        let embedded = "пример-hf_" + String(repeating: "x", count: 32)
        #expect(!snapshot(fixture, done, artifact: embedded).sound)
        #expect(!snapshot(fixture, done, artifact: fixture.artifact.lowercased()).sound)
        #expect(!snapshot(fixture, done, artifact: fixture.artifact, failure: .storage).sound)
        #expect(!snapshot(fixture, event(3, phase: .succeeded), artifact: fixture.artifact).sound)
        #expect(!snapshot(fixture, failed).sound)
        #expect(!snapshot(fixture, cancelled, failure: .training).sound)
        #expect(!snapshot(fixture, event(2), artifact: fixture.artifact).sound)
        #expect(!snapshot(fixture, event(2), failure: .storage).sound)
    }

    @Test("Equal steps are allowed, and a snapshot may bridge a rolled-off event window")
    func cursor() throws {
        let fixture = try LocalStudioFixture()
        let queued = fixture.job(1, .queued)
        let running = snapshot(fixture, event(2))
        #expect(snapshot(fixture, event(2, step: 0)).follows(queued))
        #expect(snapshot(fixture, event(3)).follows(running))
        #expect(snapshot(fixture, event(2), events: []).follows(running))
        #expect(!running.follows(running))
        #expect(!snapshot(fixture, event(2, elapsed: 3), events: []).follows(running))
        #expect(!snapshot(fixture, event(3, step: 0)).follows(running))
        #expect(!snapshot(fixture, event(3, elapsed: 1)).follows(running))
        #expect(!snapshot(fixture, event(4)).follows(snapshot(fixture, event(3, phase: .cancelling))))
        #expect(!snapshot(fixture, event(5)).follows(fixture.job(3, .succeeded)))
        let long = (72...200).map { event($0) }
        #expect(!snapshot(fixture, event(200), events: long).sound)
        #expect(snapshot(fixture, event(200), events: Array(long.suffix(128))).follows(running))
    }

    @Test("A cancel response can include prior events, but cursor-based reads cannot replay them")
    func history() throws {
        let fixture = try LocalStudioFixture()
        let prior = snapshot(fixture, event(2))
        let last = event(4, phase: .cancelling)
        let full = snapshot(fixture, last, events: [event(2), event(3), last])
        #expect(full.follows(prior, fullHistory: true))
        #expect(!full.follows(prior))
        for bad in [
            [event(3), event(2), last], [event(2), event(2), last], [event(2), event(3)],
            [event(3, loss: .nan), last], [event(2, step: 2), last], [event(3, phase: .cancelled), last]
        ] {
            #expect(!snapshot(fixture, last, events: bad).sound)
        }
    }
}

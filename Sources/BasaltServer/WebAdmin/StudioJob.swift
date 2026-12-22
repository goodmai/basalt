import BasaltCore
import Foundation

enum StudioJobError: Error, Equatable {
    case invalid
    case unavailable
    case busy
    case stale
    case missing
    case exhausted

    static func admission(_ error: BasaltError) -> Self {
        if case .serverBusy = error { return .busy }
        if case .invalidRequestStructure(let details) = error {
            return details == StudioAdmission.staleInspection ? .stale : .invalid
        }
        return .unavailable
    }

    static func training(_ error: BasaltError) -> StudioFailureCode {
        if case .invalidRequestStructure(let details) = error {
            return details == StudioAdmission.staleInspection ? .stale : .invalidInput
        }
        if case .serverBusy = error { return .busy }
        if case .modelNotLoaded = error { return .unavailable }
        if case .modelSwitching = error { return .unavailable }
        if case .inferenceHardwareFailure = error { return .unavailable }
        if case .inferenceError("Cancelled") = error { return .cancelled }
        return .training
    }
}

struct StudioJob: Sendable {
    enum Decision: Equatable {
        case open
        case stopping(StudioFailureCode)
        case publishing
    }

    let id: String
    let start: StudioStart
    let signature: String
    private let created = ContinuousClock.now
    private(set) var decision = Decision.open
    private(set) var latest: StudioJobEvent
    private(set) var history: [StudioJobEvent]
    private var artifact: String?
    private var failure: StudioFailureCode?

    init(id: String, start: StudioStart, signature: String) {
        self.id = id
        self.start = start
        self.signature = signature
        let first = StudioJobEvent(sequence: 1, step: 0, loss: nil, elapsedSeconds: 0, phase: .queued)
        latest = first
        history = [first]
    }

    static func canonicalUUID(_ raw: String) throws(StudioJobError) -> UUID {
        guard raw.utf8.count == 36, let value = UUID(uuidString: raw), raw == value.uuidString else {
            throw .invalid
        }
        return value
    }

    func snapshot(after cursor: Int = 0) -> StudioJobSnapshot {
        StudioJobSnapshot(
            jobID: id, start: start, latest: latest, artifactID: artifact, failure: failure,
            events: history.filter { $0.sequence > cursor }
        )
    }

    mutating func begin() -> Bool {
        guard latest.phase == .queued else { return false }
        append(.running)
        return true
    }

    mutating func progress(step: Int, loss: Double) {
        guard latest.phase == .running, decision == .open else { return }
        guard loss.isFinite, step >= latest.step, step <= start.recipe.hyperparameters.steps else {
            stop(.training)
            return
        }
        append(.running, step: step, loss: loss)
    }

    mutating func stop(_ reason: StudioFailureCode) {
        guard decision == .open, !latest.phase.isTerminal else { return }
        decision = .stopping(reason)
        append(.cancelling)
    }

    mutating func claimPublication() -> Bool {
        guard decision == .open, latest.phase == .running,
              latest.step == start.recipe.hyperparameters.steps, latest.loss != nil else { return false }
        decision = .publishing
        return true
    }

    mutating func finish(artifactID: String?, error: StudioFailureCode?) {
        guard !latest.phase.isTerminal else { return }
        if decision == .publishing, let artifactID {
            artifact = artifactID
            append(.succeeded)
            return
        }
        if case .stopping(let reason) = decision {
            failure = reason
        } else {
            failure = error ?? .training
        }
        append(failure == .cancelled ? .cancelled : .failed)
    }

    private mutating func append(_ phase: StudioJobPhase, step: Int? = nil, loss: Double? = nil) {
        latest = StudioJobEvent(
            sequence: latest.sequence + 1, step: step ?? latest.step, loss: loss ?? latest.loss,
            elapsedSeconds: (ContinuousClock.now - created) / .seconds(1), phase: phase
        )
        if history.count == 128 { history.removeFirst() }
        history.append(latest)
    }
}

import BasaltCore
import Foundation

package typealias LocalStudioStore = Store<LocalStudioState, LocalStudioAction, LocalStudioEffect>

package enum LocalStudioStage: Equatable, Sendable {
    case editing
    case exhausted
    case inspecting(StudioTrainingRecipe)
    case review(StudioInspection)
    case validating(StudioInspection)
    case ready(StudioInspection)
    case submitting(StudioStart)
    case uncertain(StudioStart)
    case tracking(StudioJobSnapshot, resumed: Bool)
    case recovering(StudioJobSnapshot)
    case offline(StudioJobSnapshot)
    case stopping(StudioJobSnapshot)
    case finished(StudioJobSnapshot)

    package var inspection: StudioInspection? {
        switch self {
        case .review(let value), .validating(let value), .ready(let value): value
        case .editing, .exhausted, .inspecting, .submitting, .uncertain, .tracking, .recovering, .offline, .stopping, .finished: nil
        }
    }

    package var snapshot: StudioJobSnapshot? {
        switch self {
        case .tracking(let job, _), .recovering(let job), .offline(let job), .stopping(let job), .finished(let job): job
        case .editing, .exhausted, .inspecting, .review, .validating, .ready, .submitting, .uncertain: nil
        }
    }

    package var canEdit: Bool {
        switch self {
        case .editing, .inspecting, .review, .validating, .ready: true
        case .exhausted, .submitting, .uncertain, .tracking, .recovering, .offline, .stopping, .finished: false
        }
    }

    package var canStop: Bool {
        switch self {
        case .tracking(let job, _), .recovering(let job), .offline(let job): job.phase != .cancelling
        case .editing, .exhausted, .inspecting, .review, .validating, .ready, .submitting, .uncertain, .stopping, .finished: false
        }
    }
}

package enum LocalStudioProblem: String, Error, Sendable {
    case access, unavailable, invalid, conflict, exhausted, missing, malformed
}

package enum LocalStudioAction: Sendable {
    case bind(LocalStudioScope?)
    case mode(UIExperienceMode)
    case model(String)
    case edit(LocalStudioDraft)
    case intent(LocalStudioIntent)
    case reset
    case response(UInt64, LocalStudioReply)
}

package enum LocalStudioIntent: Sendable {
    case inspect
    case validate
    case start(generation: UInt64, id: UUID)
    case retry(generation: UInt64)
    case stop(generation: UInt64)
    case reconnect
}

package enum LocalStudioReply: Sendable {
    case inspected(StudioInspection)
    case validated(CorpusSourceMix)
    case snapshot(StudioJobSnapshot)
    case failure(LocalStudioProblem)
    case expired
}

package enum LocalStudioCommand: Sendable {
    case inspect(StudioTrainingRecipe)
    case validate(CorpusSourceMix)
    case start(StudioStart)
    case events(StudioJobSnapshot)
    case status(StudioJobSnapshot)
    case stop(StudioJobSnapshot)
}

package enum LocalStudioEffect: Sendable {
    case cancel
    case perform(LocalStudioScope, UInt64, LocalStudioCommand)
}

package struct LocalStudioState: Sendable {
    package private(set) var mode: UIExperienceMode
    package private(set) var scope: LocalStudioScope?
    package private(set) var generation: UInt64 = 0
    package private(set) var modelID = "local"
    package private(set) var draft = LocalStudioDraft()
    package private(set) var stage = LocalStudioStage.editing
    package private(set) var problem: LocalStudioProblem?

    package init(mode: UIExperienceMode) {
        self.mode = mode
    }

    package static func reduce(_ state: inout Self, _ action: LocalStudioAction) -> [LocalStudioEffect] {
        switch action {
        case .bind(let next):
            return state.bind(next)
        case .mode(let next):
            state.mode = next
            return !next.policy.allows(.studio) && state.stage.canEdit ? state.clear() : []
        case .model(let id):
            return state.chooseModel(id)
        case .response(let generation, let reply):
            guard state.generation == generation else { return [] }
            return state.receive(reply)
        case .edit(let draft):
            guard draft != state.draft, state.mode.policy.allows(.studio), state.stage.canEdit else { return [] }
            state.draft = draft
            return state.clear()
        case .reset:
            guard case .finished = state.stage else { return [] }
            return state.clear()
        case .intent(let intent):
            guard state.mode.policy.allows(.studio), state.scope != nil else { return [] }
            return state.action(intent)
        }
    }

    private mutating func bind(_ next: LocalStudioScope?) -> [LocalStudioEffect] {
        guard scope != next else { return [] }
        scope = next
        modelID = "local"
        draft = LocalStudioDraft()
        return clear()
    }

    private mutating func chooseModel(_ id: String) -> [LocalStudioEffect] {
        let model = StudioAdmission.validModel(id) && LibraryReducer.isRepoID(id) ? id : "local"
        guard model != modelID else { return [] }
        modelID = model
        return stage.canEdit ? clear() : []
    }

    private mutating func clear() -> [LocalStudioEffect] {
        generation &+= 1
        stage = .editing
        problem = nil
        return [.cancel]
    }

    private mutating func perform(_ command: LocalStudioCommand, entering next: LocalStudioStage) -> [LocalStudioEffect] {
        guard let scope else { return [] }
        generation &+= 1
        stage = next
        problem = nil
        return [.perform(scope, generation, command)]
    }

    private mutating func start(_ token: UInt64, _ id: UUID) -> [LocalStudioEffect] {
        guard token == generation, case .ready(let value) = stage, value.hasTrainingSplit else { return [] }
        let start = StudioStart(
            recipe: value.recipe, fingerprint: value.fingerprint, requestID: id.uuidString, sessionID: value.sessionID
        )
        return perform(.start(start), entering: .submitting(start))
    }

    private mutating func action(_ action: LocalStudioIntent) -> [LocalStudioEffect] {
        switch action {
        case .inspect:
            guard stage.canEdit, let recipe = draft.recipe(modelID: modelID) else { return [] }
            return perform(.inspect(recipe), entering: .inspecting(recipe))
        case .validate:
            guard case .review(let value) = stage else { return [] }
            return perform(.validate(value.recipe.corpus), entering: .validating(value))
        case .start(let token, let id):
            return start(token, id)
        case .retry(let token):
            guard token == generation, case .uncertain(let start) = stage else { return [] }
            return perform(.start(start), entering: .submitting(start))
        case .stop(let token):
            guard token == generation, stage.canStop, let job = stage.snapshot else { return [] }
            return perform(.stop(job), entering: .stopping(job))
        case .reconnect:
            guard case .offline(let job) = stage else { return [] }
            return perform(.status(job), entering: .recovering(job))
        }
    }
}

extension LocalStudioState {
    private mutating func receive(_ reply: LocalStudioReply) -> [LocalStudioEffect] {
        switch reply {
        case .expired:
            return bind(nil)
        case .failure(let issue):
            return fail(issue)
        case .inspected(let value):
            guard case .inspecting(let requested) = stage else { return [] }
            guard value.matches(requested) else { return fail(.malformed) }
            stage = .review(value)
        case .validated(let mix):
            guard case .validating(let value) = stage else { return [] }
            guard LocalStudioDraft.matches(mix, value.recipe.corpus) else { return fail(.malformed) }
            stage = .ready(value)
        case .snapshot(let job):
            return apply(job)
        }
        return []
    }

    private mutating func apply(_ job: StudioJobSnapshot) -> [LocalStudioEffect] {
        let resumed: Bool
        switch stage {
        case .submitting(let start):
            guard job.matches(start) else { return fail(.malformed) }
            resumed = false
        case .tracking(let previous, _):
            guard job.follows(previous), job.sequence > previous.sequence else { return fail(.malformed) }
            if !job.phase.isTerminal {
                stage = .tracking(job, resumed: false)
                return []
            }
            resumed = false
        case .recovering(let previous):
            guard job.follows(previous) else { return fail(.malformed) }
            if job.sequence == previous.sequence {
                return perform(.events(previous), entering: .tracking(previous, resumed: true))
            }
            resumed = false
        case .stopping(let previous):
            guard job.follows(previous, fullHistory: true) else { return fail(.malformed) }
            resumed = job.sequence == previous.sequence
        case .editing, .exhausted, .inspecting, .review, .validating, .ready, .uncertain, .offline, .finished: return []
        }
        if job.phase.isTerminal {
            stage = .finished(job)
            generation &+= 1
            return [.cancel]
        }
        return perform(.events(job), entering: .tracking(job, resumed: resumed))
    }

    private mutating func fail(_ issue: LocalStudioProblem) -> [LocalStudioEffect] {
        switch stage {
        case .tracking(let job, false) where issue == .unavailable:
            return perform(.status(job), entering: .recovering(job))
        case .tracking(let job, _), .recovering(let job), .stopping(let job):
            stage = issue == .missing ? .editing : .offline(job)
        case .submitting(let start):
            switch issue {
            case .unavailable, .malformed: stage = .uncertain(start)
            case .exhausted: stage = .exhausted
            case .access, .invalid, .conflict, .missing: stage = .editing
            }
        case .inspecting, .validating:
            stage = .editing
        case .editing, .exhausted, .review, .ready, .uncertain, .offline, .finished: return []
        }
        generation &+= 1
        problem = issue == .exhausted && stage != .exhausted ? .unavailable : issue
        return [.cancel]
    }
}

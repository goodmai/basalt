import BasaltCore
import Foundation

public struct LabsQuestState: Sendable, Equatable {
    public var mode: UIExperienceMode
    public var engine: LabsQuestEngineCore
    public var selectedQuestID: String
    public var hypothesisDraft: String
    public var takeawayDraft: String
    public var problemKey: String?
    public var graduatedPayload: LabsGraduationPayload?

    public init(
        mode: UIExperienceMode = .labs,
        engine: LabsQuestEngineCore = LabsQuestEngineCore(),
        selectedQuestID: String = LabsQuestCatalog.defaultQuestID
    ) {
        self.mode = mode
        self.engine = engine
        self.selectedQuestID = selectedQuestID
        self.hypothesisDraft = ""
        self.takeawayDraft = ""
        self.problemKey = nil
        self.graduatedPayload = nil
    }

    public var isLabsEnabled: Bool {
        mode.policy.allows(.labsPreview)
    }

    public var activeQuests: [LabsQuestSpec] {
        LabsQuestCatalog.quests(in: engine.activeCampaign)
    }

    public var selectedQuest: LabsQuestSpec? {
        LabsQuestCatalog.quest(id: selectedQuestID)
    }

    public var selectedProgress: LabsQuestProgress {
        engine.progress(for: selectedQuestID)
    }

    public var graduationReady: Bool {
        engine.graduationPayload(for: .grandmastersForge) != nil
    }
}

public enum LabsQuestAction: Sendable, Equatable {
    case setMode(UIExperienceMode)
    case selectCampaign(LabsCampaignID)
    case selectQuest(String)
    case updateHypothesisDraft(String)
    case lockHypothesis
    case completeRun(summary: String)
    case updateTakeawayDraft(String)
    case recordTakeaway
    case createSnapshot(id: String, label: String)
    case rollback(snapshotID: String)
    case requestGraduation
    case graduationSucceeded(LabsGraduationPayload)
    case graduationFailed(errorKey: String)
    case clearProblem
}

public enum LabsQuestEffect: Sendable, Equatable {
    case graduateToSimple(LabsGraduationPayload)
    case persistSnapshot(LabsSandboxSnapshot)
    case notifyModeSwitch(UIExperienceMode)
}

public struct LabsQuestClient: Sendable {
    public var graduate: @Sendable (LabsGraduationPayload) async throws -> Void
    public var persistSnapshot: @Sendable (LabsSandboxSnapshot) async throws -> Void

    public init(
        graduate: @escaping @Sendable (LabsGraduationPayload) async throws -> Void,
        persistSnapshot: @escaping @Sendable (LabsSandboxSnapshot) async throws -> Void
    ) {
        self.graduate = graduate
        self.persistSnapshot = persistSnapshot
    }
}

public enum LabsQuestReducer {
    public static func reduce(_ state: inout LabsQuestState, _ action: LabsQuestAction) -> [LabsQuestEffect] {
        switch action {
        case .setMode(let mode):
            state.mode = mode
            if state.isLabsEnabled { state.graduatedPayload = nil }
            state.problemKey = nil
            return []
        case .clearProblem:
            state.problemKey = nil
            return []
        case .graduationSucceeded(let payload):
            guard state.isLabsEnabled, state.engine.graduationPayload() == payload else { return [] }
            state.graduatedPayload = payload
            state.problemKey = nil
            state.mode = .simple
            return [.notifyModeSwitch(.simple)]
        case .graduationFailed(let errorKey):
            state.problemKey = errorKey
            return []
        default:
            break
        }
        guard state.isLabsEnabled else {
            state.problemKey = "labs.error.modeLocked"
            return []
        }
        return reduceLabsAction(&state, action)
    }

    public static func handler(
        client: LabsQuestClient
    ) -> @Sendable (LabsQuestEffect) -> EffectRun<LabsQuestAction> {
        { effect in
            switch effect {
            case .graduateToSimple(let payload):
                .run(id: "labs-graduate") { send in
                    do {
                        try await client.graduate(payload)
                        if !Task.isCancelled { await send(.graduationSucceeded(payload)) }
                    } catch {
                        if !Task.isCancelled { await send(.graduationFailed(errorKey: "labs.error.graduationFailed")) }
                    }
                }
            case .persistSnapshot(let snapshot):
                .run(id: "labs-persist-snapshot") { _ in
                    try? await client.persistSnapshot(snapshot)
                }
            case .notifyModeSwitch:
                .none
            }
        }
    }

    public static func localHandler() -> @Sendable (LabsQuestEffect) -> EffectRun<LabsQuestAction> {
        { effect in
            guard case .graduateToSimple = effect else { return .none }
            return .run(id: "labs-graduate") { await $0(.graduationFailed(errorKey: "labs.error.graduationFailed")) }
        }
    }

    private static func reduceLabsAction(_ state: inout LabsQuestState, _ action: LabsQuestAction) -> [LabsQuestEffect] {
        switch action {
        case .selectCampaign(let campaign):
            return applyEngine(&state) { engine throws(LabsQuestError) in
                try engine.selectCampaign(campaign)
            } onSuccess: { state in
                state.selectedQuestID = preferredQuestID(in: campaign, engine: state.engine)
                clearDrafts(&state)
                return []
            }
        case .selectQuest(let questID):
            return selectQuest(&state, questID: questID)
        case .updateHypothesisDraft(let text):
            state.hypothesisDraft = text
            return []
        case .updateTakeawayDraft(let text):
            state.takeawayDraft = text
            return []
        case .lockHypothesis, .completeRun, .recordTakeaway:
            return reduceWorkflow(&state, action)
        case .createSnapshot, .rollback, .requestGraduation:
            return reduceSnapshotAndGraduation(&state, action)
        case .setMode, .clearProblem, .graduationSucceeded, .graduationFailed:
            return []
        }
    }

    private static func reduceWorkflow(_ state: inout LabsQuestState, _ action: LabsQuestAction) -> [LabsQuestEffect] {
        let questID = state.selectedQuestID
        switch action {
        case .lockHypothesis:
            let hypothesis = state.hypothesisDraft
            return applyEngine(&state) { engine throws(LabsQuestError) in
                try engine.lockHypothesis(hypothesis, for: questID)
            } onSuccess: { _ in [] }
        case .completeRun(let summary):
            return applyEngine(&state) { engine throws(LabsQuestError) in
                try engine.recordRun(summary: summary, for: questID)
            } onSuccess: { _ in [] }
        case .recordTakeaway:
            let takeaway = state.takeawayDraft
            return applyEngine(&state) { engine throws(LabsQuestError) in
                try engine.recordTakeaway(takeaway, for: questID)
            } onSuccess: { state in
                clearDrafts(&state)
                state.selectedQuestID = nextQuestID(after: questID, in: state.engine.activeCampaign)
                return []
            }
        default:
            return []
        }
    }

    private static func reduceSnapshotAndGraduation(
        _ state: inout LabsQuestState,
        _ action: LabsQuestAction
    ) -> [LabsQuestEffect] {
        switch action {
        case .createSnapshot(let id, let label):
            let snapshot = state.engine.createSnapshot(id: id, label: label)
            state.problemKey = nil
            return [.persistSnapshot(snapshot)]
        case .rollback(let snapshotID):
            return applyEngine(&state) { engine throws(LabsQuestError) in
                try engine.rollback(to: snapshotID)
            } onSuccess: { state in
                clearDrafts(&state)
                state.graduatedPayload = nil
                state.selectedQuestID = preferredQuestID(in: state.engine.activeCampaign, engine: state.engine)
                return []
            }
        case .requestGraduation:
            guard let payload = state.engine.graduationPayload(for: .grandmastersForge) else {
                state.problemKey = "labs.error.graduationLocked"
                return []
            }
            state.problemKey = nil
            return [.graduateToSimple(payload)]
        default:
            return []
        }
    }

    private static func selectQuest(_ state: inout LabsQuestState, questID: String) -> [LabsQuestEffect] {
        guard let spec = LabsQuestCatalog.quest(id: questID) else {
            state.problemKey = "labs.error.unknownQuest"
            return []
        }
        guard state.engine.isCampaignUnlocked(spec.campaign) else {
            state.problemKey = "labs.error.campaignLocked"
            return []
        }
        let missing = state.engine.missingPrerequisites(for: questID)
        guard missing.isEmpty else {
            state.problemKey = "labs.error.prerequisiteNotMet"
            return []
        }
        state.selectedQuestID = questID
        state.problemKey = nil
        clearDrafts(&state)
        return []
    }

    private static func applyEngine(
        _ state: inout LabsQuestState,
        _ mutate: (inout LabsQuestEngineCore) throws(LabsQuestError) -> Void,
        onSuccess: (inout LabsQuestState) -> [LabsQuestEffect]
    ) -> [LabsQuestEffect] {
        do {
            try mutate(&state.engine)
            state.problemKey = nil
            return onSuccess(&state)
        } catch {
            state.problemKey = errorKey(error)
            return []
        }
    }

    private static func errorKey(_ error: LabsQuestError) -> String {
        switch error {
        case .unknownQuest: "labs.error.unknownQuest"
        case .campaignLocked: "labs.error.campaignLocked"
        case .prerequisiteNotMet: "labs.error.prerequisiteNotMet"
        case .invalidPhase: "labs.error.invalidPhase"
        case .emptyInput: "labs.error.emptyInput"
        case .snapshotNotFound: "labs.error.snapshotNotFound"
        }
    }

    private static func clearDrafts(_ state: inout LabsQuestState) {
        state.hypothesisDraft = ""
        state.takeawayDraft = ""
    }

    private static func preferredQuestID(in campaign: LabsCampaignID, engine: LabsQuestEngineCore) -> String {
        let quests = LabsQuestCatalog.quests(in: campaign)
        if let firstOpen = quests.first(where: { !engine.completedQuestIDs.contains($0.id) }) {
            return firstOpen.id
        }
        return quests.first?.id ?? LabsQuestCatalog.defaultQuestID
    }

    private static func nextQuestID(after currentID: String, in campaign: LabsCampaignID) -> String {
        let quests = LabsQuestCatalog.quests(in: campaign)
        guard let idx = quests.firstIndex(where: { $0.id == currentID }), idx + 1 < quests.count else {
            return currentID
        }
        return quests[idx + 1].id
    }
}

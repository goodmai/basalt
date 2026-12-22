import BasaltAppCore
import BasaltCore
import Foundation

public typealias ProWorkstationStore = Store<ProWorkstationState, ProWorkstationAction, ProWorkstationEffect>

public struct StudioBackendUnavailableError: Error, Sendable, Equatable {
    public init() {}
}

@MainActor
public struct WorkspaceStudioStores {
    public let fineTuning: FineTuningStudioStore
    let localStudio: LocalStudioStore
    public let composeBuilder: ComposeBlockBuilderStore
    let composeNotice = ComposeDeploymentNotice()
    public let proWorkstation: ProWorkstationStore
    public let labs: LabsQuestStore

    public func syncMode(_ mode: UIExperienceMode) {
        fineTuning.send(.setWorkspaceMode(mode))
        localStudio.send(.mode(mode))
        composeBuilder.send(.setMode(mode))
        proWorkstation.send(.setMode(mode))
        labs.send(.setMode(mode))
    }
}

extension AppModel {
    static func makeObservatoryStore(supervisor: EngineSupervisor) -> ObservatoryStore {
        Store(
            ObservatoryState(),
            reduce: ObservatoryReducer.reduce,
            handle: ObservatoryReducer.handler(client: { await supervisor.endpoint.map { ObservatoryClient.live($0) } })
        )
    }

    static func makeWorkspaceStudioStores(supervisor: EngineSupervisor) -> WorkspaceStudioStores {
        let initialMode = AppSettings.workspaceMode()
        var fineTuningState = FineTuningStudioState(workspaceMode: initialMode)
        fineTuningState.remoteSubmissionAvailable = false
        let fineTuning = Store(
            fineTuningState,
            reduce: FineTuningStudioReducer.reduce,
            handle: FineTuningStudioReducer.handler(client: FineTuningStudioClient(
                submitPlan: { _, _ in throw StudioBackendUnavailableError() },
                cancelJob: { _ in throw StudioBackendUnavailableError() }
            ))
        )
        let localStudio = Store(
            LocalStudioState(mode: initialMode),
            reduce: LocalStudioState.reduce,
            handle: LocalStudioClient.handler { await supervisor.localStudio }
        )
        let composeBuilder = Store(
            ComposeBlockBuilderState(mode: initialMode, remoteActionsAvailable: false),
            reduce: ComposeBlockBuilderReducer.reduce,
            handle: ComposeBlockBuilderReducer.handler(client: ComposeBlockBuilderClient(
                syncColab: { _ in throw StudioBackendUnavailableError() },
                promotePreset: { _ in throw StudioBackendUnavailableError() },
                exportYAML: { _ in throw StudioBackendUnavailableError() }
            ))
        )
        var proState = ProWorkstationState(mode: initialMode)
        proState.remoteOperationsAvailable = false
        let proWorkstation = Store(
            proState,
            reduce: ProWorkstationReducer.reduce,
            handle: ProWorkstationReducer.handler(client: ProWorkstationClient(
                submitOverlay: { _ in throw StudioBackendUnavailableError() },
                runGateCheck: { _, _ in throw StudioBackendUnavailableError() },
                undoOverlay: { _ in throw StudioBackendUnavailableError() },
                applyComposeYAML: { _, _ in throw StudioBackendUnavailableError() }
            ))
        )
        let labs = Store(
            LabsQuestState(mode: initialMode),
            reduce: LabsQuestReducer.reduce,
            handle: LabsQuestReducer.localHandler()
        )
        return WorkspaceStudioStores(
            fineTuning: fineTuning,
            localStudio: localStudio,
            composeBuilder: composeBuilder,
            proWorkstation: proWorkstation,
            labs: labs
        )
    }

    func makeStore(_ conversation: ConversationSnapshot) -> ChatStore {
        let supervisor = self.supervisor
        let environment = ChatEnvironment(
            engine: { await supervisor.endpoint.map { EngineClient.http($0) } },
            persist: { [weak self] snapshot in await self?.persist(snapshot) },
            answered: { [weak self] snapshot in
                guard await self?.persists(snapshot.id) == true else { return }
                await self?.handleAnswered(snapshot)
            })
        let store = Store(ChatState(conversation: conversation), reduce: ChatReducer.reduce, handle: ChatEffects.handler(environment))
        let draft = drafts.load(conversation.id)
        if !draft.isEmpty { store.send(.draftChanged(draft)) }
        return store
    }
}

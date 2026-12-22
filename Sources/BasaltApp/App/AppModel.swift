import BasaltAppCore
import BasaltCore
import Foundation
import Observation

public typealias ChatStore = Store<ChatState, ChatAction, ChatEffect>
public typealias MonitorStore = Store<MonitorState, MonitorAction, MonitorEffect>
public typealias LibraryStore = Store<LibraryState, LibraryAction, LibraryEffect>
public typealias ObservatoryStore = Store<ObservatoryState, ObservatoryAction, ObservatoryEffect>

@MainActor
private final class MainActorCallback<Value: Sendable> {
    var invoke: (@MainActor (Value) -> Void)?
}

@Observable @MainActor
public final class AppModel {
    public static let defaultModel = "mlx-community/gemma-4-12B-it-qat-4bit"
    public nonisolated static func defaultCloudEnvironment() -> [String: String] {
        CloudKeys.environment(defaults: .standard, keychain: .live())
    }

    public private(set) var engine = EngineState() {
        didSet { if engine != oldValue { simpleOpening.invalidateConnection() } }
    }
    public private(set) var engineLog: [String] = []
    public private(set) var summaries: [ConversationSummary] = []
    public var searchQuery = ""
    public var isSearching = false
    public internal(set) var matchedConversationIDs: Set<ConversationID>?
    let simpleOpening = SimpleChatOpening()
    public var selection: ConversationID? {
        didSet { if selection != oldValue { simpleOpening.clear() } }
    }
    public internal(set) var chats: [ConversationID: ChatStore] = [:]
    private(set) var unsavedChats: Set<ConversationID> = []
    @ObservationIgnored private var currentWrites: [ConversationID: UUID] = [:]
    public internal(set) var quickAsk: ChatStore?
    public internal(set) var updateNotice = UpdateNoticeState()
    public var showingReleaseNotes = false
    public internal(set) var latestComposeEvent: ComposeStreamEvent?
    let benchmarkHistory = BenchmarkHistoryModel()
    public let monitor: MonitorStore
    public let library: LibraryStore
    public let observatory: ObservatoryStore
    public let composeProfiles: ComposeProfilesStore
    public let studioStores: WorkspaceStudioStores
    public let voice: AudioSessionController
    public let drafts: DraftStore
    @ObservationIgnored let supervisor: EngineSupervisor
    @ObservationIgnored let repository: ConversationRepository
    @ObservationIgnored let cloudEnvironment: @Sendable () -> [String: String]
    public internal(set) var configuredModel: String
    public var model: String { library.state.models.first(where: \.isLoaded)?.id ?? configuredModel }
    @ObservationIgnored private var listening = false
    @ObservationIgnored private var studioBindEpoch: UInt64 = 0
    private(set) var checkingStudioAccess = false
    @ObservationIgnored var composeEventsTask: Task<Void, Never>?
    @ObservationIgnored var updateCheckEpoch: UInt64 = 0
    @ObservationIgnored var selfUpdateEpoch: UInt64 = 0
    @ObservationIgnored var cachedAskTalkViewModel: AskAITalkAIViewModel?
    @ObservationIgnored var cachedWelcomeWizardModel: WelcomeWizardModel?

    @ObservationIgnored public var answered: @MainActor (ConversationSnapshot) -> Void = { _ in }
    @ObservationIgnored public var updateFound: @MainActor (AvailableUpdate) -> Void = { _ in }

    public init(
        launch: HelperLaunch,
        model: String,
        storeURL: URL?,
        environment: EngineEnvironment = .live,
        drafts: DraftStore = .defaults(),
        cloudEnvironment: @escaping @Sendable () -> [String: String] = AppModel.defaultCloudEnvironment
    ) throws {
        let supervisor = EngineSupervisor(launch: launch, environment: environment)
        (self.supervisor, self.configuredModel, self.drafts, self.cloudEnvironment) = (supervisor, model, drafts, cloudEnvironment)
        repository = ConversationRepository(modelContainer: try ConversationRepository.container(at: storeURL))
        monitor = Store(MonitorState(), reduce: MonitorReducer.reduce, handle: MonitorReducer.handler(
            stats: {
                guard let endpoint = await supervisor.endpoint else { throw EngineError.notRunning }
                return try await EngineClient.http(endpoint).stats()
            }, every: .seconds(2), sleep: { try await Task.sleep(for: $0) },
            compose: {
                guard let endpoint = await supervisor.endpoint else { return nil }
                return try await EngineClient.http(endpoint).compose()
            }))
        let onChosen = MainActorCallback<String>()
        library = Store(LibraryState(pending: UserDefaults.standard.stringArray(forKey: Self.pendingKey) ?? []), reduce: LibraryReducer.reduce, handle: LibraryEffects.handler(
            LibraryEnvironment(
                client: { await supervisor.endpoint.map { LibraryClient.live($0) } },
                savePending: { UserDefaults.standard.set($0, forKey: AppModel.pendingKey) },
                chose: { id in
                    UserDefaults.standard.set(id, forKey: EngineChoice.modelKey)
                    await supervisor.updateLaunchArguments(["serve", "--model", id])
                    await MainActor.run { onChosen.invoke?(id) }
                })))
        let initialCompose = UserDefaults.standard.string(forKey: EngineChoice.composeKey) ?? ""
        observatory = Self.makeObservatoryStore(supervisor: supervisor)
        composeProfiles = Self.makeComposeProfilesStore(
            initialCompose: initialCompose,
            supervisor: supervisor,
            cloudEnvironment: cloudEnvironment
        )
        studioStores = Self.makeWorkspaceStudioStores(supervisor: supervisor)
        voice = AudioSessionController(engine: { await supervisor.endpoint.map { EngineClient.http($0) } })
        onChosen.invoke = { [weak self] id in self?.configuredModel = id }
        voice.onSubmitTranscript = { [weak self] text in self?.submitVoiceTranscript(text) }
    }

    public func start(arguments: [String]? = nil) async {
        if !listening {
            listening = true
            _ = try? await repository.recoverInterrupted()
            await reload()
            let states = supervisor.states
            Task { [weak self] in
                for await state in states { await self?.engineChanged(state) }
            }
        }
        if let arguments {
            await switchEngine(arguments)
        } else {
            await supervisor.start()
        }
    }

    public func stop() async {
        studioBindEpoch &+= 1
        checkingStudioAccess = false
        studioStores.localStudio.send(.bind(nil))
        composeEventsTask?.cancel()
        composeEventsTask = nil
        simpleOpening.invalidateConnection()
        await supervisor.shutdown()
    }

    public func readyEndpoint(within limit: Duration = .seconds(180)) async -> EngineEndpoint? {
        let deadline = ContinuousClock.now + limit
        while ContinuousClock.now < deadline {
            if case .ready = engine.phase, let endpoint = await supervisor.endpoint { return endpoint }
            try? await Task.sleep(for: .milliseconds(250))
        }
        return nil
    }

    public func startConversation(
        text: String, attachments: [ChatAttachment] = [], mode: UIExperienceMode = AppSettings.workspaceMode()
    ) {
        openChat(SimpleChatDraft(text: text, attachments: attachments), mode: mode)
    }

    nonisolated static let pendingKey = "pendingDownloads"

    public func restart() async {
        let current = await supervisor.launch
        let freshEnv = Self.refreshedEnvironment(preserving: current.environment, cloud: cloudEnvironment())
        await supervisor.relaunch(
            HelperLaunch(executable: current.executable, arguments: current.arguments, environment: freshEnv)
        )
    }

    func engineChanged(_ state: EngineState) async {
        studioBindEpoch &+= 1
        let binding = studioBindEpoch
        if engine.epoch != state.epoch || engine.port != state.port {
            benchmarkHistory.clear()
            studioStores.localStudio.send(.bind(nil))
        }
        checkingStudioAccess = true
        engine = state
        let scope = await supervisor.localStudioScope(for: state)
        guard binding == studioBindEpoch, engine == state else { return }
        checkingStudioAccess = false
        studioStores.localStudio.send(.bind(scope))
        if scope != nil { studioStores.localStudio.send(.model(model)) }
        let log = await supervisor.log
        guard binding == studioBindEpoch, engine == state else { return }
        engineLog = log
        watchComposeEvents(for: state)
    }

    public func reload() async {
        summaries = (try? await repository.summaries()) ?? []
        let trimmed = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            await updateSearch(searchQuery)
        }
    }

    public func newConversation(mode: UIExperienceMode = AppSettings.workspaceMode()) {
        openChat(SimpleChatDraft(), mode: mode)
    }

    public func store(for id: ConversationID) async -> ChatStore? {
        if let store = chats[id] { return store }
        guard let conversation = try? await repository.load(id) else { return nil }
        let store = chats[id] ?? makeStore(conversation)
        chats[id] = store
        return store
    }

    public func delete(_ id: ConversationID) async {
        let store = chats.removeValue(forKey: id)
        currentWrites[id] = nil
        unsavedChats.remove(id)
        store?.send(.stop)
        if selection == id { selection = nil }
        try? await repository.delete(id)
        await reload()
    }

    func persist(_ snapshot: ConversationSnapshot) async {
        let id = snapshot.id
        guard let store = chats[id], !Task.isCancelled else { return }
        let write = UUID()
        currentWrites[id] = write
        do {
            try await repository.save(snapshot)
        } catch {
            guard currentWrites[id] == write, chats[id] === store else { return }
            currentWrites[id] = nil
            unsavedChats.insert(id)
            return
        }
        guard currentWrites[id] == write, chats[id] === store else { return }
        currentWrites[id] = nil
        unsavedChats.remove(id)
        await reload()
    }
}

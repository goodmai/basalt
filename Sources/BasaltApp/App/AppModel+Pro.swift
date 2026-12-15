import BasaltAppCore
import Foundation

extension AppModel {
    public func proEngineClient() async -> EngineClient? {
        await supervisor.endpoint.map { EngineClient.http($0) }
    }

    public func proLibraryClient() async -> LibraryClient? {
        await supervisor.endpoint.map { LibraryClient.live($0) }
    }

    public var askTalkViewModel: AskAITalkAIViewModel {
        if let cachedAskTalkViewModel { return cachedAskTalkViewModel }
        let created = makeAskAITalkAIViewModel()
        cachedAskTalkViewModel = created
        return created
    }

    public var welcomeWizardModel: WelcomeWizardModel {
        if let cachedWelcomeWizardModel { return cachedWelcomeWizardModel }
        let created = makeWelcomeWizardModel()
        cachedWelcomeWizardModel = created
        return created
    }

    public func makeAskAITalkAIViewModel() -> AskAITalkAIViewModel {
        let supervisor = supervisor
        return AskAITalkAIViewModel(
            modelID: model,
            placeholderContext: PromptPlaceholderContext(activeModel: model),
            engineProvider: { await supervisor.endpoint.map { EngineClient.http($0) } }
        )
    }

    public func makeWelcomeWizardModel() -> WelcomeWizardModel {
        let supervisor = supervisor
        let ram = Int64(ProcessInfo.processInfo.physicalMemory)
        return WelcomeWizardModel(
            availableRAMBytes: ram,
            engineProvider: { await supervisor.endpoint.map { EngineClient.http($0) } },
            libraryProvider: { await supervisor.endpoint.map { LibraryClient.live($0) } }
        )
    }

    public func makeAntiJitterMenuBarModel() -> AntiJitterMenuBarModel {
        let supervisor = supervisor
        return AntiJitterMenuBarModel(
            activeModelID: model,
            statsProvider: {
                guard let endpoint = await supervisor.endpoint else { throw EngineError.notRunning }
                return try await EngineClient.http(endpoint).stats()
            }
        )
    }

    public func promoteAskTalkOverlay() async {
        let prompt = askTalkViewModel.resolvedPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let reply = askTalkViewModel.reply.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty || !reply.isEmpty else {
            askTalkViewModel.close()
            return
        }
        var snapshot = ConversationSnapshot(id: ConversationID(), model: askTalkViewModel.modelID)
        if !prompt.isEmpty {
            snapshot.messages.append(MessageSnapshot(id: MessageID(), role: .user, parts: [.text(prompt)]))
        }
        if !reply.isEmpty {
            snapshot.messages.append(MessageSnapshot(id: MessageID(), role: .assistant, parts: [.text(reply)]))
        }
        let store = makeStore(snapshot)
        chats[snapshot.id] = store
        selection = snapshot.id
        askTalkViewModel.close()
        try? await repository.save(snapshot)
        await reload()
    }
}

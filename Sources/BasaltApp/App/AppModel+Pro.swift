import BasaltAppCore
import Foundation

extension AppModel {
    public func proEngineClient() async -> EngineClient? {
        await supervisor.endpoint.map { EngineClient.http($0) }
    }

    public func proLibraryClient() async -> LibraryClient? {
        await supervisor.endpoint.map { LibraryClient.live($0) }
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
}

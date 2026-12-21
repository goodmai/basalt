import Foundation
import SwiftUI
import Testing
@testable import BasaltApp
@testable import BasaltAppCore

@Suite("Chat save feedback (#1649)", .serialized)
@MainActor
struct ConversationSaveFeedbackTests {
    @Test
    func quickAskRetry() async throws {
        let model = try await VisualSceneFixtures.makeAppModel(phase: .stopped, withSummaries: false)
        let owner = ConversationRepositoryTests.conversation()
        try await model.repository.save(owner)
        var incoming = ConversationRepositoryTests.conversation("Unsent edits")
        incoming.messages[0] = owner.messages[0]
        model.quickAsk = model.makeStore(incoming)
        await model.promoteQuickAsk()
        #expect(model.selection == incoming.id)
        #expect(model.unsavedChats == [incoming.id])
        let store = try #require(model.chats[incoming.id])
        #expect(store.state.conversation == incoming)
        #expect(try await model.repository.load(owner.id) == owner)
        try renderFeedback(model: model, id: incoming.id)
        model.askTalkViewModel.draft = "A separate question"
        await model.promoteAskTalkOverlay()
        let other = try #require(model.selection)
        #expect(other != incoming.id)
        #expect(try await model.repository.load(other) != nil)
        #expect(model.unsavedChats == [incoming.id])
        try await model.repository.delete(owner.id)
        await model.persist(store.state.conversation)
        #expect(model.unsavedChats.isEmpty)
        #expect(try await model.repository.load(incoming.id) == incoming)
    }

    @Test
    func removedChatCannotReappear() async throws {
        let model = try await VisualSceneFixtures.makeAppModel(phase: .stopped, withSummaries: false)
        var invalid = ConversationRepositoryTests.conversation()
        invalid.messages[1].receipt?.tokensPerSecond = .infinity
        model.chats[invalid.id] = model.makeStore(invalid)
        await model.persist(invalid)
        #expect(model.unsavedChats.contains(invalid.id))
        await model.delete(invalid.id)
        invalid.messages[1].receipt?.tokensPerSecond = 2
        await model.persist(invalid)
        #expect(model.unsavedChats.isEmpty)
        #expect(try await model.repository.load(invalid.id) == nil)
    }

    @Test
    func saveWarningStringsResolveFromShippingCatalogs() throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let message = "Changes to this chat could not be saved."
        for language in ["en", "ru"] {
            let folder = root.appending(path: "Localization/\(language).lproj")
            let bundle = try #require(Bundle(url: folder))
            let warning = bundle.localizedString(forKey: message, value: "missing", table: nil)
            let retry = bundle.localizedString(forKey: "Retry", value: "missing", table: nil)
            #expect(warning == (language == "en" ? message : "Не удалось сохранить изменения в чате."))
            #expect(retry == (language == "en" ? "Retry" : "Повторить"))
        }
    }

    private func renderFeedback(model: AppModel, id: ConversationID) throws {
        let spec = VisualSceneSpec(id: .chatConversationRich, width: 800, height: 600)
        let variants: [TraitVariant] = [.lightStandard, .darkStandard, .darkRussian, .init(scheme: .light, localeIdentifier: "ru_RU")]
        for variant in variants {
            let frame = try OffscreenSceneRenderer.render(
                ConversationDetail(model: model, id: id, mode: .simple), spec: spec, variant: variant)
            #expect(frame.width == 1600 && frame.height == 1200 && !frame.png.isEmpty)
            if let dir = ProcessInfo.processInfo.environment["BASALT_VISUAL_EXPORT_DIR"], !dir.isEmpty {
                let folder = URL(fileURLWithPath: dir)
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                try frame.png.write(to: folder.appending(path: "save-warning-\(variant.slug).png"), options: .atomic)
            }
        }
    }
}

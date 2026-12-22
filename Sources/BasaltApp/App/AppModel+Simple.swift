import BasaltAppCore
import Foundation
import Observation

struct SimpleChatDraft: Sendable {
    var text: String?
    var attachments: [ChatAttachment] = []
}

@MainActor @Observable
final class SimpleChatOpening {
    private(set) var connection = 0
    var unconnected: ConversationID?
    private(set) var failure: SimpleSelectionProblem?
    private(set) var draft: SimpleChatDraft?
    @ObservationIgnored private var generation = 0
    @ObservationIgnored private(set) var task: Task<Void, Never>?

    isolated deinit { task?.cancel() }

    func invalidateConnection() {
        connection += 1
        unconnected = nil
        clear()
    }

    func clear() {
        generation += 1
        task?.cancel()
        task = nil
        draft = nil
        failure = nil
    }

    func begin(
        _ draft: SimpleChatDraft,
        resolve: @escaping @MainActor () async throws -> SimpleChatAdmission,
        accept: @escaping @MainActor (SimpleChatAdmission) -> Void
    ) {
        clear()
        self.draft = draft
        let expected = generation
        task = Task { [weak self] in
            do {
                let route = try await resolve()
                guard let self, expected == generation, !Task.isCancelled else { return }
                self.task = nil
                self.draft = nil
                accept(route)
            } catch {
                guard let self, expected == generation, !Task.isCancelled else { return }
                self.task = nil
                failure = SimpleSelectionProblem(error)
            }
        }
    }
}

extension AppModel {
    func openChat(_ draft: SimpleChatDraft, mode: UIExperienceMode) {
        guard mode.policy.allows(.chat) else { return }
        guard mode == .simple else {
            createChat(draft, route: nil)
            return
        }
        let expected = engine
        let supervisor = self.supervisor
        simpleOpening.begin(draft) { [weak self] in
            let route = try await supervisor.simpleChat(for: expected)
            guard self?.engine == expected else { throw SimpleSelectionProblem.changed }
            if !draft.attachments.isEmpty, case .checked(let pinned) = route, pinned?.attachmentProblem != nil {
                throw SimpleSelectionProblem.attachments
            }
            return route
        } accept: { [weak self] admission in
            guard let self else { return }
            switch admission {
            case .unconnected:
                createChat(draft, route: nil)
                simpleOpening.unconnected = selection
            case .checked(let route):
                createChat(draft, route: route)
            }
        }
    }

    func createChat(_ draft: SimpleChatDraft, route: SimpleChatRoute?) {
        var conversation = ConversationSnapshot(id: ConversationID(), model: route?.selection.modelID ?? model)
        conversation.simpleRoute = route
        let store = makeStore(conversation)
        chats[conversation.id] = store
        selection = conversation.id
        guard let text = draft.text else { return }
        store.send(.draftChanged(text))
        for attachment in draft.attachments { store.send(.attach(attachment)) }
        store.send(.send(message: MessageID(), reply: MessageID(), run: RunID()))
    }
}

import BasaltAppCore
import Foundation
import SwiftData
import Testing
@testable import BasaltApp

private enum W17Records {
    @Model
    final class ConversationRecord {
        @Attribute(.unique) var id: UUID
        var title: String
        var created: Date
        var updated: Date
        var model: String?
        var systemPrompt: String?
        @Relationship(deleteRule: .cascade, inverse: \MessageRecord.conversation) var messages: [MessageRecord] = []

        init(id: UUID, created: Date) {
            (self.id, self.title, self.created, self.updated) = (id, "", created, created)
        }
    }

    @Model
    final class MessageRecord {
        @Attribute(.unique) var id: UUID
        var order: Int
        var role: String
        var state: String
        var parts: Data
        var receipt: Data?
        var text: String
        var conversation: ConversationRecord?

        init(id: UUID, order: Int) {
            (self.id, self.order, self.role, self.state, self.parts, self.text) = (id, order, "", "", Data(), "")
        }
    }

    static func seed(_ url: URL, id: UUID) throws {
        let schema = Schema([ConversationRecord.self, MessageRecord.self])
        let configuration = ModelConfiguration(schema: schema, url: url)
        let container = try ModelContainer(for: schema, configurations: [configuration])
        let context = ModelContext(container)
        let old = ConversationRecord(id: id, created: Date())
        old.model = "org/base"
        old.title = "Original"
        let message = MessageRecord(id: UUID(), order: 0)
        message.role = "user"
        message.state = "complete"
        message.parts = try JSONEncoder().encode([MessagePart.text("keep this")])
        message.text = "keep this"
        old.messages = [message]
        context.insert(old)
        try context.save()
    }
}

@Suite("Native Simple selection persistence", TrainingScratch())
struct SimpleNativeMigrationTests {
    @Test("The W17 store opens with its existing chat unpinned and messages intact")
    func migration() async throws {
        let url = try TrainingScratch.make().appending(component: "W17.store")
        let id = UUID()
        try W17Records.seed(url, id: id)
        let repository = ConversationRepository(modelContainer: try ConversationRepository.container(at: url))
        let conversation = try await repository.load(ConversationID(id))
        let loaded = try #require(conversation)
        #expect(loaded.simpleRoute == nil && loaded.model == "org/base")
        #expect(loaded.title == "Original" && loaded.messages.first?.text == "keep this")
    }

    @Test("Malformed route data cannot silently downgrade an existing chat to the default model")
    func corrupt() async throws {
        let container = try ConversationRepository.container(at: nil)
        let id = UUID()
        try Self.corrupt(container, id: id)
        let repository = ConversationRepository(modelContainer: container)
        await #expect(throws: DecodingError.self) { try await repository.load(ConversationID(id)) }
    }

    private static func corrupt(_ container: ModelContainer, id: UUID) throws {
        let context = ModelContext(container)
        let record = ConversationRecord(id: id, created: Date())
        record.simpleRoute = Data("{".utf8)
        context.insert(record)
        try context.save()
    }
}

import BasaltAppCore
import Foundation
import SwiftData

@Model
final class ConversationRecord {
    @Attribute(.unique) var id: UUID
    var title: String
    var created: Date
    var updated: Date
    var model: String?
    var simpleRoute: Data?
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

enum RecordMapping {
    struct EncodedMessage {
        let message: MessageSnapshot
        let parts: Data
        let receipt: Data?

        init(_ message: MessageSnapshot) throws {
            self.message = message
            let encoder = JSONEncoder()
            parts = try encoder.encode(message.parts.map { part -> MessagePart in
                guard case .image(let image) = part else { return part }
                return .image(image.persisted)
            })
            receipt = try message.receipt.map { try encoder.encode($0) }
        }

        func fill(_ record: MessageRecord, order: Int) {
            record.order = order
            record.role = message.role.rawValue
            record.state = message.state.rawValue
            record.parts = parts
            record.receipt = receipt
            record.text = message.searchableText
        }
    }

    static func snapshot(_ record: MessageRecord) -> MessageSnapshot {
        var message = MessageSnapshot(
            id: MessageID(record.id), role: MessageSnapshot.Role(rawValue: record.role) ?? .user,
            parts: (try? JSONDecoder().decode([MessagePart].self, from: record.parts)) ?? [.text(record.text)],
            state: MessageSnapshot.State(rawValue: record.state) ?? .complete)
        message.receipt = record.receipt.flatMap { try? JSONDecoder().decode(Receipt.self, from: $0) }
        return message
    }

    static func snapshot(_ record: ConversationRecord) throws -> ConversationSnapshot {
        var conversation = ConversationSnapshot(id: ConversationID(record.id), model: record.model, systemPrompt: record.systemPrompt)
        conversation.simpleRoute = try record.simpleRoute.map { try JSONDecoder().decode(SimpleChatRoute.self, from: $0) }
        conversation.title = record.title
        conversation.messages = record.messages.sorted { $0.order < $1.order }.map(snapshot)
        return conversation
    }
}

import BasaltAppCore
import Foundation
import SwiftData

@ModelActor
actor ConversationRepository {
    static let schema = Schema([ConversationRecord.self, MessageRecord.self])

    static func container(at url: URL?) throws -> ModelContainer {
        let configuration = url.map { ModelConfiguration(schema: schema, url: $0) } ?? ModelConfiguration(schema: schema, isStoredInMemoryOnly: true)
        return try ModelContainer(for: schema, configurations: [configuration])
    }

    enum SaveError: Error {
        case duplicateMessage
        case messageInUse
    }

    func save(_ conversation: ConversationSnapshot, at now: Date = Date()) throws {
        let kept = Set(conversation.messages.map(\.id.raw))
        guard kept.count == conversation.messages.count else { throw SaveError.duplicateMessage }
        let encoded = try conversation.messages.map(RecordMapping.EncodedMessage.init)
        let simpleRoute = try conversation.simpleRoute.map { try JSONEncoder().encode($0) }
        let previous = try fetch(conversation.id)
        let existing = Dictionary((previous?.messages ?? []).map { ($0.id, $0) }) { first, _ in first }
        try checkOwnership(kept.subtracting(existing.keys))
        let record = previous ?? insert(conversation.id, now)
        record.simpleRoute = simpleRoute
        (record.title, record.model, record.systemPrompt, record.updated) = (conversation.title, conversation.model, conversation.systemPrompt, now)
        for stale in record.messages where !kept.contains(stale.id) { modelContext.delete(stale) }
        for (order, message) in encoded.enumerated() {
            let id = message.message.id.raw
            let target = existing[id] ?? {
                let created = MessageRecord(id: id, order: order)
                created.conversation = record
                modelContext.insert(created)
                return created
            }()
            message.fill(target, order: order)
        }
        try commit()
    }

    private func checkOwnership(_ additions: Set<UUID>) throws {
        var ids = Array(additions)[...]
        while !ids.isEmpty {
            let batch = Array(ids.prefix(256))
            let query = FetchDescriptor<MessageRecord>(predicate: #Predicate { batch.contains($0.id) })
            guard try modelContext.fetchCount(query) == 0 else { throw SaveError.messageInUse }
            ids = ids.dropFirst(batch.count)
        }
    }

    private func commit() throws {
        do {
            try modelContext.save()
        } catch {
            modelContext.rollback()
            throw error
        }
    }

    func load(_ id: ConversationID) throws -> ConversationSnapshot? {
        try fetch(id).map(RecordMapping.snapshot)
    }

    func summaries() throws -> [ConversationSummary] {
        let descriptor = FetchDescriptor<ConversationRecord>(sortBy: [SortDescriptor(\.updated, order: .reverse)])
        return try modelContext.fetch(descriptor).map { ConversationSummary(id: ConversationID($0.id), title: $0.title, updated: $0.updated) }
    }

    func delete(_ id: ConversationID) throws {
        guard let record = try fetch(id) else { return }
        modelContext.delete(record)
        try commit()
    }

    func search(_ text: String) throws -> [ConversationID] {
        let descriptor = FetchDescriptor<MessageRecord>(predicate: #Predicate { $0.text.localizedStandardContains(text) })
        var seen = Set<UUID>()
        return try modelContext.fetch(descriptor).compactMap { $0.conversation?.id }.filter { seen.insert($0).inserted }.map { ConversationID($0) }
    }

    func recoverInterrupted() throws -> Int {
        let streaming = MessageSnapshot.State.streaming.rawValue
        let records = try modelContext.fetch(FetchDescriptor<MessageRecord>(predicate: #Predicate { $0.state == streaming }))
        for record in records { record.state = MessageSnapshot.State.stopped.rawValue }
        try commit()
        return records.count
    }

    private func fetch(_ id: ConversationID) throws -> ConversationRecord? {
        let raw = id.raw
        return try modelContext.fetch(FetchDescriptor<ConversationRecord>(predicate: #Predicate { $0.id == raw })).first
    }

    private func insert(_ id: ConversationID, _ now: Date) -> ConversationRecord {
        let record = ConversationRecord(id: id.raw, created: now)
        modelContext.insert(record)
        return record
    }
}

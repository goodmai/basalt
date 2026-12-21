import Foundation
import Testing
@testable import BasaltApp
@testable import BasaltAppCore

@Suite("Atomic conversation saves (#1649)", .serialized)
struct ConversationWriteTests {
    enum Failure: CaseIterable, Sendable {
        case receipt, parts, duplicate
    }

    private func corrupt(_ original: ConversationSnapshot, _ failure: Failure) -> ConversationSnapshot {
        var next = original
        next.title = "Should never be visible"
        next.messages.removeLast()
        next.messages[0].parts = [.text("uncommitted-first-edit")]
        switch failure {
        case .receipt:
            next.messages[1].receipt?.tokensPerSecond = .infinity
        case .parts:
            var image = GeneratedImagePart(prompt: "model")
            image.boxes = [.init(label: "box", x: .nan, y: 1, width: 1, height: 1)]
            next.messages[1].parts.append(.image(image))
        case .duplicate:
            next.messages[1] = next.messages[0]
        }
        return next
    }

    @Test(arguments: Failure.allCases)
    func preservesContentsOnFailure(_ failure: Failure) async throws {
        let repo = try ConversationRepositoryTests.repository()
        let good = ConversationRepositoryTests.conversation(texts: ["first", "answer", "retained"])
        let bad = corrupt(good, failure)
        await #expect(throws: (any Error).self) { try await repo.save(bad) }
        #expect(try await repo.summaries().isEmpty)
        try await repo.save(good)
        await #expect(throws: (any Error).self) { try await repo.save(bad) }
        try await repo.save(ConversationRepositoryTests.conversation("Other"))
        #expect(try await repo.load(good.id) == good)
        #expect(try await repo.search("uncommitted-first-edit").isEmpty)
        #expect(try await repo.search("retained") == [good.id])
        var corrected = good
        corrected.title = "Corrected"
        try await repo.save(corrected)
        #expect(try await repo.load(good.id) == corrected)
    }

    @Test
    func rejectsIDOwnedByAnotherChat() async throws {
        let repo = try ConversationRepositoryTests.repository()
        let first = ConversationRepositoryTests.conversation()
        let second = ConversationRepositoryTests.conversation("Second")
        try await repo.save(first)
        try await repo.save(second)
        var incoming = second
        incoming.messages[0] = first.messages[1]
        await #expect(throws: (any Error).self) { try await repo.save(incoming) }
        #expect(try await repo.load(first.id) == first)
        #expect(try await repo.load(second.id) == second)
    }

    @Test
    func failedEditDoesNotLeakIntoNextCommit() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "save-check-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appending(path: "Conversations.store")
        let good = ConversationRepositoryTests.conversation(texts: ["first", "answer", "retained"])
        do {
            let repo = ConversationRepository(modelContainer: try ConversationRepository.container(at: url))
            try await repo.save(good)
            let bad = corrupt(good, .receipt)
            await #expect(throws: (any Error).self) { try await repo.save(bad) }
            try await repo.save(ConversationRepositoryTests.conversation("Later"))
        }
        let reopened = ConversationRepository(modelContainer: try ConversationRepository.container(at: url))
        #expect(try await reopened.load(good.id) == good)
    }
}

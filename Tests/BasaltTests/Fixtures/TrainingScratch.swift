import Foundation
import Testing

struct TrainingScratch: SuiteTrait, TestTrait, TestScoping {
    @TaskLocal private static var root: URL?

    var isRecursive: Bool { true }

    func scopeProvider(for test: Test, testCase: Test.Case?) -> Self? {
        testCase == nil ? nil : self
    }

    func provideScope(for test: Test, testCase: Test.Case?, performing function: @Sendable () async throws -> Void) async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: "basalt-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { #expect(throws: Never.self) { try FileManager.default.removeItem(at: directory) } }
        try await Self.$root.withValue(directory) { try await function() }
    }

    static func make() throws -> URL {
        let parent = try #require(root)
        let directory = parent.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        return directory
    }
}

import ArgumentParser
@testable import BasaltCLI
import BasaltCore
import Foundation
import Testing

@Suite("LocalModelListTests")
struct LocalModelListTests {
    @Test
    func localModelsDeduplicatesSymlinksAndPreservesHyphens() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-local-list-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let modelOneRoot = root.appendingPathComponent("models--org--my--model")
        let blobsDir = modelOneRoot.appendingPathComponent("blobs")
        let snapDir = modelOneRoot.appendingPathComponent("snapshots/rev1")
        try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snapDir, withIntermediateDirectories: true)

        let blobURL = blobsDir.appendingPathComponent("abc123")
        try Data(repeating: 0x2A, count: 1024).write(to: blobURL)
        let linkURL = snapDir.appendingPathComponent("weights.safetensors")
        try FileManager.default.createSymbolicLink(
            atPath: linkURL.path,
            withDestinationPath: "../../blobs/abc123"
        )

        let modelTwoSnap = root.appendingPathComponent("models--acme--demo/snapshots/main")
        try FileManager.default.createDirectory(at: modelTwoSnap, withIntermediateDirectories: true)
        try Data(repeating: 0x11, count: 512).write(to: modelTwoSnap.appendingPathComponent("config.json"))

        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("datasets--foo--bar"),
            withIntermediateDirectories: true
        )
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent(".locks"),
            withIntermediateDirectories: true
        )

        let listed = ModelCache.localModels(in: root)
        #expect(listed.map(\.id) == ["acme/demo", "org/my--model"])
        #expect(listed.first { $0.id == "acme/demo" }?.sizeBytes == 512)
        #expect(listed.first { $0.id == "org/my--model" }?.sizeBytes == 1024)
        #expect(listed.allSatisfy { $0.modifiedAt != nil })
    }

    @Test
    func listingExcludesNonReposAndUnrelatedSymlinkTargets() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let snapshot = root.appendingPathComponent("models--org--real/snapshots/main")
        let shared = root.appendingPathComponent("blobs")
        let other = root.appendingPathComponent("unrelated")
        for dir in [snapshot, shared, other, root.appendingPathComponent("models--")] {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try Data([1]).write(to: root.appendingPathComponent("models--org--file"))
        try fm.createSymbolicLink(at: root.appendingPathComponent("models--org--alias"), withDestinationURL: other)
        let blob = shared.appendingPathComponent("abc")
        try Data(repeating: 1, count: 512).write(to: blob)
        for name in ["model.safetensors", "alias"] {
            try fm.createSymbolicLink(at: snapshot.appendingPathComponent(name), withDestinationURL: blob)
        }
        let unrelated = other.appendingPathComponent("payload")
        try Data(repeating: 2, count: 128).write(to: unrelated)
        try fm.createSymbolicLink(at: snapshot.appendingPathComponent("foreign"), withDestinationURL: unrelated)
        let future = Date(timeIntervalSinceNow: 86_400)
        try fm.setAttributes([.modificationDate: future], ofItemAtPath: unrelated.path)

        let listed = ModelCache.localModels(in: root)
        try #require(listed.map(\.id) == ["org/real"])
        #expect(listed[0].sizeBytes == 512)
        let modified = try #require(listed[0].modifiedAt)
        #expect(modified < future.addingTimeInterval(-3600))
    }

    @Test
    func cachedAndLocalFiltersShareNewestNestedModification() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let repo = root.appendingPathComponent("models--org--new")
        let snapshot = repo.appendingPathComponent("snapshots/main")
        try fm.createDirectory(at: snapshot, withIntermediateDirectories: true)
        let config = snapshot.appendingPathComponent("config.json")
        try Data(#"{"quantization":{"bits":4}}"#.utf8).write(to: config)
        let newest = Date(timeIntervalSinceNow: 86_400)
        try fm.setAttributes([.modificationDate: newest], ofItemAtPath: config.path)
        var query = ModelFilterQuery()
        query.dateRange = try DateRange(after: newest.addingTimeInterval(-3600))
        let local = ModelCache.localModels(in: root, filter: query)
        let cached = ModelCache.cachedModels(in: root, loadedId: "org/new")
        try #require(local.count == 1 && cached.count == 1)
        #expect(cached[0].isLoaded)
        #expect(cached[0].id == local[0].id)
        #expect(cached[0].sizeBytes == local[0].sizeBytes)
        #expect(cached[0].facets.modifiedAt == local[0].modifiedAt)
        #expect(cached[0].facets.bitWidth == 4)
        #expect(ModelFilterMatcher.matches(cached[0].facets, query: query))
    }

    @Test
    func localModelsSearchFiltersCaseInsensitively() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-local-search-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let first = root.appendingPathComponent("models--org--my--model/snapshots/main")
        let second = root.appendingPathComponent("models--acme--demo/snapshots/main")
        try FileManager.default.createDirectory(at: first, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: second, withIntermediateDirectories: true)
        try Data(repeating: 0x01, count: 64).write(to: first.appendingPathComponent("config.json"))
        try Data(repeating: 0x02, count: 64).write(to: second.appendingPathComponent("config.json"))

        let filtered = ModelCache.localModels(in: root, search: "MY--MODEL")
        #expect(filtered.map(\.id) == ["org/my--model"])
    }

    @Test
    func cliParsesListAliasesAndFlags() throws {
        let listParsed = try BasaltCLI.parseAsRoot(["list"])
        #expect(listParsed is ListCommand)

        let aliasParsed = try BasaltCLI.parseAsRoot(["ls"])
        #expect(aliasParsed is ListCommand)

        let flaggedParsed = try #require(
            try BasaltCLI.parseAsRoot(["list", "--json", "--search", "qwen"]) as? ListCommand
        )
        #expect(flaggedParsed.json == true)
        #expect(flaggedParsed.search == "qwen")

        let cacheParsed = try #require(
            try BasaltCLI.parseAsRoot(["models", "cache", "--json"]) as? CacheSubcommand
        )
        #expect(cacheParsed.json == true)
    }
}

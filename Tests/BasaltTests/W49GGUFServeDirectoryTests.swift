import BasaltCore
import Foundation
import Testing
@testable import BasaltInference

@Suite("GGUF directory selection for serve (#1779)", .serialized)
struct W49GGUFServeDirectoryTests {
    private let files = FileManager.default

    @Test(arguments: [
        "model.safetensors", "model.safetensors.index.json", "model.bslt", "model.strata",
        "model.edge0", "model.weights", "model.tffp6",
    ])
    func nativeCheckpointTakesPrecedence(_ file: String) throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("mixed-gguf")
        defer { try? files.removeItem(at: root) }
        try Data().write(to: root.appending(component: "model.gguf"))
        try Data().write(to: root.appending(component: file))
        #expect(try GGUFServeCheckpoint.stageIfNeeded(root.path) == nil)
    }

    @Test
    func ignoresAuxiliariesAndRefusesAmbiguousWeights() throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("gguf-candidates")
        defer { try? files.removeItem(at: root) }
        for name in ["mmproj.gguf", "MTP-sidecar.gguf", "dflash.gguf", "ple-row.gguf", ".old.gguf", "stale.gguf.tmp"] {
            try Data().write(to: root.appending(component: name))
        }
        #expect(try GGUFServeCheckpoint.stageIfNeeded(root.path) == nil)
        let model = root.appending(component: "only.GGUF")
        try Data().write(to: model)
        #expect(try GGUFSourceResolver.servingFile(in: root) == model)
        try Data().write(to: root.appending(component: "model.gguf"))
        #expect(throws: BasaltError.self) { _ = try GGUFSourceResolver.servingFile(in: root) }
        #expect(try GGUFSourceResolver.resolve(at: root)?.shardURLs.map(\.lastPathComponent) == ["model.gguf"])
    }

    @Test
    func rejectsPartialShardsAndOutsideLinks() throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("unsafe-gguf")
        defer { try? files.removeItem(at: root) }
        let directory = root.appending(component: "export")
        try files.createDirectory(at: directory, withIntermediateDirectories: false)
        let partial = directory.appending(component: "q4-00001-of-00002.gguf")
        try Data().write(to: partial)
        #expect(throws: BasaltError.self) { _ = try GGUFSourceResolver.servingFile(in: directory) }
        let outside = root.appending(component: "outside.gguf")
        try files.moveItem(at: partial, to: outside)
        try files.createSymbolicLink(at: directory.appending(component: "model.gguf"), withDestinationURL: outside)
        let error = try #require(#expect(throws: BasaltError.self) {
            _ = try GGUFServeCheckpoint.stageIfNeeded(directory.path)
        })
        guard case .modelConfigurationInvalid(_, let reason) = error else {
            Issue.record("Expected an invalid GGUF location")
            return
        }
        #expect(reason == "expected a local GGUF file")
    }
}

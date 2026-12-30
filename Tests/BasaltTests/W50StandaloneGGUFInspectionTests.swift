import Foundation
import Testing
@testable import BasaltCore

@Suite("Standalone GGUF inspection (#1779)")
struct W50StandaloneGGUFInspectionTests {
    private static func matrix(
        _ type: GGMLType, name: String = "blk.0.attn_q.weight", rows: Int = 2
    ) -> GGUFWriterTensor {
        GGUFWriterTensor(
            name: name, type: type, dims: [type.block.elements, rows],
            payload: Data(count: type.block.bytes * rows)
        )
    }

    @Test("Direct GGUF files and single-model folders agree without config.json", arguments: [
        GGMLType.iq1S, .iq2XXS, .iq3S, .iq4XS, .iq4NL, .q4K, .q6K, .q8_0, .bf16,
    ])
    func directAndFolder(type: GGMLType) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("inspector")
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(component: "only.GGUF")
        let bytes = try GGUFWriterCore.encode(tensors: [Self.matrix(type)])
        try bytes.write(to: file)
        try Data().write(to: root.appending(component: "mmproj.gguf"))
        let inspector = ModelInspector()
        for path in [file.path, root.path] {
            let report = await inspector.inspect(modelIdOrPath: path)
            #expect(report.intact)
            #expect(report.errors.isEmpty)
            #expect(report.totalShards == 1)
            #expect(report.totalSizeBytes == Int64(bytes.count))
            #expect(report.detectedBitWidth == ModelFitAnalyzer.nominalBitWidth(for: type))
            #expect(report.quantizationMode == "gguf")
            #expect(report.shardFiles.map(\.name) == ["only.GGUF"])
        }
    }

    @Test("Mixed files report dominant quantization, selected files disambiguate a folder")
    func mixed() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("mixed-gguf")
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(component: "weights.gguf")
        let payload = try GGUFWriterCore.encode(tensors: [
            Self.matrix(.q4K, rows: 4), Self.matrix(.q6K, name: "output.weight"),
            Self.matrix(.f32, name: "output_norm.weight"),
        ])
        try payload.write(to: file)
        try payload.write(to: root.appending(component: "other.gguf"))
        let inspector = ModelInspector()
        let ambiguous = await inspector.inspect(modelIdOrPath: root.path)
        #expect(!ambiguous.intact)
        #expect(ambiguous.errors.contains { $0.contains("multiple GGUF") })
        let selected = await inspector.inspect(modelIdOrPath: file.path)
        #expect(selected.intact)
        #expect(selected.detectedBitWidth == 4)
        #expect(selected.bitWidthDescription.contains("mixed"))
        #expect(selected.bitWidthDescription.contains("bpw"))
    }

    @Test("A GGUF must not hide a broken native checkpoint, escape its directory, or represent a partial split")
    func precedence() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("mixed-native")
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appending(component: "model")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        let file = folder.appending(component: "weights.gguf")
        let valid = try GGUFWriterCore.encode(tensors: [Self.matrix(.q4K)])
        try valid.write(to: file)
        try Data().write(to: folder.appending(component: "model.safetensors"))
        let inspector = ModelInspector()
        let report = await inspector.inspect(modelIdOrPath: folder.path)
        #expect(!report.intact)
        #expect(report.shardFiles.map(\.name) == ["model.safetensors"])
        let link = root.appending(component: "outside.gguf")
        try valid.write(to: link)
        let escaped = folder.appending(component: "escape.gguf")
        try FileManager.default.createSymbolicLink(at: escaped, withDestinationURL: link)
        #expect(!(await inspector.inspect(modelIdOrPath: escaped.path)).intact)
        let partial = root.appending(component: "part-00001-of-00002.gguf")
        try valid.write(to: partial)
        #expect(!(await inspector.inspect(modelIdOrPath: partial.path)).intact)
        let split = try GGUFWriterCore.encode(metadata: [("split.count", .uint(2))], tensors: [Self.matrix(.q4K)])
        try split.write(to: file)
        #expect(!(await inspector.inspect(modelIdOrPath: file.path)).intact)
    }

    @Test("Reject invalid block geometry, truncation and overlapping payloads")
    func malformed() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("malformed-gguf")
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(component: "model.gguf")
        let inspector = ModelInspector()
        let payload = try GGUFWriterCore.encode(tensors: [
            Self.matrix(.q4K), Self.matrix(.q4K, name: "output.weight"),
        ])
        let end = try #require(payload.range(of: Data("output.weight".utf8))).upperBound
        var overlap = payload
        overlap.replaceSubrange((end + 24) ..< (end + 32), with: Data(count: 8))
        var invalidRow = payload
        invalidRow.replaceSubrange((end + 4) ..< (end + 12), with: [128, 0, 0, 0, 0, 0, 0, 0])
        for bytes in [Data(payload.dropLast()), overlap, invalidRow] {
            try bytes.write(to: file)
            let report = await inspector.inspect(modelIdOrPath: file.path)
            #expect(!report.intact)
            #expect(!report.errors.isEmpty)
            #expect(report.detectedBitWidth == 0)
        }
    }

    @Test("An explicit GGUF verifies its own digest independently of its siblings")
    func verification() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("digest")
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(component: "only.gguf")
        try GGUFWriterCore.encode(tensors: [Self.matrix(.q4K)]).write(to: file)
        try Data().write(to: root.appending(component: "sibling.json"))
        try HubSidecar.write(String(repeating: "0", count: 64), for: file)
        let report = await ModelInspector().inspect(modelIdOrPath: file.path, verifyingWith: HuggingFaceHub())
        #expect(!report.intact)
        #expect(report.shardFiles.map(\.valid) == [false])
        #expect(report.files == [.init(name: "only.gguf", verified: .mismatch)])
        #expect(report.errors == ["Digest mismatch: only.gguf"])
    }
}

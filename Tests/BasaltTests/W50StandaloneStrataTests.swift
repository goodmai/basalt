import BasaltInference
import Foundation
import MLX
import Testing
@testable import BasaltCore

@Suite("Standalone .strata inspection (#1847)")
struct W50StandaloneStrataTests {
    private static func matrix(
        name: String = "q_proj", format: String = "S3_K", shape: [Int] = [1, 256], offset: Int = 0, bytes: Int = 102
    ) -> StrataSKTrunkTensorDescriptor {
        .init(name: name, format: format, shape: shape, offset: offset, bytes: bytes)
    }

    @Test("Direct file and directory use the same validated SK and dense payload", arguments: StrataSKSuperblockFormat.allCases)
    func directAndFolder(format: StrataSKSuperblockFormat) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("inspect-strata")
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(component: "model.STRATA")
        let bytes = format.superblockBytes
        let tensors = [
            Self.matrix(format: format.rawValue, bytes: bytes),
            Self.matrix(name: "norm", format: "BF16", shape: [2], offset: bytes, bytes: 4),
        ]
        let trunk = Data(count: bytes + 4)
        try StrataSKContainerFile.write(manifest: .init(trunkTensors: tensors), trunkData: trunk, to: file)
        let loaded = try StrataSKContainerFile.read(from: file)
        #expect(loaded.trunkData == trunk)
        let size = try Data(contentsOf: file).count
        let inspector = ModelInspector()
        for path in [file.path, root.path] {
            let report = await inspector.inspect(modelIdOrPath: path)
            #expect(report.intact)
            #expect(report.detectedBitWidth == format.nominalBits)
            #expect(report.totalSizeBytes == Int64(size))
            #expect(report.totalShards == 1)
            #expect(report.tensorDtype.contains(format.rawValue))
            #expect(report.tensorDtype.contains("BF16"))
            #expect(report.quantizationMode == "strata-sk")
        }
    }

    @Test("Invalid SK geometry, width, overlap and overflow fail before decode")
    func malformedTrunk() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("inspect-strata-invalid")
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(component: "model.strata")
        let inspector = ModelInspector()
        let invalid = [
            [Self.matrix(offset: Int.max)],
            [Self.matrix(shape: [Int.max, 256])],
            [Self.matrix(shape: [2, 128])],
            [Self.matrix(format: "S8_K")],
            [Self.matrix(format: "UNKNOWN")],
            [Self.matrix(format: "F32", shape: [1])],
            [Self.matrix(), Self.matrix(offset: 102)],
            [Self.matrix(), Self.matrix(name: "second", offset: 1)],
        ]
        for group in invalid {
            try StrataSKContainerFile.write(manifest: .init(trunkTensors: group), trunkData: Data(count: 204), to: file)
            let report = await inspector.inspect(modelIdOrPath: root.path)
            #expect(!report.intact)
            #expect(!report.errors.isEmpty)
            #expect(throws: BasaltError.self) { try StrataSKContainerFile.read(from: file) }
        }
    }

    @Test("Reject invalid section IDs, aliased sections, corrupt bytes and truncated data")
    func invalidSections() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("inspect-strata-table")
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(component: "model.strata")
        try StrataSKContainerFile.write(manifest: .init(trunkTensors: [Self.matrix()]), trunkData: Data(count: 102), to: file)
        let data = try Data(contentsOf: file)
        let inspector = ModelInspector()
        for index in [0x20 + 48, 0x20 + 64, 4096, data.count - 1] {
            var broken = data
            broken[index] ^= 1
            try broken.write(to: file)
            let report = await inspector.inspect(modelIdOrPath: file.path)
            #expect(!report.intact)
        }
        try data.dropLast().write(to: file)
        let report = await inspector.inspect(modelIdOrPath: file.path)
        #expect(!report.intact)
    }

    @Test("Reject ambiguous folders and out-of-root links")
    func ambiguousAndOutside() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("inspect-strata-dir")
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appending(component: "snapshot")
        let first = folder.appending(component: "model.strata")
        let second = folder.appending(component: "other.strata")
        let outside = root.appending(component: "outside.strata")
        try StrataSKContainerFile.write(manifest: .init(trunkTensors: [Self.matrix()]), trunkData: Data(count: 102), to: first)
        try FileManager.default.copyItem(at: first, to: outside)
        try FileManager.default.createSymbolicLink(at: second, withDestinationURL: outside)
        let inspector = ModelInspector()
        let ambiguous = await inspector.inspect(modelIdOrPath: folder.path)
        let escaped = await inspector.inspect(modelIdOrPath: second.path)
        let direct = await inspector.inspect(modelIdOrPath: first.path)
        #expect(!ambiguous.intact)
        #expect(!escaped.intact)
        #expect(direct.intact)
    }

    @Test("The converter's U16 payload survives a CPU read without signed or float casts")
    func uint16Payload() throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("inspect-strata-u16")
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(component: "model.strata")
        let descriptor = Self.matrix(format: "U16", shape: [3], bytes: 6)
        try StrataSKContainerFile.write(
            manifest: .init(trunkTensors: [descriptor]), trunkData: Data([1, 0, 0, 128, 255, 255]), to: file
        )
        let loaded = try StrataSKContainerFile.read(from: file)
        try Device.withDefaultDevice(.cpu) {
            let array = try loaded.decodeTrunkArray(named: descriptor.name, useMetal: false)
            #expect(array.dtype == .uint16)
            #expect(array.asArray(UInt16.self) == [1, 32768, 65535])
        }
    }

    @Test("Sidecar manifests must stay inside the checkpoint")
    func sidecarContainment() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("inspect-strata-s0")
        defer { try? FileManager.default.removeItem(at: root) }
        let folder = root.appending(component: "snapshot")
        let file = folder.appending(component: "model.strata")
        let sidecar = folder.appending(component: "model.strata.manifest.json")
        let outside = root.appending(component: "outside.json")
        let manifest = StrataSKManifest(trunkTensors: [Self.matrix()])
        try StrataSKContainerFile.write(manifest: manifest, trunkData: Data(count: 102), to: file)
        var data = try Data(contentsOf: file)
        data[0x20 + 8 ..< 0x20 + 48] = Data(count: 40)
        try data.write(to: file)
        try JSONEncoder().encode(manifest).write(to: outside)
        try FileManager.default.createSymbolicLink(at: sidecar, withDestinationURL: outside)
        let inspector = ModelInspector()
        let escaped = await inspector.inspect(modelIdOrPath: folder.path)
        #expect(!escaped.intact)
        try FileManager.default.removeItem(at: sidecar)
        try FileManager.default.copyItem(at: outside, to: sidecar)
        let contained = await inspector.inspect(modelIdOrPath: folder.path)
        #expect(contained.intact)
    }
}

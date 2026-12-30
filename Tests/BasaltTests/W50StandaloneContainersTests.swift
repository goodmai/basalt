import Foundation
import Testing
@testable import BasaltCore

@Suite("Neutrino-2 container inspection (#1847)")
struct W50StandaloneContainersTests {
    private static func bytes(_ kind: Neutrino2ContainerKind, count: Int = 32) -> Data {
        W50NativePackedInspectionTests.makeNeutrinoContainer(
            kind: kind, version: 1, tensors: [("proj", "f16", [4, 4], Data(count: count))]
        ).fullData
    }

    @Test("An individual primary or draft reports its real container", arguments: Neutrino2ContainerKind.allCases)
    func direct(kind: Neutrino2ContainerKind) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("neutrino")
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appending(component: "only.weights")
        let bytes = Self.bytes(kind)
        try bytes.write(to: file)
        try Data().write(to: root.appending(component: "extra.weights"))
        let report = await ModelInspector().inspect(modelIdOrPath: file.path, verifyingWith: HuggingFaceHub())
        #expect(report.intact)
        #expect(report.totalSizeBytes == Int64(bytes.count))
        #expect(report.detectedBitWidth == 2)
        #expect(report.bitWidthDescription.contains(kind.rawValue))
        #expect(report.tensorDtype == kind.rawValue)
        #expect(report.files?.map(\.name) == ["only.weights"])
    }

    @Test("A directory requires the target and checks the optional draft including its digest")
    func directory() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("neutrino")
        defer { try? FileManager.default.removeItem(at: root) }
        let primary = root.appending(component: NeutrinoModelDetectionCore.canonicalWeightsFilename)
        let draft = root.appending(component: NeutrinoModelDetectionCore.canonicalDraftFilename)
        let inspector = ModelInspector()
        let main = Self.bytes(.fv51Mac1)
        let head = Self.bytes(.feag3M01)
        try head.write(to: draft)
        #expect(!(await inspector.inspect(modelIdOrPath: root.path)).intact)
        try main.write(to: primary)
        let report = await inspector.inspect(modelIdOrPath: root.path)
        #expect(report.intact)
        #expect(report.totalShards == 2)
        #expect(report.totalSizeBytes == Int64(main.count + head.count))
        #expect(report.bitWidthDescription.contains("1.45-bit"))
        #expect(report.bitWidthDescription.contains("FEAG3M01"))
        #expect(report.quantizationMode == "neutrino2")
        try HubSidecar.write(String(repeating: "0", count: 64), for: draft)
        let corrupt = await inspector.inspect(modelIdOrPath: root.path, verifyingWith: HuggingFaceHub())
        #expect(!corrupt.intact)
        #expect(corrupt.shardFiles.filter { !$0.valid }.map(\.name) == [draft.lastPathComponent])
        try Self.bytes(.feag3M01, count: 30).write(to: draft)
        #expect(!(await inspector.inspect(modelIdOrPath: root.path)).intact)
        try head.dropLast().write(to: draft)
        #expect(!(await inspector.inspect(modelIdOrPath: root.path)).intact)
    }

    @Test("A .weights link outside the snapshot is refused and a native checkpoint has priority")
    func precedence() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("neutrino")
        defer { try? FileManager.default.removeItem(at: root) }
        let sub = root.appending(component: "sub")
        try FileManager.default.createDirectory(at: sub, withIntermediateDirectories: false)
        let primary = root.appending(component: "primary.weights")
        let link = sub.appending(component: "linked.weights")
        try Self.bytes(.fv51Mac1).write(to: primary)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: primary)
        let inspector = ModelInspector()
        #expect(!(await inspector.inspect(modelIdOrPath: link.path)).intact)
        #expect(!(await inspector.inspect(modelIdOrPath: sub.path)).intact)
        try Data().write(to: root.appending(component: "model.safetensors"))
        let report = await inspector.inspect(modelIdOrPath: root.path)
        #expect(!report.intact)
        #expect(report.shardFiles.map(\.name) == ["model.safetensors"])
    }
}

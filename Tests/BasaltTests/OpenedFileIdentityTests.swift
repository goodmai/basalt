import Darwin
import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Opened file identity and byte counts (#1644)")
struct OpenedFileIdentityTests {
    private let files = FileManager.default
    private let limit = 1_048_576

    private func fixture() throws -> URL {
        let directory = files.temporaryDirectory.appending(component: "input-\(UUID().uuidString)")
        try files.createDirectory(at: directory, withIntermediateDirectories: false)
        return directory
    }

    @Test func promptCapAppliesToTheTarget() async throws {
        let root = try fixture()
        defer { try? files.removeItem(at: root) }
        let source = root.appending(component: "source.txt")
        let ref = root.appending(component: "ref.txt")
        var data = Data(repeating: 65, count: limit)
        try data.write(to: source)
        try files.createSymbolicLink(at: ref, withDestinationURL: source)
        let actual = try await PromptContextBuilder.build(prompt: "read @\(ref.path)")
        #expect(actual.contains(String(repeating: "A", count: limit)))
        data.append(66)
        try data.write(to: source)
        await #expect(throws: BasaltError.self) {
            _ = try await PromptContextBuilder.build(prompt: "read @\(ref.path)")
        }
    }

    @Test(arguments: [12, 1_048_576, 2_097_153])
    func fingerprintFollowsTheAdmittedDescriptor(count: Int) throws {
        let root = try fixture()
        defer { try? files.removeItem(at: root) }
        let source = root.appending(component: "data.bin")
        let ref = root.appending(component: "ref.bin")
        var bytes = Data(repeating: 1, count: count)
        try bytes.write(to: source)
        try files.createSymbolicLink(at: ref, withDestinationURL: source)
        let direct = try SessionHandoverFingerprint.sampleFileDigest(at: source)
        let linked = try SessionHandoverFingerprint.sampleFileDigest(at: ref)
        #expect(direct.hasPrefix("\(count):"))
        #expect(linked == direct)
        bytes[count - 1] = 2
        try bytes.write(to: source)
        let different = try SessionHandoverFingerprint.sampleFileDigest(at: ref)
        #expect(different != linked)
    }

    private func manifest(at root: URL) throws -> URL {
        let shard = "chunk.safetensors"
        let progress = PVMACaQShardProgress(
            schemaVersion: 1, arch: .qwen4Exp, bits: 4, groupSize: 64, hadamardBlock: 64,
            completedShards: [shard], completedTensors: ["w"], shardFiles: [shard],
            weightMap: ["w": shard], layerSQNR: [:], status: .completed
        )
        try JSONEncoder().encode(progress).write(to: root.appending(component: "progress.json"))
        return root.appending(component: shard)
    }

    @Test func completedShardMustBeReadableAndNonempty() throws {
        let root = try fixture()
        defer { try? files.removeItem(at: root) }
        let shard = try manifest(at: root)
        let target = root.appending(component: "link-target")
        #expect(throws: BasaltError.self) { _ = try PVMACaQShardProgress.validateRestartability(in: root) }
        try files.createDirectory(at: shard, withIntermediateDirectories: false)
        #expect(throws: BasaltError.self) { _ = try PVMACaQShardProgress.validateRestartability(in: root) }
        try files.removeItem(at: shard)
        try files.createSymbolicLink(at: shard, withDestinationURL: target)
        #expect(throws: BasaltError.self) { _ = try PVMACaQShardProgress.validateRestartability(in: root) }
        try Data().write(to: target)
        #expect(throws: BasaltError.self) { _ = try PVMACaQShardProgress.validateRestartability(in: root) }
        try Data([42]).write(to: target)
        let resumed = try PVMACaQShardProgress.validateRestartability(in: root)
        #expect(resumed.completedShards == [shard.lastPathComponent])
    }
}

extension OpenedFileIdentityTests {
    @Test func nonregularMetadataReadsReturnBeforeWaiting() async throws {
        let root = try fixture()
        defer { try? files.removeItem(at: root) }
        let shard = try manifest(at: root)
        try #require(mkfifo(shard.path, 0o600) == 0)
        await #expect(throws: BasaltError.self) {
            _ = try await PromptContextBuilder.build(prompt: "read @\(shard.path)")
        }
        #expect(throws: BasaltError.self) { _ = try SessionHandoverFingerprint.sampleFileDigest(at: shard) }
        #expect(throws: BasaltError.self) { _ = try PVMACaQShardProgress.validateRestartability(in: root) }
        let progress = root.appending(component: "progress.json")
        try files.removeItem(at: progress)
        try #require(mkfifo(progress.path, 0o600) == 0)
        #expect(throws: BasaltError.self) { _ = try PVMACaQShardProgress.validateRestartability(in: root) }
    }

    @Test func emptySampleIsStableAndInvalidTextCannotBeInjected() async throws {
        let root = try fixture()
        defer { try? files.removeItem(at: root) }
        let input = root.appending(component: "text")
        try Data().write(to: input)
        let digest = try SessionHandoverFingerprint.sampleFileDigest(at: input)
        #expect(digest == "0:af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc")
        try Data([0xff]).write(to: input)
        await #expect(throws: BasaltError.self) {
            _ = try await PromptContextBuilder.build(prompt: "read @\(input.path)")
        }
    }
}

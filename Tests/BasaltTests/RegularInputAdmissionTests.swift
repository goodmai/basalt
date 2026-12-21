import ArgumentParser
import Darwin
import Foundation
import Metal
import Testing
@testable import BasaltBench
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltHarness
@testable import BasaltInference

@Suite("Regular-file admission before waiting for input (#1643)")
struct RegularInputAdmissionTests {
    private let files = FileManager.default

    private func fixture() throws -> URL {
        let directory = files.temporaryDirectory.appending(component: "regular-\(UUID().uuidString)")
        try files.createDirectory(at: directory, withIntermediateDirectories: false)
        return directory
    }

    @Test(arguments: [false, true])
    func nonregularInputsAreRejected(link: Bool) throws {
        let directory = try fixture()
        defer { try? files.removeItem(at: directory) }
        let target = directory.appending(component: "original")
        try Data([1, 2, 3]).write(to: target)
        let input = directory.appending(component: "input.wav")
        if link {
            try files.createSymbolicLink(at: input, withDestinationURL: target)
        } else {
            try #require(mkfifo(input.path, 0o600) == 0)
        }
        #expect(throws: (any Error).self) {
            _ = try ServeCommand.parse(["--reasoning-monitor-policy", input.path])
        }
        #expect(throws: BasaltError.self) { _ = try XrayVLMAttrCommand.readImageFile(at: input.path) }
        #expect(throws: BasaltError.self) { _ = try ReferenceAudioConditioner.loadWaveform(at: input.path) }
        #expect(throws: HarnessLibraryError.self) { _ = try HarnessExperienceLibrary.readRegularFileNoFollow(at: input) }
        #expect(!GPULock.removeFreeFile(input.path))
        #expect(PosixIO.lockOwner(path: input.path) == nil)
        #expect(try Data(contentsOf: target) == Data([1, 2, 3]))
        #expect(PosixIO.lstat(path: input.path) != nil)
    }

    @Test func mappingRejectsPipeBeforeAllocatingBuffers() throws {
        let directory = try fixture()
        defer { try? files.removeItem(at: directory) }
        let input = directory.appending(component: "mapped")
        try #require(mkfifo(input.path, 0o600) == 0)
        let device = try #require(MTLCreateSystemDefaultDevice())
        #expect(throws: BasaltError.self) {
            _ = try OverlappingMetalBufferSet(device: device, mappingFileAt: input, maxTensorSpanBytes: 16)
        }
    }

    @Test func lockGuardsDoNotReclaimAmbiguousOwners() throws {
        let directory = try fixture()
        defer { try? files.removeItem(at: directory) }
        let lock = directory.appending(component: "test.lock")
        let guardFile = lock.path + ".reclaim"
        let owner = lock.appending(component: "owner")
        let marker = lock.appending(component: ".flock")
        try files.createDirectory(at: lock, withIntermediateDirectories: false)
        try Data().write(to: marker)
        try #require(mkfifo(guardFile, 0o600) == 0)
        #expect(try GPULock.claim(lock.path, pid: getpid()) == .busy(owner: nil))
        try files.removeItem(atPath: guardFile)
        try #require(mkfifo(owner.path, 0o600) == 0)
        #expect(try GPULock.claim(lock.path, pid: getpid()) == .busy(owner: nil))
        #expect(!GPULock.release(lock.path, pid: getpid()))
        try files.removeItem(at: owner)
        try Data(repeating: 49, count: 129).write(to: owner)
        #expect(try GPULock.claim(lock.path, pid: getpid()) == .busy(owner: nil))
        #expect(PosixIO.isRegularFile(path: marker.path))
        #expect(try Data(contentsOf: owner).count == 129)
    }

    @Test func regularAndAbsentEntriesRetainTheirSemantics() throws {
        let directory = try fixture()
        defer { try? files.removeItem(at: directory) }
        let url = directory.appending(component: "entry")
        #expect(try HarnessExperienceLibrary.readRegularFileNoFollow(at: url) == nil)
        let data = Data(" 1234\n".utf8)
        try data.write(to: url)
        #expect(try HarnessExperienceLibrary.readRegularFileNoFollow(at: url) == data)
        #expect(PosixIO.lockOwner(path: url.path) == "1234")
        let policy = try JSONEncoder().encode(ReasoningMonitorPolicy(enabled: true))
        try policy.write(to: url)
        _ = try ServeCommand.parse(["--reasoning-monitor-policy", url.path])
    }

    @Test func importLockRejectsPipesAndReleasesOnCancellation() async throws {
        let directory = try fixture()
        defer { try? files.removeItem(at: directory) }
        let path = directory.appending(component: "admission")
        try #require(mkfifo(path.path, 0o600) == 0)
        await #expect(throws: BasaltError.self) {
            _ = try await ModelOptAutoImport.exclusiveLock(path)
        }
        try files.removeItem(at: path)
        let owner = try await ModelOptAutoImport.exclusiveLock(path)
        let waiter = Task {
            let item = try await ModelOptAutoImport.exclusiveLock(path)
            item.close()
        }
        waiter.cancel()
        await #expect(throws: CancellationError.self) { try await waiter.value }
        owner.close()
        let next = try await ModelOptAutoImport.exclusiveLock(path)
        next.close()
    }
}

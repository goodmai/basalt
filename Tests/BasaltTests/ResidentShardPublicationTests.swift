import BasaltCore
import Darwin
import Foundation
import Testing
@testable import BasaltInference

@Suite("Resident PLE shard publication (#1641)")
struct ResidentShardPublicationTests {
    enum Target: CaseIterable, Sendable {
        case source, sourceThroughSymlink, hardLink, directory, symlink, dangling, fifo
    }

    private let files = FileManager.default
    private let pleKey = "model.ple.ple_embedding.ngram_embedding.shards.0.weight"

    private func fixture() throws -> URL {
        let header = [
            pleKey: ["dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]],
            "ordinary.weight": ["dtype": "F32", "shape": [1, 1], "data_offsets": [4, 8]]
        ] as [String: [String: Any]]
        let raw = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var bytes = withUnsafeBytes(of: UInt64(raw.count).littleEndian) { Data($0) }
        bytes.append(raw)
        bytes.append(contentsOf: [0, 0, 128, 63, 0, 0, 0, 64])
        let directory = files.temporaryDirectory.appending(component: "ple-publish-\(UUID().uuidString)")
        try files.createDirectory(at: directory, withIntermediateDirectories: false)
        do {
            try bytes.write(to: directory.appending(component: "source.safetensors"))
            return directory
        } catch {
            try? files.removeItem(at: directory)
            throw error
        }
    }

    @Test(arguments: Target.allCases)
    func preservesExistingObjects(target: Target) throws {
        let directory = try fixture()
        defer { try? files.removeItem(at: directory) }
        let stored = directory.appending(component: "source.safetensors")
        let bytes = try Data(contentsOf: stored)
        var source = stored
        var output = directory.appending(component: "out.safetensors")
        let marker = output.appending(component: "marker")
        switch target {
        case .source: output = source
        case .sourceThroughSymlink:
            source = directory.appending(component: "ref")
            try files.createSymbolicLink(at: source, withDestinationURL: stored)
            output = stored
        case .hardLink: try files.linkItem(at: stored, to: output)
        case .directory:
            try files.createDirectory(at: output, withIntermediateDirectories: false)
            try bytes.write(to: marker)
        case .symlink: try files.createSymbolicLink(at: output, withDestinationURL: stored)
        case .dangling: try files.createSymbolicLink(atPath: output.path, withDestinationPath: "absent")
        case .fifo: try #require(mkfifo(output.path, 0o600) == 0)
        }
        let original = try #require(PosixIO.lstat(path: output.path))
        let names = try files.contentsOfDirectory(atPath: directory.path).sorted()
        #expect(throws: BasaltError.self) {
            _ = try NGramRowStore.writeResidentShardDroppingPLE(from: source, to: output)
        }
        #expect(try files.contentsOfDirectory(atPath: directory.path).sorted() == names)
        let current = try #require(PosixIO.lstat(path: output.path))
        #expect(current.st_ino == original.st_ino)
        #expect(current.st_mode == original.st_mode)
        #expect(try Data(contentsOf: stored) == bytes)
        if target == .directory { #expect(try Data(contentsOf: marker) == bytes) }
    }

    @Test func replacesOnlyTheSeparateOutput() throws {
        let directory = try fixture()
        defer { try? files.removeItem(at: directory) }
        let stored = directory.appending(component: "source.safetensors")
        let source = directory.appending(component: "ref")
        let output = directory.appending(component: "resident.safetensors")
        try files.createSymbolicLink(at: source, withDestinationURL: stored)
        try files.setAttributes([.posixPermissions: 0o444], ofItemAtPath: stored.path)
        let bytes = try Data(contentsOf: source)
        try Data("previous".utf8).write(to: output)
        let previous = try FileHandle(forReadingFrom: output)
        defer { try? previous.close() }
        let dropped = try NGramRowStore.writeResidentShardDroppingPLE(from: source, to: output)
        #expect(dropped == [pleKey])
        #expect(try previous.readToEnd() == Data("previous".utf8))
        #expect(try Data(contentsOf: source) == bytes)
        let result = try Data(contentsOf: output)
        #expect(result.count == bytes.count)
        #expect(result.prefix(8) == bytes.prefix(8))
        #expect(result.suffix(8) == bytes.suffix(8))
        let header = try JSONSerialization.jsonObject(with: Data(result.dropFirst(8).dropLast(8)))
        let keys = try #require(header as? [String: Any])
        #expect(Set(keys.keys) == ["ordinary.weight"])
        let info = try #require(PosixIO.lstat(path: output.path))
        #expect(info.st_mode & 0o777 == 0o600)
        #expect(try files.contentsOfDirectory(atPath: directory.path).count == 3)
    }
}

extension ResidentShardPublicationTests {
    enum Interruption: CaseIterable, Sendable {
        case changeSource, truncateSource, changeOutput, createOutput, redirectOutput
    }

    @Test(arguments: Interruption.allCases)
    func preservesConcurrentChanges(interruption: Interruption) throws {
        let directory = try fixture()
        defer { try? files.removeItem(at: directory) }
        let source = directory.appending(component: "source.safetensors")
        let output = directory.appending(component: "out.safetensors")
        if interruption != .createOutput { try Data("prior".utf8).write(to: output) }
        let operation = try ResidentShardPublication(from: source, to: output)
        switch interruption {
        case .changeSource:
            let handle = try FileHandle(forWritingTo: source)
            let size = try handle.seekToEnd()
            try handle.seek(toOffset: size - 1)
            try handle.write(contentsOf: Data([65]))
            try handle.close()
            try files.setAttributes([.modificationDate: Date(timeIntervalSince1970: 1)], ofItemAtPath: source.path)
        case .truncateSource:
            let handle = try FileHandle(forWritingTo: source)
            try handle.truncate(atOffset: 8)
            try handle.close()
        case .createOutput, .changeOutput:
            try Data("concurrent".utf8).write(to: output, options: .atomic)
        case .redirectOutput:
            try files.removeItem(at: output)
            try files.createSymbolicLink(at: output, withDestinationURL: source)
        }
        let before = try Data(contentsOf: output)
        let identity = try #require(PosixIO.lstat(path: output.path))
        do {
            _ = try operation.publish()
            Issue.record("Publication accepted a changed input or output")
        } catch {
            #expect(try Data(contentsOf: output) == before)
            let after = try #require(PosixIO.lstat(path: output.path))
            #expect(after.st_ino == identity.st_ino)
            #expect(try files.contentsOfDirectory(atPath: directory.path).count == 2)
        }
    }

    @Test func rejectsBadInputsAndDirectoryHintsBeforePublication() throws {
        let directory = try fixture()
        defer { try? files.removeItem(at: directory) }
        let source = directory.appending(component: "source.safetensors")
        let output = directory.appending(component: "out.safetensors")
        let hint = directory.appending(component: "missing", directoryHint: .isDirectory)
        #expect(throws: BasaltError.self) {
            _ = try NGramRowStore.writeResidentShardDroppingPLE(from: source, to: hint)
        }
        let input = directory.appending(component: "invalid")
        let previous = Data("prior".utf8)
        try previous.write(to: output)
        let valid = try Data(contentsOf: source)
        for data in [Data(), valid.prefix(8), valid.dropLast()] {
            try data.write(to: input)
            #expect(throws: BasaltError.self) {
                _ = try NGramRowStore.writeResidentShardDroppingPLE(from: input, to: output)
            }
        }
        try files.removeItem(at: input)
        try #require(mkfifo(input.path, 0o600) == 0)
        #expect(throws: BasaltError.self) {
            _ = try NGramRowStore.writeResidentShardDroppingPLE(from: input, to: output)
        }
        #expect(try Data(contentsOf: output) == previous)
        #expect(try files.contentsOfDirectory(atPath: directory.path).count == 3)
    }

    @Test func fallbackCopiesAllBytesFromAnAlreadyReadDescriptor() throws {
        let directory = try fixture()
        defer { try? files.removeItem(at: directory) }
        let source = directory.appending(component: "source.safetensors")
        let original = try Data(contentsOf: source)
        let input = try PosixIO.openRegularReadOnly(path: source.path)
        let folder = try PosixIO.openDirectory(path: directory.path, allowSymlinks: true)
        let result = Darwin.lseek(input.rawValue, 8, SEEK_SET)
        try #require(result == 8)
        let copy = try ResidentShardPublication.copyData(from: input, into: folder, name: "payload")
        let info = try copy.stat()
        #expect(info.st_mode & 0o777 == 0o600)
        #expect(try Data(contentsOf: directory.appending(component: "payload")) == original)
        do {
            _ = try ResidentShardPublication.copyData(from: input, into: folder, name: "payload")
            Issue.record("Fallback replaced a preexisting stage")
        } catch {
            #expect(try Data(contentsOf: directory.appending(component: "payload")) == original)
        }
    }

    @Test func createsANewFileFromTheOriginalOpenInput() throws {
        let directory = try fixture()
        defer { try? files.removeItem(at: directory) }
        let source = directory.appending(component: "source.safetensors")
        let ref = directory.appending(component: "ref")
        let other = directory.appending(component: "other")
        let output = directory.appending(component: "out.safetensors")
        let bytes = try Data(contentsOf: source)
        try Data("other".utf8).write(to: other)
        try files.createSymbolicLink(at: ref, withDestinationURL: source)
        let operation = try ResidentShardPublication(from: ref, to: output)
        try files.removeItem(at: ref)
        try files.createSymbolicLink(at: ref, withDestinationURL: other)
        let keys = try operation.publish()
        #expect(keys == [pleKey])
        let result = try Data(contentsOf: output)
        #expect(result.suffix(8) == bytes.suffix(8))
        #expect(try Data(contentsOf: source) == bytes)
        #expect(try Data(contentsOf: ref) == Data("other".utf8))
        #expect(try files.contentsOfDirectory(atPath: directory.path).count == 4)
    }
}

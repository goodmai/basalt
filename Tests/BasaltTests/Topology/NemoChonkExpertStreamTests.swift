import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Nano sparse expert streaming", TrainingScratch())
struct NemoChonkExpertStreamTests {
    private typealias Entry = TopologyTestFixtures.Entry
    private typealias Stream = NemoChonkExpertStream
    private static let mxBytes = 3_342_336
    private static let pvBytes = 2_762_240

    private func tensors(_ id: Int, layer: String = "layers.12", pv: Bool = false) -> [Entry] {
        var entries: [Entry] = []
        for (name, rows, cols) in [("w1", 4096, 768), ("w2", 768, 4096)] {
            let prefix = "\(layer).experts.\(id).\(name)."
            if pv {
                entries.append(Entry(name: prefix + "weight", dtype: "U32", shape: [rows, cols * 3 / 32], byteLength: 1_179_648))
                for suffix in ["scales", "biases"] {
                    entries.append(Entry(name: prefix + suffix, dtype: "BF16", shape: [rows, cols / 64], byteLength: 98_304))
                }
                entries.append(Entry(name: prefix + "pre_scale", dtype: "BF16", shape: [cols], byteLength: cols * 2))
            } else {
                entries.append(Entry(name: prefix + "weight", dtype: "U8", shape: [rows, cols / 2], byteLength: 1_572_864))
                entries.append(Entry(name: prefix + "weight_scale", dtype: "U8", shape: [rows, cols / 32], byteLength: 98_304))
            }
        }
        return entries
    }

    private func shard(_ entries: [Entry], at url: URL) throws {
        let size = Int64(entries.reduce(65_536) { $0 + $1.byteLength })
        try TopologyTestFixtures.writeSafetensors(to: url, entries: entries, sparseTotalBytes: size)
    }

    private func fixture() throws -> URL {
        let dir = try TrainingScratch.make()
        let rows = tensors(0) + tensors(1) + tensors(511) + tensors(1, layer: "mtp_layers.0")
        try shard(rows, at: dir.appending(component: "model.safetensors"))
        return dir
    }

    @Test
    func orderedLRUAndMTP() async throws {
        let dir = try fixture()
        let source = try NemoChonkExpertSource(directory: dir, sample: .mxFP4)
        var stream = Stream(source: source, cacheBytes: 2 * Self.mxBytes)
        defer { stream.close() }
        let first = try await stream.select(.decoder(12), ids: [1, 0, 1])
        #expect(first.map(\.id) == [1, 0, 1])
        #expect(first[0].tensors.map(\.name) == tensors(1).map(\.name))
        #expect(stream.bytesRead == 2 * Self.mxBytes)
        #expect(stream.residentBytes == 2 * Self.mxBytes)
        _ = try await stream.select(.decoder(12), ids: [511])
        #expect(stream.bytesRead == Self.mxBytes)
        _ = try await stream.select(.decoder(12), ids: [1])
        #expect(stream.bytesRead == 0)
        _ = try await stream.select(.decoder(12), ids: [0])
        #expect(stream.bytesRead == Self.mxBytes)
        let mtp = try await stream.select(.mtp, ids: [1])
        #expect(mtp[0].tensors.map(\.name) == tensors(1, layer: "mtp_layers.0").map(\.name))
        #expect(stream.bytesRead == Self.mxBytes)
        #expect(stream.residentBytes == 2 * Self.mxBytes)
        stream.clear()
        #expect(stream.residentBytes == 0)
        _ = try await stream.select(.mtp, ids: [1])
        #expect(stream.bytesRead == Self.mxBytes)
    }

    @Test
    func atomicRejection() async throws {
        let dir = try fixture()
        let source = try NemoChonkExpertSource(directory: dir, sample: .mxFP4)
        var stream = Stream(source: source, cacheBytes: Self.mxBytes)
        _ = try await stream.select(.decoder(12), ids: [0])
        for route in [[], [-1], [1, 512], [1, 2], Array(repeating: 1, count: 11)] {
            await #expect(throws: BasaltError.self) { try await stream.select(.decoder(12), ids: route) }
        }
        await #expect(throws: BasaltError.self) { try await stream.select(.decoder(0), ids: [0]) }
        #expect(stream.residentBytes == Self.mxBytes)
        #expect(stream.bytesRead == Self.mxBytes)
        _ = try await stream.select(.decoder(12), ids: [0])
        #expect(stream.bytesRead == 0)
        stream.close()
        #expect(stream.residentBytes == 0)
        await #expect(throws: BasaltError.self) { try await stream.select(.decoder(12), ids: [0]) }
    }

    @Test
    func shortBudgetAndCrossShardPV() async throws {
        let dir = try TrainingScratch.make()
        let rows = tensors(0, pv: true)
        try shard(Array(rows.prefix(4)), at: dir.appending(component: "first.safetensors"))
        try shard(Array(rows.suffix(4)), at: dir.appending(component: "next.safetensors"))
        let source = try NemoChonkExpertSource(directory: dir, sample: .pvMACaQ3)
        var stream = Stream(source: source, cacheBytes: Self.pvBytes - 1)
        for _ in 0..<2 {
            let result = try await stream.select(.decoder(12), ids: [0, 0])
            #expect(result.count == 2)
            #expect(result[0].tensors.map(\.name) == rows.map(\.name))
            #expect(stream.bytesRead == Self.pvBytes)
            #expect(stream.residentBytes == 0)
        }
    }

    @Test(arguments: [true, false])
    func changedShard(replace: Bool) async throws {
        let dir = try fixture()
        let url = dir.appending(component: "model.safetensors")
        let source = try NemoChonkExpertSource(directory: dir, sample: .mxFP4)
        var stream = Stream(source: source, cacheBytes: Self.mxBytes)
        _ = try await stream.select(.decoder(12), ids: [0])
        if replace {
            try FileManager.default.moveItem(at: url, to: dir.appending(component: "saved"))
            try shard(tensors(0) + tensors(1) + tensors(511) + tensors(1, layer: "mtp_layers.0"), at: url)
        } else {
            try Data([0]).write(to: url)
        }
        for id in [0, 1] {
            await #expect(throws: BasaltError.self) { try await stream.select(.decoder(12), ids: [id]) }
        }
        #expect(stream.residentBytes == Self.mxBytes)
    }

    @Test
    func malformedShard() async throws {
        let dir = try TrainingScratch.make()
        let url = dir.appending(component: "part.safetensors")
        var rows = tensors(0)
        rows[0] = .init(name: rows[0].name, dtype: "F8_E4M3", shape: rows[0].shape, byteLength: rows[0].byteLength)
        try shard(rows, at: url)
        #expect(throws: BasaltError.self) { try NemoChonkExpertSource(directory: dir, sample: .mxFP4) }
        rows = tensors(0)
        rows.removeLast()
        try shard(rows, at: url)
        let source = try NemoChonkExpertSource(directory: dir, sample: .mxFP4)
        var stream = Stream(source: source, cacheBytes: 0)
        await #expect(throws: BasaltError.self) { try await stream.select(.decoder(12), ids: [0]) }
        #expect(stream.bytesRead == 0)
        #expect(throws: BasaltError.self) { try NemoChonkExpertSource(directory: dir) }
    }

    @Test
    func indexMustMatch() throws {
        let dir = try fixture()
        let index = dir.appending(component: "consolidated.safetensors.index.json")
        let name = "layers.12.experts.0.w1.weight"
        try TopologyTestFixtures.writeJSON(["weight_map": [name: "model.safetensors"]], to: index)
        #expect(throws: BasaltError.self) { try NemoChonkExpertSource(directory: dir, sample: .mxFP4) }
        try TopologyTestFixtures.writeJSON(["weight_map": [name: "elsewhere.safetensors"]], to: index)
        #expect(throws: BasaltError.self) { try NemoChonkExpertSource(directory: dir, sample: .mxFP4) }
        try Data("{}".utf8).write(to: index)
        #expect(throws: BasaltError.self) { try NemoChonkExpertSource(directory: dir, sample: .mxFP4) }
    }

    @Test
    func hubSnapshotValidatesCachedHits() async throws {
        let root = try TrainingScratch.make()
        let repo = root.appending(component: "models--org--nano")
        let blobs = repo.appending(component: "blobs")
        let snapshot = repo.appending(path: "snapshots/abc")
        let fm = FileManager.default
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        try fm.createDirectory(at: snapshot, withIntermediateDirectories: true)
        let blob = blobs.appending(component: "weights")
        try shard(tensors(0), at: blob)
        let outside = root.appending(component: "elsewhere")
        try fm.linkItem(at: blob, to: outside)
        let link = snapshot.appending(component: "model.safetensors")
        try fm.createSymbolicLink(atPath: link.path, withDestinationPath: "../../blobs/weights")
        let source = try NemoChonkExpertSource(directory: snapshot, sample: .mxFP4)
        var stream = Stream(source: source, cacheBytes: Self.mxBytes)
        defer { stream.close() }
        _ = try await stream.select(.decoder(12), ids: [0])
        #expect(stream.bytesRead == Self.mxBytes)
        _ = try await stream.select(.decoder(12), ids: [0])
        #expect(stream.bytesRead == 0)
        try fm.removeItem(at: link)
        try fm.createSymbolicLink(at: link, withDestinationURL: outside)
        await #expect(throws: BasaltError.self) { try await stream.select(.decoder(12), ids: [0]) }
        #expect(stream.residentBytes == Self.mxBytes)
    }

    @Test
    func cancelledSelection() async throws {
        let dir = try fixture()
        let source = try NemoChonkExpertSource(directory: dir, sample: .mxFP4)
        let kept = try await Task {
            var stream = Stream(source: source, cacheBytes: Self.mxBytes)
            _ = try await stream.select(.decoder(12), ids: [0])
            withUnsafeCurrentTask { $0?.cancel() }
            do {
                _ = try await stream.select(.decoder(12), ids: [1])
                return false
            } catch BasaltError.inferenceError("Cancelled") {
                return stream.residentBytes == Self.mxBytes && stream.bytesRead == Self.mxBytes
            }
        }.value
        #expect(kept)
    }
}

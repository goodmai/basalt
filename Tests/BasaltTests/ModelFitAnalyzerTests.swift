import Darwin
import Foundation
import Testing
@testable import BasaltCore

@Suite("ModelFitAnalyzer grid math")
struct ModelFitAnalyzerTests {

    @Test("Quality multiplier per grid width", arguments: [(8, 1.00), (6, 0.98), (4, 0.93), (3, 0.84), (2, 0.68)])
    func qualityMultiplier(bits: Int, expected: Double) {
        #expect(ModelFitAnalyzer.qualityMultiplier(bits: bits) == expected)
    }

    @Test("Fit score is flat to 70% of the budget, then falls, then halves past it")
    func fitScore() {
        #expect(ModelFitAnalyzer.fitScore(ramRatio: 0.5) == 1.0)
        #expect(ModelFitAnalyzer.fitScore(ramRatio: 0.7) == 1.0)
        #expect(abs(ModelFitAnalyzer.fitScore(ramRatio: 1.0) - 0.502) < 1e-12)
        #expect(ModelFitAnalyzer.fitScore(ramRatio: 1.5) == 0.25)
        #expect(ModelFitAnalyzer.fitScore(ramRatio: 3.0) == 0.0)
    }

    @Test(
        "MACaQ pre-scale residency follows the loader byte limit and the expert count",
        arguments: [
            (1856, 2, 128, true), (2688, 2, 128, true), (4096, 2, 128, true), (4097, 2, 128, false),
            (2048, 4, 128, true), (2049, 4, 128, false), (4097, 2, 127, true), (4097, 2, 129, true),
        ]
    )
    func expertPreScaleBytes(columns: Int, itemBytes: Int, rows: Int, resident: Bool) throws {
        let span = rows * columns * itemBytes
        let prefix = "backbone.layers.1.mixer.switch_mlp.fc1."
        let table: [String: Any] = [
            "shape": [rows, columns], "data_offsets": [0, span], "dtype": itemBytes == 4 ? "F32" : "BF16",
        ]
        let weight: [String: Any] = ["shape": [128, 1, 1], "data_offsets": [span, span + 512], "dtype": "U32"]
        let counts = try #require(ModelFitAnalyzer.partitionHeaderEntries(
            [prefix + "pre_scale": table, prefix + "weight": weight], headerLength: 256, fileSize: Int64(776 + span)))
        #expect(counts.expertBytes == (resident ? 0 : Int64(span)) + 512)
        #expect(counts.weightCount == 1)
    }

    @Test("Shared, unpaired and NVFP4 scale tables stay resident while per-expert levels stream")
    func residentScaleTables() throws {
        let prefix = "model.layers.0.mixer.switch_mlp.fc1."
        let span = 128 * 4097 * 2
        let entries: [String: Any] = [
            prefix + "pre_scale": ["shape": [128, 4097], "data_offsets": [0, span]],
            prefix + "levels": ["shape": [128, 4], "data_offsets": [span, span + 1024]],
            "other.switch_mlp.fc2.pre_scale": ["shape": [4097], "data_offsets": [span + 1024, span + 9218]],
            "nv.switch_mlp.fc2.global_scale": ["shape": [128], "data_offsets": [span + 9218, span + 9730]],
        ]
        let counts = try #require(ModelFitAnalyzer.partitionHeaderEntries(
            entries, headerLength: 512, fileSize: Int64(520 + span + 9730)))
        #expect(counts.expertBytes == 1024)
        #expect(counts.weightCount == 0)
    }

    @Test("Resident NVFP4 scalar and one-element scales are excluded from streamed storage", arguments: [[], [1]])
    func unfusedGlobalScale(shape: [Int]) throws {
        let scale = ["shape": shape, "data_offsets": [0, 4]]
        let counts = try #require(ModelFitAnalyzer.partitionHeaderEntries(
            ["layer.experts.1.up_proj.global_scale": scale], headerLength: 128, fileSize: 140))
        #expect(counts.expertBytes == 0)
    }

    @Test("Invalid scale dimensions fail header classification")
    func malformedScaleHeaders() {
        for (key, shape) in [
            ("layer.switch_mlp.fc1.pre_scale", [128, 0]),
            ("layer.switch_mlp.fc1.global_scale", [128, 1]),
            ("layer.switch_mlp.fc2.global_scale", [128, -1]),
            ("layer.experts.0.up_proj.global_scale", [2]),
        ] {
            let scale = ["shape": shape, "data_offsets": [0, 512]]
            let result = ModelFitAnalyzer.partitionHeaderEntries([key: scale], headerLength: 128, fileSize: 648)
            #expect(result == nil)
        }
        #expect(ExpertStreaming.keepsPreScaleResident(bytesPerExpert: 8192))
        #expect(!ExpertStreaming.keepsPreScaleResident(bytesPerExpert: 8193))
    }

    @Test("Weights in MiB from decimal billions with 15% overhead")
    func weightMB() {
        #expect(abs(ModelFitAnalyzer.weightMB(parametersBillions: 7.0, bits: 4) - 3838.539) < 0.001)
        #expect(ModelFitAnalyzer.weightMB(parametersBillions: 7.0, bits: 4) * 2 == ModelFitAnalyzer.weightMB(parametersBillions: 7.0, bits: 8))
    }

    @Test("Input embedding tables, per-layer ones included, stay in the resident weights: neither routed experts nor SSD-streamed rows (#936)")
    func embeddingTablesStayResident() throws {
        let embeddings: [(key: String, shape: [Int], bytes: Int)] = [
            ("language_model.model.embed_tokens.weight", [256, 8], 256 * 8 * 4),
            ("language_model.model.embed_tokens_per_layer.weight", [256, 32], 256 * 32 * 4),
            ("language_model.model.embed_tokens_per_layer.scales", [256, 4], 256 * 4 * 2),
            ("language_model.model.embed_tokens_per_layer.biases", [256, 4], 256 * 4 * 2),
        ]
        let expert = (key: "language_model.model.layers.0.mlp.switch_glu.gate_proj.weight", shape: [4, 16, 8], bytes: 4 * 16 * 8 * 4)
        var entries: [String: Any] = [:]
        var offset = 0
        for tensor in embeddings + [expert] {
            entries[tensor.key] = ["shape": tensor.shape, "data_offsets": [offset, offset + tensor.bytes]] as [String: Any]
            offset += tensor.bytes
        }
        let headerLength = 64
        let fileSize = Int64(8 + headerLength + offset)
        let counts = try #require(ModelFitAnalyzer.partitionHeaderEntries(entries, headerLength: headerLength, fileSize: fileSize))
        #expect(counts.expertBytes == Int64(expert.bytes))
        #expect(counts.ssdResidentBytes == 0)
        #expect(counts.sharedExpertBytes == 0)
        #expect(embeddings.allSatisfy { !ModelFitAnalyzer.isSSDResidentPLEKey($0.key) && !ModelFitAnalyzer.isStackedExpertKey($0.key) })

        let summary = ModelFitAnalyzer.StackedExpertsSummary(
            totalShardBytes: ByteCount(counts.fileSize),
            expertBytes: ByteCount(counts.expertBytes),
            ssdResidentBytes: ByteCount(counts.ssdResidentBytes),
            sharedExpertBytes: ByteCount(counts.sharedExpertBytes))
        let embeddingBytes = Int64(embeddings.reduce(0) { $0 + $1.bytes })
        #expect(summary.residentWeights == ByteCount(fileSize - Int64(expert.bytes)))
        #expect(summary.residentWeights.rawValue >= embeddingBytes)
    }

    @Test(
        "ModelFitAnalyzer.safetensorsShards returns empty for sidecar-only directories (#1584)",
        arguments: ["mtp.safetensors", "model-mtp.safetensors", "mtp-4bit.safetensors", "mtp-8bit.safetensors"]
    )
    func sidecarOnlyDirectoryIsRejected(sidecarName: String) throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "fit-sidecar-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data([0]).write(to: dir.appending(component: sidecarName))
        #expect(ModelFitAnalyzer.safetensorsShards(in: dir).isEmpty)
    }

    @Test("ModelFitAnalyzer.safetensorsShards rejects directory entries and validates safe shard names (#1584)")
    func directoryShardsAndUnsafeNamesAreRejected() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "fit-dirs-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir.appending(component: "model.safetensors"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        #expect(ModelFitAnalyzer.safetensorsShards(in: dir).isEmpty)

        let index: [String: Any] = ["weight_map": ["a.weight": "model.safetensors"]]
        try JSONSerialization.data(withJSONObject: index).write(to: dir.appending(component: "model.safetensors.index.json"))
        #expect(ModelFitAnalyzer.safetensorsShards(in: dir).isEmpty)

        #expect(ModelFitAnalyzer.isSafeShardName("model.safetensors"))
        #expect(ModelFitAnalyzer.isSafeShardName("model-00001-of-00002.safetensors"))
        #expect(!ModelFitAnalyzer.isSafeShardName(""))
        #expect(!ModelFitAnalyzer.isSafeShardName("."))
        #expect(!ModelFitAnalyzer.isSafeShardName(".."))
        #expect(!ModelFitAnalyzer.isSafeShardName("../outside.safetensors"))
        #expect(!ModelFitAnalyzer.isSafeShardName("sub/model.safetensors"))
        #expect(!ModelFitAnalyzer.isSafeShardName("sub\\model.safetensors"))
        #expect(!ModelFitAnalyzer.isSafeShardName("model\0.safetensors"))
    }

    @Test("ModelFitAnalyzer rejects FIFOs, FIFO symlinks, and config/sidecar-only indexes while accepting valid blob symlinks (#1584)")
    func fifoSymlinkAndIndexPrimaryShardGuards() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appending(path: "fit-fifo-1584-\(UUID().uuidString)")
        let blobs = root.appending(path: "blobs")
        let snap = root.appending(path: "snap")
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        try fm.createDirectory(at: snap, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let fifoURL = root.appending(component: "pipe.fifo")
        #expect(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
        let fifoLink = snap.appending(component: "fifo-link")
        try fm.createSymbolicLink(atPath: fifoLink.path, withDestinationPath: fifoURL.path)
        #expect(!ModelFitAnalyzer.isRegularFile(at: fifoURL))
        #expect(!ModelFitAnalyzer.isRegularFile(at: fifoLink))

        let blobShard = blobs.appending(component: "blob-shard")
        try Data([0]).write(to: blobShard)
        let shardLink = snap.appending(component: "model.safetensors")
        try fm.createSymbolicLink(atPath: shardLink.path, withDestinationPath: "../blobs/blob-shard")
        #expect(ModelFitAnalyzer.isRegularFile(at: shardLink))

        let configOnlyDir = root.appending(path: "idx-config-only")
        try fm.createDirectory(at: configOnlyDir, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: configOnlyDir.appending(component: "config.json"))
        try Data(#"{"weight_map":{"a":"config.json"}}"#.utf8)
            .write(to: configOnlyDir.appending(component: "model.safetensors.index.json"))
        #expect(ModelFitAnalyzer.safetensorsShards(in: configOnlyDir).isEmpty)

        let sidecarOnlyDir = root.appending(path: "idx-sidecar-only")
        try fm.createDirectory(at: sidecarOnlyDir, withIntermediateDirectories: true)
        try Data([0]).write(to: sidecarOnlyDir.appending(component: "mtp.safetensors"))
        try Data(#"{"weight_map":{"a":"mtp.safetensors"}}"#.utf8)
            .write(to: sidecarOnlyDir.appending(component: "model.safetensors.index.json"))
        #expect(ModelFitAnalyzer.safetensorsShards(in: sidecarOnlyDir).isEmpty)

        let fifoIndexDir = root.appending(path: "idx-fifo")
        try fm.createDirectory(at: fifoIndexDir, withIntermediateDirectories: true)
        let fifoIndex = fifoIndexDir.appending(component: "model.safetensors.index.json")
        #expect(Darwin.mkfifo(fifoIndex.path, 0o600) == 0)
        #expect(ModelFitAnalyzer.safetensorsShards(in: fifoIndexDir).isEmpty)
    }
}

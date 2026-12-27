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

extension ModelFitAnalyzerTests {
    @Test("TFQ6 stays fully resident with charged experts, residuals and KV at exact capacity")
    func tfqResidentOnly() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let residual = root.appending(component: "model.safetensors")
        try Self.writeMinimalSafetensors(at: residual, entries: [:], payloadBytes: 240)
        let bytes = Int64(try Data(contentsOf: residual).count)
        let dense = root.appending(component: "tfq6-00001.tffp6")
        let experts = root.appending(component: "moe_L01.tffp6")
        try Data(count: 512).write(to: dense)
        try Data(count: 2048).write(to: experts)
        let exact = ByteCount(bytes + 512 + 2048 + 128)
        let fits = ModelFitAnalyzer.classifyDirectory(root, workingSetBudget: exact, kvBytes: ByteCount(128))
        #expect(fits.fitLevel == .marginal && fits.streaming == nil)
        let short = ModelFitAnalyzer.classifyDirectory(root, workingSetBudget: exact, kvBytes: ByteCount(129))
        #expect(short.fitLevel == .tooTight && short.streaming == nil)
        let selected = ModelFitAnalyzer.autoExpertStreaming(
            directory: root, workingSetBudget: exact, explicit: ExpertStreaming())
        #expect(selected == nil)
        let overflow = ModelFitAnalyzer.classifyDirectory(root, workingSetBudget: ByteCount(.max), kvBytes: ByteCount(.max))
        #expect(overflow.fitLevel == .tooTight)
        try Data().write(to: experts)
        #expect(ModelFitAnalyzer.classifyDirectory(root, workingSetBudget: exact).fitLevel == .tooTight)
    }

    private static func writeMinimalSafetensors(at url: URL, entries: [String: Any], payloadBytes: Int) throws {
        let headerData = try JSONSerialization.data(withJSONObject: entries, options: [.sortedKeys])
        var length = UInt64(headerData.count).littleEndian
        var file = Data(bytes: &length, count: 8)
        file.append(headerData)
        file.append(Data(count: payloadBytes))
        try file.write(to: url)
    }

    @Test("ModelFitAnalyzer pairs stacked weight and pre_scale across split shards while keeping truly unpaired pre_scale resident (#1686)")
    func crossShardPreScalePairingParity() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appending(path: "fit-split-1686-\(UUID().uuidString)")
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let preScaleBytes = 8 * 5120 * 2
        let weightBytes = 32
        let prefix = "backbone.layers.1.mixer.switch_mlp.fc1."
        let weightEntry: [String: Any] = ["shape": [8, 1, 1], "data_offsets": [0, weightBytes], "dtype": "U32"]
        let preScaleEntry: [String: Any] = ["shape": [8, 5120], "data_offsets": [0, preScaleBytes], "dtype": "BF16"]
        let preScaleAfterWeight: [String: Any] = ["shape": [8, 5120], "data_offsets": [weightBytes, weightBytes + preScaleBytes], "dtype": "BF16"]
        let cfg = Data(#"{"model_type":"nemotron_h"}"#.utf8)

        let singleDir = root.appending(path: "single")
        try fm.createDirectory(at: singleDir, withIntermediateDirectories: true)
        try cfg.write(to: singleDir.appending(component: "config.json"))
        try Self.writeMinimalSafetensors(
            at: singleDir.appending(component: "model.safetensors"),
            entries: [prefix + "weight": weightEntry, prefix + "pre_scale": preScaleAfterWeight],
            payloadBytes: weightBytes + preScaleBytes
        )
        let singleSummary = try #require(ModelFitAnalyzer.stackedExperts(in: singleDir))
        #expect(singleSummary.expertBytes.rawValue == Int64(weightBytes + preScaleBytes))

        let splitDir = root.appending(path: "split")
        try fm.createDirectory(at: splitDir, withIntermediateDirectories: true)
        try cfg.write(to: splitDir.appending(component: "config.json"))
        try Self.writeMinimalSafetensors(
            at: splitDir.appending(component: "model-00001-of-00002.safetensors"),
            entries: [prefix + "weight": weightEntry],
            payloadBytes: weightBytes
        )
        try Self.writeMinimalSafetensors(
            at: splitDir.appending(component: "model-00002-of-00002.safetensors"),
            entries: [prefix + "pre_scale": preScaleEntry],
            payloadBytes: preScaleBytes
        )
        let splitSummary = try #require(ModelFitAnalyzer.stackedExperts(in: splitDir))
        #expect(splitSummary.expertBytes == singleSummary.expertBytes)

        let unpairedDir = root.appending(path: "unpaired")
        try fm.createDirectory(at: unpairedDir, withIntermediateDirectories: true)
        try cfg.write(to: unpairedDir.appending(component: "config.json"))
        try Self.writeMinimalSafetensors(
            at: unpairedDir.appending(component: "model-00001-of-00002.safetensors"),
            entries: [prefix + "weight": weightEntry],
            payloadBytes: weightBytes
        )
        try Self.writeMinimalSafetensors(
            at: unpairedDir.appending(component: "model-00002-of-00002.safetensors"),
            entries: ["backbone.layers.2.mixer.switch_mlp.fc1.pre_scale": preScaleEntry],
            payloadBytes: preScaleBytes
        )
        let unpairedSummary = try #require(ModelFitAnalyzer.stackedExperts(in: unpairedDir))
        #expect(unpairedSummary.expertBytes.rawValue == Int64(weightBytes))
    }
}

extension ModelFitAnalyzerTests {
    private static func writeFixtureShard(
        in dir: URL,
        name: String,
        entries: [String: Any],
        payloadBytes: Int
    ) throws {
        try Self.writeMinimalSafetensors(at: dir.appending(component: name), entries: entries, payloadBytes: payloadBytes)
    }

    private static func makeFiveShardFixture(
        at multiDir: URL,
        weightBytes: Int,
        preScaleBytes: Int
    ) throws {
        let fm = FileManager.default
        let denseBytes = 64
        let meta: [String: Any] = ["note": String(repeating: "x", count: 65_536)]
        let weightEntry: [String: Any] = ["shape": [8, 1, 1], "data_offsets": [0, weightBytes], "dtype": "U32"]
        let preScaleEntry: [String: Any] = ["shape": [8, 5120], "data_offsets": [0, preScaleBytes], "dtype": "BF16"]
        let denseEntry: [String: Any] = ["shape": [16], "data_offsets": [0, denseBytes], "dtype": "F32"]
        try fm.createDirectory(at: multiDir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"nemotron_h"}"#.utf8).write(to: multiDir.appending(component: "config.json"))
        try Self.writeFixtureShard(
            in: multiDir,
            name: "model-00001-of-00005.safetensors",
            entries: ["__metadata__": meta, "backbone.layers.1.mixer.switch_mlp.fc1.pre_scale": preScaleEntry],
            payloadBytes: preScaleBytes
        )
        try Self.writeFixtureShard(
            in: multiDir,
            name: "model-00002-of-00005.safetensors",
            entries: ["__metadata__": meta, "backbone.layers.0.norm.weight": denseEntry],
            payloadBytes: denseBytes
        )
        try Self.writeFixtureShard(
            in: multiDir,
            name: "model-00003-of-00005.safetensors",
            entries: ["__metadata__": meta, "backbone.layers.2.norm.weight": denseEntry],
            payloadBytes: denseBytes
        )
        try Self.writeFixtureShard(
            in: multiDir,
            name: "model-00004-of-00005.safetensors",
            entries: [
                "__metadata__": meta,
                "backbone.layers.1.mixer.switch_mlp.fc1.weight": weightEntry,
                "backbone.layers.3.mixer.switch_mlp.fc2.weight": [
                    "shape": [8, 1, 1], "data_offsets": [weightBytes, 2 * weightBytes], "dtype": "U32"
                ]
            ],
            payloadBytes: 2 * weightBytes
        )
        try Self.writeFixtureShard(
            in: multiDir,
            name: "model-00005-of-00005.safetensors",
            entries: [
                "__metadata__": meta,
                "backbone.layers.3.mixer.switch_mlp.fc2.pre_scale": preScaleEntry,
                "backbone.layers.9.mixer.switch_mlp.fc1.pre_scale": [
                    "shape": [8, 5120], "data_offsets": [preScaleBytes, 2 * preScaleBytes], "dtype": "BF16"
                ]
            ],
            payloadBytes: 2 * preScaleBytes
        )
    }

    @Test("ModelFitAnalyzer resolves cross-shard pre_scale across many shards with large irrelevant metadata in bounded memory (#1686)")
    func multiShardMetadataBoundedCrossShardPairing() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appending(path: "fit-multishard-1686-\(UUID().uuidString)")
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        let preScaleBytes = 8 * 5120 * 2
        let weightBytes = 32
        let multiDir = root.appending(path: "multi")
        try Self.makeFiveShardFixture(at: multiDir, weightBytes: weightBytes, preScaleBytes: preScaleBytes)
        let multiSummary = try #require(ModelFitAnalyzer.stackedExperts(in: multiDir))
        #expect(multiSummary.expertBytes.rawValue == Int64(2 * weightBytes + 2 * preScaleBytes))

        let singleDir = root.appending(path: "single")
        try fm.createDirectory(at: singleDir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"nemotron_h"}"#.utf8).write(to: singleDir.appending(component: "config.json"))
        let o1 = weightBytes
        let o2 = o1 + preScaleBytes
        let o3 = o2 + weightBytes
        let o4 = o3 + preScaleBytes
        try Self.writeFixtureShard(
            in: singleDir,
            name: "model.safetensors",
            entries: [
                "backbone.layers.1.mixer.switch_mlp.fc1.weight": ["shape": [8, 1, 1], "data_offsets": [0, o1], "dtype": "U32"],
                "backbone.layers.1.mixer.switch_mlp.fc1.pre_scale": ["shape": [8, 5120], "data_offsets": [o1, o2], "dtype": "BF16"],
                "backbone.layers.3.mixer.switch_mlp.fc2.weight": ["shape": [8, 1, 1], "data_offsets": [o2, o3], "dtype": "U32"],
                "backbone.layers.3.mixer.switch_mlp.fc2.pre_scale": ["shape": [8, 5120], "data_offsets": [o3, o4], "dtype": "BF16"]
            ],
            payloadBytes: o4
        )
        let singleSummary = try #require(ModelFitAnalyzer.stackedExperts(in: singleDir))
        #expect(multiSummary.expertBytes == singleSummary.expertBytes)
    }
}

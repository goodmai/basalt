import BasaltCore
@testable import BasaltInference
import Darwin
import Foundation
import MLX
import Testing

private enum W44CaleFixtures {
    static func makeTempDirectory(tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "w44-cale-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeQuantizedPLEShards(
        in dir: URL, shardRows: [Int], embedDim: Int, groupSize: Int, indexedPrefix: String?
    ) throws -> (descriptor: CalePLEStoreDescriptor, reference: MLXArray) {
        let totalRows = shardRows.reduce(0, +)
        let dense = MLXRandom.normal([totalRows, embedDim], scale: 0.4, key: MLXRandom.key(1816)).asType(.bfloat16)
        let (wq, scales, biasesOpt) = MLX.quantized(dense, groupSize: groupSize, bits: 4, mode: .affine)
        let biases = try #require(biasesOpt)
        let reference = MLX.dequantized(wq, scales: scales, biases: biases, groupSize: groupSize, bits: 4, mode: .affine)
        eval(wq, scales, biases, reference)

        var shardNames: [String] = []
        var offset = 0
        for (idx, count) in shardRows.enumerated() {
            let name = String(format: "ple-%05d.safetensors", idx + 1)
            let wSlice = contiguous(wq[offset ..< (offset + count), 0...])
            let sSlice = contiguous(scales[offset ..< (offset + count), 0...])
            let bSlice = contiguous(biases[offset ..< (offset + count), 0...])
            eval(wSlice, sSlice, bSlice)
            let keyBase = indexedPrefix.map { "\($0).\(idx)." } ?? ""
            try MLX.save(
                arrays: ["\(keyBase)weight": wSlice, "\(keyBase)scales": sSlice, "\(keyBase)biases": bSlice],
                url: dir.appending(component: name)
            )
            shardNames.append(name)
            offset += count
        }
        let descriptor = CalePLEStoreDescriptor(
            shards: shardNames, rowCount: totalRows, packedWidth: (embedDim * 4) / 32, groupSize: groupSize,
            format: .packedU32BF16,
            metadata: CalePLEStoreMetadata(tablePrefix: indexedPrefix, layerID: 1, shardRowCounts: shardRows)
        )
        let encoded = try JSONEncoder().encode(descriptor)
        try encoded.write(to: dir.appending(component: CalePLEStoreDescriptor.defaultFilename))
        return (descriptor, reference)
    }

    static let qwen4FortyLayerExpJSON = """
        {
          "model_type": "qwen4_moe_text", "vocab_size": 248320, "hidden_size": 2048, "intermediate_size": 12288,
          "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
          "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256, "output_gate_type": "sigmoid",
          "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
          "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "indexer_n_heads": 4, "indexer_kv_heads": 1,
          "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
          "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000},
          "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
          "shared_expert_intermediate_size": 512, "mlp_only_layers": [0, 30, 39],
          "ple_layer_ids": [2], "ple_embed_dim": 2048, "ngram_vocab_size_base": 10000000,
          "ngram_size": 3, "heads_per_ngram": 8, "ple_conv_kernel_size": 4,
          "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128
        }
        """
}

@Suite("W44-3 CALE ple-store.json NGramRowStore Adapter & Qwen4 Layer-Drop Schedule (#1816)", .serialized)
struct W44CaleQwen4ScheduleAndPLETests {
    @Test("CalePLEStoreDescriptor decodes 1_250_028-row packed U32 BF16 ple-store.json and round-trips Codable")
    func descriptorDecodesAndRoundTrips() throws {
        let json = """
            {
              "shards": ["ple-00001.safetensors", "ple-00002.safetensors"],
              "row_count": 1250028, "packed_width": 256, "group_size": 64, "bits": 4,
              "mode": "affine", "weight_dtype": "U32", "scales_dtype": "BF16", "biases_dtype": "BF16",
              "layer_id": 1, "shard_row_counts": [625014, 625014]
            }
            """
        let desc = try CalePLEStoreDescriptor.decode(from: Data(json.utf8))
        #expect(desc.rowCount == 1_250_028 && desc.packedWidth == 256 && desc.embedDim == 2048 && desc.groupCount == 32)
        #expect(desc.rowWeightBytes == 1024 && desc.rowScalesBytes == 64 && desc.rowBiasesBytes == 64)
        #expect(desc.quantization == NGramQuantization(groupSize: 64, bits: 4, mode: .affine))
        let encoded = try JSONEncoder().encode(desc)
        #expect(try CalePLEStoreDescriptor.decode(from: encoded) == desc)

        let aliasJSON = """
            {"shard_files": ["ple-00001.safetensors"], "total_rows": 64, "packed_u32_width": 16, "group_size": 32, "mode": "mxfp4"}
            """
        let mxfp4 = try CalePLEStoreDescriptor.decode(from: Data(aliasJSON.utf8))
        #expect(mxfp4.mode == .mxfp4 && mxfp4.scalesDType == "U8" && mxfp4.biasesDType == nil)
        #expect(mxfp4.embedDim == 128 && mxfp4.groupCount == 4)

        let nvfp4JSON = """
            {"shards": ["ple-00001.safetensors"], "row_count": 16, "packed_width": 16, "group_size": 16, "mode": "nvfp4"}
            """
        #expect(throws: BasaltError.self) { _ = try CalePLEStoreDescriptor.decode(from: Data(nvfp4JSON.utf8)) }
    }

    @Test("CalePLEStoreDescriptor rejects DJ-16 path traversal, symlinks, FIFOs, and missing shards fail-closed")
    func descriptorRejectsPathTraversalSymlinksFIFOsAndMissingShards() throws {
        let root = try W44CaleFixtures.makeTempDirectory(tag: "contain-root")
        let outside = try W44CaleFixtures.makeTempDirectory(tag: "contain-outside")
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        let badPaths = [
            "../outside.safetensors", "/etc/passwd.safetensors", "sub/../../outside.safetensors",
            "sub\\..\\outside.safetensors", "./ple-00001.safetensors", "~root/ple-00001.safetensors",
            "ple-00001.bin", ".safetensors", "",
        ]
        for bad in badPaths {
            let desc = CalePLEStoreDescriptor(shards: [bad], rowCount: 16, packedWidth: 16, groupSize: 64)
            #expect(throws: BasaltError.self) { _ = try desc.validated() }
            #expect(throws: BasaltError.self) { _ = try desc.resolveContainedShardURLs(in: root) }
        }
        let missing = CalePLEStoreDescriptor(shards: ["ple-00001.safetensors"], rowCount: 16, packedWidth: 16, groupSize: 64)
        #expect(throws: BasaltError.self) { _ = try missing.resolveContainedShardURLs(in: root) }

        let outsideFile = outside.appending(component: "secret.safetensors")
        try Data([0]).write(to: outsideFile)
        try FileManager.default.createSymbolicLink(at: root.appending(component: "link.safetensors"), withDestinationURL: outsideFile)
        #expect(throws: BasaltError.self) {
            _ = try CalePLEStoreDescriptor(shards: ["link.safetensors"], rowCount: 16, packedWidth: 16, groupSize: 64)
                .resolveContainedShardURLs(in: root)
        }
        try FileManager.default.createSymbolicLink(at: root.appending(component: "escaped"), withDestinationURL: outside)
        #expect(throws: BasaltError.self) {
            _ = try CalePLEStoreDescriptor(shards: ["escaped/secret.safetensors"], rowCount: 16, packedWidth: 16, groupSize: 64)
                .resolveContainedShardURLs(in: root)
        }
        let fifoURL = root.appending(component: "pipe.safetensors")
        #expect(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
        #expect(throws: BasaltError.self) {
            _ = try CalePLEStoreDescriptor(shards: ["pipe.safetensors"], rowCount: 16, packedWidth: 16, groupSize: 64)
                .resolveContainedShardURLs(in: root)
        }
        let nestedDir = root.appending(component: "shards")
        try FileManager.default.createDirectory(at: nestedDir, withIntermediateDirectories: true)
        try Data([1]).write(to: nestedDir.appending(component: "ple-00001.safetensors"))
        let nestedDesc = CalePLEStoreDescriptor(shards: ["shards/ple-00001.safetensors"], rowCount: 16, packedWidth: 16, groupSize: 64)
        let resolvedNested = try nestedDesc.resolveContainedShardURLs(in: root)
        #expect(resolvedNested.count == 1 && resolvedNested[0].lastPathComponent == "ple-00001.safetensors")

        #expect(throws: BasaltError.self) { _ = try CalePLEStoreDescriptor.load(from: root, filename: "../ple-store.json") }
    }

    @Test("NGramRowStore CALE adapter matches MLX.dequantized across flat and indexed shards and rejects OOB indices")
    func ngramRowStoreCaleAdapterParityAndOOBGuards() throws {
        try verifyAdapterParity(indexedPrefix: nil)
        try verifyAdapterParity(indexedPrefix: "model.layers.1.ple.ple_embedding.ngram_embedding")
    }

    private func verifyAdapterParity(indexedPrefix: String?) throws {
        let dir = try W44CaleFixtures.makeTempDirectory(tag: indexedPrefix == nil ? "flat" : "indexed")
        defer { try? FileManager.default.removeItem(at: dir) }
        let (desc, reference) = try W44CaleFixtures.writeQuantizedPLEShards(
            in: dir, shardRows: [6, 10], embedDim: 128, groupSize: 64, indexedPrefix: indexedPrefix
        )
        let store = try NGramRowStore(calePLEStoreDirectory: dir)
        defer { store.close() }
        #expect(store.index.totalRows == 16 && store.index.weightCols == 16 && store.index.groupCount == 2 && store.layerID == 1)

        let query = [0, 5, 6, 15, 6]
        let rows = try store.lookup(query)
        let expected = reference.take(MLXArray(query.map { Int32($0) }), axis: 0)
        eval(rows, expected)
        #expect(abs(rows.asType(.float32) - expected.asType(.float32)).max().item(Float.self) == 0)

        let matrixRows = try store.lookup(MLXArray([Int32(1), Int32(14)]).reshaped(1, 2))
        let expectedMatrix = reference.take(MLXArray([Int32(1), Int32(14)]), axis: 0).reshaped(1, 2, 128)
        eval(matrixRows, expectedMatrix)
        #expect(abs(matrixRows.asType(.float32) - expectedMatrix.asType(.float32)).max().item(Float.self) == 0)

        #expect(throws: BasaltError.self) { _ = try store.lookup([-1]) }
        #expect(throws: BasaltError.self) { _ = try store.lookup([16]) }
        #expect(throws: BasaltError.self) { _ = try store.lookup(MLXArray([Int32(16)])) }
        #expect(throws: BasaltError.self) { _ = try store.rawRowBytes(at: 16) }
        #expect(throws: BasaltError.self) { try store.prefetch([16]) }
        #expect(throws: BasaltError.self) { try desc.validateRowIndex(16) }

        let mismatched = CalePLEStoreDescriptor(
            shards: desc.shards, rowCount: 17, packedWidth: desc.packedWidth, groupSize: desc.groupSize,
            metadata: CalePLEStoreMetadata(tablePrefix: indexedPrefix)
        )
        #expect(throws: BasaltError.self) { _ = try NGramRowStore(calePLEStore: mismatched, rootDirectory: dir) }
    }
}

extension W44CaleQwen4ScheduleAndPLETests {
    @Test("CaleQwen4LayerSchedule resolves 40L->36L drop_layers with indexed_attention and PLE=OFF standalone")
    func fortyToThirtySixLayerDropAndRemapping() throws {
        let dropLayers = [29, 30, 31, 32]
        let expCfg = try JSONDecoder().decode(
            Qwen4ExpConfiguration.self, from: Data(W44CaleFixtures.qwen4FortyLayerExpJSON.utf8)
        ).validated()
        let schedule = try CaleQwen4LayerSchedule.resolve(configuration: expCfg, dropLayers: dropLayers, pleEnabled: false)

        #expect(schedule.donorLayerCount == 40 && schedule.survivingLayerCount == 36 && schedule.droppedLayerCount == 4)
        #expect(schedule.dropLayers == dropLayers && schedule.isPLEStandaloneOff)
        #expect(schedule.linearAttentionCompactIndices.count == 27 && schedule.indexedAttentionCompactIndices.count == 9)
        #expect(try schedule.donorIndex(forCompactLayer: 0) == 0)
        #expect(try schedule.donorIndex(forCompactLayer: 28) == 28)
        #expect(try schedule.donorIndex(forCompactLayer: 29) == 33)
        #expect(try schedule.donorIndex(forCompactLayer: 35) == 39)
        #expect(try schedule.compactIndex(forDonorLayer: 39) == 35)
        #expect(try schedule.compactIndex(forDonorLayer: 31) == nil)
        #expect(try schedule.isDropped(donorLayer: 31))
        #expect(try !schedule.hasPLE(atCompactLayer: 1))
        #expect(try schedule.layerKind(atCompactLayer: 3) == .indexedAttention)
        #expect(try schedule.layerKind(atDonorLayer: 31) == nil)

        let compactExp = try schedule.applying(to: expCfg)
        #expect(compactExp.base.numHiddenLayers == 36 && compactExp.base.layerTypes.count == 36)
        #expect(compactExp.pleMode == .none && compactExp.mlpOnlyLayers == [0, 35])
        #expect(try schedule.remapTensorKey("model.layers.39.self_attn.q_proj.weight") == "model.layers.35.self_attn.q_proj.weight")
        #expect(try schedule.remapTensorKey("model.layers.30.linear_attn.conv1d.weight") == nil)
        #expect(try schedule.remapTensorKey("model.layers.1.ple.ple_embedding.ngram_embedding.0.weight") == nil)
        #expect(try schedule.remapTensorKey("model.embed_tokens.weight") == "model.embed_tokens.weight")
    }

    @Test("CaleQwen4LayerSchedule parses JSON drop_layers, full_attention vs indexed_attention, and PLE remapping")
    func scheduleJSONParsingAndPLERemapping() throws {
        let json = """
            {
              "donor_layer_count": 8, "drop_layers": [0, 4],
              "layer_types": [
                "linear_attention", "linear_attention", "linear_attention", "full_attention",
                "linear_attention", "linear_attention", "linear_attention", "indexed_attention"
              ],
              "ple_off": true
            }
            """
        let schedule = try CaleQwen4LayerSchedule.decode(from: Data(json.utf8))
        #expect(schedule.survivingDonorIndices == [1, 2, 3, 5, 6, 7])
        #expect(schedule.fullAttentionCompactIndices == [2] && schedule.indexedAttentionCompactIndices == [5])
        #expect(schedule.canonicalQwen4LayerTypes[2] == "indexed_attention" && schedule.isPLEStandaloneOff)
        let encoded = try JSONEncoder().encode(schedule)
        #expect(try CaleQwen4LayerSchedule.decode(from: encoded) == schedule)

        let pleOnJSON = """
            {"donor_layer_count": 40, "drop_layers": [0, 35, 36, 37], "full_attention_interval": 4, "ple_enabled": true, "donor_ple_indices": [1]}
            """
        let pleOn = try CaleQwen4LayerSchedule.decode(from: Data(pleOnJSON.utf8))
        #expect(pleOn.survivingLayerCount == 36 && pleOn.survivingPLECompactIndices == [0])
        #expect(try pleOn.hasPLE(atCompactLayer: 0))
        let expCfg = try JSONDecoder().decode(
            Qwen4ExpConfiguration.self, from: Data(W44CaleFixtures.qwen4FortyLayerExpJSON.utf8)
        ).validated()
        let compactPLEOn = try pleOn.applying(to: expCfg)
        #expect(compactPLEOn.pleMode == .engramMultiHead && compactPLEOn.pleLayerIds == [1] && compactPLEOn.pleLayerIdx == 0)
    }

    @Test("CaleQwen4LayerSchedule fails closed on non-monotonic indices, OOB queries, and invalid PLE flags")
    func scheduleFailClosedValidationAndOOBChecks() throws {
        let kinds: [CaleQwen4LayerKind] = [.linearAttention, .linearAttention, .indexedAttention]
        #expect(throws: BasaltError.self) { _ = try CaleQwen4LayerSchedule(donorLayerCount: 4, survivingDonorIndices: [0, 2, 1], layerKinds: kinds) }
        #expect(throws: BasaltError.self) { _ = try CaleQwen4LayerSchedule(donorLayerCount: 4, survivingDonorIndices: [0, 1, 1], layerKinds: kinds) }
        #expect(throws: BasaltError.self) { _ = try CaleQwen4LayerSchedule(donorLayerCount: 4, survivingDonorIndices: [0, 1, 4], layerKinds: kinds) }
        #expect(throws: BasaltError.self) {
            _ = try CaleQwen4LayerSchedule(
                donorLayerCount: 4, survivingDonorIndices: [0, 1, 2], layerKinds: kinds,
                pleEnabled: false, survivingPLECompactIndices: [1]
            )
        }
        #expect(throws: BasaltError.self) { _ = try CaleQwen4LayerSchedule.resolve(donorLayerCount: 40, dropLayers: [5, 5]) }
        #expect(throws: BasaltError.self) { _ = try CaleQwen4LayerSchedule.resolve(donorLayerCount: 40, dropLayers: [40]) }
        #expect(throws: BasaltError.self) { _ = try CaleQwen4LayerSchedule.resolve(donorLayerCount: 4, dropLayers: [0, 1, 2, 3]) }
        #expect(throws: BasaltError.self) { _ = try CaleQwen4LayerSchedule.resolve(donorLayerTypeNames: ["linear_attention", "unknown"], dropLayers: []) }
        #expect(throws: BasaltError.self) {
            _ = try CaleQwen4LayerSchedule.decode(from: Data(#"{"donor_layer_count": 4, "drop_layers": [0], "ple_enabled": true, "ple_off": true}"#.utf8))
        }
        #expect(throws: BasaltError.self) {
            _ = try CaleQwen4LayerSchedule.decode(from: Data(#"{"donor_layer_count": 4, "drop_layers": [1], "ple_enabled": true, "donor_ple_indices": [1]}"#.utf8))
        }

        let schedule = try CaleQwen4LayerSchedule.resolve(donorLayerCount: 40, dropLayers: [29, 30, 31, 32])
        #expect(throws: BasaltError.self) { _ = try schedule.donorIndex(forCompactLayer: -1) }
        #expect(throws: BasaltError.self) { _ = try schedule.donorIndex(forCompactLayer: 36) }
        #expect(throws: BasaltError.self) { _ = try schedule.compactIndex(forDonorLayer: -1) }
        #expect(throws: BasaltError.self) { _ = try schedule.compactIndex(forDonorLayer: 40) }
        #expect(throws: BasaltError.self) { _ = try schedule.hasPLE(atCompactLayer: 36) }
        #expect(throws: BasaltError.self) { _ = try schedule.remapTensorKey("model.layers.40.mlp.gate.weight") }
    }
}

extension W44CaleQwen4ScheduleAndPLETests {
    @Test("Validate donor layer counts before allocating or iterating", arguments: [Int.min, -1, 0, 513, Int.max])
    func excessiveDonorSchedule(_ count: Int) {
        #expect(throws: BasaltError.self) {
            _ = try CaleQwen4LayerSchedule.resolve(donorLayerCount: count, dropLayers: [])
        }
        #expect(throws: BasaltError.self) {
            _ = try CaleQwen4LayerSchedule(donorLayerCount: count, survivingDonorIndices: [0], layerKinds: [.linearAttention])
        }
        let json = #"{"donor_layer_count":\#(count),"drop_layers":[]}"#
        #expect(throws: BasaltError.self) {
            _ = try CaleQwen4LayerSchedule.decode(from: Data(json.utf8))
        }
    }

    @Test("Allow the documented donor ceiling and reject PLE donor indices when disabled")
    func ceilingAndDisabledPLE() throws {
        let maximum = CaleCheckpointManifestCore.maxLayerCount
        let full = try CaleQwen4LayerSchedule.resolve(donorLayerCount: maximum, dropLayers: [])
        #expect(full.survivingLayerCount == maximum)
        let disabled = #"{"donor_layer_count":4,"ple_enabled":false,"donor_ple_indices":[1]}"#
        #expect(throws: BasaltError.self) {
            _ = try CaleQwen4LayerSchedule.decode(from: Data(disabled.utf8))
        }
    }

    @Test("CalePLEStoreDescriptor enforces MLX mode-specific bits/groupSize, safe packedWidth overflow, and tablePrefix agreement (H6)")
    func descriptorModeQuantizationOverflowAndPrefixGuard() throws {
        let mxfp8DefaultJSON = """
            {"shards": ["ple-00001.safetensors"], "row_count": 16, "packed_width": 32, "group_size": 32, "mode": "mxfp8"}
            """
        let mxfp8 = try CalePLEStoreDescriptor.decode(from: Data(mxfp8DefaultJSON.utf8))
        #expect(mxfp8.mode == .mxfp8 && mxfp8.bits == 8 && mxfp8.groupSize == 32 && mxfp8.embedDim == 128 && mxfp8.groupCount == 4)

        let badQuantJSONs = [
            #"{"shards":["ple.safetensors"],"row_count":16,"packed_width":16,"group_size":64,"bits":8,"mode":"mxfp4"}"#,
            #"{"shards":["ple.safetensors"],"row_count":16,"packed_width":16,"group_size":64,"bits":4,"mode":"mxfp4"}"#,
            #"{"shards":["ple.safetensors"],"row_count":16,"packed_width":16,"group_size":32,"bits":4,"mode":"mxfp8"}"#,
            #"{"shards":["ple.safetensors"],"row_count":16,"packed_width":32,"group_size":64,"bits":8,"mode":"mxfp8"}"#,
            #"{"shards":["ple.safetensors"],"row_count":16,"packed_width":16,"group_size":48,"bits":4,"mode":"affine"}"#,
            #"{"shards":["ple.safetensors"],"row_count":16,"packed_width":16,"group_size":64,"bits":5,"mode":"affine"}"#,
        ]
        for bad in badQuantJSONs {
            #expect(throws: BasaltError.self) { _ = try CalePLEStoreDescriptor.decode(from: Data(bad.utf8)) }
        }

        let overflowDesc = CalePLEStoreDescriptor(
            shards: ["ple-00001.safetensors"], rowCount: 16, packedWidth: Int.max, groupSize: 64
        )
        #expect(overflowDesc.embedDim == 0 && overflowDesc.rowWeightBytes == 0 && overflowDesc.rowTotalBytes == 0)
        #expect(throws: BasaltError.self) { _ = try overflowDesc.validated() }

        let dir = try W44CaleFixtures.makeTempDirectory(tag: "prefix-mismatch")
        defer { try? FileManager.default.removeItem(at: dir) }
        let (desc, _) = try W44CaleFixtures.writeQuantizedPLEShards(
            in: dir, shardRows: [8], embedDim: 128, groupSize: 64,
            indexedPrefix: "model.layers.1.ple.ple_embedding.ngram_embedding"
        )
        let wrongConfig = NGramRowStoreConfig(
            tablePrefix: "model.layers.2.ple.ple_embedding.ngram_embedding",
            quantization: desc.quantization,
            layerID: 1
        )
        #expect(throws: BasaltError.self) {
            _ = try NGramRowStore(calePLEStore: desc, rootDirectory: dir, config: wrongConfig)
        }
    }
}

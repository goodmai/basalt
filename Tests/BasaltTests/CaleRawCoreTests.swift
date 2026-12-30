import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("Standalone Cale raw expert and vocabulary maps (#1816)")
struct CaleRawCoreTests {
    private static let environment = ProcessInfo.processInfo.environment
    private static let path = environment["BASALT_E2E"] == "1" ? environment["BASALT_CALE_3B_MODEL"] : nil

    @Test(.enabled(if: path != nil, "Requires BASALT_E2E=1 and BASALT_CALE_3B_MODEL"))
    func publishedLayout() throws {
        let path = try #require(Self.path)
        try #require(!path.isEmpty)
        let directory = URL(fileURLWithPath: path, isDirectory: true)
        let layout = try CaleNativeLoader.inspectLayout(at: directory)
        #expect(!layout.hasConfigJSON && !layout.pleEnabled)
        #expect(layout.schedule.dropLayers == [3, 16, 24, 30])
        #expect(layout.schedule.indexedAttentionCompactIndices == [6, 10, 14, 17, 21, 24, 27, 31, 35])
        #expect(layout.manifest.layers.isEmpty)
        let raw = try #require(layout.rawCore)
        #expect(raw.topK == 8 && raw.layers.count == 36 && raw.compactToOriginal.count == 32_768)
        #expect(raw.layers.allSatisfy { $0.denseWidth == 768 && $0.residualRank == 192 })
        #expect(Self.digest(raw.compactToOriginal) == "efe723dd65c54341b8349eb68916245488f6441143e4a6ee3604af2fd0c8a422")
        #expect(Self.digest(raw.layers.flatMap { $0.originalToLocal }) == "c9787164a6be940905bc0806aa8370387a126162f1631b521727a9eb83d4e9d3")
        #expect(Self.digest(raw.layers.flatMap { [$0.localExperts, $0.expertWidth] }) == "a8abd257b2d5d126d7ff2e4b969e09f95672651d5b97d1b84f973fc8e9bfe310")
    }

    private static func digest(_ values: [Int]) -> String {
        CanonicalManifestDigest.sha256Hex(of: Data(values.map(String.init).joined(separator: ",").utf8))
    }

    @Test(arguments: ["duplicate", "missing", "range", "negative", "disagree", "alias", "oversized", "width", "dense", "rank",
                      "count", "kind", "mixed", "topK", "eos", "dtype", "noMap", "noManifest", "missingKind", "unbounded",
                      "extra", "extraLayer", "coreTotal", "vocabTotal", "orphanMap", "orphanLayer",
                      "sameCount", "negativeID", "float", "noRouter", "schedule"])
    func rejectsInvalidRawCore(fault: String) throws {
        let directory = try W49CaleFixture.makeTempDir(tag: "raw-\(fault)")
        defer { try? FileManager.default.removeItem(at: directory) }
        try Self.write(to: directory, fault: fault)
        do {
            _ = try CaleNativeLoader.inspectLayout(at: directory)
            Issue.record("Unexpected acceptance of \(fault)")
        } catch BasaltError.modelConfigurationInvalid(_, let reason) {
            if fault == "schedule" { #expect(reason.contains("mismatches schedule")) }
            else { #expect(reason.lowercased().contains("raw cale")) }
        } catch BasaltError.weightsCorrupted(_, let reason) {
            #expect(reason.contains("raw Cale tensor"))
        }
    }

    @Test("Swapping equal-sized tensors after validation invalidates the header used for the weight digest")
    func changedOffsets() throws {
        let directory = try W49CaleFixture.makeTempDir(tag: "raw-offsets")
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(component: "core.safetensors")
        try MLX.save(arrays: ["a": MLXArray([1]), "b": MLXArray([2])], url: url)
        let shard = try SafetensorsShard(url: url)
        let handle = try FileHandle(forUpdating: url)
        defer { try? handle.close() }
        let header = try CaleRawWeights.validatedHeader(shard: shard, handle: handle)
        let json = String(decoding: header.dropFirst(8), as: UTF8.self)
        let swapped = json.replacingOccurrences(of: "\"a\"", with: "\"c\"")
            .replacingOccurrences(of: "\"b\"", with: "\"a\"").replacingOccurrences(of: "\"c\"", with: "\"b\"")
        try #require(swapped != json && swapped.utf8.count == shard.headerLength)
        try handle.seek(toOffset: 8)
        try handle.write(contentsOf: Data(swapped.utf8))
        #expect(throws: BasaltError.self) { try CaleRawWeights.validatedHeader(shard: shard, handle: handle) }
    }

    @Test("Bucketed manifests retain array-valued end tokens")
    func ordinaryBucketedConfig() throws {
        let json = """
        {"format":"cale_cold_standalone_rcm_bf16_v2","file":"fixture.safetensors","router_mode":{"kind":"bucketed"},
         "text_config":{"num_hidden_layers":1,"layer_types":["linear_attention"],"eos_token_id":[63,62]},
         "layers":{"L00":{"n_buckets":1,"bucket_widths":[8],"bucket_experts":[1]}}}
        """
        let manifest = try CaleCheckpointManifestCore.parse(manifestData: Data(json.utf8))
        #expect(manifest.rawCore == nil && manifest.layers.count == 1)
    }

    @Test("A full-attention layer cannot replace a linear layer in the 3B schedule")
    func conflictingLayer() throws {
        let kept = (0 ..< 40).filter { ![3, 16, 24, 30].contains($0) }
        var kinds = Array(repeating: CaleQwen4LayerKind.linearAttention, count: 36)
        for i in [6, 10, 14, 17, 21, 24, 27, 31, 35] { kinds[i] = .indexedAttention }
        func schedule() throws -> CaleQwen4LayerSchedule {
            try CaleQwen4LayerSchedule(donorLayerCount: 40, survivingDonorIndices: kept, layerKinds: kinds,
                                       pleEnabled: false, survivingPLECompactIndices: [])
        }
        #expect(try schedule().matchesRaw3B)
        kinds[0] = .fullAttention
        #expect(try !schedule().matchesRaw3B)
    }

    @Test("Raw routing uses top_k, then num_experts_per_tok, then eight")
    func routingPrecedence() throws {
        func topK(_ root: String, _ text: String) throws -> Int? {
            let json = """
            {"format":"cale_cold_standalone_rcm_bf16_v2","file":"core.safetensors","ple_enabled":false,
             "core_kinds":{"L00":"hybrid_dense_routed_moe"},"core_layer_params":{"L00":92},
             "vocab_mode":"core_bpe_raw","v_sub":3,"router_mode":"full256_a2",\(root)
             "text_config":{"num_hidden_layers":1,"hidden_size":4,"num_experts":16,\(text)
              "vocab_size":8,"eos_token_id":7,"layer_types":["linear_attention"]}}
            """
            return try CaleCheckpointManifestCore.parse(manifestData: Data(json.utf8)).rawCore?.topK
        }
        #expect(try topK("", "") == 8)
        #expect(try topK("", "\"num_experts_per_tok\":4,") == 4)
        #expect(try topK("\"top_k\":3,", "") == 3)
        #expect(try topK("\"top_k\":3,", "\"num_experts_per_tok\":4,") == 3)
    }

    @Test("Raw experts must never be returned as an empty set of bucket replacements")
    func refusesBucketLoad() throws {
        let directory = try W49CaleFixture.makeTempDir(tag: "raw-valid")
        defer { try? FileManager.default.removeItem(at: directory) }
        try Self.write(to: directory)
        let layout = try CaleNativeLoader.inspectLayout(at: directory)
        let raw = try #require(layout.rawCore)
        #expect(raw.compactToOriginal == [0, 5, 7] && raw.topK == 2)
        #expect(throws: BasaltError.self) { try CaleNativeLoader.inspectRaw3B(at: directory) }
        let layer = try #require(raw.layers.first)
        #expect(layer.originalToLocal == [1, -1, 0, -1])
        #expect(layer.localExperts == 2 && layer.expertWidth == 2 && layer.denseWidth == 3 && layer.residualRank == 1)
        do {
            let payload = try CaleNativeLoader.loadBucketedLayers(from: directory, layout: layout)
            payload.close()
            Issue.record("Raw Cale core treated as a bucketed checkpoint")
        } catch BasaltError.modelConfigurationInvalid(_, let reason) {
            #expect(reason.contains("standalone runtime"))
        }
    }

    private static func write(to directory: URL, fault: String = "") throws {
        var manifest = """
        {"format":"cale_cold_standalone_rcm_bf16_v2","file":"core.safetensors","ple_enabled":false,
         "quantization":"none_pure_bf16","core_kinds":{"L00":"hybrid_dense_routed_moe"},
         "core_layer_params":{"L00":92},"vocab_mode":"core_bpe_raw","v_sub":3,"router_mode":"full256_a2",
         "core_mlp_params":92,"vocab_params":24,
         "text_config":{"num_hidden_layers":1,"hidden_size":4,"num_experts":4,"num_experts_per_tok":2,
          "vocab_size":8,"eos_token_id":7,"layer_types":["linear_attention"]}}
        """
        let mutations = ["count": ("L00\":92", "L00\":91"), "kind": ("hybrid_dense_routed_moe", "unknown"), "mixed": ("\"file\"", "\"layers\":{},\"file\""),
                         "coreTotal": ("mlp_params\":92", "mlp_params\":91"), "vocabTotal": ("params\":24", "params\":23"),
                         "topK": ("tok\":2", "tok\":5"), "eos": ("id\":7", "id\":6"), "missingKind": ("core_kinds", "missing"),
                         "unbounded": ("sub\":3", "sub\":9223372036854775807")]
        if let (before, after) = mutations[fault] { manifest = manifest.replacingOccurrences(of: before, with: after) }
        if ["noManifest", "orphanMap", "orphanLayer"].contains(fault) {
            manifest = manifest.replacingOccurrences(of: "core_bpe_raw", with: "other").replacingOccurrences(of: "full256_a2", with: "other")
        }
        try Data(manifest.utf8).write(to: directory.appending(component: "core.manifest.json"))
        if fault == "schedule" {
            let json = W49CaleFixture.tinyConfigJSON(numHiddenLayers: 2, layerTypes: ["linear_attention", "indexed_attention"], pleEnabled: false)
            try Data(json.utf8).write(to: directory.appending(component: "config.json"))
        }
        try writeShard(to: directory, fault: fault)
    }

    private static func writeShard(to directory: URL, fault: String) throws {
        let remaps: [String: [Int32]] = ["duplicate": [1, 1, 0, -1], "missing": [-1, -1, 0, -1],
                                          "sameCount": [0, 0, -1, -1],
                                         "range": [2, -1, 0, -1], "negative": [1, -2, 0, -1]]
        let badIDs: [String: Int64] = ["alias": 0, "negativeID": -1, "oversized": 4_294_967_301]
        let vocab: [Int64] = [0, badIDs[fault] ?? 5, 7]
        let head: [Int64] = fault == "disagree" ? [0, 3, 7] : vocab
        var tensors = [
            "embed_corebpe_raw.weight": MLXArray.zeros([3, 4], dtype: .bfloat16),
            "lm_head_corebpe_raw.weight": MLXArray.zeros([3, 4], dtype: .bfloat16),
            "embed_corebpe_raw.sub_to_orig": MLXArray(vocab), "lm_head_corebpe_raw.sub_to_orig": MLXArray(head),
            "model.language_model.layers.0.mlp.gate.weight": MLXArray.zeros([4, 4], dtype: .bfloat16),
            "core_ops.L00.orig_to_local": MLXArray(remaps[fault] ?? [1, -1, 0, -1]),
            "core_ops.L00.gate_up": MLXArray.zeros([2, fault == "width" ? 5 : 4, 4], dtype: .bfloat16),
            "core_ops.L00.down": MLXArray.zeros([2, 4, 2], dtype: .bfloat16),
            "core_ops.L00.sh_gate": MLXArray.zeros([3, 4], dtype: .bfloat16),
            "core_ops.L00.sh_up": MLXArray.zeros([fault == "dense" ? 2 : 3, 4], dtype: .bfloat16),
            "core_ops.L00.sh_down": MLXArray.zeros([4, 3], dtype: .bfloat16),
            "core_ops.L00.w0_A": MLXArray.zeros([1, 4], dtype: .bfloat16),
            "core_ops.L00.w0_B": MLXArray.zeros([4, fault == "rank" ? 2 : 1], dtype: .bfloat16)
        ]
        if fault == "dtype" { tensors["core_ops.L00.orig_to_local"] = MLXArray([Int64(1), -1, 0, -1]) }
        if fault == "noMap" { tensors["lm_head_corebpe_raw.sub_to_orig"] = nil }
        if fault == "float" { tensors["core_ops.L00.down"] = MLXArray.zeros([2, 4, 2], dtype: .float32) }
        if fault == "noRouter" { tensors["model.language_model.layers.0.mlp.gate.weight"] = nil }
        if fault == "extra" { tensors["core_ops.L00.extra"] = MLXArray.zeros([1], dtype: .bfloat16) }
        if fault == "extraLayer" { tensors["core_ops.L01.down"] = tensors["core_ops.L00.down"] }
        if fault == "orphanMap" { tensors = ["lm_head_corebpe_raw.sub_to_orig": MLXArray(head)] }
        if fault == "orphanLayer" { tensors = ["core_ops.L03.w0_B": MLXArray.zeros([4, 1], dtype: .bfloat16)] }
        try MLX.save(arrays: tensors, url: directory.appending(component: "core.safetensors"))
    }
}

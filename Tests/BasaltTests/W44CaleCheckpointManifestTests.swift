import BasaltCore
import Darwin
import Foundation
import Testing

@Suite("W44 CaleCheckpointManifestCore parsing, validation, DJ-16 containment, 64-bit offsets, and Codable round-trip (#1816)")
struct W44CaleCheckpointManifestTests {
    private struct CartridgeSpec {
        var format = "cale_cartridge_mlx_v1"
        var shards = ["packed_moe-00001-of-00002.safetensors", "packed_moe-00002-of-00002.safetensors"]
        var guFmt = "{\"mode\":\"affine\",\"bits\":4,\"group_size\":64}"
        var dnFmt = "\"affine:4:64\""
        var widths = "[64, 192, 512]"
        var experts = "[2, 1, 1]"
        var remap = "[[0, -1, 1, -1], [-1, 0, -1, -1], [-1, -1, -1, 0]]"
        var activeShapes = "[[3, 64], [2, 192], [1, 512]]"
    }

    private static func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "basalt-cale-manifest-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func assertValidationError(
        _ expectedCode: CaleManifestValidationIssue.Code,
        _ body: () throws -> CaleCheckpointManifest
    ) {
        do {
            _ = try body()
            Issue.record("Expected validation error \(expectedCode.rawValue) but parsing succeeded")
        } catch CaleManifestError.validationFailed(let issues) {
            #expect(issues.contains(where: { $0.code == expectedCode }))
        } catch {
            Issue.record("Expected validationFailed(\(expectedCode.rawValue)), got \(error)")
        }
    }

    private static func sampleCartridgeJSON(_ spec: CartridgeSpec = CartridgeSpec()) -> Data {
        let shardsJSON = spec.shards.map { "\"\($0)\"" }.joined(separator: ", ")
        let json = """
        {
          "format": "\(spec.format)",
          "alias": "math_6b_k1",
          "num_experts": 4,
          "moe_shards": [\(shardsJSON)],
          "expected_file_bytes": 6000000000,
          "tensor_byte_offsets": { "L00.b0.gu.weight": 4349304768, "L00.b2.dn.weight": 5368709120 },
          "layers": {
            "L00": {
              "n_buckets": 3,
              "gu_fmt": \(spec.guFmt),
              "dn_fmt": \(spec.dnFmt),
              "remap": \(spec.remap),
              "active_mask_shapes": \(spec.activeShapes),
              "stats": { "n_buckets": 3, "bucket_widths": \(spec.widths), "bucket_experts": \(spec.experts) }
            }
          }
        }
        """
        return Data(json.utf8)
    }

    private static func samplePLEStoreJSON(
        sourceRoot: String = ".",
        shardFile: String = "ple-00001-of-00003.safetensors",
        weightOffset: UInt64 = 5_000_000_000,
        rowCount: UInt64 = 16,
        shardRowCount: UInt64 = 16
    ) -> Data {
        let json = """
        {
          "version": 2,
          "source_root": "\(sourceRoot)",
          "layout": "safetensors_ranges",
          "row_width": 128,
          "row_count": \(rowCount),
          "quantization": { "mode": "affine", "bits": 4, "group_size": 32 },
          "shards": [{
            "row_start": 0, "row_count": \(shardRowCount),
            "weight": { "file": "\(shardFile)", "offset": \(weightOffset), "dtype": "U32", "shape": [\(shardRowCount), 16] },
            "scales": { "file": "\(shardFile)", "offset": 4300000000, "dtype": "BF16", "shape": [\(shardRowCount), 4] },
            "biases": { "file": "\(shardFile)", "offset": 4295000000, "dtype": "BF16", "shape": [\(shardRowCount), 4] }
          }]
        }
        """
        return Data(json.utf8)
    }

    private static func sampleRCMBF16JSON(
        file: String = "u17d_1_36l_raw32k_milestone1_sub3b_bf16.safetensors",
        pleEnabled: Bool = false,
        quantization: String = "none_pure_bf16",
        extraLayerType: String? = nil,
        dropLayersField: String = ""
    ) -> Data {
        let kept = (0 ..< 40).filter { ![3, 16, 24, 30].contains($0) }
        var layerTypes = (0 ..< 36).map { ($0 == 6 || $0 == 10 || $0 == 35) ? "indexed_attention" : "linear_attention" }
        if let extraLayerType { layerTypes[0] = extraLayerType }
        let typesJSON = layerTypes.map { "\"\($0)\"" }.joined(separator: ", ")
        let keptJSON = kept.map(String.init).joined(separator: ", ")
        let json = """
        {
          "format": "cale_cold_standalone_rcm_bf16_v2",
          "file": "\(file)",
          "ple_enabled": \(pleEnabled ? "true" : "false"),
          "quantization": "\(quantization)",
          "expected_file_bytes": 5923195400,
          "tensor_byte_offsets": { "model.layers.35.mlp.down": 5500000000 },
          \(dropLayersField)
          "text_config": {
            "num_hidden_layers": 36, "hidden_size": 2048, "num_experts": 256,
            "layer_types": [\(typesJSON)], "kept_orig_layers": [\(keptJSON)]
          },
          "core_kinds": { "L00": "hybrid_dense_routed_moe", "L35": "hybrid_dense_routed_moe" }
        }
        """
        return Data(json.utf8)
    }

    @Test("Parses cale_cartridge_mlx_v1 and live cale_standalone_mlx_v1 with ple-store.json and 64-bit offsets > 4GB")
    func parsesCartridgeAndStandaloneWithPLEAnd64BitOffsets() throws {
        var standaloneSpec = CartridgeSpec()
        standaloneSpec.format = "cale_standalone_mlx_v1"
        let manifest = try CaleCheckpointManifestCore.parse(
            manifestData: Self.sampleCartridgeJSON(standaloneSpec),
            pleStoreData: Self.samplePLEStoreJSON(weightOffset: 5_368_709_120)
        )
        #expect(manifest.format == .cartridgeMLXv1)
        #expect(manifest.rawFormat == "cale_standalone_mlx_v1")
        #expect(manifest.pleEnabled)
        #expect(manifest.layers.count == 1)
        #expect(manifest.layers[0].bucketWidths == [64, 192, 512])
        #expect(manifest.layers[0].guFormat == CaleQuantFormat(mode: "affine", bits: 4, groupSize: 64))
        #expect(manifest.layers[0].dnFormat == CaleQuantFormat(mode: "affine", bits: 4, groupSize: 64))
        #expect(manifest.tensorByteOffsets["L00.b2.dn.weight"] == 5_368_709_120)
        let ple = try #require(manifest.pleStore)
        #expect(ple.shards[0].weight.offset == 5_368_709_120)
        #expect(ple.shards[0].weight.endOffset == 5_368_709_120 + 16 * 16 * 4)

        let cartridge = try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON())
        #expect(cartridge.format == .cartridgeMLXv1)
        #expect(!cartridge.pleEnabled)
        #expect(cartridge.pleStore == nil)
    }

    @Test("Parses 36L cale_cold_standalone_rcm_bf16_v2 with indexed_attention, inferred drop_layers, and PLE=OFF")
    func parsesColdStandaloneRCMBF16v2() throws {
        let manifest = try CaleCheckpointManifestCore.parse(manifestData: Self.sampleRCMBF16JSON())
        #expect(manifest.format == .coldStandaloneRCMBF16v2)
        #expect(manifest.topology.numHiddenLayers == 36)
        #expect(manifest.topology.dropLayers == [3, 16, 24, 30])
        #expect(manifest.topology.layerTypes.contains("indexed_attention"))
        #expect(!manifest.pleEnabled)
        #expect(manifest.pleStore == nil)
        #expect(manifest.tensorByteOffsets["model.layers.35.mlp.down"] == 5_500_000_000)
    }
}

extension W44CaleCheckpointManifestTests {
    @Test("Rejects PLE=ON, attached ple-store.json, non-BF16 quant, bad layer types, and overlapping drop_layers on rcm_bf16_v2")
    func rejectsInvalidRCMBF16v2Manifests() {
        Self.assertValidationError(.pleForbidden) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleRCMBF16JSON(pleEnabled: true))
        }
        Self.assertValidationError(.pleForbidden) {
            try CaleCheckpointManifestCore.parse(
                manifestData: Self.sampleRCMBF16JSON(pleEnabled: false),
                pleStoreData: Self.samplePLEStoreJSON()
            )
        }
        Self.assertValidationError(.invalidQuantFormat) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleRCMBF16JSON(quantization: "affine:4:64"))
        }
        Self.assertValidationError(.invalidLayerType) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleRCMBF16JSON(extraLayerType: "magic_attention"))
        }
        let overlapDrop = "\"drop_layers\": [0, 3],"
        Self.assertValidationError(.invalidDropLayers) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleRCMBF16JSON(dropLayersField: overlapDrop))
        }
    }

    @Test("Allows empty/pruned experts with remap == -1 and rejects out-of-range remap indices")
    func validatesRemapIndicesIncludingEmptyExperts() throws {
        let singleBucket = Data("""
        {
          "format": "cale_cartridge_mlx_v1", "num_experts": 4, "moe_shards": ["packed.safetensors"],
          "layers": { "L00": { "n_buckets": 1, "gu_fmt": "bf16", "dn_fmt": "bf16", "bucket_widths": [64], "bucket_experts": [0], "remap": [[-1, -1, -1, -1]], "active_mask_shapes": [[1, 64]] } }
        }
        """.utf8)
        let parsed = try CaleCheckpointManifestCore.parse(manifestData: singleBucket)
        #expect(parsed.layers[0].remap == [[-1, -1, -1, -1]])

        var badNeg = CartridgeSpec(); badNeg.remap = "[[0, -2, 1, -1], [-1, 0, -1, -1], [-1, -1, -1, 0]]"
        Self.assertValidationError(.invalidRemapIndex) { try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(badNeg)) }

        var badOOB = CartridgeSpec(); badOOB.remap = "[[0, 2, 1, -1], [-1, 0, -1, -1], [-1, -1, -1, 0]]"
        Self.assertValidationError(.invalidRemapIndex) { try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(badOOB)) }
    }

    @Test("Rejects non-ascending, zero, oversized bucket widths, mismatched active mask shapes, and invalid quant formats")
    func rejectsInvalidBucketsMasksAndQuantFormats() {
        var dupWidths = CartridgeSpec(); dupWidths.widths = "[64, 64, 512]"
        Self.assertValidationError(.invalidBucketWidths) { try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(dupWidths)) }

        var zeroWidth = CartridgeSpec(); zeroWidth.widths = "[0, 192, 512]"
        Self.assertValidationError(.invalidBucketWidths) { try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(zeroWidth)) }

        var hugeWidth = CartridgeSpec(); hugeWidth.widths = "[64, 192, 32768]"
        Self.assertValidationError(.invalidBucketWidths) { try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(hugeWidth)) }

        var badMaskWidth = CartridgeSpec(); badMaskWidth.activeShapes = "[[3, 65], [2, 192], [1, 512]]"
        Self.assertValidationError(.invalidActiveMaskShape) { try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(badMaskWidth)) }

        var badMaskRows = CartridgeSpec(); badMaskRows.activeShapes = "[[5, 64], [2, 192], [1, 512]]"
        Self.assertValidationError(.invalidActiveMaskShape) { try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(badMaskRows)) }

        var badGU = CartridgeSpec(); badGU.guFmt = "\"affine:7:64\""
        Self.assertValidationError(.invalidQuantFormat) { try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(badGU)) }

        var badDN = CartridgeSpec(); badDN.dnFmt = "\"affine:4:48\""
        Self.assertValidationError(.invalidQuantFormat) { try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(badDN)) }
    }

    @Test("Rejects duplicate parsed layer indices like L0 and L00, unknown formats, and 64-bit UInt64 offset overflows")
    func rejectsDuplicatesUnknownFormatsAnd64BitOverflows() {
        let dupJSON = Data("""
        {
          "format": "cale_cartridge_mlx_v1", "moe_shards": ["packed.safetensors"],
          "layers": {
            "L0": { "gu_fmt": "bf16", "dn_fmt": "bf16", "bucket_widths": [64], "bucket_experts": [1] },
            "L00": { "gu_fmt": "bf16", "dn_fmt": "bf16", "bucket_widths": [64], "bucket_experts": [1] }
          }
        }
        """.utf8)
        Self.assertValidationError(.duplicateLayerIndex) { try CaleCheckpointManifestCore.parse(manifestData: dupJSON) }

        var unknownFmt = CartridgeSpec(); unknownFmt.format = "cale_unknown_v99"
        Self.assertValidationError(.unsupportedFormat) { try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(unknownFmt)) }

        Self.assertValidationError(.offsetOverflow) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(), pleStoreData: Self.samplePLEStoreJSON(weightOffset: UInt64.max - 16))
        }
        Self.assertValidationError(.invalidPLEStore) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(), pleStoreData: Self.samplePLEStoreJSON(rowCount: 32, shardRowCount: 16))
        }

        var manifest = CaleCheckpointManifest(
            format: .coldStandaloneRCMBF16v2,
            weightFiles: ["core.safetensors"],
            topology: CaleModelTopology(numHiddenLayers: 1, layerTypes: ["indexed_attention"])
        )
        manifest.expectedFileByteSize = 5_000_000_000
        manifest.tensorByteOffsets = ["overflow_tensor": 5_000_000_001]
        #expect(CaleCheckpointManifestCore.validate(manifest).contains(where: { $0.code == .offsetOverflow }))
    }
}

extension W44CaleCheckpointManifestTests {
    @Test("Enforces strict DJ-16 lexical relative path containment rejecting .., leading /, ~, backslashes, and null bytes")
    func enforcesLexicalPathContainment() {
        let backslashPath = "dir\u{5C}file.safetensors"
        let nullPath = "bad\u{00}file.safetensors"
        let unsafePaths = [
            "", "../secret.safetensors", "sub/../../escape.safetensors", "/etc/passwd",
            "~/model.safetensors", nullPath, backslashPath, "a//b.safetensors", ".", "./packed.safetensors",
        ]
        for bad in unsafePaths {
            #expect(!CaleCheckpointManifestCore.isSafeRelativePath(bad))
        }
        #expect(CaleCheckpointManifestCore.isSafeRelativePath("packed_moe-00001-of-00002.safetensors"))
        #expect(CaleCheckpointManifestCore.isSafeRelativePath("sub/packed.safetensors"))
        #expect(CaleCheckpointManifestCore.isSafeRelativePath(".", allowCurrentDirectory: true))

        var escapeShard = CartridgeSpec()
        escapeShard.shards = ["../escape.safetensors"]
        Self.assertValidationError(.pathTraversal) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(escapeShard))
        }

        var nullShard = CartridgeSpec()
        nullShard.shards = ["bad\\u0000file.safetensors"]
        Self.assertValidationError(.pathTraversal) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(nullShard))
        }

        Self.assertValidationError(.pathTraversal) {
            try CaleCheckpointManifestCore.parse(
                manifestData: Self.sampleCartridgeJSON(),
                pleStoreData: Self.samplePLEStoreJSON(sourceRoot: "../outside")
            )
        }
    }

    @Test("Enforces DJ-16 filesystem symlink, dangling symlink, intermediate dir symlink, and FIFO rejection inside checkpoint root")
    func enforcesFilesystemSymlinkAndFIFORejection() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let outside = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: outside) }
        let secret = outside.appending(component: "secret.safetensors")
        try Data("secret".utf8).write(to: secret)

        try FileManager.default.createSymbolicLink(at: root.appending(component: "linked.safetensors"), withDestinationURL: secret)
        #expect(CaleCheckpointManifestCore.validateContainedPath("linked.safetensors", under: root)?.code == .symlinkEscape)

        try FileManager.default.createSymbolicLink(atPath: root.appending(component: "dangling.safetensors").path, withDestinationPath: "/nonexistent/outside")
        #expect(CaleCheckpointManifestCore.validateContainedPath("dangling.safetensors", under: root)?.code == .symlinkEscape)

        try FileManager.default.createSymbolicLink(at: root.appending(component: "sub"), withDestinationURL: outside)
        #expect(CaleCheckpointManifestCore.validateContainedPath("sub/secret.safetensors", under: root)?.code == .symlinkEscape)

        let fifoURL = root.appending(component: "pipe.safetensors")
        #expect(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
        #expect(CaleCheckpointManifestCore.validateContainedPath("pipe.safetensors", under: root)?.code == .pathTraversal)
    }

    @Test("Loads valid cartridge+PLE and rcm_bf16_v2 checkpoints from disk and rejects symlinked ple-store.json or truncated shards")
    func loadsFromDiskAndBlocksSymlinkedPLEOrTruncatedShard() throws {
        let root = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(repeating: 0, count: 1024).write(to: root.appending(component: "packed_moe-00001-of-00002.safetensors"))
        try Data(repeating: 0, count: 4096).write(to: root.appending(component: "ple-00001-of-00003.safetensors"))
        let coreJSON = Data("""
        {
          "format": "cale_standalone_mlx_v1", "moe_shards": ["packed_moe-00001-of-00002.safetensors"],
          "layers": { "L00": { "n_buckets": 1, "gu_fmt": "affine:4:64", "dn_fmt": "affine:4:64", "bucket_widths": [64], "bucket_experts": [2] } }
        }
        """.utf8)
        let pleJSON = Data("""
        {
          "version": 2, "source_root": ".", "layout": "safetensors_ranges", "row_width": 128, "row_count": 4,
          "quantization": { "mode": "affine", "bits": 4, "group_size": 32 },
          "shards": [{
            "row_start": 0, "row_count": 4,
            "weight": { "file": "ple-00001-of-00003.safetensors", "offset": 512, "dtype": "U32", "shape": [4, 16] },
            "scales": { "file": "ple-00001-of-00003.safetensors", "offset": 256, "dtype": "BF16", "shape": [4, 4] },
            "biases": { "file": "ple-00001-of-00003.safetensors", "offset": 128, "dtype": "BF16", "shape": [4, 4] }
          }]
        }
        """.utf8)
        try coreJSON.write(to: root.appending(component: "core_meta.json"))
        try pleJSON.write(to: root.appending(component: "ple-store.json"))
        let loaded = try CaleCheckpointManifestCore.load(from: root)
        #expect(loaded.format == .cartridgeMLXv1 && loaded.pleEnabled)

        try Data(repeating: 0, count: 600).write(to: root.appending(component: "ple-00001-of-00003.safetensors"))
        Self.assertValidationError(.offsetOverflow) { try CaleCheckpointManifestCore.load(from: root) }

        let outside = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: outside) }
        let extPLE = outside.appending(component: "ple.json")
        try pleJSON.write(to: extPLE)
        try FileManager.default.removeItem(at: root.appending(component: "ple-store.json"))
        try FileManager.default.createSymbolicLink(at: root.appending(component: "ple-store.json"), withDestinationURL: extPLE)
        Self.assertValidationError(.symlinkEscape) { try CaleCheckpointManifestCore.load(from: root) }

        let rcmRoot = try Self.makeTempDir()
        defer { try? FileManager.default.removeItem(at: rcmRoot) }
        try Data(repeating: 0, count: 256).write(to: rcmRoot.appending(component: "core_3b.safetensors"))
        let rcmManifest = Self.sampleRCMBF16JSON(file: "core_3b.safetensors")
        try rcmManifest.write(to: rcmRoot.appending(component: "core_3b.manifest.json"))
        let loadedRCM = try CaleCheckpointManifestCore.load(from: rcmRoot)
        #expect(loadedRCM.format == .coldStandaloneRCMBF16v2 && loadedRCM.topology.dropLayers == [3, 16, 24, 30])
    }

    @Test("Round-trips CaleCheckpointManifest, CaleLayerBucketSpec, CalePLEStoreSpec, and CaleManifestValidationIssue through JSON Codable")
    func roundTripsManifestTypesThroughCodable() throws {
        let original = try CaleCheckpointManifestCore.parse(
            manifestData: Self.sampleCartridgeJSON(),
            pleStoreData: Self.samplePLEStoreJSON(weightOffset: 5_368_709_120)
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let encoded = try encoder.encode(original)
        let decoded = try JSONDecoder().decode(CaleCheckpointManifest.self, from: encoded)
        #expect(decoded == original && CaleCheckpointManifestCore.validate(decoded).isEmpty)

        let rcmOriginal = try CaleCheckpointManifestCore.parse(manifestData: Self.sampleRCMBF16JSON())
        let rcmEncoded = try encoder.encode(rcmOriginal)
        let rcmDecoded = try JSONDecoder().decode(CaleCheckpointManifest.self, from: rcmEncoded)
        #expect(rcmDecoded == rcmOriginal && CaleCheckpointManifestCore.validate(rcmDecoded).isEmpty)

        let issue = CaleManifestValidationIssue(code: .symlinkEscape, field: "weight_files[0]", message: "symlinks forbidden")
        let issueEncoded = try encoder.encode(issue)
        let issueDecoded = try JSONDecoder().decode(CaleManifestValidationIssue.self, from: issueEncoded)
        #expect(issueDecoded == issue)
    }
}

extension W44CaleCheckpointManifestTests {
    @Test("Reject invalid counts before checking mask padding or inferring the dropped layers")
    func extremeManifestCounts() {
        var spec = CartridgeSpec()
        spec.experts = "[\(Int.max), 1, 1]"
        Self.assertValidationError(.invalidBucketExpertCounts) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(spec))
        }
        let source = String(decoding: Self.sampleRCMBF16JSON(), as: UTF8.self)
        let edited = source.replacingOccurrences(of: "38, 39]", with: "38, \(Int.max)]")
        Self.assertValidationError(.invalidDropLayers) {
            try CaleCheckpointManifestCore.parse(manifestData: Data(edited.utf8))
        }
        let badDrop = Self.sampleRCMBF16JSON(dropLayersField: #""drop_layers": [512],"#)
        Self.assertValidationError(.invalidDropLayers) {
            try CaleCheckpointManifestCore.parse(manifestData: badDrop)
        }
    }

    @Test("Reject extreme PLE widths and bit counts before computing packed columns")
    func extremePLEGeometry() {
        let ple = String(decoding: Self.samplePLEStoreJSON(), as: UTF8.self)
        let width = ple.replacingOccurrences(of: #""row_width": 128"#, with: "\"row_width\": \(Int.max)")
        let bits = ple.replacingOccurrences(of: #""bits": 4"#, with: "\"bits\": \(Int.min)")
        Self.assertValidationError(.invalidPLEStore) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(), pleStoreData: Data(width.utf8))
        }
        Self.assertValidationError(.invalidQuantFormat) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(), pleStoreData: Data(bits.utf8))
        }
    }

    @Test("Each packed expert has one donor and a donor cannot choose two buckets", arguments: [
        "[[0, -1, 0, -1], [-1, 0, -1, -1], [-1, -1, -1, 0]]",
        "[[0, -1, 1, -1], [0, -1, -1, -1], [-1, -1, -1, 0]]",
        "[[0, -1, -1, -1], [-1, 0, -1, -1], [-1, -1, -1, 0]]",
    ])
    func inconsistentRemap(_ remap: String) {
        var spec = CartridgeSpec()
        spec.remap = remap
        Self.assertValidationError(.invalidRemapIndex) {
            try CaleCheckpointManifestCore.parse(manifestData: Self.sampleCartridgeJSON(spec))
        }
    }
}

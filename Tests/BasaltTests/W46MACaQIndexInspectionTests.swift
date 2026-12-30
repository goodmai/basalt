import Foundation
import Testing
@testable import BasaltCore

@Suite("MACaQ packed index inspection (#1779)")
struct W46MACaQIndexInspectionTests {
    typealias Tensor = ModelInspector.Tensor

    private func report(_ tensors: [String: Tensor], _ entry: [String: Any], top: String? = nil) -> ModelInspector.Report {
        var manifest: [String: Any] = ["version": 1, "modules": ["layers.0.q_proj": entry]]
        manifest["vq_layout"] = top
        return inspect(tensors, ["macaq_quantization": manifest])
    }

    private func module(_ layout: MACaQVQLayout, _ bits: Int, group: Int = 64) -> [String: Any] {
        var entry: [String: Any] = [
            "bits": bits, "group_size": group, "mode": "affine", "codebook_size": layout.defaultCodebookSize,
            "vq_layout": layout.rawValue, "vector_dim": layout.vectorDim, "num_codebooks": layout.numCodebooks,
        ]
        if layout.isSigned { entry["vq_sign_bits"] = 4 }
        return entry
    }

    private func tensors(_ layout: MACaQVQLayout, words: Int, groups: Int = 48) -> [String: Tensor] {
        let shape = layout.codebookShape(entries: layout.defaultCodebookSize)
        return [
            "model.layers.0.q_proj.weight": Tensor(dtype: "U32", shape: [1024, words], end: 0),
            "model.layers.0.q_proj.scales": Tensor(dtype: "BF16", shape: [1024, groups], end: 0),
            "model.layers.0.q_proj.codebook": Tensor(dtype: "BF16", shape: shape, end: 0),
        ]
    }

    @Test(arguments: [
        (MACaQVQLayout.singleU8, 2, 192), (.residual2x8, 4, 384), (.dim2U8, 4, 384),
        (.sign4U8, 3, 288), (.sign4U9, 3, 312), (.singleU16, 4, 384),
    ])
    func legacyAndCanonicalTags(layout: MACaQVQLayout, width: Int, words: Int) {
        for tag in [4, width] {
            let config = module(layout, tag)
            let result = report(tensors(layout, words: words), config)
            #expect(result.intact && result.errors.isEmpty)
            #expect(result.detectedBitWidth == width)
            #expect(result.quantizationMode == "macaq")
            #expect(!report(tensors(layout, words: words + 1), config).intact)
            #expect(!report(tensors(layout, words: words - 1), config).intact)
        }
    }

    @Test func fractionalSignCodePadsOncePerRow() {
        var config = module(.sign4U9, 4, group: 32)
        config["vq_layout"] = nil
        let actual = tensors(.sign4U9, words: 4, groups: 1)
        let result = report(actual, config, top: "sign4_u9")
        #expect(result.intact && result.detectedBitWidth == 3)
        #expect(result.bitWidthDescription.contains("3.25"))
        #expect(!report(tensors(.sign4U9, words: 3, groups: 1), config, top: "sign4_u9").intact)
    }

    @Test func nativeRowsPreserveFractionalVectorRate() {
        var mixed = tensors(.sign4U9, words: 4, groups: 1)
        mixed["head.weight"] = Tensor(dtype: "U8", shape: [1, 110], end: 110)
        let config: [String: Any] = [
            "macaq_quantization": ["modules": ["layers.0.q_proj": module(.sign4U9, 3, group: 32)]],
            "gguf_quantization": ["head": ["type": "q3K"]],
        ]
        let result = inspect(mixed, config)
        #expect(result.intact && result.detectedBitWidth == 3)
        #expect(result.bitWidthDescription.contains("3.25-bit MACaQ vector indices"))
        #expect(result.bitWidthDescription.contains("Q3_K"))
        mixed["model.layers.0.q_proj.codebook"] = nil
        #expect(!inspect(mixed, config).intact)
    }

    @Test func layoutCannotHideInvalidMetadata() {
        let valid = tensors(.singleU8, words: 192)
        let config = module(.singleU8, 4)
        for (key, value) in ["bits": 3, "group_size": 0, "codebook_size": 512, "vector_dim": 2, "num_codebooks": 2] {
            var bad = config
            bad[key] = value
            #expect(!report(valid, bad).intact)
        }
        #expect(!report(valid, config, top: "residual_2x8").intact)
        #expect(!report(tensors(.singleU8, words: 192, groups: .max), config).intact)
        for key in valid.keys {
            var missing = valid
            missing[key] = nil
            #expect(!report(missing, config).intact)
        }
    }

    private func inspect(_ tensors: [String: Tensor], _ config: [String: Any]) -> ModelInspector.Report {
        var scan = ModelInspector.ShardScan()
        let header = ModelInspector.SafetensorsHeader(tensors: tensors, metadata: [:])
        scan.record("m.safetensors", .present(sizeBytes: 4096, header: .success(header)))
        return ModelInspector.Report(modelId: "m", path: "/m", scan: scan, config: config)
    }

    @Test
    func mixedProjectionAndEmbeddingGroups() throws {
        let config: [String: Any] = [
            "quantization": ["bits": 4, "group_size": 64],
            "macaq_quantization": ["modules": [
                "layers.0.q_proj": ["mode": "mxfp4", "bits": 4, "group_size": 32] as [String: Any],
                "missing": ["mode": "affine", "bits": 8, "group_size": 128],
            ]],
        ]
        var tensors = [
            "model.layers.0.q_proj.weight": Tensor(dtype: "U32", shape: [2048, 128], end: 0),
            "model.layers.0.q_proj.scales": Tensor(dtype: "U8", shape: [2048, 32], end: 0),
        ]
        let projection = inspect(tensors, config)
        #expect(projection.intact && projection.detectedBitWidth == 4)
        #expect(projection.groupSize == 32 && projection.groupSizes == nil)
        let old = try JSONEncoder().encode(projection)
        let decoded = try JSONDecoder().decode(ModelInspector.Report.self, from: old)
        #expect(decoded.groupSize == 32 && decoded.groupSizes == nil)

        tensors["model.embed_tokens.weight"] = Tensor(dtype: "U32", shape: [151936, 128], end: 0)
        tensors["model.embed_tokens.scales"] = Tensor(dtype: "BF16", shape: [151936, 16], end: 0)
        tensors["model.embed_tokens.biases"] = Tensor(dtype: "BF16", shape: [151936, 16], end: 0)
        let mixed = inspect(tensors, config)
        #expect(mixed.intact && mixed.detectedBitWidth == 4)
        #expect(mixed.quantizationMode == "macaq")
        #expect(mixed.groupSize == nil)
        #expect(mixed.groupSizes == [32, 64])
        let data = try JSONEncoder().encode(mixed)
        let fields = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(fields["groupSize"] == nil)
        #expect(fields["groupSizes"] as? [Int] == [32, 64])
    }

    @Test
    func uniformVectorRateCanHaveMixedGroupSizes() {
        let left = tensors(.singleU8, words: 192)
        let right = left.map { ($0.key.replacingOccurrences(of: "layers.0", with: "layers.1"), $0.value) }
        var both = left.merging(right) { _, rhs in rhs }
        both["model.layers.1.q_proj.scales"] = Tensor(dtype: "BF16", shape: [1024, 96], end: 0)
        let modules = [
            "layers.0.q_proj": module(.singleU8, 2),
            "layers.1.q_proj": module(.singleU8, 2, group: 32),
        ]
        let result = inspect(both, ["macaq_quantization": ["modules": modules]])
        #expect(result.intact && result.detectedBitWidth == 2)
        #expect(result.groupSize == nil && result.groupSizes == [32, 64])
        #expect(result.bitWidthDescription.contains("vector indices"))
    }
}

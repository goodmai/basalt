import Foundation
import Testing
@testable import BasaltCore

@Suite("Native GGUF inspection (#1779)")
struct ModelInspectorGGUFTests {
    private typealias Tensor = ModelInspector.Tensor

    private func inspect(_ tensors: [String: Tensor], _ config: [String: Any]) -> ModelInspector.Report {
        var scan = ModelInspector.ShardScan()
        let header = ModelInspector.SafetensorsHeader(tensors: tensors, metadata: [:])
        scan.record("model.safetensors", .present(sizeBytes: 4096, header: .success(header)))
        return ModelInspector.Report(modelId: "m", path: "/m", scan: scan, config: config)
    }

    @Test(arguments: [
        ("q4K", 144, 4, "Q4_K"), ("q6K", 210, 6, "Q6_K"), ("iq4XS", 136, 4, "IQ4_XS"),
        ("q8_0", 34, 8, "Q8_0"), ("mxfp4", 17, 4, "MXFP4"),
    ])
    func nativeRows(type: String, bytes: Int, bits: Int, label: String) {
        let tensors = ["l0.weight": Tensor(dtype: "U8", shape: [1, bytes], end: bytes)]
        let result = inspect(tensors, ["gguf_quantization": ["l0": ["type": type]]])
        #expect(result.intact && result.errors.isEmpty)
        #expect(result.detectedBitWidth == bits)
        #expect(result.bitWidthDescription.contains(label))
        #expect(result.quantizationMode == "gguf")
        #expect(result.tensorDtype == "U8" && result.groupSize == nil)
        #expect(inspect(tensors, [:]).detectedBitWidth == 8)
    }

    @Test func mixedProjectionsAndExperts() {
        let tensors = [
            "l0.weight": Tensor(dtype: "U8", shape: [1, 144], end: 144),
            "l1.weight": Tensor(dtype: "U8", shape: [2, 3, 420], begin: 144, end: 2664),
        ]
        let manifest = ["l0": ["type": "q4K"], "l1": ["type": "q6K"]]
        let result = inspect(tensors, ["gguf_quantization": manifest])
        #expect(result.intact && result.detectedBitWidth == 6)
        #expect(result.bitWidthDescription.contains("mixed 4/6-bit"))
        #expect(result.bitWidthDescription.contains("Q4_K") && result.bitWidthDescription.contains("Q6_K"))
    }

    @Test func nativeFormatsMatchCatalog() {
        for type in GGMLType.allCases where type.block.elements > 1 {
            let weight = Tensor(dtype: "U8", shape: [1, type.block.bytes], end: type.block.bytes)
            let result = inspect(["l0.weight": weight], ["gguf_quantization": ["l0": ["type": type.name]]])
            #expect(result.intact && result.detectedBitWidth > 0, "\(type.name)")
        }
    }

    @Test func absentAndEmptyManifestsPreserveOrdinaryStorage() {
        let tensors = ["l0.weight": Tensor(dtype: "U8", shape: [1, 144], end: 144)]
        let manifests: [Any] = [NSNull(), [String: Any]()]
        for manifest in manifests {
            let result = inspect(tensors, ["gguf_quantization": manifest])
            #expect(result.intact && result.detectedBitWidth == 8 && result.quantizationMode == nil)
        }
        let native = inspect(tensors, [
            "gguf_quantization": ["l0": ["type": "q4K"]],
            "quantization": ["mode": "affine", "bits": 8, "group_size": 64],
        ])
        #expect(native.intact && native.detectedBitWidth == 4)
        #expect(native.quantizationMode == "gguf" && native.groupSize == nil)
    }

    @Test func nativeWidthCannotMaskContradictoryAffineClaim() {
        let tensors = [
            "l0.weight": Tensor(dtype: "U32", shape: [1, 32], end: 128),
            "l0.scales": Tensor(dtype: "BF16", shape: [1, 4], begin: 128, end: 136),
            "l1.weight": Tensor(dtype: "U8", shape: [1, 210], begin: 136, end: 346),
        ]
        var config: [String: Any] = [
            "gguf_quantization": ["l1": ["type": "q6K"]],
            "quantization": ["mode": "affine", "bits": 4, "group_size": 64],
        ]
        let result = inspect(tensors, config)
        #expect(result.intact && result.detectedBitWidth == 6 && result.groupSize == 64)
        #expect(result.bitWidthDescription.contains("mixed 4/6-bit"))
        #expect(result.bitWidthDescription.contains("Q6_K"))
        config["quantization"] = ["bits": 4, "group_size": 64]
        let implicit = inspect(tensors, config)
        #expect(implicit.intact && implicit.quantizationMode == nil)
        #expect(implicit.bitWidthDescription.contains("measured non-GGUF weights"))
        config["quantization"] = ["mode": "affine", "bits": 6, "group_size": 64]
        #expect(!inspect(tensors, config).intact)
    }

    @Test func nativeManifestFieldsMatchLoaderTypes() {
        let tensors = ["l0.weight": Tensor(dtype: "U8", shape: [1, 144], end: 144)]
        let entry: [String: Any] = ["type": "q4K", "input_order": true, "pre_scale": false, "hadamard_block": 32, "dtype": "bfloat16"]
        #expect(inspect(tensors, ["gguf_quantization": ["l0": entry]]).intact)
        let invalid: [String: Any] = ["input_order": "yes", "pre_scale": 1, "hadamard_block": true, "dtype": 8]
        for (key, value) in invalid {
            var bad = entry
            bad[key] = value
            #expect(!inspect(tensors, ["gguf_quantization": ["l0": bad]]).intact)
        }
        #expect(!inspect(tensors, ["gguf_quantization": 1]).intact)
    }

    @Test func invalidPackedRows() {
        let config = ["gguf_quantization": ["l0": ["type": "q4K"]]]
        let rows = [
            Tensor(dtype: "U8", shape: [144], end: 144),
            Tensor(dtype: "U8", shape: [1, 143], end: 143),
            Tensor(dtype: "U8", shape: [1, 144], end: 143),
            Tensor(dtype: "I8", shape: [1, 144], end: 144),
            Tensor(dtype: "U8", shape: [0, 144], end: 0),
            Tensor(dtype: "U8", shape: [Int.max, 2, 144], end: 144),
        ]
        for row in rows {
            let result = inspect(["l0.weight": row], config)
            #expect(!result.intact && result.detectedBitWidth == 0)
        }
        let valid = ["l0.weight": Tensor(dtype: "U8", shape: [1, 144], end: 144)]
        #expect(!inspect(valid, ["gguf_quantization": ["missing": ["type": "q4K"]]]).intact)
        #expect(!inspect(valid, ["gguf_quantization": ["l0": ["type": "unknown"]]]).intact)
        #expect(!inspect(valid, ["gguf_quantization": ["l0": ["type": "f16"]]]).intact)
    }
}

import Testing
@testable import BasaltCore

@Suite("Packed weight inspection")
struct ModelInspectorPackedTests {
    private typealias Tensor = ModelInspector.Tensor

    private func tensor(_ dtype: String, _ shape: [Int]) -> Tensor {
        var count = ["U16": 2, "F16": 2, "BF16": 2, "F32": 4, "U32": 4][dtype] ?? 1
        for n in shape {
            guard n > 0 && n <= Int.max / count else { return Tensor(dtype: dtype, shape: shape, end: 0) }
            count *= n
        }
        return Tensor(dtype: dtype, shape: shape, end: count)
    }

    private func report(_ json: [String: Any], _ tensors: [String: Tensor], _ metadata: [String: String] = [:]) -> ModelInspector.Report {
        var scan = ModelInspector.ShardScan()
        let header = ModelInspector.SafetensorsHeader(tensors: tensors, metadata: metadata)
        scan.record("model.safetensors", .present(sizeBytes: 1024, header: .success(header)))
        return ModelInspector.Report(modelId: "test", path: "test", scan: scan, config: json)
    }

    private func lamq(_ method: String, _ bits: Int, plan: String = "uniform") -> [String: Any] {
        let target = ["nested4", "rtr0p5"].contains(method) ? method : "\(method)\(bits)"
        return ["lamq_quantization": [
            "format": "lamq-packed-1", "target": "lamq:\(target)", "method": method,
            "bits": bits, "quant_plan": plan,
        ]]
    }

    @Test("D4S4 measures the packed rows and checks every companion")
    func d4s4() {
        let json = ["quantization": ["quant_method": "d4s4"]]
        var tensors = [
            "q.codes": tensor("U8", [8, 32]), "q.ladder": tensor("F16", [16]),
            "q.ladder_indices": tensor("U8", [8, 1]), "q.table": tensor("I8", [256, 4]),
            "q.row_scales": tensor("F32", [8]), "embed.weight": tensor("BF16", [128, 128]),
        ]
        let valid = report(json, tensors)
        #expect(valid.intact && valid.detectedBitWidth == 2)
        #expect(valid.groupSize == 64)
        #expect(valid.bitWidthDescription.contains("measured"))
        for key in tensors.keys where key.hasPrefix("q.") {
            let partial = tensors.filter { $0.key != key }
            #expect(!report(json, partial).intact)
        }
        let wrong: [String: Any] = ["quantization_config": ["quant_method": "lattice:d4", "bits": 4]]
        #expect(!report(wrong, tensors).intact)
        tensors["q.table"] = Tensor(dtype: "I8", shape: [256, 4], end: 1023)
        #expect(!report(json, tensors).intact)
        tensors["q.table"] = tensor("U8", [256, 4])
        #expect(!report(json, tensors).intact)
        tensors["q.table"] = tensor("I8", [256, 4])
        tensors["q.codes"] = tensor("U8", [8, Int.max])
        #expect(!report(json, tensors).intact)
    }

    @Test("MXFP6 validates expert dimensions, block counts and E8M0 scales", arguments: MXFP6Format.allCases)
    func mxfp6(format: MXFP6Format) {
        let section: [String: Any] = [
            "mode": format.configTag, "quant_method": format.configTag, "group_size": 32, "bits": 6,
            "element_format": format.rawValue, "scale_dtype": "e8m0",
        ]
        let json = ["quantization": section]
        var tensors = [
            "a.weight": tensor("U8", [16, 96]), "a.scales": tensor("U8", [16, 4]),
            "b.weight": tensor("U8", [8, 16, 48]), "b.scales": tensor("U8", [8, 16, 2]),
            "norm.weight": tensor("F32", [128]),
        ]
        let valid = report(json, tensors)
        #expect(valid.intact && valid.detectedBitWidth == 6)
        #expect(valid.quantizationMode == format.configTag && valid.groupSize == 32)
        #expect(valid.bitWidthDescription.contains("2 packed layers"))
        for shape in [[8, 16, 3], [8, 16, 0], [16, 2], [8, 16, Int.max]] {
            tensors["b.scales"] = tensor("U8", shape)
            #expect(!report(json, tensors).intact)
        }
        tensors["b.scales"] = tensor("F16", [8, 16, 2])
        #expect(!report(json, tensors).intact)
        tensors.removeValue(forKey: "b.scales")
        #expect(!report(json, tensors).intact)
    }

    @Test("LAMQ LM4 uses the plane count, checks uniform plans and measures mixed groups")
    func lamqWidths() {
        let json = lamq("lm", 4)
        var tensors = [
            "q.lamq_codes": tensor("U8", [32, 16, 4]),
            "q.lamq_scales": tensor("F16", [32, 2]),
        ]
        let valid = report(json, tensors)
        #expect(valid.intact && valid.detectedBitWidth == 4 && valid.groupSize == 64)
        #expect(valid.quantizationMode == "lamq")
        tensors["v.lamq_codes"] = tensor("U8", [4, 8, 16, 6])
        tensors["v.lamq_scales"] = tensor("F16", [4, 8, 4])
        #expect(!report(json, tensors).intact)
        let mixed = report(lamq("lm", 4, plan: "knapsack"), tensors)
        #expect(mixed.intact && mixed.groupSizes == [32, 64])
        #expect(mixed.bitWidthDescription.contains("mixed 4/6-bit"))
        tensors["v.lamq_codes"] = tensor("U8", [4, 8, 16, 7])
        #expect(!report(lamq("lm", 4, plan: "knapsack"), tensors).intact)
        tensors.removeValue(forKey: "v.lamq_codes")
        #expect(!report(json, tensors).intact)
    }

    @Test("LAMQ trellis, sub-bit and nested storage use distinct matrix layouts")
    func lamqPlanes() {
        let trellis = [
            "x.lamq_codes": tensor("U8", [32, 16, 3]),
            "x.lamq_scales": tensor("F16", [32, 2]),
        ]
        for method in ["rtr", "ht"] {
            #expect(report(lamq(method, 3), trellis).detectedBitWidth == 3)
        }
        let half = [
            "x.lamq_codes": tensor("U32", [32, 2]),
            "x.lamq_scales": tensor("F16", [32]),
        ]
        let result = report(lamq("rtr0p5", 0), half)
        #expect(result.intact && result.bitWidthDescription.contains("0.5-bit"))
        #expect(!report(lamq("nested4", 4), half).intact)
        let nested = [
            "x.lamq_codes": tensor("U8", [32, 4, 16]),
            "x.lamq_scales": tensor("F16", [32]),
        ]
        #expect(report(lamq("nested4", 4), nested).detectedBitWidth == 4)
        #expect(!report(lamq("rtr0p5", 0), nested).intact)
    }

    @Test("LAMQ embedding buckets measure their own rates and need contiguous compatible pairs")
    func buckets() {
        let config = lamq("lm", 4)
        var buckets = [String: Tensor]()
        for (index, bits) in [8, 4, 2].enumerated() {
            buckets["e.lamq_bucket_\(index)_codes"] = tensor("U8", [8, 16, bits])
            buckets["e.lamq_bucket_\(index)_scales"] = tensor("F16", [8, 2])
        }
        let measured = report(config, buckets)
        #expect(measured.intact && measured.groupSize == 64)
        #expect(measured.bitWidthDescription.contains("mixed 2/4/8-bit"))
        var wrong = buckets
        wrong["e.lamq_bucket_0_scales"] = tensor("F16", [8, 4])
        #expect(!report(config, wrong).intact)
        wrong = buckets
        wrong["e.lamq_bucket_0_codes"] = tensor("U8", [8, 16, 9])
        #expect(!report(config, wrong).intact)
        wrong = buckets
        wrong["e.lamq_bucket_-1_codes"] = tensor("U8", [8, 16, 4])
        #expect(!report(config, wrong).intact)
        buckets.removeValue(forKey: "e.lamq_bucket_1_scales")
        #expect(!report(config, buckets).intact)
        buckets.removeValue(forKey: "e.lamq_bucket_1_codes")
        #expect(!report(config, buckets).intact)
    }
}

extension ModelInspectorPackedTests {
    private var hiFloat4: [String: Any] {
        ["quantization": [
            "quant_method": "hifloat4", "mode": "hifloat4", "bits": 4,
            "group1_size": 64, "group2_size": 16,
        ]]
    }

    private func hiFloat4Metadata(_ columns: Int = 65) -> [String: String] {
        ["hifloat4.q": """
        {"is3D":true,"originalDType":"bfloat16","layout":{"experts":1,"originalRows":3,\
        "originalColumns":\(columns),"paddedColumns":128,"group1Size":64,"group2Size":16}}
        """]
    }

    private var hiFloat4Components: [String: Tensor] {
        [
            "q.codes": tensor("U8", [1, 3, 64]), "q.s0": tensor("F32", [1]),
            "q.s1": tensor("U8", [1, 3, 2]), "q.s2": tensor("U16", [1, 3, 8]),
        ]
    }

    @Test("HiFloat4 requires the native layout and all four components")
    func hiFloat4Layers() {
        let header = hiFloat4Metadata()
        let components = hiFloat4Components
        let valid = report(hiFloat4, components, header)
        #expect(valid.intact && valid.detectedBitWidth == 4 && valid.groupSize == 64)
        #expect(valid.bitWidthDescription.contains("1 packed layer"))
        for key in components.keys {
            #expect(!report(hiFloat4, components.filter { $0.key != key }, header).intact)
        }
        for metadata in [[:], ["hifloat4.q": "{}"], hiFloat4Metadata(64), hiFloat4Metadata(.max)] {
            #expect(!report(hiFloat4, components, metadata).intact)
        }
        var wrong = components
        for bad in [tensor("F16", [1, 3, 8]), tensor("U16", [1, 8, 3]), tensor("U16", [3, 8])] {
            wrong["q.s2"] = bad
            #expect(!report(hiFloat4, wrong, header).intact)
        }
        wrong = components
        wrong["q.weight"] = tensor("BF16", [1, 3, 65])
        #expect(!report(hiFloat4, wrong, header).intact)
    }

    @Test("Identical repeated shard descriptors work across splits and conflicting descriptors fail")
    func hiFloat4Shards() {
        let tensors = hiFloat4Components
        var scan = ModelInspector.ShardScan()
        let a = ModelInspector.SafetensorsHeader(tensors: tensors.filter { $0.key != "q.s2" }, metadata: hiFloat4Metadata())
        scan.record("a.safetensors", .present(sizeBytes: 512, header: .success(a)), tensorPrefix: "image/")
        for columns in [65, 66] {
            var pair = scan
            let b = ModelInspector.SafetensorsHeader(tensors: tensors.filter { $0.key == "q.s2" }, metadata: hiFloat4Metadata(columns))
            pair.record("b.safetensors", .present(sizeBytes: 256, header: .success(b)), tensorPrefix: "image/")
            let measured = ModelInspector.Report(modelId: "test", path: "test", scan: pair, config: hiFloat4)
            #expect(measured.intact == (columns == 65))
        }
    }

    @Test("Native FP8 requires granularity-specific scale tensors", arguments: FP8ScaleGranularity.allCases)
    func fp8Layers(granularity: FP8ScaleGranularity) {
        let perChannel = granularity == .perChannel
        let fmt = perChannel ? "e4m3" : "e5m2"
        let metadata = ["basalt_fp8_mode": "fp8_" + fmt]
        let config: [String: Any] = ["quantization_config": [
            "quant_method": "fp8", "fmt": fmt, "scale_granularity": granularity.rawValue,
            "bits": 8, "activation_scheme": "dynamic",
        ]]
        var layers = ["q.weight": tensor("U8", [2, 8, 16]), "bias.weight": tensor("F32", [2])]
        #expect(!report(config, layers, metadata).intact)
        layers["q.weight_scale"] = tensor("F32", perChannel ? [2, 8, 1] : [1])
        let valid = report(config, layers, metadata)
        #expect(valid.intact && valid.detectedBitWidth == 8 && valid.groupSize == nil)
        #expect(valid.bitWidthDescription.contains("1 packed layer"))
        #expect(!report(config, layers, ["basalt_fp8_mode": "mxfp8"]).intact)
        layers["q.weight_scale"] = tensor("F32", perChannel ? [2, 1, 8] : [1, 1])
        #expect(!report(config, layers, metadata).intact)
        layers["q.weight"] = tensor("F8_E4M3FN", [2, 8, 16])
        #expect(report(config, layers).intact)
    }

    @Test("MXFP8 uses one E8M0 value per 32 weights")
    func mxFP8Layers() {
        let metadata = ["basalt_fp8_mode": "mxfp8"]
        let config: [String: Any] = ["quantization_config": [
            "quant_method": "mxfp8", "fmt": "e4m3", "bits": 8, "activation_scheme": "dynamic", "mode": "mxfp8",
            "scale_granularity": "block32", "group_size": 32, "weight_block_size": [1, 32],
        ]]
        var layers = ["q.weight": tensor("U8", [8, 64]), "q.weight_scale_inv": tensor("U8", [8, 2])]
        let valid = report(config, layers, metadata)
        #expect(valid.intact && valid.groupSize == 32 && valid.quantizationMode == "mxfp8")
        layers["q.weight"] = tensor("U8", [8, 65])
        #expect(!report(config, layers, metadata).intact)
        layers["q.weight"] = tensor("U8", [8, 64])
        layers["q.weight_scale_inv"] = tensor("F32", [8, 2])
        #expect(!report(config, layers, metadata).intact)
    }
}

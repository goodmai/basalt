import Testing
@testable import BasaltCore

@Suite("Strata-SK packed manifest and row geometry (#1847)")
struct W50StrataSKManifestTests {
    private static func config(_ bpw: Double, _ code: String? = nil) -> [String: Any] {
        var section: [String: Any] = ["quant_method": "strata-sk", "bpw": bpw]
        section["sk_code"] = code
        return ["quantization_config": section]
    }

    private static func packed(_ bytes: Int) -> [String: ModelInspector.Tensor] {
        ["q.weight": .init(dtype: "U8", shape: [4, bytes], begin: 0, end: 4 * bytes)]
    }

    @Test("An omitted code uses the converter's superblock size and measured storage rate")
    func implicitCode() throws {
        let config = Self.config(3)
        let valid = Self.packed(102)
        let verdict = try #require(ModelInspector.measureNativePacked(tensors: valid, config: config))
        #expect(verdict.bits == 3)
        #expect(verdict.description == "3.19-bit strata-sk (measured over 1 packed layer)")
        let rate = try #require(ModelFitAnalyzer.packedRateDescriptor(from: config, tensors: valid))
        #expect(rate.bytesPerWeight == 102.0 / 256)
        #expect(ModelFitAnalyzer.packedRateDescriptor(from: config) == rate)
        let incompatible = Self.packed(262)
        #expect(ModelInspector.measureNativePacked(tensors: incompatible, config: config) == .invalid)
        #expect(ModelFitAnalyzer.packedRateDescriptor(from: config, tensors: incompatible) == nil)
    }

    @Test("An explicit code must agree with the requested BPW")
    func conflictingCode() {
        let config = Self.config(8, "S3_K")
        #expect(ModelFitAnalyzer.packedRateDescriptor(from: config) == nil)
        #expect(ModelInspector.measureNativePacked(tensors: Self.packed(102), config: config) == .invalid)
    }

    @Test("Explicit two-bit variants are valid at the exact midpoint", arguments: ["S2_K", "S2_E8P"])
    func twoBitVariants(code: String) throws {
        let config = Self.config(2, code)
        let rate = try #require(ModelFitAnalyzer.packedRateDescriptor(from: config, tensors: Self.packed(70)))
        #expect(rate.nominalBits == 2)
        #expect(rate.bytesPerWeight == 70.0 / 256)
        #expect(rate.format == "strata-sk:\(code)")
    }

    @Test("A split layer cannot hide a duplicate packed weight", arguments: [102, 103])
    func duplicatePayload(bytes: Int) {
        let config = Self.config(3, "S3_K")
        var tensors = Self.packed(bytes)
        tensors["q.codes"] = .init(dtype: "U8", shape: [4, 96], begin: 0, end: 384)
        tensors["q.scales"] = .init(dtype: "F16", shape: [4, 4], begin: 384, end: 416)
        #expect(ModelInspector.measureNativePacked(tensors: tensors, config: config) == .invalid)
        tensors["q.weight"] = nil
        #expect(ModelInspector.measureNativePacked(tensors: tensors, config: config)?.bits == 3)
    }

    @Test("Method and mode must not name different packed formats", arguments: [
        ("strata-sk", "tfq6"), ("tfp6", "strata_sk"), ("nf4", "tfq6"), ("strata-sk", "nf4"),
    ])
    func mismatchedTags(method: String, mode: String) {
        let config: [String: Any] = ["quantization_config": [
            "quant_method": method, "mode": mode, "rate_x2": 6, "bpw": 3, "block_size": 64,
        ] as [String: Any]]
        guard case .conflict = ModelInspector.resolvePackedManifest(config) else {
            Issue.record("Conflicting native formats must not be resolved by tag order")
            return
        }
        #expect(ModelFitAnalyzer.packedRateDescriptor(from: config) == nil)
    }

    @Test("Two spellings of the same format agree")
    func compatibleTags() {
        let config: [String: Any] = ["quantization_config": [
            "quant_method": "Strata-SK", "mode": "strata_sk", "bpw": 3,
        ] as [String: Any]]
        #expect(ModelInspector.measureNativePacked(tensors: Self.packed(102), config: config)?.bits == 3)
    }
}

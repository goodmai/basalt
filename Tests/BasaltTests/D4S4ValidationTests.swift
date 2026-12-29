import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("D4S4 payload and Uzu validation", .serialized)
struct D4S4ValidationTests {
    private static let key = "emb.output_hadamard_factors"

    private func tensors() -> [String: MLXArray] {
        [
            "emb.codes": MLXArray.zeros([2, 32], dtype: .uint8),
            "emb.row_scales": MLXArray([Float(1), 2]),
            "emb.ladder_indices": MLXArray.zeros([2, 1], dtype: .uint8),
            "emb.ladder": MLXArray.ones([16], dtype: .float16),
            "emb.table": MLXArray.ones([256, 4], dtype: .int8),
            Self.key: MLXArray.ones([128], dtype: .int32),
        ]
    }

    private func decode(
        _ arrays: [String: MLXArray],
        spec: UzuWeightMatrixSpec = .d4s4(layout: .outputInput),
        dtype: DType = .float32
    ) throws(BasaltError) -> MLXArray {
        var consumed = Set<String>()
        let request = UzuMatrixDecodeRequest(spec: spec, prefix: "emb", dtype: dtype)
        return try UzuCheckpointReader.decodeSpecMatrix(request, arrays: arrays, consumed: &consumed)
    }

    @Test
    func hadamardRejectsBroadcastNonSignsAndNonfinite() throws {
        var arrays = tensors()
        let valid = try decode(arrays).asArray(Float.self)
        try #require(valid.count == 256)
        #expect(valid.contains { $0 != 0 })
        for factors in [
            MLXArray.ones([1], dtype: .int32),
            MLXArray.ones([2, 128], dtype: .float32),
            MLXArray.zeros([128], dtype: .bfloat16),
            MLXArray([Float](repeating: .nan, count: 128)),
            MLXArray.ones([128], dtype: .uint8),
        ] {
            arrays[Self.key] = factors
            #expect(throws: BasaltError.self) { _ = try decode(arrays) }
        }
        arrays[Self.key] = nil
        #expect(throws: BasaltError.self) { _ = try decode(arrays) }
    }

    @Test
    func corruptCompanions() {
        let arrays = tensors()
        let invalid: [(String, MLXArray)] = [
            ("codes", .zeros([2, 32], dtype: .float32)),
            ("row_scales", MLXArray([Float(1), .nan])),
            ("row_scales", MLXArray([Float(1), .infinity])),
            ("row_scales", .ones([1, 2], dtype: .float32)),
            ("ladder_indices", .zeros([2, 1], dtype: .float32)),
            ("ladder", MLXArray([Float16](repeating: -.infinity, count: 16))),
            ("table", .ones([4, 256], dtype: .int8)),
        ]
        for (suffix, values) in invalid {
            var damaged = arrays
            damaged["emb." + suffix] = values
            #expect(throws: BasaltError.self) { _ = try decode(damaged) }
        }
    }

    @Test
    func legacyLatticeAndPrecision() throws {
        var arrays = tensors()
        let legacy = UzuWeightMatrixSpec.lattice(kind: "d4", layout: .outputInput)
        #expect(throws: BasaltError.self) { _ = try decode(arrays, spec: legacy) }
        arrays[Self.key] = nil
        let expected = [Float](repeating: 1, count: 128) + [Float](repeating: 2, count: 128)
        let actual = try decode(arrays, spec: legacy).asArray(Float.self)
        #expect(actual == expected)
        let unsupported = UzuWeightMatrixSpec.lattice(kind: "other", layout: .outputInput)
        #expect(throws: BasaltError.self) { _ = try decode(arrays, spec: unsupported) }
        arrays["emb.row_scales"] = MLXArray([Float(1), 65_536])
        #expect(throws: BasaltError.self) { _ = try decode(arrays, spec: legacy, dtype: .float16) }
        let wide = try decode(arrays, spec: legacy, dtype: .bfloat16).asType(.float32).asArray(Float.self)
        #expect(wide.last == 65_536)
        arrays["emb.row_scales"] = MLXArray([Float.greatestFiniteMagnitude, 1])
        arrays["emb.ladder"] = MLXArray([Float16](repeating: 2, count: 16))
        #expect(throws: BasaltError.self) { _ = try decode(arrays, spec: legacy) }
    }
}

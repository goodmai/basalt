import BasaltCore
import MLX
import Testing
@testable import BasaltInference

@Suite
struct W40LAMQPackedDispatchTests {
    @Test
    func allEdgeTransitionsAndWordResets() {
        let table = LAMQCodebooks.trellisEdgeValues(method: "rtr", bits: 4, seed: 51)
        let lookup = PackedLookup4(name: "lamq_rtr4", table: table)
        let words = (0 ..< 256).map { UInt32($0) | 0xfe12_3400 }
        let codes = MLXArray(words, [16, 16])
        let scales = MLXArray((0 ..< 32).map { $0.isMultiple(of: 2) ? Float(1) : 0.5 }, [16, 2])
        var expected: [Float] = []
        for (index, word) in words.enumerated() {
            var state = 0
            let scale: Float = index % 16 < 8 ? 1 : 0.5
            for lane in 0 ..< 8 {
                let code = Int((word >> (4 * lane)) & 15)
                expected.append(table[16 * state + code] * scale)
                state = code
            }
        }
        let reference = MLXArray(expected, [16, 128])
        let unpacked = NF4Metal.lookupValues(codes, scales: scales, groupSize: 64, dtype: .float32, table: table)
        #expect(unpacked.asArray(Float.self) == expected)
        let registry = NativeKernelStatusRegistry()
        let identity = MLXArray.eye(128)
        for rows in [128, 1] {
            let input = identity[(128 - rows)...]
            let result = lookup.project(input, codes: codes, scales: scales, groupSize: 64, training: false, registry: registry)
            let golden = MLX.matmul(input, reference.T)
            #expect(result.shape == golden.shape)
            #expect(abs(result - golden).max().item(Float.self) < 1e-5)
        }
        if Device.defaultDevice() == .gpu {
            let hits = registry.snapshot().kernels.filter { $0.hitCount > 0 && $0.fallbackCount == 0 }
            #expect(Set(hits.map(\.name)) == ["basalt_lamq_rtr4_qmv", "basalt_lamq_rtr4_prefill_gemm"])
        }
    }
}

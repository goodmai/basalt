import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Affine grid deployment parity (#1650)", .serialized)
struct QATGridParityTests {
    private static func matrix() -> MLXArray {
        MLXArray((0..<512).map { Float(($0 * 53) % 211) / 37 - 1.21 }).reshaped([4, 128])
    }

    @Test(arguments: [2, 3, 4, 5, 6, 8], [32, 64, 128])
    func deploymentGrid(bits: Int, group: Int) throws {
        let w = Self.matrix()
        let grid = QATGridSpec(kind: .affine, bits: bits, groupSize: group)
        try grid.validate()
        for dtype in [DType.float32, .bfloat16, .float16] {
            let (codes, scales, offsets) = MLX.quantized(w.asType(dtype), groupSize: group, bits: bits, mode: .affine)
            let expected = dequantized(
                codes, scales: scales, biases: offsets, groupSize: group, bits: bits, mode: .affine, dtype: .float32)
            let actual = QATFakeQuantizer.fakeQuantize(w, grid: grid, scaleDType: dtype)
            let error = abs(expected - actual).max().item(Float.self)
            #expect(error <= 2e-6, "Grid mismatch with \(dtype) scales")
        }
    }

    @Test
    func straightThrough() {
        let grid = QATGridSpec(kind: .affine, bits: 5, groupSize: 64)
        let fn = valueAndGrad { (values: [MLXArray]) -> [MLXArray] in
            [QATFakeQuantizer.fakeQuantize(values[0], grid: grid).sum()]
        }
        let (_, gradients) = fn([Self.matrix()])
        #expect(abs(gradients[0] - 1).max().item(Float.self) == 0)
    }

    @Test
    func boundedFallback() {
        let w = Self.matrix()
        for group in [0, -32, 16, Int.max] {
            let grid = QATGridSpec(kind: .affine, bits: 5, groupSize: group)
            #expect(throws: BasaltError.self) { try grid.validate() }
            let actual = QATFakeQuantizer.fakeQuantize(w, grid: grid)
            let uniform = QATFakeQuantizer.fakeQuantize(w, bits: 5, groupSize: group)
            #expect(abs(actual - uniform).max().item(Float.self) == 0)
            #expect(abs(actual - w).max().item(Float.self) > 0)
        }
        for bits in [Int.min, 0, 7, 63, Int.max] {
            let invalid = QATGridSpec(kind: .affine, bits: bits, groupSize: 64)
            #expect(throws: BasaltError.self) { try invalid.validate() }
            #expect(abs(QATFakeQuantizer.fakeQuantize(w, grid: invalid) - w).max().item(Float.self) == 0)
        }
        for x in [MLXArray(Float(2)), MLXArray.zeros([0, 32]), MLXArray.zeros([4, 0])] {
            #expect(QATFakeQuantizer.fakeQuantize(x).shape == x.shape)
            #expect(QATFakeQuantizer.fakeQuantize(x, grid: .init(kind: .affine)).shape == x.shape)
        }
    }
}

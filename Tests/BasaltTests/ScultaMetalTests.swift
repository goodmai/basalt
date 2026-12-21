import BasaltCore
import MLX
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Sculta signed mean and RMS on Metal", .serialized)
struct ScultaMetalTests {
    @Test(arguments: [0, 4, 8])
    func tinyParity(_ bits: Int) throws {
        let model = try TinyModel.make(.qwen3)
        model.train(false)
        if bits > 0 { quantize(model: model, groupSize: 32, bits: bits) }
        let view = try #require(WeightView.all(in: model).first { $0.name == XRayTensorTests.downProj })
        let before = view.array.asData(access: .copy).data
        let actual = try view.relief(row: 30, column: 95, grid: 3)
        let full = view.rows(0..<64).asType(.float32)
        #expect(actual.cells.count == 9)
        for (i, cell) in actual.cells.enumerated() {
            let r = 30 + i / 3 * 16
            let c = 95 + i % 3 * 16
            let block = full[r..<min(64, r + 16), c..<min(128, c + 16)]
            let mean = block.mean().item(Float.self)
            let rms = sqrt((block * block).mean()).item(Float.self)
            #expect(abs(cell.mean - mean) < 1e-5)
            #expect(abs(cell.rms - rms) < 1e-5)
        }
        #expect(before == view.array.asData(access: .copy).data)
    }

    @Test func tinyWindowAndCPU() throws {
        let window = try WeightWindow(shape: [2, 3], row: 0, column: 0, grid: 1)
        let values: [Float] = [-1, -2, 3, 0, 0, 6]
        for device in [Device.cpu, Device.gpu] {
            let relief = try Device.withDefaultDevice(device) {
                try ScultaWeightTiles.reduce(MLXArray(values, [3, 2]).transposed(), window: window)
            }
            let cell = try #require(relief.cells.first)
            #expect(cell.mean == 1)
            #expect(abs(cell.rms - Float(50.0 / 6.0).squareRoot()) < 1e-5)
            #expect(relief.render().contains("positive"))
        }
        let status = NativeKernelStatusRegistry.shared.snapshot()
        let kernel = try #require(status.kernels.first { $0.name == ScultaWeightTiles.name })
        #expect(kernel.hitCount > 0)
        #expect(kernel.fallbackCount > 0)
    }

    @Test func signsAndPrecision() throws {
        let window = try WeightWindow(shape: [1, 1], row: 0, column: 0, grid: 16)
        for dtype in [DType.float16, .bfloat16, .float32] {
            let negative = MLXArray([-65504 as Float], [1, 1]).asType(dtype)
            let cell = try ScultaWeightTiles.reduce(negative, window: window)
            #expect(cell.render().contains("negative"))
            #expect(cell.cells.first?.rms == abs(negative.item(Float.self)))
        }
        let zero = try ScultaWeightTiles.reduce(MLXArray.zeros([1, 1]), window: window)
        #expect(zero.render().contains("zero"))
        #expect(zero.render().contains("box(1.8,1.8,0.2)"))
    }

    @Test(arguments: [1, 3, 7, 17, 33, 65, 129, 256])
    func edges(_ n: Int) throws {
        let window = try WeightWindow(shape: [n, n], row: 0, column: 0, grid: 16)
        let matrix = MLXArray.ones([n, n], dtype: .float16)
        let relief = try ScultaWeightTiles.reduce(matrix, window: window)
        let side = (n + 15) / 16
        #expect(relief.cells.count == side * side)
        #expect(relief.cells.allSatisfy { $0.mean == 1 && $0.rms == 1 })
    }

    @Test func nonAffine() throws {
        let model = try TinyModel.make(.qwen3)
        model.train(false)
        quantize(model: model, groupSize: 32, bits: 4, mode: .mxfp4)
        let view = try #require(WeightView.all(in: model).first { $0.name == XRayTensorTests.downProj })
        #expect(throws: BasaltError.self) { try view.relief(row: 0, column: 0, grid: 1) }
    }

    @Test func invalidValues() throws {
        let window = try WeightWindow(shape: [1, 2], row: 0, column: 0, grid: 1)
        for invalid in [Float.infinity, -.infinity, .nan, 1e16] {
            let matrix = MLXArray([0, invalid], [1, 2])
            #expect(throws: BasaltError.self) { try ScultaWeightTiles.reduce(matrix, window: window) }
        }
        #expect(throws: BasaltError.self) { try ScultaWeightTiles.reduce(MLXArray.ones([2, 1]), window: window) }
    }

    @Test func unsupported() {
        for matrix in [MLXArray.zeros([2]), MLXArray.zeros([2, 2, 3]), MLXArray.zeros([1, 2], dtype: .uint32)] {
            let view = WeightView(name: "not-weight", array: matrix, quantization: nil)
            #expect(throws: BasaltError.self) { try view.relief(row: 0, column: 0, grid: 1) }
        }
        #expect(throws: BasaltError.self) { try WeightWindow(shape: [16, 16], row: 0, column: 16, grid: 1) }
        #expect(throws: BasaltError.self) { try WeightWindow(shape: [16, 65_537], row: 0, column: 0, grid: 1) }
        #expect(throws: BasaltError.self) { try WeightWindow(shape: [1, 1], row: Int.max, column: 0, grid: 1) }
    }
}

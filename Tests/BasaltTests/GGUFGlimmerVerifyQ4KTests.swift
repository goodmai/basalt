import BasaltCore
@testable import BasaltInference
import MLX
import MLXNN
import Testing

@Suite("Q4_K Glimmer verification on Apple9")
struct GGUFGlimmerVerifyQ4KTests {
    @Test("The packed head preserves tiny Glimmer logits and greedy ids at every verify width")
    func tinyPackedHead() throws {
        let model = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        let weight = try #require(model.lmHead?.weight)
        let rows = weight.dim(0)
        let columns = weight.dim(1)
        let values = contiguous(weight.asType(.float32)).asArray(Float.self)
        let bytes = [UInt8](try GGUFKQuantEncoderCore.encode(values, as: .q4K))
        let packed = GGUFKernelTests.packed(bytes, rows: rows)
        let dense = GGUFKernelTests.dense(bytes, .q4K, rows: rows, columns: columns).asType(weight.dtype)
        model.update(parameters: .unflattened(["lm_head.weight": dense]))
        let inputs = (1 ... 16).map { width in
            MLXArray((0 ..< width).map { Int32(7 + 11 * $0) }).reshaped(1, width)
        }
        let reference = inputs.map { model($0, cache: nil) }
        eval(reference)
        let entry = GGUFNativeLoader.Entry(type: GGMLType.q4K.name, dtype: "\(weight.dtype)")
        try GGUFNativeLoader.install(["lm_head": entry], in: model)
        try model.update(parameters: .unflattened(["lm_head.weight": packed]), verify: [.noUnusedKeys, .shapeMismatch])
        eval(model)
        for (input, expected) in zip(inputs, reference) {
            let (actual, hits) = GGUFGlimmerFastKernels.withTelemetryScope { model(input, cache: nil) }
            try #require(actual.shape == expected.shape)
            #expect(abs(actual - expected).max().item(Float.self) < 1e-4)
            #expect((actual.argMax(axis: -1) .== expected.argMax(axis: -1)).all().item(Bool.self))
            if Device.defaultDevice() == .gpu && GGUFGlimmerFastKernels.isApple9OrNewer() {
                let paired = input.dim(1) == 1 && GGUFGlimmerFastKernels.supportsPairedDecode
                #expect(hits.q4KPairedDecodeHits == (paired ? 1 : 0))
                let verifying = input.dim(1) == 2 && GGUFGlimmerFastKernels.supportsPairedDecode
                #expect(hits.q4KPairedVerifyHits == (verifying ? 1 : 0))
                #expect(hits.q4KRegisterHits == (!verifying && (2 ... 8).contains(input.dim(1)) ? 1 : 0))
                #expect(hits.q4KMatrixHits == (input.dim(1) > 8 ? 1 : 0))
            }
        }
    }

    @Test("Odd output sizes, unaligned rows and masked tiles agree with scalar Q4_K",
          arguments: [DType.float32, .bfloat16, .float16])
    func verifyTiles(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu, GGUFGlimmerFastKernels.isApple9OrNewer() else { return }
        let outputs = 259
        let columns = 512
        let bytes = GGUFKernelTests.blocks(.q4K, count: outputs * 2, seed: 1784, scale: 0.004)
        let storage = MLXArray([UInt8(0)] + bytes)
        let packed = storage[1...].reshaped(outputs, -1)
        let dense = GGUFKernelTests.dense(bytes, .q4K, rows: outputs, columns: columns)
        for rows in 1 ... 16 {
            let input = Self.inputs(rows, columns, dtype)
            let expected = matmul(input.asType(.float32), dense.T)
            let (output, hits) = GGUFGlimmerFastKernels.withTelemetryScope {
                GGUFGlimmerFastKernels.dispatchVerify(input, packed: packed, type: .q4K)
            }
            let actual = try #require(output)
            try #require(actual.shape == [rows, outputs] && actual.dtype == dtype)
            let tolerance: Float = dtype == .float32 ? 3e-5 : (dtype == .float16 ? 0.0006 : 0.004)
            let errors = abs(actual.asType(.float32) - expected) / (1 + abs(expected))
            #expect(errors.max().item(Float.self) <= tolerance)
            #expect(hits.q4KVerifyHits == 1 && hits.fallbackHits == 0)
            let paired = rows == 1 && GGUFGlimmerFastKernels.supportsPairedDecode
            #expect(hits.q4KPairedDecodeHits == (paired ? 1 : 0))
            let verifying = rows == 2 && GGUFGlimmerFastKernels.supportsPairedDecode
            #expect(hits.q4KPairedVerifyHits == (verifying ? 1 : 0))
            #expect(hits.q4KRegisterHits == (!verifying && (2 ... 4).contains(rows) ? 1 : 0))
            #expect(hits.q4KMatrixHits == (rows > 4 ? 1 : 0))
        }
    }

    @Test("Paired decode and verification cover all 26 Glimmer superblocks and retain the older Mac path", arguments: [1, 2])
    func pairedDecodeAndFallback(rows: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let columns = 6656
        let outputs = 9
        let bytes = GGUFKernelTests.blocks(.q4K, count: outputs * (columns / 256), seed: 1790, scale: 0.004)
        let packed = GGUFKernelTests.packed(bytes, rows: outputs)
        let dense = GGUFKernelTests.dense(bytes, .q4K, rows: outputs, columns: columns)
        let input = Self.inputs(rows, columns, .float32)
        let expected = matmul(input, dense.T)
        let (actual, hits) = GGUFGlimmerFastKernels.withTelemetryScope {
            GGUFGlimmerFastKernels.dispatch(input, packed: packed, type: .q4K)
        }
        let (old, oldHits) = GGUFGlimmerFastKernels.$forceApple9Override.withValue(false) {
            GGUFGlimmerFastKernels.withTelemetryScope {
                GGUFGlimmerFastKernels.dispatch(input, packed: packed, type: .q4K)
            }
        }
        for output in [try #require(actual), try #require(old)] {
            try #require(output.shape == [rows, outputs])
            let errors = abs(output - expected) / (1 + abs(expected))
            #expect(errors.max().item(Float.self) <= 3e-5)
        }
        let enabled = GGUFGlimmerFastKernels.supportsPairedDecode
        #expect(hits.q4KPairedDecodeHits == (enabled && rows == 1 ? 1 : 0))
        #expect(hits.q4KPairedVerifyHits == (enabled && rows == 2 ? 1 : 0))
        #expect(oldHits.q4KPairedVerifyHits == 0)
        #expect(oldHits.q4KPairedDecodeHits == 0)
        #expect(hits.q4KVerifyHits == 1 && oldHits.q4KVerifyHits == 1)
        #expect(hits.fallbackHits == 0 && oldHits.fallbackHits == 0)
    }

    private static func inputs(_ rows: Int, _ columns: Int, _ dtype: DType) -> MLXArray {
        let values = (0 ..< rows * columns).map { i in
            Float((i * 13 + i / 3 + i / 19) % 31 - 15) / 128
        }
        return MLXArray(values).reshaped(rows, columns).asType(dtype)
    }
}

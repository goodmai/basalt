import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Quant-aligned admission and packed parity (#1651)", .serialized)
struct QuantAlignedAdmissionTests {
    private static let affine = QuantAlignedTargetFormat.affine(bits: 4, groupSize: 64)

    private static func matrix() -> MLXArray {
        MLXArray((0..<512).map { Float(($0 * 53) % 211) / 37 - 1.21 }).reshaped([4, 128])
    }

    private static func reject(
        _ weight: MLXArray, _ format: QuantAlignedTargetFormat, dtype: DType = .bfloat16, direct: Bool = false
    ) {
        #expect(throws: BasaltError.self) {
            try QuantAlignedQuantizer.quantize(weight, format: format, dtype: dtype, directGlobalScale: direct)
        }
        rejectInitializers(weight, format, dtype: dtype, direct: direct)
    }

    private static func rejectInitializers(
        _ weight: MLXArray, _ format: QuantAlignedTargetFormat, dtype: DType = .bfloat16, direct: Bool = false
    ) {
        #expect(throws: BasaltError.self) {
            try LoftQInitializer.decompose(weight: weight, format: format, dtype: dtype, directGlobalScale: direct)
        }
        #expect(throws: BasaltError.self) {
            let options = QuantAlignedDecomposeOptions(dtype: dtype, directGlobalScale: direct)
            return try QPiSSAInitializer.decompose(weight: weight, format: format, options: options)
        }
        #expect(throws: BasaltError.self) {
            try IRQLoRAInitializer.elasticQuantize(weight: weight, format: format, dtype: dtype, directGlobalScale: direct)
        }
    }

    @Test func unsupportedLayoutsStopBeforeMLX() {
        let w = Self.matrix()
        for bits in [Int.min, -1, 0, 7, 9, Int.max] {
            Self.reject(w, .affine(bits: bits, groupSize: 64))
        }
        for group in [Int.min, -1, 0, 1, 16, 96, Int.max] {
            Self.reject(w, .affine(bits: 4, groupSize: group))
            Self.reject(w, .nf4(groupSize: group))
        }
        for format in [Self.affine, .nf4(groupSize: 32), .mxfp4] {
            Self.reject(w, format, direct: true)
        }
    }

    @Test func tensorContract() {
        for format in [Self.affine, .nf4(groupSize: 64), .mxfp4, .nvfp4] {
            for shape in [[], [128], [0, 128], [1, 0], [1, 127]] {
                Self.reject(MLXArray.zeros(shape), format)
            }
            Self.reject(MLXArray.zeros([2, 128], dtype: .int32), format)
            Self.reject(Self.matrix(), format, dtype: .uint32)
        }
    }

    @Test func boundedSVD() {
        let cases: [QuantAlignedDecomposeOptions] = [
            .init(rank: 0), .init(rank: 257), .init(rank: .max),
            .init(niterSVD: -1), .init(niterSVD: 17), .init(niterSVD: .max),
            .init(scale: 0), .init(scale: -1), .init(scale: .nan), .init(scale: .infinity),
        ]
        for options in cases {
            #expect(throws: BasaltError.self) {
                try QPiSSAInitializer.decompose(weight: Self.matrix(), format: Self.affine, options: options)
            }
        }
    }

    @Test(arguments: [1, 2, 3, 4, 5, 6, 8])
    func allAffineLayouts(bits: Int) throws {
        for group in [32, 64, 128] {
            let w = Self.matrix().asType(.bfloat16).reshaped([2, 2, 128])
            let format = QuantAlignedTargetFormat.affine(bits: bits, groupSize: group)
            let pack = try QuantAlignedQuantizer.quantize(w, format: format)
            let (codes, scales, biases) = MLX.quantized(w, groupSize: group, bits: bits, mode: .affine)
            #expect(pack.wq.shape == [2, 2, 4 * bits])
            #expect(pack.scales.shape == [2, 2, 128 / group])
            #expect(pack.wq.asArray(UInt32.self) == codes.asArray(UInt32.self))
            #expect(pack.scales.asType(.float32).asArray(Float.self) == scales.asType(.float32).asArray(Float.self))
            let bias = try #require(pack.biases)
            let reference = try #require(biases)
            #expect(bias.asType(.float32).asArray(Float.self) == reference.asType(.float32).asArray(Float.self))
            Self.rejectInitializers(w, format)
        }
    }

    @Test func rawNVFP4HasItsOwnAlignment() throws {
        let w = Self.matrix().reshaped([32, 16])
        let pack = try QuantAlignedQuantizer.quantize(w, format: .nvfp4)
        #expect(pack.wq.shape == [32, 2])
        #expect(pack.scales.shape == [32, 1])
        Self.rejectInitializers(w, .nvfp4)
    }

    @Test(arguments: [false, true])
    func expertScalesStayIndependent(direct: Bool) throws {
        let w = Self.matrix()[0..., ..<32]
        let stack = stacked([w, w / Float(8192)])
        let pack = try QuantAlignedQuantizer.quantize(stack, format: .nvfp4, dtype: .float16, directGlobalScale: direct)
        let globals = try #require(pack.globalScale)
        try #require(globals.shape == [2])
        let dense = pack.dequantizeToFloat32()
        for i in 0..<2 {
            let item = try QuantAlignedQuantizer.quantize(stack[i], format: .nvfp4, dtype: .float16, directGlobalScale: direct)
            let global = try #require(item.globalScale)
            #expect(globals[i].item(Float.self) == global.item(Float.self))
            #expect(pack.wq[i].asArray(UInt32.self) == item.wq.asArray(UInt32.self))
            #expect(pack.scales[i].asArray(UInt8.self) == item.scales.asArray(UInt8.self))
            #expect(dense[i].asArray(Float.self) == item.dequantizeToFloat32().asArray(Float.self))
        }
    }

    @Test func tinyProjectionScaleConventions() throws {
        let model = try TinyModel.make(.qwen3)
        let linear = try #require(model.namedModules().compactMap { $0.1 as? Linear }.first {
            $0.weight.ndim == 2 && $0.weight.dim(1).isMultiple(of: 32)
        })
        let w = linear.weight.asType(.float32)
        let direct = try QuantAlignedQuantizer.quantize(w, format: .nvfp4, dtype: .float32, directGlobalScale: true)
        let global = maximum(abs(w).max(), MLXArray(Float(1e-12))) / Float(448 * 6)
        let (reference, scales, _) = WeightConverter.quantizedDirectGlobalScaleNVFP4(w)
        #expect(direct.wq.asArray(UInt32.self) == reference.asArray(UInt32.self))
        #expect(direct.scales.asArray(UInt8.self) == scales.asArray(UInt8.self))
        let directGlobal = try #require(direct.globalScale)
        #expect(directGlobal.item(Float.self) == global.item(Float.self))
        for format in [QuantAlignedTargetFormat.nf4(groupSize: 32), .mxfp4, .nvfp4] {
            let pack = try QuantAlignedQuantizer.quantize(w, format: format, dtype: .float16)
            let decoded = pack.dequantizeToFloat32()
            #expect(decoded.shape == w.shape)
            #expect(decoded.asArray(Float.self).allSatisfy { $0.isFinite })
            #expect(!pack.directGlobalScale)
        }
    }
}

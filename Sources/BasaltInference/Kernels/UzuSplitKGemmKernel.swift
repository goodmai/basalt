import BasaltCore
import Foundation
import MLX
import MLXNN

public struct UzuSplitKGemmEpilogue {
    public var scale: Float
    public var bias: MLXArray?
    public var softCap: Float?
    public var rhtFactors: MLXArray?

    public init(
        scale: Float = 1.0,
        bias: MLXArray? = nil,
        softCap: Float? = nil,
        rhtFactors: MLXArray? = nil
    ) {
        self.scale = scale
        self.bias = bias
        self.softCap = softCap
        self.rhtFactors = rhtFactors
    }
}

public struct UzuPackedActivationLayout {
    public let packedHalf: MLXArray
    public let groupSums: MLXArray
    public let groupSize: Int

    public init(packedHalf: MLXArray, groupSums: MLXArray, groupSize: Int) {
        self.packedHalf = packedHalf
        self.groupSums = groupSums
        self.groupSize = groupSize
    }

    public static func pack(_ x: MLXArray, groupSize: Int) -> UzuPackedActivationLayout {
        let k = x.dim(-1)
        let rows = x.size / max(1, k)
        let safeGroup = max(1, groupSize)
        let groups = k / safeGroup
        let flat = x.reshaped(rows, k)
        let halfVals = flat.dtype == .float16 ? flat : flat.asType(.float16)
        let sums = flat.asType(.float32).reshaped(rows, groups, safeGroup).sum(axis: -1)
        return UzuPackedActivationLayout(packedHalf: halfVals, groupSums: sums, groupSize: safeGroup)
    }
}

public enum UzuSplitKGemmKernel {
    public static let rowRange = 2 ... 32
    public static let supportedBits: Set<Int> = [4, 8]
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    private static let partialKernel = MLXFast.metalKernel(
        name: "basalt_uzu_split_k_partial",
        inputNames: ["x", "w", "scales", "biases", "dims"],
        outputNames: ["partial_out"],
        source: UzuSplitKGemmMSL.partialSource,
        header: UzuSplitKGemmMSL.header,
        ensureRowContiguous: true
    )

    private static let reduceKernel = MLXFast.metalKernel(
        name: "basalt_uzu_split_k_reduce",
        inputNames: ["partials", "linear_bias", "output_bias", "rht_factors", "scalars", "dims"],
        outputNames: ["output"],
        source: UzuSplitKGemmMSL.reduceSource,
        header: UzuSplitKGemmMSL.header,
        ensureRowContiguous: true
    )

    public static func supports(
        rows: Int,
        columns: Int,
        weights: AffineQuantizedWeights,
        dtype: DType,
        epilogue: UzuSplitKGemmEpilogue
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              rowRange.contains(rows),
              weights.mode == .affine,
              weights.globalScale == nil,
              weights.weight.dtype == .uint32,
              supportedBits.contains(weights.bits),
              supportedGroupSizes.contains(weights.groupSize),
              supportedDTypes.contains(dtype),
              let biases = weights.biases,
              weights.scales.ndim == 2,
              biases.shape == weights.scales.shape
        else { return false }
        let n = weights.scales.dim(0)
        guard n > 0,
              columns >= weights.groupSize,
              columns.isMultiple(of: weights.groupSize),
              weights.scales.dim(1) == columns / weights.groupSize,
              weights.weight.shape == [n, (columns * weights.bits) / 32]
        else { return false }
        if let linearBias = weights.bias, linearBias.size != n {
            return false
        }
        if let epiBias = epilogue.bias, epiBias.size != n {
            return false
        }
        if let rht = epilogue.rhtFactors, (!n.isMultiple(of: 32) || rht.size != n) {
            return false
        }
        return true
    }

    public static func matmul(
        _ x: MLXArray,
        weights: AffineQuantizedWeights,
        splitK: Int = 2,
        epilogue: UzuSplitKGemmEpilogue = UzuSplitKGemmEpilogue(),
        useMetal: Bool = true
    ) -> MLXArray {
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let rows = k > 0 ? x.size / k : 0
        let n = weights.scales.dim(0)
        let outShape = (x.ndim > 0 ? Array(x.shape.dropLast()) : []) + [n]
        guard rows > 0, k > 0, n > 0 else {
            return MLXArray.zeros(outShape, dtype: x.dtype)
        }
        guard useMetal,
              supports(rows: rows, columns: k, weights: weights, dtype: x.dtype, epilogue: epilogue),
              let biases = weights.biases
        else {
            NativeKernelStatus.recordFallback(.verifyGemm, reason: "split_k_ineligible_or_cpu")
            return referenceMatmul(x, weights: weights, epilogue: epilogue)
        }
        let partitions = max(2, min(8, splitK))
        let mCap = rows <= 16 ? 16 : 32
        let nBlocks = (n + 3) / 4
        let dims = MLXArray([UInt32(k), UInt32(n), UInt32(rows), UInt32(partitions), UInt32(nBlocks), 0, 0, 0])
        let partials = partialKernel(
            [contiguous(x.reshaped(rows, k)), weights.weight, weights.scales, biases, dims],
            template: [("B", weights.bits), ("G", weights.groupSize), ("M_CAP", mCap)],
            grid: (32, partitions * nBlocks * 4, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[partitions, rows, n]],
            outputDTypes: [.float32]
        )[0]
        let outDType: DType = x.dtype == weights.scales.dtype ? x.dtype : .float32
        let reduced = reducePartials(
            partials,
            config: UzuSplitKReduceConfig(
                rows: rows, columns: n, partitions: partitions,
                outDType: outDType, linearBias: weights.bias, epilogue: epilogue
            )
        )
        NativeKernelStatus.recordMetalHit(.verifyGemm)
        return reduced.reshaped(outShape)
    }

    public static func referenceMatmul(
        _ x: MLXArray,
        weights: AffineQuantizedWeights,
        epilogue: UzuSplitKGemmEpilogue = UzuSplitKGemmEpilogue()
    ) -> MLXArray {
        let base = FusedTransformerKernels.stockMatmul(x, weights: weights)
        let n = weights.scales.dim(0)
        var acc = base.asType(.float32)
        if epilogue.scale != 1.0 {
            acc = acc * epilogue.scale
        }
        if let bias = epilogue.bias, epilogue.rhtFactors == nil {
            acc = acc + bias.asType(.float32)
        }
        if let softCap = epilogue.softCap, softCap > 0 {
            acc = softCap * MLX.tanh(acc / softCap)
        }
        if let rhtFactors = epilogue.rhtFactors, n.isMultiple(of: 32) {
            let leading = Array(acc.shape.dropLast())
            let rows = acc.size / n
            let blocks = acc.reshaped(rows, n / 32, 32)
            let rotated = MLX.matmul(blocks, hadamard32Matrix())
            acc = rotated.reshaped(leading + [n]) * rhtFactors.asType(.float32)
            if let bias = epilogue.bias {
                acc = acc + bias.asType(.float32)
            }
        }
        return acc.asType(base.dtype)
    }
}

private struct UzuSplitKReduceConfig {
    let rows: Int
    let columns: Int
    let partitions: Int
    let outDType: DType
    let linearBias: MLXArray?
    let epilogue: UzuSplitKGemmEpilogue
}

extension UzuSplitKGemmKernel {
    private static func reducePartials(
        _ partials: MLXArray,
        config: UzuSplitKReduceConfig
    ) -> MLXArray {
        let elementCount = config.rows * config.columns
        let tgCount = (elementCount + 255) / 256
        let hasScale = config.epilogue.scale != 1.0
        let hasLinearBias = config.linearBias != nil
        let hasBias = config.epilogue.bias != nil
        let hasSoftCap = (config.epilogue.softCap ?? 0) > 0
        let hasRHT = config.epilogue.rhtFactors != nil
        let linearBiasArg = padMin8F32(config.linearBias)
        let biasArg = padMin8F32(config.epilogue.bias)
        let rhtArg = padMin8I32(config.epilogue.rhtFactors)
        let scalars = MLXArray([config.epilogue.scale, config.epilogue.softCap ?? 0, 0, 0, 0, 0, 0, 0])
        let dims = MLXArray([UInt32(elementCount), UInt32(config.partitions), UInt32(config.columns), 0, 0, 0, 0, 0])
        return reduceKernel(
            [partials, linearBiasArg, biasArg, rhtArg, scalars, dims],
            template: [
                ("T", config.outDType),
                ("TWO_PARTITIONS", config.partitions == 2),
                ("HAS_LINEAR_BIAS", hasLinearBias),
                ("HAS_SCALE", hasScale),
                ("HAS_BIAS", hasBias),
                ("HAS_SOFT_CAP", hasSoftCap),
                ("HAS_RHT", hasRHT),
            ],
            grid: (tgCount * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[config.rows, config.columns]],
            outputDTypes: [config.outDType]
        )[0]
    }

    private static func padMin8F32(_ array: MLXArray?) -> MLXArray {
        guard let array else { return MLXArray.zeros([8], type: Float.self) }
        let flat = contiguous(array.dtype == .float32 ? array : array.asType(.float32)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], type: Float.self)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }

    private static func padMin8I32(_ array: MLXArray?) -> MLXArray {
        guard let array else { return MLXArray.zeros([8], type: Int32.self) }
        let flat = contiguous(array.dtype == .int32 ? array : array.asType(.int32)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], type: Int32.self)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }

    static func hadamard32Matrix() -> MLXArray {
        let scale = Float(1.0 / Foundation.sqrt(32.0))
        var values = [Float](repeating: 0, count: 32 * 32)
        for r in 0 ..< 32 {
            for c in 0 ..< 32 {
                let parity = (r & c).nonzeroBitCount & 1
                values[r * 32 + c] = parity == 0 ? scale : -scale
            }
        }
        return MLXArray(values, [32, 32])
    }
}

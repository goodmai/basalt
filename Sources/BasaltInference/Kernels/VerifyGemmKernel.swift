import Foundation
import MLX
import MLXNN

public enum VerifyGemmKernel {
    public static let rowRange = 2 ... 16
    public static let supportedBits: Set<Int> = [4, 8]
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    private static let quantizedKernel = MLXFast.metalKernel(
        name: "basalt_verify_gemm_q",
        inputNames: ["x", "w", "scales", "biases", "dims"],
        outputNames: ["out"],
        source: VerifyGemmMSL.quantizedSource,
        header: VerifyGemmMSL.header,
        ensureRowContiguous: true
    )

    private static let denseKernel = MLXFast.metalKernel(
        name: "basalt_verify_gemm_dense",
        inputNames: ["x", "w", "dims"],
        outputNames: ["out"],
        source: VerifyGemmMSL.denseSource,
        header: VerifyGemmMSL.header,
        ensureRowContiguous: true
    )

    public static func supportsQuantized(
        rows: Int,
        columns: Int,
        weights: AffineQuantizedWeights,
        dtype: DType
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              rowRange.contains(rows),
              hasSupportedQuantizedMetadata(weights: weights, dtype: dtype)
        else { return false }
        return hasValidQuantizedShapes(weights: weights, columns: columns)
    }

    private static func hasSupportedQuantizedMetadata(
        weights: AffineQuantizedWeights,
        dtype: DType
    ) -> Bool {
        weights.mode == .affine
            && weights.globalScale == nil
            && weights.weight.dtype == .uint32
            && supportedBits.contains(weights.bits)
            && supportedGroupSizes.contains(weights.groupSize)
            && supportedDTypes.contains(dtype)
            && supportedDTypes.contains(weights.scales.dtype)
            && weights.biases?.dtype == weights.scales.dtype
    }

    private static func hasValidQuantizedShapes(
        weights: AffineQuantizedWeights,
        columns: Int
    ) -> Bool {
        guard columns >= weights.groupSize,
              columns.isMultiple(of: weights.groupSize),
              weights.weight.ndim == 2,
              weights.scales.ndim == 2,
              let biases = weights.biases,
              biases.ndim == 2
        else { return false }
        let outputs = weights.scales.dim(0)
        return outputs > 0
            && weights.scales.dim(1) == columns / weights.groupSize
            && biases.shape == weights.scales.shape
            && weights.weight.shape == [outputs, (columns * weights.bits) / 32]
    }

    public static func supportsDense(x: MLXArray, weight: MLXArray) -> Bool {
        guard Device.defaultDevice() == .gpu,
              x.ndim >= 2,
              weight.ndim == 2,
              x.size > 0,
              weight.size > 0,
              supportedDTypes.contains(x.dtype),
              supportedDTypes.contains(weight.dtype)
        else { return false }
        let k = x.dim(-1)
        let rows = x.size / max(1, k)
        return rowRange.contains(rows) && weight.dim(1) == k && weight.dim(0) > 0
    }

    public static func matmulQuantized(
        _ x: MLXArray,
        weights: AffineQuantizedWeights,
        useMetal: Bool = true
    ) -> MLXArray {
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let rows = k > 0 ? x.size / k : 0
        guard useMetal,
              let biases = weights.biases,
              supportsQuantized(rows: rows, columns: k, weights: weights, dtype: x.dtype)
        else {
            let reason = Device.defaultDevice() == .gpu ? "ineligible_shape_or_mode" : "cpu_device"
            NativeKernelStatus.recordFallback(.verifyGemm, reason: reason)
            return FusedTransformerKernels.stockMatmul(x, weights: weights)
        }
        let n = weights.scales.dim(0)
        let outDType: DType = x.dtype == weights.scales.dtype ? x.dtype : .float32
        if let wave1Out = dispatchWave1Quantized(
            x.reshaped(rows, k), weights: weights, dims: VerifyGemmDims(rows: rows, k: k, n: n), outDType: outDType
        ) {
            NativeKernelStatus.recordMetalHit(.verifyGemm)
            let shaped = wave1Out.reshaped(Array(x.shape.dropLast()) + [n])
            return weights.bias.map { shaped + $0 } ?? shaped
        }
        let dims = MLXArray([Int32(k), Int32(n), Int32(rows), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)])
        let out = quantizedKernel(
            [x.reshaped(rows, k), weights.weight, weights.scales, biases, dims],
            template: [("T", outDType), ("M", rows), ("B", weights.bits), ("G", weights.groupSize)],
            grid: (32, 4 * ((n + 7) / 8), 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[rows, n]],
            outputDTypes: [outDType]
        )[0]
        NativeKernelStatus.recordMetalHit(.verifyGemm)
        let shaped = out.reshaped(Array(x.shape.dropLast()) + [n])
        return weights.bias.map { shaped + $0 } ?? shaped
    }

    public static func matmulQuantized(
        _ x: MLXArray,
        linear: QuantizedLinear,
        useMetal: Bool = true
    ) -> MLXArray {
        guard type(of: linear) == QuantizedLinear.self else { return linear(x) }
        return matmulQuantized(x, weights: AffineQuantizedWeights(linear), useMetal: useMetal)
    }

    public static func matmulDense(
        _ x: MLXArray,
        weight: MLXArray,
        bias: MLXArray? = nil,
        useMetal: Bool = true
    ) -> MLXArray {
        guard useMetal, supportsDense(x: x, weight: weight) else {
            let reason = Device.defaultDevice() == .gpu ? "ineligible_dense_shape" : "cpu_device"
            NativeKernelStatus.recordFallback(.verifyGemm, reason: reason)
            let ref = matmul(x, weight.swappedAxes(-1, -2))
            return bias.map { ref + $0 } ?? ref
        }
        let k = x.dim(-1)
        let rows = x.size / k
        let n = weight.dim(0)
        let outDType: DType = x.dtype == weight.dtype ? x.dtype : .float32
        let dims = MLXArray([Int32(k), Int32(n), Int32(rows), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)])
        let out = denseKernel(
            [x.reshaped(rows, k), weight, dims],
            template: [("T", outDType), ("M", rows)],
            grid: (32, 4 * ((n + 7) / 8), 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[rows, n]],
            outputDTypes: [outDType]
        )[0]
        NativeKernelStatus.recordMetalHit(.verifyGemm)
        let shaped = out.reshaped(Array(x.shape.dropLast()) + [n])
        return bias.map { shaped + $0 } ?? shaped
    }
}

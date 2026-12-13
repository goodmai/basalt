import Foundation
import MLX
import MLXNN

public enum Int8ActivationPrefillKernel {
    public static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    public static let supportedBits: Set<Int> = [4, 8]
    public static let supportedGroupSizes: Set<Int> = [32, 64, 128]

    private static let quantizeKernel = MLXFast.metalKernel(
        name: "basalt_oq_a8_quant",
        inputNames: ["x", "dims"],
        outputNames: ["q_out", "act_scales"],
        source: Int8ActivationPrefillMSL.quantizeSource,
        header: Int8ActivationPrefillMSL.header,
        ensureRowContiguous: true
    )

    private static let denseMatmulKernel = MLXFast.metalKernel(
        name: "basalt_oq_a8_dense_mm",
        inputNames: ["qx", "act_scales", "w", "dims"],
        outputNames: ["out"],
        source: Int8ActivationPrefillMSL.denseMatmulSource,
        header: Int8ActivationPrefillMSL.header,
        ensureRowContiguous: true
    )

    private static let quantizedMatmulKernel = MLXFast.metalKernel(
        name: "basalt_oq_a8_quant_mm",
        inputNames: ["qx", "act_scales", "w", "scales", "biases", "dims"],
        outputNames: ["out"],
        source: Int8ActivationPrefillMSL.quantizedMatmulSource,
        header: Int8ActivationPrefillMSL.header,
        ensureRowContiguous: true
    )

    public static func quantizeActivations(
        _ x: MLXArray,
        useMetal: Bool = true
    ) -> (quantized: MLXArray, scales: MLXArray) {
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let rows = k > 0 ? x.size / k : 0
        guard rows > 0, k > 0 else {
            return (
                MLXArray.zeros(x.shape, dtype: .int8),
                MLXArray.zeros(Array(x.shape.dropLast()), dtype: .float32)
            )
        }
        guard useMetal, Device.defaultDevice() == .gpu, supportedDTypes.contains(x.dtype) else {
            return referenceQuantizeActivations(x)
        }
        let dims = MLXArray([Int32(k), Int32(rows), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)])
        let out = quantizeKernel(
            [x.reshaped(rows, k), dims],
            template: [("T", x.dtype)],
            grid: (256, rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, k], [rows]],
            outputDTypes: [.int8, .float32]
        )
        return (out[0].reshaped(x.shape), out[1].reshaped(Array(x.shape.dropLast())))
    }

    public static func matmulDense(
        _ x: MLXArray,
        weight: MLXArray,
        bias: MLXArray? = nil,
        useMetal: Bool = true
    ) -> MLXArray {
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let rows = k > 0 ? x.size / k : 0
        guard useMetal,
              Device.defaultDevice() == .gpu,
              rows > 0, k > 0,
              weight.ndim == 2,
              weight.dim(1) == k,
              weight.dim(0) > 0,
              supportedDTypes.contains(x.dtype),
              supportedDTypes.contains(weight.dtype)
        else {
            let reason = Device.defaultDevice() == .gpu ? "ineligible_oqa8_dense" : "cpu_device"
            NativeKernelStatus.recordFallback(.oqA8Prefill, reason: reason)
            return referenceMatmulDense(x, weight: weight, bias: bias)
        }
        let n = weight.dim(0)
        let (qx, scales) = quantizeActivations(x, useMetal: true)
        let outDType: DType = x.dtype == weight.dtype ? x.dtype : .float32
        let dims = MLXArray([Int32(k), Int32(n), Int32(rows), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)])
        let out = denseMatmulKernel(
            [qx.reshaped(rows, k), scales.reshaped(rows), weight, dims],
            template: [("T", outDType)],
            grid: (32 * rows, 4 * ((n + 3) / 4), 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[rows, n]],
            outputDTypes: [outDType]
        )[0]
        NativeKernelStatus.recordMetalHit(.oqA8Prefill)
        let shaped = out.reshaped(Array(x.shape.dropLast()) + [n])
        return bias.map { shaped + $0 } ?? shaped
    }

    private static func supportsQuantized(
        rows: Int,
        k: Int,
        dtype: DType,
        weights: AffineQuantizedWeights
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              rows > 0, k > 0,
              weights.mode == .affine,
              weights.globalScale == nil,
              weights.weight.dtype == .uint32,
              supportedBits.contains(weights.bits),
              supportedGroupSizes.contains(weights.groupSize)
        else { return false }
        return hasValidQuantizedLayout(k: k, dtype: dtype, weights: weights)
    }

    private static func hasValidQuantizedLayout(
        k: Int,
        dtype: DType,
        weights: AffineQuantizedWeights
    ) -> Bool {
        guard let biases = weights.biases,
              k.isMultiple(of: weights.groupSize),
              supportedDTypes.contains(dtype),
              supportedDTypes.contains(weights.scales.dtype),
              biases.dtype == weights.scales.dtype,
              weights.scales.ndim == 2,
              weights.scales.dim(0) > 0,
              weights.scales.dim(1) == k / weights.groupSize
        else { return false }
        return true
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
              supportsQuantized(rows: rows, k: k, dtype: x.dtype, weights: weights)
        else {
            let reason = Device.defaultDevice() == .gpu ? "ineligible_oqa8_quant" : "cpu_device"
            NativeKernelStatus.recordFallback(.oqA8Prefill, reason: reason)
            return referenceMatmulQuantized(x, weights: weights)
        }
        let n = weights.scales.dim(0)
        let (qx, actScales) = quantizeActivations(x, useMetal: true)
        let outDType: DType = x.dtype == weights.scales.dtype ? x.dtype : .float32
        let dims = MLXArray([Int32(k), Int32(n), Int32(rows), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)])
        let out = quantizedMatmulKernel(
            [qx.reshaped(rows, k), actScales.reshaped(rows), weights.weight, weights.scales, biases, dims],
            template: [("T", outDType), ("B", weights.bits), ("G", weights.groupSize)],
            grid: (32 * rows, 4 * ((n + 3) / 4), 1),
            threadGroup: (32, 4, 1),
            outputShapes: [[rows, n]],
            outputDTypes: [outDType]
        )[0]
        NativeKernelStatus.recordMetalHit(.oqA8Prefill)
        let shaped = out.reshaped(Array(x.shape.dropLast()) + [n])
        return weights.bias.map { shaped + $0 } ?? shaped
    }

    public static func referenceQuantizeActivations(_ x: MLXArray) -> (quantized: MLXArray, scales: MLXArray) {
        let xf = x.asType(.float32)
        let safe = clip(MLX.where(isNaN(xf), MLXArray(Float(0)), xf), min: -65504.0, max: 65504.0)
        let maxAbs = abs(safe).max(axis: -1, keepDims: true)
        let scales = maxAbs / Float(127.0)
        let safeDenom = MLX.where(scales .> Float(0), scales, MLXArray(Float(1)))
        let scaled = MLX.where(scales .> Float(0), clip(round(safe / safeDenom), min: -127.0, max: 127.0), MLXArray(Float(0)))
        return (scaled.asType(.int8), scales.squeezed(axis: -1))
    }

    public static func referenceMatmulDense(
        _ x: MLXArray,
        weight: MLXArray,
        bias: MLXArray? = nil
    ) -> MLXArray {
        let (qx, scales) = referenceQuantizeActivations(x)
        let deq = qx.asType(.float32) * expandedDimensions(scales, axis: -1)
        let outDType: DType = x.dtype == weight.dtype ? x.dtype : .float32
        let res = matmul(deq, weight.asType(.float32).swappedAxes(-1, -2)).asType(outDType)
        return bias.map { res + $0 } ?? res
    }

    public static func referenceMatmulQuantized(
        _ x: MLXArray,
        weights: AffineQuantizedWeights
    ) -> MLXArray {
        let (qx, scales) = referenceQuantizeActivations(x)
        let deq = (qx.asType(.float32) * expandedDimensions(scales, axis: -1)).asType(x.dtype)
        return FusedTransformerKernels.stockMatmul(deq, weights: weights)
    }
}

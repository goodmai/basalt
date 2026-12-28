import BasaltCore
import MLX
import MLXNN

enum HiFloat4Projection {
    static let groupSize = HiFloat4Config.defaultGroup2Size
    static let table = (0 ..< 16).map { FisherQuantHiFloat4Core.decodeE2M1Code(UInt8($0)) }
    private static let lut = table.map { String($0) + "f" }.joined(separator: ", ")
    @TaskLocal static var registry: NativeKernelStatusRegistry = .shared

    private static let decode = MLXFast.metalKernel(
        name: "basalt_hifloat4_qmv", inputNames: ["x", "w", "scales"], outputNames: ["out"],
        source: NF4MetalSource.qmv, header: "#include <metal_simdgroup>\nconstant float NF4_LUT[16] = { \(lut) };"
    )

    private static let prefill = MLXFast.metalKernel(
        name: "basalt_hifloat4_prefill_gemm", inputNames: ["x", "w", "scales", "meta"], outputNames: ["out"],
        source: NF4MetalPrefillSource.gemm,
        header: NF4MetalPrefillSource.makeHeader(lut: "constant float NF4_PREFILL_LUT[16] = { \(lut) };"),
        ensureRowContiguous: true
    )

    static func values(_ codes: MLXArray, scales: MLXArray, dtype: DType) -> MLXArray {
        NF4Metal.lookupValues(codes, scales: scales, groupSize: groupSize, dtype: dtype, table: table)
    }

    static func project(_ x: MLXArray, codes: MLXArray, scales: MLXArray, training: Bool) -> MLXArray {
        guard !training, Device.defaultDevice() == .gpu, let plan = plan(x, codes: codes, scales: scales) else {
            return MLX.matmul(x, values(codes, scales: scales, dtype: x.dtype).T)
        }
        if plan.rows == 1 {
            registry.recordKernelHit("basalt_hifloat4_qmv", category: "hifloat4")
            return NF4Metal.lookupDecode(x, codes: codes, scales: scales, groupSize: groupSize, kernel: decode)
        }
        registry.recordKernelHit("basalt_hifloat4_prefill_gemm", category: "hifloat4")
        return NF4Metal.lookupPrefill(
            x.reshaped(plan.rows, plan.inputs), codes: codes, scales: scales, plan: plan, kernel: prefill
        ).reshaped(Array(x.shape.dropLast()) + [plan.outputs])
    }

    private static func plan(_ x: MLXArray, codes: MLXArray, scales: MLXArray) -> NF4PrefillPlan? {
        guard x.ndim > 0, NF4Metal.dtypes.contains(x.dtype), codes.dtype == .uint32,
              codes.ndim == 2, scales.dtype == .float32 else { return nil }
        let inputs = x.dim(-1)
        let outputs = codes.dim(0)
        guard inputs > 0, inputs.isMultiple(of: HiFloat4Config.defaultGroup1Size),
              codes.dim(1) == inputs / 8, scales.shape == [outputs, inputs / groupSize] else { return nil }
        let rows = x.size / inputs
        guard NF4Metal.validatedPrefillBounds(rows: rows, outputs: outputs, inputs: inputs, groupSize: groupSize) else {
            return nil
        }
        return NF4PrefillPlan(rows: rows, outputs: outputs, inputs: inputs, groupSize: groupSize, dtype: x.dtype)
    }
}

final class HiFloat4Linear: Linear {
    @ParameterInfo(key: "scales") var scales: MLXArray

    override var shape: (Int, Int) { (weight.dim(0), weight.dim(1) * 8) }

    init(weight: MLXArray, scales: MLXArray, bias: MLXArray?) {
        self._scales.wrappedValue = scales
        super.init(weight: weight, bias: bias)
        freeze()
        train(false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let out = HiFloat4Projection.project(x, codes: weight, scales: scales, training: training)
        guard let bias else { return out }
        return out + bias
    }
}

final class HiFloat4Embedding: Embedding {
    @ParameterInfo(key: "scales") var scales: MLXArray
    let dtype: DType

    override var shape: (Int, Int) { (weight.dim(0), weight.dim(1) * 8) }

    init(weight: MLXArray, scales: MLXArray, dtype: DType) {
        self.dtype = dtype
        self._scales.wrappedValue = scales
        super.init(weight: weight)
        freeze()
        train(false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        HiFloat4Projection.values(weight[x], scales: scales[x], dtype: dtype)
    }

    override func asLinear(_ x: MLXArray) -> MLXArray {
        HiFloat4Projection.project(x, codes: weight, scales: scales, training: training)
    }
}

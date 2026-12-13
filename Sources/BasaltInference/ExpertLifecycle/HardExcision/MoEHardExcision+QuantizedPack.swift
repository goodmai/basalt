import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension MoEHardExcision {
    static func repackStandardQuantizedSwitchLinear(
        _ qsw: QuantizedSwitchLinear,
        scalesDType: DType,
        updatedWeights: MLXArray,
        retainedCount: Int,
        bias: MLXArray?
    ) -> QuantizedSwitchLinear {
        let srcDType: DType = qsw.mode == .affine ? scalesDType : .bfloat16
        let (wq, sc, bi) = MLX.quantized(
            updatedWeights.asType(srcDType), groupSize: qsw.groupSize, bits: qsw.bits, mode: qsw.mode
        )
        return QuantizedSwitchLinear(
            weight: wq, scales: sc, biases: bi, bias: bias,
            inputDims: updatedWeights.dim(2), outputDims: updatedWeights.dim(1), numExperts: retainedCount,
            groupSize: qsw.groupSize, bits: qsw.bits, mode: qsw.mode, globalScale: nil
        )
    }

    static func repackStandardQuantizedLinear(
        _ qLin: QuantizedLinear,
        newWeight: MLXArray,
        bias: MLXArray?
    ) -> QuantizedLinear {
        let srcDType: DType = qLin.mode == .affine ? qLin.scales.dtype : .bfloat16
        let (wq, scales, biases) = MLX.quantized(
            newWeight.asType(srcDType), groupSize: qLin.groupSize, bits: qLin.bits, mode: qLin.mode
        )
        return QuantizedLinear(
            weight: wq, bias: bias, scales: scales, biases: biases,
            groupSize: qLin.groupSize, bits: qLin.bits, mode: qLin.mode, globalScale: nil
        )
    }
}

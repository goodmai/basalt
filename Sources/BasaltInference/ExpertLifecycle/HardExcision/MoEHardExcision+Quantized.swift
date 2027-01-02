import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension MoEHardExcision {
    public static func compactSwitchLinear(
        _ layer: SwitchLinear,
        retainedIndices: [Int],
        updatedWeights: MLXArray? = nil
    ) throws(HardExcisionError) -> SwitchLinear {
        let (rawWeight, rawBias, params) = try switchWeightAndBias(of: layer)
        let totalExperts = rawWeight.dim(0)
        guard !retainedIndices.isEmpty, retainedIndices.allSatisfy({ $0 >= 0 && $0 < totalExperts }) else {
            throw .invalidExpertCount(total: totalExperts, remove: totalExperts - retainedIndices.count, topK: 1)
        }
        let idx = MLXArray(retainedIndices.map(Int32.init))
        let slicedBias = rawBias.map { cloneDetached($0[idx]) }
        if let qsw = layer as? QuantizedSwitchLinear {
            return try compactQuantizedSwitchLinear(
                qsw, params: params, idx: idx, retainedCount: retainedIndices.count, bias: slicedBias, updatedWeights: updatedWeights
            )
        }
        if let nf4 = layer as? NF4SwitchLinear {
            return try compactNF4SwitchLinear(
                nf4, rawWeight: rawWeight, idx: idx, retainedCount: retainedIndices.count, bias: slicedBias, updatedWeights: updatedWeights
            )
        }
        let nextWeight = updatedWeights.map { cloneDetached($0.asType(rawWeight.dtype)) }
            ?? cloneDetached(rawWeight[idx])
        guard nextWeight.ndim == 3, nextWeight.dim(0) == retainedIndices.count else {
            throw .shapeMismatch(expected: "3D weight with \(retainedIndices.count) experts", actual: "\(nextWeight.shape)")
        }
        return SwitchLinear(
            inputDims: nextWeight.dim(2),
            outputDims: nextWeight.dim(1),
            numExperts: retainedIndices.count,
            weight: nextWeight,
            bias: slicedBias
        )
    }

    static func cloneDetached(_ array: MLXArray) -> MLXArray {
        if array.dtype == .float64 {
            return Device.withDefaultDevice(.cpu) {
                let copy = MLX.stopGradient(array + MLXArray(0, dtype: .float64))
                eval(copy)
                return copy
            }
        }
        let copy = MLX.stopGradient(array + MLXArray(0, dtype: array.dtype))
        eval(copy)
        return copy
    }

    static func sliceOptionalGlobalScale(
        _ globalScale: MLXArray?,
        idx: MLXArray,
        totalCount: Int
    ) -> MLXArray? {
        guard let globalScale else { return nil }
        if UniversalSourceReader.isPerLeadingSliceGlobalScale(globalScale, count: totalCount) {
            return cloneDetached(globalScale[idx])
        }
        return cloneDetached(globalScale)
    }

    private static func compactQuantizedSwitchLinear(
        _ qsw: QuantizedSwitchLinear,
        params: [String: MLXArray],
        idx: MLXArray,
        retainedCount: Int,
        bias: MLXArray?,
        updatedWeights: MLXArray?
    ) throws(HardExcisionError) -> QuantizedSwitchLinear {
        guard let rawWeight = params["weight"], let scales = params["scales"] else {
            throw .evaluationFailed(details: "QuantizedSwitchLinear missing weight or scales parameter")
        }
        let totalExperts = rawWeight.dim(0)
        if let updatedWeights {
            return try repackQuantizedSwitchLinear(
                qsw, scalesDType: scales.dtype, updatedWeights: updatedWeights, retainedCount: retainedCount, bias: bias
            )
        }
        let slicedWeight = cloneDetached(rawWeight[idx])
        let slicedScales = cloneDetached(scales[idx])
        let slicedBiases = params["biases"].map { cloneDetached($0[idx]) }
        let slicedGS = sliceOptionalGlobalScale(qsw.globalScale, idx: idx, totalCount: totalExperts)
        return QuantizedSwitchLinear(
            weight: slicedWeight,
            scales: slicedScales,
            biases: slicedBiases,
            bias: bias,
            inputDims: slicedScales.dim(2) * qsw.groupSize,
            outputDims: slicedWeight.dim(1),
            numExperts: retainedCount,
            groupSize: qsw.groupSize,
            bits: qsw.bits,
            mode: qsw.mode,
            globalScale: slicedGS
        )
    }

    private static func repackQuantizedSwitchLinear(
        _ qsw: QuantizedSwitchLinear,
        scalesDType: DType,
        updatedWeights: MLXArray,
        retainedCount: Int,
        bias: MLXArray?
    ) throws(HardExcisionError) -> QuantizedSwitchLinear {
        guard updatedWeights.ndim == 3, updatedWeights.dim(0) == retainedCount else {
            throw .shapeMismatch(expected: "3D updatedWeights with \(retainedCount) experts", actual: "\(updatedWeights.shape)")
        }
        if qsw.mode == .nvfp4 {
            let (wq, sc, gs) = WeightConverter.quantizedNVFP4(updatedWeights)
            return QuantizedSwitchLinear(
                weight: wq, scales: sc, biases: nil, bias: bias,
                inputDims: updatedWeights.dim(2), outputDims: updatedWeights.dim(1), numExperts: retainedCount,
                groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs
            )
        }
        return repackStandardQuantizedSwitchLinear(
            qsw, scalesDType: scalesDType, updatedWeights: updatedWeights, retainedCount: retainedCount, bias: bias
        )
    }

    private static func compactNF4SwitchLinear(
        _ nf4: NF4SwitchLinear,
        rawWeight: MLXArray,
        idx: MLXArray,
        retainedCount: Int,
        bias: MLXArray?,
        updatedWeights: MLXArray?
    ) throws(HardExcisionError) -> NF4SwitchLinear {
        if let updatedWeights {
            let sw = SwitchLinear(
                inputDims: updatedWeights.dim(2), outputDims: updatedWeights.dim(1), numExperts: retainedCount,
                weight: cloneDetached(updatedWeights), bias: bias
            )
            return NF4SwitchLinear(sw, groupSize: nf4.groupSize)
        }
        let slicedWeight = cloneDetached(rawWeight[idx])
        let slicedScales = cloneDetached(nf4.scales[idx])
        do {
            return try NF4SwitchLinear(
                inputDims: slicedWeight.dim(2) * 8, outputDims: slicedWeight.dim(1), numExperts: retainedCount,
                weight: slicedWeight, bias: bias, scales: slicedScales, groupSize: nf4.groupSize
            )
        } catch {
            throw .evaluationFailed(details: "NF4SwitchLinear compaction failed: \(error)")
        }
    }
}

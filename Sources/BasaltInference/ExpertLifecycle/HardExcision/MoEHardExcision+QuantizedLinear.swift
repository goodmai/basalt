import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension MoEHardExcision {
    public static func compactRouterLinear(
        _ gate: Linear,
        retainedIndices: [Int]
    ) throws(HardExcisionError) -> Linear {
        let totalRows = gate.weight.dim(0)
        guard !retainedIndices.isEmpty, retainedIndices.allSatisfy({ $0 >= 0 && $0 < totalRows }) else {
            throw .invalidExpertCount(total: totalRows, remove: totalRows - retainedIndices.count, topK: 1)
        }
        let idx = MLXArray(retainedIndices.map(Int32.init))
        let slicedBias = gate.bias.map { cloneDetached($0[idx]) }
        if let qLin = gate as? QuantizedLinear {
            let slicedGS = sliceOptionalGlobalScale(qLin.globalScale, idx: idx, totalCount: totalRows)
            return QuantizedLinear(
                weight: cloneDetached(qLin.weight[idx]),
                bias: slicedBias,
                scales: cloneDetached(qLin.scales[idx]),
                biases: qLin.biases.map { cloneDetached($0[idx]) },
                groupSize: qLin.groupSize,
                bits: qLin.bits,
                mode: qLin.mode,
                globalScale: slicedGS
            )
        }
        if let nf4 = gate as? NF4Linear {
            do {
                return try NF4Linear(
                    weight: cloneDetached(nf4.weight[idx]),
                    bias: slicedBias,
                    scales: cloneDetached(nf4.scales[idx]),
                    groupSize: nf4.groupSize
                )
            } catch {
                throw .evaluationFailed(details: "NF4Linear router compaction failed: \(error)")
            }
        }
        return Linear(weight: cloneDetached(gate.weight[idx]), bias: slicedBias)
    }

    public static func extractDenseWeight(from module: Module) throws(HardExcisionError) -> (weight: MLXArray, bias: MLXArray?) {
        let params = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        guard let rawWeight = params["weight"] else {
            throw .evaluationFailed(details: "module has no weight parameter")
        }
        let bias = params["bias"].map(cloneDetached)
        if let qLin = module as? QuantizedLinear {
            let quant = BaseConfiguration.Quantization(groupSize: qLin.groupSize, bits: qLin.bits, mode: qLin.mode)
            let dense = UniversalSourceReader.dequantizeWithGlobalScale(
                rawWeight, scales: qLin.scales, biases: qLin.biases, globalScale: qLin.globalScale, quantization: quant, dtype: .float32
            )
            eval(dense)
            return (cloneDetached(dense), bias)
        }
        if let nf4 = module as? NF4Linear {
            let dense = NF4Metal.dequantized(rawWeight, scales: nf4.scales, groupSize: nf4.groupSize, dtype: .float32)
            eval(dense)
            return (cloneDetached(dense), bias)
        }
        if let qsw = module as? QuantizedSwitchLinear, let scales = params["scales"] {
            let quant = BaseConfiguration.Quantization(groupSize: qsw.groupSize, bits: qsw.bits, mode: qsw.mode)
            let dense = UniversalSourceReader.dequantizeWithGlobalScale(
                rawWeight, scales: scales, biases: params["biases"], globalScale: qsw.globalScale, quantization: quant, dtype: .float32
            )
            eval(dense)
            return (cloneDetached(dense), bias)
        }
        if let nf4s = module as? NF4SwitchLinear {
            let dense = NF4Metal.dequantized(rawWeight, scales: nf4s.scales, groupSize: nf4s.groupSize, dtype: .float32)
            eval(dense)
            return (cloneDetached(dense), bias)
        }
        return (cloneDetached(rawWeight.asType(.float32)), bias)
    }

    public static func repackLinear(
        _ original: Linear,
        newWeight: MLXArray,
        newBias: MLXArray?
    ) throws(HardExcisionError) -> Linear {
        let detachedBias = newBias.map(cloneDetached)
        if let qLin = original as? QuantizedLinear {
            if qLin.mode == .nvfp4 {
                let (wq, scales, globalScale) = WeightConverter.quantizedNVFP4(newWeight)
                return QuantizedLinear(
                    weight: wq, bias: detachedBias, scales: scales, biases: nil,
                    groupSize: 16, bits: 4, mode: .nvfp4, globalScale: globalScale
                )
            }
            return repackStandardQuantizedLinear(qLin, newWeight: newWeight, bias: detachedBias)
        }
        if let nf4 = original as? NF4Linear {
            return NF4Linear(dense: cloneDetached(newWeight), bias: detachedBias, groupSize: nf4.groupSize)
        }
        return Linear(weight: cloneDetached(newWeight.asType(original.weight.dtype)), bias: detachedBias)
    }
}

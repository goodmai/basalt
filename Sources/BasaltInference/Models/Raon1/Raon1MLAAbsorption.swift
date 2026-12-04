import MLX
import MLXNN

package final class Raon1MultiLinear: Module, Quantizable {
    package let inputDims: Int
    package let outputDims: Int
    package let numHeads: Int

    @ParameterInfo(key: "weight") package var weight: MLXArray

    package init(inputDims: Int, outputDims: Int, numHeads: Int) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numHeads = numHeads
        let scale = (1.0 / Float(inputDims)).squareRoot()
        self._weight.wrappedValue = MLXRandom.uniform(
            low: -scale,
            high: scale,
            [numHeads, outputDims, inputDims]
        )
        super.init()
    }

    package init(weight: MLXArray) {
        self.numHeads = weight.dim(0)
        self.outputDims = weight.dim(1)
        self.inputDims = weight.dim(2)
        self._weight.wrappedValue = weight
        super.init()
    }

    package func callAsFunction(_ x: MLXArray, transpose: Bool = true) -> MLXArray {
        if transpose {
            return matmul(x, weight.swappedAxes(-1, -2))
        }
        return matmul(x, weight)
    }

    public func toQuantized(groupSize: Int, bits: Int, mode: QuantizationMode) -> Module {
        Raon1QuantizedMultiLinear(weight: weight, groupSize: groupSize, bits: bits, mode: mode)
    }
}

package final class Raon1QuantizedMultiLinear: Module, Quantized {
    public let groupSize: Int
    public let bits: Int
    public let mode: QuantizationMode

    @ParameterInfo(key: "weight") package var weight: MLXArray
    @ParameterInfo(key: "scales") package var scales: MLXArray
    @ParameterInfo(key: "biases") package var biases: MLXArray?
    @ParameterInfo(key: "global_scale") package var globalScale: MLXArray?

    package init(
        weight: MLXArray,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode = .affine,
        globalScale: MLXArray? = nil
    ) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
        let (quantizedWeight, scales, biases) = Self.quantizeWeight(
            weight,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
        self._weight.wrappedValue = quantizedWeight
        self._scales.wrappedValue = scales
        self._biases.wrappedValue = biases
        self._globalScale.wrappedValue = globalScale
        super.init()
        freeze()
        train(false)
    }

    package init(
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray?,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode = .affine,
        globalScale: MLXArray? = nil
    ) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
        self._weight.wrappedValue = weight
        self._scales.wrappedValue = scales
        self._biases.wrappedValue = biases
        self._globalScale.wrappedValue = globalScale
        super.init()
        freeze()
        train(false)
    }

    private static func quantizeWeight(
        _ weight: MLXArray,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode,
        globalScale: MLXArray?
    ) -> (MLXArray, MLXArray, MLXArray?) {
        guard let globalScale, mode == .nvfp4 else {
            return MLX.quantized(weight, groupSize: groupSize, bits: bits, mode: mode)
        }
        guard globalScale.ndim == 1, globalScale.dim(0) == weight.dim(0) else {
            return MLX.quantized(weight, groupSize: groupSize, bits: bits, mode: mode, globalScale: globalScale)
        }
        let slices = (0 ..< weight.dim(0)).map { head in
            MLX.quantized(weight[head], groupSize: groupSize, bits: bits, mode: mode, globalScale: globalScale[head])
        }
        return (MLX.stacked(slices.map(\.0), axis: 0), MLX.stacked(slices.map(\.1), axis: 0), nil)
    }

    package func callAsFunction(_ x: MLXArray, transpose: Bool = true) -> MLXArray {
        let projected = quantizedMM(
            x,
            weight,
            scales: scales,
            biases: biases,
            transpose: transpose,
            groupSize: groupSize,
            bits: bits,
            mode: mode
        )
        guard let globalScale else { return projected }
        let shapedScale = globalScale.ndim == 1
            ? globalScale.reshaped([1, globalScale.dim(0), 1, 1])
            : globalScale
        return (projected.asType(.float32) * (shapedScale.asType(.float32) / Float(448 * 6))).asType(projected.dtype)
    }
}

package enum Raon1MLAAbsorption {
    package static func project(_ module: Module, _ x: MLXArray, transpose: Bool = true) -> MLXArray {
        if let multi = module as? Raon1MultiLinear {
            return multi(x, transpose: transpose)
        }
        if let quantized = module as? Raon1QuantizedMultiLinear {
            return quantized(x, transpose: transpose)
        }
        preconditionFailure("Raon1MLAAbsorption requires Raon1MultiLinear or Raon1QuantizedMultiLinear")
    }
}

import Foundation
import MLX
import MLXNN
import MLXLMCommon
import BasaltCore

public final class AdaLoRALinear: Linear, AdaLoRAAdapterLayer {
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "lora_e") public var loraE: MLXArray
    public var rankMask: MLXArray
    public let initRank: Int
    public let adapterScale: Float
    public var loraEnabled: Bool = true

    private init(
        validated linear: Linear,
        rank: Int,
        scale: Float,
        skipRandomInit: Bool
    ) {
        let (outputDims, inputDims) = linear.shape
        let initWeights = AdaLoRAMath.initialTriplets(
            inputDims: inputDims,
            outputDims: outputDims,
            rank: rank,
            skipRandomInit: skipRandomInit
        )
        self._loraA.wrappedValue = initWeights.a
        self._loraB.wrappedValue = initWeights.b
        self._loraE.wrappedValue = initWeights.e
        self.rankMask = MLXArray.ones([rank], dtype: .float32)
        self.initRank = rank
        self.adapterScale = scale
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public convenience init(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        skipRandomInit: Bool = false
    ) throws(BasaltError) {
        try AdaLoRAMath.validate(rank: rank, scale: scale)
        self.init(validated: linear, rank: rank, scale: scale, skipRandomInit: skipRandomInit)
    }

    public static func from(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        skipRandomInit: Bool = false
    ) throws(BasaltError) -> any AdaLoRAAdapterLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedAdaLoRALinear(
                linear: quantized,
                rank: rank,
                scale: scale,
                skipRandomInit: skipRandomInit
            )
        }
        return try AdaLoRALinear(
            linear: linear,
            rank: rank,
            scale: scale,
            skipRandomInit: skipRandomInit
        )
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !AdaLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public override func describeExtra(_ indent: Int) -> String {
        let (outputDims, inputDims) = shape
        return "(inputDimensions=\(inputDims), outputDimensions=\(outputDims), initRank=\(initRank), scale=\(adapterScale))"
    }

    public func materializeDeltaWeight() -> MLXArray {
        AdaLoRAMath.materializeDelta(loraA: loraA, loraB: loraB, loraE: loraE, rankMask: rankMask)
    }

    public func fused() -> Module {
        let delta = (adapterScale * materializeDeltaWeight()).asType(weight.dtype)
        return Linear(weight: weight + delta, bias: bias)
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = super.callAsFunction(x.asType(weight.dtype))
        if !loraEnabled { return y }
        let z = AdaLoRAMath.forward(x, loraA: loraA, loraB: loraB, loraE: loraE, rankMask: rankMask)
        return y + (adapterScale * z).asType(y.dtype)
    }
}

public final class QuantizedAdaLoRALinear: QuantizedLinear, AdaLoRAAdapterLayer {
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "lora_e") public var loraE: MLXArray
    public var rankMask: MLXArray
    public let initRank: Int
    public let adapterScale: Float
    public var loraEnabled: Bool = true

    private init(
        validated linear: QuantizedLinear,
        rank: Int,
        scale: Float,
        skipRandomInit: Bool
    ) {
        let (outputDims, inputDims) = linear.shape
        let initWeights = AdaLoRAMath.initialTriplets(
            inputDims: inputDims,
            outputDims: outputDims,
            rank: rank,
            skipRandomInit: skipRandomInit
        )
        self._loraA.wrappedValue = initWeights.a
        self._loraB.wrappedValue = initWeights.b
        self._loraE.wrappedValue = initWeights.e
        self.rankMask = MLXArray.ones([rank], dtype: .float32)
        self.initRank = rank
        self.adapterScale = scale
        if linear.mode == .affine {
            super.init(
                weight: linear.weight,
                bias: linear.bias,
                scales: linear.scales,
                biases: linear.biases,
                groupSize: linear.groupSize,
                bits: linear.bits
            )
        } else {
            super.init(
                weight: linear.weight,
                scales: linear.scales,
                biases: linear.biases,
                groupSize: linear.groupSize,
                bits: linear.bits,
                mode: linear.mode
            )
        }
        train(linear.training)
        freeze()
    }

    public convenience init(
        linear: QuantizedLinear,
        rank: Int,
        scale: Float = 10.0,
        skipRandomInit: Bool = false
    ) throws(BasaltError) {
        guard linear.globalScale == nil else {
            throw .invalidRequestStructure(details: "adalora: QuantizedLinear with globalScale is not supported")
        }
        try AdaLoRAMath.validate(rank: rank, scale: scale)
        self.init(validated: linear, rank: rank, scale: scale, skipRandomInit: skipRandomInit)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !AdaLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public override func describeExtra(_ indent: Int) -> String {
        let (outputDims, inputDims) = shape
        return "(inputDimensions=\(inputDims), outputDimensions=\(outputDims), initRank=\(initRank), scale=\(adapterScale))"
    }

    public func materializeDeltaWeight() -> MLXArray {
        AdaLoRAMath.materializeDelta(loraA: loraA, loraB: loraB, loraE: loraE, rankMask: rankMask)
    }

    public func fused() -> Module {
        let baseWeight = dequantized(
            weight,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
        let delta = (adapterScale * materializeDeltaWeight()).asType(baseWeight.dtype)
        return QuantizedLinear(
            weight: baseWeight + delta,
            bias: bias,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    public func reverted() -> Module {
        QuantizedLinear(
            weight: weight,
            bias: bias,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let targetDType = scales.dtype.isFloatingPoint ? scales.dtype : (x.dtype.isFloatingPoint ? x.dtype : .float32)
        let y = super.callAsFunction(x.asType(targetDType))
        if !loraEnabled { return y }
        let z = AdaLoRAMath.forward(x, loraA: loraA, loraB: loraB, loraE: loraE, rankMask: rankMask)
        return y + (adapterScale * z).asType(y.dtype)
    }
}

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public enum MoELoRAMath {
    public static let trainableKeys: Set<String> = ["moe_gate", "moe_a", "moe_b"]

    public static func routingWeights(logits: MLXArray, topK: Int?) -> MLXArray {
        let numExperts = logits.dim(-1)
        guard let topK, topK < numExperts else {
            return softmax(logits, axis: -1)
        }
        let k = max(1, topK)
        let idx = stopGradient(argPartition(-logits, kth: k - 1, axis: -1)[.ellipsis, ..<k])
        let selected = takeAlong(logits, idx, axis: -1)
        let active = softmax(selected, axis: -1)
        return putAlong(MLXArray.zeros(logits.shape, dtype: logits.dtype), idx, values: active, axis: -1)
    }

    public static func loadBalanceLoss(routingWeights probs: MLXArray) -> MLXArray {
        let numExperts = probs.dim(-1)
        guard numExperts > 0, probs.size > 0 else { return MLXArray(Float(0)) }
        let flat = probs.asType(.float32).reshaped([-1, numExperts])
        let meanProb = flat.mean(axis: 0)
        let fraction = (flat .> MLXArray(Float(0))).asType(.float32).mean(axis: 0)
        return MLXArray(Float(numExperts)) * (meanProb * fraction).sum()
    }

    static func expertDelta(
        x: MLXArray,
        gateWeight: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        config: MoELoRAConfig
    ) -> MLXArray {
        let x32 = x.asType(.float32)
        let logits = matmul(x32, gateWeight.asType(.float32))
        let weights = routingWeights(logits: logits, topK: config.topK)
        let expertOuts = projectExperts(x32: x32, loraA: loraA, loraB: loraB, config: config)
        return (weights.expandedDimensions(axis: -1) * expertOuts).sum(axis: -2) * MLXArray(config.scale)
    }

    static func projectExperts(
        x32: MLXArray,
        loraA: MLXArray,
        loraB: MLXArray,
        config: MoELoRAConfig
    ) -> MLXArray {
        let leading = Array(x32.shape.dropLast())
        let outputDims = loraB.dim(2)
        if config.sharedA {
            let hidden = matmul(x32, loraA[0].asType(.float32))
            let bFlat = loraB.asType(.float32).transposed(1, 0, 2).reshaped([config.rank, config.numExperts * outputDims])
            return matmul(hidden, bFlat).reshaped(leading + [config.numExperts, outputDims])
        }
        let rows = max(1, leading.reduce(1, *))
        let inputDims = loraA.dim(1)
        let xFlat = x32.reshaped([rows, inputDims])
        let aFlat = loraA.asType(.float32).transposed(1, 0, 2).reshaped([inputDims, config.numExperts * config.rank])
        let hidden = matmul(xFlat, aFlat).reshaped([rows, config.numExperts, config.rank]).transposed(1, 0, 2)
        let outK = matmul(hidden, loraB.asType(.float32)).transposed(1, 0, 2)
        return outK.reshaped(leading + [config.numExperts, outputDims])
    }

    static func initialParameters(
        inputDims: Int,
        outputDims: Int,
        config: MoELoRAConfig
    ) -> (gate: MLXArray, a: MLXArray, b: MLXArray) {
        let aScale = Float(1.0) / Float(max(1, inputDims)).squareRoot()
        let aRows = config.sharedA ? 1 : config.numExperts
        let gate = MLXRandom.normal([inputDims, config.numExperts]) * Float(0.02)
        let a = MLXRandom.normal([aRows, inputDims, config.rank]) * aScale
        let b = MLXArray.zeros([config.numExperts, config.rank, outputDims], dtype: .float32)
        return (gate, a, b)
    }

    static func materializeMeanDelta(loraA: MLXArray, loraB: MLXArray, config: MoELoRAConfig) -> MLXArray {
        let a32 = loraA.asType(.float32)
        let b32 = loraB.asType(.float32)
        let meanB = b32.mean(axis: 0)
        if config.sharedA {
            return (matmul(a32[0], meanB) * MLXArray(config.scale)).transposed()
        }
        var sum: MLXArray?
        let weight = MLXArray(config.scale / Float(max(1, config.numExperts)))
        for idx in 0 ..< config.numExperts {
            let term = matmul(a32[idx], b32[idx]) * weight
            sum = sum.map { $0 + term } ?? term
        }
        return (sum ?? MLXArray.zeros([a32.dim(1), b32.dim(2)], dtype: .float32)).transposed()
    }
}

public protocol MoELoRAAdapterLayer: ParameterEfficientLayer {
    var moeConfig: MoELoRAConfig { get }
    var gateWeight: MLXArray { get set }
    var loraA: MLXArray { get set }
    var loraB: MLXArray { get set }
    func routingWeights(for x: MLXArray) -> MLXArray
}

public final class MoELoRALinear: Linear, MoELoRAAdapterLayer {
    public let moeConfig: MoELoRAConfig
    @ParameterInfo(key: "moe_gate") public var gateWeight: MLXArray
    @ParameterInfo(key: "moe_a") public var loraA: MLXArray
    @ParameterInfo(key: "moe_b") public var loraB: MLXArray
    public var adapterScale: Float { moeConfig.scale }
    public var loraEnabled: Bool = true

    public init(linear: Linear, config: MoELoRAConfig) throws(BasaltError) {
        try config.validate(prefix: "moe_lora")
        let (outputDims, inputDims) = linear.shape
        let initParams = MoELoRAMath.initialParameters(inputDims: inputDims, outputDims: outputDims, config: config)
        self.moeConfig = config
        self._gateWeight.wrappedValue = initParams.gate
        self._loraA.wrappedValue = initParams.a
        self._loraB.wrappedValue = initParams.b
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public static func from(linear: Linear, config: MoELoRAConfig) throws(BasaltError) -> any MoELoRAAdapterLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedMoELoRALinear(linear: quantized, config: config)
        }
        return try MoELoRALinear(linear: linear, config: config)
    }

    static func wrappedModule(linear: Linear, config: MoELoRAConfig) throws(BasaltError) -> Module {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedMoELoRALinear(linear: quantized, config: config)
        }
        return try MoELoRALinear(linear: linear, config: config)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !MoELoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func routingWeights(for x: MLXArray) -> MLXArray {
        let logits = matmul(x.asType(.float32), gateWeight.asType(.float32))
        return MoELoRAMath.routingWeights(logits: logits, topK: moeConfig.topK)
    }

    public func materializeDeltaWeight() -> MLXArray {
        MoELoRAMath.materializeMeanDelta(loraA: loraA, loraB: loraB, config: moeConfig)
    }

    public func fused() -> Module {
        let updated = weight.asType(.float32) + materializeDeltaWeight()
        return Linear(weight: updated.asType(weight.dtype), bias: bias)
    }

    public func reverted() -> Module {
        Linear(weight: weight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        let delta = MoELoRAMath.expertDelta(
            x: baseInput,
            gateWeight: gateWeight,
            loraA: loraA,
            loraB: loraB,
            config: moeConfig
        )
        return baseOut + delta.asType(baseOut.dtype)
    }
}

public final class QuantizedMoELoRALinear: QuantizedLinear, MoELoRAAdapterLayer {
    public let moeConfig: MoELoRAConfig
    @ParameterInfo(key: "moe_gate") public var gateWeight: MLXArray
    @ParameterInfo(key: "moe_a") public var loraA: MLXArray
    @ParameterInfo(key: "moe_b") public var loraB: MLXArray
    public var adapterScale: Float { moeConfig.scale }
    public var loraEnabled: Bool = true

    public init(linear: QuantizedLinear, config: MoELoRAConfig) throws(BasaltError) {
        try config.validate(prefix: "moe_lora")
        let (outputDims, inputDims) = linear.shape
        let initParams = MoELoRAMath.initialParameters(inputDims: inputDims, outputDims: outputDims, config: config)
        self.moeConfig = config
        self._gateWeight.wrappedValue = initParams.gate
        self._loraA.wrappedValue = initParams.a
        self._loraB.wrappedValue = initParams.b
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

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !MoELoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func routingWeights(for x: MLXArray) -> MLXArray {
        let logits = matmul(x.asType(.float32), gateWeight.asType(.float32))
        return MoELoRAMath.routingWeights(logits: logits, topK: moeConfig.topK)
    }

    public func materializeDeltaWeight() -> MLXArray {
        MoELoRAMath.materializeMeanDelta(loraA: loraA, loraB: loraB, config: moeConfig)
    }

    public func fused() -> Module { reverted() }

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
        let baseInput = x.asType(targetDType)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        let delta = MoELoRAMath.expertDelta(
            x: baseInput,
            gateWeight: gateWeight,
            loraA: loraA,
            loraB: loraB,
            config: moeConfig
        )
        return baseOut + delta.asType(baseOut.dtype)
    }
}

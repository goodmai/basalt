import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

private struct DoRAForwardInputs {
    let a: MLXArray
    let b: MLXArray
    let scale: Float
    let magnitude: MLXArray
    let bias: MLXArray?
}

private enum SpectralDoRAMath {
    static let trainableKeys: Set<String> = ["lora_a", "lora_b", "m"]

    static func initialMagnitude(baseWeight: MLXArray, dtype: DType) -> MLXArray {
        let norm = MLX.maximum(MLXLinalg.norm(baseWeight.asType(.float32), axis: 1), MLXArray(Float(1e-8)))
        return norm.asType(dtype)
    }

    static func forwardDoRA(
        x: MLXArray,
        baseOut: MLXArray,
        baseWeight: MLXArray,
        factors: DoRAForwardInputs
    ) -> MLXArray {
        let xTyped = x.asType(factors.a.dtype)
        let z = matmul(matmul(xTyped, factors.a), factors.b)
        var out = baseOut + (MLXArray(factors.scale) * z).asType(baseOut.dtype)
        let adapted = baseWeight.asType(.float32) + SpectralLoRAMath.factorProduct(a: factors.a, b: factors.b, scale: factors.scale)
        let denom = stopGradient(MLX.maximum(MLXLinalg.norm(adapted, axis: 1), MLXArray(Float(1e-8))))
        let rowScale = (factors.magnitude.asType(.float32) / denom).asType(out.dtype)
        if let bias = factors.bias {
            out = (out - bias.asType(out.dtype)) * rowScale + bias.asType(out.dtype)
        } else {
            out = out * rowScale
        }
        return out
    }

    static func fusedWeight(
        baseWeight: MLXArray,
        a: MLXArray,
        b: MLXArray,
        scale: Float,
        magnitude: MLXArray
    ) -> MLXArray {
        let adapted = baseWeight.asType(.float32) + SpectralLoRAMath.factorProduct(a: a, b: b, scale: scale)
        let denom = MLX.maximum(MLXLinalg.norm(adapted, axis: 1), MLXArray(Float(1e-8)))
        return adapted * (magnitude.asType(.float32) / denom).reshaped([-1, 1])
    }
}

public final class SpectralDoRALinear: Linear, SpectralLoRAAdapterLayer {
    public let initMethod: AdapterInitMethod
    public let scale: Float
    private let snapshot: SpectralSnapshot
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "m") public var magnitude: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true
    public var originalWeight: MLXArray { snapshot.originalWeight }
    public var initialLoraA: MLXArray { snapshot.initialLoraA }
    public var initialLoraB: MLXArray { snapshot.initialLoraB }
    public var baseWeightMatrix: MLXArray { snapshot.originalWeight.asType(.float32) }
    public var isDoRA: Bool { true }
    public var doraMagnitude: MLXArray? { magnitude }

    init(
        linear: Linear,
        scale: Float,
        initMethod: AdapterInitMethod,
        factors: SpectralPreparedFactors
    ) throws(BasaltError) {
        let dtype = PEFTLoRAReader.computeType(of: linear)
        let aTyped = factors.a.asType(dtype)
        let bTyped = factors.b.asType(dtype)
        let aInit = (factors.a + Float(0)).asType(dtype)
        let bInit = (factors.b + Float(0)).asType(dtype)
        let resTyped: MLXArray
        if case .dense(let preRes) = factors.preparedResidual {
            resTyped = preRes
        } else {
            let resDense: MLXArray = if let r = factors.residual {
                r
            } else if initMethod.modifiesBaseWeight {
                linear.weight.asType(.float32) - SpectralLoRAMath.factorProduct(a: factors.a, b: factors.b, scale: scale)
            } else {
                linear.weight
            }
            resTyped = (resDense + Float(0)).asType(linear.weight.dtype)
            eval(resTyped)
        }
        let mag = (factors.magnitude ?? SpectralDoRAMath.initialMagnitude(baseWeight: linear.weight, dtype: dtype)).asType(dtype)
        eval(aTyped, bTyped, aInit, bInit, mag)
        self.initMethod = initMethod
        self.scale = scale
        self.snapshot = SpectralSnapshot(
            originalWeight: linear.weight,
            originalScales: nil,
            originalBiases: nil,
            initialLoraA: aInit,
            initialLoraB: bInit
        )
        self._loraA.wrappedValue = aTyped
        self._loraB.wrappedValue = bTyped
        self._magnitude.wrappedValue = mag
        super.init(weight: resTyped, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    static func wrappedPrepared(
        linear: Linear,
        scale: Float,
        initMethod: AdapterInitMethod,
        factors: SpectralPreparedFactors
    ) throws(BasaltError) -> Module {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedSpectralDoRALinear(linear: quantized, scale: scale, initMethod: initMethod, factors: factors)
        }
        return try SpectralDoRALinear(linear: linear, scale: scale, initMethod: initMethod, factors: factors)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !SpectralDoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let merged = SpectralDoRAMath.fusedWeight(baseWeight: weight, a: loraA, b: loraB, scale: scale, magnitude: magnitude)
        return merged - originalWeight.asType(.float32)
    }

    public func fused() -> Module {
        let merged = SpectralDoRAMath.fusedWeight(baseWeight: weight, a: loraA, b: loraB, scale: scale, magnitude: magnitude)
        return Linear(weight: merged.asType(originalWeight.dtype), bias: bias)
    }

    public func reverted() -> Module {
        Linear(weight: originalWeight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        return SpectralDoRAMath.forwardDoRA(
            x: baseInput,
            baseOut: baseOut,
            baseWeight: weight,
            factors: DoRAForwardInputs(a: loraA, b: loraB, scale: scale, magnitude: magnitude, bias: bias)
        )
    }
}

public final class QuantizedSpectralDoRALinear: QuantizedLinear, SpectralLoRAAdapterLayer {
    public let initMethod: AdapterInitMethod
    public let scale: Float
    private let snapshot: SpectralSnapshot
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "m") public var magnitude: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true
    public var originalWeight: MLXArray { snapshot.originalWeight }
    public var originalScales: MLXArray { snapshot.originalScales ?? scales }
    public var originalBiases: MLXArray? { snapshot.originalBiases }
    public var initialLoraA: MLXArray { snapshot.initialLoraA }
    public var initialLoraB: MLXArray { snapshot.initialLoraB }
    public var isDoRA: Bool { true }
    public var doraMagnitude: MLXArray? { magnitude }

    public var baseWeightMatrix: MLXArray {
        dequantized(
            originalWeight,
            scales: originalScales,
            biases: originalBiases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        ).asType(.float32)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !SpectralDoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let residual = dequantized(
            weight,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        ).asType(.float32)
        let merged = SpectralDoRAMath.fusedWeight(baseWeight: residual, a: loraA, b: loraB, scale: scale, magnitude: magnitude)
        return merged - baseWeightMatrix
    }

    public func fused() -> Module {
        let residual = dequantized(
            weight,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        ).asType(.float32)
        let merged = SpectralDoRAMath.fusedWeight(baseWeight: residual, a: loraA, b: loraB, scale: scale, magnitude: magnitude)
            .asType(PEFTLoRAReader.computeType(of: self))
        return QuantizedLinear(
            weight: merged,
            bias: bias,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
    }

    public func reverted() -> Module {
        QuantizedLinear(
            weight: originalWeight,
            bias: bias,
            scales: originalScales,
            biases: originalBiases,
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
        let residual = dequantized(
            weight,
            scales: scales,
            biases: biases,
            groupSize: groupSize,
            bits: bits,
            mode: mode,
            globalScale: globalScale
        )
        return SpectralDoRAMath.forwardDoRA(
            x: baseInput,
            baseOut: baseOut,
            baseWeight: residual,
            factors: DoRAForwardInputs(a: loraA, b: loraB, scale: scale, magnitude: magnitude, bias: bias)
        )
    }

    init(
        linear: QuantizedLinear,
        scale: Float,
        initMethod: AdapterInitMethod,
        factors: SpectralPreparedFactors
    ) throws(BasaltError) {
        let computeDType = PEFTLoRAReader.computeType(of: linear)
        let aTyped = factors.a.asType(computeDType)
        let bTyped = factors.b.asType(computeDType)
        let aInit = (factors.a + Float(0)).asType(computeDType)
        let bInit = (factors.b + Float(0)).asType(computeDType)
        let denseBase: MLXArray? = (factors.magnitude == nil || (initMethod.modifiesBaseWeight && factors.preparedResidual == nil && factors.residual == nil))
            ? SpectralLoRAMath.baseDenseWeight(of: linear) : nil
        let mag = (factors.magnitude ?? SpectralDoRAMath.initialMagnitude(baseWeight: denseBase!, dtype: computeDType)).asType(computeDType)
        let qRes: (wq: MLXArray, scales: MLXArray, biases: MLXArray?)
        if !initMethod.modifiesBaseWeight {
            qRes = (wq: linear.weight, scales: linear.scales, biases: linear.biases)
        } else if case .custom(let pack) = factors.preparedResidual {
            qRes = (wq: pack.wq, scales: pack.scales, biases: pack.biases)
        } else if case .quantized(let wq, let sc, let bi) = factors.preparedResidual {
            qRes = (wq: wq, scales: sc, biases: bi)
        } else {
            let residualDense = factors.residual
                ?? (denseBase! - SpectralLoRAMath.factorProduct(a: factors.a, b: factors.b, scale: scale))
            qRes = MLX.quantized(
                residualDense.asType(computeDType),
                groupSize: linear.groupSize,
                bits: linear.bits,
                mode: linear.mode,
                globalScale: linear.globalScale
            )
            eval(qRes.wq, qRes.scales)
        }
        eval(aTyped, bTyped, aInit, bInit, mag)
        self.initMethod = initMethod
        self.scale = scale
        self.snapshot = SpectralSnapshot(
            originalWeight: linear.weight,
            originalScales: linear.scales,
            originalBiases: linear.biases,
            initialLoraA: aInit,
            initialLoraB: bInit
        )
        self._loraA.wrappedValue = aTyped
        self._loraB.wrappedValue = bTyped
        self._magnitude.wrappedValue = mag
        super.init(
            weight: qRes.wq,
            bias: linear.bias,
            scales: qRes.scales,
            biases: qRes.biases,
            groupSize: linear.groupSize,
            bits: linear.bits,
            mode: linear.mode,
            globalScale: linear.globalScale
        )
        train(linear.training)
        freeze()
    }
}

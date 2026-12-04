import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public enum SpectralLoRAMath: Sendable {
    public static let trainableKeys: Set<String> = ["lora_a", "lora_b"]

    public static func baseDenseWeight(of linear: Linear) -> MLXArray {
        guard let quantized = linear as? QuantizedLinear else {
            return linear.weight.asType(.float32)
        }
        return dequantized(
            quantized.weight,
            scales: quantized.scales,
            biases: quantized.biases,
            groupSize: quantized.groupSize,
            bits: quantized.bits,
            mode: quantized.mode,
            globalScale: quantized.globalScale
        ).asType(.float32)
    }

    public static func factorProduct(a: MLXArray, b: MLXArray, scale: Float) -> MLXArray {
        MLXArray(scale) * matmul(b.asType(.float32).T, a.asType(.float32).T)
    }

    public static func decompose(
        weight: MLXArray,
        rank: Int,
        scale: Float,
        method: AdapterInitMethod
    ) throws(BasaltError) -> (residual: MLXArray, a: MLXArray, b: MLXArray) {
        try method.validate(prefix: "spectral_lora")
        guard rank > 0 else {
            throw .invalidRequestStructure(details: "spectral_lora: rank must be positive, got \(rank)")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "spectral_lora: scale must be finite and positive")
        }
        guard weight.ndim == 2 else {
            throw .invalidRequestStructure(details: "spectral_lora: expected 2D weight matrix, got \(weight.shape)")
        }
        let w0 = weight.asType(.float32)
        eval(w0)
        let (outDims, inDims) = (w0.dim(0), w0.dim(1))
        let kMax = min(outDims, inDims)
        let activeRank = min(rank, kMax)
        switch method {
        case .standard:
            let bound = Float(1.0) / Float(max(1, inDims)).squareRoot()
            let a = MLXRandom.uniform(low: -bound, high: bound, [inDims, rank], dtype: .float32)
            let b = MLXArray.zeros([rank, outDims], dtype: .float32)
            return (w0, a, b)
        case .pissa:
            let (u, s, vt) = MLXLinalg.svd(w0, stream: .cpu)
            let invRootScale = Float(1.0) / scale.squareRoot()
            let rootS = sqrt(maximum(s[..<activeRank], MLXArray(Float(0)))) * invRootScale
            let bCore = (u[0..., ..<activeRank] * rootS.expandedDimensions(axis: 0)).transposed()
            let aCore = (rootS.expandedDimensions(axis: 1) * vt[..<activeRank, 0...]).transposed()
            let (a, b) = paddedFactors(aCore: aCore, bCore: bCore, inDims: inDims, outDims: outDims, targetRank: rank)
            let residual = w0 - factorProduct(a: a, b: b, scale: scale)
            return (residual, a, b)
        case .olora:
            let (q, r) = MLXLinalg.qr(w0, stream: .cpu)
            let bCore = q[0..., ..<activeRank].transposed()
            let aCore = (r[..<activeRank, 0...] / MLXArray(scale)).transposed()
            let (a, b) = paddedFactors(aCore: aCore, bCore: bCore, inDims: inDims, outDims: outDims, targetRank: rank)
            let residual = w0 - factorProduct(a: a, b: b, scale: scale)
            return (residual, a, b)
        }
    }

    private static func paddedFactors(
        aCore: MLXArray,
        bCore: MLXArray,
        inDims: Int,
        outDims: Int,
        targetRank: Int
    ) -> (MLXArray, MLXArray) {
        let activeRank = aCore.dim(1)
        guard targetRank > activeRank else { return (aCore, bCore) }
        let extra = targetRank - activeRank
        let aPad = concatenated([aCore, MLXArray.zeros([inDims, extra], dtype: .float32)], axis: 1)
        let bPad = concatenated([bCore, MLXArray.zeros([extra, outDims], dtype: .float32)], axis: 0)
        return (aPad, bPad)
    }
}

public protocol SpectralLoRAAdapterLayer: ParameterEfficientLayer {
    var initMethod: AdapterInitMethod { get }
    var loraA: MLXArray { get set }
    var loraB: MLXArray { get set }
    var initialLoraA: MLXArray { get }
    var initialLoraB: MLXArray { get }
    var baseWeightMatrix: MLXArray { get }
}

private struct SpectralSnapshot {
    let originalWeight: MLXArray
    let originalScales: MLXArray?
    let originalBiases: MLXArray?
    let initialLoraA: MLXArray
    let initialLoraB: MLXArray
}

public final class SpectralLoRALinear: Linear, SpectralLoRAAdapterLayer {
    public let initMethod: AdapterInitMethod
    public let scale: Float
    private let snapshot: SpectralSnapshot
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true
    public var originalWeight: MLXArray { snapshot.originalWeight }
    public var initialLoraA: MLXArray { snapshot.initialLoraA }
    public var initialLoraB: MLXArray { snapshot.initialLoraB }
    public var baseWeightMatrix: MLXArray { snapshot.originalWeight.asType(.float32) }

    public init(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        initMethod: AdapterInitMethod
    ) throws(BasaltError) {
        let parts = try SpectralLoRAMath.decompose(
            weight: linear.weight,
            rank: rank,
            scale: scale,
            method: initMethod
        )
        let dtype = PEFTLoRAReader.computeType(of: linear)
        let aTyped = parts.a.asType(dtype)
        let bTyped = parts.b.asType(dtype)
        let aInit = (parts.a + Float(0)).asType(dtype)
        let bInit = (parts.b + Float(0)).asType(dtype)
        let resTyped = (parts.residual + Float(0)).asType(linear.weight.dtype)
        eval(resTyped, aTyped, bTyped, aInit, bInit)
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
        super.init(weight: resTyped, bias: linear.bias)
        train(linear.training)
        freeze()
    }

    public static func from(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        initMethod: AdapterInitMethod
    ) throws(BasaltError) -> any SpectralLoRAAdapterLayer {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedSpectralLoRALinear(linear: quantized, rank: rank, scale: scale, initMethod: initMethod)
        }
        return try SpectralLoRALinear(linear: linear, rank: rank, scale: scale, initMethod: initMethod)
    }

    static func wrappedModule(
        linear: Linear,
        rank: Int,
        scale: Float = 10.0,
        initMethod: AdapterInitMethod
    ) throws(BasaltError) -> Module {
        if let quantized = linear as? QuantizedLinear {
            return try QuantizedSpectralLoRALinear(linear: quantized, rank: rank, scale: scale, initMethod: initMethod)
        }
        return try SpectralLoRALinear(linear: linear, rank: rank, scale: scale, initMethod: initMethod)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = local.filter { !SpectralLoRAMath.trainableKeys.contains($0) }
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        let trained = weight.asType(.float32) + SpectralLoRAMath.factorProduct(a: loraA, b: loraB, scale: scale)
        return trained - originalWeight.asType(.float32)
    }

    public func fused() -> Module {
        let merged = weight.asType(.float32) + SpectralLoRAMath.factorProduct(a: loraA, b: loraB, scale: scale)
        return Linear(weight: merged.asType(originalWeight.dtype), bias: bias)
    }

    public func reverted() -> Module {
        Linear(weight: originalWeight, bias: bias)
    }

    public override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let baseInput = x.asType(weight.dtype)
        let baseOut = super.callAsFunction(baseInput)
        guard loraEnabled else { return baseOut }
        let z = matmul(matmul(baseInput.asType(loraA.dtype), loraA), loraB)
        return baseOut + (MLXArray(scale) * z).asType(baseOut.dtype)
    }
}

public final class QuantizedSpectralLoRALinear: QuantizedLinear, SpectralLoRAAdapterLayer {
    public let initMethod: AdapterInitMethod
    public let scale: Float
    private let snapshot: SpectralSnapshot
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true
    public var originalWeight: MLXArray { snapshot.originalWeight }
    public var originalScales: MLXArray { snapshot.originalScales ?? scales }
    public var originalBiases: MLXArray? { snapshot.originalBiases }
    public var initialLoraA: MLXArray { snapshot.initialLoraA }
    public var initialLoraB: MLXArray { snapshot.initialLoraB }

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

    public init(
        linear: QuantizedLinear,
        rank: Int,
        scale: Float = 10.0,
        initMethod: AdapterInitMethod
    ) throws(BasaltError) {
        guard linear.globalScale == nil else {
            throw .invalidRequestStructure(details: "spectral_lora: QuantizedLinear with globalScale is not supported")
        }
        let denseBase = SpectralLoRAMath.baseDenseWeight(of: linear)
        let parts = try SpectralLoRAMath.decompose(weight: denseBase, rank: rank, scale: scale, method: initMethod)
        let computeDType = PEFTLoRAReader.computeType(of: linear)
        let aTyped = parts.a.asType(computeDType)
        let bTyped = parts.b.asType(computeDType)
        let aInit = (parts.a + Float(0)).asType(computeDType)
        let bInit = (parts.b + Float(0)).asType(computeDType)
        let qRes = initMethod == .standard
            ? (wq: linear.weight + Int32(0), scales: linear.scales + Float(0), biases: linear.biases.map { $0 + Float(0) })
            : MLX.quantized(
                parts.residual.asType(computeDType),
                groupSize: linear.groupSize,
                bits: linear.bits,
                mode: linear.mode
            )
        eval(qRes.wq, qRes.scales, aTyped, bTyped, aInit, bInit)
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
        if linear.mode == .affine {
            super.init(
                weight: qRes.wq,
                bias: linear.bias,
                scales: qRes.scales,
                biases: qRes.biases,
                groupSize: linear.groupSize,
                bits: linear.bits
            )
        } else {
            super.init(
                weight: qRes.wq,
                scales: qRes.scales,
                biases: qRes.biases,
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
        let filtered = local.filter { !SpectralLoRAMath.trainableKeys.contains($0) }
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
        return (residual + SpectralLoRAMath.factorProduct(a: loraA, b: loraB, scale: scale)) - baseWeightMatrix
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
        let merged = (residual + SpectralLoRAMath.factorProduct(a: loraA, b: loraB, scale: scale))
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
        let z = matmul(matmul(baseInput.asType(loraA.dtype), loraA), loraB)
        return baseOut + (MLXArray(scale) * z).asType(baseOut.dtype)
    }
}

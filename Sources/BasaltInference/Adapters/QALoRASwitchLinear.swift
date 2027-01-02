import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct SwitchLinearShape: Sendable, Equatable {
    public let inputDims: Int
    public let outputDims: Int
    public let numExperts: Int

    public init(inputDims: Int, outputDims: Int, numExperts: Int) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numExperts = numExperts
    }
}

public struct QALoRASwitchConfig: Sendable, Equatable {
    public var rank: Int
    public var groupSize: Int
    public var scale: Float
    public var useRSLoRA: Bool
    public var loraAlpha: Float?

    public init(
        rank: Int = 16,
        groupSize: Int = 64,
        scale: Float = 10.0,
        useRSLoRA: Bool = false,
        loraAlpha: Float? = nil
    ) {
        self.rank = rank
        self.groupSize = groupSize
        self.scale = scale
        self.useRSLoRA = useRSLoRA
        self.loraAlpha = loraAlpha
    }

    public func resolvedScale(prefix: String = "qalora_switch") throws(BasaltError) -> Float {
        try AdapterScalePolicy.resolveScale(
            rank: rank, loraAlpha: loraAlpha, useRSLoRA: useRSLoRA, defaultScale: scale, prefix: prefix
        )
    }

    public func validate(shape: SwitchLinearShape, prefix: String = "qalora_switch") throws(BasaltError) -> Float {
        guard shape.numExperts > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): numExperts (\(shape.numExperts)) must be positive")
        }
        let resolved = try resolvedScale(prefix: prefix)
        try QALoRAConfig(rank: rank, groupSize: groupSize, scale: resolved)
            .validate(inputDim: shape.inputDims, outputDim: shape.outputDims, prefix: prefix)
        return resolved
    }
}

public protocol QALoRASwitchAdapterLayer: QALoRAAdapterLayer {
    var switchShape: SwitchLinearShape { get }
    var scale: Float { get }
    var useRSLoRA: Bool { get }
}

struct SwitchForwardInputs {
    let x: MLXArray
    let indices: MLXArray
    let sortedIndices: Bool
    let loraA: MLXArray
    let loraB: MLXArray
    let groupSize: Int
    let scale: Float
    let scaleScalar: MLXArray
}

struct SwitchParameterSnapshot {
    let shape: SwitchLinearShape
    let weight: MLXArray
    let bias: MLXArray?
    let scales: MLXArray?
    let biases: MLXArray?
    let globalScale: MLXArray?
}

public enum QALoRASwitchMath: Sendable {
    public static func parameters(of layer: SwitchLinear) -> [String: MLXArray] {
        Dictionary(layer.parameters().flattened(), uniquingKeysWith: { first, _ in first })
    }

    public static func shape(of layer: SwitchLinear) throws(BasaltError) -> SwitchLinearShape {
        let params = parameters(of: layer)
        guard let weight = params["weight"], weight.ndim == 3 else {
            throw .invalidRequestStructure(details: "qalora_switch: expected 3D expert weight tensor")
        }
        if let quantized = layer as? QuantizedSwitchLinear {
            guard let scales = params["scales"], scales.ndim == 3 else {
                throw .invalidRequestStructure(details: "qalora_switch: quantized switch layer missing 3D scales tensor")
            }
            return SwitchLinearShape(
                inputDims: scales.dim(2) * quantized.groupSize, outputDims: weight.dim(1), numExperts: weight.dim(0)
            )
        }
        return SwitchLinearShape(inputDims: weight.dim(2), outputDims: weight.dim(1), numExperts: weight.dim(0))
    }

    public static func computeType(of layer: SwitchLinear) -> DType {
        let params = parameters(of: layer)
        let floats: Set<DType> = [.float16, .bfloat16, .float32]
        if layer is QuantizedSwitchLinear {
            return [params["biases"]?.dtype, params["scales"]?.dtype]
                .compactMap { $0 }.first(where: floats.contains) ?? .bfloat16
        }
        return params["weight"].flatMap { floats.contains($0.dtype) ? $0.dtype : nil } ?? .bfloat16
    }

    public static func targetFormat(of layer: QuantizedSwitchLinear) throws(BasaltError) -> QuantAlignedTargetFormat {
        switch layer.mode {
        case .affine: .affine(bits: layer.bits, groupSize: layer.groupSize)
        case .mxfp4: .mxfp4
        case .nvfp4: .nvfp4
        case .mxfp8: throw .invalidRequestStructure(details: "qalora_switch: unsupported quantization mode mxfp8")
        }
    }

    public static func quantizedForwardInput(_ x: MLXArray, scales: MLXArray) -> MLXArray {
        BasisLayerSupport.quantizedForwardInput(x, scales: scales)
    }

    public static func poolInput(_ x: MLXArray, groupSize: Int) -> MLXArray {
        groupSize > 1 ? QALoRAMath.poolInput(x, groupSize: groupSize) : x
    }

    static func forwardDelta(_ inputs: SwitchForwardInputs) -> MLXArray {
        let castX = BasisLayerSupport.castIfNeeded(inputs.x, to: inputs.loraA.dtype)
        let pooled = poolInput(castX, groupSize: inputs.groupSize)
        let hidden = MLX.gatherMM(pooled, inputs.loraA, rhsIndices: inputs.indices, sortedIndices: inputs.sortedIndices)
        let projected = MLX.gatherMM(hidden, inputs.loraB, rhsIndices: inputs.indices, sortedIndices: inputs.sortedIndices)
        let scalar = BasisLayerSupport.cachedScaleScalar(inputs.scale, cached: inputs.scaleScalar, for: projected.dtype)
        return scalar * projected
    }

    public static func materializeDelta(loraA: MLXArray, loraB: MLXArray, groupSize: Int, scale: Float) -> MLXArray {
        let product = matmul(loraA.asType(.float32), loraB.asType(.float32)).swappedAxes(-1, -2)
        return MLX.repeated(MLXArray(scale / Float(groupSize)) * product, count: groupSize, axis: -1)
    }

    public static func zeroDequantDelta(
        loraA: MLXArray, loraB: MLXArray, qaGroupSize: Int, targetGroupSize: Int, scale: Float
    ) -> MLXArray {
        let product = matmul(loraA.asType(.float32), loraB.asType(.float32)).swappedAxes(-1, -2)
        let deltaZ = MLXArray(scale / Float(qaGroupSize)) * product
        let ratio = qaGroupSize / max(1, targetGroupSize)
        return ratio > 1 ? MLX.repeated(deltaZ, count: ratio, axis: -1) : deltaZ
    }

    static func initialFactors(
        shape: SwitchLinearShape, rank: Int, groupSize: Int, dtype: DType
    ) -> (a: MLXArray, b: MLXArray) {
        let groups = shape.inputDims / groupSize
        let bound = Float(1.0) / Float(max(1, groups)).squareRoot()
        let a = MLXRandom.uniform(low: -bound, high: bound, [shape.numExperts, groups, rank], dtype: .float32).asType(dtype)
        let b = MLXArray.zeros([shape.numExperts, rank, shape.outputDims], dtype: dtype)
        eval(a, b)
        return (a, b)
    }

    static func snapshot(of layer: SwitchLinear, shape: SwitchLinearShape) throws(BasaltError) -> SwitchParameterSnapshot {
        let params = parameters(of: layer)
        guard let weight = params["weight"] else {
            throw .invalidRequestStructure(details: "qalora_switch: switch layer missing weight tensor")
        }
        return SwitchParameterSnapshot(
            shape: shape, weight: weight, bias: params["bias"],
            scales: params["scales"], biases: params["biases"], globalScale: params["global_scale"]
        )
    }

    static func dequantizeSwitch(_ layer: QuantizedSwitchLinear, snapshot: SwitchParameterSnapshot) -> MLXArray {
        guard let scales = snapshot.scales else { return snapshot.weight.asType(.float32) }
        return UniversalSourceReader.dequantizeSwitchLinear(
            layer, weight: snapshot.weight, scales: scales, biases: snapshot.biases, dtype: .float32
        )
    }

    static func buildDenseSwitch(_ snap: SwitchParameterSnapshot, weight: MLXArray? = nil) -> SwitchLinear {
        SwitchLinear(
            inputDims: snap.shape.inputDims, outputDims: snap.shape.outputDims, numExperts: snap.shape.numExperts,
            weight: weight ?? snap.weight, bias: snap.bias
        )
    }

    static func buildQuantizedSwitch(
        _ snap: SwitchParameterSnapshot,
        source: QuantizedSwitchLinear,
        weight: MLXArray? = nil,
        scales: MLXArray? = nil,
        biases: MLXArray? = nil
    ) -> Module {
        guard let resolvedScales = scales ?? snap.scales else { return buildDenseSwitch(snap, weight: weight) }
        return QuantizedSwitchLinear(
            weight: weight ?? snap.weight, scales: resolvedScales, biases: biases, bias: snap.bias,
            inputDims: snap.shape.inputDims, outputDims: snap.shape.outputDims, numExperts: snap.shape.numExperts,
            groupSize: source.groupSize, bits: source.bits, mode: source.mode, globalScale: snap.globalScale
        )
    }

    static func repackQuantizedSwitch(
        merged: MLXArray,
        snapshot: SwitchParameterSnapshot,
        source: QuantizedSwitchLinear
    ) -> QuantizedSwitchLinear {
        let typed = merged.asType(computeType(of: source))
        if source.mode == .nvfp4, source.globalScale != nil {
            let (wq, scales, nextGS) = WeightConverter.quantizedNVFP4(typed)
            return QuantizedSwitchLinear(
                weight: wq, scales: scales, biases: nil, bias: snapshot.bias,
                inputDims: snapshot.shape.inputDims, outputDims: snapshot.shape.outputDims,
                numExperts: snapshot.shape.numExperts, groupSize: source.groupSize,
                bits: source.bits, mode: source.mode, globalScale: nextGS
            )
        }
        return QuantizedSwitchLinear(
            buildDenseSwitch(snapshot, weight: typed),
            groupSize: source.groupSize, bits: source.bits, mode: source.mode, globalScale: source.globalScale
        )
    }
}

public final class QALoRASwitchLinear: SwitchLinear, QALoRASwitchAdapterLayer {
    public let switchShape: SwitchLinearShape
    public let qaGroupSize: Int
    public let scale: Float
    public let useRSLoRA: Bool
    private let scaleScalar: MLXArray
    private let snapshot: SwitchParameterSnapshot
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true

    public static func from(
        switchLinear: SwitchLinear, config: QALoRASwitchConfig = QALoRASwitchConfig()
    ) throws(BasaltError) -> any QALoRASwitchAdapterLayer {
        if let quantized = switchLinear as? QuantizedSwitchLinear {
            return try QuantizedQALoRASwitchLinear(switchLinear: quantized, config: config)
        }
        return try QALoRASwitchLinear(switchLinear: switchLinear, config: config)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = keys == nil ? local.filter { !QALoRAMath.trainableKeys.contains($0) } : local
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        QALoRASwitchMath.materializeDelta(loraA: loraA, loraB: loraB, groupSize: qaGroupSize, scale: scale)
    }

    public func fused() -> Module {
        let merged = (snapshot.weight.asType(.float32) + materializeDeltaWeight()).asType(snapshot.weight.dtype)
        eval(merged)
        return QALoRASwitchMath.buildDenseSwitch(snapshot, weight: merged)
    }

    public func reverted() -> Module {
        QALoRASwitchMath.buildDenseSwitch(snapshot)
    }

    public override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        let baseInput = BasisLayerSupport.castIfNeeded(x, to: snapshot.weight.dtype)
        let baseOut = super.callAsFunction(baseInput, indices, sortedIndices: sortedIndices)
        guard loraEnabled else { return baseOut }
        let delta = QALoRASwitchMath.forwardDelta(SwitchForwardInputs(
            x: baseInput, indices: indices, sortedIndices: sortedIndices,
            loraA: loraA, loraB: loraB, groupSize: qaGroupSize, scale: scale, scaleScalar: scaleScalar
        ))
        return baseOut + BasisLayerSupport.castIfNeeded(delta, to: baseOut.dtype)
    }

    public init(switchLinear: SwitchLinear, config: QALoRASwitchConfig = QALoRASwitchConfig()) throws(BasaltError) {
        let shape = try QALoRASwitchMath.shape(of: switchLinear)
        let resolvedScale = try config.validate(shape: shape, prefix: "qalora_switch")
        let snap = try QALoRASwitchMath.snapshot(of: switchLinear, shape: shape)
        let dtype = QALoRASwitchMath.computeType(of: switchLinear)
        let factors = QALoRASwitchMath.initialFactors(shape: shape, rank: config.rank, groupSize: config.groupSize, dtype: dtype)
        self.switchShape = shape
        self.qaGroupSize = config.groupSize
        self.scale = resolvedScale
        self.useRSLoRA = config.useRSLoRA
        self.scaleScalar = BasisLayerSupport.makeScaleScalar(resolvedScale, dtype: dtype)
        self.snapshot = snap
        self._loraA.wrappedValue = factors.a
        self._loraB.wrappedValue = factors.b
        super.init(inputDims: shape.inputDims, outputDims: shape.outputDims, numExperts: shape.numExperts, weight: snap.weight, bias: snap.bias)
        train(switchLinear.training)
        freeze()
    }
}

public final class QuantizedQALoRASwitchLinear: QuantizedSwitchLinear, QALoRASwitchAdapterLayer {
    public let switchShape: SwitchLinearShape
    public let qaGroupSize: Int
    public let scale: Float
    public let useRSLoRA: Bool
    private let scaleScalar: MLXArray
    private let snapshot: SwitchParameterSnapshot
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true

    public var supportsZeroDequantMerge: Bool {
        let params = QALoRASwitchMath.parameters(of: self)
        return mode == .affine && globalScale == nil && params["biases"] != nil
            && qaGroupSize >= groupSize && qaGroupSize.isMultiple(of: groupSize)
    }

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        let filtered = keys == nil ? local.filter { !QALoRAMath.trainableKeys.contains($0) } : local
        try super.freeze(recursive: recursive, keys: filtered, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        QALoRASwitchMath.materializeDelta(loraA: loraA, loraB: loraB, groupSize: qaGroupSize, scale: scale)
    }

    public func fusedZeroDequant() throws(BasaltError) -> QuantizedSwitchLinear {
        let params = QALoRASwitchMath.parameters(of: self)
        guard mode == .affine, globalScale == nil, let biases = params["biases"],
              let scales = params["scales"], let weight = params["weight"] else {
            throw .invalidRequestStructure(details: "qalora_switch: zero-dequant merge requires affine quantized switch weights with per-group biases")
        }
        guard qaGroupSize >= groupSize, qaGroupSize.isMultiple(of: groupSize) else {
            throw .invalidRequestStructure(details: "qalora_switch: zero-dequant merge requires QA groupSize \(qaGroupSize) divisible by quant groupSize \(groupSize)")
        }
        let deltaZ = QALoRASwitchMath.zeroDequantDelta(
            loraA: loraA, loraB: loraB, qaGroupSize: qaGroupSize, targetGroupSize: groupSize, scale: scale
        )
        let mergedBiases = (biases.asType(.float32) + deltaZ).asType(biases.dtype)
        eval(mergedBiases)
        return QuantizedSwitchLinear(
            weight: weight, scales: scales, biases: mergedBiases, bias: params["bias"],
            inputDims: switchShape.inputDims, outputDims: switchShape.outputDims, numExperts: switchShape.numExperts,
            groupSize: groupSize, bits: bits, mode: mode, globalScale: globalScale
        )
    }

    public func fused() -> Module {
        if supportsZeroDequantMerge {
            do { return try fusedZeroDequant() } catch {
                preconditionFailure("qalora_switch: supportsZeroDequantMerge diverged from fusedZeroDequant: \(error)")
            }
        }
        let merged = QALoRASwitchMath.dequantizeSwitch(self, snapshot: snapshot) + materializeDeltaWeight()
        return QALoRASwitchMath.repackQuantizedSwitch(merged: merged, snapshot: snapshot, source: self)
    }

    public func reverted() -> Module {
        QALoRASwitchMath.buildQuantizedSwitch(snapshot, source: self, biases: snapshot.biases)
    }

    public override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        let baseInput = snapshot.scales.map { QALoRASwitchMath.quantizedForwardInput(x, scales: $0) } ?? x
        let baseOut = super.callAsFunction(baseInput, indices, sortedIndices: sortedIndices)
        guard loraEnabled else { return baseOut }
        let delta = QALoRASwitchMath.forwardDelta(SwitchForwardInputs(
            x: baseInput, indices: indices, sortedIndices: sortedIndices,
            loraA: loraA, loraB: loraB, groupSize: qaGroupSize, scale: scale, scaleScalar: scaleScalar
        ))
        return baseOut + BasisLayerSupport.castIfNeeded(delta, to: baseOut.dtype)
    }

    public init(switchLinear: QuantizedSwitchLinear, config: QALoRASwitchConfig = QALoRASwitchConfig()) throws(BasaltError) {
        let shape = try QALoRASwitchMath.shape(of: switchLinear)
        let resolvedScale = try config.validate(shape: shape, prefix: "qalora_switch")
        let snap = try QALoRASwitchMath.snapshot(of: switchLinear, shape: shape)
        guard let scales = snap.scales else {
            throw .invalidRequestStructure(details: "qalora_switch: quantized switch layer missing scales tensor")
        }
        let dtype = QALoRASwitchMath.computeType(of: switchLinear)
        let factors = QALoRASwitchMath.initialFactors(shape: shape, rank: config.rank, groupSize: config.groupSize, dtype: dtype)
        self.switchShape = shape
        self.qaGroupSize = config.groupSize
        self.scale = resolvedScale
        self.useRSLoRA = config.useRSLoRA
        self.scaleScalar = BasisLayerSupport.makeScaleScalar(resolvedScale, dtype: dtype)
        self.snapshot = snap
        self._loraA.wrappedValue = factors.a
        self._loraB.wrappedValue = factors.b
        super.init(
            weight: snap.weight, scales: scales, biases: snap.biases, bias: snap.bias,
            inputDims: shape.inputDims, outputDims: shape.outputDims, numExperts: shape.numExperts,
            groupSize: switchLinear.groupSize, bits: switchLinear.bits, mode: switchLinear.mode, globalScale: switchLinear.globalScale
        )
        train(switchLinear.training)
        freeze()
    }
}

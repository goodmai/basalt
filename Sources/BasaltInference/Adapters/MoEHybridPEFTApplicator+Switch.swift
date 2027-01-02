import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class QuantizedSwitchSpectralLoRALinear: QuantizedSwitchLinear, ParameterEfficientLayer {
    public let switchShape: SwitchLinearShape
    public let scale: Float
    public let isDoRA: Bool
    private let scaleScalar: MLXArray
    private let snapshot: SwitchParameterSnapshot
    @ParameterInfo(key: "lora_a") public var loraA: MLXArray
    @ParameterInfo(key: "lora_b") public var loraB: MLXArray
    @ParameterInfo(key: "m") public var magnitude: MLXArray?
    public var adapterScale: Float { scale }
    public var loraEnabled: Bool = true

    public override func freeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        let trainable = isDoRA ? SwitchSpectralMath.doraTrainableKeys : SwitchSpectralMath.trainableKeys
        let local = keys ?? filterMap(filter: Self.filterLocalParameters).flattened().map(\.0)
        try super.freeze(recursive: recursive, keys: keys == nil ? local.filter { !trainable.contains($0) } : local, strict: strict)
    }

    public func materializeDeltaWeight() -> MLXArray {
        SwitchSpectralMath.fusedWeight(baseWeight: currentResidualDense(), a: loraA, b: loraB, scale: scale, magnitude: magnitude)
            - QALoRASwitchMath.dequantizeSwitch(self, snapshot: snapshot)
    }

    public func fused() -> Module {
        let merged = SwitchSpectralMath.fusedWeight(baseWeight: currentResidualDense(), a: loraA, b: loraB, scale: scale, magnitude: magnitude)
        return QALoRASwitchMath.repackQuantizedSwitch(merged: merged, snapshot: snapshot, source: self)
    }

    public func reverted() -> Module {
        QALoRASwitchMath.buildQuantizedSwitch(snapshot, source: self, biases: snapshot.biases)
    }

    public override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
        let params = QALoRASwitchMath.parameters(of: self)
        let baseInput = params["scales"].map { QALoRASwitchMath.quantizedForwardInput(x, scales: $0) } ?? x
        let baseOut = super.callAsFunction(baseInput, indices, sortedIndices: sortedIndices)
        guard loraEnabled else { return baseOut }
        let delta = QALoRASwitchMath.forwardDelta(SwitchForwardInputs(
            x: baseInput, indices: indices, sortedIndices: sortedIndices,
            loraA: loraA, loraB: loraB, groupSize: 1, scale: scale, scaleScalar: scaleScalar
        ))
        let out = baseOut + BasisLayerSupport.castIfNeeded(delta, to: baseOut.dtype)
        guard let magnitude else { return out }
        return applyActiveExpertDoRA(out: out, indices: indices, params: params, magnitude: magnitude)
    }

    private func applyActiveExpertDoRA(
        out: MLXArray, indices: MLXArray, params: [String: MLXArray], magnitude: MLXArray
    ) -> MLXArray {
        let wSrc = params["weight"] ?? snapshot.weight
        let sSrc = params["scales"] ?? snapshot.scales
        let bSrc = params["biases"] ?? snapshot.biases
        guard let sSrc else {
            return SwitchSpectralMath.applyDoRAScale(
                out: out, context: DoRASwitchContext(baseWeight: currentResidualDense(), indices: indices, a: loraA, b: loraB, scale: scale, magnitude: magnitude, bias: snapshot.bias)
            )
        }
        let flatW = wSrc[indices]
        let flatS = sSrc[indices]
        let flatB = bSrc?[indices]
        let gatheredBase = dequantizeGathered(flatW: flatW, flatS: flatS, flatB: flatB, indices: indices)
        let gatheredA = loraA[indices].asType(.float32)
        let gatheredB = loraB[indices].asType(.float32)
        let adapted = gatheredBase + MLXArray(scale) * matmul(gatheredA, gatheredB).swappedAxes(-1, -2)
        let denom = stopGradient(MLX.maximum(MLXLinalg.norm(adapted, axis: -1), MLXArray(Float(1e-8))))
        let ratio = MLX.expandedDimensions((magnitude[indices].asType(.float32) / denom).asType(out.dtype), axis: -2)
        guard let bias = snapshot.bias else { return out * ratio }
        let biasExp = MLX.expandedDimensions(bias[indices], axis: -2).asType(out.dtype)
        return (out - biasExp) * ratio + biasExp
    }

    private func dequantizeGathered(
        flatW: MLXArray, flatS: MLXArray, flatB: MLXArray?, indices: MLXArray
    ) -> MLXArray {
        if let gs = globalScale, UniversalSourceReader.isPerLeadingSliceGlobalScale(gs, count: switchShape.numExperts) {
            let raw = dequantized(flatW, scales: flatS, biases: flatB, groupSize: groupSize, bits: bits, mode: mode, dtype: .float32)
            let gatheredGS = gs.reshaped([switchShape.numExperts])[indices].asType(.float32) / Float(448 * 6)
            return raw * gatheredGS.expandedDimensions(axes: [-1, -2])
        }
        let scalarGS = globalScale.flatMap { $0.size == 1 ? ($0.ndim == 0 ? $0 : $0.reshaped([])).asType(.float32) : nil }
        return dequantized(
            flatW, scales: flatS, biases: flatB,
            groupSize: groupSize, bits: bits, mode: mode, globalScale: scalarGS, dtype: .float32
        )
    }

    private func currentResidualDense() -> MLXArray {
        let params = QALoRASwitchMath.parameters(of: self)
        guard let w = params["weight"], let s = params["scales"] else {
            return QALoRASwitchMath.dequantizeSwitch(self, snapshot: snapshot)
        }
        return UniversalSourceReader.dequantizeSwitchLinear(self, weight: w, scales: s, biases: params["biases"], dtype: .float32)
    }

    public init(switchLinear: QuantizedSwitchLinear, config: MoEHybridPEFTConfig) throws(BasaltError) {
        let shape = try QALoRASwitchMath.shape(of: switchLinear)
        let resolvedScale = try config.validate(prefix: "moe_hybrid_peft")
        let snap = try QALoRASwitchMath.snapshot(of: switchLinear, shape: shape)
        let factors = try SwitchSpectralMath.prepareFactors(layer: switchLinear, shape: shape, config: config, scale: resolvedScale)
        guard let resS = factors.residualScales else {
            throw .invalidRequestStructure(details: "moe_hybrid_peft: quantized switch residual missing scales")
        }
        self.switchShape = shape; self.scale = resolvedScale; self.isDoRA = factors.isDoRA
        self.scaleScalar = BasisLayerSupport.makeScaleScalar(resolvedScale, dtype: factors.a.dtype)
        self.snapshot = snap; self._loraA.wrappedValue = factors.a; self._loraB.wrappedValue = factors.b
        self._magnitude.wrappedValue = factors.magnitude
        super.init(weight: factors.residualWeight, scales: resS, biases: factors.residualBiases, bias: snap.bias, inputDims: shape.inputDims, outputDims: shape.outputDims, numExperts: shape.numExperts, groupSize: switchLinear.groupSize, bits: switchLinear.bits, mode: switchLinear.mode, globalScale: factors.residualGlobalScale)
        train(switchLinear.training)
        freeze()
    }
}

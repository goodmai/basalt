import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct ProjectionQuantSpec: Sendable, Equatable {
    public let mode: QuantizationMode
    public let bits: Int
    public let groupSize: Int
    public let hasGlobalScale: Bool
    public let dtype: DType

    public init(mode: QuantizationMode, bits: Int, groupSize: Int, hasGlobalScale: Bool, dtype: DType) {
        self.mode = mode
        self.bits = bits
        self.groupSize = groupSize
        self.hasGlobalScale = hasGlobalScale
        self.dtype = dtype
    }

    public var label: String {
        switch mode {
        case .affine: "affine:\(bits):\(groupSize)"
        case .mxfp4: "mxfp4"
        case .mxfp8: "mxfp8"
        case .nvfp4: hasGlobalScale ? "nvfp4+global" : "nvfp4"
        @unknown default: "quant:\(bits):\(groupSize)"
        }
    }
}

public struct DecodedLinearProjection {
    public let weight: MLXArray
    public let bias: MLXArray?
    public let scale: Float
    public let quantSpec: ProjectionQuantSpec?
    public let originalDType: DType
}

public struct DecodedSwitchProjection {
    public let weight: MLXArray
    public let bias: MLXArray?
    public let scale: Float
    public let quantSpec: ProjectionQuantSpec?
    public let originalDType: DType
}

public enum QuantizedProjectionCodec {
    public static func detachedCopy(_ array: MLXArray) -> MLXArray {
        if array.dtype == .float64 {
            return Device.withDefaultDevice(.cpu) {
                let copy = stopGradient(array + MLXArray(0, dtype: .float64))
                eval(copy)
                return copy
            }
        }
        let zero = MLXArray(0, dtype: array.dtype)
        let copy = stopGradient(array + zero)
        eval(copy)
        return copy
    }

    public static func decodeLinear(_ linear: Linear, scale: Float = 1.0) throws(BasaltError) -> DecodedLinearProjection {
        guard scale.isFinite, scale != 0 else {
            throw .invalidRequestStructure(details: "projection scale must be finite and non-zero")
        }
        let bias = linear.bias.map { ($0.asType(.float32) * scale) }
        if let ql = linear as? QuantizedLinear {
            let quant = BaseConfiguration.Quantization(groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode)
            let dense = UniversalSourceReader.dequantizeWithGlobalScale(
                ql.weight, scales: ql.scales, biases: ql.biases,
                globalScale: ql.globalScale, quantization: quant, dtype: .float32)
            let scaled = scale == 1.0 ? dense : (dense * scale)
            let outDType = ql.scales.dtype.isFloatingPoint ? ql.scales.dtype : .float32
            let spec = ProjectionQuantSpec(
                mode: ql.mode, bits: ql.bits, groupSize: ql.groupSize,
                hasGlobalScale: ql.globalScale != nil, dtype: outDType)
            eval(scaled)
            if let bias { eval(bias) }
            return DecodedLinearProjection(
                weight: scaled, bias: bias, scale: scale, quantSpec: spec, originalDType: outDType)
        }
        let w = scale == 1.0 ? linear.weight.asType(.float32) : (linear.weight.asType(.float32) * scale)
        eval(w)
        if let bias { eval(bias) }
        return DecodedLinearProjection(
            weight: w, bias: bias, scale: scale, quantSpec: nil, originalDType: linear.weight.dtype)
    }

    public static func encodeLinear(
        weight: MLXArray,
        bias: MLXArray?,
        scale: Float = 1.0,
        quantSpec: ProjectionQuantSpec?,
        targetDType: DType = .float32
    ) throws(BasaltError) -> Linear {
        guard scale.isFinite, scale != 0 else {
            throw .invalidRequestStructure(details: "projection scale must be finite and non-zero")
        }
        let invScale: Float = 1.0 / scale
        let rawWeight = scale == 1.0 ? weight.asType(.float32) : (weight.asType(.float32) * invScale)
        let rawBias = bias.map { scale == 1.0 ? $0.asType(.float32) : ($0.asType(.float32) * invScale) }
        guard let spec = quantSpec else {
            let castW = rawWeight.asType(targetDType)
            let castB = rawBias?.asType(targetDType)
            eval(castW)
            if let castB { eval(castB) }
            return Linear(weight: castW, bias: castB)
        }
        let encodeDType = spec.dtype.isFloatingPoint ? spec.dtype : .bfloat16
        let requiredGroup = spec.mode == .nvfp4 ? 16 : spec.groupSize
        guard rawWeight.dim(-1).isMultiple(of: requiredGroup) else {
            throw .invalidRequestStructure(
                details: "quantized Linear input dim \(rawWeight.dim(-1)) not divisible by groupSize \(requiredGroup)")
        }
        let castW = rawWeight.asType(encodeDType)
        let castB = rawBias?.asType(encodeDType)
        if spec.mode == .nvfp4 {
            let (wq, scales, globalScale) = WeightConverter.quantizedNVFP4(castW)
            let module = QuantizedLinear(
                weight: wq, bias: castB, scales: scales, biases: nil,
                groupSize: 16, bits: 4, mode: .nvfp4, globalScale: globalScale)
            eval(module)
            return module
        }
        let module = QuantizedLinear(
            weight: castW, bias: castB, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode)
        eval(module)
        return module
    }

    public static func decodeSwitch(
        _ module: SwitchLinear,
        scale: Float = 1.0
    ) throws(BasaltError) -> DecodedSwitchProjection {
        guard scale.isFinite, scale != 0 else {
            throw .invalidRequestStructure(details: "switch projection scale must be finite and non-zero")
        }
        let params = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        guard let rawW = params["weight"], rawW.ndim == 3 else {
            throw .invalidRequestStructure(details: "SwitchLinear missing 3D weight tensor")
        }
        let rawB = params["bias"]
        let scaledB = rawB.map { scale == 1.0 ? $0.asType(.float32) : ($0.asType(.float32) * scale) }
        if let qsw = module as? QuantizedSwitchLinear, let scales = params["scales"] {
            let dense = UniversalSourceReader.dequantizeSwitchLinear(
                qsw, weight: rawW, scales: scales, biases: params["biases"], dtype: .float32)
            let scaled = scale == 1.0 ? dense : (dense * scale)
            let outDType = scales.dtype.isFloatingPoint ? scales.dtype : .bfloat16
            let spec = ProjectionQuantSpec(
                mode: qsw.mode, bits: qsw.bits, groupSize: qsw.groupSize,
                hasGlobalScale: qsw.globalScale != nil, dtype: outDType)
            eval(scaled)
            if let scaledB { eval(scaledB) }
            return DecodedSwitchProjection(
                weight: scaled, bias: scaledB, scale: scale, quantSpec: spec, originalDType: outDType)
        }
        let w = scale == 1.0 ? rawW.asType(.float32) : (rawW.asType(.float32) * scale)
        eval(w)
        if let scaledB { eval(scaledB) }
        return DecodedSwitchProjection(
            weight: w, bias: scaledB, scale: scale, quantSpec: nil, originalDType: rawW.dtype)
    }

    public static func encodeSwitch(
        weight: MLXArray,
        bias: MLXArray?,
        scale: Float = 1.0,
        quantSpec: ProjectionQuantSpec?,
        targetDType: DType = .float32
    ) throws(BasaltError) -> SwitchLinear {
        guard weight.ndim == 3 else {
            throw .invalidRequestStructure(details: "SwitchLinear weight must be 3D [E, out, in]")
        }
        guard scale.isFinite, scale != 0 else {
            throw .invalidRequestStructure(details: "switch projection scale must be finite and non-zero")
        }
        let invScale: Float = 1.0 / scale
        let rawW = scale == 1.0 ? weight.asType(.float32) : (weight.asType(.float32) * invScale)
        let rawB = bias.map { scale == 1.0 ? $0.asType(.float32) : ($0.asType(.float32) * invScale) }
        let numExperts = rawW.dim(0)
        let outDims = rawW.dim(1)
        let inDims = rawW.dim(2)
        guard let spec = quantSpec else {
            let castW = rawW.asType(targetDType)
            let castB = rawB?.asType(targetDType)
            let sw = SwitchLinear(
                inputDims: inDims, outputDims: outDims, numExperts: numExperts,
                weight: castW, bias: castB)
            eval(sw)
            return sw
        }
        let encodeDType = spec.dtype.isFloatingPoint ? spec.dtype : .bfloat16
        let requiredGroup = spec.mode == .nvfp4 ? 16 : spec.groupSize
        guard inDims.isMultiple(of: requiredGroup) else {
            throw .invalidRequestStructure(
                details: "quantized SwitchLinear input dim \(inDims) not divisible by groupSize \(requiredGroup)")
        }
        let castW = rawW.asType(encodeDType)
        let castB = rawB?.asType(encodeDType)
        if spec.mode == .nvfp4 {
            let (wq, scales, globalScale) = WeightConverter.quantizedNVFP4(castW)
            let qsw = QuantizedSwitchLinear(
                weight: wq, scales: scales, biases: nil, bias: castB,
                inputDims: inDims, outputDims: outDims, numExperts: numExperts,
                groupSize: 16, bits: 4, mode: .nvfp4, globalScale: globalScale)
            eval(qsw)
            return qsw
        }
        let sw = SwitchLinear(
            inputDims: inDims, outputDims: outDims, numExperts: numExperts,
            weight: castW, bias: castB)
        let qsw = QuantizedSwitchLinear(sw, groupSize: spec.groupSize, bits: spec.bits, mode: spec.mode)
        eval(qsw)
        return qsw
    }
}

extension QuantizedProjectionCodec {
    public static func cloneLinearSnapshot(_ linear: Linear) -> Linear {
        if let ql = linear as? QuantizedLinear {
            return QuantizedLinear(
                weight: detachedCopy(ql.weight),
                bias: ql.bias.map(detachedCopy),
                scales: detachedCopy(ql.scales),
                biases: ql.biases.map(detachedCopy),
                groupSize: ql.groupSize,
                bits: ql.bits,
                mode: ql.mode,
                globalScale: ql.globalScale.map(detachedCopy)
            )
        }
        return Linear(weight: detachedCopy(linear.weight), bias: linear.bias.map(detachedCopy))
    }

    public static func cloneSwitchSnapshot(_ module: SwitchLinear) throws(BasaltError) -> SwitchLinear {
        let params = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        guard let rawW = params["weight"], rawW.ndim == 3 else {
            throw .invalidRequestStructure(details: "SwitchLinear missing 3D weight during snapshot clone")
        }
        let numExperts = rawW.dim(0)
        let outputDims = rawW.dim(1)
        if let qsw = module as? QuantizedSwitchLinear, let scales = params["scales"] {
            let inputDims = scales.dim(2) * qsw.groupSize
            return QuantizedSwitchLinear(
                weight: detachedCopy(rawW),
                scales: detachedCopy(scales),
                biases: params["biases"].map(detachedCopy),
                bias: params["bias"].map(detachedCopy),
                inputDims: inputDims,
                outputDims: outputDims,
                numExperts: numExperts,
                groupSize: qsw.groupSize,
                bits: qsw.bits,
                mode: qsw.mode,
                globalScale: qsw.globalScale.map(detachedCopy)
            )
        }
        return SwitchLinear(
            inputDims: rawW.dim(2),
            outputDims: outputDims,
            numExperts: numExperts,
            weight: detachedCopy(rawW),
            bias: params["bias"].map(detachedCopy)
        )
    }

    public static func toDoubles(_ array: MLXArray) -> [Double] {
        if array.dtype == .float64 {
            return Device.withDefaultDevice(.cpu) {
                let flat = array.reshaped([-1])
                eval(flat)
                return flat.asArray(Double.self)
            }
        }
        let flat = array.asType(.float32).reshaped([-1])
        eval(flat)
        return flat.asArray(Float.self).map(Double.init)
    }

    public static func fromDoubles(_ values: [Double], shape: [Int], dtype: DType = .float32) -> MLXArray {
        let floats = values.map(Float.init)
        let arr = MLXArray(floats).reshaped(shape)
        return dtype == .float32 ? arr : arr.asType(dtype)
    }

    public static func formatLabel(for spec: ProjectionQuantSpec?) -> String {
        spec?.label ?? "dense"
    }
}

extension QuantizedProjectionCodec {
    public static func appendQuantizedLinearRows(
        base: QuantizedLinear,
        newRows: MLXArray,
        mergedBias: MLXArray?,
        scale: Float = 1.0
    ) throws(BasaltError) -> QuantizedLinear? {
        guard scale.isFinite, scale != 0 else {
            throw .invalidRequestStructure(details: "projection scale must be finite and non-zero")
        }
        guard base.mode != .nvfp4, base.globalScale == nil else { return nil }
        let invScale: Float = 1.0 / scale
        let rawNew = scale == 1.0 ? newRows.asType(.float32) : (newRows.asType(.float32) * invScale)
        let encodeDType = base.scales.dtype.isFloatingPoint ? base.scales.dtype : .bfloat16
        guard rawNew.dim(-1).isMultiple(of: base.groupSize) else {
            throw .invalidRequestStructure(
                details: "quantized Linear append input dim \(rawNew.dim(-1)) not divisible by groupSize \(base.groupSize)")
        }
        let packedNew = QuantizedLinear(
            weight: rawNew.asType(encodeDType), bias: nil,
            groupSize: base.groupSize, bits: base.bits, mode: base.mode)
        let mergedW = concatenated([detachedCopy(base.weight), packedNew.weight], axis: 0)
        let mergedS = concatenated([detachedCopy(base.scales), packedNew.scales], axis: 0)
        let mergedQBiases: MLXArray?
        if let oldB = base.biases, let addB = packedNew.biases {
            mergedQBiases = concatenated([detachedCopy(oldB), addB], axis: 0)
        } else {
            mergedQBiases = nil
        }
        let rawBias = mergedBias.map { b in
            let scaled = scale == 1.0 ? b.asType(.float32) : (b.asType(.float32) * invScale)
            return scaled.asType(encodeDType)
        }
        let out = QuantizedLinear(
            weight: mergedW, bias: rawBias, scales: mergedS, biases: mergedQBiases,
            groupSize: base.groupSize, bits: base.bits, mode: base.mode, globalScale: nil)
        eval(out)
        return out
    }

    public static func appendQuantizedSwitchExperts(
        base: QuantizedSwitchLinear,
        appendedWeights: MLXArray,
        mergedBias: MLXArray?,
        scale: Float = 1.0
    ) throws(BasaltError) -> QuantizedSwitchLinear? {
        guard scale.isFinite, scale != 0 else {
            throw .invalidRequestStructure(details: "switch projection scale must be finite and non-zero")
        }
        guard base.mode != .nvfp4, base.globalScale == nil else { return nil }
        let params = Dictionary(uniqueKeysWithValues: base.parameters().flattened())
        guard let oldW = params["weight"], let oldS = params["scales"] else { return nil }
        let invScale: Float = 1.0 / scale
        let rawNew = scale == 1.0 ? appendedWeights.asType(.float32) : (appendedWeights.asType(.float32) * invScale)
        let encodeDType = oldS.dtype.isFloatingPoint ? oldS.dtype : .bfloat16
        let inDims = oldS.dim(2) * base.groupSize
        guard rawNew.dim(2) == inDims, inDims.isMultiple(of: base.groupSize) else {
            throw .invalidRequestStructure(details: "quantized SwitchLinear append input dim mismatch")
        }
        let tempSwitch = SwitchLinear(
            inputDims: inDims, outputDims: oldW.dim(1), numExperts: rawNew.dim(0),
            weight: rawNew.asType(encodeDType), bias: nil)
        let packedNew = QuantizedSwitchLinear(
            tempSwitch, groupSize: base.groupSize, bits: base.bits, mode: base.mode)
        let newParams = Dictionary(uniqueKeysWithValues: packedNew.parameters().flattened())
        guard let newW = newParams["weight"], let newS = newParams["scales"] else { return nil }
        let mergedW = concatenated([detachedCopy(oldW), newW], axis: 0)
        let mergedS = concatenated([detachedCopy(oldS), newS], axis: 0)
        let mergedQBiases: MLXArray?
        if let oldB = params["biases"], let addB = newParams["biases"] {
            mergedQBiases = concatenated([detachedCopy(oldB), addB], axis: 0)
        } else {
            mergedQBiases = nil
        }
        let rawBias = mergedBias.map { b in
            let scaled = scale == 1.0 ? b.asType(.float32) : (b.asType(.float32) * invScale)
            return scaled.asType(encodeDType)
        }
        let out = QuantizedSwitchLinear(
            weight: mergedW, scales: mergedS, biases: mergedQBiases, bias: rawBias,
            inputDims: inDims, outputDims: oldW.dim(1), numExperts: oldW.dim(0) + rawNew.dim(0),
            groupSize: base.groupSize, bits: base.bits, mode: base.mode, globalScale: nil)
        eval(out)
        return out
    }
}

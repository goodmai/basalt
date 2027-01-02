import BasaltCore
import MLX
import MLXNN

private final class BlockFP8MetaBox {
    var array: MLXArray
    init(_ array: MLXArray) { self.array = array }
}

package final class BlockFP8Linear: Linear, Quantized {
    @ParameterInfo(key: "weight_scale_inv") package var weightScaleInv: MLXArray
    package let blockM: Int
    package let blockN: Int
    package private(set) var layout: BlockFP8Layout
    private let blockMetaBox: BlockFP8MetaBox

    package var groupSize: Int { blockN > 0 ? blockN : max(1, layout.cols) }
    package var bits: Int { 8 }
    package var mode: QuantizationMode { .mxfp8 }
    package var format: FP8Format { layout.format }

    package init(
        weight: MLXArray,
        weightScaleInv: MLXArray,
        bias: MLXArray? = nil,
        blockM: Int = 128,
        blockN: Int = 128,
        format: FP8Format = .e4m3fn
    ) throws(BasaltError) {
        guard weight.dtype == .uint8 else {
            throw .modelConfigurationInvalid(
                path: "weight",
                reason: "BlockFP8Linear requires uint8 FP8 weight, got \(weight.dtype)"
            )
        }
        guard weightScaleInv.dtype.isFloatingPoint, !weightScaleInv.dtype.isComplex else {
            throw .modelConfigurationInvalid(
                path: "weight_scale_inv",
                reason: "BlockFP8Linear requires floating-point scale, got \(weightScaleInv.dtype)"
            )
        }
        let normalizedScale = weightScaleInv.dtype == .float64
            ? weightScaleInv.asType(.float32, stream: .cpu)
            : weightScaleInv
        let resolved = try BlockFP8Layout.resolve(
            weightShape: weight.shape,
            scaleShape: normalizedScale.shape,
            blockM: blockM,
            blockN: blockN,
            format: format
        )
        if let bias, (!bias.dtype.isFloatingPoint || bias.dtype.isComplex || bias.ndim != 1 || bias.dim(0) != resolved.rows) {
            throw .modelConfigurationInvalid(
                path: "bias",
                reason: "BlockFP8Linear bias dtype/shape \(bias.dtype)/\(bias.shape) invalid for outFeatures \(resolved.rows)"
            )
        }
        self.blockM = resolved.blockM
        self.blockN = resolved.blockN
        self.layout = resolved
        let meta = resolved.makeMetaArray()
        eval(meta)
        self.blockMetaBox = BlockFP8MetaBox(meta)
        self._weightScaleInv.wrappedValue = normalizedScale.ndim == 0 ? normalizedScale : contiguous(normalizedScale)
        super.init(weight: contiguous(weight), bias: bias)
        freeze()
        train(false)
    }

    package override func unfreeze(
        recursive: Bool = true,
        keys: [String]? = nil,
        strict: Bool = false
    ) throws {
        try super.unfreeze(recursive: recursive, keys: keys, strict: strict)
        try freeze(recursive: false, keys: ["weight", "weight_scale_inv"], strict: false)
    }

    @discardableResult
    package override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        let prepared = try preflightUpdate(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
        try super.update(parameters: prepared.sanitized, verify: .none, path: path, modulePath: modulePath)
        if prepared.layout != layout {
            layout = prepared.layout
            let meta = prepared.layout.makeMetaArray()
            eval(meta)
            blockMetaBox.array = meta
        }
        return self
    }

    package override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let inputs = BlockFP8DispatchInputs(
            weight: weight,
            scales: weightScaleInv,
            bias: bias,
            layout: layout,
            meta: blockMetaBox.array
        )
        return BlockFP8MetalKernel.matmul(x, inputs: inputs, training: training)
    }

    package func dequantizedWeight(dtype: DType = .bfloat16) -> MLXArray {
        let inputs = BlockFP8DispatchInputs(
            weight: weight,
            scales: weightScaleInv,
            bias: nil,
            layout: layout,
            meta: blockMetaBox.array
        )
        if Device.defaultDevice() == .gpu,
           let fast = BlockFP8MetalKernel.dequantize(inputs, outputDType: dtype) {
            return fast
        }
        return BlockFP8MetalKernel.dequantizeStockMLX(inputs, outputDType: dtype)
    }
}

extension BlockFP8Linear {
    private func preflightUpdate(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String],
        modulePath: [String]
    ) throws -> (sanitized: ModuleParameters, layout: BlockFP8Layout) {
        let fullModulePath = modulePath + ["BlockFP8Linear"]
        let modelItems = items()
        var expected: [String: MLXArray] = ["weight": weight, "weight_scale_inv": weightScaleInv]
        if let bias { expected["bias"] = bias }
        var incoming: [String: MLXArray] = [:]
        var unknownKeys: [String] = []
        for (key, entry) in parameters {
            guard let item = modelItems[key] else {
                unknownKeys.append(key)
                continue
            }
            if case .none = entry {
                if verify.contains(.allModelKeysSet), expected[key] != nil {
                    throw UpdateError.keyNotFound(path: path + [key], modules: fullModulePath)
                }
                continue
            }
            guard let existing = expected[key], case .value(let array) = entry else {
                throw UpdateError.incompatibleItems(
                    path: path + [key],
                    modules: fullModulePath,
                    item: item.description,
                    value: String(describing: entry.mapValues { $0.shape.description })
                )
            }
            if verify.contains(.shapeMismatch), existing.shape != array.shape {
                throw UpdateError.mismatchedSize(
                    path: path + [key], modules: fullModulePath, expectedShape: existing.shape, actualShape: array.shape
                )
            }
            incoming[key] = array
        }
        if verify.contains(.noUnusedKeys), !unknownKeys.isEmpty {
            throw UpdateError.unhandledKeys(path: path, modules: fullModulePath, keys: unknownKeys.sorted())
        }
        if verify.contains(.allModelKeysSet) {
            for key in expected.keys.sorted() where incoming[key] == nil {
                throw UpdateError.keyNotFound(path: path + [key], modules: fullModulePath)
            }
        }
        return try validateProspectiveTensors(incoming: incoming)
    }

    private func validateProspectiveTensors(
        incoming: [String: MLXArray]
    ) throws -> (sanitized: ModuleParameters, layout: BlockFP8Layout) {
        let prospectiveWeight = incoming["weight"] ?? weight
        let prospectiveScaleRaw = incoming["weight_scale_inv"] ?? weightScaleInv
        let prospectiveBias = incoming["bias"] ?? bias
        guard prospectiveWeight.dtype == .uint8 else {
            throw BasaltError.modelConfigurationInvalid(
                path: "weight", reason: "BlockFP8Linear requires uint8 FP8 weight, got \(prospectiveWeight.dtype)"
            )
        }
        guard prospectiveScaleRaw.dtype.isFloatingPoint, !prospectiveScaleRaw.dtype.isComplex else {
            throw BasaltError.modelConfigurationInvalid(
                path: "weight_scale_inv", reason: "BlockFP8Linear requires floating-point scale, got \(prospectiveScaleRaw.dtype)"
            )
        }
        let normScale = prospectiveScaleRaw.dtype == .float64 ? prospectiveScaleRaw.asType(.float32, stream: .cpu) : prospectiveScaleRaw
        let refreshed = try BlockFP8Layout.resolve(
            weightShape: prospectiveWeight.shape, scaleShape: normScale.shape, blockM: blockM, blockN: blockN, format: layout.format
        )
        if let b = prospectiveBias, (!b.dtype.isFloatingPoint || b.dtype.isComplex || b.ndim != 1 || b.dim(0) != refreshed.rows) {
            throw BasaltError.modelConfigurationInvalid(
                path: "bias", reason: "BlockFP8Linear bias dtype/shape \(b.dtype)/\(b.shape) invalid for outFeatures \(refreshed.rows)"
            )
        }
        var sanitizedFlat: [String: MLXArray] = [:]
        if let w = incoming["weight"] { sanitizedFlat["weight"] = contiguous(w) }
        if incoming["weight_scale_inv"] != nil {
            sanitizedFlat["weight_scale_inv"] = normScale.ndim == 0 ? normScale : contiguous(normScale)
        }
        if let b = incoming["bias"] { sanitizedFlat["bias"] = b }
        return (ModuleParameters.unflattened(sanitizedFlat), refreshed)
    }
}

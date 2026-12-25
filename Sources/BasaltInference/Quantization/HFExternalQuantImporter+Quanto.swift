import BasaltCore
import Foundation
import MLX

extension HFExternalQuantImporter {
    private static let quantoCompanionSuffixes = [
        "._scale", "._shift", "._data._scale", "._data._shift",
    ]

    private struct QuantoExportContext {
        var companions: ShardCompanions
        var writer: ShardWriter
        var summary: WeightConverter.Summary
        let dtype: DType
    }

    package static func dequantizeQuantoTensor(
        data: MLXArray,
        scale: MLXArray,
        shift: MLXArray? = nil,
        config: OptimumQuantoConfig,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        let label = config.detectedFormatLabel
        try validateQuantoDTypes(data: data, scale: scale, shift: shift, config: config)
        let (values, logicalShape) = try decodeQuantoValues(data, config: config, label: label)
        let scaleF32 = scale.asType(.float32)
        try validateFinite(scaleF32, label: "\(label)._scale")
        let (reshapedScale, scaleSplit) = try reshapeQuantoParam(
            scaleF32,
            weightShape: logicalShape,
            config: config,
            label: "\(label)._scale"
        )
        let centered: MLXArray
        if let shift {
            let shiftF32 = shift.asType(.float32)
            try validateFinite(shiftF32, label: "\(label)._shift")
            let (reshapedShift, shiftSplit) = try reshapeQuantoParam(
                shiftF32,
                weightShape: logicalShape,
                config: config,
                label: "\(label)._shift"
            )
            let base = shiftSplit.map { values.reshaped($0) } ?? values
            centered = (base - reshapedShift).reshaped(logicalShape)
        } else if config.weights == .qint4 {
            centered = values - Float(8.0)
        } else {
            centered = values
        }
        let scaled = if let scaleSplit {
            (centered.reshaped(scaleSplit) * reshapedScale).reshaped(logicalShape)
        } else {
            centered * reshapedScale
        }
        let overflow = MLX.logicalAnd(MLX.isFinite(values), MLX.logicalNot(MLX.isFinite(scaled)))
        eval(overflow)
        if MLX.any(overflow).item(Bool.self) {
            throw .modelConfigurationInvalid(path: label, reason: "dequantization overflow detected")
        }
        return scaled.asType(dtype)
    }

    package static func exportQuantoCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let config = try OptimumQuantoFormatParser.parse(configData: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing quant_method=quanto quantization_config")
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var ctx = QuantoExportContext(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: summary,
            dtype: dtype
        )
        for name in shardNames {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            try exportQuantoShard(arrays: arrays, shard: shard, config: config, ctx: &ctx)
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(config.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }
}

extension HFExternalQuantImporter {
    private static func exportQuantoShard(
        arrays: [String: MLXArray],
        shard: URL,
        config: OptimumQuantoConfig,
        ctx: inout QuantoExportContext
    ) throws {
        for key in arrays.keys.sorted() where !quantoCompanionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let (outKey, outTensor, consumed) = try convertQuantoEntry(
                key: key,
                tensor: tensor,
                arrays: arrays,
                shard: shard,
                config: config,
                ctx: &ctx
            )
            eval(outTensor)
            ctx.summary.tensors += consumed
            ctx.summary.outputTensors += 1
            ctx.summary.bytesAfter += outTensor.nbytes
            try ctx.writer.add([outKey: outTensor])
        }
    }

    private static func convertQuantoEntry(
        key: String,
        tensor: MLXArray,
        arrays: [String: MLXArray],
        shard: URL,
        config: OptimumQuantoConfig,
        ctx: inout QuantoExportContext
    ) throws -> (String, MLXArray, Int) {
        if key.hasSuffix(".weight._data._data") {
            let stem = String(key.dropLast(".weight._data._data".count))
            let scale = try (ctx.companions.tensor(stem + ".weight._scale", in: arrays, shard: shard)
                ?? ctx.companions.tensor(stem + ".weight._data._scale", in: arrays, shard: shard))
            guard let scale else {
                throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing _scale for \(key)")
            }
            let shift = try (ctx.companions.tensor(stem + ".weight._shift", in: arrays, shard: shard)
                ?? ctx.companions.tensor(stem + ".weight._data._shift", in: arrays, shard: shard))
            let dense = try dequantizeQuantoTensor(data: tensor, scale: scale, shift: shift, config: config, dtype: ctx.dtype)
            return (stem + ".weight", dense, 2 + (shift == nil ? 0 : 1))
        }
        if key.hasSuffix(".weight._data") {
            let stem = String(key.dropLast(".weight._data".count))
            guard let scale = try ctx.companions.tensor(stem + ".weight._scale", in: arrays, shard: shard) else {
                throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing _scale for \(key)")
            }
            let shift = try ctx.companions.tensor(stem + ".weight._shift", in: arrays, shard: shard)
            let dense = try dequantizeQuantoTensor(data: tensor, scale: scale, shift: shift, config: config, dtype: ctx.dtype)
            return (stem + ".weight", dense, 2 + (shift == nil ? 0 : 1))
        }
        if key.hasSuffix(".weight.weight") {
            let stem = String(key.dropLast(".weight.weight".count))
            let dense = tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor
            return (stem + ".weight", dense, 1)
        }
        let dense = tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor
        return (key, dense, 1)
    }
}

extension HFExternalQuantImporter {
    private static func validateQuantoDTypes(
        data: MLXArray,
        scale: MLXArray,
        shift: MLXArray?,
        config: OptimumQuantoConfig
    ) throws(BasaltError) {
        let label = config.detectedFormatLabel
        guard scale.dtype.isFloatingPoint else {
            throw .modelConfigurationInvalid(path: "\(label)._scale", reason: "scale must be floating-point, got \(scale.dtype)")
        }
        if let shift, shift.dtype == .bool {
            throw .modelConfigurationInvalid(path: "\(label)._shift", reason: "shift dtype \(shift.dtype) is unsupported")
        }
        switch config.weights {
        case .qint4, .qfloat8E4M3FN, .qfloat8E5M2:
            guard data.dtype == .uint8 else {
                throw .modelConfigurationInvalid(path: label, reason: "\(config.weights.rawValue) _data must be uint8, got \(data.dtype)")
            }
        case .qint8:
            guard data.dtype == .int8 || (data.dtype == .uint8 && shift != nil) else {
                throw .modelConfigurationInvalid(path: label, reason: "qint8 _data must be int8 (or uint8 with _shift), got \(data.dtype)")
            }
        }
    }

    private static func decodeQuantoValues(
        _ data: MLXArray,
        config: OptimumQuantoConfig,
        label: String
    ) throws(BasaltError) -> (MLXArray, [Int]) {
        guard data.ndim >= 1 else {
            throw .modelConfigurationInvalid(path: label, reason: "_data must have rank >= 1, got \(data.shape)")
        }
        _ = try OptimumQuantoFormatCore.elementCount(of: data.shape, label: label)
        switch config.weights {
        case .qint4:
            let raw = data.asType(.uint32)
            let shiftShape = Array(repeating: 1, count: raw.ndim) + [2]
            let shifts = MLXArray([0, 4] as [UInt32], shiftShape)
            let nibbles = (raw.expandedDimensions(axis: -1) >> shifts) & UInt32(0x0F)
            let outShape = Array(raw.shape.dropLast()) + [raw.dim(-1) * 2]
            return (nibbles.reshaped(outShape).asType(.float32), outShape)
        case .qint8:
            return (data.asType(.float32), data.shape)
        case .qfloat8E4M3FN:
            let lut = MLXArray(OptimumQuantoFormatCore.e4m3fnLUT)
            return (lut.take(data.asType(.int32)), data.shape)
        case .qfloat8E5M2:
            let lut = MLXArray(OptimumQuantoFormatCore.e5m2LUT)
            return (lut.take(data.asType(.int32)), data.shape)
        }
    }

    private static func reshapeQuantoParam(
        _ param: MLXArray,
        weightShape: [Int],
        config: OptimumQuantoConfig,
        label: String
    ) throws(BasaltError) -> (MLXArray, [Int]?) {
        let plan = try OptimumQuantoFormatCore.resolveBroadcastPlan(
            weightShape: weightShape,
            paramShape: param.shape,
            axis: config.axis,
            groupSize: config.groupSize,
            label: label
        )
        return (param.reshaped(plan.reshapedParamShape), plan.groupSplitShape)
    }

    private static func validateFinite(_ array: MLXArray, label: String) throws(BasaltError) {
        let ok = MLX.all(MLX.isFinite(array))
        eval(ok)
        guard ok.item(Bool.self) else {
            throw .modelConfigurationInvalid(path: label, reason: "tensor contains non-finite value")
        }
    }
}

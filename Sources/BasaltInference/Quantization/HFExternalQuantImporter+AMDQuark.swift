import BasaltCore
import Foundation
import MLX

extension HFExternalQuantImporter {
    package static func dequantizeAMDQuarkWeight(
        weight: MLXArray,
        scale: MLXArray,
        zeroPoint: MLXArray? = nil,
        spec: AMDQuarkTensorSpec,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        let values = try decodeQuarkRawWeight(weight, spec: spec)
        let layout = try spec.validateGeometry(
            logicalShape: values.shape,
            scaleShape: scale.shape,
            zeroPointShape: zeroPoint?.shape,
            path: "quark:\(spec.dtype.rawValue)"
        )
        let scaleF32 = decodeQuarkScale(scale, spec: spec)
        let zpF32 = zeroPoint?.asType(.float32)
        return applyQuarkScale(values, scale: scaleF32, zeroPoint: zpF32, layout: layout, spec: spec).asType(dtype)
    }

    private static func decodeQuarkRawWeight(
        _ weight: MLXArray,
        spec: AMDQuarkTensorSpec
    ) throws(BasaltError) -> MLXArray {
        let path = "quark:\(spec.dtype.rawValue)"
        guard weight.ndim >= 1 else {
            throw .modelConfigurationInvalid(path: path, reason: "weight must have at least 1 dimension")
        }
        switch spec.dtype {
        case .fp8E4M3, .fp8E5M2, .mxfp4, .mxfp6E3M2, .mxfp6E2M3:
            return try decodeQuarkFloatWeight(weight, dtype: spec.dtype, path: path)
        case .int4, .uint4, .int8, .uint8:
            return try decodeQuarkIntegerWeight(weight, dtype: spec.dtype, path: path)
        }
    }

    private static func decodeQuarkFloatWeight(
        _ weight: MLXArray,
        dtype: AMDQuarkDType,
        path: String
    ) throws(BasaltError) -> MLXArray {
        switch dtype {
        case .fp8E4M3, .fp8E5M2:
            guard weight.dtype == .uint8 || weight.dtype.isFloatingPoint else {
                throw .modelConfigurationInvalid(path: path, reason: "unsupported \(dtype.rawValue) dtype \(weight.dtype)")
            }
            if weight.dtype.isFloatingPoint { return weight.asType(.float32) }
            return dtype == .fp8E4M3
                ? MLX.fromFP8(weight, dtype: .float32)
                : lookupLUT(AMDQuarkMicro.e5m2LUT, indices: weight, shape: weight.shape)
        case .mxfp4:
            guard weight.dtype == .uint8, weight.ndim >= 2 else {
                throw .modelConfigurationInvalid(path: path, reason: "mxfp4 weight must be >=2D uint8, got \(weight.dtype) \(weight.shape)")
            }
            let (codes, shape) = unpackPackedUInt8Nibbles(weight)
            return lookupLUT(AMDQuarkMicro.fp4E2M1LUT, indices: codes, shape: shape)
        default:
            let lut = dtype == .mxfp6E3M2 ? AMDQuarkMicro.fp6E3M2LUT : AMDQuarkMicro.fp6E2M3LUT
            let (codes, shape) = try unpackQuarkMXFP6(weight, path: path)
            return lookupLUT(lut, indices: codes, shape: shape)
        }
    }

    private static func decodeQuarkIntegerWeight(
        _ weight: MLXArray,
        dtype: AMDQuarkDType,
        path: String
    ) throws(BasaltError) -> MLXArray {
        switch dtype {
        case .int4, .uint4:
            return try decodeQuarkInt4(weight, signed: dtype == .int4, path: path)
        case .int8:
            if weight.dtype == .uint8 { return weight.view(dtype: .int8).asType(.float32) }
            if weight.dtype == .int8 || weight.dtype.isFloatingPoint { return weight.asType(.float32) }
            throw .modelConfigurationInvalid(path: path, reason: "unsupported int8 dtype \(weight.dtype)")
        default:
            if weight.dtype == .uint8 || weight.dtype.isFloatingPoint { return weight.asType(.float32) }
            throw .modelConfigurationInvalid(path: path, reason: "unsupported uint8 dtype \(weight.dtype)")
        }
    }
}

extension HFExternalQuantImporter {

    private static func decodeQuarkInt4(
        _ weight: MLXArray,
        signed: Bool,
        path: String
    ) throws(BasaltError) -> MLXArray {
        let codes: MLXArray
        let shape: [Int]
        if weight.dtype == .uint8 {
            guard weight.ndim >= 2 else {
                throw .modelConfigurationInvalid(path: path, reason: "packed uint8 int4 weight must be >=2D, got \(weight.shape)")
            }
            (codes, shape) = unpackPackedUInt8Nibbles(weight)
        } else if weight.dtype == .uint32 || weight.dtype == .int32 {
            guard weight.ndim >= 2 else {
                throw .modelConfigurationInvalid(path: path, reason: "packed uint32 int4 weight must be >=2D, got \(weight.shape)")
            }
            (codes, shape) = unpackPackedUInt32Nibbles(weight)
        } else if weight.dtype == .int8 {
            codes = weight
            shape = weight.shape
        } else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported int4 storage dtype \(weight.dtype)")
        }
        let values = codes.reshaped(shape).asType(.float32)
        guard signed && weight.dtype != .int8 else { return values }
        return MLX.where(values .>= Float(8), values - Float(16), values)
    }

    private static func unpackPackedUInt8Nibbles(_ packed: MLXArray) -> (MLXArray, [Int]) {
        let u32 = packed.asType(.uint32)
        let low = u32 & UInt32(0x0F)
        let high = (u32 >> UInt32(4)) & UInt32(0x0F)
        let outShape = Array(packed.shape.dropLast()) + [packed.dim(-1) * 2]
        return (stacked([low, high], axis: -1).reshaped(outShape), outShape)
    }

    private static func unpackPackedUInt32Nibbles(_ packed: MLXArray) -> (MLXArray, [Int]) {
        let words = packed.dtype == .int32 ? packed.view(dtype: .uint32) : packed
        let shifts = MLXArray([0, 4, 8, 12, 16, 20, 24, 28] as [UInt32], [1, 8])
        let nibbles = (words.expandedDimensions(axis: -1) >> shifts) & UInt32(0x0F)
        let outShape = Array(words.shape.dropLast()) + [words.dim(-1) * 8]
        return (nibbles.reshaped(outShape), outShape)
    }

    private static func unpackQuarkMXFP6(
        _ weight: MLXArray,
        path: String
    ) throws(BasaltError) -> (MLXArray, [Int]) {
        guard weight.dtype == .uint8, weight.ndim >= 2, weight.dim(-1) > 0, weight.dim(-1).isMultiple(of: 3) else {
            throw .modelConfigurationInvalid(path: path, reason: "mxfp6 weight must be >=2D uint8 with last dim divisible by 3, got \(weight.dtype) \(weight.shape)")
        }
        let lead = Array(weight.shape.dropLast())
        let triplets = weight.dim(-1) / 3
        let bytes = weight.reshaped(lead + [triplets, 3]).asType(.uint32)
        let b0 = bytes[.ellipsis, 0]
        let b1 = bytes[.ellipsis, 1]
        let b2 = bytes[.ellipsis, 2]
        let c0 = b0 & UInt32(0x3F)
        let c1 = ((b0 >> UInt32(6)) | (b1 << UInt32(2))) & UInt32(0x3F)
        let c2 = ((b1 >> UInt32(4)) | (b2 << UInt32(4))) & UInt32(0x3F)
        let c3 = (b2 >> UInt32(2)) & UInt32(0x3F)
        let outShape = lead + [triplets * 4]
        return (stacked([c0, c1, c2, c3], axis: -1).reshaped(outShape), outShape)
    }

    private static func decodeQuarkScale(_ scale: MLXArray, spec: AMDQuarkTensorSpec) -> MLXArray {
        if spec.isE8M0Scale || scale.dtype == .uint8 {
            return lookupLUT(AMDQuarkMicro.e8m0LUT, indices: scale, shape: scale.shape)
        }
        return scale.asType(.float32)
    }

    private static func lookupLUT(_ table: [Float], indices: MLXArray, shape: [Int]) -> MLXArray {
        MLXArray(table).take(indices.asType(.int32).flattened(), axis: 0).reshaped(shape)
    }

    private static func applyQuarkScale(
        _ values: MLXArray,
        scale: MLXArray,
        zeroPoint: MLXArray?,
        layout: AMDQuarkResolvedLayout,
        spec: AMDQuarkTensorSpec
    ) -> MLXArray {
        switch spec.qscheme {
        case .perTensor:
            let s = scale.reshaped([])
            if let zeroPoint { return (values - zeroPoint.reshaped([])) * s }
            return values * s
        case .perChannel:
            var target = Array(repeating: 1, count: values.ndim)
            target[spec.chAxis] = values.dim(spec.chAxis)
            let s = scale.reshaped(target)
            if let zeroPoint {
                let z = zeroPoint.size == 1 ? zeroPoint.reshaped([]) : zeroPoint.reshaped(target)
                return (values - z) * s
            }
            return values * s
        case .perGroup:
            let lead = Array(values.shape.dropLast())
            let vGrouped = values.reshaped(lead + [layout.numGroups, layout.groupSize])
            let sGrouped = scale.reshaped(lead + [layout.numGroups, 1])
            let scaled: MLXArray
            if let zeroPoint {
                let z = zeroPoint.size == 1 ? zeroPoint.reshaped([]) : zeroPoint.reshaped(lead + [layout.numGroups, 1])
                scaled = (vGrouped - z) * sGrouped
            } else {
                scaled = vGrouped * sGrouped
            }
            return scaled.reshaped(values.shape)
        }
    }
}

extension HFExternalQuantImporter {
    private struct QuarkExportContext {
        var companions: ShardCompanions
        var writer: ShardWriter
        var summary: WeightConverter.Summary
        let dtype: DType
    }

    private static let quarkCompanionSuffixes = [
        ".weight_scale_inv", ".weight_scale", ".weight_zero_point",
        ".input_scale", ".input_zero_point", ".output_scale", ".output_zero_point",
        ".activation_scale",
    ]

    package static func exportAMDQuarkCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let config = try AMDQuarkParser.parse(configData: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing AMD Quark quantization_config")
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var ctx = QuarkExportContext(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: summary,
            dtype: dtype
        )
        for name in shardNames {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            try exportAMDQuarkShard(arrays: arrays, shard: shard, config: config, ctx: &ctx)
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(config.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private static func exportAMDQuarkShard(
        arrays: [String: MLXArray],
        shard: URL,
        config: AMDQuarkConfig,
        ctx: inout QuarkExportContext
    ) throws {
        for key in arrays.keys.sorted() where !quarkCompanionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let outTensor = try resolveQuarkOutputTensor(
                key: key, tensor: tensor, arrays: arrays, shard: shard, config: config, ctx: &ctx
            )
            eval(outTensor)
            ctx.summary.outputTensors += 1
            ctx.summary.bytesAfter += outTensor.nbytes
            try ctx.writer.add([key: outTensor])
        }
    }

    private static func resolveQuarkOutputTensor(
        key: String,
        tensor: MLXArray,
        arrays: [String: MLXArray],
        shard: URL,
        config: AMDQuarkConfig,
        ctx: inout QuarkExportContext
    ) throws -> MLXArray {
        guard key.hasSuffix(".weight") else {
            ctx.summary.tensors += 1
            return tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor
        }
        let stem = String(key.dropLast(".weight".count))
        guard let spec = config.spec(for: stem) else {
            ctx.summary.tensors += 1
            return tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor
        }
        let scale = try (ctx.companions.tensor(stem + ".weight_scale", in: arrays, shard: shard)
            ?? ctx.companions.tensor(stem + ".weight_scale_inv", in: arrays, shard: shard))
        guard let scale else {
            if tensor.dtype.isFloatingPoint {
                ctx.summary.tensors += 1
                return tensor.asType(ctx.dtype)
            }
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing weight_scale for Quark tensor \(key)")
        }
        let zp = try ctx.companions.tensor(stem + ".weight_zero_point", in: arrays, shard: shard)
        ctx.summary.tensors += zp == nil ? 2 : 3
        return try dequantizeAMDQuarkWeight(weight: tensor, scale: scale, zeroPoint: zp, spec: spec, dtype: ctx.dtype)
    }
}

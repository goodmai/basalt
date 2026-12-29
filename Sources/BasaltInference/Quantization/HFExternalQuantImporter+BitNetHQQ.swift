import BasaltCore
import Foundation
import MLX

extension HFExternalQuantImporter {
    private static let bitNetCompanionSuffixes = [".weight_scale", ".input_scale", ".activation_scale"]
    private static let hqqCompanionSuffixes = [".scale", ".zero", ".shape", ".meta_shape"]

    private struct ExportContext {
        var companions: ShardCompanions
        var writer: ShardWriter
        var summary: WeightConverter.Summary
        let dtype: DType
    }

    package static func dequantizeBitNetB158(
        _ weight: MLXArray,
        weightScale: MLXArray,
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard weight.ndim == 2, weight.dtype == .uint8 else {
            throw .modelConfigurationInvalid(
                path: "hf:bitnet",
                reason: "BitNet packed weight must be 2D uint8, got shape \(weight.shape) dtype \(weight.dtype)"
            )
        }
        let scaleArray = weightScale.asType(.float32)
        eval(weight, scaleArray)
        let floats = try BitNetPackingCore.dequantize(
            packed: weight.asArray(UInt8.self),
            packedRows: weight.dim(0),
            cols: weight.dim(1),
            weightScale: scaleArray.asArray(Float.self)
        )
        return MLXArray(floats, [weight.dim(0) * BitNetPackingCore.valuesPerByte, weight.dim(1)]).asType(dtype)
    }

    package static func dequantizeHQQWeight(
        wq: MLXArray,
        scale: MLXArray,
        zero: MLXArray,
        config: HFHQQConfig,
        originalShape: [Int],
        dtype: DType = .bfloat16
    ) throws(BasaltError) -> MLXArray {
        guard originalShape.count == 2, originalShape[0] > 0, originalShape[1] > 0 else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "HQQ originalShape must be positive 2D, got \(originalShape)")
        }
        let (rows, cols) = (originalShape[0], originalShape[1])
        let (count, overflow) = rows.multipliedReportingOverflow(by: cols)
        guard !overflow else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "HQQ shape \(originalShape) overflows Int")
        }
        let scaleF32 = contiguous(scale.asType(.float32))
        let zeroF32 = contiguous(zero.asType(.float32))
        let codes: [UInt8]
        if config.bits == 3 {
            let words = contiguous(wq.dtype == .uint32 ? wq : (wq.dtype == .int32 ? wq.view(dtype: .uint32) : wq.asType(.uint32)))
            eval(words, scaleF32, zeroF32)
            codes = try HQQBitPackCore.unpack3BitUInt32(packed: words.asArray(UInt32.self), count: count)
        } else {
            guard wq.dtype == .uint8 else {
                throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "HQQ \(config.bits)-bit W_q must be uint8, got \(wq.dtype)")
            }
            let contigWQ = contiguous(wq)
            eval(contigWQ, scaleF32, zeroF32)
            codes = try HQQBitPackCore.unpackUInt8(packed: contigWQ.asArray(UInt8.self), bits: config.bits, count: count)
        }
        let floats = try HQQBitPackCore.dequantize(
            codes: codes,
            scale: scaleF32.asArray(Float.self),
            zero: zeroF32.asArray(Float.self),
            config: config,
            rows: rows,
            cols: cols
        )
        return MLXArray(floats, [rows, cols]).asType(dtype)
    }

    package static func exportBitNetCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let config = try HFBitNetConfig.parse(configData: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing BitNet quantization_config")
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var ctx = ExportContext(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: summary,
            dtype: dtype
        )
        for name in shardNames {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            try exportBitNetShard(arrays: arrays, shard: shard, config: config, ctx: &ctx)
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(config.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private static func exportBitNetShard(
        arrays: [String: MLXArray],
        shard: URL,
        config: HFBitNetConfig,
        ctx: inout ExportContext
    ) throws {
        for key in arrays.keys.sorted() where !bitNetCompanionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let stem = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
            let outTensor: MLXArray
            if key.hasSuffix(".weight"), tensor.dtype == .uint8, !config.isIgnored(stem) {
                guard let scale = try ctx.companions.tensor(stem + ".weight_scale", in: arrays, shard: shard) else {
                    throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing .weight_scale companion for BitNet tensor \(key)")
                }
                outTensor = try dequantizeBitNetB158(tensor, weightScale: scale, dtype: ctx.dtype)
                ctx.summary.tensors += 2
            } else {
                outTensor = tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor
                ctx.summary.tensors += 1
            }
            eval(outTensor)
            ctx.summary.outputTensors += 1
            ctx.summary.bytesAfter += outTensor.nbytes
            try ctx.writer.add([key: outTensor])
        }
    }
}

extension HFExternalQuantImporter {
    package static func exportHQQCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let config = try HFHQQConfig.parse(configData: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing HQQ quantization_config")
        }
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = UniversalSourceReader.shardNames(in: source)
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        var ctx = ExportContext(
            companions: ShardCompanions(shards: shardNames.map { source.appending(component: $0) }),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"]),
            summary: summary,
            dtype: dtype
        )
        for name in shardNames {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            try exportHQQShard(arrays: arrays, shard: shard, config: config, ctx: &ctx)
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(config.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private static func exportHQQShard(
        arrays: [String: MLXArray],
        shard: URL,
        config: HFHQQConfig,
        ctx: inout ExportContext
    ) throws {
        for key in arrays.keys.sorted() where !hqqCompanionSuffixes.contains(where: { key.hasSuffix($0) }) {
            guard let tensor = arrays[key] else { continue }
            let outKey: String
            let outTensor: MLXArray
            if key.hasSuffix(".W_q") {
                let stem = String(key.dropLast(".W_q".count))
                guard let scale = try ctx.companions.tensor(stem + ".scale", in: arrays, shard: shard),
                      let zero = try ctx.companions.tensor(stem + ".zero", in: arrays, shard: shard) else {
                    throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing HQQ scale/zero for \(key)")
                }
                let shapeTensor = try (ctx.companions.tensor(stem + ".shape", in: arrays, shard: shard)
                    ?? ctx.companions.tensor(stem + ".meta_shape", in: arrays, shard: shard))
                let origShape = try resolveHQQShape(wq: tensor, shapeTensor: shapeTensor, config: config)
                outKey = stem + ".weight"
                outTensor = try dequantizeHQQWeight(wq: tensor, scale: scale, zero: zero, config: config, originalShape: origShape, dtype: ctx.dtype)
                ctx.summary.tensors += 3 + (shapeTensor == nil ? 0 : 1)
            } else {
                outKey = key
                outTensor = tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor
                ctx.summary.tensors += 1
            }
            eval(outTensor)
            ctx.summary.outputTensors += 1
            ctx.summary.bytesAfter += outTensor.nbytes
            try ctx.writer.add([outKey: outTensor])
        }
    }

    private static func resolveHQQShape(wq: MLXArray, shapeTensor: MLXArray?, config: HFHQQConfig) throws(BasaltError) -> [Int] {
        if let shapeTensor {
            let ints = shapeTensor.asType(.int32)
            eval(ints)
            let dims = ints.asArray(Int32.self).map(Int.init)
            guard dims.count == 2, dims[0] > 0, dims[1] > 0 else {
                throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "invalid HQQ shape tensor \(dims)")
            }
            return dims
        }
        guard wq.ndim == 2 else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "HQQ W_q requires .shape metadata when not 2D, got \(wq.shape)")
        }
        let per = try HQQBitPackCore.valuesPerContainer(bits: config.bits)
        return [wq.dim(0) * per, wq.dim(1)]
    }
}

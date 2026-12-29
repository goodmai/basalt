import BasaltCore
import Foundation
import MLX

extension UniversalSourceReader {
    package static func exportMXFP6CanonicalDense(
        format: String,
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let mxfp6Format: MXFP6Format = format.contains("e2m3") ? .e2m3 : .e3m2
        try prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let names = shardNames(in: source)
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var ctx = MXFP6ExportContext(
            companions: ShardCompanions(shards: names.map { source.appending(component: $0) }),
            summary: WeightConverter.Summary(),
            format: mxfp6Format,
            dtype: dtype
        )
        ctx.summary.bytesBefore = Int(directoryWeightBytes(source))
        for name in names {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            for key in arrays.keys.sorted() where !key.hasSuffix(".scales") {
                guard let tensor = arrays[key] else { continue }
                let outTensor = try decodeMXFP6ShardTensor(key: key, tensor: tensor, arrays: arrays, shard: shard, ctx: &ctx)
                eval(outTensor)
                ctx.summary.outputTensors += 1
                ctx.summary.bytesAfter += outTensor.nbytes
                try writer.add([key: outTensor])
            }
        }
        ctx.summary.shards = try writer.finish()
        onStep?("canonical \(format) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private struct MXFP6ExportContext {
        var companions: ShardCompanions
        var summary: WeightConverter.Summary
        let format: MXFP6Format
        let dtype: DType
    }

    private static func decodeMXFP6ShardTensor(
        key: String,
        tensor: MLXArray,
        arrays: [String: MLXArray],
        shard: URL,
        ctx: inout MXFP6ExportContext
    ) throws -> MLXArray {
        guard key.hasSuffix(".weight"), tensor.dtype == .uint8 else {
            ctx.summary.tensors += 1
            return tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor
        }
        let stem = String(key.dropLast(".weight".count))
        guard let scales = try ctx.companions.tensor(stem + ".scales", in: arrays, shard: shard),
              scales.dtype == .uint8 else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing uint8 .scales for MXFP6 tensor \(key)")
        }
        guard (2 ... 3).contains(tensor.ndim),
              scales.ndim == tensor.ndim,
              Array(scales.shape.dropLast()) == Array(tensor.shape.dropLast()),
              tensor.dim(-1) > 0,
              tensor.dim(-1).isMultiple(of: 3) else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "invalid MXFP6 packed shape \(tensor.shape) for \(key)")
        }
        let leading = Array(tensor.shape.dropLast())
        let (rows, rowOverflow) = tensor.ndim == 3
            ? tensor.dim(0).multipliedReportingOverflow(by: tensor.dim(1))
            : (partialValue: tensor.dim(0), overflow: false)
        let packedCols = tensor.dim(-1)
        let (cols, colOverflow) = (packedCols / 3).multipliedReportingOverflow(by: 4)
        guard !rowOverflow, !colOverflow, leading.allSatisfy({ $0 > 0 }) else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "MXFP6 packed shape \(tensor.shape) overflows dimensions for \(key)")
        }
        let flatPacked = tensor.ndim == 3 ? tensor.reshaped([rows, packedCols]) : tensor
        let flatScales = scales.ndim == 3 ? scales.reshaped([rows, scales.dim(-1)]) : scales
        let buffers = MXFP6Buffers(packed: flatPacked, scales: flatScales, rows: rows, cols: cols, format: ctx.format)
        do throws(MXFP6Error) {
            try MXFP6MetalKernels.validateBuffers(buffers)
        } catch {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: error.localizedDescription)
        }
        ctx.summary.tensors += 2
        let decoded = MXFP6MetalKernels.dequantize(buffers, outputDType: ctx.dtype)
        return tensor.ndim == 3 ? decoded.reshaped(leading + [cols]) : decoded
    }
}

extension UniversalSourceReader {
    package static func exportExplicitFP8CanonicalDense(
        format: String,
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let fmt = format.contains("e5m2") ? "e5m2" : "e4m3"
        let (blockSize, ignored) = try readExplicitFP8Options(at: source)
        try prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let names = shardNames(in: source)
        var companions = ShardCompanions(shards: names.map { source.appending(component: $0) })
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(directoryWeightBytes(source))
        let skippedSuffixes = [".weight_scale_inv", ".weight_scale", ".input_scale", ".activation_scale"]
        for name in names {
            let shard = source.appending(component: name)
            let arrays = try loadArrays(url: shard)
            for key in arrays.keys.sorted() where !skippedSuffixes.contains(where: { key.hasSuffix($0) }) {
                guard let tensor = arrays[key] else { continue }
                let stem = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
                let outTensor: MLXArray
                if key.hasSuffix(".weight"), tensor.dtype == .uint8, !HFExternalQuantMatch.matchesAny(ignored, stem: stem) {
                    guard let scale = try (companions.tensor(stem + ".weight_scale_inv", in: arrays, shard: shard)
                        ?? companions.tensor(stem + ".weight_scale", in: arrays, shard: shard)) else {
                        throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing weight_scale for FP8 tensor \(key)")
                    }
                    outTensor = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
                        tensor, scaleInv: scale, blockSize: blockSize, fmt: fmt, dtype: dtype
                    )
                    summary.tensors += 2
                } else {
                    outTensor = tensor.dtype.isFloatingPoint ? tensor.asType(dtype) : tensor
                    summary.tensors += 1
                }
                eval(outTensor)
                summary.outputTensors += 1
                summary.bytesAfter += outTensor.nbytes
                try writer.add([key: outTensor])
            }
        }
        summary.shards = try writer.finish()
        onStep?("canonical \(format) decode wrote \(summary.outputTensors) tensor(s) in \(summary.shards) shard(s)")
        return summary
    }

    static func readExplicitFP8Options(at source: URL) throws(BasaltError) -> (HFWeightBlockSize?, [String]) {
        let cfgURL = source.appending(component: "config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let quant = (json["quantization_config"] as? [String: Any]) ?? (json["quantization"] as? [String: Any]) else {
            return (nil, [])
        }
        let block = try HFExternalQuantParser.parseStrictBlockSize(quant["weight_block_size"], path: cfgURL.path)
        let ignored = (quant["modules_to_not_convert"] as? [String])
            ?? (quant["ignored_layers"] as? [String])
            ?? []
        return (block, ignored)
    }
}

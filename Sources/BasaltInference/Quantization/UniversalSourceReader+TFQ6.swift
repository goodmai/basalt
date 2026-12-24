import BasaltCore
import Foundation
import MLX

extension UniversalSourceReader {
    static func detectTFQ6Directory(at directory: URL, bytes: Int64) -> DetectedSourceCheckpoint? {
        guard TFQ6NativeLoader.isTFQ6Directory(directory) else { return nil }
        let cfg = ModelCache.config(at: directory)
        let quant = cfg?["quantization"] as? [String: Any]
        let rx2 = (quant?["rate_x2"] as? NSNumber)?.intValue ?? 6
        let bpw = Double(rx2) * 0.5 + 0.001
        return DetectedSourceCheckpoint(
            format: String(format: "tfq:%.1f", Double(rx2) * 0.5),
            effectiveBPW: bpw,
            totalBytes: bytes,
            requiresCanonicalDecode: true
        )
    }

    static func exportTFQ6Shards(
        from source: URL,
        to output: URL,
        dtype: DType,
        onStep: (@Sendable (String) -> Void)?
    ) throws -> WeightConverter.Summary {
        try QTIPNativeLoader.validateOutput(source: source, output: output)
        let tfqShards = TFQ6NativeLoader.shardURLs(in: source)
        let residuals = shardNames(in: source)
        guard !tfqShards.isEmpty || !residuals.isEmpty else {
            throw BasaltError.modelNotFound(identifier: source.path)
        }
        let residualQuant = (ModelCache.config(at: source)?["quantization"] as? [String: Any])?["residual_quantization"] as? [String: Any]
        try prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(directoryWeightBytes(source))
        for url in tfqShards {
            try Task.checkCancellation()
            try exportOneTFQ6Shard(url: url, dtype: dtype, writer: &writer, summary: &summary)
            Memory.clearCache()
        }
        var companions = ShardCompanions(shards: residuals.map { source.appending(component: $0) })
        for residual in residuals {
            try Task.checkCancellation()
            try exportTFQ6ResidualShard(
                url: source.appending(component: residual), dtype: dtype,
                residualQuant: residualQuant, companions: &companions,
                writer: &writer, summary: &summary
            )
            companions.clearCache()
            Memory.clearCache()
        }
        summary.shards = try writer.finish()
        onStep?("canonical TFQ6 decode wrote \(summary.outputTensors) tensor(s) in \(summary.shards) shard(s)")
        return summary
    }

    private static func exportOneTFQ6Shard(
        url: URL, dtype: DType, writer: inout ShardWriter, summary: inout WeightConverter.Summary
    ) throws {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        let parsed = try TFQ6ParsedShard.parse(data: data, verifyChecksums: true)
        for idx in 0 ..< parsed.metas.count {
            let meta = parsed.metas[idx]
            let lin = TFQ6NativeLoader.buildLinear(from: parsed, metaIndex: idx)
            let decoded = TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: dtype)
            eval(decoded)
            summary.tensors += 1; summary.outputTensors += 1; summary.bytesAfter += decoded.nbytes
            let outKey = meta.name.hasSuffix(".weight") ? meta.name : "\(meta.name).weight"
            try writer.add([outKey: decoded])
        }
    }

    private static func exportTFQ6ResidualShard(
        url: URL, dtype: DType, residualQuant: [String: Any]?,
        companions: inout ShardCompanions, writer: inout ShardWriter, summary: inout WeightConverter.Summary
    ) throws {
        let arrays = try loadArrays(url: url)
        let overrides = residualQuant?["overrides"] as? [String: [String: Any]]
        let defBits = (residualQuant?["bits"] as? NSNumber)?.intValue ?? 4
        let defGroup = (residualQuant?["group_size"] as? NSNumber)?.intValue ?? 64
        for key in arrays.keys.sorted() where !UniversalModelConverter.isTFQ6CompanionKey(key) {
            guard let arr = arrays[key] else { continue }
            let outArr: MLXArray
            if key.hasSuffix(".weight"), arr.dtype == .uint32 {
                let base = String(key.dropLast(".weight".count))
                guard let scales = try companions.tensor("\(base).scales", in: arrays, shard: url) else {
                    throw BasaltError.invalidRequestStructure(details: "missing scales for quantized residual \(key)")
                }
                let biases = try companions.tensor("\(base).biases", in: arrays, shard: url)
                let ovr = overrides?[base]
                let bits = (ovr?["bits"] as? NSNumber)?.intValue ?? defBits
                let group = (ovr?["group_size"] as? NSNumber)?.intValue ?? defGroup
                let mode: QuantizationMode = biases == nil ? .mxfp4 : .affine
                outArr = dequantized(arr, scales: scales, biases: biases, groupSize: group, bits: bits, mode: mode).asType(dtype)
            } else {
                outArr = arr.dtype.isFloatingPoint ? arr.asType(dtype) : arr
            }
            eval(outArr)
            summary.tensors += 1; summary.outputTensors += 1; summary.bytesAfter += outArr.nbytes
            try writer.add([key: outArr])
        }
    }
}

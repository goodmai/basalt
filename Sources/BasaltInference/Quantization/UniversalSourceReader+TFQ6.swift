import BasaltCore
import Foundation
import MLX

struct TFQ6ExportContext {
    let dtype: DType
    let moeManifest: [String: [String: TFQ6MoEManifestEntry]]
    let tensorNameMap: [String: String]
    let residualQuant: [String: Any]?
    var seenKeys = Set<String>()
    var consumedMoEEntries = Set<String>()
    var consumedAliases = Set<String>()
    var writer: ShardWriter
    var summary = WeightConverter.Summary()
}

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
        let qMeta = ModelCache.config(at: source)?["quantization"] as? [String: Any]
        let decoded = try TFQ6QuantMetadata.decode(from: qMeta, path: source.path)
        try prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        var ctx = TFQ6ExportContext(
            dtype: dtype,
            moeManifest: decoded.moeManifest,
            tensorNameMap: decoded.tensorNameMap,
            residualQuant: qMeta?["residual_quantization"] as? [String: Any],
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        )
        ctx.summary.bytesBefore = Int(directoryWeightBytes(source))
        for url in tfqShards {
            try Task.checkCancellation()
            try exportOneTFQ6Shard(url: url, ctx: &ctx)
            Memory.clearCache()
        }
        var companions = ShardCompanions(shards: residuals.map { source.appending(component: $0) })
        for residual in residuals {
            try Task.checkCancellation()
            try exportTFQ6ResidualShard(url: source.appending(component: residual), companions: &companions, ctx: &ctx)
            companions.clearCache()
            Memory.clearCache()
        }
        try verifyExportManifestCoverage(ctx: ctx)
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical TFQ6 decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }

    private static func exportOneTFQ6Shard(url: URL, ctx: inout TFQ6ExportContext) throws {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        let parsed = try TFQ6ParsedShard.parse(data: data, verifyChecksums: true)
        let shardName = url.lastPathComponent
        if shardName.hasPrefix("moe_L") || ctx.moeManifest[shardName] != nil {
            try exportTFQ6MoEShard(parsed: parsed, shardName: shardName, ctx: &ctx)
            return
        }
        for idx in 0 ..< parsed.metas.count {
            let meta = parsed.metas[idx]
            let lin = try TFQ6NativeLoader.buildLinear(from: parsed, metaIndex: idx)
            let decoded = TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: ctx.dtype)
            eval(decoded)
            let fullName: String
            if let mapped = ctx.tensorNameMap[meta.name] {
                guard ctx.consumedAliases.insert(meta.name).inserted else {
                    throw BasaltError.invalidRequestStructure(details: "TFQ6 duplicate alias consumed: \(meta.name)")
                }
                fullName = mapped
            } else {
                fullName = meta.name
            }
            let outKey = fullName.hasSuffix(".weight") ? fullName : "\(fullName).weight"
            try recordUniqueTFQ6OutputKey(outKey, seenKeys: &ctx.seenKeys)
            ctx.summary.tensors += 1; ctx.summary.outputTensors += 1; ctx.summary.bytesAfter += decoded.nbytes
            try ctx.writer.add([outKey: decoded])
        }
    }

    private static func exportTFQ6MoEShard(parsed: TFQ6ParsedShard, shardName: String, ctx: inout TFQ6ExportContext) throws {
        let layerNum = TFQ6NativeLoader.parseMoELayerIndex(shardName)
        var buckets = [String: [Int: MLXArray]]()
        for idx in 0 ..< parsed.metas.count {
            let meta = parsed.metas[idx]
            let lin = try TFQ6NativeLoader.buildLinear(from: parsed, metaIndex: idx)
            let decoded = TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: ctx.dtype)
            eval(decoded)
            if let (rawProj, expertIdx) = parseRawMoETensor(meta.name) {
                guard expertIdx >= 0, buckets[rawProj]?[expertIdx] == nil else {
                    throw BasaltError.invalidRequestStructure(details: "TFQ6 MoE duplicate/invalid expert \(meta.name) in \(shardName)")
                }
                buckets[rawProj, default: [:]][expertIdx] = decoded
            } else if meta.name.hasPrefix("shared."), let layerNum {
                let proj = String(meta.name.dropFirst("shared.".count))
                let outKey = "model.layers.\(layerNum).mlp.shared_expert.\(proj).weight"
                try recordUniqueTFQ6OutputKey(outKey, seenKeys: &ctx.seenKeys)
                ctx.summary.tensors += 1; ctx.summary.outputTensors += 1; ctx.summary.bytesAfter += decoded.nbytes
                try ctx.writer.add([outKey: decoded])
            } else {
                throw BasaltError.invalidRequestStructure(details: "TFQ6 MoE unrecognized tensor \(meta.name) in \(shardName)")
            }
        }
        try writeStackedMoEBuckets(buckets, shardName: shardName, layerNum: layerNum, ctx: &ctx)
    }
}

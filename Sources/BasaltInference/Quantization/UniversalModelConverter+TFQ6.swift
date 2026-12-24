import BasaltCore
import Foundation
import MLX
import MLXNN

extension UniversalModelConverter {
    static func convertTFQ6Directory(
        request: ModelConversionRequest,
        rateX2: Int,
        sourceURL: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        try QTIPNativeLoader.validateOutput(source: sourceURL, output: outputURL)
        _ = try TFQ6RateSpec.spec(forRateX2: rateX2)
        let shardList = UniversalSourceReader.shardNames(in: sourceURL)
        guard !shardList.isEmpty else {
            throw BasaltError.modelNotFound(identifier: sourceURL.path)
        }
        try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
        try UniversalSourceReader.copyNonWeightSidecars(from: sourceURL, to: outputURL)
        let equilibrate = (request.recipe ?? "rtn").lowercased() == QuantizationRecipe.sinq.rawValue
        let srcCfg = ModelCache.config(at: sourceURL)
        let srcQuant = (srcCfg?["quantization"] as? [String: Any]) ?? (srcCfg?["quantization_config"] as? [String: Any])
        var companions = ShardCompanions(shards: shardList.map { sourceURL.appending(component: $0) })
        var denseInputs = [TFQ6ShardTensorInput]()
        var moeInputsByLayer = [Int: [TFQ6ShardTensorInput]]()
        var residualWriter = ShardWriter(directory: outputURL, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var totalBytes: Int64 = 0
        var tfqShardCount = 0
        var snrSum: Double = 0
        var snrCount = 0
        let shouldShrinkPLE = rateX2 <= 5
        let pleBits = shouldShrinkPLE ? 2 : 4
        var residualHasQuant = false
        var residualOverrides = [String: [String: Any]]()
        for (sIdx, name) in shardList.enumerated() {
            try Task.checkCancellation()
            onProgress(.init(
                phase: "quantizing",
                completed: sIdx + 1,
                total: max(1, shardList.count),
                message: String(format: "TFQ6 (%.1f bpw) encoding shard %d/%d", Double(rateX2) * 0.5, sIdx + 1, shardList.count)
            ))
            let shardURL = sourceURL.appending(component: name)
            let arrays = try loadArrays(url: shardURL)
            for key in arrays.keys.sorted() where !isTFQ6CompanionKey(key) {
                try Task.checkCancellation()
                guard let raw = arrays[key] else { continue }
                let base = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
                let (dense, isQuantizedSource) = try dequantizeForTFQ6(
                    key: key, base: base, tensor: raw, arrays: arrays,
                    shardURL: shardURL, srcQuant: srcQuant, companions: &companions
                )
                if isTFQ6ResidualEmbedding(base: base, tensor: dense, key: key) {
                    let shrink = shouldShrinkPLE && base.contains("ngram_embedding")
                    let (out, bitsUsed, groupUsed) = writeResidualEmbedding(
                        base: base, key: key, weight: dense,
                        shrinkPLE: shrink, pleBits: pleBits
                    )
                    if out.count > 1 {
                        residualHasQuant = true
                        if bitsUsed != 4 || groupUsed != 64 {
                            residualOverrides[base] = ["bits": bitsUsed, "group_size": groupUsed]
                        }
                    }
                    totalBytes += Int64(out.values.reduce(0) { $0 + $1.nbytes })
                    try residualWriter.add(out)
                    continue
                }
                if key.hasSuffix(".weight"), isTFQ6EligibleLinear(base: base, tensor: dense) {
                    if dense.ndim == 3, let layerNum = parseTFQ6LayerIndex(base) {
                        let proj = tfq6MoEProjectionShortName(base)
                        for e in 0 ..< dense.dim(0) {
                            let enc = try TFQ6EncoderMetal.encodeToHostInput(
                                name: String(format: "e%03d.%@", e, proj),
                                weight: dense[e], rateX2: rateX2, equilibrate: equilibrate, polishSteps: 1
                            )
                            moeInputsByLayer[layerNum, default: []].append(enc)
                            snrSum += Double(enc.snrDB)
                            snrCount += 1
                        }
                    } else if dense.ndim == 2 {
                        let enc = try TFQ6EncoderMetal.encodeToHostInput(
                            name: base, weight: dense, rateX2: rateX2, equilibrate: equilibrate, polishSteps: 1
                        )
                        denseInputs.append(enc)
                        snrSum += Double(enc.snrDB)
                        snrCount += 1
                        if denseInputs.count >= 64 {
                            let bytes = try flushTFQ6DenseShard(denseInputs, index: tfqShardCount, into: outputURL)
                            totalBytes += bytes
                            tfqShardCount += 1
                            denseInputs.removeAll(keepingCapacity: true)
                        }
                    } else {
                        try residualWriter.add([key: dense.asType(.bfloat16)])
                        totalBytes += Int64(dense.nbytes)
                    }
                } else {
                    let outVal = isQuantizedSource && key.hasSuffix(".weight") ? dense.asType(.bfloat16) : raw
                    try residualWriter.add([key: outVal])
                    totalBytes += Int64(outVal.nbytes)
                }
            }
            companions.clearCache()
            Memory.clearCache()
        }
        if !denseInputs.isEmpty {
            totalBytes += try flushTFQ6DenseShard(denseInputs, index: tfqShardCount, into: outputURL)
            tfqShardCount += 1
        }
        for layerNum in moeInputsByLayer.keys.sorted() {
            guard let items = moeInputsByLayer[layerNum], !items.isEmpty else { continue }
            let data = try TFQ6ParsedShard.encodeShard(tensors: items)
            let url = outputURL.appending(component: String(format: "moe_L%02d.tffp6", layerNum))
            try data.write(to: url)
            totalBytes += Int64(data.count)
            tfqShardCount += 1
        }
        let residualShards = try residualWriter.finish()
        let meanSNR = snrCount > 0 ? (snrSum / Double(snrCount)) : 0
        try writeTFQ6Config(
            sourceURL: sourceURL, outputURL: outputURL, rateX2: rateX2,
            equilibrate: equilibrate, residualHasQuant: residualHasQuant,
            residualOverrides: residualOverrides, pleBits: pleBits, meanSNR: meanSNR
        )
        let actualBytes = UniversalSourceReader.directoryWeightBytes(outputURL) + tfq6Bytes(in: outputURL)
        return (tfqShardCount + residualShards, actualBytes > 0 ? actualBytes : totalBytes)
    }

    private static func tfq6Bytes(in directory: URL) -> Int64 {
        TFQ6NativeLoader.shardURLs(in: directory).reduce(Int64(0)) { acc, url in
            let sz = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? 0
            return acc + sz
        }
    }

    private static func flushTFQ6DenseShard(_ inputs: [TFQ6ShardTensorInput], index: Int, into outputURL: URL) throws -> Int64 {
        let data = try TFQ6ParsedShard.encodeShard(tensors: inputs)
        let url = outputURL.appending(component: String(format: "tfq6-%05d.tffp6", index + 1))
        try data.write(to: url)
        return Int64(data.count)
    }

    private static func isTFQ6CompanionKey(_ key: String) -> Bool {
        key.hasSuffix(".scales") || key.hasSuffix(".biases") || key.hasSuffix(".pre_scale") || key.hasSuffix(".global_scale")
    }

    private static func isTFQ6ResidualEmbedding(base: String, tensor: MLXArray, key: String) -> Bool {
        guard key.hasSuffix(".weight"), tensor.ndim == 2 else { return false }
        return base.contains("embed_tokens") || base.contains("lm_head") || base.contains("ngram_embedding")
    }

    private static func isTFQ6EligibleLinear(base: String, tensor: MLXArray) -> Bool {
        guard tensor.ndim == 2 || tensor.ndim == 3 else { return false }
        let blocked = ["norm", "gate.weight", "conv1d", "in_proj_a", "in_proj_b", "hyper_connection", "block_inject", "shared_expert_gate", "embed_tokens", "lm_head", "ngram_embedding"]
        if blocked.contains(where: { base.contains($0) }) { return false }
        if base.hasSuffix(".mlp.gate") { return false }
        return tensor.dim(-1) >= 128 && tensor.dim(-2) >= 128
    }

    private static func writeResidualEmbedding(
        base: String, key: String, weight: MLXArray, shrinkPLE: Bool, pleBits: Int
    ) -> ([String: MLXArray], Int, Int) {
        let cols = weight.dim(-1)
        let group = cols.isMultiple(of: 64) ? 64 : 32
        let bits = shrinkPLE ? pleBits : 4
        guard cols.isMultiple(of: group) else { return ([key: weight.asType(.bfloat16)], 16, 0) }
        let (wq, sc, bi) = quantized(weight.asType(.bfloat16), groupSize: group, bits: bits, mode: .affine)
        let dict: [String: MLXArray] = [
            "\(base).weight": wq,
            "\(base).scales": sc,
            "\(base).biases": bi ?? MLXArray.zeros(sc.shape, dtype: sc.dtype),
        ]
        return (dict, bits, group)
    }

    private static func dequantizeForTFQ6(
        key: String, base: String, tensor: MLXArray,
        arrays: [String: MLXArray], shardURL: URL,
        srcQuant: [String: Any]?, companions: inout ShardCompanions
    ) throws -> (MLXArray, Bool) {
        guard key.hasSuffix(".weight"), tensor.dtype == .uint32,
              let scales = try companions.tensor("\(base).scales", in: arrays, shard: shardURL) else {
            return (tensor, false)
        }
        let biases = try companions.tensor("\(base).biases", in: arrays, shard: shardURL)
        let preScale = try companions.tensor("\(base).pre_scale", in: arrays, shard: shardURL)
        let layerOverride = srcQuant?[base] as? [String: Any]
        let defaultBits = (srcQuant?["bits"] as? NSNumber)?.intValue ?? 4
        let defaultGroup = (srcQuant?["group_size"] as? NSNumber)?.intValue ?? 64
        let bits = (layerOverride?["bits"] as? NSNumber)?.intValue ?? defaultBits
        let group = (layerOverride?["group_size"] as? NSNumber)?.intValue ?? defaultGroup
        let wPacked = tensor
        let mode: QuantizationMode = biases == nil ? .mxfp4 : .affine
        var deq: MLXArray
        if wPacked.ndim == 3 {
            var slices = [MLXArray]()
            slices.reserveCapacity(wPacked.dim(0))
            for e in 0 ..< wPacked.dim(0) {
                var s = dequantized(wPacked[e], scales: scales[e], biases: biases?[e], groupSize: group, bits: bits, mode: mode).asType(.float32)
                if let ps = preScale {
                    s = MACaQMath.rotateBlocks(s, blockSize: 64) * ps[e].asType(.float32).expandedDimensions(axis: 0)
                }
                slices.append(s)
            }
            deq = stacked(slices, axis: 0)
        } else {
            deq = dequantized(wPacked, scales: scales, biases: biases, groupSize: group, bits: bits, mode: mode).asType(.float32)
            if let ps = preScale {
                deq = MACaQMath.rotateBlocks(deq, blockSize: 64) * ps.asType(.float32).expandedDimensions(axis: 0)
            }
        }
        return (deq, true)
    }

    private static func parseTFQ6LayerIndex(_ base: String) -> Int? {
        let parts = base.split(separator: ".")
        for idx in parts.indices.dropLast(1) where parts[idx] == "layers" {
            if let n = Int(parts[idx + 1]) { return n }
        }
        return nil
    }

    private static func tfq6MoEProjectionShortName(_ base: String) -> String {
        if base.hasSuffix(".gate_proj") { return "gate" }
        if base.hasSuffix(".up_proj") { return "up" }
        if base.hasSuffix(".down_proj") { return "down" }
        return base.split(separator: ".").last.map(String.init) ?? "w"
    }

    private static func writeTFQ6Config(
        sourceURL: URL, outputURL: URL, rateX2: Int,
        equilibrate: Bool, residualHasQuant: Bool, residualOverrides: [String: [String: Any]],
        pleBits: Int, meanSNR: Double
    ) throws {
        let cfgURL = sourceURL.appending(component: "config.json")
        let data = try Data(contentsOf: cfgURL)
        var json = (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        var qMeta: [String: Any] = [
            "quant_method": "tfq6",
            "mode": "tfq6",
            "format_version": 6,
            "rate_x2": rateX2,
            "bits": max(1, Int((Double(rateX2) * 0.5).rounded(.down))),
            "bpw": Double(rateX2) * 0.5,
            "equilibrate": equilibrate,
            "mean_snr_db": meanSNR,
            "spec_url": "https://github.com/ashhart/TFQ/blob/main/FORMAT_TFP6.md",
        ]
        if residualHasQuant {
            var rq: [String: Any] = [
                "bits": 4,
                "group_size": 64,
                "ple_bits": pleBits,
            ]
            if !residualOverrides.isEmpty {
                rq["overrides"] = residualOverrides
            }
            qMeta["residual_quantization"] = rq
        }
        json["quantization"] = qMeta
        json.removeValue(forKey: "macaq_quantization")
        json.removeValue(forKey: "quantization_config")
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: outputURL.appending(component: "config.json"))
    }
}

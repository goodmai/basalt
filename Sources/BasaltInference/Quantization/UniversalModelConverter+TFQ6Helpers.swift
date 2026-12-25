import BasaltCore
import Foundation
import MLX
import MLXNN

struct TFQ6ConvertState {
    let rateX2: Int
    let equilibrate: Bool
    let outputURL: URL
    let shouldShrinkPLE: Bool
    let pleBits: Int
    var companions: ShardCompanions
    var residualWriter: ShardWriter
    var denseInputs = [TFQ6ShardTensorInput]()
    var moeInputsByLayer = [Int: [TFQ6ShardTensorInput]]()
    var totalBytes: Int64 = 0
    var tfqShardCount = 0
    var snrSum: Double = 0
    var snrCount = 0
    var residualHasQuant = false
    var residualOverrides = [String: [String: Any]]()

    init(
        rateX2: Int,
        equilibrate: Bool,
        outputURL: URL,
        companions: ShardCompanions,
        residualWriter: ShardWriter
    ) {
        self.rateX2 = rateX2
        self.equilibrate = equilibrate
        self.outputURL = outputURL
        self.shouldShrinkPLE = rateX2 <= 5
        self.pleBits = rateX2 <= 5 ? 2 : 4
        self.companions = companions
        self.residualWriter = residualWriter
    }
}

struct TFQ6DequantRequest {
    let key: String
    let base: String
    let tensor: MLXArray
    let arrays: [String: MLXArray]
    let shardURL: URL
    let srcQuant: [String: Any]?
}

struct TFQ6ConfigWriteRequest {
    let sourceURL: URL
    let outputURL: URL
    let rateX2: Int
    let equilibrate: Bool
    let residualHasQuant: Bool
    let residualOverrides: [String: [String: Any]]
    let pleBits: Int
    let meanSNR: Double
}

extension UniversalModelConverter {
    static func encodeTFQ6Linear(key: String, base: String, dense: MLXArray, state: inout TFQ6ConvertState) throws {
        if dense.ndim == 3, let layerNum = parseTFQ6LayerIndex(base) {
            let proj = tfq6MoEProjectionShortName(base)
            for e in 0 ..< dense.dim(0) {
                let enc = try TFQ6EncoderMetal.encodeToHostInput(
                    name: String(format: "e%03d.%@", e, proj),
                    weight: dense[e], rateX2: state.rateX2, equilibrate: state.equilibrate, polishSteps: 1
                )
                state.moeInputsByLayer[layerNum, default: []].append(enc)
                state.snrSum += Double(enc.snrDB)
                state.snrCount += 1
            }
        } else if dense.ndim == 2 {
            let enc = try TFQ6EncoderMetal.encodeToHostInput(
                name: base, weight: dense, rateX2: state.rateX2, equilibrate: state.equilibrate, polishSteps: 1
            )
            state.denseInputs.append(enc)
            state.snrSum += Double(enc.snrDB)
            state.snrCount += 1
            if state.denseInputs.count >= 64 {
                state.totalBytes += try flushTFQ6DenseShard(state.denseInputs, index: state.tfqShardCount, into: state.outputURL)
                state.tfqShardCount += 1
                state.denseInputs.removeAll(keepingCapacity: true)
            }
        } else {
            try state.residualWriter.add([key: dense.asType(.bfloat16)])
            state.totalBytes += Int64(dense.nbytes)
        }
    }

    static func finishTFQ6Shards(state: inout TFQ6ConvertState) throws -> Int {
        if !state.denseInputs.isEmpty {
            state.totalBytes += try flushTFQ6DenseShard(state.denseInputs, index: state.tfqShardCount, into: state.outputURL)
            state.tfqShardCount += 1
        }
        for layerNum in state.moeInputsByLayer.keys.sorted() {
            guard let items = state.moeInputsByLayer[layerNum], !items.isEmpty else { continue }
            let data = try TFQ6ParsedShard.encodeShard(tensors: items)
            let url = state.outputURL.appending(component: String(format: "moe_L%02d.tffp6", layerNum))
            try data.write(to: url)
            state.totalBytes += Int64(data.count)
            state.tfqShardCount += 1
        }
        return state.tfqShardCount
    }

    static func tfq6Bytes(in directory: URL) -> Int64 {
        TFQ6NativeLoader.shardURLs(in: directory).reduce(Int64(0)) { acc, url in
            acc + ((try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path)[.size] as? Int64) ?? 0)
        }
    }

    static func flushTFQ6DenseShard(_ inputs: [TFQ6ShardTensorInput], index: Int, into outputURL: URL) throws -> Int64 {
        let data = try TFQ6ParsedShard.encodeShard(tensors: inputs)
        try data.write(to: outputURL.appending(component: String(format: "tfq6-%05d.tffp6", index + 1)))
        return Int64(data.count)
    }

    static func isTFQ6CompanionKey(_ key: String) -> Bool {
        key.hasSuffix(".scales") || key.hasSuffix(".biases") || key.hasSuffix(".pre_scale") || key.hasSuffix(".global_scale")
    }

    static func isTFQ6ResidualEmbedding(base: String, tensor: MLXArray, key: String) -> Bool {
        guard key.hasSuffix(".weight"), tensor.ndim == 2 else { return false }
        return base.contains("embed_tokens") || base.contains("word_embeddings") || base.contains("lm_head") || base.contains("ngram_embedding")
    }

    static func isTFQ6EligibleLinear(base: String, tensor: MLXArray) -> Bool {
        guard tensor.ndim == 2 || tensor.ndim == 3 else { return false }
        let blocked = [
            "norm", "gate.weight", "conv1d", "in_proj_a", "in_proj_b", "hyper_connection",
            "block_inject", "shared_expert_gate", "embed_tokens", "word_embeddings",
            "token_embedding", "pos_embed", "position_embedding", "lm_head", "ngram_embedding",
            "vision_tower", "vision_model", "visual.", "mm_projector",
        ]
        if blocked.contains(where: { base.contains($0) }) || base.hasSuffix(".mlp.gate") { return false }
        return tensor.dim(-1) >= 128 && tensor.dim(-2) >= 128
    }

    static func writeResidualEmbedding(
        base: String, key: String, weight: MLXArray, shrinkPLE: Bool, pleBits: Int
    ) -> ([String: MLXArray], Int, Int) {
        let cols = weight.dim(-1)
        let group = cols.isMultiple(of: 64) ? 64 : 32
        let bits = shrinkPLE ? pleBits : 4
        guard cols.isMultiple(of: group) else { return ([key: weight.asType(.bfloat16)], 16, 0) }
        let (wq, sc, bi) = quantized(weight.asType(.bfloat16), groupSize: group, bits: bits, mode: .affine)
        return (["\(base).weight": wq, "\(base).scales": sc, "\(base).biases": bi ?? MLXArray.zeros(sc.shape, dtype: sc.dtype)], bits, group)
    }

    static func dequantizeForTFQ6(_ req: TFQ6DequantRequest, companions: inout ShardCompanions) throws -> (MLXArray, Bool) {
        guard req.key.hasSuffix(".weight"), req.tensor.dtype == .uint32,
              let scales = try companions.tensor("\(req.base).scales", in: req.arrays, shard: req.shardURL) else {
            return (req.tensor, false)
        }
        let biases = try companions.tensor("\(req.base).biases", in: req.arrays, shard: req.shardURL)
        let preScale = try companions.tensor("\(req.base).pre_scale", in: req.arrays, shard: req.shardURL)
        let ovr = req.srcQuant?[req.base] as? [String: Any]
        let bits = (ovr?["bits"] as? NSNumber)?.intValue ?? (req.srcQuant?["bits"] as? NSNumber)?.intValue ?? 4
        let group = (ovr?["group_size"] as? NSNumber)?.intValue ?? (req.srcQuant?["group_size"] as? NSNumber)?.intValue ?? 64
        let mode: QuantizationMode = biases == nil ? .mxfp4 : .affine
        guard req.tensor.ndim == 3 else {
            var s = dequantized(req.tensor, scales: scales, biases: biases, groupSize: group, bits: bits, mode: mode).asType(.float32)
            if let ps = preScale { s = MACaQMath.rotateBlocks(s, blockSize: 64) * ps.asType(.float32).expandedDimensions(axis: 0) }
            return (s, true)
        }
        let slices = (0 ..< req.tensor.dim(0)).map { e -> MLXArray in
            var s = dequantized(req.tensor[e], scales: scales[e], biases: biases?[e], groupSize: group, bits: bits, mode: mode).asType(.float32)
            if let ps = preScale { s = MACaQMath.rotateBlocks(s, blockSize: 64) * ps[e].asType(.float32).expandedDimensions(axis: 0) }
            return s
        }
        return (stacked(slices, axis: 0), true)
    }

    static func parseTFQ6LayerIndex(_ base: String) -> Int? {
        let parts = base.split(separator: ".")
        for idx in parts.indices.dropLast(1) where parts[idx] == "layers" {
            if let n = Int(parts[idx + 1]) { return n }
        }
        return nil
    }

    static func tfq6MoEProjectionShortName(_ base: String) -> String {
        if base.hasSuffix(".gate_proj") { return "gate" }
        if base.hasSuffix(".up_proj") { return "up" }
        if base.hasSuffix(".down_proj") { return "down" }
        return base.split(separator: ".").last.map(String.init) ?? "w"
    }

    static func writeTFQ6Config(_ req: TFQ6ConfigWriteRequest) throws {
        var json = (try JSONSerialization.jsonObject(with: Data(contentsOf: req.sourceURL.appending(component: "config.json"))) as? [String: Any]) ?? [:]
        var qMeta: [String: Any] = [
            "quant_method": "tfq6", "mode": "tfq6", "format_version": 6,
            "rate_x2": req.rateX2, "bits": max(1, Int((Double(req.rateX2) * 0.5).rounded(.down))),
            "bpw": Double(req.rateX2) * 0.5, "equilibrate": req.equilibrate,
            "mean_snr_db": req.meanSNR, "spec_url": "https://github.com/ashhart/TFQ/blob/main/FORMAT_TFP6.md",
        ]
        if req.residualHasQuant {
            var rq: [String: Any] = ["bits": 4, "group_size": 64, "ple_bits": req.pleBits]
            if !req.residualOverrides.isEmpty { rq["overrides"] = req.residualOverrides }
            qMeta["residual_quantization"] = rq
        }
        json["quantization"] = qMeta
        json.removeValue(forKey: "macaq_quantization")
        json.removeValue(forKey: "quantization_config")
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: req.outputURL.appending(component: "config.json"))
    }
}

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
    var moeManifest = [String: [String: [String: Any]]]()
    var tensorNameMap = [String: String]()
    var nextShortID = 0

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
    let moeManifest: [String: [String: [String: Any]]]
    let tensorNameMap: [String: String]
}

extension UniversalModelConverter {
    static func encodeTFQ6Linear(key: String, base: String, dense: MLXArray, state: inout TFQ6ConvertState) throws {
        if dense.ndim == 3, let layerNum = parseTFQ6LayerIndex(base) {
            let shardName = String(format: "moe_L%02d.tffp6", layerNum)
            let proj = try resolveUniqueMoEProjShortName(base: base, shardName: shardName, manifest: &state.moeManifest, numExperts: dense.dim(0), key: key)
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
            let tensorName: String
            let needsAlias = base.utf8.count > 55 || (base.hasPrefix("t") && base.count >= 2 && base.dropFirst().allSatisfy(\.isNumber))
            if needsAlias {
                var candidate = String(format: "t%05d", state.nextShortID)
                while state.tensorNameMap[candidate] != nil {
                    state.nextShortID += 1
                    candidate = String(format: "t%05d", state.nextShortID)
                }
                state.nextShortID += 1
                tensorName = candidate
                state.tensorNameMap[tensorName] = base
            } else {
                tensorName = base
            }
            let enc = try TFQ6EncoderMetal.encodeToHostInput(
                name: tensorName, weight: dense, rateX2: state.rateX2, equilibrate: state.equilibrate, polishSteps: 1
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
        _ input: TFQ6DequantRequest, bits: Int, source: TFQ6PackedSource?
    ) -> ([String: MLXArray], Int, Int) {
        let base = input.base
        let key = input.key
        if let source, source.matchesResidual(bits: bits) {
            return (source.packed.arrays(base, weight: input.tensor), bits, source.packed.quantization.groupSize)
        }
        let weight = source?.dense(input.tensor) ?? input.tensor
        let cols = weight.dim(-1)
        let group = cols.isMultiple(of: 64) ? 64 : 32
        guard cols.isMultiple(of: group) else { return ([key: weight.asType(.bfloat16)], 16, 0) }
        let (wq, sc, bi) = quantized(weight.asType(.bfloat16), groupSize: group, bits: bits, mode: .affine)
        return (["\(base).weight": wq, "\(base).scales": sc, "\(base).biases": bi ?? MLXArray.zeros(sc.shape, dtype: sc.dtype)], bits, group)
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
}

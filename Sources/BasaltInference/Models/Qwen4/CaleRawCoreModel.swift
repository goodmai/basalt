import BasaltCore
import Foundation
import MLX
import MLXNN

struct CaleRawCoreModel {
    static let contextLimit = 2048
    let layout: CaleRawCoreLayout
    let weights: CaleRawWeights
    let remaps: [MLXArray]
    private(set) var offset = 0
    private var cache: [Cache]

    struct Cache {
        var convolution, recurrent, keys, values: MLXArray?
    }

    init(at directory: URL) throws(BasaltError) {
        let loaded = try CaleNativeLoader.raw3B(at: directory, load: true)
        layout = loaded.layout
        weights = loaded.weights
        remaps = loaded.layout.layers.map { MLXArray($0.originalToLocal.map(Int32.init)) }
        cache = Array(repeating: Cache(), count: loaded.layout.layers.count)
    }

    mutating func forward(_ compactIDs: [Int], lastOnly: Bool = false, observe: ((MLXArray) -> Void)? = nil) throws -> MLXArray {
        guard !compactIDs.isEmpty, compactIDs.count <= Self.contextLimit - offset,
              compactIDs.allSatisfy(layout.compactToOriginal.indices.contains) else {
            throw BasaltError.inferenceError("Expected valid compact Cale IDs within the 2048-token dense attention limit")
        }
        let ids = MLXArray(compactIDs.map(Int32.init))
        let embedding = try weights("embed_corebpe_raw.weight")[ids]
        var h = tiled(embedding, repetitions: [1, 4])
        var next = cache
        for index in layout.layers.indices {
            try Task.checkCancellation()
            let prefix = "model.language_model.layers.\(index)."
            let attention = try weights.mix(h, prefix + "attn_hyper_connection.")
            let output: MLXArray
            if weights.arrays[prefix + "linear_attn.A_log"] != nil {
                output = try weights.linearAttention(attention.x, prefix + "linear_attn.", cache: &next[index])
            } else {
                output = try weights.fullAttention(attention.x, prefix + "self_attn.", offset: offset, cache: &next[index])
            }
            h = try weights.inject(output, into: h, normalized: attention.normalized, prefix + "attn_hyper_connection.")
            let mlp = try weights.mix(h, prefix + "mlp_hyper_connection.")
            let core = try weights.hybrid(mlp.x, layer: index, remap: remaps[index], topK: layout.topK, observe: observe)
            h = try weights.inject(core, into: h, normalized: mlp.normalized, prefix + "mlp_hyper_connection.")
        }
        let final = try weights.mix(lastOnly ? h[(-1)...] : h, "model.language_model.hyper_connection_mixer.")
        let logits = try matmul(final.x, weights("lm_head_corebpe_raw.weight").T).asType(.float32)
        cache = next
        offset += compactIDs.count
        return logits
    }
}

extension CaleRawWeights {
    func project(_ x: MLXArray, _ name: String) throws(BasaltError) -> MLXArray {
        try matmul(x, self(name + ".weight").T)
    }

    func factored(_ x: MLXArray, _ name: String) throws(BasaltError) -> MLXArray {
        try matmul(matmul(x, self(name + ".A").T), self(name + ".B").T)
    }

    func norm(_ x: MLXArray, _ name: String) throws(BasaltError) -> MLXArray {
        let f = x.asType(.float32)
        let unit = f * rsqrt((f * f).mean(axis: -1, keepDims: true) + 1e-6)
        let scale = try self(name + ".weight").asType(.float32).reshaped([1, -1, x.dim(-1)])
        return (unit * (1 + scale)).asType(x.dtype)
    }

    func mix(_ h: MLXArray, _ p: String) throws(BasaltError) -> (x: MLXArray, normalized: MLXArray) {
        let grouped = try norm(h.reshaped([-1, 4, 2048]), p + "hc_norm")
        let normalized = grouped.reshaped(h.shape)
        let hidden = try silu(factored(normalized, p + "input_mix_weight_down") / 4)
        let gates = try sigmoid(factored(hidden, p + "input_mix_weight_up")).reshaped(grouped.shape)
        return ((gates * grouped).mean(axis: 1), normalized)
    }

    func inject(_ out: MLXArray, into h: MLXArray, normalized: MLXArray, _ p: String) throws(BasaltError) -> MLXArray {
        let gate = try 2 * sigmoid(project(normalized, p + "block_inject_weight") / 4)
        return h + (out.expandedDimensions(axis: 1) * gate.expandedDimensions(axis: 2)).reshaped(h.shape)
    }

    static func route(_ x: MLXArray, router: MLXArray, remap: MLXArray, topK: Int) -> (original: MLXArray, local: MLXArray, scores: MLXArray) {
        let logits = CaleRawRouter.logits(x, router)
        let ids = argPartition(-logits, kth: topK - 1, axis: -1)[0..., ..<topK]
        let scores = softmax(takeAlong(logits, ids, axis: -1), axis: -1)
        return (ids, remap[ids], scores)
    }

    static func routed(_ x: MLXArray, local: MLXArray, scores: MLXArray, gateUp: MLXArray, down: MLXArray) -> MLXArray {
        let valid = local .>= 0
        let safe = MLX.where(valid, local, 0).asType(.uint32)
        let projected = gatherMM(x.reshaped([x.dim(0), 1, 1, -1]), gateUp.swappedAxes(-1, -2), rhsIndices: safe)
        let (g, u) = projected.split(axis: -1)
        let act = (silu(g.asType(.float32)) * u.asType(.float32)).asType(down.dtype)
        let values = gatherMM(act, down.swappedAxes(-1, -2), rhsIndices: safe).squeezed(axis: 2)
        let weighted = values.asType(.float32) * scores.expandedDimensions(axis: -1)
        return MLX.where(valid.expandedDimensions(axis: -1), weighted, 0).sum(axis: 1)
    }

    func hybrid(_ x: MLXArray, layer: Int, remap: MLXArray, topK: Int, observe: ((MLXArray) -> Void)?) throws(BasaltError) -> MLXArray {
        let p = "core_ops.\(CaleRawCoreSpec.layerKey(layer))."
        let m = "model.language_model.layers.\(layer).mlp."
        let route = try Self.route(x, router: self(m + "gate.weight"), remap: remap, topK: topK)
        observe?(route.original)
        let routed = try Self.routed(x, local: route.local, scores: route.scores, gateUp: self(p + "gate_up"), down: self(p + "down"))
        let gate = try silu(matmul(x, self(p + "sh_gate").T).asType(.float32))
        let up = try matmul(x, self(p + "sh_up").T).asType(.float32)
        let dense = try matmul((gate * up).asType(x.dtype), self(p + "sh_down").T)
        let residual = try matmul(matmul(x, self(p + "w0_A").T), self(p + "w0_B").T)
        let core = (routed + dense.asType(.float32) + residual.asType(.float32)).asType(x.dtype)
        guard arrays[m + "shared_expert_gate.weight"] != nil else { return core }
        let mid = try silu(project(x, m + "shared_expert.gate_proj")) * project(x, m + "shared_expert.up_proj")
        let down = try project(mid, m + "shared_expert.down_proj").asType(.float32)
        let scale = try sigmoid(project(x, m + "shared_expert_gate").asType(.float32))
        let shared = (down * scale).asType(x.dtype)
        return (shared.asType(.float32) + core.asType(.float32)).asType(x.dtype)
    }
}

import BasaltCore
import CryptoKit
import Foundation
import MLX

struct CaleRawWeights {
    let arrays: [String: MLXArray]

    func callAsFunction(_ key: String) throws(BasaltError) -> MLXArray {
        guard let weight = arrays[key] else { throw .weightsCorrupted(path: key, reason: "Missing Cale weight") }
        return weight
    }

    static func read(shard: SafetensorsShard, handle: FileHandle, layout: CaleLoadedLayout, load: Bool) throws(BasaltError) -> [String: MLXArray] {
        let backbone = backboneShapes(indexed: Set(layout.schedule.indexedAttentionCompactIndices))
        let keys = shard.entries.keys.filter { $0 != "__metadata__" }
        guard keys.count == backbone.count + 36 * 8 + 4 else {
            throw .weightsCorrupted(path: shard.url.path, reason: "Unexpected raw Cale backbone inventory")
        }
        for key in backbone.keys.sorted() {
            let fp32 = key.hasSuffix(".A_log") || key.hasSuffix(".dt_bias")
            guard let entry = shard.entries[key] as? [String: Any], let expected = backbone[key],
                  entry["dtype"] as? String == (fp32 ? "F32" : "BF16"), entry["shape"] as? [Int] == expected,
                  shard.span(of: key)?.length == Int64(expected.reduce(fp32 ? 4 : 2, *)) else {
                throw .weightsCorrupted(path: shard.url.path, reason: "Missing or invalid Cale backbone tensor '\(key)'")
            }
        }
        guard load else { return [:] }
        return try materialize(keys: keys, shard: shard, handle: handle)
    }

    static func validatedHeader(shard: SafetensorsShard, handle: FileHandle) throws(BasaltError) -> Data {
        let start = shard.headerLength + 8
        guard (try? handle.seek(toOffset: 0)) != nil, let header = try? handle.read(upToCount: start), header.count == start,
              ModelInspector.safetensorsHeaderLength(header.prefix(8), fileSize: shard.fileSize) == shard.headerLength,
              let entries = (try? JSONSerialization.jsonObject(with: header.dropFirst(8))) as? NSDictionary,
              entries.isEqual(to: shard.entries) else {
            throw .weightsCorrupted(path: shard.url.path, reason: "Cale header changed or became unreadable during load")
        }
        return header
    }

    private static func materialize(keys: [String], shard: SafetensorsShard, handle: FileHandle) throws(BasaltError) -> [String: MLXArray] {
        let header = try validatedHeader(shard: shard, handle: handle)
        var hash = SHA256()
        hash.update(data: header)
        var offset = Int64(header.count)
        var result: [String: MLXArray] = [:]
        for key in keys.sorted(by: { (shard.span(of: $0)?.offset ?? 0) < (shard.span(of: $1)?.offset ?? 0) }) {
            guard let entry = shard.entries[key] as? [String: Any], let shape = entry["shape"] as? [Int],
                  let span = shard.span(of: key), span.offset == offset, span.length <= 256 * 1_048_576,
                  let bytes = autoreleasepool(invoking: { try? handle.read(upToCount: Int(span.length)) }), bytes.count == span.length else {
                throw .weightsCorrupted(path: shard.url.path, reason: "Cannot read Cale tensor '\(key)'")
            }
            offset += span.length
            hash.update(data: bytes)
            if key.hasSuffix(".orig_to_local") || key.hasSuffix(".sub_to_orig") { continue }
            result[key] = MLXArray(bytes, shape, dtype: entry["dtype"] as? String == "F32" ? .float32 : .bfloat16)
        }
        guard offset == shard.fileSize, PromptCacheDiskStore.hex(hash.finalize()) == "2854d33dbec4b6898a5b40feb20fd1bfd9db7b4bc876a4ed64b4219de0748b76" else {
            throw .weightsCorrupted(path: shard.url.path, reason: "Cale 3B weights differ from release 3a3acaf3")
        }
        return result
    }

    static func backboneShapes(indexed: Set<Int>) -> [String: [Int]] {
        var shapes: [String: [Int]] = [:]
        func mixer(_ prefix: String, inject: Bool) {
            shapes[prefix + "hc_norm.weight"] = [8192]
            shapes[prefix + "input_mix_weight_down.A"] = [128, 8192]
            shapes[prefix + "input_mix_weight_down.B"] = [256, 128]
            shapes[prefix + "input_mix_weight_up.A"] = [128, 256]
            shapes[prefix + "input_mix_weight_up.B"] = [8192, 128]
            if inject { shapes[prefix + "block_inject_weight.weight"] = [4, 8192] }
        }
        mixer("model.language_model.hyper_connection_mixer.", inject: false)
        for index in 0 ..< 36 {
            let prefix = "model.language_model.layers.\(index)."
            mixer(prefix + "attn_hyper_connection.", inject: true)
            mixer(prefix + "mlp_hyper_connection.", inject: true)
            shapes[prefix + "mlp.gate.weight"] = [256, 2048]
            if index != 2 {
                shapes[prefix + "mlp.shared_expert.gate_proj.weight"] = [512, 2048]
                shapes[prefix + "mlp.shared_expert.up_proj.weight"] = [512, 2048]
                shapes[prefix + "mlp.shared_expert.down_proj.weight"] = [2048, 512]
                shapes[prefix + "mlp.shared_expert_gate.weight"] = [1, 2048]
            }
            if indexed.contains(index) {
                let p = prefix + "self_attn."
                shapes[p + "q_proj.weight"] = [8192, 2048]
                shapes[p + "k_proj.weight"] = [512, 2048]
                shapes[p + "v_proj.weight"] = [512, 2048]
                shapes[p + "o_proj.weight"] = [2048, 4096]
                shapes[p + "q_norm.weight"] = [256]
                shapes[p + "k_norm.weight"] = [256]
            } else {
                let p = prefix + "linear_attn."
                shapes[p + "A_log"] = [32]
                shapes[p + "dt_bias"] = [32]
                shapes[p + "conv1d.weight"] = [8192, 1, 4]
                shapes[p + "in_proj_a.weight"] = [32, 2048]
                shapes[p + "in_proj_b.weight"] = [32, 2048]
                shapes[p + "in_proj_qkv.weight"] = [8192, 2048]
                shapes[p + "in_proj_z.A"] = [192, 2048]
                shapes[p + "in_proj_z.B"] = [4096, 192]
                shapes[p + "norm.weight"] = [128]
                shapes[p + "out_proj.weight"] = [2048, 4096]
            }
        }
        return shapes
    }
}

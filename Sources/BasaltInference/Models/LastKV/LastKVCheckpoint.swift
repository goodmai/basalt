import BasaltCore
import Foundation
import MLXLMCommon

enum LastKVCheckpoint {
    static func shapes(for config: LastKVConfiguration) -> [String: [Int]] {
        let width = config.hiddenSize
        let kv = config.numKeyValueHeads * config.headDim
        let vocabulary = [config.vocabSize, width]
        var shapes = ["model.embed_tokens.weight": vocabulary, "model.norm.weight": [width], "lm_head.weight": vocabulary]
        let layerShapes = [
            "input_layernorm.weight": [width],
            "post_attention_layernorm.weight": [width],
            "self_attn.q_proj.weight": [width, width],
            "self_attn.k_proj.weight": [kv, width],
            "self_attn.v_proj.weight": [kv, width],
            "self_attn.o_proj.weight": [width, width],
            "self_attn.q_norm.weight": [config.headDim],
            "self_attn.k_norm.weight": [config.headDim],
            "self_attn.prev_chunk_alphas": [config.numKeyValueHeads],
            "self_attn.deep_v_scale": [config.numKeyValueHeads],
            "mlp.gate_proj.weight": [config.intermediateSize, width],
            "mlp.up_proj.weight": [config.intermediateSize, width],
            "mlp.down_proj.weight": [width, config.intermediateSize]
        ]
        for index in 0 ..< config.numHiddenLayers {
            for (suffix, shape) in layerShapes {
                shapes["model.layers.\(index).\(suffix)"] = shape
            }
        }
        return shapes
    }

    static func preflight(in root: URL) throws(BasaltError) {
        let directory = root.resolvingSymlinksInPath()
        let url = directory.appending(component: "config.json")
        let data = try HubPathContainment.readContainedFile(url, under: directory)
        guard StreamingShardStamp.validMetadata(data),
              let config = try? JSONDecoder().decode(LastKVConfiguration.self, from: data) else {
            throw .modelConfigurationInvalid(path: url.path, reason: "Invalid LastKV reusekv configuration")
        }
        let index = try weightMap(in: directory)
        let selection = BaseConfiguration.PerLayerQuantization.selectedWeightShardURLs(in: directory)
        guard selection.unsafeIndexed.isEmpty, !selection.urls.isEmpty else {
            throw .weightsCorrupted(path: directory.path, reason: "Missing or unsafe LastKV checkpoint shards")
        }
        let scanner = TensorTopologyScanner()
        var tensors: [TensorDescriptor] = []
        for shard in selection.urls {
            let header = try scanner.scanShard(at: shard.resolvingSymlinksInPath(), shardID: shard.path)
            tensors.append(contentsOf: header.tensors)
        }
        try validate(tensors, config: config, index: index, directory: directory)
    }

    private static func weightMap(in directory: URL) throws(BasaltError) -> [String: String]? {
        let url = directory.appending(component: "model.safetensors.index.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let data = try HubPathContainment.readContainedFile(url, under: directory, maxBytes: TensorTopologyScanner.maxIndexBytes)
        guard StreamingShardStamp.validMetadata(data),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let map = object["weight_map"] as? [String: String], !map.isEmpty else {
            throw .weightsCorrupted(path: url.path, reason: "Invalid LastKV weight_map")
        }
        return map
    }

    private static func validate(
        _ tensors: [TensorDescriptor], config: LastKVConfiguration, index: [String: String]?, directory: URL
    ) throws(BasaltError) {
        guard tensors.count == 3 + 13 * config.numHiddenLayers, index == nil || index?.count == tensors.count else {
            throw .weightsCorrupted(path: directory.path, reason: "LastKV tensor count does not match the model and index")
        }
        var expected = shapes(for: config)
        for tensor in tensors {
            guard let shape = expected.removeValue(forKey: tensor.name) else {
                throw .weightsCorrupted(path: tensor.shardID, reason: "Unexpected or duplicate LastKV tensor \(tensor.name)")
            }
            if let index {
                guard let name = index[tensor.name], directory.appendingPathComponent(name).path == tensor.shardID else {
                    throw .weightsCorrupted(path: tensor.shardID, reason: "LastKV index mismatch for \(tensor.name)")
                }
            }
            let bytes = tensor.dtype == "F32" ? 4 : 2
            guard tensor.shape == shape, ["BF16", "F16", "F32"].contains(tensor.dtype),
                  tensor.byteLength == shape.reduce(bytes, *) else {
                throw .weightsCorrupted(path: tensor.shardID, reason: "Invalid LastKV layout for \(tensor.name)")
            }
        }
    }

    static func validateMarin(_ tokenizer: any MLXLMCommon.Tokenizer, path: String) throws(BasaltError) {
        let probe = "123456789 98765"
        let digits = [4513, 10961, 16474, 220, 22207, 2397]
        guard tokenizer.bosToken == "<|begin_of_text|>", tokenizer.eosToken == "<|end_of_text|>",
              tokenizer.convertTokenToId("<|begin_of_text|>") == 128000,
              tokenizer.convertTokenToId("<|end_of_text|>") == 128001,
              tokenizer.encode(text: probe, addSpecialTokens: false) == digits,
              tokenizer.encode(text: probe, addSpecialTokens: true) == [128000] + digits,
              tokenizer.decode(tokenIds: digits, skipSpecialTokens: true) == probe else {
            throw .modelConfigurationInvalid(
                path: path, reason: "LastKV requires the original Marin tokenizer with fix_mistral_regex=false")
        }
    }
}

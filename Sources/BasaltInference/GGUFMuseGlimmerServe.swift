import BasaltCore
import Foundation
import MLXVLM

struct GGUFMuseGlimmerServe {
    private let file: GGUFFile
    private let template: URL
    private let config: MuseGlimmerTextConfiguration

    static func stage(file: GGUFFile, template: URL, output: URL) throws {
        let data = try Data(contentsOf: template.appending(component: "config.json"))
        guard file.gyroTrellisTensors.isEmpty, file.ikLlamaTensors.isEmpty,
              file.metadata["macaq.hadamard_block"] == nil,
              let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = root["model_type"] as? String, MuseGlimmerConversionGuard.glimmerModelTypes.contains(type),
              let layout = try GGUFImporter.layout(template: template) as? GGUFMuseGlimmerLayout else {
            throw BasaltError.modelConfigurationInvalid(path: file.url.path, reason: "expected a Muse Glimmer text GGUF and matching template")
        }
        let config = try MuseGlimmerTextConfiguration.decodeFlexible(from: data)
        let stage = Self(file: file, template: template, config: config)
        let norms = try stage.validateTensors(layout)
        try stage.validateArchitecture()
        try stage.validateTokenizer(text: root["text_config"] as? [String: Any] ?? root)
        let result = try GGUFImporter(file: file, layout: layout).run(output: output, template: template)
        guard result.tensors == file.tensors.count - norms.count, Set(result.skipped) == norms else {
            throw BasaltError.weightsCorrupted(path: file.url.path, reason: "incomplete Muse Glimmer GGUF import")
        }
    }

    private func validateTensors(_ layout: GGUFMuseGlimmerLayout) throws -> Set<String> {
        var shapes = MuseGlimmerConversionGuard.expectedTextTensorShapes(for: config)
        let norms = Set((0 ..< config.hiddenLayers).flatMap { ["blk.\($0).attn_q_norm.weight", "blk.\($0).attn_k_norm.weight"] })
        var required = norms
        var end = 0
        for tensor in file.tensors.sorted(by: { $0.offset < $1.offset }) {
            guard tensor.offset >= end, Int64(tensor.byteCount) <= MuseGlimmerConversionGuard.maxSingleTensorBytes else {
                throw BasaltError.weightsCorrupted(path: file.url.path, reason: "overlapping or oversized tensor \(tensor.name)")
            }
            end = tensor.offset + tensor.byteCount
            let dense = MuseGlimmerConversionGuard.denseGGUFTypes.contains(tensor.type)
            if dense, required.remove(tensor.name) != nil {
                guard tensor.dims == [config.headDimensions] else {
                    throw BasaltError.weightsCorrupted(path: file.url.path, reason: "invalid norm shape for \(tensor.name)")
                }
                continue
            }
            guard dense || (tensor.dims.count == 2 && Self.supports(tensor.type)
                && tensor.rowLength.isMultiple(of: tensor.type.block.elements)),
                  let plan = layout.plan(tensor),
                  shapes.removeValue(forKey: plan.target) == Array(tensor.dims.reversed()) else {
                throw BasaltError.weightsCorrupted(path: file.url.path, reason: "unexpected type, name, duplicate or shape for \(tensor.name)")
            }
        }
        if let missing = required.first ?? shapes.keys.first {
            throw BasaltError.weightsCorrupted(path: file.url.path, reason: "missing Muse Glimmer tensor \(missing)")
        }
        return norms
    }

    private static func supports(_ type: GGMLType) -> Bool {
        type == .q4_0 || MuseGlimmerConversionGuard.admittedGGUFTypes.contains(type)
    }

    private func require(_ key: String, _ expected: GGUFValue) throws {
        guard file.metadata[key] == expected else {
            throw BasaltError.modelConfigurationInvalid(path: file.url.path, reason: "GGUF metadata mismatch for \(key)")
        }
    }

    private func validateArchitecture() throws {
        let dims = [
            "block_count": config.hiddenLayers, "embedding_length": config.hiddenSize,
            "feed_forward_length": config.intermediateSize, "vocab_size": config.vocabularySize,
            "attention.head_count": config.attentionHeads, "attention.head_count_kv": config.kvHeads,
            "attention.key_length": config.headDimensions, "attention.value_length": config.headDimensions,
            "attention.sliding_window": config.slidingWindow, "context_length": config.maxPositionEmbeddings,
            "rope.dimension_count": config.headDimensions,
        ]
        for (key, value) in dims { try require("muse-glimmer." + key, .uint(UInt64(value))) }
        let sliding = config.layerTypes.map { $0 == "sliding_attention" }
        try require("muse-glimmer.attention.sliding_window_pattern", .array(sliding.map(GGUFValue.bool)))
        try require("muse-glimmer.attention.layer_norm_rms_epsilon", .float(Double(config.rmsNormEps)))
        try require("muse-glimmer.logit_scale", .float(Double(config.outputMultiplier)))
        try require("muse-glimmer.final_logit_softcapping", .float(Double(config.finalLogitSoftcapping)))
        try require("muse-glimmer.rope.freq_base", .float(Double(config.ropeTheta)))
        for (isSliding, theta) in zip(sliding, config.layerRopeTheta) {
            if isSliding, theta > 0 {
                try require("muse-glimmer.rope.freq_base_swa", .float(Double(theta)))
            } else if isSliding || theta != 0 {
                throw BasaltError.modelConfigurationInvalid(path: file.url.path, reason: "invalid Muse Glimmer layer_rope_theta")
            }
        }
    }
}

private extension GGUFMuseGlimmerServe {
    func validateTokenizer(text: [String: Any]) throws {
        let metadata = try GGUFHFNameMapper.tokenizerMetadata(sourceURL: template)
        for (key, value) in metadata {
            try require(key, key == "tokenizer.ggml.pre" ? .string("inkling2") : value)
        }
        guard case .array(let tokens) = file.metadata["tokenizer.ggml.tokens"], tokens.count == config.vocabularySize else {
            throw BasaltError.modelConfigurationInvalid(path: file.url.path, reason: "Muse Glimmer tokenizer size mismatch")
        }
        try require("tokenizer.ggml.add_bos_token", .bool(true))
        try require("tokenizer.ggml.add_eos_token", .bool(false))
        try require("tokenizer.ggml.add_sep_token", .bool(false))
        let chat = try String(contentsOf: sidecar("chat_template.jinja"), encoding: .utf8)
        try require("tokenizer.chat_template", .string(chat))
        let generation = try object("generation_config.json")
        let tokenizer = try object("tokenizer_config.json")
        let eos = generation["eos_token_id"] as? [Any] ?? []
        guard eos.count == 2 else {
            throw BasaltError.modelConfigurationInvalid(path: file.url.path, reason: "expected Muse Glimmer EOS and EOT ids")
        }
        for kind in ["bos", "eos", "pad"] {
            let field = kind + "_token_id"
            let id = try tokenID(text[field], key: field)
            let generated = try tokenID(kind == "eos" ? eos[0] : generation[field], key: field)
            let gguf = kind == "pad" ? "padding_token_id" : field
            try require("tokenizer.ggml." + gguf, .uint(UInt64(id)))
            guard generated == id, let name = tokenizer[kind + "_token"] as? String, tokens[id] == .string(name) else {
                throw BasaltError.modelConfigurationInvalid(path: file.url.path, reason: "inconsistent Muse Glimmer \(field)")
            }
        }
        let end = try tokenID(eos[1], key: "eot_token_id")
        try require("tokenizer.ggml.eot_token_id", .uint(UInt64(end)))
    }

    func sidecar(_ name: String) throws -> URL {
        let url = template.appending(component: name)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw BasaltError.modelConfigurationInvalid(path: file.url.path, reason: "direct Muse Glimmer serving requires the matching \(name) beside the GGUF")
        }
        return url
    }

    func object(_ name: String) throws -> [String: Any] {
        let data = try Data(contentsOf: sidecar(name))
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw BasaltError.modelConfigurationInvalid(path: file.url.path, reason: "invalid \(name)")
        }
        return json
    }

    func tokenID(_ raw: Any?, key: String) throws -> Int {
        guard let number = raw as? NSNumber, case .integer(let id) = JSONNumber(number),
              (0 ..< config.vocabularySize).contains(id) else {
            throw BasaltError.modelConfigurationInvalid(path: file.url.path, reason: "invalid \(key)")
        }
        return id
    }
}

import Foundation

public struct GGUFExportArchitecture: Sendable, Equatable {
    public let hfModelType: String
    public let ggufArch: String
    public let metadata: [(key: String, value: GGUFValue)]

    public init(hfModelType: String, ggufArch: String, metadata: [(key: String, value: GGUFValue)]) {
        self.hfModelType = hfModelType
        self.ggufArch = ggufArch
        self.metadata = metadata
    }

    public static func == (lhs: GGUFExportArchitecture, rhs: GGUFExportArchitecture) -> Bool {
        lhs.hfModelType == rhs.hfModelType && lhs.ggufArch == rhs.ggufArch
            && lhs.metadata.count == rhs.metadata.count
            && zip(lhs.metadata, rhs.metadata).allSatisfy { $0.0.key == $0.1.key && $0.0.value == $0.1.value }
    }
}

public enum GGUFHFNameMapper {
    public static let supportedArchitectures: [String: String] = [
        "qwen2": "qwen2",
        "qwen3": "qwen3",
    ]

    private static let globalMap: [String: String] = [
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    ]

    private static let layerMap: [String: String] = [
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_proj.bias": "attn_q.bias",
        "self_attn.k_proj.bias": "attn_k.bias",
        "self_attn.v_proj.bias": "attn_v.bias",
        "self_attn.o_proj.bias": "attn_output.bias",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
        "mlp.gate_proj.bias": "ffn_gate.bias",
        "mlp.up_proj.bias": "ffn_up.bias",
        "mlp.down_proj.bias": "ffn_down.bias",
    ]

    public static func mapTensorName(_ hfName: String, architecture: String) throws(BasaltError) -> String {
        guard supportedArchitectures.values.contains(architecture) else {
            throw .modelConfigurationInvalid(path: hfName, reason: "unsupported GGUF export architecture '\(architecture)'")
        }
        if let mapped = globalMap[hfName] { return mapped }
        if hfName.hasPrefix("model.layers.") {
            let rest = hfName.dropFirst("model.layers.".count)
            guard let dot = rest.firstIndex(of: "."),
                  let layer = Int(rest[..<dot]), layer >= 0 else {
                throw .modelConfigurationInvalid(path: hfName, reason: "unmapped HF layer tensor '\(hfName)'")
            }
            let suffix = String(rest[rest.index(after: dot)...])
            guard let ggufSuffix = layerMap[suffix] else {
                throw .modelConfigurationInvalid(path: hfName, reason: "unsupported HF tensor '\(hfName)' for GGUF export")
            }
            return "blk.\(layer).\(ggufSuffix)"
        }
        throw .modelConfigurationInvalid(path: hfName, reason: "unsupported HF tensor '\(hfName)' for GGUF export")
    }

    public static func resolveArchitecture(configURL: URL) throws(BasaltError) -> GGUFExportArchitecture {
        guard let data = try? Data(contentsOf: configURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "missing or unreadable config.json for GGUF export")
        }
        let rawType = ((json["model_type"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let ggufArch = supportedArchitectures[rawType] else {
            let allowed = supportedArchitectures.keys.sorted().joined(separator: ", ")
            throw .modelConfigurationInvalid(path: configURL.path, reason: "unsupported model_type '\(rawType)' for GGUF export; supported: \(allowed)")
        }
        var meta: [(key: String, value: GGUFValue)] = []
        let requiredInts: [(String, String)] = [
            ("max_position_embeddings", "\(ggufArch).context_length"),
            ("hidden_size", "\(ggufArch).embedding_length"),
            ("num_hidden_layers", "\(ggufArch).block_count"),
            ("intermediate_size", "\(ggufArch).feed_forward_length"),
            ("num_attention_heads", "\(ggufArch).attention.head_count"),
        ]
        for (srcKey, dstKey) in requiredInts {
            let val = try parseStrictPositiveInt(json[srcKey], key: srcKey, path: configURL.path)
            meta.append((dstKey, .uint(UInt64(val))))
        }
        let kvRaw = json["num_key_value_heads"] ?? json["num_attention_heads"]
        let kvHeads = try parseStrictPositiveInt(kvRaw, key: "num_key_value_heads", path: configURL.path)
        meta.append(("\(ggufArch).attention.head_count_kv", .uint(UInt64(kvHeads))))
        if let rawHD = json["head_dim"] {
            let headDim = try parseStrictPositiveInt(rawHD, key: "head_dim", path: configURL.path)
            meta.append(("\(ggufArch).attention.key_length", .uint(UInt64(headDim))))
            meta.append(("\(ggufArch).attention.value_length", .uint(UInt64(headDim))))
        }
        let eps = try parseRequiredFinitePositiveFloat32(json["rms_norm_eps"], key: "rms_norm_eps", path: configURL.path)
        meta.append(("\(ggufArch).attention.layer_norm_rms_epsilon", .float(Double(eps))))
        if let rawTheta = json["rope_theta"] {
            let theta = try parseRequiredFinitePositiveFloat32(rawTheta, key: "rope_theta", path: configURL.path)
            meta.append(("\(ggufArch).rope.freq_base", .float(Double(theta))))
        }
        return GGUFExportArchitecture(hfModelType: rawType, ggufArch: ggufArch, metadata: meta)
    }

    public static func fileType(emittedTypes: [GGMLType]) -> UInt32 {
        let quantized = emittedTypes.filter { $0.block.elements > 1 }
        guard !quantized.isEmpty else {
            return emittedTypes.contains(.f16) ? 1 : 0
        }
        let unique = Set(quantized)
        if unique == [.q8_0] { return 7 }
        if unique == [.q6K] { return 18 }
        if unique == [.iq4XS] { return 30 }
        if unique.isSubset(of: [.q4K, .q6K]), unique.contains(.q4K) { return 15 }
        if unique.isSubset(of: [.q5K, .q6K]), unique.contains(.q5K) { return 17 }
        return 1
    }

    static func parseStrictBool(_ raw: Any?) -> Bool? {
        guard let num = raw as? NSNumber, CFGetTypeID(num) == CFBooleanGetTypeID() else { return nil }
        return num.boolValue
    }

    static func parseStrictPositiveInt(_ raw: Any?, key: String, path: String) throws(BasaltError) -> Int {
        guard let value = try parseStrictNonNegativeInt(raw), value > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF export requires positive integer '\(key)' in config.json")
        }
        return value
    }

    static func parseStrictNonNegativeInt(_ raw: Any?) throws(BasaltError) -> Int? {
        guard let num = raw as? NSNumber else { return nil }
        if CFGetTypeID(num) == CFBooleanGetTypeID() || CFNumberIsFloatType(num) { return nil }
        let dec = NSDecimalNumber(decimal: num.decimalValue)
        let intVal = dec.intValue
        guard dec.compare(NSDecimalNumber(value: intVal)) == .orderedSame, intVal >= 0 else { return nil }
        return intVal
    }

    private static func parseRequiredFinitePositiveFloat32(_ raw: Any?, key: String, path: String) throws(BasaltError) -> Float {
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF export requires positive finite Float32 '\(key)' in config.json")
        }
        let f32 = Float(num.doubleValue)
        guard f32.isFinite, f32 > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF export requires positive finite Float32 '\(key)' in config.json")
        }
        return f32
    }
}

import BasaltCore
import Foundation
import MLX

public enum TitansInferenceMemoryWrapper {
    public static let wrapperArchitectures: Set<String> = [
        "inferencememorywrapper", "titansmacforcausallm", "titansmemorywrapper",
    ]

    private static let wrapperConfigKeys: Set<String> = [
        "memory_config", "titans_config", "neural_memory_config", "titans_variant",
        "mac_segment_len", "memory_depth", "num_persistent_tokens", "persistent_memory_len",
    ]

    private static let wrapperTensorMarkers: [String] = [
        "base_model.", "wrapped_model.", ".neural_memory.", ".long_term_memory.",
        ".memory_module.", ".mac_memory.", "memory_modules.", "neural_memories.",
        "persistent_memory.", ".mac_ctx_proj.",
    ]

    public static func isWrapperConfig(_ json: [String: Any]) -> Bool {
        if let architectures = json["architectures"] as? [String],
           architectures.contains(where: { wrapperArchitectures.contains($0.lowercased()) })
        {
            return true
        }
        guard let modelType = (json["model_type"] as? String)?.lowercased(),
              modelType == "llama" || modelType == "llama3"
        else {
            return false
        }
        return json.keys.contains(where: { wrapperConfigKeys.contains($0) })
    }

    public static func isWrapperConfig(_ json: [String: Any], tensorKeys: some Collection<String>) -> Bool {
        if isWrapperConfig(json) { return true }
        guard let modelType = (json["model_type"] as? String)?.lowercased(),
              modelType == "llama" || modelType == "llama3"
        else {
            return false
        }
        return tensorKeys.contains { key in wrapperTensorMarkers.contains { key.contains($0) } }
    }

    public static func normalizedConfigData(from data: Data) throws -> Data {
        guard var json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw BasaltError.modelConfigurationInvalid(path: "titans_mac", reason: "Expected JSON object for InferenceMemoryWrapper config")
        }
        if let nested = (json["memory_config"] as? [String: Any]) ?? (json["titans_config"] as? [String: Any]) {
            mergeNestedMemoryConfig(nested, into: &json)
        }
        if json["chunk_size"] == nil, let seg = json["segment_len"] ?? json["mac_segment_len"] { json["chunk_size"] = seg }
        if json["num_persistent_tokens"] == nil, let persistent = json["persistent_memory_len"] { json["num_persistent_tokens"] = persistent }
        if json["base_lr"] == nil && json["memory_lr"] == nil, let surpriseLR = json["surprise_lr"] { json["base_lr"] = surpriseLR }
        json["model_type"] = "titans_mac"
        if json["titans_variant"] == nil && json["variant"] == nil { json["titans_variant"] = "mac" }
        return try JSONSerialization.data(withJSONObject: json)
    }

    public static func remapWeights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var counts: [String: Int] = [:]
        for rawKey in weights.keys where !rawKey.contains("rotary_emb.inv_freq") {
            counts[remapKey(rawKey), default: 0] += 1
        }
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for rawKey in weights.keys.sorted() {
            guard let value = weights[rawKey], !rawKey.contains("rotary_emb.inv_freq") else { continue }
            let mapped = remapKey(rawKey)
            if (counts[mapped] ?? 0) > 1 {
                out["__titans_alias_collision__.\(rawKey)"] = value
            } else {
                out[mapped] = value
            }
        }
        return out
    }

    static func detectCanonicalCollisions(
        in rawKeys: some Collection<String>,
        config: TitansConfiguration,
        isWrapper: Bool
    ) -> [String] {
        var counts: [String: Int] = [:]
        for rawKey in rawKeys where !rawKey.contains("rotary_emb.inv_freq") {
            let remapped = isWrapper ? remapKey(rawKey) : rawKey
            guard let canonical = TitansCheckpoint.canonicalKeyForPreflight(remapped, config: config) else { continue }
            counts[canonical, default: 0] += 1
        }
        return counts.filter { $0.value > 1 }.map(\.key).sorted()
    }
}

extension TitansInferenceMemoryWrapper {
    private static let backbonePrefixes = ["base_model.", "wrapped_model.", "backbone.", "llm."]
    private static let layerModulePrefixes: [(raw: String, targetSuffix: String)] = [
        ("memory_modules.", ".memory."), ("neural_memories.", ".memory."),
        ("memories.", ".memory."), ("model.memory_layers.", ".memory."),
        ("mac_ctx_projs.", ".mac_ctx_proj."), ("memory_projs.", ".mac_ctx_proj."),
    ]

    private static let infixAliases: [(String, String)] = [
        (".neural_memory.", ".memory."), (".long_term_memory.", ".memory."),
        (".memory_module.", ".memory."), (".mac_memory.", ".memory."),
        (".memory_proj.", ".mac_ctx_proj."), (".mem_ctx_proj.", ".mac_ctx_proj."),
        (".context_proj.", ".mac_ctx_proj."), (".mac_proj.", ".mac_ctx_proj."),
        (".memory.to_q.", ".memory.q_proj."), (".memory.to_k.", ".memory.k_proj."),
        (".memory.to_v.", ".memory.v_proj."), (".memory.to_out.", ".memory.o_proj."),
        (".memory.out_proj.", ".memory.o_proj."), (".memory.to_decay.", ".memory.alpha_proj."),
        (".memory.decay_proj.", ".memory.alpha_proj."), (".memory.forget_proj.", ".memory.alpha_proj."),
        (".memory.to_momentum.", ".memory.eta_proj."), (".memory.momentum_proj.", ".memory.eta_proj."),
        (".memory.to_lr.", ".memory.theta_proj."), (".memory.lr_proj.", ".memory.theta_proj."),
        (".memory.surprise_proj.", ".memory.theta_proj."), (".memory.memory_norm.", ".memory.mem_norm."),
        (".memory.norm.", ".memory.mem_norm."), (".memory.conv_q.", ".memory.q_conv."),
        (".memory.conv_k.", ".memory.k_conv."), (".memory.conv_v.", ".memory.v_conv."),
        (".memory.q_conv1d.", ".memory.q_conv."), (".memory.k_conv1d.", ".memory.k_conv."),
        (".memory.v_conv1d.", ".memory.v_conv."), (".memory.persistent_tokens", ".self_attn.persistent_tokens"),
    ]

    private static let suffixAliases: [(String, String)] = [
        (".persistent_memory", ".self_attn.persistent_tokens"),
        (".memory.memory_mlp.0.weight", ".memory.w1_init"), (".memory.memory_mlp.0.bias", ".memory.b1_init"),
        (".memory.memory_mlp.2.weight", ".memory.w2_init"), (".memory.memory_mlp.2.bias", ".memory.b2_init"),
        (".memory.mlp.0.weight", ".memory.w1_init"), (".memory.mlp.0.bias", ".memory.b1_init"),
        (".memory.mlp.2.weight", ".memory.w2_init"), (".memory.mlp.2.bias", ".memory.b2_init"),
        (".memory.W1", ".memory.w1_init"), (".memory.w1", ".memory.w1_init"), (".memory.b1", ".memory.b1_init"),
        (".memory.W2", ".memory.w2_init"), (".memory.w2", ".memory.w2_init"), (".memory.b2", ".memory.b2_init"),
        (".q_conv.weight", ".q_conv.conv.weight"), (".q_conv.bias", ".q_conv.conv.bias"),
        (".k_conv.weight", ".k_conv.conv.weight"), (".k_conv.bias", ".k_conv.conv.bias"),
        (".v_conv.weight", ".v_conv.conv.weight"), (".v_conv.bias", ".v_conv.conv.bias"),
    ]

    private static func mergeNestedMemoryConfig(_ nested: [String: Any], into json: inout [String: Any]) {
        let fieldMap: [(String, String)] = [
            ("memory_depth", "memory_depth"), ("memory_layers", "memory_depth"),
            ("memory_hidden_multiplier", "memory_hidden_multiplier"),
            ("num_persistent_tokens", "num_persistent_tokens"), ("persistent_memory_len", "num_persistent_tokens"),
            ("chunk_size", "chunk_size"), ("segment_len", "chunk_size"),
            ("window_size", "window_size"), ("sliding_window", "window_size"),
            ("conv_kernel", "conv_kernel"), ("base_lr", "base_lr"), ("memory_lr", "base_lr"),
            ("titans_variant", "titans_variant"), ("variant", "titans_variant"),
        ]
        for (src, dst) in fieldMap where json[dst] == nil {
            if let value = nested[src] { json[dst] = value }
        }
    }

    static func remapKeyForPreflight(_ raw: String) -> String {
        remapKey(raw)
    }

    private static func remapKey(_ raw: String) -> String {
        var key = stripBackbonePrefix(raw)
        if let remappedLayer = remapIndexedTopLevelKey(key) { key = remappedLayer }
        for (from, to) in infixAliases where key.contains(from) {
            key = key.replacingOccurrences(of: from, with: to)
        }
        for (from, to) in suffixAliases where key.hasSuffix(from) {
            key = String(key.dropLast(from.count)) + to
            break
        }
        return key
    }

    private static func stripBackbonePrefix(_ raw: String) -> String {
        var key = raw.hasPrefix("model.base_model.") ? String(raw.dropFirst("model.base_model.".count)) : raw
        for prefix in backbonePrefixes where key.hasPrefix(prefix) {
            key = String(key.dropFirst(prefix.count))
            break
        }
        return key
    }

    private static func remapIndexedTopLevelKey(_ key: String) -> String? {
        if key.hasPrefix("persistent_memory.") {
            let tail = key.dropFirst("persistent_memory.".count)
            let layerIdx = tail.split(separator: ".", maxSplits: 1).first ?? tail
            if Int(layerIdx) != nil { return "model.layers.\(layerIdx).self_attn.persistent_tokens" }
        }
        for (prefix, targetSuffix) in layerModulePrefixes where key.hasPrefix(prefix) {
            let parts = key.dropFirst(prefix.count).split(separator: ".", maxSplits: 1)
            if parts.count == 2, Int(parts[0]) != nil {
                return "model.layers.\(parts[0])\(targetSuffix)\(parts[1])"
            }
        }
        return nil
    }
}

extension TitansModel {
    public convenience init(wrapperConfigurationData data: Data) throws {
        try self.init(configurationData: try TitansInferenceMemoryWrapper.normalizedConfigData(from: data))
        self.isInferenceMemoryWrapper = true
    }

    public func sanitizeInferenceMemoryWrapper(weights: [String: MLXArray]) -> [String: MLXArray] {
        sanitize(weights: TitansInferenceMemoryWrapper.remapWeights(weights))
    }

    package var usesDeterministicBackboneOnlyWrapper: Bool {
        model.layers.first?.deterministicBackboneOnly == true
    }

    package func validateNoAliasCollisions(rawKeys: some Collection<String>) throws(BasaltError) {
        let collisions = TitansInferenceMemoryWrapper.detectCanonicalCollisions(
            in: rawKeys,
            config: configuration,
            isWrapper: isInferenceMemoryWrapper
        )
        guard collisions.isEmpty else {
            let preview = collisions.prefix(4).joined(separator: ", ")
            throw .modelConfigurationInvalid(
                path: "titans_mac",
                reason: "Conflicting canonical weight keys in checkpoint: \(preview)"
            )
        }
    }

    package func validateWrapperMemoryCoverage(rawKeys: some Collection<String>) throws(BasaltError) {
        try validateNoAliasCollisions(rawKeys: rawKeys)
        guard isInferenceMemoryWrapper else { return }
        let mappedKeys = Set(rawKeys.compactMap { rawKey -> String? in
            guard !rawKey.contains("rotary_emb.inv_freq") else { return nil }
            let remapped = TitansInferenceMemoryWrapper.remapKeyForPreflight(rawKey)
            return TitansCheckpoint.canonicalKeyForPreflight(remapped, config: configuration)
        })
        let expected = expectedWrapperMemoryKeys()
        let present = expected.intersection(mappedKeys)
        if !present.isEmpty && present.count < expected.count {
            let missing = expected.subtracting(present).sorted().prefix(4).joined(separator: ", ")
            throw .modelConfigurationInvalid(
                path: "titans_mac",
                reason: "Partial Titans wrapper memory coverage (\(present.count)/\(expected.count)); missing: \(missing)"
            )
        }
    }

    func sanitizeWrapperIfNeeded(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        let collisions = Set(
            TitansInferenceMemoryWrapper.detectCanonicalCollisions(
                in: weights.keys,
                config: configuration,
                isWrapper: isInferenceMemoryWrapper
            )
        )
        if !collisions.isEmpty {
            var out: [String: MLXArray] = [:]
            out.reserveCapacity(weights.count)
            for rawKey in weights.keys.sorted() {
                guard let value = weights[rawKey], !rawKey.contains("rotary_emb.inv_freq") else { continue }
                let remapped = isInferenceMemoryWrapper ? TitansInferenceMemoryWrapper.remapKeyForPreflight(rawKey) : rawKey
                guard let canonical = TitansCheckpoint.canonicalKeyForPreflight(remapped, config: configuration) else { continue }
                out[collisions.contains(canonical) ? "__titans_alias_collision__.\(rawKey)" : canonical] = value
            }
            return out
        }
        let remapped = isInferenceMemoryWrapper ? TitansInferenceMemoryWrapper.remapWeights(weights) : weights
        var mapped = TitansCheckpoint.sanitize(remapped, config: configuration)
        guard isInferenceMemoryWrapper else { return mapped }
        let expected = expectedWrapperMemoryKeys()
        let present = expected.intersection(mapped.keys)
        if present.isEmpty {
            setDeterministicBackboneOnlyWrapper(true)
            for (key, value) in parameters().flattened() where expected.contains(key) {
                mapped[key] = MLXArray.zeros(value.shape, dtype: value.dtype)
            }
            return mapped
        }
        setDeterministicBackboneOnlyWrapper(false)
        return mapped
    }

    private func expectedWrapperMemoryKeys() -> Set<String> {
        Set(parameters().flattened().map(\.0).filter(Self.isWrapperMemoryParameter))
    }

    private func setDeterministicBackboneOnlyWrapper(_ enabled: Bool) {
        for layer in model.layers {
            layer.deterministicBackboneOnly = enabled
            layer.selfAttn.skipPersistentTokens = enabled
        }
        invalidateCompiledTraces()
    }

    private static func isWrapperMemoryParameter(_ key: String) -> Bool {
        key.contains(".memory.") || key.contains(".mac_ctx_proj.") || key.hasSuffix(".self_attn.persistent_tokens")
    }
}

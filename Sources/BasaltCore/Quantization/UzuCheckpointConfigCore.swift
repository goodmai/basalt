import Foundation

public struct UzuGenerationConfig: Sendable, Codable, Equatable {
    public let stopTokenIds: [Int]
    public let temperature: Double?
    public let topK: Int?
    public let topP: Double?
    public let minP: Double?

    enum CodingKeys: String, CodingKey {
        case temperature
        case stopTokenIds = "stop_token_ids"
        case topK = "top_k"
        case topP = "top_p"
        case minP = "min_p"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        stopTokenIds = try c.decodeIfPresent([Int].self, forKey: .stopTokenIds) ?? []
        temperature = try c.decodeIfPresent(Double.self, forKey: .temperature)
        topK = try c.decodeIfPresent(Int.self, forKey: .topK)
        topP = try c.decodeIfPresent(Double.self, forKey: .topP)
        minP = try c.decodeIfPresent(Double.self, forKey: .minP)
    }
}

public struct UzuEmbeddingConfig: Sendable, Codable, Equatable {
    public let type: String?
    public let inputScale: Double?
    public let logitSoftCap: Double?
    public let logitScale: Double?

    enum CodingKeys: String, CodingKey {
        case type
        case inputScale = "input_scale"
        case logitSoftCap = "logit_soft_cap"
        case logitScale = "logit_scale"
    }

    public var isTied: Bool {
        type == "TiedEmbeddingConfig"
    }
}

public struct UzuLayerRawConfig: Sendable, Codable, Equatable {
    public let hiddenDim: Int?
    public let kvSourceLayerIndex: Int?
    public let numHeads: Int?
    public let numGroups: Int?
    public let headDim: Int?
    public let rmsNormEps: Double?
    public let ropeTheta: Double?

    private enum CodingKeys: String, CodingKey {
        case mixer
        case hiddenDim = "hidden_dim"
        case kvSourceLayerIndex = "kv_source_layer_index"
        case ropeConfig = "rope_config"
    }

    private enum SublayerKeys: String, CodingKey {
        case preNormConfig = "pre_norm_config"
        case bodyConfig = "body_config"
    }

    private enum BodyKeys: String, CodingKey {
        case numHeads = "num_heads"
        case numGroups = "num_groups"
        case headDim = "head_dim"
    }

    private enum NormKeys: String, CodingKey {
        case epsilon
    }

    private enum RopeKeys: String, CodingKey {
        case ropeTheta = "rope_theta"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenDim = try c.decodeIfPresent(Int.self, forKey: .hiddenDim)
        kvSourceLayerIndex = try c.decodeIfPresent(Int.self, forKey: .kvSourceLayerIndex)
        if c.contains(.mixer), let mixer = try? c.nestedContainer(keyedBy: SublayerKeys.self, forKey: .mixer) {
            let body = try? mixer.nestedContainer(keyedBy: BodyKeys.self, forKey: .bodyConfig)
            numHeads = try body?.decodeIfPresent(Int.self, forKey: .numHeads)
            numGroups = try body?.decodeIfPresent(Int.self, forKey: .numGroups)
            headDim = try body?.decodeIfPresent(Int.self, forKey: .headDim)
            let norm = try? mixer.nestedContainer(keyedBy: NormKeys.self, forKey: .preNormConfig)
            rmsNormEps = try norm?.decodeIfPresent(Double.self, forKey: .epsilon)
        } else {
            numHeads = nil
            numGroups = nil
            headDim = nil
            rmsNormEps = nil
        }
        if c.contains(.ropeConfig), let rope = try? c.nestedContainer(keyedBy: RopeKeys.self, forKey: .ropeConfig) {
            ropeTheta = try rope.decodeIfPresent(Double.self, forKey: .ropeTheta)
        } else {
            ropeTheta = nil
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(hiddenDim, forKey: .hiddenDim)
        try c.encodeIfPresent(kvSourceLayerIndex, forKey: .kvSourceLayerIndex)
    }
}

public struct UzuTransformerConfig: Sendable, Codable, Equatable {
    public let layerConfigs: [UzuLayerRawConfig]
    public let modelDim: Int
    public let hiddenDim: Int
    public let layerOrder: [Int]?

    enum CodingKeys: String, CodingKey {
        case layerConfigs = "layer_configs"
        case modelDim = "model_dim"
        case hiddenDim = "hidden_dim"
        case layerOrder = "layer_order"
    }
}

public struct UzuDecoderConfig: Sendable, Codable, Equatable {
    public let embeddingConfig: UzuEmbeddingConfig
    public let transformerConfig: UzuTransformerConfig
    public let vocabSize: Int

    enum CodingKeys: String, CodingKey {
        case embeddingConfig = "embedding_config"
        case transformerConfig = "transformer_config"
        case vocabSize = "vocab_size"
    }
}

public struct UzuLanguageModelConfig: Sendable, Codable, Equatable {
    public let type: String?
    public let decoderConfig: UzuDecoderConfig
    public let generationConfig: UzuGenerationConfig?

    enum CodingKeys: String, CodingKey {
        case type
        case decoderConfig = "decoder_config"
        case generationConfig = "generation_config"
    }
}

public enum UzuCheckpointConfigDetector {
    private static let modelConfigTypes: Set<String> = [
        "LanguageModelConfig",
        "ClassifierModelConfig",
        "DecisionModelConfig",
        "TTSModelConfig",
    ]

    public static func configFileURL(in directory: URL) -> URL? {
        for name in ["model_config.json", "config.json"] {
            let candidate = directory.appending(component: name)
            if FileManager.default.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        return nil
    }

    public static func isUzuConfig(_ json: [String: Any]) -> Bool {
        if let typeName = json["type"] as? String, modelConfigTypes.contains(typeName) {
            return true
        }
        if let decoder = json["decoder_config"] as? [String: Any],
           decoder["transformer_config"] is [String: Any] {
            return true
        }
        return false
    }

    public static func containedFileURL(_ file: URL, inside directory: URL) -> URL? {
        let root = directory.resolvingSymlinksInPath().standardizedFileURL.path
        let prefix = root.hasSuffix("/") ? root : root + "/"
        let resolved = file.resolvingSymlinksInPath().standardizedFileURL
        guard resolved.path == root || resolved.path.hasPrefix(prefix) else { return nil }
        return resolved
    }

    public static func readContainedJSONData(at file: URL, inside directory: URL, maxBytes: Int = 64_000_000) -> Data? {
        guard let resolved = containedFileURL(file, inside: directory),
              let attrs = try? FileManager.default.attributesOfItem(atPath: resolved.resolvingSymlinksInPath().path),
              let size = (attrs[.size] as? NSNumber)?.intValue,
              size > 0, size <= maxBytes else {
            return nil
        }
        return try? Data(contentsOf: resolved)
    }

    public static func parseLanguageModelConfig(at directory: URL) throws(BasaltError) -> UzuLanguageModelConfig {
        guard let url = configFileURL(in: directory),
              let data = readContainedJSONData(at: url, inside: directory) else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "missing Uzu model_config.json or config.json")
        }
        do {
            return try JSONDecoder().decode(UzuLanguageModelConfig.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: "invalid Uzu LanguageModelConfig: \(error.localizedDescription)")
        }
    }

    public static func parseMetadataSpecs(_ metadata: [String: String]) throws(BasaltError) -> [String: UzuWeightMatrixSpec] {
        var specs: [String: UzuWeightMatrixSpec] = [:]
        let decoder = JSONDecoder()
        for key in metadata.keys.sorted() where key == "spec" || key.hasSuffix(".spec") {
            guard let rawValue = metadata[key],
                  let jsonData = rawValue.data(using: .utf8) else { continue }
            do {
                let parsed = try decoder.decode(UzuWeightMatrixSpec.self, from: jsonData)
                let prefix = key == "spec" ? "" : String(key.dropLast(".spec".count))
                specs[prefix] = parsed
            } catch {
                throw .modelConfigurationInvalid(
                    path: key,
                    reason: "invalid Uzu weight spec '\(key)': \(error.localizedDescription)")
            }
        }
        return specs
    }

    public static func synthesizeHFConfig(
        from config: UzuLanguageModelConfig,
        dtypeName: String
    ) -> [String: Any] {
        let tfm = config.decoderConfig.transformerConfig
        let firstLayer = tfm.layerConfigs.first
        let heads = firstLayer?.numHeads ?? max(1, tfm.modelDim / max(1, firstLayer?.headDim ?? 64))
        let kvHeads = firstLayer?.numGroups ?? heads
        let headDim = firstLayer?.headDim ?? max(1, tfm.modelDim / max(1, heads))
        var out: [String: Any] = [
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": config.decoderConfig.vocabSize,
            "hidden_size": tfm.modelDim,
            "intermediate_size": tfm.hiddenDim,
            "num_hidden_layers": tfm.layerOrder?.count ?? tfm.layerConfigs.count,
            "num_attention_heads": heads,
            "num_key_value_heads": kvHeads,
            "head_dim": headDim,
            "rms_norm_eps": firstLayer?.rmsNormEps ?? 1e-6,
            "rope_theta": firstLayer?.ropeTheta ?? 10_000.0,
            "tie_word_embeddings": config.decoderConfig.embeddingConfig.isTied,
            "torch_dtype": dtypeName,
        ]
        if let eos = config.generationConfig?.stopTokenIds, !eos.isEmpty {
            out["eos_token_id"] = eos.count == 1 ? eos[0] : eos
        }
        return out
    }
}

public struct UzuUnreadTensorsReport: Sendable, Equatable {
    public let availableKeys: Set<String>
    public let consumedKeys: Set<String>
    public let expectedKeys: Set<String>
    public let unreadKeys: [String]
    public let missingKeys: [String]

    public var isClean: Bool {
        unreadKeys.isEmpty && missingKeys.isEmpty
    }
}

public enum UzuUnreadTensorsAudit {
    public static func audit(
        availableKeys: Set<String>,
        consumedKeys: Set<String>,
        expectedKeys: Set<String> = []
    ) -> UzuUnreadTensorsReport {
        let unread = availableKeys.subtracting(consumedKeys).sorted()
        let missing = expectedKeys.subtracting(availableKeys).sorted()
        return UzuUnreadTensorsReport(
            availableKeys: availableKeys,
            consumedKeys: consumedKeys,
            expectedKeys: expectedKeys,
            unreadKeys: unread,
            missingKeys: missing)
    }

    @discardableResult
    public static func verify(
        availableKeys: Set<String>,
        consumedKeys: Set<String>,
        expectedKeys: Set<String> = [],
        environment: BasaltEnvironment = .live,
        contextPath: String = "model.safetensors"
    ) throws(BasaltError) -> UzuUnreadTensorsReport {
        let report = audit(availableKeys: availableKeys, consumedKeys: consumedKeys, expectedKeys: expectedKeys)
        if !report.missingKeys.isEmpty {
            let sample = report.missingKeys.prefix(8).joined(separator: ", ")
            throw .modelConfigurationInvalid(
                path: contextPath,
                reason: "Missing required tensors (\(report.missingKeys.count)): \(sample)")
        }
        if !report.unreadKeys.isEmpty, environment.strictUnreadCheck {
            let sample = report.unreadKeys.prefix(8).joined(separator: ", ")
            throw .modelConfigurationInvalid(
                path: contextPath,
                reason: "Unread tensors (\(report.unreadKeys.count)): \(sample)")
        }
        return report
    }
}

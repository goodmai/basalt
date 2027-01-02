import Foundation

public enum AldersonStage: String, CaseIterable, Sendable, Codable, Equatable {
    case recon
    case initialAccess = "initial_access"
    case execution
    case persistence
    case privEsc = "priv_esc"
    case credentialAccess = "credential_access"
    case lateralMovement = "lateral_movement"
    case exfiltration
}

public enum AldersonTier: String, Sendable, Codable, Equatable {
    case allow
    case verify
    case incidentPage = "incident_page"
    case autoBlock = "auto_block"
}

public struct AldersonScoreLogits: Sendable, Codable, Equatable {
    public let prefilterScore: Float?
    public let baseLogit: Float
    public let eventLogit: Float
    public let entityLogit: Float

    public init(prefilterScore: Float?, baseLogit: Float, eventLogit: Float, entityLogit: Float) {
        self.prefilterScore = prefilterScore
        self.baseLogit = baseLogit
        self.eventLogit = eventLogit
        self.entityLogit = entityLogit
    }
}

public struct AldersonScoreDiagnostics: Sendable, Codable, Equatable {
    public let stageProbabilities: [String: Float]
    public let surpriseNorm: [Float]
    public let activeStages: [String]
    public let bypassedByPrefilter: Bool

    public init(
        stageProbabilities: [String: Float],
        surpriseNorm: [Float],
        activeStages: [String],
        bypassedByPrefilter: Bool
    ) {
        self.stageProbabilities = stageProbabilities
        self.surpriseNorm = surpriseNorm
        self.activeStages = activeStages
        self.bypassedByPrefilter = bypassedByPrefilter
    }
}

public struct AldersonScoreResult: Sendable, Codable, Equatable {
    public let entityId: String
    public let surface: String
    public let tier: AldersonTier
    public let logits: AldersonScoreLogits
    public let diagnostics: AldersonScoreDiagnostics

    public var prefilterScore: Float? { logits.prefilterScore }
    public var baseLogit: Float { logits.baseLogit }
    public var eventLogit: Float { logits.eventLogit }
    public var entityLogit: Float { logits.entityLogit }
    public var stageProbabilities: [String: Float] { diagnostics.stageProbabilities }
    public var surpriseNorm: [Float] { diagnostics.surpriseNorm }
    public var activeStages: [String] { diagnostics.activeStages }
    public var bypassedByPrefilter: Bool { diagnostics.bypassedByPrefilter }

    public init(
        entityId: String,
        surface: String,
        tier: AldersonTier,
        logits: AldersonScoreLogits,
        diagnostics: AldersonScoreDiagnostics
    ) {
        self.entityId = entityId
        self.surface = surface
        self.tier = tier
        self.logits = logits
        self.diagnostics = diagnostics
    }
}

public struct AldersonManifest: Codable, Sendable, Equatable {
    public let schemaVersion: String?
    public let version: String?
    public let embedDim: Int?
    public let ctxDim: Int?
    public let numHeads: Int?
    public let headStateDim: Int?
    public let maxLength: Int?
    public let defaultThreshold: Float?
    public let inlineThreshold: Float?
    public let inlineNeuralBlockThreshold: Float?
    public let inlineNeuralSoloThreshold: Float?
    public let stage1Prefilter: String?
    public let prefilterSafeThreshold: Float?
    public let prefilterConcordanceThreshold: Float?
    public let tokenizer: String?
    public let sha256: [String: String]?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case version
        case embedDim = "embed_dim"
        case ctxDim = "ctx_dim"
        case numHeads = "num_heads"
        case headStateDim = "head_state_dim"
        case maxLength = "max_length"
        case defaultThreshold = "default_threshold"
        case inlineThreshold = "inline_threshold"
        case inlineNeuralBlockThreshold = "inline_neural_block_threshold"
        case inlineNeuralSoloThreshold = "inline_neural_solo_threshold"
        case stage1Prefilter = "stage1_prefilter"
        case prefilterSafeThreshold = "prefilter_safe_threshold"
        case prefilterConcordanceThreshold = "prefilter_concordance_threshold"
        case tokenizer
        case sha256
    }
}

public struct AldersonConfiguration: Codable, Sendable, Equatable {
    public static let modelType = "alderson"
    public static let supportedModelTypes: [String] = ["alderson", "alderson_v3", "alderson-v3"]

    public var modelType: String = AldersonConfiguration.modelType
    public var version: String = "3.0.0"
    public var vocabSize: Int = 50_368
    public var hiddenSize: Int = 256
    public var intermediateSize: Int = 384
    public var numAttentionHeads: Int = 4
    public var headDim: Int = 64
    public var numUpperLayers: Int = 3
    public var spanStride: Int = 4
    public var ropeTheta: Float = 160_000.0
    public var normEps: Float = 1e-5
    public var maxLength: Int = 256
    public var attnPoolDim: Int = 128
    public var headDeltaDim: Int = 64
    public var ctxDim: Int = 28
    public var stateHeads: Int = 4
    public var assocKeyDim: Int = 16
    public var assocValueDim: Int = 13
    public var registerSlots: Int = 24
    public var filmHiddenSize: Int = 128
    public var preEventHiddenSize: Int = 96
    public var fuseHidden1: Int = 224
    public var fuseHidden2: Int = 128
    public var numStages: Int = 8
    public var defaultThreshold: Float = 0.0
    public var inlineThreshold: Float = -0.063
    public var inlineNeuralBlockThreshold: Float = 4.4
    public var inlineNeuralSoloThreshold: Float = 5.1
    public var prefilterSafeThreshold: Float = -1.65
    public var prefilterConcordanceThreshold: Float = 2.0
    public var stageProbThreshold: Float = 0.45

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", version
        case vocabSize = "vocab_size", hiddenSize = "hidden_size", intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads", headDim = "head_dim"
        case numUpperLayers = "num_upper_layers", spanStride = "span_stride"
        case ropeTheta = "rope_theta", normEps = "norm_eps", maxLength = "max_length"
        case attnPoolDim = "attn_pool_dim", headDeltaDim = "head_delta_dim"
        case ctxDim = "ctx_dim", stateHeads = "state_heads"
        case assocKeyDim = "assoc_key_dim", assocValueDim = "assoc_value_dim", registerSlots = "register_slots"
        case filmHiddenSize = "film_hidden_size", preEventHiddenSize = "pre_event_hidden_size"
        case fuseHidden1 = "fuse_hidden_1", fuseHidden2 = "fuse_hidden_2", numStages = "num_stages"
        case defaultThreshold = "default_threshold", inlineThreshold = "inline_threshold"
        case inlineNeuralBlockThreshold = "inline_neural_block_threshold"
        case inlineNeuralSoloThreshold = "inline_neural_solo_threshold"
        case prefilterSafeThreshold = "prefilter_safe_threshold"
        case prefilterConcordanceThreshold = "prefilter_concordance_threshold"
        case stageProbThreshold = "stage_prob_threshold"
    }

    public init() {}

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        try decodeEncoderFields(from: c)
        try decodeStateFields(from: c)
        try decodeThresholdFields(from: c)
    }

    public var assocMatrixSize: Int { assocKeyDim * assocValueDim }
    public var stateHeadDim: Int { assocMatrixSize + 2 * registerSlots }
    public var stepInputDim: Int { hiddenSize + ctxDim + 1 }
    public var fuseInputDim: Int {
        stepInputDim + stateHeads * assocValueDim + stateHeads * 2 * registerSlots + stateHeads
    }
}

private extension AldersonConfiguration {
    mutating func decodeEncoderFields(from c: KeyedDecodingContainer<CodingKeys>) throws {
        if let v = try c.decodeIfPresent(String.self, forKey: .modelType) { modelType = v }
        if let v = try c.decodeIfPresent(String.self, forKey: .version) { version = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .vocabSize) { vocabSize = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) { hiddenSize = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) { intermediateSize = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) { numAttentionHeads = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .headDim) { headDim = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .numUpperLayers) { numUpperLayers = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .spanStride) { spanStride = v }
        if let v = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) { ropeTheta = v }
        if let v = try c.decodeIfPresent(Float.self, forKey: .normEps) { normEps = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .maxLength) { maxLength = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .attnPoolDim) { attnPoolDim = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .headDeltaDim) { headDeltaDim = v }
    }

    mutating func decodeStateFields(from c: KeyedDecodingContainer<CodingKeys>) throws {
        if let v = try c.decodeIfPresent(Int.self, forKey: .ctxDim) { ctxDim = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .stateHeads) { stateHeads = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .assocKeyDim) { assocKeyDim = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .assocValueDim) { assocValueDim = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .registerSlots) { registerSlots = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .filmHiddenSize) { filmHiddenSize = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .preEventHiddenSize) { preEventHiddenSize = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .fuseHidden1) { fuseHidden1 = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .fuseHidden2) { fuseHidden2 = v }
        if let v = try c.decodeIfPresent(Int.self, forKey: .numStages) { numStages = v }
    }

    mutating func decodeThresholdFields(from c: KeyedDecodingContainer<CodingKeys>) throws {
        if let v = try c.decodeIfPresent(Float.self, forKey: .defaultThreshold) { defaultThreshold = v }
        if let v = try c.decodeIfPresent(Float.self, forKey: .inlineThreshold) { inlineThreshold = v }
        if let v = try c.decodeIfPresent(Float.self, forKey: .inlineNeuralBlockThreshold) { inlineNeuralBlockThreshold = v }
        if let v = try c.decodeIfPresent(Float.self, forKey: .inlineNeuralSoloThreshold) { inlineNeuralSoloThreshold = v }
        if let v = try c.decodeIfPresent(Float.self, forKey: .prefilterSafeThreshold) { prefilterSafeThreshold = v }
        if let v = try c.decodeIfPresent(Float.self, forKey: .prefilterConcordanceThreshold) { prefilterConcordanceThreshold = v }
        if let v = try c.decodeIfPresent(Float.self, forKey: .stageProbThreshold) { stageProbThreshold = v }
    }
}

public extension AldersonConfiguration {
    static func describes(_ json: [String: Any]) -> Bool {
        guard let raw = (json["model_type"] as? String)?.lowercased() else { return false }
        return supportedModelTypes.contains(raw)
    }

    static func isUpstreamDirectory(_ directory: URL) -> Bool {
        if verifiedInputURL(directory.appending(component: "alderson-v3.safetensors"), under: directory) != nil {
            return true
        }
        guard let manifestURL = resolveManifestURL(in: directory),
              let data = try? HubPathContainment.readContainedFile(manifestURL, under: directory),
              let manifest = try? JSONDecoder().decode(AldersonManifest.self, from: data),
              let schema = manifest.schemaVersion?.lowercased() else {
            return false
        }
        return schema.hasPrefix("alderson.")
    }

    func validated(path: String = "alderson") throws(BasaltError) -> AldersonConfiguration {
        try validateEncoderDims(path: path)
        try validateStateDims(path: path)
        try validateThresholds(path: path)
        try validateEncoderExtents(path: path)
        try validateStateExtents(path: path)
        return self
    }

    private func validateEncoderDims(path: String) throws(BasaltError) {
        let validShape = vocabSize > 0 && hiddenSize > 0 && intermediateSize > 0
            && Self.fitsMLX(numAttentionHeads, headDim)
            && hiddenSize == numAttentionHeads * headDim
            && headDim.isMultiple(of: 2)
        guard validShape else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "invalid Alderson encoder dims (hidden=\(hiddenSize), heads=\(numAttentionHeads), head_dim=\(headDim))")
        }
        let validSchedule = numUpperLayers >= 1 && spanStride >= 1 && maxLength >= spanStride
            && ropeTheta.isFinite && ropeTheta > 0 && normEps.isFinite && normEps > 0
        guard validSchedule else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid Alderson span/RoPE/norm configuration")
        }
    }

    private func validateStateDims(path: String) throws(BasaltError) {
        let validState = ctxDim >= 1 && ctxDim <= 40 && stateHeads >= 1
            && assocKeyDim >= 1 && assocValueDim >= 1 && registerSlots >= 1
            && numStages == AldersonStage.allCases.count
        let validHidden = attnPoolDim >= 1 && headDeltaDim >= 1
            && filmHiddenSize >= 1 && preEventHiddenSize >= 1
            && fuseHidden1 >= 1 && fuseHidden2 >= 1
        guard validState && validHidden else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid Alderson state-step dimensions")
        }
    }

    private func validateThresholds(path: String) throws(BasaltError) {
        let thresholds = [
            defaultThreshold,
            inlineThreshold,
            inlineNeuralBlockThreshold,
            inlineNeuralSoloThreshold,
            prefilterSafeThreshold,
            prefilterConcordanceThreshold,
            stageProbThreshold,
        ]
        guard thresholds.allSatisfy(\.isFinite), (0.0 ... 1.0).contains(stageProbThreshold) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid Alderson decision or stage thresholds")
        }
    }

    private static func fitsMLX(_ dimensions: Int...) -> Bool {
        var remaining = Int(Int32.max)
        for dimension in dimensions {
            guard dimension > 0, dimension <= remaining else { return false }
            remaining /= dimension
        }
        return true
    }

    private func validateEncoderExtents(path: String) throws(BasaltError) {
        guard Self.fitsMLX(vocabSize, hiddenSize),
              Self.fitsMLX(numUpperLayers, 3, hiddenSize, hiddenSize),
              Self.fitsMLX(numUpperLayers, 2, intermediateSize, hiddenSize),
              Self.fitsMLX(hiddenSize, max(headDeltaDim, attnPoolDim)),
              Self.fitsMLX(maxLength) else {
            throw .modelConfigurationInvalid(path: path, reason: "Alderson encoder exceeds MLX index limits")
        }
        let padded = ((maxLength - 1) / spanStride + 1) * spanStride
        guard Self.fitsMLX(numAttentionHeads, padded, padded),
              Self.fitsMLX(padded, 3, hiddenSize),
              Self.fitsMLX(padded, 2, intermediateSize) else {
            throw .modelConfigurationInvalid(path: path, reason: "Alderson padded sequence exceeds MLX index limits")
        }
    }

    private func validateStateExtents(path: String) throws(BasaltError) {
        guard Self.fitsMLX(stateHeads, assocKeyDim, assocValueDim),
              Self.fitsMLX(stateHeads, registerSlots, registerSlots),
              Self.fitsMLX(stateHeads, stateHeadDim),
              Self.fitsMLX(stepInputDim, stateHeads, max(assocKeyDim, assocValueDim, registerSlots)),
              Self.fitsMLX(stepInputDim, preEventHiddenSize),
              Self.fitsMLX(max(2 * hiddenSize, ctxDim), filmHiddenSize),
              Self.fitsMLX(fuseInputDim, fuseHidden1),
              Self.fitsMLX(max(fuseHidden1, numStages), fuseHidden2) else {
            throw .modelConfigurationInvalid(path: path, reason: "Alderson state exceeds MLX index limits")
        }
    }

}

public extension AldersonConfiguration {
    static func verifiedInputURL(_ fileURL: URL, under directory: URL) -> URL? {
        guard let resolvedPath = HubPathContainment.containedPath(fileURL, under: directory),
              PosixIO.isRegularFile(path: resolvedPath) else {
            return nil
        }
        return URL(fileURLWithPath: resolvedPath)
    }

    static func hasMetadataFile(in directory: URL) -> Bool {
        let candidates = [
            directory.appending(component: "config.json"),
            directory.appending(component: "manifest.json"),
            directory.appending(path: "onnx/manifest.json"),
        ]
        return candidates.contains { PosixIO.lstat(path: $0.path) != nil }
    }

    static func verifiedManifestURL(in directory: URL) throws(BasaltError) -> URL? {
        let candidates = [
            directory.appending(component: "manifest.json"),
            directory.appending(path: "onnx/manifest.json"),
        ]
        for candidate in candidates where PosixIO.lstat(path: candidate.path) != nil {
            guard let verified = verifiedInputURL(candidate, under: directory) else {
                throw .modelConfigurationInvalid(
                    path: candidate.path,
                    reason: "Alderson manifest escapes model directory or is not a regular file")
            }
            return verified
        }
        return nil
    }

    static func load(from directory: URL) throws(BasaltError) -> AldersonConfiguration {
        let configURL = directory.appending(component: "config.json")
        if PosixIO.lstat(path: configURL.path) != nil {
            do {
                let data = try HubPathContainment.readContainedFile(configURL, under: directory)
                let decoded = try JSONDecoder().decode(AldersonConfiguration.self, from: data)
                return try decoded.validated(path: configURL.path)
            } catch let err as BasaltError {
                throw err
            } catch {
                throw .modelConfigurationInvalid(path: configURL.path, reason: error.localizedDescription)
            }
        }
        return try loadFromUpstreamManifest(in: directory)
    }

    private static func loadFromUpstreamManifest(in directory: URL) throws(BasaltError) -> AldersonConfiguration {
        var config = AldersonConfiguration()
        if let manifestURL = try verifiedManifestURL(in: directory) {
            do {
                let data = try PosixIO.readRegularFile(path: manifestURL.path, maxBytes: 16_777_216)
                let manifest = try JSONDecoder().decode(AldersonManifest.self, from: data)
                config.apply(manifest)
            } catch let err as BasaltError {
                throw err
            } catch {
                throw .modelConfigurationInvalid(path: manifestURL.path, reason: error.localizedDescription)
            }
        } else {
            let upstreamShard = directory.appending(component: "alderson-v3.safetensors")
            if PosixIO.lstat(path: upstreamShard.path) != nil {
                guard verifiedInputURL(upstreamShard, under: directory) != nil else {
                    throw .modelConfigurationInvalid(
                        path: upstreamShard.path,
                        reason: "alderson-v3.safetensors escapes model directory or is not a regular file")
                }
            } else {
                throw .modelConfigurationInvalid(
                    path: directory.path,
                    reason: "missing Alderson config.json, manifest.json, or alderson-v3.safetensors")
            }
        }
        return try config.validated(path: directory.path)
    }

    static func resolveManifestURL(in directory: URL) -> URL? {
        let root = directory.appending(component: "manifest.json")
        if verifiedInputURL(root, under: directory) != nil { return root }
        let nested = directory.appending(path: "onnx/manifest.json")
        return verifiedInputURL(nested, under: directory) != nil ? nested : nil
    }

    private mutating func apply(_ manifest: AldersonManifest) {
        if let v = manifest.version { version = v }
        if let d = manifest.embedDim {
            hiddenSize = d
            if numAttentionHeads > 0, d.isMultiple(of: numAttentionHeads) { headDim = d / numAttentionHeads }
        }
        if let c = manifest.ctxDim { ctxDim = c }
        if let h = manifest.numHeads { stateHeads = h }
        if let ml = manifest.maxLength { maxLength = ml }
        if let t = manifest.defaultThreshold { defaultThreshold = t }
        if let t = manifest.inlineThreshold { inlineThreshold = t }
        if let t = manifest.inlineNeuralBlockThreshold { inlineNeuralBlockThreshold = t }
        if let t = manifest.inlineNeuralSoloThreshold { inlineNeuralSoloThreshold = t }
        if let t = manifest.prefilterSafeThreshold { prefilterSafeThreshold = t }
        if let t = manifest.prefilterConcordanceThreshold { prefilterConcordanceThreshold = t }
    }
}

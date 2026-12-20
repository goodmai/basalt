import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct PHOTONLevel0DFlashConfig: Sendable, Equatable {
    public var hiddenDim: Int
    public var chunkFactor: Int
    public var numLayers: Int
    public var numHeads: Int
    public var numKVHeads: Int
    public var headDim: Int
    public var intermediateDim: Int
    public var rmsNormEps: Float
    public var ropeTheta: Float
    public var qkNorm: Bool
    public var useGeluTanh: Bool

    public init(
        hiddenDim: Int = 64,
        chunkFactor: Int = 4,
        numLayers: Int = 2,
        numHeads: Int = 4,
        numKVHeads: Int? = nil,
        intermediateDim: Int? = nil
    ) {
        let safeHeads = max(1, numHeads)
        let safeKV = max(1, min(safeHeads, numKVHeads ?? (safeHeads.isMultiple(of: 2) ? safeHeads / 2 : safeHeads)))
        let safeHidden = max(safeHeads, hiddenDim)
        let rawHeadDim = max(2, safeHidden / safeHeads)
        self.hiddenDim = safeHidden
        self.chunkFactor = max(1, chunkFactor)
        self.numLayers = max(1, min(2, numLayers))
        self.numHeads = safeHeads
        self.numKVHeads = safeHeads.isMultiple(of: safeKV) ? safeKV : safeHeads
        self.headDim = rawHeadDim.isMultiple(of: 2) ? rawHeadDim : (rawHeadDim + 1)
        self.intermediateDim = max(1, intermediateDim ?? safeHidden * 2)
        self.rmsNormEps = 1e-5
        self.ropeTheta = 10_000.0
        self.qkNorm = false
        self.useGeluTanh = false
    }

    public init(photonConfig: PHOTONConfiguration, numLayers: Int = 2, intermediateDim: Int? = nil) {
        let safeHeads = max(1, photonConfig.numHeads)
        let safeKV = max(1, min(safeHeads, photonConfig.numKVHeads))
        self.hiddenDim = max(1, photonConfig.hiddenDim)
        self.chunkFactor = max(1, photonConfig.chunkFactors.first ?? 4)
        self.numLayers = max(1, min(2, numLayers))
        self.numHeads = safeHeads
        self.numKVHeads = safeHeads.isMultiple(of: safeKV) ? safeKV : safeHeads
        self.headDim = max(2, photonConfig.headDim)
        self.intermediateDim = max(1, intermediateDim ?? photonConfig.intermediateDim)
        self.rmsNormEps = photonConfig.rmsNormEps
        self.ropeTheta = photonConfig.ropeTheta
        self.qkNorm = photonConfig.qkNorm
        self.useGeluTanh = photonConfig.gemma4.useGeluTanhActivation
    }

    public func validated(path: String = "dflash_l0") throws(BasaltError) -> PHOTONLevel0DFlashConfig {
        guard hiddenDim > 0, chunkFactor >= 1, (1 ... 2).contains(numLayers),
              numHeads >= 1, numKVHeads >= 1, numHeads.isMultiple(of: numKVHeads),
              headDim >= 2, headDim.isMultiple(of: 2), intermediateDim > 0 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "invalid PHOTON Level-0 DFlash config dimensions or head geometry"
            )
        }
        guard rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0 else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "PHOTON Level-0 DFlash rms_norm_eps and rope_theta must be finite and positive"
            )
        }
        return self
    }
}

extension PHOTONLevel0DFlashConfig: Codable {
    enum CodingKeys: String, CodingKey {
        case hiddenDim = "hidden_dim"
        case hiddenSize = "hidden_size"
        case legacyHiddenDim = "hiddenDim"
        case chunkFactor = "chunk_factor"
        case legacyChunkFactor = "chunkFactor"
        case numLayers = "num_layers"
        case numHiddenLayers = "num_hidden_layers"
        case legacyNumLayers = "numLayers"
        case numHeads = "num_heads"
        case numAttentionHeads = "num_attention_heads"
        case legacyNumHeads = "numHeads"
        case numKVHeads = "num_kv_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case legacyNumKVHeads = "numKVHeads"
        case headDim = "head_dim"
        case legacyHeadDim = "headDim"
        case intermediateDim = "intermediate_dim"
        case intermediateSize = "intermediate_size"
        case legacyIntermediateDim = "intermediateDim"
        case rmsNormEps = "rms_norm_eps"
        case legacyRmsNormEps = "rmsNormEps"
        case ropeTheta = "rope_theta"
        case legacyRopeTheta = "ropeTheta"
        case qkNorm = "qk_norm"
        case useQKNorm = "use_qk_norm"
        case legacyQkNorm = "qkNorm"
        case useGeluTanh = "use_gelu_tanh"
        case hiddenActivation = "hidden_activation"
        case legacyUseGeluTanh = "useGeluTanh"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let hidden = try Self.firstInt(c, keys: [.hiddenDim, .hiddenSize, .legacyHiddenDim]) ?? 64
        let heads = try Self.firstInt(c, keys: [.numHeads, .numAttentionHeads, .legacyNumHeads]) ?? 4
        let kvHeads = try Self.firstInt(c, keys: [.numKVHeads, .numKeyValueHeads, .legacyNumKVHeads])
        let head = try Self.firstInt(c, keys: [.headDim, .legacyHeadDim])
        let intermediate = try Self.firstInt(c, keys: [.intermediateDim, .intermediateSize, .legacyIntermediateDim])
        let chunk = try Self.firstInt(c, keys: [.chunkFactor, .legacyChunkFactor]) ?? 4
        let layers = try Self.firstInt(c, keys: [.numLayers, .numHiddenLayers, .legacyNumLayers]) ?? 2
        let eps = try Self.firstFloat(c, keys: [.rmsNormEps, .legacyRmsNormEps]) ?? 1e-5
        let theta = try Self.firstFloat(c, keys: [.ropeTheta, .legacyRopeTheta]) ?? 10_000.0
        let qk = try Self.firstBool(c, keys: [.qkNorm, .useQKNorm, .legacyQkNorm]) ?? false
        let activation = try c.decodeIfPresent(String.self, forKey: .hiddenActivation)
        let gelu = try Self.firstBool(c, keys: [.useGeluTanh, .legacyUseGeluTanh])
            ?? (activation == "gelu_pytorch_tanh")
        self.init(
            hiddenDim: hidden,
            chunkFactor: chunk,
            numLayers: layers,
            numHeads: heads,
            numKVHeads: kvHeads,
            intermediateDim: intermediate
        )
        if let head, head >= 2 {
            self.headDim = head.isMultiple(of: 2) ? head : (head + 1)
        }
        if eps.isFinite, eps > 0 { self.rmsNormEps = eps }
        if theta.isFinite, theta > 0 { self.ropeTheta = theta }
        self.qkNorm = qk
        self.useGeluTanh = gelu
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(hiddenDim, forKey: .hiddenDim)
        try c.encode(chunkFactor, forKey: .chunkFactor)
        try c.encode(numLayers, forKey: .numLayers)
        try c.encode(numHeads, forKey: .numHeads)
        try c.encode(numKVHeads, forKey: .numKVHeads)
        try c.encode(headDim, forKey: .headDim)
        try c.encode(intermediateDim, forKey: .intermediateDim)
        try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(ropeTheta, forKey: .ropeTheta)
        try c.encode(qkNorm, forKey: .qkNorm)
        try c.encode(useGeluTanh, forKey: .useGeluTanh)
    }

    public static func decode(from data: Data) throws -> PHOTONLevel0DFlashConfig {
        if let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] {
            for key in ["dflash_l0", "dflash4", "photon_l0_dflash", "dflash_config"] {
                if let nested = root[key] as? [String: Any] {
                    let nestedData = try JSONSerialization.data(withJSONObject: nested)
                    return try JSONDecoder().decode(PHOTONLevel0DFlashConfig.self, from: nestedData)
                }
            }
        }
        return try JSONDecoder().decode(PHOTONLevel0DFlashConfig.self, from: data)
    }

    private static func firstInt(_ c: KeyedDecodingContainer<CodingKeys>, keys: [CodingKeys]) throws -> Int? {
        for key in keys {
            if let value = try c.decodeIfPresent(Int.self, forKey: key) { return value }
        }
        return nil
    }

    private static func firstFloat(_ c: KeyedDecodingContainer<CodingKeys>, keys: [CodingKeys]) throws -> Float? {
        for key in keys {
            if let value = try c.decodeIfPresent(Float.self, forKey: key) { return value }
        }
        return nil
    }

    private static func firstBool(_ c: KeyedDecodingContainer<CodingKeys>, keys: [CodingKeys]) throws -> Bool? {
        for key in keys {
            if let value = try c.decodeIfPresent(Bool.self, forKey: key) { return value }
        }
        return nil
    }
}

public struct PHOTONDFlash4Proposal {
    public let tokens: [Int]
    public let logits: MLXArray

    public init(tokens: [Int], logits: MLXArray) {
        self.tokens = tokens
        self.logits = logits
    }
}

final class PHOTONLevel0DFlashAttention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPE

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm?
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm?

    init(_ config: PHOTONLevel0DFlashConfig) {
        self.heads = config.numHeads
        self.kvHeads = config.numKVHeads
        self.headDim = config.headDim
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        self.rope = RoPE(dimensions: config.headDim, traditional: false, base: config.ropeTheta)
        self._wq.wrappedValue = Linear(config.hiddenDim, heads * headDim, bias: false)
        self._wk.wrappedValue = Linear(config.hiddenDim, kvHeads * headDim, bias: false)
        self._wv.wrappedValue = Linear(config.hiddenDim, kvHeads * headDim, bias: false)
        self._wo.wrappedValue = Linear(heads * headDim, config.hiddenDim, bias: false)
        if config.qkNorm {
            self._qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
            self._kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        } else {
            self._qNorm.wrappedValue = nil
            self._kNorm.wrappedValue = nil
        }
    }

    func callAsFunction(_ x: MLXArray, context: MLXArray) -> MLXArray {
        let (batch, qLen) = (x.dim(0), x.dim(1))
        let ctxLen = context.dim(1)
        let joint = ctxLen > 0 ? concatenated([context, x], axis: 1) : x
        let totalLen = joint.dim(1)
        var rawQ = wq(x).reshaped(batch, qLen, heads, headDim)
        if let qNorm { rawQ = qNorm(rawQ) }
        var rawK = wk(joint).reshaped(batch, totalLen, kvHeads, headDim)
        if let kNorm { rawK = kNorm(rawK) }
        let q = rope(rawQ.transposed(0, 2, 1, 3), offset: ctxLen)
        let k = rope(rawK.transposed(0, 2, 1, 3), offset: 0)
        let v = wv(joint).reshaped(batch, totalLen, kvHeads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        return wo(attended.transposed(0, 2, 1, 3).reshaped(batch, qLen, -1))
    }
}

final class PHOTONLevel0DFlashLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: PHOTONLevel0DFlashAttention
    @ModuleInfo(key: "mlp") var mlp: PHOTONMLP
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ config: PHOTONLevel0DFlashConfig) {
        self._selfAttn.wrappedValue = PHOTONLevel0DFlashAttention(config)
        self._mlp.wrappedValue = PHOTONMLP(
            dimensions: config.hiddenDim,
            hiddenDimensions: config.intermediateDim,
            useGeluTanh: config.useGeluTanh
        )
        self._inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
        self._postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray, context: MLXArray) -> MLXArray {
        let h = x + selfAttn(inputLayerNorm(x), context: context)
        return h + mlp(postAttentionLayerNorm(h))
    }
}

public final class PHOTONLevel0DFlashDrafter: Module {
    public let config: PHOTONLevel0DFlashConfig

    @ParameterInfo(key: "mask_token_embed") var maskTokenEmbed: MLXArray
    @ParameterInfo(key: "slot_pos_embed") var slotPosEmbed: MLXArray
    @ModuleInfo(key: "latent_norm") var latentNorm: RMSNorm
    @ModuleInfo(key: "latent_proj") var latentProj: Linear
    @ModuleInfo(key: "layers") var layers: [PHOTONLevel0DFlashLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    public init(_ config: PHOTONLevel0DFlashConfig) {
        self.config = config
        self._maskTokenEmbed.wrappedValue = MLXRandom.normal([1, 1, config.hiddenDim]) * 0.02
        self._slotPosEmbed.wrappedValue = MLXRandom.normal([1, config.chunkFactor, config.hiddenDim]) * 0.02
        self._latentNorm.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
        self._latentProj.wrappedValue = Linear(config.hiddenDim, config.hiddenDim, bias: false)
        self._layers.wrappedValue = (0 ..< config.numLayers).map { _ in PHOTONLevel0DFlashLayer(config) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenDim, eps: config.rmsNormEps)
        super.init()
    }

    public convenience init(photonConfig: PHOTONConfiguration, numLayers: Int = 2) {
        self.init(PHOTONLevel0DFlashConfig(photonConfig: photonConfig, numLayers: numLayers))
    }
}

extension PHOTONLevel0DFlashDrafter {
    public func forwardHidden(
        activeLatent: MLXArray,
        prefixEmbeddings: MLXArray? = nil,
        draftCount: Int? = nil
    ) -> MLXArray {
        let latent = normalizeLatent(activeLatent)
        let batch = latent.dim(0)
        let dtype = latent.dtype
        let count = max(1, min(config.chunkFactor, draftCount ?? config.chunkFactor))
        let context = latentProj(latentNorm(latent))
        let slotOffsets = slotPosEmbed[0..., ..<count, 0...].asType(dtype)
        let maskQueries = broadcast(maskTokenEmbed.asType(dtype), to: [batch, count, config.hiddenDim]) + slotOffsets
        let prefixLen = prefixEmbeddings?.dim(1) ?? 0
        var hidden: MLXArray
        if let prefixEmbeddings, prefixLen > 0 {
            hidden = concatenated([prefixEmbeddings.asType(dtype), maskQueries], axis: 1)
        } else {
            hidden = maskQueries
        }
        for layer in layers {
            hidden = layer(hidden, context: context)
        }
        return norm(hidden[0..., prefixLen..., 0...])
    }

    public func draftLogits(
        model: PHOTONModel,
        activeLatent: MLXArray,
        prefixTokens: MLXArray? = nil,
        draftCount: Int? = nil
    ) -> MLXArray {
        let prefixEmb = resolvePrefixEmbeddings(model: model, prefixTokens: prefixTokens)
        let hidden = forwardHidden(
            activeLatent: activeLatent,
            prefixEmbeddings: prefixEmb,
            draftCount: draftCount
        )
        return model.projectLogits(hidden)
    }

    public func draftChunk(
        model: PHOTONModel,
        activeLatent: MLXArray,
        prefixTokens: [Int] = [],
        draftCount: Int? = nil
    ) -> PHOTONDFlash4Proposal {
        let prefixArray: MLXArray? = prefixTokens.isEmpty
            ? nil
            : MLXArray(prefixTokens.map(Int32.init)).reshaped(1, prefixTokens.count)
        let logits = draftLogits(
            model: model,
            activeLatent: activeLatent,
            prefixTokens: prefixArray,
            draftCount: draftCount
        )
        let greedy = MLX.argMax(logits[0], axis: -1)
        eval(logits, greedy)
        return PHOTONDFlash4Proposal(
            tokens: greedy.asArray(Int32.self).map(Int.init),
            logits: logits
        )
    }

    public func draftChunk(
        model: PHOTONModel,
        caches: [PHOTONLevelCache],
        prefixTokens: [Int] = [],
        draftCount: Int? = nil
    ) -> PHOTONDFlash4Proposal {
        model.ensureInitialized(caches: caches, batchSize: 1, dtype: model.embedDType)
        let fallbackLatent = MLXArray.zeros([1, 1, config.hiddenDim], dtype: model.embedDType)
        let latent = caches.first?.activeLatent ?? fallbackLatent
        return draftChunk(
            model: model,
            activeLatent: latent,
            prefixTokens: prefixTokens,
            draftCount: draftCount
        )
    }

    private func normalizeLatent(_ latent: MLXArray) -> MLXArray {
        switch latent.ndim {
        case 1: latent.reshaped(1, 1, -1)
        case 2: latent.reshaped(latent.dim(0), 1, latent.dim(1))
        default: latent
        }
    }

    private func resolvePrefixEmbeddings(model: PHOTONModel, prefixTokens: MLXArray?) -> MLXArray? {
        guard let prefixTokens, prefixTokens.size > 0 else { return nil }
        let batched = prefixTokens.ndim == 1 ? prefixTokens.reshaped(1, -1) : prefixTokens
        return model.scaledEmbeddings(model.decoderEmbedTokens(batched))
    }
}

extension PHOTONLevel0DFlashDrafter {
    public static let defaultSidecarSubdirectories = ["photon_l0_draft", "dflash_l0", "dflash_draft"]

    public func draftChunkSampled(
        model: PHOTONModel,
        activeLatent: MLXArray,
        prefixTokens: [Int] = [],
        draftCount: Int? = nil,
        temperature: Float,
        uniforms: [Float]
    ) -> PHOTONDFlash4Proposal {
        guard temperature > 0 else {
            return draftChunk(model: model, activeLatent: activeLatent, prefixTokens: prefixTokens, draftCount: draftCount)
        }
        let prefixArray: MLXArray? = prefixTokens.isEmpty
            ? nil
            : MLXArray(prefixTokens.map(Int32.init)).reshaped(1, prefixTokens.count)
        let logits = draftLogits(
            model: model,
            activeLatent: activeLatent,
            prefixTokens: prefixArray,
            draftCount: draftCount
        )
        let probs = MLX.softmax(logits[0].asType(.float32) / temperature, axis: -1)
        eval(logits, probs)
        let count = probs.dim(0)
        let vocab = probs.dim(1)
        let flat = probs.asArray(Float.self)
        var tokens: [Int] = []
        tokens.reserveCapacity(count)
        for idx in 0 ..< count {
            let uniform = idx < uniforms.count ? uniforms[idx] : 0.5
            let base = idx * vocab
            tokens.append(Self.sampleCategorical(probs: flat[base ..< (base + vocab)], uniform: uniform))
        }
        return PHOTONDFlash4Proposal(tokens: tokens, logits: logits)
    }

    public static func load(
        from directory: URL,
        fallbackPhotonConfig: PHOTONConfiguration? = nil
    ) throws -> PHOTONLevel0DFlashDrafter {
        let resolvedConfig = try loadConfig(from: directory, fallbackPhotonConfig: fallbackPhotonConfig).validated(path: directory.path)
        let shards = ModelFitAnalyzer.safetensorsShards(in: directory)
        guard !shards.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(
                path: directory.path,
                reason: "no safetensors weight shards found for PHOTON Level-0 DFlash drafter"
            )
        }
        var rawWeights: [String: MLXArray] = [:]
        for shard in shards {
            for (key, value) in try loadArrays(url: shard) {
                rawWeights[key] = value
            }
        }
        let sanitized = sanitizeWeights(rawWeights)
        let drafter = PHOTONLevel0DFlashDrafter(resolvedConfig)
        FlintModel.quantizeModulesMatchingPackedWeights(in: drafter, weights: sanitized)
        try drafter.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(drafter)
        return drafter
    }

    public static func loadSidecar(
        in modelDirectory: URL,
        photonConfig: PHOTONConfiguration? = nil
    ) throws -> PHOTONLevel0DFlashDrafter? {
        for sub in defaultSidecarSubdirectories {
            let subDir = modelDirectory.appending(component: sub)
            if !ModelFitAnalyzer.safetensorsShards(in: subDir).isEmpty {
                return try load(from: subDir, fallbackPhotonConfig: photonConfig)
            }
        }
        return nil
    }

    private static func loadConfig(
        from directory: URL,
        fallbackPhotonConfig: PHOTONConfiguration?
    ) throws -> PHOTONLevel0DFlashConfig {
        for filename in ["config.json", "photon_l0_dflash4_config.json"] {
            let url = directory.appending(component: filename)
            if FileManager.default.fileExists(atPath: url.path) {
                let data = try Data(contentsOf: url)
                return try PHOTONLevel0DFlashConfig.decode(from: data)
            }
        }
        if let fallbackPhotonConfig {
            return PHOTONLevel0DFlashConfig(photonConfig: fallbackPhotonConfig)
        }
        throw BasaltError.modelConfigurationInvalid(
            path: directory.path,
            reason: "missing config.json for PHOTON Level-0 DFlash drafter"
        )
    }

    private static func sanitizeWeights(_ raw: [String: MLXArray]) -> [String: MLXArray] {
        let prefixes = ["dflash_l0.", "dflash4.", "photon_l0_draft.", "drafter.", "draft_model."]
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(raw.count)
        for (rawKey, value) in raw {
            var key = rawKey
            for prefix in prefixes where key.hasPrefix(prefix) {
                key = String(key.dropFirst(prefix.count))
                break
            }
            out[key] = value
        }
        return out
    }

    private static func sampleCategorical(probs: ArraySlice<Float>, uniform: Float) -> Int {
        guard !probs.isEmpty else { return 0 }
        let target = Double(min(max(uniform, 0), 0.99999994))
        var cumulative = 0.0
        var lastPositive = 0
        for (offset, prob) in probs.enumerated() where prob.isFinite && prob > 0 {
            cumulative += Double(prob)
            lastPositive = offset
            if target < cumulative { return offset }
        }
        return lastPositive
    }
}

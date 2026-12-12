import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package struct Flux3KleinTextEncoderConfig: Sendable, Equatable {
    package static let defaultTapLayers: [Int] = [4, 8, 12, 16, 20, 24, 28, 32]
    package static let defaultPadTokenID: Int32 = 151_643

    package var vocabSize: Int = 151_936
    package var hiddenSize: Int = 2560
    package var intermediateSize: Int = 9728
    package var numHiddenLayers: Int = 36
    package var numAttentionHeads: Int = 32
    package var numKeyValueHeads: Int = 8
    package var headDim: Int = 128
    package var rmsNormEps: Float = 1e-6
    package var ropeTheta: Float = 5_000_000.0
    package var padTokenID: Int32 = Flux3KleinTextEncoderConfig.defaultPadTokenID

    package func resolvedTapLayers(requested: [Int], expectedFeatureDim: Int) -> [Int] {
        let validRequested = requested.filter { $0 >= 0 && $0 <= numHiddenLayers }
        if validRequested.count == requested.count && !validRequested.isEmpty
            && validRequested.count * hiddenSize == expectedFeatureDim {
            return validRequested
        }
        let needed = max(1, expectedFeatureDim / max(1, hiddenSize))
        if needed <= numHiddenLayers {
            if needed == 1 { return [numHiddenLayers] }
            return (1 ... needed).map { idx in
                max(1, min(numHiddenLayers, (idx * numHiddenLayers) / needed))
            }
        }
        return (0 ..< needed).map { ($0 % max(1, numHiddenLayers)) + 1 }
    }

    package static func load(from textDir: URL, rootDirectory: URL) throws(BasaltError) -> Flux3KleinTextEncoderConfig {
        let cfgURL = textDir.appending(component: "config.json")
        guard Flux3KleinConfiguration.isContainedOrHubBlob(cfgURL, under: rootDirectory),
              ImageStrictWeightLoader.isRegularFile(cfgURL) else {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: "missing text_encoder/config.json")
        }
        let data: Data
        do {
            data = try Data(contentsOf: cfgURL.resolvingSymlinksInPath())
        } catch {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: error.localizedDescription)
        }
        guard let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: cfgURL.path, reason: "invalid JSON in text_encoder/config.json")
        }
        let text = (root["text_config"] as? [String: Any]) ?? root
        return parse(text: text, root: root)
    }

    private static func parse(text: [String: Any], root: [String: Any]) -> Flux3KleinTextEncoderConfig {
        var cfg = Flux3KleinTextEncoderConfig()
        cfg.vocabSize = max(16, intField(text, "vocab_size") ?? cfg.vocabSize)
        cfg.hiddenSize = max(4, intField(text, "hidden_size") ?? cfg.hiddenSize)
        cfg.intermediateSize = max(8, intField(text, "intermediate_size") ?? cfg.intermediateSize)
        cfg.numHiddenLayers = max(1, intField(text, "num_hidden_layers") ?? cfg.numHiddenLayers)
        cfg.numAttentionHeads = max(1, intField(text, "num_attention_heads") ?? cfg.numAttentionHeads)
        cfg.numKeyValueHeads = max(1, intField(text, "num_key_value_heads") ?? cfg.numAttentionHeads)
        let fallbackHeadDim = max(4, cfg.hiddenSize / cfg.numAttentionHeads)
        cfg.headDim = max(4, intField(text, "head_dim") ?? fallbackHeadDim)
        if let eps = floatField(text, "rms_norm_eps"), eps.isFinite, eps > 0 {
            cfg.rmsNormEps = eps
        }
        let ropeParams = text["rope_parameters"] as? [String: Any]
        if let theta = floatField(ropeParams, "rope_theta") ?? floatField(text, "rope_theta"), theta.isFinite, theta > 1 {
            cfg.ropeTheta = theta
        }
        if let pad = intField(text, "pad_token_id") ?? intField(root, "pad_token_id") ?? intField(text, "bos_token_id"),
           pad >= 0 {
            cfg.padTokenID = Int32(pad)
        }
        return cfg
    }

    private static func intField(_ dict: [String: Any]?, _ key: String) -> Int? {
        guard let raw = dict?[key] else { return nil }
        if let n = raw as? Int { return n }
        if let num = raw as? NSNumber { return num.intValue }
        return nil
    }

    private static func floatField(_ dict: [String: Any]?, _ key: String) -> Float? {
        guard let raw = dict?[key] else { return nil }
        if let d = raw as? Double { return Float(d) }
        if let num = raw as? NSNumber { return num.floatValue }
        return nil
    }
}

final class Flux3KleinQwen3Attention: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    init(_ config: Flux3KleinTextEncoderConfig) {
        self.heads = config.numAttentionHeads
        self.kvHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = 1.0 / Float(config.headDim).squareRoot()
        self._qProj.wrappedValue = Linear(config.hiddenSize, heads * headDim, bias: false)
        self._kProj.wrappedValue = Linear(config.hiddenSize, kvHeads * headDim, bias: false)
        self._vProj.wrappedValue = Linear(config.hiddenSize, kvHeads * headDim, bias: false)
        self._oProj.wrappedValue = Linear(heads * headDim, config.hiddenSize, bias: false)
        self._qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let b = x.dim(0)
        let l = x.dim(1)
        let qNormed = qNorm(qProj(x).reshaped(b, l, heads, headDim)).transposed(0, 2, 1, 3)
        let kNormed = kNorm(kProj(x).reshaped(b, l, kvHeads, headDim)).transposed(0, 2, 1, 3)
        let q = Self.applyHalfRoPE(qNormed, cos: cos, sin: sin)
        let k = Self.applyHalfRoPE(kNormed, cos: cos, sin: sin)
        let v = vProj(x).reshaped(b, l, kvHeads, headDim).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: mask
        ).transposed(0, 2, 1, 3).reshaped(b, l, heads * headDim)
        return oProj(attended)
    }

    static func applyHalfRoPE(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        let xf = x.asType(.float32)
        let x1 = xf[0..., 0..., 0..., ..<half]
        let x2 = xf[0..., 0..., 0..., half...]
        let rot = concatenated([-x2, x1], axis: -1)
        return (xf * cos + rot * sin).asType(x.dtype)
    }
}

final class Flux3KleinQwen3MLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ config: Flux3KleinTextEncoderConfig) {
        self._gateProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(MLXNN.silu(gateProj(x)) * upProj(x))
    }
}

final class Flux3KleinQwen3Layer: Module {
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: RMSNorm
    @ModuleInfo(key: "self_attn") var selfAttn: Flux3KleinQwen3Attention
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: Flux3KleinQwen3MLP

    init(_ config: Flux3KleinTextEncoderConfig) {
        self._inputLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._selfAttn.wrappedValue = Flux3KleinQwen3Attention(config)
        self._postAttentionLayernorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        self._mlp.wrappedValue = Flux3KleinQwen3MLP(config)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let h = x + selfAttn(inputLayernorm(x), cos: cos, sin: sin, mask: mask)
        return h + mlp(postAttentionLayernorm(h))
    }
}

package final class Flux3KleinQwen3TextEncoder: Module {
    package let config: Flux3KleinTextEncoderConfig
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [Flux3KleinQwen3Layer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    package init(_ config: Flux3KleinTextEncoderConfig) {
        self.config = config
        self._embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        self._layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in Flux3KleinQwen3Layer(config) }
        self._norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        super.init()
        train(false)
    }

    package func extractFeatures(
        tokenIDs: [Int32],
        tapLayers: [Int],
        padMultiple: Int,
        maxTokens: Int,
        expectedFeatureDim: Int
    ) -> (features: MLXArray, pooled: [Float]) {
        let prepared = preparePaddedTokens(tokenIDs: tokenIDs, padMultiple: padMultiple, maxTokens: maxTokens)
        let resolvedTaps = config.resolvedTapLayers(requested: tapLayers, expectedFeatureDim: expectedFeatureDim)
        let tapSet = Set(resolvedTaps)
        let maxTap = resolvedTaps.max() ?? layers.count
        let (cos, sin) = buildRoPE(positions: prepared.positions)
        let mask = buildAttentionMask(length: prepared.paddedIDs.count, realCount: prepared.realCount)
        var h = embedTokens(MLXArray(prepared.paddedIDs).reshaped(1, prepared.paddedIDs.count))
        var captured: [Int: MLXArray] = [:]
        captured.reserveCapacity(tapSet.count)
        if tapSet.contains(0) { captured[0] = h.asType(.float32) }
        let runLayers = min(maxTap, layers.count)
        for idx in 0 ..< runLayers {
            h = layers[idx](h, cos: cos, sin: sin, mask: mask)
            if tapSet.contains(idx + 1) { captured[idx + 1] = h.asType(.float32) }
            if (idx + 1).isMultiple(of: 6) { eval(h) }
        }
        let ordered = resolvedTaps.compactMap { captured[$0] }
        let concat = concatenated(ordered, axis: -1)
        let lastHidden = (ordered.last ?? h.asType(.float32))[0..., ..<prepared.realCount, 0...]
        let pooledMean = mean(lastHidden, axis: 1).reshaped(-1)
        eval(concat, pooledMean)
        let pooledSlice = pooledMean[..<min(256, pooledMean.dim(0))].asArray(Float.self)
        let fitted = fitFeatureDim(concat, targetDim: expectedFeatureDim)
        return (fitted, FourierTextEmbedder.projectAndNormalize(pooledSlice, to: min(256, expectedFeatureDim)))
    }

    private func preparePaddedTokens(
        tokenIDs: [Int32],
        padMultiple: Int,
        maxTokens: Int
    ) -> (paddedIDs: [Int32], positions: [Float], realCount: Int) {
        let cap = max(1, maxTokens)
        let clamp = { (id: Int32) in min(Int32(self.config.vocabSize - 1), max(Int32(0), id)) }
        let padID = clamp(config.padTokenID)
        let raw = tokenIDs.isEmpty ? [padID] : Array(tokenIDs.prefix(cap)).map(clamp)
        let realCount = raw.count
        let mult = max(1, padMultiple)
        let targetLen = min(cap, ((realCount + mult - 1) / mult) * mult)
        var padded = raw
        if padded.count < targetLen {
            padded.append(contentsOf: repeatElement(padID, count: targetLen - padded.count))
        }
        var positions: [Float] = []
        positions.reserveCapacity(padded.count)
        for idx in 0 ..< padded.count {
            positions.append(idx < realCount ? Float(idx) : 1.0)
        }
        return (padded, positions, realCount)
    }

    private func buildRoPE(positions: [Float]) -> (cos: MLXArray, sin: MLXArray) {
        let half = max(1, config.headDim / 2)
        let baseTheta = Double(max(1.0, config.ropeTheta))
        var invFreq: [Float] = []
        invFreq.reserveCapacity(half)
        for k in 0 ..< half {
            invFreq.append(Float(1.0 / pow(baseTheta, Double(2 * k) / Double(config.headDim))))
        }
        let posArr = MLXArray(positions).reshaped(positions.count, 1)
        let freqs = posArr * MLXArray(invFreq).reshaped(1, half)
        let emb = concatenated([freqs, freqs], axis: -1).reshaped(1, 1, positions.count, config.headDim)
        return (MLX.cos(emb), MLX.sin(emb))
    }

    private func buildAttentionMask(length: Int, realCount: Int) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if length <= 1 { return .none }
        if realCount >= length { return .causal }
        let row = MLXArray((0 ..< length).map(Int32.init))[0..., .newAxis]
        let col = MLXArray((0 ..< length).map(Int32.init))[.newAxis]
        return .array((col .<= row) .&& (col .< Int32(realCount)))
    }

    private func fitFeatureDim(_ features: MLXArray, targetDim: Int) -> MLXArray {
        let cur = features.dim(2)
        if cur == targetDim { return features }
        if cur > targetDim { return features[0..., 0..., ..<targetDim] }
        let pad = MLXArray.zeros([features.dim(0), features.dim(1), targetDim - cur], dtype: features.dtype)
        return concatenated([features, pad], axis: -1)
    }
}

package enum Flux3KleinTextEncoderLoader {
    package static func formatChatMLPrompt(_ prompt: String) -> String {
        "<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n"
    }

    package static func loadIfPresent(in directory: URL) throws(BasaltError) -> Flux3KleinQwen3TextEncoder? {
        let textDir = directory.appending(component: "text_encoder")
        guard MediaDiTStrictLoader.hasCheckpointFiles(in: textDir) else {
            return nil
        }
        let cfg = try Flux3KleinTextEncoderConfig.load(from: textDir, rootDirectory: directory)
        let encoder = Flux3KleinQwen3TextEncoder(cfg)
        let (rawTensors, sourcePath) = try MediaDiTStrictLoader.loadDirectoryTensors(
            in: textDir,
            tag: "flux3_klein.text_encoder"
        )
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(rawTensors.count)
        for (rawKey, tensor) in rawTensors {
            if let key = Flux3KleinSanitizer.sanitizeQwen3TextKey(rawKey, maxLayers: cfg.numHiddenLayers) {
                sanitized[key] = tensor
            }
        }
        try Flux3KleinLoader.installQuantizationIfPresent(
            in: [textDir],
            sanitized: sanitized,
            into: encoder,
            remapPath: { Flux3KleinSanitizer.sanitizeQwen3TextKey($0 + ".weight", maxLayers: cfg.numHiddenLayers).map {
                $0.hasSuffix(".weight") ? String($0.dropLast(".weight".count)) : $0
            } ?? $0 }
        )
        let expected = Dictionary(uniqueKeysWithValues: encoder.parameters().flattened())
        try MediaDiTStrictLoader.applyStrictUpdate(
            expected: expected,
            sanitized: sanitized,
            into: encoder,
            path: sourcePath,
            tag: "flux3_klein.text_encoder"
        )
        return encoder
    }
}

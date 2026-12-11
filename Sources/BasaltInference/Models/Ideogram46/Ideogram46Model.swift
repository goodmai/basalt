import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

struct Ideogram46Gates {
    let shiftMSA: MLXArray
    let scaleMSA: MLXArray
    let gateMSA: MLXArray
    let shiftMLP: MLXArray
    let scaleMLP: MLXArray
    let gateMLP: MLXArray
}

final class Ideogram46DiTBlock: Module {
    let dimensions: Int
    let heads: Int
    let scale: Float
    @ModuleInfo(key: "norm1") var norm1: RMSNorm
    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    @ModuleInfo(key: "out_proj") var outProj: Linear
    @ModuleInfo(key: "norm2") var norm2: RMSNorm
    @ModuleInfo(key: "mlp_in") var mlpIn: Linear
    @ModuleInfo(key: "mlp_out") var mlpOut: Linear

    init(dimensions: Int, heads: Int, intermediate: Int) {
        let headDim = dimensions / heads
        self.dimensions = dimensions
        self.heads = heads
        self.scale = 1.0 / Float(headDim).squareRoot()
        self._norm1.wrappedValue = RMSNorm(dimensions: dimensions)
        self._qkv.wrappedValue = Linear(dimensions, dimensions * 3, bias: false)
        self._qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
        self._kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
        self._outProj.wrappedValue = Linear(dimensions, dimensions, bias: false)
        self._norm2.wrappedValue = RMSNorm(dimensions: dimensions)
        self._mlpIn.wrappedValue = Linear(dimensions, intermediate, bias: false)
        self._mlpOut.wrappedValue = Linear(intermediate, dimensions, bias: false)
    }

    func forwardCausal(_ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?) -> MLXArray {
        let b = x.dim(0)
        let n = x.dim(1)
        let hd = dimensions / heads
        let parts = qkv(norm1(x)).reshaped(b, n, 3, heads, hd).transposed(2, 0, 3, 1, 4)
        let q = qNorm(parts[0])
        let k = kNorm(parts[1])
        let attn = attentionWithCacheUpdate(
            queries: q, keys: k, values: parts[2], cache: cache, scale: scale, mask: mask
        ).transposed(0, 2, 1, 3).reshaped(b, n, dimensions)
        let h = x + outProj(attn)
        return h + mlpOut(geluApproximate(mlpIn(norm2(h))))
    }

    func forwardDiT(_ x: MLXArray, gates: Ideogram46Gates) -> MLXArray {
        let b = x.dim(0)
        let n = x.dim(1)
        let hd = dimensions / heads
        let mod1 = norm1(x) * (1.0 + gates.scaleMSA) + gates.shiftMSA
        let parts = qkv(mod1).reshaped(b, n, 3, heads, hd).transposed(2, 0, 3, 1, 4)
        let q = qNorm(parts[0])
        let k = kNorm(parts[1])
        let attn = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: parts[2], scale: scale, mask: .none
        ).transposed(0, 2, 1, 3).reshaped(b, n, dimensions)
        let h = x + gates.gateMSA * outProj(attn)
        let mod2 = norm2(h) * (1.0 + gates.scaleMLP) + gates.shiftMLP
        return h + gates.gateMLP * mlpOut(geluApproximate(mlpIn(mod2)))
    }
}

public final class Ideogram46Model: Module, LLMModel, KVCacheDimensionProvider {
    public static let modelType = Ideogram46Configuration.modelType
    public static let supportedModelTypes = Ideogram46Configuration.supportedModelTypes

    public let configuration: Ideogram46Configuration
    public var vocabularySize: Int { configuration.vocabSize }
    public var kvHeads: [Int] { Array(repeating: configuration.numAttentionHeads, count: configuration.totalBlocks) }
    public var loraLayers: [Module] { blocks }

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "patch_in") var patchIn: Conv2d
    @ModuleInfo(key: "ref_patch_in") var refPatchIn: Conv2d
    @ModuleInfo(key: "text_proj") var textProj: Linear
    @ModuleInfo(key: "time_proj") var timeProj: Linear
    @ModuleInfo(key: "adaln_proj") var adalnProj: Linear
    @ModuleInfo(key: "blocks") var blocks: [Ideogram46DiTBlock]
    @ModuleInfo(key: "final_norm") var finalNorm: RMSNorm
    @ModuleInfo(key: "vel_head") var velHead: Linear
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public init(_ configuration: Ideogram46Configuration) {
        let cfg = configuration.validated()
        self.configuration = cfg
        let d = cfg.hiddenSize
        let p = cfg.patchSize
        self._embedTokens.wrappedValue = Embedding(embeddingCount: cfg.vocabSize, dimensions: d)
        self._patchIn.wrappedValue = Conv2d(
            inputChannels: cfg.latentChannels, outputChannels: d, kernelSize: IntOrPair(p), stride: IntOrPair(p)
        )
        self._refPatchIn.wrappedValue = Conv2d(
            inputChannels: cfg.latentChannels, outputChannels: d, kernelSize: IntOrPair(p), stride: IntOrPair(p)
        )
        self._textProj.wrappedValue = Linear(cfg.textEmbedDim, d)
        self._timeProj.wrappedValue = Linear(16 + cfg.pooledProjectionDim, d)
        self._adalnProj.wrappedValue = Linear(d, d * 6)
        self._blocks.wrappedValue = (0 ..< cfg.totalBlocks).map { _ in
            Ideogram46DiTBlock(dimensions: d, heads: cfg.numAttentionHeads, intermediate: cfg.intermediateSize)
        }
        self._finalNorm.wrappedValue = RMSNorm(dimensions: d)
        self._velHead.wrappedValue = Linear(d, p * p * cfg.outChannels)
        self._lmHead.wrappedValue = Linear(d, cfg.vocabSize, bias: false)
        super.init()
    }

    public convenience init(configurationData data: Data) throws {
        let decoded = try JSONDecoder.json5().decode(Ideogram46Configuration.self, from: data).validated()
        self.init(decoded)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = embedTokens(inputs)
        let mask = makeAttentionMask(n: h.dim(1), cache: cache?.first, windowSize: nil)
        for (index, block) in blocks.enumerated() {
            let layerCache = cache.flatMap { index < $0.count ? $0[index] : nil }
            h = block.forwardCausal(h, mask: mask, cache: layerCache)
        }
        return lmHead(finalNorm(h))
    }

    public func predictFlowVelocity(
        latents: MLXArray,
        referenceLatents: MLXArray? = nil,
        textTokens: MLXArray,
        pooledText: MLXArray,
        timestep: Float,
        guidance: Float = 3.5
    ) -> MLXArray {
        let patched = patchIn(latents)
        let b = patched.dim(0)
        let tokH = patched.dim(1)
        let tokW = patched.dim(2)
        let imgTokens = patched.reshaped(b, tokH * tokW, configuration.hiddenSize)
        let txtTokens = textProj(textTokens)
        let nTxt = txtTokens.dim(1)
        let nImg = imgTokens.dim(1)
        var seq = concatenated([txtTokens, imgTokens], axis: 1)
        if let referenceLatents {
            let refPatched = refPatchIn(referenceLatents)
            let refTokens = refPatched.reshaped(b, refPatched.dim(1) * refPatched.dim(2), configuration.hiddenSize)
            seq = concatenated([seq, refTokens], axis: 1)
        }
        let gates = buildStepGates(batch: b, pooledText: pooledText, timestep: timestep, guidance: guidance, dtype: seq.dtype)
        for block in blocks {
            seq = block.forwardDiT(seq, gates: gates)
        }
        let imgSlice = seq[0..., nTxt ..< (nTxt + nImg), 0...]
        let rawVel = velHead(finalNorm(imgSlice))
        let p = configuration.patchSize
        return rawVel
            .reshaped(b, tokH, tokW, p, p, configuration.outChannels)
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped(b, tokH * p, tokW * p, configuration.outChannels)
    }

    public func eulerStep(
        latents: MLXArray,
        referenceLatents: MLXArray? = nil,
        textTokens: MLXArray,
        pooledText: MLXArray,
        timestep: Float,
        dt: Float
    ) -> MLXArray {
        let vel = predictFlowVelocity(
            latents: latents, referenceLatents: referenceLatents,
            textTokens: textTokens, pooledText: pooledText,
            timestep: timestep
        )
        return latents + dt * vel
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let expected = Dictionary(parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let mapped = Ideogram46CheckpointSanitizer.sanitize(weights: weights, expected: expected)
        FlintModel.quantizeModulesMatchingPackedWeights(in: self, weights: mapped)
        return mapped
    }

    public static func registerAliases() async {
        for type in supportedModelTypes {
            await LLMTypeRegistry.shared.registerModelType(type) { data in
                try Ideogram46Model(configurationData: data)
            }
        }
    }

    private func buildStepGates(
        batch: Int,
        pooledText: MLXArray,
        timestep: Float,
        guidance: Float,
        dtype: DType
    ) -> Ideogram46Gates {
        let timeEmb = broadcast(Self.sinusoidalEmbed16(timestep: timestep, guidance: guidance, dtype: dtype), to: [batch, 16])
        let condIn = concatenated([timeEmb, pooledText.asType(dtype)], axis: -1)
        let raw = adalnProj(MLXNN.silu(timeProj(condIn))).expandedDimensions(axis: 1)
        let d = configuration.hiddenSize
        return Ideogram46Gates(
            shiftMSA: raw[0..., 0..., ..<d],
            scaleMSA: 0.25 * tanh(raw[0..., 0..., d ..< (2 * d)]),
            gateMSA: 0.5 + 0.5 * tanh(raw[0..., 0..., (2 * d) ..< (3 * d)]),
            shiftMLP: raw[0..., 0..., (3 * d) ..< (4 * d)],
            scaleMLP: 0.25 * tanh(raw[0..., 0..., (4 * d) ..< (5 * d)]),
            gateMLP: 0.5 + 0.5 * tanh(raw[0..., 0..., (5 * d)...])
        )
    }

    private static func sinusoidalEmbed16(timestep: Float, guidance: Float, dtype: DType) -> MLXArray {
        var vals: [Float] = []
        vals.reserveCapacity(16)
        for idx in 0 ..< 4 {
            let freq = Float(pow(2.0, Double(idx))) * Float.pi
            vals.append(sin(timestep * freq))
            vals.append(cos(timestep * freq))
        }
        for idx in 0 ..< 4 {
            let freq = Float(pow(2.0, Double(idx))) * 0.25 * Float.pi
            vals.append(sin(guidance * freq))
            vals.append(cos(guidance * freq))
        }
        return MLXArray(vals, [1, 16]).asType(dtype)
    }
}

enum Ideogram46CheckpointSanitizer {
    private static let prefixes = ["transformer.", "model.", "dit."]
    private static let suffixes = [".weight", ".bias", ".scales", ".biases", ".global_scale"]

    static func sanitize(weights: [String: MLXArray], expected: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        var qkvBuckets: [String: [String: MLXArray]] = [:]
        for rawKey in weights.keys.sorted() {
            guard let tensor = weights[rawKey] else { continue }
            if let target = expected[rawKey], let adapted = adaptTensor(tensor, to: target) {
                out[rawKey] = adapted
                continue
            }
            let stripped = stripPrefix(rawKey)
            let (base, suffix) = splitSuffix(stripped)
            if let qkv = splitQKVSlot(base: base) {
                qkvBuckets[qkv.prefix + "|" + suffix, default: [:]][qkv.slot] = tensor
                continue
            }
            let mapped = mapBase(base) + suffix
            if let target = expected[mapped], let adapted = adaptTensor(tensor, to: target) {
                out[mapped] = adapted
            }
        }
        fuseQKV(buckets: qkvBuckets, expected: expected, into: &out)
        return out
    }

    private static func fuseQKV(
        buckets: [String: [String: MLXArray]],
        expected: [String: MLXArray],
        into out: inout [String: MLXArray]
    ) {
        for (bucket, parts) in buckets {
            let split = bucket.split(separator: "|", maxSplits: 1, omittingEmptySubsequences: false)
            guard split.count == 2 else { continue }
            let key = "\(split[0]).qkv\(split[1])"
            guard out[key] == nil, let q = parts["q"], let k = parts["k"], let v = parts["v"] else { continue }
            let fused = concatenated([q, k, v], axis: 0)
            if let target = expected[key], let adapted = adaptTensor(fused, to: target) {
                out[key] = adapted
            }
        }
    }

    private static func adaptTensor(_ tensor: MLXArray, to target: MLXArray) -> MLXArray? {
        if tensor.shape == target.shape {
            return castFloating(tensor, to: target)
        }
        if tensor.ndim == 4 && target.ndim == 4 {
            let nhwc = tensor.transposed(0, 2, 3, 1)
            if nhwc.shape == target.shape {
                return castFloating(nhwc, to: target)
            }
        }
        return nil
    }

    private static func castFloating(_ tensor: MLXArray, to target: MLXArray) -> MLXArray {
        guard tensor.dtype != target.dtype, tensor.dtype.isFloatingPoint, target.dtype.isFloatingPoint else {
            return tensor
        }
        return tensor.asType(target.dtype)
    }

    private static func mapBase(_ base: String) -> String {
        var cur = base
        if cur.hasPrefix("transformer_blocks.") {
            cur = "blocks." + cur.dropFirst("transformer_blocks.".count)
        }
        let topMap: [String: String] = [
            "x_embedder": "patch_in",
            "pos_embed.proj": "patch_in",
            "img_in": "patch_in",
            "ref_x_embedder": "ref_patch_in",
            "context_embedder": "text_proj",
            "txt_in": "text_proj",
            "time_text_embed": "time_proj",
            "norm_out": "final_norm",
            "proj_out": "vel_head",
        ]
        if let hit = topMap[cur] { return hit }
        let subRules: [(String, String)] = [
            (".attn.to_out.0", ".out_proj"),
            (".attn.to_out", ".out_proj"),
            (".attn.norm_q", ".q_norm"),
            (".attn.norm_k", ".k_norm"),
            (".ff.net.0.proj", ".mlp_in"),
            (".ff.net.2", ".mlp_out"),
        ]
        for (from, to) in subRules where cur.contains(from) {
            cur = cur.replacingOccurrences(of: from, with: to)
        }
        return cur
    }

    private static func splitQKVSlot(base: String) -> (prefix: String, slot: String)? {
        let suffixes: [(String, String)] = [
            (".attn.to_q", "q"), (".attn.to_k", "k"), (".attn.to_v", "v"),
            (".to_q", "q"), (".to_k", "k"), (".to_v", "v"),
        ]
        for (suf, slot) in suffixes where base.hasSuffix(suf) {
            var prefix = String(base.dropLast(suf.count))
            if prefix.hasPrefix("transformer_blocks.") {
                prefix = "blocks." + prefix.dropFirst("transformer_blocks.".count)
            }
            return (prefix, slot)
        }
        return nil
    }

    private static func stripPrefix(_ key: String) -> String {
        var cur = key
        for prefix in prefixes where cur.hasPrefix(prefix) {
            cur = String(cur.dropFirst(prefix.count))
        }
        return cur
    }

    private static func splitSuffix(_ key: String) -> (base: String, suffix: String) {
        for suffix in suffixes where key.hasSuffix(suffix) {
            return (String(key.dropLast(suffix.count)), suffix)
        }
        return (key, "")
    }
}

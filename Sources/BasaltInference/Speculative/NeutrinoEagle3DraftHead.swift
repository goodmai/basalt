import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct NeutrinoDraftProposal: Sendable, Equatable {
    public let tokens: [Int]
    public let draftLogits: [[Float]]
    public let confidences: [Float]
    public let disabledByContextCutoff: Bool

    public init(tokens: [Int], draftLogits: [[Float]], confidences: [Float], disabledByContextCutoff: Bool) {
        self.tokens = tokens
        self.draftLogits = draftLogits
        self.confidences = confidences
        self.disabledByContextCutoff = disabledByContextCutoff
    }

    public var count: Int { tokens.count }
    public var isEmpty: Bool { tokens.isEmpty }
}

public struct NeutrinoDraftRolloutOptions: Sendable, Equatable {
    public let maxSteps: Int
    public let temperature: Float
    public let seed: UInt64
    public let minConfidence: Float

    public init(
        maxSteps: Int = NeutrinoEagle3DraftLimits.maxAllowedDraftTokens,
        temperature: Float = 0,
        seed: UInt64 = 0,
        minConfidence: Float = 0
    ) {
        self.maxSteps = maxSteps
        self.temperature = temperature
        self.seed = seed
        self.minConfidence = minConfidence
    }
}

final class NeutrinoEagle3DraftLayer: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let windowSize: Int
    let rope: RoPE
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(hiddenSize: Int, intermediateSize: Int, attention: NeutrinoEagle3AttentionConfig, windowSize: Int) {
        self.heads = attention.numAttentionHeads
        self.kvHeads = attention.numKeyValueHeads
        self.headDim = attention.headDim
        self.scale = 1.0 / Float(attention.headDim).squareRoot()
        self.windowSize = windowSize
        self.rope = RoPE(dimensions: attention.headDim, traditional: false, base: 1_000_000)
        self._inputNorm.wrappedValue = RMSNorm(dimensions: hiddenSize, eps: 1e-6)
        self._qProj.wrappedValue = Linear(hiddenSize, attention.numAttentionHeads * attention.headDim, bias: false)
        self._kProj.wrappedValue = Linear(hiddenSize, attention.numKeyValueHeads * attention.headDim, bias: false)
        self._vProj.wrappedValue = Linear(hiddenSize, attention.numKeyValueHeads * attention.headDim, bias: false)
        self._oProj.wrappedValue = Linear(attention.numAttentionHeads * attention.headDim, hiddenSize, bias: false)
        self._postAttentionNorm.wrappedValue = RMSNorm(dimensions: hiddenSize, eps: 1e-6)
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: KVCacheSimple?) -> MLXArray {
        let normed = inputNorm(x)
        let (batch, length) = (normed.dim(0), normed.dim(1))
        var q = qProj(normed).reshaped(batch, length, heads, headDim).transposed(0, 2, 1, 3)
        var k = kProj(normed).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3)
        var v = vProj(normed).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3)
        let offset = cache?.offset ?? 0
        q = rope(q, offset: offset)
        k = rope(k, offset: offset)
        if let cache { (k, v) = cache.update(keys: k, values: v) }
        let retained = length + min(windowSize - 1, k.dim(2) - length)
        if k.dim(2) > retained {
            let start = k.dim(2) - retained
            k = k[0..., 0..., start..., 0...]
            v = v[0..., 0..., start..., 0...]
        }
        let mask: MLXFast.ScaledDotProductAttentionMaskMode
        if length == 1 {
            mask = .none
        } else if retained > windowSize {
            mask = .array(createCausalMask(n: length, offset: retained - length, windowSize: windowSize))
        } else {
            mask = .causal
        }
        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mask)
        let h = x + oProj(attn.transposed(0, 2, 1, 3).reshaped(batch, length, heads * headDim))
        let mlpIn = postAttentionNorm(h)
        return h + downProj(MLXNN.silu(gateProj(mlpIn)) * upProj(mlpIn))
    }
}

public final class NeutrinoEagle3DraftHead: Module {
    public let header: NeutrinoEagle3Header
    public let shortlistVocabIds: [Int]?
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "hidden_norm") public var hiddenNorm: RMSNorm
    @ModuleInfo(key: "embed_norm") public var embedNorm: RMSNorm
    @ModuleInfo(key: "fc_fuse") public var fcFuse: Linear
    @ModuleInfo(key: "tap_fuse") public var tapFuse: Linear?
    @ModuleInfo(key: "layers") var layers: [NeutrinoEagle3DraftLayer]
    @ModuleInfo(key: "final_norm") public var finalNorm: RMSNorm
    @ModuleInfo(key: "lm_head") public var lmHead: Linear
    @ModuleInfo(key: "conf_head") public var confHead: Linear

    public init(header: NeutrinoEagle3Header, shortlistVocabIds: [Int]? = nil) throws(NeutrinoEagle3Error) {
        let valid = try header.validated()
        try Self.validateShortlist(shortlistVocabIds, for: valid)
        self.header = valid
        self.shortlistVocabIds = shortlistVocabIds
        let hidden = valid.hiddenSize
        let tapCount = max(1, valid.attention.targetLayerIds.count)
        self._embedTokens.wrappedValue = Embedding(embeddingCount: valid.vocabSize, dimensions: hidden)
        self._hiddenNorm.wrappedValue = RMSNorm(dimensions: hidden, eps: 1e-6)
        self._embedNorm.wrappedValue = RMSNorm(dimensions: hidden, eps: 1e-6)
        self._fcFuse.wrappedValue = Linear(hidden * 2, hidden, bias: false)
        self._tapFuse.wrappedValue = tapCount > 1 ? Linear(hidden * tapCount, hidden, bias: false) : nil
        self._layers.wrappedValue = Self.makeLayers(valid)
        self._finalNorm.wrappedValue = RMSNorm(dimensions: hidden, eps: 1e-6)
        self._lmHead.wrappedValue = Linear(hidden, valid.shape.outputVocabSize, bias: false)
        self._confHead.wrappedValue = Linear(hidden, 1, bias: true)
        super.init()
    }

    public var verifiedVocabSize: Int {
        shortlistVocabIds != nil ? header.vocabSize : header.shape.outputVocabSize
    }

    public func fuseTargetTaps(_ taps: [MLXArray]) throws(NeutrinoEagle3Error) -> MLXArray {
        let expected = max(1, header.attention.targetLayerIds.count)
        guard taps.count == expected, let first = taps.first else {
            throw .invalidGeometry("tap count \(taps.count) != expected \(expected)")
        }
        let refShape = first.shape
        guard refShape.last == header.hiddenSize, refShape.allSatisfy({ $0 > 0 }),
              taps.allSatisfy({ $0.shape == refShape && $0.dtype == first.dtype }) else {
            throw .invalidGeometry("inconsistent target tap shape or dtype")
        }
        if expected == 1 { return first }
        guard let tapFuse else { throw .invalidGeometry("missing target tap projection") }
        let joined = MLX.concatenated(taps, axis: -1)
        return tapFuse(joined)
    }

    public func stepHidden(hiddenState: MLXArray, tokenEmbedding: MLXArray, caches: [KVCacheSimple]?) -> MLXArray {
        let fusedInput = MLX.concatenated([hiddenNorm(hiddenState), embedNorm(tokenEmbedding)], axis: -1)
        var h = fcFuse(fusedInput)
        for index in 0 ..< layers.count {
            let layerCache = caches.flatMap { index < $0.count ? $0[index] : nil }
            h = layers[index](h, cache: layerCache)
        }
        return h
    }

    public func draftLogits(from hiddenState: MLXArray) -> MLXArray {
        let raw = lmHead(finalNorm(hiddenState)).asType(.float32)
        let cap = header.attention.finalLogitSoftcapping
        return cap > 0 ? MLX.tanh(raw / cap) * cap : raw
    }

    public func confidenceScore(from hiddenState: MLXArray) -> Float {
        let score = MLX.sigmoid(confHead(finalNorm(hiddenState)).asType(.float32))
        eval(score)
        return score.reshaped(-1)[0].item(Float.self)
    }

    private static func validateShortlist(_ ids: [Int]?, for header: NeutrinoEagle3Header) throws(NeutrinoEagle3Error) {
        guard let ids else { return }
        guard ids.count == header.shape.outputVocabSize else {
            throw .invalidGeometry("shortlistVocabIds count \(ids.count) != \(header.shape.outputVocabSize)")
        }
        var seen: Set<Int> = []
        seen.reserveCapacity(ids.count)
        for tokenId in ids {
            guard tokenId >= 0, tokenId < header.vocabSize, seen.insert(tokenId).inserted else {
                throw .invalidGeometry("invalid or duplicate shortlist token ID \(tokenId)")
            }
        }
    }

    private static func makeLayers(_ header: NeutrinoEagle3Header) -> [NeutrinoEagle3DraftLayer] {
        var result: [NeutrinoEagle3DraftLayer] = []
        result.reserveCapacity(header.numLayers)
        for idx in 0 ..< header.numLayers {
            let window = idx < header.attention.layerWindows.count ? header.attention.layerWindows[idx] : 1024
            result.append(
                NeutrinoEagle3DraftLayer(
                    hiddenSize: header.hiddenSize,
                    intermediateSize: header.intermediateSize,
                    attention: header.attention,
                    windowSize: window
                )
            )
        }
        return result
    }
}

extension NeutrinoEagle3DraftHead {
    public func proposeDrafts(
        hiddenStates: MLXArray,
        tokenEmbeddings: MLXArray,
        contextLength: Int,
        options: NeutrinoDraftRolloutOptions = NeutrinoDraftRolloutOptions()
    ) throws(NeutrinoEagle3Error) -> NeutrinoDraftProposal {
        guard options.temperature.isFinite, options.temperature >= 0 else {
            throw .invalidVerificationInput("temperature \(options.temperature) must be finite and >= 0")
        }
        guard header.isDraftActive(contextLength: contextLength) else {
            return NeutrinoDraftProposal(tokens: [], draftLogits: [], confidences: [], disabledByContextCutoff: true)
        }
        let steps = header.effectiveDraftSteps(requested: options.maxSteps, contextLength: contextLength)
        guard steps > 0 else {
            return NeutrinoDraftProposal(tokens: [], draftLogits: [], confidences: [], disabledByContextCutoff: false)
        }
        var currentHidden = try lastTokenState(hiddenStates, label: "hiddenStates")
        var currentEmbed = try lastTokenState(tokenEmbeddings, label: "tokenEmbeddings")
        let caches = (0 ..< layers.count).map { _ in KVCacheSimple() }
        var rng = SplitMix64(seed: options.seed)
        var (tokens, allLogits, confidences) = ([Int](), [[Float]](), [Float]())
        tokens.reserveCapacity(steps)
        allLogits.reserveCapacity(steps)
        confidences.reserveCapacity(steps)
        for step in 0 ..< steps {
            let outcome = try runRolloutStep(
                hidden: &currentHidden,
                embedding: currentEmbed,
                caches: caches,
                step: step,
                temperature: options.temperature,
                rng: &rng
            )
            tokens.append(outcome.token)
            allLogits.append(outcome.logits)
            confidences.append(outcome.confidence)
            if options.minConfidence > 0, outcome.confidence < options.minConfidence { break }
            if step + 1 < steps {
                currentEmbed = embedTokens(MLXArray([Int32(outcome.token)]).reshaped(1, 1))
            }
        }
        return NeutrinoDraftProposal(tokens: tokens, draftLogits: allLogits, confidences: confidences, disabledByContextCutoff: false)
    }

    public func verify(
        proposal: NeutrinoDraftProposal,
        targetLogits: MLXArray,
        temperature: Float = 0,
        seed: UInt64 = 0
    ) throws(NeutrinoEagle3Error) -> NeutrinoVerificationResult {
        let rows = try extractTargetLogitRows(targetLogits, expectedSteps: proposal.count + 1)
        return try verify(proposal: proposal, targetLogits: rows, temperature: temperature, seed: seed)
    }

    public func verify(
        proposal: NeutrinoDraftProposal,
        targetLogits: [[Float]],
        temperature: Float = 0,
        seed: UInt64 = 0
    ) throws(NeutrinoEagle3Error) -> NeutrinoVerificationResult {
        try NeutrinoRejectionSampler.verify(
            draftTokens: proposal.tokens,
            draftLogits: proposal.draftLogits,
            targetLogits: targetLogits,
            temperature: temperature,
            seed: seed
        )
    }

    @discardableResult
    public static func rollbackCaches(_ caches: [any KVCache], verification: NeutrinoVerificationResult) -> Int {
        let trimCount = verification.kvRollbackCount
        guard trimCount > 0, !caches.isEmpty else { return 0 }
        var trimmedFirst = 0
        for index in 0 ..< caches.count {
            let removed = caches[index].trim(trimCount)
            if index == 0 { trimmedFirst = removed }
        }
        return trimmedFirst
    }

    private func runRolloutStep(
        hidden: inout MLXArray,
        embedding: MLXArray,
        caches: [KVCacheSimple],
        step: Int,
        temperature: Float,
        rng: inout SplitMix64
    ) throws(NeutrinoEagle3Error) -> (token: Int, logits: [Float], confidence: Float) {
        hidden = stepHidden(hiddenState: hidden, tokenEmbedding: embedding, caches: caches)
        let logitsTensor = draftLogits(from: hidden)
        let confTensor = MLX.sigmoid(confHead(finalNorm(hidden)).asType(.float32))
        eval(logitsTensor, confTensor)
        let localLogits = logitsTensor.reshaped(-1).asArray(Float.self)
        let confidence = confTensor.reshaped(-1)[0].item(Float.self)
        let localToken = try NeutrinoRejectionSampler.sampleToken(
            logits: localLogits,
            temperature: temperature,
            rng: &rng,
            position: step
        )
        let (globalToken, alignedLogits) = alignToTargetVocab(localToken: localToken, localLogits: localLogits)
        return (globalToken, alignedLogits, confidence)
    }

    private func lastTokenState(_ tensor: MLXArray, label: String) throws(NeutrinoEagle3Error) -> MLXArray {
        guard tensor.ndim == 2 || tensor.ndim == 3 else {
            throw .invalidGeometry("\(label) must be 2D or 3D, got \(tensor.ndim)D")
        }
        guard tensor.dim(-1) == header.hiddenSize else {
            throw .invalidGeometry("\(label) hidden dim \(tensor.dim(-1)) != \(header.hiddenSize)")
        }
        if tensor.ndim == 2 {
            guard tensor.dim(0) > 0 else { throw .invalidGeometry("\(label) has zero length") }
            return tensor[(tensor.dim(0) - 1)..., 0...].expandedDimensions(axis: 0)
        }
        guard tensor.dim(0) == 1, tensor.dim(1) > 0 else {
            throw .invalidGeometry("\(label) expects batch=1 and length>0, got \(tensor.shape)")
        }
        return tensor[0..., (tensor.dim(1) - 1)..., 0...]
    }

    private func alignToTargetVocab(localToken: Int, localLogits: [Float]) -> (Int, [Float]) {
        guard let shortlistVocabIds else { return (localToken, localLogits) }
        let globalToken = shortlistVocabIds[localToken]
        var expanded = [Float](repeating: -.infinity, count: header.vocabSize)
        for index in 0 ..< shortlistVocabIds.count { expanded[shortlistVocabIds[index]] = localLogits[index] }
        return (globalToken, expanded)
    }

    private func extractTargetLogitRows(_ targetLogits: MLXArray, expectedSteps: Int) throws(NeutrinoEagle3Error) -> [[Float]] {
        let matrix: MLXArray
        if targetLogits.ndim == 2 {
            matrix = targetLogits
        } else if targetLogits.ndim == 3, targetLogits.dim(0) == 1 {
            matrix = targetLogits[0]
        } else {
            throw .invalidVerificationInput("targetLogits must have shape [steps+1, vocab] or [1, steps+1, vocab]")
        }
        guard matrix.dim(0) == expectedSteps else {
            throw .invalidVerificationInput("targetLogits length \(matrix.dim(0)) != expected \(expectedSteps)")
        }
        let vocab = matrix.dim(1)
        guard vocab == verifiedVocabSize else {
            throw .invalidVerificationInput("targetLogits vocab \(vocab) != expected vocab \(verifiedVocabSize)")
        }
        let f32 = MLX.contiguous(matrix.asType(.float32))
        eval(f32)
        let flat = f32.asArray(Float.self)
        var rows: [[Float]] = []
        rows.reserveCapacity(expectedSteps)
        for step in 0 ..< expectedSteps {
            let start = step * vocab
            rows.append(Array(flat[start ..< (start + vocab)]))
        }
        return rows
    }
}

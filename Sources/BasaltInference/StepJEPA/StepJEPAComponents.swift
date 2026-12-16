import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class StepJEPAComponents: Module {
    public let hiddenDim: Int
    public let bottleneckDim: Int

    @ModuleInfo(key: "role_embeddings") public var roleEmbeddings: Embedding
    @ModuleInfo(key: "pred_down") var predDown: Linear
    @ModuleInfo(key: "pred_up") var predUp: Linear
    @ModuleInfo(key: "halt_head") public var haltHead: Linear

    public init(hiddenDim: Int, bottleneckDim: Int? = nil) {
        self.hiddenDim = hiddenDim
        let resolvedBottleneck = bottleneckDim ?? max(16, min(256, hiddenDim / 4))
        self.bottleneckDim = resolvedBottleneck
        self._roleEmbeddings.wrappedValue = Embedding(
            embeddingCount: StepJEPARole.allCases.count,
            dimensions: hiddenDim
        )
        self._predDown.wrappedValue = Linear(hiddenDim, resolvedBottleneck, bias: true)
        self._predUp.wrappedValue = Linear(resolvedBottleneck, hiddenDim, bias: true)
        self._haltHead.wrappedValue = Linear(hiddenDim, 1, bias: true)
        super.init()
    }

    public func roleVector(_ role: StepJEPARole, dtype: DType) -> MLXArray {
        let idx = MLXArray([Int32(role.tokenIndex)])
        return roleEmbeddings(idx).asType(dtype)
    }

    public func predictNext(_ latent: MLXArray, withRoleMask: Bool = true) -> MLXArray {
        let roleBias = withRoleMask ? roleVector(.predict, dtype: latent.dtype).reshaped(1, 1, hiddenDim) : MLXArray.zeros([1, 1, hiddenDim], dtype: latent.dtype)
        let shifted = latent + roleBias
        let delta = predUp(geluApproximate(predDown(shifted)))
        return latent + delta
    }

    public func haltLogit(_ latent: MLXArray) -> MLXArray {
        haltHead(latent).squeezed(axis: -1)
    }

    public func haltProbability(_ latent: MLXArray) -> MLXArray {
        sigmoid(haltLogit(latent).asType(.float32))
    }

    public func makeConfiguration(rank: Int, request: StepJEPATrainRequest, photonIntegration: Bool) -> StepJEPAConfig {
        var config = StepJEPAConfig(
            hiddenDim: hiddenDim,
            latentDim: hiddenDim,
            loraRank: rank,
            emaDecay: request.emaDecay,
            photonIntegration: photonIntegration
        )
        config.lambdaJEPA = request.lambdaJEPA
        config.lambdaSigReg = request.lambdaSigReg
        config.lambdaDecode = request.lambdaDecode
        config.lambdaAnswer = request.lambdaAnswer
        config.lambdaHalt = request.lambdaHalt
        config.maxLatentSteps = request.maxLatentSteps
        config.haltThreshold = 0.85
        return config
    }

    static func loadIfPresent(from directory: URL, hiddenDim: Int) throws(BasaltError) -> StepJEPAComponents? {
        let resolved = directory.resolvingSymlinksInPath()
        let weightsURL = resolved.appending(component: StepJEPAConfig.weightsFileName)
        guard FileManager.default.fileExists(atPath: weightsURL.path) else { return nil }
        let weights: [String: MLXArray]
        do {
            weights = try MLX.loadArrays(url: weightsURL, stream: .cpu)
        } catch {
            throw .weightsCorrupted(path: weightsURL.path, reason: "stepjepa: failed to load \(StepJEPAConfig.weightsFileName): \(error.localizedDescription)")
        }
        for (name, tensor) in weights {
            let finite = MLX.all(MLX.isFinite(tensor.asType(.float32)))
            eval(finite)
            guard finite.item(Bool.self) else {
                throw .weightsCorrupted(path: weightsURL.path, reason: "stepjepa: weight '\(name)' contains NaN or Inf")
            }
        }
        let bottleneck = weights["pred_down.weight"]?.dim(0)
        let comps = StepJEPAComponents(hiddenDim: hiddenDim, bottleneckDim: bottleneck)
        do {
            try comps.update(parameters: ModuleParameters.unflattened(weights), verify: [.noUnusedKeys, .shapeMismatch])
            eval(comps)
        } catch {
            throw .weightsCorrupted(path: weightsURL.path, reason: "stepjepa: incompatible \(StepJEPAConfig.weightsFileName): \(error.localizedDescription)")
        }
        return comps
    }
}

public struct StepJEPASegmentInput: Sendable {
    public var role: StepJEPARole
    public var tokenIds: [Int32]
    public var parentSegment: Int?

    public init(role: StepJEPARole, tokenIds: [Int32], parentSegment: Int? = nil) {
        self.role = role
        self.tokenIds = tokenIds
        self.parentSegment = parentSegment
    }
}

public enum StepJEPAForward {
    public static func additiveAttentionMask(segments: [StepJEPAMaskPlanner.Segment], dtype: DType = .float32) -> MLXArray {
        let grid = StepJEPAMaskPlanner.adjacency(segments: segments)
        let seqLen = grid.count
        guard seqLen > 0 else { return MLXArray.zeros([1, 1, 0, 0], dtype: dtype) }
        var values: [Float] = []
        values.reserveCapacity(seqLen * seqLen)
        for row in grid {
            for allowed in row {
                values.append(allowed ? 0.0 : -1e9)
            }
        }
        return MLXArray(values, [1, 1, seqLen, seqLen]).asType(dtype)
    }

    public static func encodeMaskedSegments(
        model: Module,
        components: StepJEPAComponents,
        inputs: [StepJEPASegmentInput]
    ) throws(BasaltError) -> (hiddenStates: MLXArray, segmentRanges: [Range<Int>]) {
        guard !inputs.isEmpty else {
            throw .invalidRequestStructure(details: "stepjepa: at least one segment is required")
        }
        var allIds: [Int32] = []
        var roleIds: [Int32] = []
        var descriptors: [StepJEPAMaskPlanner.Segment] = []
        var ranges: [Range<Int>] = []
        for seg in inputs {
            let start = allIds.count
            allIds.append(contentsOf: seg.tokenIds)
            roleIds.append(contentsOf: Array(repeating: Int32(seg.role.tokenIndex), count: seg.tokenIds.count))
            descriptors.append(StepJEPAMaskPlanner.Segment(role: seg.role, length: seg.tokenIds.count, parentSegment: seg.parentSegment))
            ranges.append(start ..< allIds.count)
        }
        let idsArray = MLXArray(allIds, [1, allIds.count])
        let rolesArray = MLXArray(roleIds, [1, roleIds.count])
        let backbone = LeJEPABackbone.headlessBackbone(of: model)
        guard let embed = childUnary(of: backbone, key: "embed_tokens"),
              let norm = childUnary(of: backbone, key: "norm") else {
            throw .invalidRequestStructure(details: "stepjepa: model backbone lacks embed_tokens/norm")
        }
        let blocks = LeJEPABackbone.layers(of: backbone)
        let kvHeads = (model as? KVCacheDimensionProvider)?.kvHeads
        var hidden = embed(idsArray)
        let roleBias = components.roleEmbeddings(rolesArray).asType(hidden.dtype)
        hidden = hidden + roleBias
        let mask = additiveAttentionMask(segments: descriptors, dtype: hidden.dtype)
        for (idx, block) in blocks.enumerated() {
            let kvHint = kvHeads.flatMap { idx < $0.count ? $0[idx] : nil }
            hidden = forwardBlock(block, hidden, mask: .array(mask), positionOffset: 0, kvHeadsHint: kvHint)
        }
        return (norm(hidden), ranges)
    }

    private static func isSegmentVisible(
        _ seg: StepJEPASegmentInput,
        at idx: Int,
        for query: StepJEPASegmentInput,
        targetIndex: Int
    ) -> Bool {
        if idx == targetIndex { return true }
        switch query.role {
        case .encode, .decode: return query.parentSegment == idx
        case .predict: return seg.role == .encode || seg.role == .predict
        case .answer: return seg.role == .encode || seg.role == .predict || query.parentSegment == idx
        }
    }

    public static func encodeUnmaskedReferenceSegment(
        model: Module,
        components: StepJEPAComponents,
        inputs: [StepJEPASegmentInput],
        targetSegmentIndex: Int
    ) throws(BasaltError) -> MLXArray {
        guard inputs.indices.contains(targetSegmentIndex) else {
            throw .invalidRequestStructure(details: "stepjepa: targetSegmentIndex out of bounds")
        }
        let query = inputs[targetSegmentIndex]
        let visible = (0 ... targetSegmentIndex).filter { idx in
            isSegmentVisible(inputs[idx], at: idx, for: query, targetIndex: targetSegmentIndex)
        }
        var concatIds: [Int32] = []
        var concatRoles: [Int32] = []
        var targetSliceStart = 0
        for idx in visible {
            if idx == targetSegmentIndex { targetSliceStart = concatIds.count }
            let seg = inputs[idx]
            concatIds.append(contentsOf: seg.tokenIds)
            concatRoles.append(contentsOf: Array(repeating: Int32(seg.role.tokenIndex), count: seg.tokenIds.count))
        }
        let idsArray = MLXArray(concatIds, [1, concatIds.count])
        let rolesArray = MLXArray(concatRoles, [1, concatRoles.count])
        let backbone = LeJEPABackbone.headlessBackbone(of: model)
        guard let embed = childUnary(of: backbone, key: "embed_tokens"),
              let norm = childUnary(of: backbone, key: "norm") else {
            throw .invalidRequestStructure(details: "stepjepa: model backbone lacks embed_tokens/norm")
        }
        let blocks = LeJEPABackbone.layers(of: backbone)
        let kvHeads = (model as? KVCacheDimensionProvider)?.kvHeads
        var hidden = embed(idsArray) + components.roleEmbeddings(rolesArray).asType(embed(idsArray).dtype)
        for (idx, block) in blocks.enumerated() {
            let kvHint = kvHeads.flatMap { idx < $0.count ? $0[idx] : nil }
            hidden = forwardBlock(block, hidden, mask: .causal, positionOffset: 0, kvHeadsHint: kvHint)
        }
        let normed = norm(hidden)
        return normed[0..., targetSliceStart ..< concatIds.count, 0...]
    }

    public static func projectLogits(model: Module, hidden: MLXArray) -> MLXArray {
        if let photon = model as? PHOTONModel {
            return photon.projectLogits(hidden)
        }
        if let head = childUnary(of: model, key: "lm_head") {
            return head(hidden)
        }
        let inner = LeJEPABackbone.headlessBackbone(of: model)
        if let embed = childModule(of: inner, key: "embed_tokens") as? Embedding {
            return embed.asLinear(hidden)
        }
        return hidden
    }

    static func childModule(of module: Module, key: String) -> Module? {
        if case .value(let child) = module.children()[key] { return child }
        return nil
    }

    static func childUnary(of module: Module, key: String) -> (any UnaryLayer)? {
        childModule(of: module, key: key) as? any UnaryLayer
    }

    static func forwardBlock(
        _ block: Module,
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        positionOffset: Int,
        ropeCache: KVCache? = nil,
        kvHeadsHint: Int? = nil
    ) -> MLXArray {
        guard let inputNorm = childUnary(of: block, key: "input_layernorm"),
              let postAttnNorm = childUnary(of: block, key: "post_attention_layernorm"),
              let attn = childModule(of: block, key: "self_attn"),
              let mlpMod = childModule(of: block, key: "mlp") else {
            return x
        }
        let r = StepJEPAAttentionSupport.forwardAttention(
            attn,
            inputNorm(x),
            mask: mask,
            positionOffset: positionOffset,
            cache: ropeCache,
            kvHeadsHint: kvHeadsHint
        )
        if let preFF = childUnary(of: block, key: "pre_feedforward_layernorm"),
           let postFF = childUnary(of: block, key: "post_feedforward_layernorm") {
            let h = x + postAttnNorm(r)
            return h + postFF(StepJEPAAttentionSupport.forwardMLP(mlpMod, preFF(h)))
        }
        let h = x + r
        return h + StepJEPAAttentionSupport.forwardMLP(mlpMod, postAttnNorm(h))
    }

    static func resolveHeadDim(
        attn: Module,
        qNorm: Module?,
        kNorm: Module? = nil,
        qOutDim: Int = 0,
        kOutDim: Int = 0,
        kvHeadsHint: Int? = nil
    ) -> Int {
        StepJEPAAttentionSupport.resolveHeadDim(
            attn: attn,
            qNorm: qNorm,
            kNorm: kNorm,
            qOutDim: qOutDim,
            kOutDim: kOutDim,
            kvHeadsHint: kvHeadsHint
        )
    }
}

private struct StepJEPAAttentionHints {
    var headDim: Int?
    var kvHeads: Int?
    var qHeads: Int?
    var scale: Float?

    static func inspect(_ attn: Module) -> StepJEPAAttentionHints {
        var hints = StepJEPAAttentionHints()
        collect(from: attn, into: &hints)
        for child in Mirror(reflecting: attn).children where child.label == "args" || child.label == "config" {
            collect(from: child.value, into: &hints)
        }
        return hints
    }

    private static func collect(from value: Any, into hints: inout StepJEPAAttentionHints) {
        for child in Mirror(reflecting: value).children {
            guard let label = child.label else { continue }
            switch label {
            case "effectiveHeadDim", "headDim", "headDimensions", "head_dim", "resolvedHeadDimensions":
                if hints.headDim == nil, let v = child.value as? Int, v > 0 { hints.headDim = v }
            case "nKvHeads", "kvHeads", "numKeyValueHeads", "nKVHeads", "numKVHeads":
                if hints.kvHeads == nil, let v = child.value as? Int, v > 0 { hints.kvHeads = v }
            case "nHeads", "attentionHeads", "numHeads", "numAttentionHeads":
                if hints.qHeads == nil, let v = child.value as? Int, v > 0 { hints.qHeads = v }
            case "scale":
                if hints.scale == nil, let v = child.value as? Float, v.isFinite, v > 0 { hints.scale = v }
            default:
                break
            }
        }
    }
}

private enum StepJEPAAttentionSupport {
    static func forwardAttention(
        _ attn: Module,
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        positionOffset: Int,
        cache: KVCache?,
        kvHeadsHint: Int?
    ) -> MLXArray {
        guard let wq = StepJEPAForward.childUnary(of: attn, key: "q_proj"),
              let wk = StepJEPAForward.childUnary(of: attn, key: "k_proj"),
              let wv = StepJEPAForward.childUnary(of: attn, key: "v_proj"),
              let wo = StepJEPAForward.childUnary(of: attn, key: "o_proj") ?? StepJEPAForward.childUnary(of: attn, key: "out_proj"),
              let rope = StepJEPAForward.childModule(of: attn, key: "rope") as? any OffsetLayer else {
            return x
        }
        let (b, l) = (x.dim(0), x.dim(1))
        let qNorm = StepJEPAForward.childUnary(of: attn, key: "q_norm") ?? StepJEPAForward.childUnary(of: attn, key: "q_layernorm")
        let kNorm = StepJEPAForward.childUnary(of: attn, key: "k_norm") ?? StepJEPAForward.childUnary(of: attn, key: "k_layernorm")
        let qProjOut = wq(x)
        let kProjOut = wk(x)
        let headDim = resolveHeadDim(
            attn: attn,
            qNorm: qNorm,
            kNorm: kNorm,
            qOutDim: qProjOut.dim(-1),
            kOutDim: kProjOut.dim(-1),
            kvHeadsHint: kvHeadsHint
        )
        var q = qProjOut.reshaped(b, l, -1, headDim)
        var k = kProjOut.reshaped(b, l, -1, headDim)
        let v = wv(x).reshaped(b, l, -1, headDim).transposed(0, 2, 1, 3)
        if let qNorm { q = qNorm(q) }
        if let kNorm { k = kNorm(k) }
        let offset = cache?.offset ?? positionOffset
        q = rope(q.transposed(0, 2, 1, 3), offset: offset)
        k = rope(k.transposed(0, 2, 1, 3), offset: offset)
        let (finalK, finalV) = cache.map { $0.update(keys: k, values: v) } ?? (k, v)
        let scale = pow(Float(headDim), -0.5)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: finalK, values: finalV, scale: scale, mask: mask
        ).transposed(0, 2, 1, 3).reshaped(b, l, -1)
        return wo(attended)
    }

    static func resolveHeadDim(
        attn: Module,
        qNorm: Module?,
        kNorm: Module?,
        qOutDim: Int,
        kOutDim: Int,
        kvHeadsHint: Int?
    ) -> Int {
        if let weight = qNorm?.parameters().flattened().first?.1, weight.dim(-1) > 0 {
            return weight.dim(-1)
        }
        if let weight = kNorm?.parameters().flattened().first?.1, weight.dim(-1) > 0 {
            return weight.dim(-1)
        }
        let hints = StepJEPAAttentionHints.inspect(attn)
        if let explicit = hints.headDim { return explicit }
        if let kv = kvHeadsHint ?? hints.kvHeads, kv > 0, kOutDim > 0, kOutDim.isMultiple(of: kv) {
            return kOutDim / kv
        }
        if let qh = hints.qHeads, qh > 0, qOutDim > 0, qOutDim.isMultiple(of: qh) {
            return qOutDim / qh
        }
        if let scale = hints.scale {
            let derived = Int((1.0 / (scale * scale)).rounded())
            if derived > 0, kOutDim == 0 || kOutDim.isMultiple(of: derived) {
                return derived
            }
        }
        if kOutDim > 0, !kOutDim.isMultiple(of: 64) { return kOutDim }
        return 64
    }

    static func forwardMLP(_ mlp: Module, _ x: MLXArray) -> MLXArray {
        if let unary = mlp as? any UnaryLayer {
            return unary(x)
        }
        if let gate = StepJEPAForward.childUnary(of: mlp, key: "gate_proj"),
           let up = StepJEPAForward.childUnary(of: mlp, key: "up_proj"),
           let down = StepJEPAForward.childUnary(of: mlp, key: "down_proj") {
            return down(silu(gate(x)) * up(x))
        }
        return x
    }
}

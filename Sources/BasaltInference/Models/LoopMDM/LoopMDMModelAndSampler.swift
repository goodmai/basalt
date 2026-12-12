import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct LoopMDMLayerCounts: Codable, Equatable, Sendable {
    public let prelude: Int
    public let core: Int
    public let coda: Int

    public init(prelude: Int = 1, core: Int = 2, coda: Int = 1) {
        self.prelude = max(0, prelude)
        self.core = max(1, core)
        self.coda = max(0, coda)
    }
}

public struct LoopMDMConfiguration: Codable, Equatable, Sendable {
    public let vocabularySize: Int
    public let hiddenSize: Int
    public let heads: Int
    public let kvHeads: Int
    public let intermediateSize: Int
    public let preludeLayers: Int
    public let coreLayers: Int
    public let codaLayers: Int
    public let rmsNormEps: Float
    public let ropeTheta: Float

    public init(
        vocabularySize: Int,
        hiddenSize: Int,
        heads: Int,
        kvHeads: Int,
        intermediateSize: Int,
        layerCounts: LoopMDMLayerCounts = LoopMDMLayerCounts()
    ) {
        self.vocabularySize = vocabularySize
        self.hiddenSize = hiddenSize
        self.heads = heads
        self.kvHeads = kvHeads
        self.intermediateSize = intermediateSize
        self.preludeLayers = layerCounts.prelude
        self.coreLayers = layerCounts.core
        self.codaLayers = layerCounts.coda
        self.rmsNormEps = 1e-5
        self.ropeTheta = 10_000.0
    }

    public var headDim: Int {
        heads > 0 ? hiddenSize / heads : 0
    }
}

public final class LoopMDMBlock: Module {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let scale: Float
    let rope: RoPE
    @ModuleInfo(key: "attn_norm") var attentionNorm: RMSNorm
    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "v_proj") var wv: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear
    @ModuleInfo(key: "ff_norm") var feedForwardNorm: RMSNorm
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    public init(_ config: LoopMDMConfiguration) {
        self.heads = config.heads
        self.kvHeads = config.kvHeads
        self.headDim = config.headDim
        self.scale = pow(Float(config.headDim), -0.5)
        self.rope = RoPE(dimensions: config.headDim, traditional: false, base: config.ropeTheta)
        _attentionNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _wq.wrappedValue = Linear(config.hiddenSize, config.heads * config.headDim, bias: false)
        _wk.wrappedValue = Linear(config.hiddenSize, config.kvHeads * config.headDim, bias: false)
        _wv.wrappedValue = Linear(config.hiddenSize, config.kvHeads * config.headDim, bias: false)
        _wo.wrappedValue = Linear(config.heads * config.headDim, config.hiddenSize, bias: false)
        _feedForwardNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _gate.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        _up.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        _down.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let n = attentionNorm(x)
        let q = rope(wq(n).reshaped(batch, length, heads, headDim).transposed(0, 2, 1, 3))
        let k = rope(wk(n).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3))
        let v = wv(n).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3)
        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
        let h = x + wo(attn.transposed(0, 2, 1, 3).reshaped(batch, length, heads * headDim))
        let f = feedForwardNorm(h)
        return h + down(silu(gate(f)) * up(f))
    }
}

public final class LoopMDMModel: Module {
    public let config: LoopMDMConfiguration
    @ModuleInfo(key: "embed_tokens") public var embedTokens: Embedding
    @ModuleInfo(key: "prelude") public var prelude: [LoopMDMBlock]
    @ModuleInfo(key: "looped_core") public var loopedCore: [LoopMDMBlock]
    @ModuleInfo(key: "core_norm") public var coreNorm: RMSNorm
    @ModuleInfo(key: "coda") public var coda: [LoopMDMBlock]
    @ModuleInfo(key: "norm") public var norm: RMSNorm
    @ModuleInfo(key: "lm_head") public var lmHead: Linear

    public init(_ config: LoopMDMConfiguration) {
        self.config = config
        _embedTokens.wrappedValue = Embedding(embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        _prelude.wrappedValue = (0 ..< config.preludeLayers).map { _ in LoopMDMBlock(config) }
        _loopedCore.wrappedValue = (0 ..< config.coreLayers).map { _ in LoopMDMBlock(config) }
        _coreNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _coda.wrappedValue = (0 ..< config.codaLayers).map { _ in LoopMDMBlock(config) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
    }

    public func forwardGuarded(
        tokens: MLXArray,
        loopDepth: Int,
        safeBridgePolicy: SafeBridgeLoopPolicy,
        refusalBridge: SafeBridgeRefusalBridgeConfig? = nil
    ) throws(SafeBridgePolicyError) -> (logits: MLXArray, loopResult: SafeBridgeExecutionResult) {
        var h = embedTokens(tokens)
        for layer in prelude {
            h = layer(h)
        }
        var policy = safeBridgePolicy
        policy.maxLoops = max(policy.minLoops, loopDepth)
        let controller = try SafeBridgeLoopController(policy: policy, refusalBridge: refusalBridge)
        let loopResult = try controller.run(initialState: h) { [loopedCore, coreNorm] state, _ in
            var next = state
            for layer in loopedCore {
                next = layer(next)
            }
            return coreNorm(next)
        }
        var out = loopResult.hiddenState
        for layer in coda {
            out = layer(out)
        }
        let logits = lmHead(norm(out))
        return (logits, loopResult)
    }
}

public struct LoopMDMSamplingResult: Equatable, Sendable {
    public let tokens: [Int]
    public let generatedTokens: [Int]
    public let maskCountsByStep: [Int]
    public let loopStepsExecutedByStep: [Int]
    public let safeBridgeFallbackSteps: Int
}

public struct LoopMDMSamplerOptions: Equatable, Sendable {
    public let safeBridgePolicy: SafeBridgeLoopPolicy
    public let refusalBridge: SafeBridgeRefusalBridgeConfig?
    public let temperature: Float
    public let seed: UInt64

    public init(
        safeBridgePolicy: SafeBridgeLoopPolicy = SafeBridgeLoopPolicy(),
        refusalBridge: SafeBridgeRefusalBridgeConfig? = nil,
        temperature: Float = 0.0,
        seed: UInt64 = 42
    ) {
        self.safeBridgePolicy = safeBridgePolicy
        self.refusalBridge = refusalBridge
        self.temperature = max(0, temperature)
        self.seed = seed
    }
}

public enum LoopMDMRefinementSampler {
    public static func sample(
        model: LoopMDMModel,
        promptTokens: [Int],
        schedule: LoopMDMSchedule,
        options: LoopMDMSamplerOptions = LoopMDMSamplerOptions()
    ) throws -> LoopMDMSamplingResult {
        let checked = try schedule.validated()
        let plans = checked.allStepPlans()
        let promptLen = promptTokens.count
        var canvas = initializeCanvas(promptTokens: promptTokens, schedule: checked, seed: options.seed)
        var maskedFlags = [Bool](repeating: true, count: checked.sequenceLength)
        var maskCounts: [Int] = []
        var loopSteps: [Int] = []
        var fallbackCount = 0

        for plan in plans {
            let input = MLXArray(canvas.map(Int32.init))[.newAxis, 0...]
            let (fullLogits, loopResult) = try model.forwardGuarded(
                tokens: input,
                loopDepth: plan.loopDepth,
                safeBridgePolicy: options.safeBridgePolicy,
                refusalBridge: options.refusalBridge
            )
            if loopResult.usedFallback { fallbackCount += 1 }
            loopSteps.append(loopResult.stepsExecuted)

            let genLogits = fullLogits[0, promptLen ..< (promptLen + checked.sequenceLength), 0...].asType(.float32)
            let stepSample = sampleLogits(
                genLogits,
                noiseMode: checked.noiseMode,
                temperature: options.temperature,
                seed: options.seed &+ UInt64(plan.step) &* 0x9E37_79B9_7F4A_7C15
            )
            applyPlanStep(
                plan: plan,
                promptLength: promptLen,
                sample: stepSample,
                canvas: &canvas,
                maskedFlags: &maskedFlags,
                noiseMode: checked.noiseMode
            )
            maskCounts.append(maskedFlags.filter { $0 }.count)
        }

        return LoopMDMSamplingResult(
            tokens: canvas,
            generatedTokens: Array(canvas[promptLen ..< (promptLen + checked.sequenceLength)]),
            maskCountsByStep: maskCounts,
            loopStepsExecutedByStep: loopSteps,
            safeBridgeFallbackSteps: fallbackCount
        )
    }
}

extension LoopMDMRefinementSampler {
    private struct StepTokenSample {
        let tokens: [Int]
        let confidences: [Float]
    }

    private static func initializeCanvas(
        promptTokens: [Int],
        schedule: LoopMDMSchedule,
        seed: UInt64
    ) -> [Int] {
        switch schedule.noiseMode {
        case .masked(let maskTokenId):
            return promptTokens + [Int](repeating: maskTokenId, count: schedule.sequenceLength)
        case .uniform(let vocabSize):
            let key = MLXRandom.key(seed)
            let randIds = MLXRandom.randInt(low: 0, high: vocabSize, [schedule.sequenceLength], key: key)
            eval(randIds)
            return promptTokens + randIds.asArray(Int32.self).map(Int.init)
        }
    }

    private static func sampleLogits(
        _ logits: MLXArray,
        noiseMode: DiscreteNoiseMode,
        temperature: Float,
        seed: UInt64
    ) -> StepTokenSample {
        let maskedLogits = suppressMaskTokenIfNeeded(logits, noiseMode: noiseMode)
        let logProbs = maskedLogits - logSumExp(maskedLogits, axis: -1, keepDims: true)
        let probs = exp(logProbs)
        let chosen: MLXArray
        if temperature > 1e-6 {
            let uniform = MLXRandom.uniform(Float(1e-6) ..< Float(1.0 - 1e-6), maskedLogits.shape, key: MLXRandom.key(seed))
            let gumbel = -MLX.log(-MLX.log(uniform))
            chosen = argMax(maskedLogits / MLXArray(temperature) + gumbel, axis: -1)
        } else {
            chosen = argMax(maskedLogits, axis: -1)
        }
        let gathered = takeAlong(probs, chosen[.ellipsis, .newAxis], axis: -1).squeezed(axis: -1)
        eval(chosen, gathered)
        return StepTokenSample(
            tokens: chosen.asArray(Int32.self).map(Int.init),
            confidences: gathered.asArray(Float.self)
        )
    }

    private static func suppressMaskTokenIfNeeded(
        _ logits: MLXArray,
        noiseMode: DiscreteNoiseMode
    ) -> MLXArray {
        guard case .masked(let maskTokenId) = noiseMode else { return logits }
        let vocab = logits.dim(-1)
        guard maskTokenId >= 0, maskTokenId < vocab else { return logits }
        let vocabIndices = MLXArray(Array(0 ..< Int32(vocab)))
        let bias = MLX.where(vocabIndices .== Int32(maskTokenId), MLXArray(-Float.infinity), MLXArray(Float(0)))
        return logits + bias
    }

    private static func applyPlanStep(
        plan: LoopMDMStepPlan,
        promptLength: Int,
        sample: StepTokenSample,
        canvas: inout [Int],
        maskedFlags: inout [Bool],
        noiseMode: DiscreteNoiseMode
    ) {
        let currentUnmasked = maskedFlags.filter { !$0 }.count
        let neededUnmasks = max(0, plan.targetUnmaskedCount - currentUnmasked)
        let rankedMasked = maskedFlags.enumerated()
            .filter(\.element)
            .map { (idx: $0.offset, conf: sanitizeConfidence(sample.confidences[$0.offset])) }
            .sorted { $0.conf != $1.conf ? $0.conf > $1.conf : $0.idx < $1.idx }

        let toUnmask = rankedMasked.prefix(neededUnmasks)
        for entry in toUnmask {
            maskedFlags[entry.idx] = false
            canvas[promptLength + entry.idx] = sample.tokens[entry.idx]
        }

        guard plan.maxRemaskCount > 0, case .masked(let maskTokenId) = noiseMode else { return }
        let remaskCandidates = maskedFlags.enumerated()
            .filter { !$0.element }
            .map { (idx: $0.offset, conf: sanitizeConfidence(sample.confidences[$0.offset])) }
            .sorted { $0.conf != $1.conf ? $0.conf < $1.conf : $0.idx < $1.idx }
        let allowedRemask = min(plan.maxRemaskCount, max(0, plan.targetRemainingMasks))
        for entry in remaskCandidates.prefix(allowedRemask) where entry.conf < 0.25 {
            if maskedFlags.filter({ $0 }).count < plan.targetRemainingMasks {
                maskedFlags[entry.idx] = true
                canvas[promptLength + entry.idx] = maskTokenId
            }
        }
    }

    private static func sanitizeConfidence(_ value: Float) -> Float {
        value.isFinite ? min(max(value, 0), 1) : -.infinity
    }
}

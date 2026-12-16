import Foundation
import MLX
import MLXLMCommon

public struct FusedGPUSamplerPenalties: Equatable, Sendable {
    public var repetition: Float
    public var presence: Float
    public var frequency: Float

    public init(repetition: Float = 1.0, presence: Float = 0.0, frequency: Float = 0.0) {
        self.repetition = repetition
        self.presence = presence
        self.frequency = frequency
    }
}

public struct FusedGPUSamplerConfig: Equatable, Sendable {
    public var temperature: Float
    public var topP: Float
    public var topK: Int
    public var minP: Float
    public var penalties: FusedGPUSamplerPenalties
    public var seed: UInt64?

    public var repetitionPenalty: Float { penalties.repetition }
    public var presencePenalty: Float { penalties.presence }
    public var frequencyPenalty: Float { penalties.frequency }

    public init(
        temperature: Float = 0.0,
        topP: Float = 1.0,
        topK: Int = 0,
        minP: Float = 0.0,
        penalties: FusedGPUSamplerPenalties = FusedGPUSamplerPenalties(),
        seed: UInt64? = nil
    ) {
        self.temperature = temperature
        self.topP = topP
        self.topK = max(0, topK)
        self.minP = max(0.0, min(1.0, minP))
        self.penalties = penalties
        self.seed = seed
    }
}

public struct FusedGPUSamplerOutput {
    public let tokenIDs: MLXArray
    public let logprobs: MLXArray
}

public enum FusedGPUSamplerKernel {
    public static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    public static let maxPenaltyTokens = 1024

    public static var isOptInEnabled: Bool {
        ProcessInfo.processInfo.environment["BASALT_FUSED_GPU_SAMPLER"] == "1"
    }

    private static let kernel = MLXFast.metalKernel(
        name: "basalt_fused_gpu_sampler",
        inputNames: ["logits", "penalty_tokens", "params", "meta", "uniforms"],
        outputNames: ["sampled_id", "sampled_logprob"],
        source: FusedGPUSamplerMSL.source,
        header: FusedGPUSamplerMSL.header,
        ensureRowContiguous: true
    )

    public static func isEligible(
        logits: MLXArray,
        penaltyCount: Int,
        config: FusedGPUSamplerConfig
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              logits.ndim >= 1,
              logits.size > 0,
              supportedDTypes.contains(logits.dtype),
              penaltyCount >= 0,
              penaltyCount <= maxPenaltyTokens,
              config.temperature.isFinite,
              config.topP.isFinite,
              config.minP.isFinite
        else { return false }
        let vocab = logits.dim(-1)
        return vocab > 0 && vocab <= Int(Int32.max) && config.topK <= 64
    }

    public static func sample(
        logits: MLXArray,
        config: FusedGPUSamplerConfig,
        penaltyTokens: MLXArray? = nil,
        uniforms: MLXArray? = nil,
        useMetal: Bool = true
    ) -> FusedGPUSamplerOutput {
        let leading = Array(logits.shape.dropLast())
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 0
        guard rows > 0, vocab > 0 else {
            return FusedGPUSamplerOutput(
                tokenIDs: MLXArray.zeros(leading, type: Int32.self),
                logprobs: MLXArray.zeros(leading, type: Float.self)
            )
        }
        let penaltyCount = penaltyTokens?.size ?? 0
        let draw = makeUniforms(rows: rows, provided: uniforms, seed: config.seed)
        guard useMetal, isEligible(logits: logits, penaltyCount: penaltyCount, config: config) else {
            let reason = Device.defaultDevice() == .gpu ? "ineligible_shape_or_dtype" : "cpu_device"
            NativeKernelStatus.recordFallback(.fusedSampler, reason: reason)
            return referenceSample(
                logits: logits, config: config, penaltyTokens: penaltyTokens, uniforms: draw
            )
        }
        let out = dispatchMetal(
            logits: logits.reshaped(rows, vocab),
            rows: rows,
            vocab: vocab,
            config: config,
            penaltyTokens: penaltyTokens,
            uniforms: draw
        )
        NativeKernelStatus.recordMetalHit(.fusedSampler)
        return FusedGPUSamplerOutput(
            tokenIDs: out.tokenIDs.reshaped(leading),
            logprobs: out.logprobs.reshaped(leading)
        )
    }

    private static func dispatchMetal(
        logits: MLXArray,
        rows: Int,
        vocab: Int,
        config: FusedGPUSamplerConfig,
        penaltyTokens: MLXArray?,
        uniforms: MLXArray
    ) -> FusedGPUSamplerOutput {
        let pen = padInt32(penaltyTokens?.reshaped(-1).asType(.int32), minLength: 8)
        let penCount = penaltyTokens?.size ?? 0
        let params = MLXArray([
            config.temperature,
            config.topP,
            config.minP,
            config.repetitionPenalty,
            config.presencePenalty,
            config.frequencyPenalty,
            Float(0),
            Float(0),
        ])
        let meta = MLXArray([
            Int32(penCount),
            Int32(config.topK),
            Int32(vocab),
            Int32(rows),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
        ])
        let paddedUniforms = padFloat32(uniforms.reshaped(-1).asType(.float32), minLength: max(8, rows))
        let outputs = kernel(
            [logits, pen, params, meta, paddedUniforms],
            template: [("T", logits.dtype)],
            grid: (256, rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows], [rows]],
            outputDTypes: [.int32, .float32]
        )
        return FusedGPUSamplerOutput(tokenIDs: outputs[0], logprobs: outputs[1])
    }

    private static func makeUniforms(rows: Int, provided: MLXArray?, seed: UInt64?) -> MLXArray {
        if let provided { return provided.reshaped(rows).asType(.float32) }
        let key = seed.map { MLXRandom.key($0) }
        let raw = MLXRandom.uniform(Float(1e-6) ..< Float(0.999999), [rows], key: key)
        return raw.asType(.float32)
    }

    private static func padInt32(_ array: MLXArray?, minLength: Int) -> MLXArray {
        guard let array, array.size > 0 else { return MLXArray.full([minLength], values: MLXArray(Int32(-1))) }
        if array.size >= minLength { return array }
        let pad = MLXArray.full([minLength - array.size], values: MLXArray(Int32(-1)))
        return concatenated([array, pad], axis: 0)
    }

    private static func padFloat32(_ array: MLXArray, minLength: Int) -> MLXArray {
        if array.size >= minLength { return array }
        let pad = MLXArray.full([minLength - array.size], values: MLXArray(Float(0.5)))
        return concatenated([array, pad], axis: 0)
    }
}

extension FusedGPUSamplerKernel {
    public static func referenceSample(
        logits: MLXArray,
        config: FusedGPUSamplerConfig,
        penaltyTokens: MLXArray? = nil,
        uniforms: MLXArray? = nil
    ) -> FusedGPUSamplerOutput {
        let leading = Array(logits.shape.dropLast())
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 0
        guard rows > 0, vocab > 0 else {
            return FusedGPUSamplerOutput(
                tokenIDs: MLXArray.zeros(leading, type: Int32.self),
                logprobs: MLXArray.zeros(leading, type: Float.self)
            )
        }
        let draw = makeUniforms(rows: rows, provided: uniforms, seed: config.seed)
        let flatLogits = logits.asType(.float32).reshaped(rows, vocab).asArray(Float.self)
        let penList = penaltyTokens?.reshaped(-1).asType(.int32).asArray(Int32.self) ?? []
        let uVals = draw.asArray(Float.self)
        let counts = buildPenaltyHistogram(penList, vocab: vocab)
        var outIDs = [Int32](repeating: 0, count: rows)
        var outLogprobs = [Float](repeating: 0, count: rows)
        for row in 0 ..< rows {
            let slice = Array(flatLogits[(row * vocab) ..< ((row + 1) * vocab)])
            let (id, lp) = sampleRowCPU(
                logits: slice, counts: counts, config: config, u: uVals[row]
            )
            outIDs[row] = Int32(id)
            outLogprobs[row] = lp
        }
        return FusedGPUSamplerOutput(
            tokenIDs: MLXArray(outIDs, leading),
            logprobs: MLXArray(outLogprobs, leading)
        )
    }

    private static func buildPenaltyHistogram(_ tokens: [Int32], vocab: Int) -> [Int: Int] {
        var counts: [Int: Int] = [:]
        for raw in tokens {
            let tok = Int(raw)
            if tok >= 0, tok < vocab {
                counts[tok, default: 0] += 1
            }
        }
        return counts
    }

    private static func applyPenaltiesCPU(
        _ raw: Float,
        count: Int,
        penalties: FusedGPUSamplerPenalties
    ) -> Float {
        var v = raw == .infinity ? Float(65504.0) : raw
        guard count > 0 else { return v }
        if penalties.repetition != 1.0, penalties.repetition > 0.0 {
            v = v < 0 ? v * penalties.repetition : v / penalties.repetition
        }
        if penalties.presence != 0.0 { v -= penalties.presence }
        if penalties.frequency != 0.0 { v -= Float(count) * penalties.frequency }
        return v
    }

    private static func sampleRowCPU(
        logits: [Float],
        counts: [Int: Int],
        config: FusedGPUSamplerConfig,
        u: Float
    ) -> (Int, Float) {
        var adjusted = [Float](repeating: -.infinity, count: logits.count)
        var maxVal: Float = -.infinity
        var argmax = 0
        for i in logits.indices {
            let raw = logits[i]
            if raw.isNaN || raw == -.infinity { continue }
            let v = applyPenaltiesCPU(raw, count: counts[i] ?? 0, penalties: config.penalties)
            adjusted[i] = v
            if v > maxVal {
                maxVal = v
                argmax = i
            }
        }
        guard maxVal > -.infinity else { return (0, 0.0) }
        var totalExp: Float = 0
        for v in adjusted where v > -.infinity {
            let d = v - maxVal
            if d > -88.0 { totalExp += Foundation::exp(d) }
        }
        guard totalExp > 0 else { return (0, 0.0) }
        let logTotal = Foundation::log(totalExp)
        if config.temperature <= 0 {
            return (argmax, -logTotal)
        }
        return selectStochasticCPU(
            adjusted: adjusted, maxVal: maxVal, totalExp: totalExp, logTotal: logTotal,
            config: config, u: min(max(u, 1e-7), 0.9999999)
        )
    }

    private static func selectStochasticCPU(
        adjusted: [Float],
        maxVal: Float,
        totalExp: Float,
        logTotal: Float,
        config: FusedGPUSamplerConfig,
        u: Float
    ) -> (Int, Float) {
        var ranked: [(idx: Int, val: Float)] = []
        ranked.reserveCapacity(adjusted.count)
        for (i, v) in adjusted.enumerated() where v > -.infinity {
            ranked.append((i, v))
        }
        ranked.sort { lhs, rhs in
            if lhs.val != rhs.val { return lhs.val > rhs.val }
            return lhs.idx < rhs.idx
        }
        var keep = ranked.count
        if config.topP > 0, config.topP < 1 {
            var acc: Float = 0
            for (k, item) in ranked.enumerated() {
                let d = item.val - maxVal
                if d > -88.0 { acc += Foundation::exp(d) / totalExp }
                if acc >= config.topP { keep = min(keep, k + 1); break }
            }
        }
        if config.minP > 0 {
            let thresh = maxVal + Foundation::log(config.minP)
            let mKeep = ranked.prefix(while: { $0.val >= thresh }).count
            keep = min(keep, max(1, mKeep))
        }
        if config.topK > 0 { keep = min(keep, config.topK) }
        keep = max(1, keep)
        let kept = ranked.prefix(keep)
        let topVal = kept.first?.val ?? maxVal
        let weights = kept.map { item -> Float in
            let s = min(max((item.val - topVal) / config.temperature, -88.0), 0.0)
            return Foundation::exp(s)
        }
        let target = u * weights.reduce(0, +)
        var running: Float = 0
        for (item, w) in zip(kept, weights) {
            running += w
            if running >= target {
                return (item.idx, (item.val - maxVal) - logTotal)
            }
        }
        let fallback = kept.last ?? (0, maxVal)
        return (fallback.idx, (fallback.val - maxVal) - logTotal)
    }
}

public struct FusedGPUSampler: LogitSampler {
    public let config: FusedGPUSamplerConfig
    private let randomState: MLXRandom.RandomState
    private let penaltyTokens: MLXArray?

    public init(config: FusedGPUSamplerConfig, penaltyTokens: MLXArray? = nil) {
        self.config = config
        self.penaltyTokens = penaltyTokens
        self.randomState = config.seed.map { MLXRandom.RandomState(seed: $0) } ?? MLXRandom.RandomState()
    }

    public func sample(logits: MLXArray) -> MLXArray {
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 1
        let draw = withRandomState(randomState) {
            MLXRandom.uniform(Float(1e-6) ..< Float(0.999999), [rows]).asType(.float32)
        }
        return FusedGPUSamplerKernel.sample(
            logits: logits,
            config: config,
            penaltyTokens: penaltyTokens,
            uniforms: draw
        ).tokenIDs
    }
}

extension GenerateParameters {
    public func fusedGPUSampler(
        presencePenalty: Float = 0.0,
        frequencyPenalty: Float = 0.0,
        penaltyTokens: MLXArray? = nil
    ) -> FusedGPUSampler {
        FusedGPUSampler(
            config: FusedGPUSamplerConfig(
                temperature: temperature,
                topP: topP,
                topK: topK,
                minP: minP,
                penalties: FusedGPUSamplerPenalties(
                    repetition: repetitionPenalty ?? 1.0,
                    presence: presencePenalty,
                    frequency: frequencyPenalty
                ),
                seed: seed
            ),
            penaltyTokens: penaltyTokens
        )
    }
}

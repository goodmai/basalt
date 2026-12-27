import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct PartitionedTopKSamplerConfig: Sendable, Equatable {
    public var topK: Int
    public var topP: Float
    public var minP: Float
    public var temperature: Float
    public var minKeep: Int
    public var penalties: FusedGPUSamplerPenalties
    public var seed: UInt64
    public var positionCounter: UInt64

    public init(
        topK: Int = 64,
        topP: Float = 1.0,
        minP: Float = 0.0,
        temperature: Float = 0.0,
        penalties: FusedGPUSamplerPenalties = FusedGPUSamplerPenalties(),
        seed: UInt64 = 0
    ) {
        self.topK = max(1, min(64, topK))
        self.topP = max(0.0, min(1.0, topP))
        self.minP = max(0.0, min(1.0, minP))
        self.temperature = max(0.0, temperature)
        self.minKeep = 1
        self.penalties = penalties
        self.seed = seed
        self.positionCounter = 0
    }

    public func withPosition(_ positionCounter: UInt64, minKeep: Int = 1) -> PartitionedTopKSamplerConfig {
        var copy = self
        copy.positionCounter = positionCounter
        copy.minKeep = max(1, minKeep)
        return copy
    }
}

public enum PartitionedTopKSamplerKernel {
    public static let maxPartWidth = 4096

    private static let partKernel = MLXFast.metalKernel(
        name: "basalt_samp_part",
        inputNames: ["logits", "bias", "hist", "params", "meta"],
        outputNames: ["cv", "ci"],
        source: PartitionedTopKSamplerMSL.stage1Source,
        header: PartitionedTopKSamplerMSL.header,
        ensureRowContiguous: true
    )

    private static let pickKernel = MLXFast.metalKernel(
        name: "basalt_samp_pick",
        inputNames: ["cv", "ci", "params", "meta"],
        outputNames: ["out_id"],
        source: PartitionedTopKSamplerMSL.stage2Source,
        header: PartitionedTopKSamplerMSL.header,
        ensureRowContiguous: true
    )

    public static func sample(
        logits: MLXArray,
        config: PartitionedTopKSamplerConfig,
        bias: MLXArray? = nil,
        penaltyHistory: MLXArray? = nil,
        useMetal: Bool = true
    ) -> MLXArray {
        let leading = Array(logits.shape.dropLast())
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 0
        guard rows > 0, vocab > 0 else {
            return MLXArray.zeros(leading, type: Int32.self)
        }
        guard useMetal,
              Device.defaultDevice() == .gpu,
              FusedGPUSamplerKernel.supportedDTypes.contains(logits.dtype) else {
            return referenceSample(
                logits: logits,
                config: config,
                bias: bias,
                penaltyHistory: penaltyHistory
            )
        }
        return dispatchMetal(
            logits: logits.reshaped(rows, vocab),
            rows: rows,
            vocab: vocab,
            config: config,
            bias: bias,
            penaltyHistory: penaltyHistory
        ).reshaped(leading)
    }

    private static func dispatchMetal(
        logits: MLXArray,
        rows: Int,
        vocab: Int,
        config: PartitionedTopKSamplerConfig,
        bias: MLXArray?,
        penaltyHistory: MLXArray?
    ) -> MLXArray {
        let parts = max(1, (vocab + maxPartWidth - 1) / maxPartWidth)
        let effectiveK = min(config.topK, max(1, min(64, maxPartWidth / parts)))
        let hasBias = bias != nil && bias?.size == vocab
        let hist2D = normalizedHistory(penaltyHistory, rows: rows)
        let hasPen = hist2D.dim(1) > 0
            && (config.penalties.repetition != 1.0 || config.penalties.presence != 0.0 || config.penalties.frequency != 0.0)
        var flags: UInt32 = 0
        if hasBias { flags |= 1 }
        if config.temperature <= 0 { flags |= 2 }
        if hasPen { flags |= 4 }
        let biasBuf = padMin8Float(hasBias ? bias!.reshaped(vocab).asType(.float32) : MLXArray.zeros([8], type: Float.self))
        let histBuf = padMin8Int32(hasPen ? hist2D.reshaped(-1).asType(.int32) : MLXArray.zeros([8], type: Int32.self))
        let invT: Float = config.temperature > 0 ? 1.0 / config.temperature : 1.0
        let partParams = MLXArray([
            config.topP, config.minP, invT,
            config.penalties.repetition, config.penalties.frequency, config.penalties.presence,
            0, 0,
        ])
        let partMeta = MLXArray([
            UInt32(parts), UInt32(effectiveK), UInt32(max(1, hist2D.dim(1))),
            UInt32(hist2D.dim(1)), flags, UInt32(rows), 0, 0,
        ])
        let partOuts = partKernel(
            [logits, biasBuf, histBuf, partParams, partMeta],
            template: [("T", logits.dtype), ("N", vocab)],
            grid: (parts * 256, rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, parts * effectiveK], [rows, parts * effectiveK]],
            outputDTypes: [.float32, .int32],
            initValue: 0
        )
        let pickMeta = MLXArray([
            UInt32(vocab), UInt32(effectiveK), UInt32(config.minKeep), flags, UInt32(rows),
            UInt32(truncatingIfNeeded: config.seed),
            UInt32(truncatingIfNeeded: config.seed >> 32),
            UInt32(truncatingIfNeeded: config.positionCounter),
            UInt32(truncatingIfNeeded: config.positionCounter >> 32),
        ])
        let pickOuts = pickKernel(
            [padMin8Float(partOuts[0]), padMin8Int32(partOuts[1]), partParams, pickMeta],
            template: [("N", parts * effectiveK)],
            grid: (256, rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows]],
            outputDTypes: [.int32],
            initValue: 0
        )
        return pickOuts[0]
    }

    private static func normalizedHistory(_ history: MLXArray?, rows: Int) -> MLXArray {
        guard let history, history.size > 0 else { return MLXArray.zeros([rows, 0], type: Int32.self) }
        if history.ndim == 1 {
            return broadcast(history.reshaped(1, history.size), to: [rows, history.size]).asType(.int32)
        }
        return history.reshaped(rows, history.size / rows).asType(.int32)
    }

    private static func padMin8Float(_ array: MLXArray) -> MLXArray {
        let flat = contiguous(array).reshaped(-1)
        if flat.size >= 8 { return flat }
        return concatenated([flat, MLXArray.zeros([8 - flat.size], type: Float.self)], axis: 0)
    }

    private static func padMin8Int32(_ array: MLXArray) -> MLXArray {
        let flat = contiguous(array).reshaped(-1)
        if flat.size >= 8 { return flat }
        return concatenated([flat, MLXArray.zeros([8 - flat.size], type: Int32.self)], axis: 0)
    }

    public static func philoxUniform(seed: UInt64, counter: UInt64) -> Float {
        var c0 = UInt32(truncatingIfNeeded: counter)
        var c1 = UInt32(truncatingIfNeeded: counter >> 32)
        var c2 = UInt32(truncatingIfNeeded: seed)
        var c3 = UInt32(truncatingIfNeeded: seed >> 32)
        for i: UInt32 in 0 ..< 10 {
            let p0 = UInt64(0x9E3779B9) &* UInt64(c0)
            let p1 = UInt64(0xBB67AE85) &* UInt64(c2)
            let hi0 = UInt32(truncatingIfNeeded: p0 >> 32)
            let hi1 = UInt32(truncatingIfNeeded: p1 >> 32)
            let lo0 = UInt32(truncatingIfNeeded: p0)
            let lo1 = UInt32(truncatingIfNeeded: p1)
            (c0, c1, c2, c3) = (hi1 ^ c1 ^ i, lo1, hi0 ^ c3, lo0)
        }
        return Float(c0 >> 8) * (1.0 / 16_777_216.0)
    }
}

extension PartitionedTopKSamplerKernel {
    public static func referenceSample(
        logits: MLXArray,
        config: PartitionedTopKSamplerConfig,
        bias: MLXArray? = nil,
        penaltyHistory: MLXArray? = nil
    ) -> MLXArray {
        let leading = Array(logits.shape.dropLast())
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 0
        guard rows > 0, vocab > 0 else { return MLXArray.zeros(leading, type: Int32.self) }
        let flatLogits = logits.asType(.float32).reshaped(rows, vocab).asArray(Float.self)
        let biasVec: [Float]? = (bias?.size == vocab) ? bias?.asType(.float32).asArray(Float.self) : nil
        let histRows = normalizedHistory(penaltyHistory, rows: rows).asArray(Int32.self)
        let histLen = penaltyHistory.map { $0.ndim == 1 ? $0.size : ($0.size / rows) } ?? 0
        let parts = max(1, (vocab + maxPartWidth - 1) / maxPartWidth)
        let effectiveK = min(config.topK, max(1, min(64, maxPartWidth / parts)))
        var picked: [Int32] = []
        picked.reserveCapacity(rows)
        for row in 0 ..< rows {
            let rowLogits = Array(flatLogits[(row * vocab) ..< ((row + 1) * vocab)])
            let rowHist = histLen > 0 ? Array(histRows[(row * histLen) ..< ((row + 1) * histLen)]) : []
            let token = referenceSampleRow(
                logits: rowLogits,
                bias: biasVec,
                history: rowHist,
                config: config,
                effectiveK: effectiveK,
                rowIndex: row
            )
            picked.append(Int32(token))
        }
        return MLXArray(picked, leading)
    }

    private static func referenceSampleRow(
        logits: [Float],
        bias: [Float]?,
        history: [Int32],
        config: PartitionedTopKSamplerConfig,
        effectiveK: Int,
        rowIndex: Int
    ) -> Int {
        var counts: [Int: Int] = [:]
        for tok in history where tok >= 0 && tok < logits.count {
            counts[Int(tok), default: 0] += 1
        }
        var adjusted = [(id: Int, val: Float)]()
        adjusted.reserveCapacity(logits.count)
        for v in 0 ..< logits.count {
            var s = logits[v]
            if let bias { s += bias[v] }
            if let c = counts[v], c > 0 {
                if config.penalties.repetition != 1.0, config.penalties.repetition > 0.0 {
                    s = (s <= 0) ? (s * config.penalties.repetition) : (s / config.penalties.repetition)
                }
                s -= Float(c) * config.penalties.frequency + config.penalties.presence
            }
            adjusted.append((v, s.isNaN ? -.infinity : s))
        }
        adjusted.sort { ($0.val != $1.val) ? ($0.val > $1.val) : ($0.id < $1.id) }
        let k = min(effectiveK, adjusted.count)
        let top = Array(adjusted.prefix(k))
        guard config.temperature > 0 else {
            return top.first.map { $0.val > -.infinity ? $0.id : 0 } ?? 0
        }
        return sampleFilteredTopK(top, config: config, rowIndex: rowIndex)
    }

    private static func sampleFilteredTopK(
        _ top: [(id: Int, val: Float)],
        config: PartitionedTopKSamplerConfig,
        rowIndex: Int
    ) -> Int {
        var keep = top.count
        let mx = top[0].val
        if config.topP > 0, config.topP < 1, mx > -.infinity {
            let sum = top.reduce(Float(0)) { $0 + ($1.val > -.infinity ? exp($1.val - mx) : 0) }
            if sum > 0 {
                var cum: Float = 0
                var cut = top.count
                for i in 0 ..< top.count {
                    if top[i].val > -.infinity { cum += exp(top[i].val - mx) / sum }
                    if cum >= config.topP { cut = i + 1; break }
                }
                keep = max(1, max(min(config.minKeep, top.count), cut))
            }
        }
        if config.minP > 0, top[0].val > -.infinity {
            let thresh = top[0].val + log(config.minP)
            for i in 0 ..< keep where top[i].val < thresh {
                keep = max(1, i)
                break
            }
        }
        let invT = 1.0 / config.temperature
        let smx = top[..<keep].filter { $0.val > -.infinity }.map { $0.val * invT }.max() ?? 0
        let sum = top[..<keep].reduce(Float(0)) { $0 + ($1.val > -.infinity ? exp($1.val * invT - smx) : 0) }
        guard sum > 0 else { return top[keep - 1].id }
        let u = philoxUniform(seed: config.seed, counter: config.positionCounter + UInt64(rowIndex))
        var cum: Float = 0
        for i in 0 ..< keep {
            if top[i].val > -.infinity { cum += exp(top[i].val * invT - smx) / sum }
            if u < cum { return top[i].id }
        }
        return top[keep - 1].id
    }
}

package final class PartitionedTopKSampler: LogitSampler {
    package static let minVocabSize = 256
    package static let seededImplicitTopKMinVocab = 1024
    package static let maxSupportedTopK = 64

    package let temperature: Float
    package let topP: Float
    package let topK: Int
    package let minP: Float
    package let explicitSeed: UInt64?
    package let effectiveSeed: UInt64
    package let fallback: any LogitSampler
    private var positionCounter: UInt64 = 0
    package private(set) var kernelDispatchCount = 0
    package private(set) var fallbackDispatchCount = 0

    package init(parameters: GenerateParameters, fallback: any LogitSampler) {
        self.temperature = parameters.temperature
        self.topP = parameters.topP
        self.topK = max(0, parameters.topK)
        self.minP = max(0.0, parameters.minP)
        self.explicitSeed = parameters.seed
        self.effectiveSeed = parameters.seed ?? UInt64.random(in: 0 ... UInt64.max)
        self.fallback = fallback
    }

    package static func resolveSampler(
        processor: (any LogitProcessor)?,
        parameters: GenerateParameters
    ) -> any LogitSampler {
        let stock = parameters.sampler()
        guard supportsParameters(parameters), supportsProcessor(processor) else {
            return stock
        }
        return PartitionedTopKSampler(parameters: parameters, fallback: stock)
    }

    package static func supportsParameters(_ parameters: GenerateParameters) -> Bool {
        guard parameters.temperature > 0,
              parameters.temperature.isFinite,
              parameters.topP.isFinite,
              parameters.topP >= 0,
              parameters.topP <= 1,
              parameters.minP.isFinite,
              parameters.minP >= 0,
              parameters.minP <= 1,
              parameters.topK >= 0,
              parameters.topK <= maxSupportedTopK else {
            return false
        }
        let usesTopP = parameters.topP > 0 && parameters.topP < 1
        let usesTopK = parameters.topK > 0
        let usesMinP = parameters.minP > 0
        return usesTopP || usesTopK || usesMinP
    }

    package static func supportsProcessor(_ processor: (any LogitProcessor)?) -> Bool {
        guard let processor else { return true }
        if let chain = processor as? LogitProcessorChain {
            return supportsChain(chain)
        }
        if let anchored = processor as? PromptAnchoredProcessor {
            return supportsChain(anchored.chain)
        }
        return supportsSingleProcessor(processor)
    }

    private static func supportsChain(_ chain: LogitProcessorChain) -> Bool {
        guard !chain.hasForcedSource, !chain.hasDecodeHook else { return false }
        return chain.stages.allSatisfy(supportsStage)
    }

    private static func supportsStage(_ stage: LogitStage) -> Bool {
        switch stage {
        case .nonFiniteGuard, .penalty, .repetition, .presence:
            return true
        case .other(let inner):
            return supportsProcessor(inner)
        case .dry, .logitProbe, .noRepeatNGram, .confidence, .jsonConstraint,
             .excludeTopChoices, .dynamicTemperature, .reasoningLoop, .decodeHook:
            return false
        }
    }

    private static func supportsSingleProcessor(_ processor: any LogitProcessor) -> Bool {
        if processor is NonFiniteLogitGuard
            || processor is PenaltyProcessor
            || processor is RepetitionContext
            || processor is PresencePenaltyContext
            || processor is FrequencyPenaltyContext
            || processor is GeneratedTokensPresencePenalty {
            return true
        }
        if let biasProcessor = processor as? LogitBiasProcessor {
            return biasProcessor.bias.entries.allSatisfy(\.bias.isFinite)
        }
        return false
    }

    package func shouldUseKernel(logits: MLXArray, device: Device = Device.defaultDevice()) -> Bool {
        guard device == .gpu,
              logits.ndim >= 1,
              logits.size > 0,
              FusedGPUSamplerKernel.supportedDTypes.contains(logits.dtype) else {
            return false
        }
        let vocab = logits.dim(-1)
        guard vocab >= Self.minVocabSize else { return false }
        let parts = max(1, (vocab + PartitionedTopKSamplerKernel.maxPartWidth - 1) / PartitionedTopKSamplerKernel.maxPartWidth)
        let maxKForVocab = max(1, min(Self.maxSupportedTopK, PartitionedTopKSamplerKernel.maxPartWidth / parts))
        if topK > 0, topK > maxKForVocab { return false }
        if explicitSeed != nil, topK == 0, vocab < Self.seededImplicitTopKMinVocab { return false }
        return true
    }

    package func sample(logits: MLXArray) -> MLXArray {
        guard shouldUseKernel(logits: logits) else {
            fallbackDispatchCount += 1
            return fallback.sample(logits: logits)
        }
        let vocab = logits.dim(-1)
        let rows = max(1, logits.size / vocab)
        let stepPosition = positionCounter
        positionCounter &+= UInt64(rows)
        kernelDispatchCount += 1
        let config = PartitionedTopKSamplerConfig(
            topK: topK > 0 ? topK : Self.maxSupportedTopK,
            topP: topP,
            minP: minP,
            temperature: temperature,
            seed: effectiveSeed
        ).withPosition(stepPosition)
        return PartitionedTopKSamplerKernel.sample(logits: logits, config: config, useMetal: true)
    }
}

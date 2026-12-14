import Foundation

public enum PHOTONTurboStage: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case stage0TeacherCache = "stage0_teacher_cache"
    case stage1CodecWarmup = "stage1_codec_warmup"
    case stage2LatentJEPA = "stage2_latent_jepa"
    case stage3Rho1Decode = "stage3_rho1_decode"

    public var stageIndex: Int {
        switch self {
        case .stage0TeacherCache: 0
        case .stage1CodecWarmup: 1
        case .stage2LatentJEPA: 2
        case .stage3Rho1Decode: 3
        }
    }

    public var usesLMHead: Bool {
        self == .stage1CodecWarmup || self == .stage3Rho1Decode
    }

    public var usesLocalDecoder: Bool {
        self == .stage1CodecWarmup || self == .stage3Rho1Decode
    }

    public var trainsTrunk: Bool {
        self == .stage2LatentJEPA || self == .stage3Rho1Decode
    }

    public var trainsCodec: Bool {
        self == .stage1CodecWarmup || self == .stage3Rho1Decode
    }
}

public enum PHOTONTurboBudgetSpec: String, Codable, Sendable, Equatable, Hashable, CaseIterable {
    case a100_80GB = "a100_80gb"
    case h100_80GB = "h100_80gb"
    case dualA100_80GB = "dual_a100_80gb"

    public var gpuCount: Int {
        switch self {
        case .a100_80GB, .h100_80GB: 1
        case .dualA100_80GB: 2
        }
    }

    public var vramPerGPUBytes: Int64 {
        80 * 1_024 * 1_024 * 1_024
    }

    public var totalVRAMBytes: Int64 {
        Int64(gpuCount) * vramPerGPUBytes
    }

    public var hbmBandwidthGBps: Double {
        switch self {
        case .a100_80GB: 2_039.0
        case .h100_80GB: 3_350.0
        case .dualA100_80GB: 4_078.0
        }
    }

    public var computeTFLOPS: Double {
        switch self {
        case .a100_80GB: 312.0
        case .h100_80GB: 1_979.0
        case .dualA100_80GB: 624.0
        }
    }

    public var supportsNativeFP8: Bool {
        self == .h100_80GB
    }

    public var multiGPUScalingFactor: Double {
        switch self {
        case .a100_80GB: 1.0
        case .h100_80GB: 2.75
        case .dualA100_80GB: 1.85
        }
    }

    public func recommendedBatchSize(for stage: PHOTONTurboStage) -> Int {
        switch (self, stage) {
        case (_, .stage0TeacherCache): 16
        case (.a100_80GB, .stage1CodecWarmup): 16
        case (.a100_80GB, .stage2LatentJEPA): 64
        case (.a100_80GB, .stage3Rho1Decode): 16
        case (.h100_80GB, .stage1CodecWarmup): 32
        case (.h100_80GB, .stage2LatentJEPA): 128
        case (.h100_80GB, .stage3Rho1Decode): 32
        case (.dualA100_80GB, .stage1CodecWarmup): 32
        case (.dualA100_80GB, .stage2LatentJEPA): 128
        case (.dualA100_80GB, .stage3Rho1Decode): 32
        }
    }
}

public struct PHOTONTurboFreezeMask: Sendable, Equatable, Hashable, Codable {
    public let trunkFrozen: Bool
    public let codecFrozen: Bool
    public let lmHeadFrozen: Bool

    public init(trunkFrozen: Bool, codecFrozen: Bool, lmHeadFrozen: Bool) {
        self.trunkFrozen = trunkFrozen
        self.codecFrozen = codecFrozen
        self.lmHeadFrozen = lmHeadFrozen
    }
}

public struct PHOTONTurboLossWeights: Sendable, Equatable, Hashable, Codable {
    public let klWeight: Float
    public let jepaWeight: Float
    public let rho1KeepFraction: Float
    public let recursiveConsistencyWeight: Float
    public let boundaryProtected: Bool

    public init(
        klWeight: Float,
        jepaWeight: Float,
        rho1KeepFraction: Float,
        recursiveConsistencyWeight: Float,
        boundaryProtected: Bool
    ) {
        self.klWeight = klWeight
        self.jepaWeight = jepaWeight
        self.rho1KeepFraction = rho1KeepFraction
        self.recursiveConsistencyWeight = recursiveConsistencyWeight
        self.boundaryProtected = boundaryProtected
    }
}

public struct PHOTONTurboStepPlan: Sendable, Equatable, Hashable, Codable {
    public let stage: PHOTONTurboStage
    public let freezeMask: PHOTONTurboFreezeMask
    public let lossWeights: PHOTONTurboLossWeights
    public let learningRateScale: Float

    public var trunkFrozen: Bool { freezeMask.trunkFrozen }
    public var codecFrozen: Bool { freezeMask.codecFrozen }
    public var lmHeadFrozen: Bool { freezeMask.lmHeadFrozen }
    public var klWeight: Float { lossWeights.klWeight }
    public var jepaWeight: Float { lossWeights.jepaWeight }
    public var rho1KeepFraction: Float { lossWeights.rho1KeepFraction }
    public var recursiveConsistencyWeight: Float { lossWeights.recursiveConsistencyWeight }
    public var boundaryProtected: Bool { lossWeights.boundaryProtected }
    public var usesLMHead: Bool { stage.usesLMHead }
    public var usesLocalDecoder: Bool { stage.usesLocalDecoder }

    public init(
        stage: PHOTONTurboStage,
        freezeMask: PHOTONTurboFreezeMask,
        lossWeights: PHOTONTurboLossWeights,
        learningRateScale: Float = 1.0
    ) {
        self.stage = stage
        self.freezeMask = freezeMask
        self.lossWeights = lossWeights
        self.learningRateScale = learningRateScale
    }
}

public struct PHOTONTurboMemoryEstimate: Sendable, Equatable {
    public let stage: PHOTONTurboStage
    public let budget: PHOTONTurboBudgetSpec
    public let metaContextFactor: Int
    public let trunkSequenceLength: Int
    public let batchSize: Int
    public let parameterBytes: Int64
    public let optimizerStateBytes: Int64
    public let activationBytes: Int64
    public let logitBufferBytes: Int64
    public let totalEstimatedVRAMBytes: Int64
    public let fitsInBudgetVRAM: Bool
    public let estimatedTokensPerSecond: Double
    public let estimatedHoursPerBillionTokens: Double
}

public enum PHOTONRho1SelectorCore: Sendable {
    public static func excessScores(student: [Float], teacher: [Float]) -> [Float] {
        let count = Swift.min(student.count, teacher.count)
        var scores: [Float] = []
        scores.reserveCapacity(count)
        for idx in 0 ..< count {
            scores.append(student[idx] - teacher[idx])
        }
        return scores
    }

    public static func selectTopKMask(
        scores: [Float],
        keepFraction: Float,
        boundaryStride: Int = 0,
        validMask: [Bool]? = nil
    ) -> [Bool] {
        let total = scores.count
        guard total > 0 else { return [] }
        let clampedFraction = keepFraction.isFinite ? Swift.max(0, Swift.min(1, keepFraction)) : 0
        let eligible = eligibleIndices(count: total, validMask: validMask)
        var mask = Array(repeating: false, count: total)
        let keepCount = targetKeepCount(eligibleCount: eligible.count, keepFraction: clampedFraction)
        if keepCount > 0 {
            let ranked = eligible.sorted { lhs, rhs in
                let a = scores[lhs].isFinite ? scores[lhs] : -.infinity
                let b = scores[rhs].isFinite ? scores[rhs] : -.infinity
                if a != b { return a > b }
                return lhs < rhs
            }
            for idx in ranked.prefix(keepCount) {
                mask[idx] = true
            }
        }
        if boundaryStride > 0 {
            for idx in eligible where idx.isMultiple(of: boundaryStride) {
                mask[idx] = true
            }
        }
        return mask
    }

    public static func activeCount(in mask: [Bool]) -> Int {
        var count = 0
        for flag in mask where flag { count += 1 }
        return count
    }

    public static func activeFraction(in mask: [Bool]) -> Float {
        guard !mask.isEmpty else { return 0 }
        return Float(activeCount(in: mask)) / Float(mask.count)
    }

    private static func eligibleIndices(count: Int, validMask: [Bool]?) -> [Int] {
        guard let validMask, validMask.count == count else {
            return Array(0 ..< count)
        }
        var out: [Int] = []
        out.reserveCapacity(count)
        for idx in 0 ..< count where validMask[idx] {
            out.append(idx)
        }
        return out
    }

    private static func targetKeepCount(eligibleCount: Int, keepFraction: Float) -> Int {
        guard eligibleCount > 0, keepFraction > 0 else { return 0 }
        if keepFraction >= 1 { return eligibleCount }
        return Swift.min(eligibleCount, Int((Float(eligibleCount) * keepFraction).rounded(.up)))
    }
}

public enum PHOTONTurboScheduleCore: Sendable {
    public static func stepPlan(
        for stage: PHOTONTurboStage,
        configuration: PHOTONConfiguration,
        progress: Double = 0.0,
        rho1KeepFraction: Float = 0.5
    ) -> PHOTONTurboStepPlan {
        let clampedKeep = rho1KeepFraction.isFinite
            ? Swift.max(0, Swift.min(1, rho1KeepFraction))
            : 0.5
        let lrScale = wsdLearningRateScale(progress: progress)
        switch stage {
        case .stage0TeacherCache:
            return PHOTONTurboStepPlan(
                stage: stage,
                freezeMask: PHOTONTurboFreezeMask(trunkFrozen: true, codecFrozen: true, lmHeadFrozen: true),
                lossWeights: PHOTONTurboLossWeights(
                    klWeight: 0, jepaWeight: 0, rho1KeepFraction: 0,
                    recursiveConsistencyWeight: 0, boundaryProtected: false
                ),
                learningRateScale: 0
            )
        case .stage1CodecWarmup:
            return PHOTONTurboStepPlan(
                stage: stage,
                freezeMask: PHOTONTurboFreezeMask(trunkFrozen: true, codecFrozen: false, lmHeadFrozen: true),
                lossWeights: PHOTONTurboLossWeights(
                    klWeight: 1, jepaWeight: 0, rho1KeepFraction: 1,
                    recursiveConsistencyWeight: configuration.recursiveLossAlpha, boundaryProtected: false
                ),
                learningRateScale: lrScale
            )
        case .stage2LatentJEPA:
            return PHOTONTurboStepPlan(
                stage: stage,
                freezeMask: PHOTONTurboFreezeMask(trunkFrozen: false, codecFrozen: true, lmHeadFrozen: true),
                lossWeights: PHOTONTurboLossWeights(
                    klWeight: 0, jepaWeight: 1, rho1KeepFraction: 0,
                    recursiveConsistencyWeight: 0, boundaryProtected: false
                ),
                learningRateScale: lrScale
            )
        case .stage3Rho1Decode:
            return PHOTONTurboStepPlan(
                stage: stage,
                freezeMask: PHOTONTurboFreezeMask(trunkFrozen: false, codecFrozen: false, lmHeadFrozen: false),
                lossWeights: PHOTONTurboLossWeights(
                    klWeight: 1, jepaWeight: 0, rho1KeepFraction: clampedKeep,
                    recursiveConsistencyWeight: configuration.recursiveLossAlpha, boundaryProtected: true
                ),
                learningRateScale: lrScale
            )
        }
    }

    public static func stageForProgress(
        _ progress: Double,
        stage1Fraction: Double = 0.10,
        stage2Fraction: Double = 0.40
    ) -> PHOTONTurboStage {
        let p = progress.isFinite ? Swift.max(0, Swift.min(1, progress)) : 0
        let s1 = Swift.max(0, Swift.min(1, stage1Fraction))
        let s2 = Swift.max(0, Swift.min(1 - s1, stage2Fraction))
        if p < s1 { return .stage1CodecWarmup }
        if p < s1 + s2 { return .stage2LatentJEPA }
        return .stage3Rho1Decode
    }

    public static func wsdLearningRateScale(
        progress: Double,
        warmupFraction: Double = 0.05,
        stableFraction: Double = 0.75
    ) -> Float {
        let p = progress.isFinite ? Swift.max(0, Swift.min(1, progress)) : 0
        let warmup = Swift.max(0, Swift.min(1, warmupFraction))
        let stableEnd = Swift.max(warmup, Swift.min(1, warmup + Swift.max(0, stableFraction)))
        if warmup > 0, p < warmup {
            return Float(p / warmup)
        }
        if p < stableEnd {
            return 1.0
        }
        let decaySpan = 1.0 - stableEnd
        guard decaySpan > 0 else { return 0 }
        let decayProgress = Swift.min(1.0, (p - stableEnd) / decaySpan)
        return Float(0.5 * (1.0 + cos(Double.pi * decayProgress)))
    }

    public static func estimate(
        configuration: PHOTONConfiguration,
        stage: PHOTONTurboStage,
        budget: PHOTONTurboBudgetSpec,
        sequenceLength: Int = 2_048,
        batchSize: Int? = nil
    ) -> PHOTONTurboMemoryEstimate {
        let seqLen = Swift.max(1, sequenceLength)
        let batch = Swift.max(1, batchSize ?? budget.recommendedBatchSize(for: stage))
        let metaFactor = Swift.max(1, PHOTONChunkScheduleCore.metaContextFactor(configuration))
        let trunkSeq = Swift.max(1, seqLen / metaFactor)
        let counts = parameterCounts(configuration)
        let ctx = MemoryEstimateInput(
            counts: counts, stage: stage, budget: budget,
            seqLen: seqLen, trunkSeq: trunkSeq, batch: batch, configuration: configuration
        )
        let mem = memoryBreakdown(ctx)
        let total = mem.params + mem.optimizer + mem.activations + mem.logits
        let tps = throughputEstimate(counts: counts, stage: stage, budget: budget, metaFactor: metaFactor)
        let hoursPerB = 1_000_000_000.0 / (Swift.max(1.0, tps) * 3_600.0)
        return PHOTONTurboMemoryEstimate(
            stage: stage,
            budget: budget,
            metaContextFactor: metaFactor,
            trunkSequenceLength: trunkSeq,
            batchSize: batch,
            parameterBytes: mem.params,
            optimizerStateBytes: mem.optimizer,
            activationBytes: mem.activations,
            logitBufferBytes: mem.logits,
            totalEstimatedVRAMBytes: total,
            fitsInBudgetVRAM: total <= budget.totalVRAMBytes,
            estimatedTokensPerSecond: tps,
            estimatedHoursPerBillionTokens: hoursPerB
        )
    }
}

extension PHOTONTurboScheduleCore {
    private struct ParameterCounts {
        let trunk: Int64
        let codec: Int64
        let lmHead: Int64
        var total: Int64 { trunk + codec + lmHead }
    }

    private struct MemoryEstimateInput {
        let counts: ParameterCounts
        let stage: PHOTONTurboStage
        let budget: PHOTONTurboBudgetSpec
        let seqLen: Int
        let trunkSeq: Int
        let batch: Int
        let configuration: PHOTONConfiguration
    }

    private struct MemoryBreakdown {
        let params: Int64
        let optimizer: Int64
        let activations: Int64
        let logits: Int64
    }

    private static func parameterCounts(_ cfg: PHOTONConfiguration) -> ParameterCounts {
        let h = Int64(cfg.hiddenDim)
        let inter = Int64(cfg.intermediateDim)
        let encDim = Int64(cfg.resolvedEncoderEmbedDim)
        let vocab = Int64(cfg.vocabSize)
        let layers = Int64(cfg.numLayers)
        let levels = Int64(cfg.levels)
        let qDim = Int64(cfg.numHeads * cfg.headDim)
        let kvDim = Int64(cfg.numKVHeads * cfg.headDim)
        let block = 2 * qDim * h + 2 * kvDim * h + 3 * h * inter + 2 * h
        let stack = layers * block + h
        let trunk = stack
        let codec = vocab * (encDim + h) + Swift.max(0, levels - 1) * stack + levels * stack
        let lmHead = cfg.tieWordEmbeddings ? Int64(0) : vocab * h
        return ParameterCounts(trunk: trunk, codec: codec, lmHead: lmHead)
    }

    private static func memoryBreakdown(_ input: MemoryEstimateInput) -> MemoryBreakdown {
        let localBatch = Swift.max(1, input.batch / input.budget.gpuCount)
        let h = Int64(input.configuration.hiddenDim)
        let layers = Int64(input.configuration.numLayers)
        let paramBytes = input.counts.total * 2
        let optBytes: Int64 = switch input.stage {
        case .stage0TeacherCache: 0
        case .stage1CodecWarmup: input.counts.codec * 8
        case .stage2LatentJEPA: input.counts.trunk * 8
        case .stage3Rho1Decode: input.counts.total * 8
        }
        let actBytes: Int64 = switch input.stage {
        case .stage0TeacherCache: 0
        case .stage1CodecWarmup: Int64(localBatch * input.seqLen) * h * layers * 4
        case .stage2LatentJEPA: Int64(localBatch * input.trunkSeq) * h * layers * 4
        case .stage3Rho1Decode: Int64(localBatch * input.seqLen) * h * layers * 4
        }
        let logitBytes: Int64 = switch input.stage {
        case .stage0TeacherCache, .stage2LatentJEPA: 0
        case .stage1CodecWarmup, .stage3Rho1Decode:
            Int64(localBatch * Swift.min(input.seqLen, 1_024)) * 64 * 4
        }
        return MemoryBreakdown(
            params: paramBytes,
            optimizer: optBytes,
            activations: actBytes,
            logits: logitBytes
        )
    }

    private static func throughputEstimate(
        counts: ParameterCounts,
        stage: PHOTONTurboStage,
        budget: PHOTONTurboBudgetSpec,
        metaFactor: Int
    ) -> Double {
        let refScale = 12_000_000_000.0 / Double(Swift.max(Int64(1), counts.total))
        let clampedRef = Swift.max(0.25, Swift.min(100.0, refScale))
        let compressionBoost = Double(Swift.max(1, metaFactor))
        let baseA100: Double = switch stage {
        case .stage0TeacherCache: 6_500.0
        case .stage1CodecWarmup: 12_000.0
        case .stage2LatentJEPA: 12_000.0 * Swift.max(1.0, compressionBoost * 0.25)
        case .stage3Rho1Decode: 8_500.0
        }
        let bwFactor = budget.hbmBandwidthGBps / PHOTONTurboBudgetSpec.a100_80GB.hbmBandwidthGBps
        let gpuFactor = 0.55 * budget.multiGPUScalingFactor + 0.45 * bwFactor
        return baseA100 * clampedRef * gpuFactor
    }
}

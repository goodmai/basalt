import Foundation

public enum FineTuningMethod: String, CaseIterable, Codable, Sendable, Identifiable {
    case lora
    case dora
    case qlora
    case qdora
    case qpissa
    case fullSFT
    case dpo
    case grpo
    case kto
    case btx

    public var id: String { rawValue }

    public var titleKey: String {
        switch self {
        case .lora: "studio.finetune.method.lora"
        case .dora: "studio.finetune.method.dora"
        case .qlora: "studio.finetune.method.qlora"
        case .qdora: "studio.finetune.method.qdora"
        case .qpissa: "studio.finetune.method.qpissa"
        case .fullSFT: "studio.finetune.method.fullSFT"
        case .dpo: "studio.finetune.method.dpo"
        case .grpo: "studio.finetune.method.grpo"
        case .kto: "studio.finetune.method.kto"
        case .btx: "studio.finetune.method.btx"
        }
    }

    public var usesAdapter: Bool {
        self != .fullSFT && self != .btx
    }

    public var isQuantizedBase: Bool {
        self == .qlora || self == .qdora || self == .qpissa
    }

    public var isPreferenceOrRL: Bool {
        self == .dpo || self == .grpo || self == .kto
    }

    public var memoryMultiplier: Double {
        switch self {
        case .lora, .qlora: 1.0
        case .dora, .qdora, .qpissa: 1.12
        case .fullSFT: 1.25
        case .dpo, .kto: 1.35
        case .grpo: 1.50
        case .btx: 1.18
        }
    }

    public var stepCostMultiplier: Double {
        switch self {
        case .lora: 1.0
        case .qlora: 1.15
        case .dora, .qpissa: 1.25
        case .qdora: 1.35
        case .fullSFT: 2.4
        case .dpo, .kto: 1.85
        case .grpo: 2.6
        case .btx: 1.45
        }
    }
}

public enum CorpusSourceKind: String, CaseIterable, Codable, Sendable, Identifiable {
    case localJSONL
    case parquet
    case pgn
    case pdn
    case leanMathRepo
    case hfDataset

    public var id: String { rawValue }

    public var titleKey: String {
        switch self {
        case .localJSONL: "studio.finetune.corpus.kind.localJSONL"
        case .parquet: "studio.finetune.corpus.kind.parquet"
        case .pgn: "studio.finetune.corpus.kind.pgn"
        case .pdn: "studio.finetune.corpus.kind.pdn"
        case .leanMathRepo: "studio.finetune.corpus.kind.leanMathRepo"
        case .hfDataset: "studio.finetune.corpus.kind.hfDataset"
        }
    }

    public var defaultLocator: String {
        switch self {
        case .localJSONL: "data/train.jsonl"
        case .parquet: "data/train.parquet"
        case .pgn: "data/games.pgn"
        case .pdn: "data/draughts.pdn"
        case .leanMathRepo: "lean/mathlib"
        case .hfDataset: "org/dataset"
        }
    }

    public var isFormalMath: Bool {
        self == .leanMathRepo
    }
}

public enum FineTuningValidationError: Error, Sendable, Equatable, LocalizedError {
    case blankModelID
    case emptyCorpus
    case blankSourceLocator(id: String)
    case invalidWeight(id: String, value: Double)
    case zeroTotalWeight
    case invalidModelParameters(billions: Double)
    case invalidBitsPerWeight(bits: Double)
    case invalidHardwareProfile(detail: String)
    case invalidHyperparameter(field: String, detail: String)
    case insufficientMemory(requiredGiB: Double, availableGiB: Double)

    public var errorKey: String {
        switch self {
        case .blankModelID: "studio.finetune.error.blankModelID"
        case .emptyCorpus: "studio.finetune.error.emptyCorpus"
        case .blankSourceLocator: "studio.finetune.error.blankSourceLocator"
        case .invalidWeight: "studio.finetune.error.invalidWeight"
        case .zeroTotalWeight: "studio.finetune.error.zeroTotalWeight"
        case .invalidModelParameters: "studio.finetune.error.invalidModelParameters"
        case .invalidBitsPerWeight: "studio.finetune.error.invalidBitsPerWeight"
        case .invalidHardwareProfile: "studio.finetune.error.invalidHardwareProfile"
        case .invalidHyperparameter: "studio.finetune.error.invalidHyperparameter"
        case .insufficientMemory: "studio.finetune.error.insufficientMemory"
        }
    }

    public var errorDescription: String? {
        switch self {
        case .blankModelID: "Select a base model identifier."
        case .emptyCorpus: "Add at least one corpus source."
        case .blankSourceLocator(let id): "Corpus source '\(id)' needs a path or dataset id."
        case .invalidWeight(let id, let value): "Corpus weight for '\(id)' must be finite and non-negative (got \(value))."
        case .zeroTotalWeight: "Corpus source weights must sum to more than zero."
        case .invalidModelParameters(let billions): "Model parameter count must be finite and within (0, 10000]B (got \(billions))."
        case .invalidBitsPerWeight(let bits): "Bits per weight must be finite and within [1, 32] (got \(bits))."
        case .invalidHardwareProfile(let detail): "Invalid hardware profile: \(detail)."
        case .invalidHyperparameter(let field, let detail): "Invalid \(field): \(detail)."
        case .insufficientMemory(let required, let available):
            String(format: "Required %.1f GiB exceeds usable UMA limit %.1f GiB.", required, available)
        }
    }
}

public struct CorpusSourceEntry: Sendable, Codable, Equatable, Identifiable {
    public var id: String
    public var kind: CorpusSourceKind
    public var locator: String
    public var weight: Double

    public init(id: String, kind: CorpusSourceKind, locator: String, weight: Double) {
        self.id = id
        self.kind = kind
        self.locator = locator
        self.weight = weight
    }
}

public struct CorpusSourceMix: Sendable, Codable, Equatable {
    public var entries: [CorpusSourceEntry]
    public var deduplicate: Bool

    public init(entries: [CorpusSourceEntry], deduplicate: Bool = true) {
        self.entries = entries
        self.deduplicate = deduplicate
    }

    public static let defaultMix = CorpusSourceMix(
        entries: [
            CorpusSourceEntry(id: "jsonl-1", kind: .localJSONL, locator: "data/train.jsonl", weight: 0.7),
            CorpusSourceEntry(id: "parquet-1", kind: .parquet, locator: "data/curated.parquet", weight: 0.3),
        ],
        deduplicate: true
    )

    public var containsLeanMathRepo: Bool {
        entries.contains { $0.kind.isFormalMath }
    }

    public func settingLeanMathRepo(
        enabled: Bool,
        locator: String = CorpusSourceKind.leanMathRepo.defaultLocator,
        defaultWeight: Double = 0.15
    ) -> CorpusSourceMix {
        var next = self
        if enabled {
            if !next.containsLeanMathRepo {
                next.entries.append(
                    CorpusSourceEntry(id: "lean-math-1", kind: .leanMathRepo, locator: locator, weight: defaultWeight)
                )
            }
        } else {
            next.entries.removeAll { $0.kind.isFormalMath }
        }
        return next
    }

    public func normalized() throws(FineTuningValidationError) -> CorpusSourceMix {
        guard !entries.isEmpty else { throw .emptyCorpus }
        var maxWeight = 0.0
        for entry in entries {
            guard entry.weight.isFinite, entry.weight >= 0 else {
                throw .invalidWeight(id: entry.id, value: entry.weight)
            }
            if entry.weight > maxWeight { maxWeight = entry.weight }
        }
        guard maxWeight > 0 else { throw .zeroTotalWeight }
        var scaledSum = 0.0
        for entry in entries { scaledSum += entry.weight / maxWeight }
        guard scaledSum.isFinite, scaledSum > 0 else { throw .zeroTotalWeight }
        var normalizedEntries: [CorpusSourceEntry] = []
        normalizedEntries.reserveCapacity(entries.count)
        for entry in entries {
            let fraction = (entry.weight / maxWeight) / scaledSum
            normalizedEntries.append(
                CorpusSourceEntry(id: entry.id, kind: entry.kind, locator: entry.locator, weight: fraction)
            )
        }
        return CorpusSourceMix(entries: normalizedEntries, deduplicate: deduplicate)
    }

    public func validatedAndNormalized() throws(FineTuningValidationError) -> CorpusSourceMix {
        let normalizedMix = try normalized()
        for entry in normalizedMix.entries {
            if entry.locator.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw .blankSourceLocator(id: entry.id)
            }
        }
        return normalizedMix
    }
}

public enum StudioPreset: String, CaseIterable, Codable, Sendable, Identifiable {
    case safe
    case balanced
    case quality

    public var id: String { rawValue }

    public var titleKey: String {
        switch self {
        case .safe: "studio.finetune.preset.safe"
        case .balanced: "studio.finetune.preset.balanced"
        case .quality: "studio.finetune.preset.quality"
        }
    }

    public func hyperparameters(for method: FineTuningMethod) -> StudioHyperparameters {
        let base: (lr: Double, rank: Int, alpha: Int, steps: Int, batch: Int, accum: Int, eval: Int, seq: Int) =
            switch self {
            case .safe: (5e-5, 8, 16, 120, 1, 8, 40, 1024)
            case .balanced: (1e-4, 16, 32, 240, 2, 8, 60, 2048)
            case .quality: (8e-5, 32, 64, 480, 2, 16, 80, 2048)
            }
        let lrScale = method.isPreferenceOrRL ? 0.2 : (method == .fullSFT ? 0.25 : 1.0)
        let usesAdapter = method.usesAdapter
        return StudioHyperparameters(
            learningRate: base.lr * lrScale,
            rank: usesAdapter ? base.rank : 0,
            alpha: usesAdapter ? base.alpha : 0,
            steps: base.steps,
            batch: FineTuningBatch(
                size: base.batch,
                gradAccum: base.accum,
                evalEvery: base.eval,
                sequenceLength: base.seq
            )
        )
    }
}

public struct FineTuningBatch: Sendable, Codable, Equatable {
    public var size: Int
    public var gradAccum: Int
    public var evalEvery: Int
    public var sequenceLength: Int

    public init(size: Int, gradAccum: Int, evalEvery: Int, sequenceLength: Int = 2048) {
        self.size = size
        self.gradAccum = gradAccum
        self.evalEvery = evalEvery
        self.sequenceLength = sequenceLength
    }
}

public struct StudioHyperparameters: Sendable, Codable, Equatable {
    public var learningRate: Double
    public var rank: Int
    public var alpha: Int
    public var steps: Int
    public var batchSize: Int
    public var gradAccum: Int
    public var evalEvery: Int
    public var sequenceLength: Int

    public init(
        learningRate: Double,
        rank: Int,
        alpha: Int,
        steps: Int,
        batch: FineTuningBatch
    ) {
        self.learningRate = learningRate
        self.rank = rank
        self.alpha = alpha
        self.steps = steps
        self.batchSize = batch.size
        self.gradAccum = batch.gradAccum
        self.evalEvery = batch.evalEvery
        self.sequenceLength = batch.sequenceLength
    }

    public func validate(for method: FineTuningMethod) throws(FineTuningValidationError) {
        guard learningRate.isFinite, learningRate > 0, learningRate <= 1e-2 else {
            throw .invalidHyperparameter(field: "learningRate", detail: "must be in (0, 0.01]")
        }
        try validateAdapter(for: method)
        guard steps >= 1, steps <= 100_000 else {
            throw .invalidHyperparameter(field: "steps", detail: "must be in 1...100000")
        }
        guard batchSize >= 1, batchSize <= 64 else {
            throw .invalidHyperparameter(field: "batchSize", detail: "must be in 1...64")
        }
        guard gradAccum >= 1, gradAccum <= 256 else {
            throw .invalidHyperparameter(field: "gradAccum", detail: "must be in 1...256")
        }
        guard evalEvery >= 1, evalEvery <= steps else {
            throw .invalidHyperparameter(field: "evalEvery", detail: "must be in 1...steps")
        }
        guard sequenceLength >= 64, sequenceLength <= 131_072 else {
            throw .invalidHyperparameter(field: "sequenceLength", detail: "must be in 64...131072")
        }
    }

    private func validateAdapter(for method: FineTuningMethod) throws(FineTuningValidationError) {
        if method.usesAdapter {
            guard rank >= 1, rank <= 256 else {
                throw .invalidHyperparameter(field: "rank", detail: "must be in 1...256")
            }
            guard alpha >= 1, alpha <= 512 else {
                throw .invalidHyperparameter(field: "alpha", detail: "must be in 1...512")
            }
        } else if rank != 0 || alpha != 0 {
            throw .invalidHyperparameter(field: "rank", detail: "must be 0 for non-adapter method")
        }
    }
}

public struct FineTuningHardwareProfile: Sendable, Codable, Equatable {
    public var availableUMAGiB: Double
    public var wiredHeadroomFraction: Double
    public var tokensPerSecondBaseline: Double

    public static let defaultProfile = FineTuningHardwareProfile(
        availableUMAGiB: 32.0,
        wiredHeadroomFraction: 0.80,
        tokensPerSecondBaseline: 1800.0
    )

    public init(
        availableUMAGiB: Double,
        wiredHeadroomFraction: Double = 0.80,
        tokensPerSecondBaseline: Double = 1800.0
    ) {
        self.availableUMAGiB = availableUMAGiB
        self.wiredHeadroomFraction = wiredHeadroomFraction
        self.tokensPerSecondBaseline = tokensPerSecondBaseline
    }

    public var usableUMAGiB: Double {
        availableUMAGiB * wiredHeadroomFraction
    }
}

public struct FineTuningResourceRequest: Sendable, Codable, Equatable {
    public var modelParametersBillions: Double
    public var baseBitsPerWeight: Double
    public var method: FineTuningMethod
    public var hyperparameters: StudioHyperparameters
    public var hardware: FineTuningHardwareProfile
    public var deduplicateCorpus: Bool

    public init(
        modelParametersBillions: Double,
        baseBitsPerWeight: Double,
        method: FineTuningMethod,
        hyperparameters: StudioHyperparameters,
        hardware: FineTuningHardwareProfile,
        deduplicateCorpus: Bool
    ) {
        self.modelParametersBillions = modelParametersBillions
        self.baseBitsPerWeight = baseBitsPerWeight
        self.method = method
        self.hyperparameters = hyperparameters
        self.hardware = hardware
        self.deduplicateCorpus = deduplicateCorpus
    }
}

public enum FineTuningFitTier: String, Codable, Sendable, Equatable {
    case comfortable
    case tight
    case exceedsUMA
}

public struct FineTuningEstimate: Sendable, Codable, Equatable {
    public let weightsGiB: Double
    public let optimizerAndAdapterGiB: Double
    public let activationGiB: Double
    public let overheadGiB: Double
    public let totalRequiredGiB: Double
    public let usableUMAGiB: Double
    public let fitTier: FineTuningFitTier
    public let estimatedSeconds: Int

    public var fitsInUMA: Bool {
        fitTier != .exceedsUMA
    }

    public var formattedTotalGiB: String {
        String(format: "%.1f GiB", totalRequiredGiB)
    }

    public var formattedUsableGiB: String {
        String(format: "%.1f GiB", usableUMAGiB)
    }

    public var formattedETA: String {
        let hours = estimatedSeconds / 3600
        let minutes = (estimatedSeconds % 3600) / 60
        let seconds = estimatedSeconds % 60
        if hours > 0 { return String(format: "%dh %02dm", hours, minutes) }
        if minutes > 0 { return String(format: "%dm %02ds", minutes, seconds) }
        return "\(seconds)s"
    }
}

public struct FineTuningPlan: Sendable, Codable, Equatable {
    public let modelID: String
    public let method: FineTuningMethod
    public let preset: StudioPreset
    public let hyperparameters: StudioHyperparameters
    public let corpus: CorpusSourceMix
    public let estimate: FineTuningEstimate
}

public enum FineTuningEstimator {
    public static let bytesPerGiB: Double = 1_073_741_824.0

    public static func gib(fromBytes bytes: Int64) -> Double {
        Double(bytes) / bytesPerGiB
    }

    public static func estimate(_ request: FineTuningResourceRequest) throws(FineTuningValidationError) -> FineTuningEstimate {
        try validateRequest(request)
        let params = request.modelParametersBillions * 1_000_000_000.0
        let weightsGiB = weightBytes(params: params, request: request) / bytesPerGiB
        let optGiB = optimizerBytes(params: params, request: request) / bytesPerGiB
        let actGiB = activationBytes(request: request) / bytesPerGiB
        let overheadGiB = 1.25
        let totalGiB = weightsGiB + optGiB + actGiB + overheadGiB
        let usableGiB = request.hardware.usableUMAGiB
        guard totalGiB.isFinite, usableGiB.isFinite, usableGiB > 0 else {
            throw .invalidHardwareProfile(detail: "non-finite memory estimate")
        }
        let tier: FineTuningFitTier = if totalGiB <= usableGiB * 0.75 {
            .comfortable
        } else if totalGiB <= usableGiB {
            .tight
        } else {
            .exceedsUMA
        }
        return FineTuningEstimate(
            weightsGiB: weightsGiB,
            optimizerAndAdapterGiB: optGiB,
            activationGiB: actGiB,
            overheadGiB: overheadGiB,
            totalRequiredGiB: totalGiB,
            usableUMAGiB: usableGiB,
            fitTier: tier,
            estimatedSeconds: estimatedDurationSeconds(request: request)
        )
    }

    public static func buildPlan(
        modelID: String,
        preset: StudioPreset,
        request: FineTuningResourceRequest,
        corpus: CorpusSourceMix
    ) throws(FineTuningValidationError) -> FineTuningPlan {
        let trimmedModel = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedModel.isEmpty else { throw .blankModelID }
        let normalizedCorpus = try corpus.validatedAndNormalized()
        let est = try estimate(request)
        guard est.fitsInUMA else {
            throw .insufficientMemory(requiredGiB: est.totalRequiredGiB, availableGiB: est.usableUMAGiB)
        }
        return FineTuningPlan(
            modelID: trimmedModel,
            method: request.method,
            preset: preset,
            hyperparameters: request.hyperparameters,
            corpus: normalizedCorpus,
            estimate: est
        )
    }

    private static func validateRequest(_ request: FineTuningResourceRequest) throws(FineTuningValidationError) {
        let paramsB = request.modelParametersBillions
        guard paramsB.isFinite, paramsB > 0, paramsB <= 10_000 else {
            throw .invalidModelParameters(billions: paramsB)
        }
        let bits = request.baseBitsPerWeight
        guard bits.isFinite, bits >= 1, bits <= 32 else {
            throw .invalidBitsPerWeight(bits: bits)
        }
        let hw = request.hardware
        guard hw.availableUMAGiB.isFinite, hw.availableUMAGiB > 0 else {
            throw .invalidHardwareProfile(detail: "available UMA must be positive")
        }
        guard hw.wiredHeadroomFraction.isFinite, hw.wiredHeadroomFraction > 0, hw.wiredHeadroomFraction <= 1.0 else {
            throw .invalidHardwareProfile(detail: "headroom fraction must be in (0, 1]")
        }
        guard hw.tokensPerSecondBaseline.isFinite, hw.tokensPerSecondBaseline > 0 else {
            throw .invalidHardwareProfile(detail: "baseline throughput must be positive")
        }
        try request.hyperparameters.validate(for: request.method)
    }

    private static func weightBytes(params: Double, request: FineTuningResourceRequest) -> Double {
        let effectiveBits: Double = if request.method.isQuantizedBase {
            min(request.baseBitsPerWeight, 4.5)
        } else if request.method == .fullSFT {
            max(request.baseBitsPerWeight, 16.0)
        } else {
            request.baseBitsPerWeight
        }
        return params * (effectiveBits / 8.0)
    }

    private static func optimizerBytes(params: Double, request: FineTuningResourceRequest) -> Double {
        let rawBytes: Double = if request.method.usesAdapter {
            params * min(0.08, Double(request.hyperparameters.rank) * 0.0008 + 0.002) * 14.0
        } else if request.method == .fullSFT {
            params * 16.0
        } else {
            params * 4.0
        }
        return rawBytes * request.method.memoryMultiplier
    }

    private static func activationBytes(request: FineTuningResourceRequest) -> Double {
        let hp = request.hyperparameters
        let tokens = Double(hp.batchSize) * Double(hp.sequenceLength)
        let widthScale = max(0.5, sqrt(request.modelParametersBillions / 7.0))
        let methodScale = request.method == .fullSFT ? 2.0 : 1.0
        return tokens * widthScale * 262_144.0 * methodScale
    }

    private static func estimatedDurationSeconds(request: FineTuningResourceRequest) -> Int {
        let hp = request.hyperparameters
        let stepTokens = Double(hp.batchSize) * Double(hp.gradAccum) * Double(hp.sequenceLength)
        let evalPasses = Double(hp.steps / max(1, hp.evalEvery))
        let evalTokens = evalPasses * Double(hp.batchSize) * Double(hp.sequenceLength) * 4.0
        let dedupFactor = request.deduplicateCorpus ? 1.05 : 1.0
        let totalTokens = (stepTokens * Double(hp.steps) + evalTokens) * dedupFactor
        let sizeScale = max(0.05, 7.0 / max(1.0, request.modelParametersBillions))
        let effectiveTPS = request.hardware.tokensPerSecondBaseline * sizeScale / request.method.stepCostMultiplier
        let rawSeconds = totalTokens / effectiveTPS
        guard rawSeconds.isFinite, rawSeconds > 0 else { return 1 }
        return max(1, Int(min(rawSeconds, Double(Int32.max)).rounded(.up)))
    }
}

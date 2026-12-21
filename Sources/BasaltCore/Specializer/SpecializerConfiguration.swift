import Foundation

public enum SpecializerStage: String, Sendable, Codable, CaseIterable, Equatable, Comparable {
    case intakeEDA = "intake_eda"
    case researchFeasibility = "research_feasibility"
    case strategyPitch = "strategy_pitch"
    case dataSplitting = "data_splitting"
    case evaluationSetup = "evaluation_setup"
    case baselineEval = "baseline_eval"
    case strategyExecution = "strategy_execution"
    case finalEval = "final_eval"

    public var order: Int {
        switch self {
        case .intakeEDA: return 1
        case .researchFeasibility: return 2
        case .strategyPitch: return 3
        case .dataSplitting: return 4
        case .evaluationSetup: return 5
        case .baselineEval: return 6
        case .strategyExecution: return 7
        case .finalEval: return 8
        }
    }

    public static func < (lhs: SpecializerStage, rhs: SpecializerStage) -> Bool {
        lhs.order < rhs.order
    }
}

public enum SpecializationStrategy: String, Sendable, Codable, CaseIterable, Equatable {
    case auto
    case sft
    case apo
    case traditionalLinear = "traditional_linear"
}

public enum MetricDirection: String, Sendable, Codable, Equatable {
    case higherIsBetter = "higher_is_better"
    case lowerIsBetter = "lower_is_better"
}

public enum SelectionTiePolicy: String, Sendable, Codable, Equatable {
    case retainBaselineOnTie = "retain_baseline_on_tie"
    case preferCandidateOnTie = "prefer_candidate_on_tie"
}

public enum ExternalHoldoutPolicy: String, Sendable, Codable, Equatable {
    case preserveImmutable = "preserve_immutable"
    case explicitResplitWithProvenance = "explicit_resplit_with_provenance"
}

public enum SpecializerSplitKind: String, Sendable, Codable, Equatable {
    case validation
    case sealedTest = "sealed_test"
}

public enum SpecializerMetricKind: String, Sendable, Codable, CaseIterable, Equatable {
    case auto
    case nll
    case macroF1 = "macro_f1"
    case aucROC = "auc_roc"
    case entityMacroF1 = "entity_macro_f1"
    case mae
    case tokenF1 = "token_f1"
    case rougeL = "rouge_l"
    case sari

    public var direction: MetricDirection {
        (self == .mae || self == .nll) ? .lowerIsBetter : .higherIsBetter
    }
}

public enum CorpusHazardKind: String, Sendable, Codable, Equatable {
    case entityGroupLeakage = "entity_group_leakage"
    case exactDuplicates = "exact_duplicates"
    case severeClassImbalance = "severe_class_imbalance"
    case singletonClass = "singleton_class"
    case promptTargetContradiction = "prompt_target_contradiction"
    case corruptedTargets = "corrupted_targets"
    case literalNullQuirk = "literal_null_quirk"
    case longContextTruncation = "long_context_truncation"
    case temporalOrdering = "temporal_ordering"
    case backgroundTokenSkew = "background_token_skew"
    case smallSampleVariance = "small_sample_variance"
}

public struct CorpusHazard: Sendable, Codable, Equatable {
    public let kind: CorpusHazardKind
    public let severity: String
    public let detail: String
    public let requiredMitigation: String

    public init(kind: CorpusHazardKind, severity: String, detail: String, requiredMitigation: String) {
        self.kind = kind
        self.severity = severity
        self.detail = detail
        self.requiredMitigation = requiredMitigation
    }
}

public struct SpecializerRecord: Sendable, Codable, Equatable {
    public var exampleID: String
    public let rowIndex: Int
    public let prompt: String
    public let target: String
    public var systemPrompt: String?
    public var label: String?
    public var groupKey: String?
    public var timestamp: String?
    public var preassignedSplit: String?

    public init(
        rowIndex: Int,
        prompt: String,
        target: String,
        systemPrompt: String? = nil,
        label: String? = nil,
        groupKey: String? = nil
    ) {
        self.exampleID = "row_\(rowIndex)"
        self.rowIndex = rowIndex
        self.prompt = prompt
        self.target = target
        self.systemPrompt = systemPrompt
        self.label = label
        self.groupKey = groupKey
        self.timestamp = nil
        self.preassignedSplit = nil
    }
}

public struct SplitRatios: Sendable, Codable, Equatable {
    public let trainPercent: Int
    public let validationPercent: Int
    public let testPercent: Int

    public static let standard = SplitRatios(trainPercent: 80, validationPercent: 10, testPercent: 10)

    public init(trainPercent: Int, validationPercent: Int, testPercent: Int) {
        self.trainPercent = trainPercent
        self.validationPercent = validationPercent
        self.testPercent = testPercent
    }

    public static func parse(_ raw: String) throws(BasaltError) -> SplitRatios {
        let parts = raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        guard parts.count == 3,
              let tr = Int(parts[0]),
              let va = Int(parts[1]),
              let te = Int(parts[2]) else {
            throw .invalidRequestStructure(details: "specializer: split ratios must be three integers 'train,val,test' (e.g. 80,10,10)")
        }
        let ratios = SplitRatios(trainPercent: tr, validationPercent: va, testPercent: te)
        try ratios.validate()
        return ratios
    }

    public func validate() throws(BasaltError) {
        guard (1 ... 100).contains(trainPercent),
              (1 ... 100).contains(validationPercent),
              (1 ... 100).contains(testPercent),
              trainPercent + validationPercent + testPercent == 100 else {
            throw .invalidRequestStructure(details: "specializer: split ratios must each lie in 1...100 and sum to 100")
        }
    }
}

public struct SpecializerConfiguration: Sendable, Codable, Equatable {
    public var splitRatios: SplitRatios = .standard
    public var seed: UInt64 = 42
    public var maxSeqLen: Int = 2048
    public var explicitGroupColumn: String? = nil
    public var strategy: SpecializationStrategy = .auto
    public var metric: SpecializerMetricKind = .auto
    public var dedupThreshold: Double = 0.0
    public var packFFD: Bool = false
    public var applyPackedLRFloor: Bool = false
    public var packedBatchLRFloor: Float = 1e-5
    public var classWeightPower: Double = 0.5
    public var spanLossWeight: Float = 1.0
    public var auditorEnabled: Bool = true
    public var auditorMaxRetries: Int = 5
    public var retainBaseline: Bool = true
    public var tiePolicy: SelectionTiePolicy = .retainBaselineOnTie
    public var externalHoldoutPolicy: ExternalHoldoutPolicy = .preserveImmutable
    public var bootstrapDraws: Int = 2000
    public var maxCorpusBytes: Int = 128 * 1024 * 1024

    public static let standard = SpecializerConfiguration()

    public init() {}

    public func validated() throws(BasaltError) -> SpecializerConfiguration {
        try splitRatios.validate()
        guard (16 ... 131_072).contains(maxSeqLen) else {
            throw .invalidRequestStructure(details: "specializer: maxSeqLen must be in 16...131072")
        }
        guard dedupThreshold.isFinite, dedupThreshold >= 0, dedupThreshold <= 1 else {
            throw .invalidRequestStructure(details: "specializer: dedupThreshold must be in [0, 1]")
        }
        guard packedBatchLRFloor.isFinite, packedBatchLRFloor > 0, packedBatchLRFloor <= 1 else {
            throw .invalidRequestStructure(details: "specializer: packedBatchLRFloor must be in (0, 1]")
        }
        guard classWeightPower.isFinite, classWeightPower >= 0, classWeightPower <= 1 else {
            throw .invalidRequestStructure(details: "specializer: classWeightPower must be in [0, 1]")
        }
        guard spanLossWeight.isFinite, spanLossWeight >= 1.0, spanLossWeight <= 10.0 else {
            throw .invalidRequestStructure(details: "specializer: spanLossWeight must be in [1.0, 10.0]")
        }
        guard (1 ... 10).contains(auditorMaxRetries) else {
            throw .invalidRequestStructure(details: "specializer: auditorMaxRetries must be in 1...10")
        }
        guard (100 ... 20_000).contains(bootstrapDraws) else {
            throw .invalidRequestStructure(details: "specializer: bootstrapDraws must be in 100...20000")
        }
        guard maxCorpusBytes > 0, maxCorpusBytes <= 512 * 1024 * 1024 else {
            throw .invalidRequestStructure(details: "specializer: maxCorpusBytes must be in 1...536870912")
        }
        return self
    }
}

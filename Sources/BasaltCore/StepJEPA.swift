import Foundation

public enum StepJEPARole: String, Codable, Sendable, CaseIterable {
    case encode = "enc"
    case predict = "pred"
    case decode = "dec"
    case answer = "ans"

    public var tokenIndex: Int {
        switch self {
        case .encode: 0
        case .predict: 1
        case .decode: 2
        case .answer: 3
        }
    }

    public var marker: String {
        switch self {
        case .encode: "[ENC]"
        case .predict: "[PRED]"
        case .decode: "[DEC]"
        case .answer: "[ANS]"
        }
    }
}

public struct LatentReasoningConfig: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var maxSteps: Int
    public var haltThreshold: Float
    public var decodeSteps: Bool

    public init(
        enabled: Bool = false,
        maxSteps: Int = 8,
        haltThreshold: Float = 0.85,
        decodeSteps: Bool = false
    ) {
        self.enabled = enabled
        self.maxSteps = maxSteps
        self.haltThreshold = haltThreshold
        self.decodeSteps = decodeSteps
    }

    enum CodingKeys: String, CodingKey {
        case enabled
        case maxSteps = "max_steps"
        case haltThreshold = "halt_threshold"
        case decodeSteps = "decode_steps"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
        maxSteps = try c.decodeIfPresent(Int.self, forKey: .maxSteps) ?? 8
        haltThreshold = try c.decodeIfPresent(Float.self, forKey: .haltThreshold) ?? 0.85
        decodeSteps = try c.decodeIfPresent(Bool.self, forKey: .decodeSteps) ?? false
    }

    public func validated() throws(BasaltError) -> LatentReasoningConfig {
        guard (1 ... 64).contains(maxSteps) else {
            throw .invalidRequestStructure(details: "latent_reasoning.max_steps must be in 1...64")
        }
        guard haltThreshold.isFinite, (0.0 ... 1.0).contains(haltThreshold) else {
            throw .invalidRequestStructure(details: "latent_reasoning.halt_threshold must be in [0, 1]")
        }
        return self
    }
}

public struct StepJEPARolloutTrace: Codable, Sendable, Equatable {
    public var stepsExecuted: Int
    public var haltedEarly: Bool
    public var haltProbabilities: [Float]
    public var decodedSteps: [String]?
    public var isolatedKVSlots: Int

    public init(
        stepsExecuted: Int,
        haltedEarly: Bool,
        haltProbabilities: [Float],
        decodedSteps: [String]? = nil,
        isolatedKVSlots: Int
    ) {
        self.stepsExecuted = stepsExecuted
        self.haltedEarly = haltedEarly
        self.haltProbabilities = haltProbabilities
        self.decodedSteps = decodedSteps
        self.isolatedKVSlots = isolatedKVSlots
    }

    enum CodingKeys: String, CodingKey {
        case stepsExecuted = "steps_executed"
        case haltedEarly = "halted_early"
        case haltProbabilities = "halt_probabilities"
        case decodedSteps = "decoded_steps"
        case isolatedKVSlots = "isolated_kv_slots"
    }
}

public struct StepJEPAConfig: Codable, Sendable, Equatable {
    public static let fileName = "stepjepa_config.json"
    public static let weightsFileName = "stepjepa_weights.safetensors"

    public var roleCount: Int = StepJEPARole.allCases.count
    public var hiddenDim: Int
    public var latentDim: Int
    public var loraRank: Int
    public var emaDecay: Float
    public var lambdaJEPA: Float
    public var lambdaSigReg: Float
    public var lambdaDecode: Float
    public var lambdaAnswer: Float
    public var lambdaHalt: Float
    public var maxLatentSteps: Int
    public var haltThreshold: Float
    public var photonIntegration: Bool

    public init(
        hiddenDim: Int,
        latentDim: Int,
        loraRank: Int = 8,
        emaDecay: Float = 0.99,
        photonIntegration: Bool = false
    ) {
        self.hiddenDim = hiddenDim
        self.latentDim = latentDim
        self.loraRank = loraRank
        self.emaDecay = emaDecay
        self.lambdaJEPA = 1.0
        self.lambdaSigReg = 0.04
        self.lambdaDecode = 0.5
        self.lambdaAnswer = 1.0
        self.lambdaHalt = 0.1
        self.maxLatentSteps = 8
        self.haltThreshold = 0.85
        self.photonIntegration = photonIntegration
    }

    enum CodingKeys: String, CodingKey {
        case roleCount = "role_count"
        case hiddenDim = "hidden_dim"
        case latentDim = "latent_dim"
        case loraRank = "lora_rank"
        case emaDecay = "ema_decay"
        case lambdaJEPA = "lambda_jepa"
        case lambdaSigReg = "lambda_sigreg"
        case lambdaDecode = "lambda_decode"
        case lambdaAnswer = "lambda_answer"
        case lambdaHalt = "lambda_halt"
        case maxLatentSteps = "max_latent_steps"
        case haltThreshold = "halt_threshold"
        case photonIntegration = "photon_integration"
    }
}

public struct StepJEPATrainRequest: Codable, Sendable, Equatable {
    public var datasetPath: String
    public var output: String?
    public var rank: Int = 8
    public var layers: [Int]?
    public var loraTopLayers: Int?
    public var batchSize: Int = 8
    public var maxSeqLen: Int = 128
    public var iterations: Int
    public var learningRate: Float = 1e-4
    public var optimizer: TrainingOptimizerKind = .adamw
    public var optimizerOptions: TrainingOptimizerOptions?
    public var weightDecay: Float = 0.01
    public var warmupRatio: Float = 0.05
    public var lambdaJEPA: Float = 1.0
    public var lambdaSigReg: Float = 0.04
    public var lambdaDecode: Float = 0.5
    public var lambdaAnswer: Float = 1.0
    public var lambdaHalt: Float = 0.1
    public var emaDecay: Float = 0.99
    public var maxLatentSteps: Int = 8
    public var maxGradNorm: Float = 1.0
    public var photonTransitionWeight: Float = 0.0

    public var effectiveOptimizerOptions: TrainingOptimizerOptions {
        var resolved = optimizerOptions ?? TrainingOptimizerOptions(kind: optimizer, weightDecay: weightDecay)
        resolved.kind = optimizer
        resolved.weightDecay = weightDecay
        return resolved
    }

    public init(datasetPath: String, iterations: Int) {
        self.datasetPath = datasetPath
        self.iterations = iterations
    }

    public func validated() throws(BasaltError) -> StepJEPATrainRequest {
        func refused(_ reason: String) -> BasaltError { .invalidRequestStructure(details: "train_stepjepa: \(reason)") }
        guard (1 ... 256).contains(rank) else { throw refused("rank must be in 1...256") }
        guard (1 ... 100_000).contains(iterations) else { throw refused("iterations must be in 1...100000") }
        guard (1 ... 1024).contains(batchSize) else { throw refused("batchSize must be in 1...1024") }
        guard (4 ... 4096).contains(maxSeqLen) else { throw refused("maxSeqLen must be in 4...4096") }
        guard learningRate.isFinite, learningRate > 0, learningRate <= 1 else { throw refused("learningRate must be in (0, 1]") }
        guard weightDecay.isFinite, weightDecay >= 0 else { throw refused("weightDecay must be finite and non-negative") }
        guard warmupRatio.isFinite, (0 ... 1).contains(warmupRatio) else { throw refused("warmupRatio must be in [0, 1]") }
        guard emaDecay.isFinite, (0.0 ..< 1.0).contains(emaDecay) else { throw refused("emaDecay must be in [0, 1)") }
        guard (1 ... 64).contains(maxLatentSteps) else { throw refused("maxLatentSteps must be in 1...64") }
        guard maxGradNorm.isFinite, maxGradNorm > 0 else { throw refused("maxGradNorm must be positive") }
        for (label, value) in [
            ("lambdaJEPA", lambdaJEPA), ("lambdaSigReg", lambdaSigReg),
            ("lambdaDecode", lambdaDecode), ("lambdaAnswer", lambdaAnswer),
            ("lambdaHalt", lambdaHalt), ("photonTransitionWeight", photonTransitionWeight),
        ] {
            guard value.isFinite, value >= 0 else { throw refused("\(label) must be finite and non-negative") }
        }
        try effectiveOptimizerOptions.validateAdapterCompatible(prefix: "train_stepjepa")
        return self
    }
}

public struct StepJEPATrainReport: Codable, Sendable, Equatable {
    public var losses: [Float]
    public var jepaLosses: [Float]
    public var sigRegLosses: [Float]
    public var decodeLosses: [Float]
    public var answerLosses: [Float]
    public var haltLosses: [Float]
    public var gradNorms: [Float]
    public var meanHaltProbability: Float
    public var effectiveRankBefore: Double?
    public var effectiveRankAfter: Double?
    public var eppsPulleyAfter: Double?
    public var rankCollapseGuardTriggered: Bool
    public var adapterDirectory: String?
    public var configPath: String?
    public var weightsPath: String?

    public init(
        meanHaltProbability: Float = 0,
        rankCollapseGuardTriggered: Bool = false
    ) {
        self.losses = []
        self.jepaLosses = []
        self.sigRegLosses = []
        self.decodeLosses = []
        self.answerLosses = []
        self.haltLosses = []
        self.gradNorms = []
        self.meanHaltProbability = meanHaltProbability
        self.rankCollapseGuardTriggered = rankCollapseGuardTriggered
    }
}

public struct StepJEPASample: Codable, Sendable, Equatable {
    public var context: String
    public var steps: [String]
    public var answer: String

    public init(context: String, steps: [String], answer: String) {
        self.context = context
        self.steps = steps
        self.answer = answer
    }
}

public struct StepJEPADataset: Sendable, Equatable {
    public var samples: [StepJEPASample]

    public init(samples: [StepJEPASample]) {
        self.samples = samples
    }

    public static func load(from path: String) throws(BasaltError) -> StepJEPADataset {
        let resolved = (path as NSString).expandingTildeInPath
        guard let raw = try? String(contentsOfFile: resolved, encoding: .utf8) else {
            throw .invalidRequestStructure(details: "train_stepjepa: cannot read dataset at \(path)")
        }
        return try parse(jsonl: raw)
    }

    public static func parse(jsonl: String) throws(BasaltError) -> StepJEPADataset {
        let decoder = JSONDecoder()
        var out: [StepJEPASample] = []
        for rawLine in jsonl.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, let data = trimmed.data(using: .utf8) else { continue }
            if let direct = try? decoder.decode(StepJEPASample.self, from: data), !direct.steps.isEmpty {
                out.append(direct)
            } else if let views = try? decoder.decode(ViewsFallback.self, from: data), views.views.count >= 2 {
                let middle = Array(views.views.dropFirst().dropLast())
                let steps = middle.isEmpty ? [views.views[0]] : middle
                out.append(StepJEPASample(context: views.views[0], steps: steps, answer: views.views[views.views.count - 1]))
            }
        }
        guard !out.isEmpty else {
            throw .invalidRequestStructure(details: "train_stepjepa: dataset must contain at least one multi-step reasoning sample")
        }
        return StepJEPADataset(samples: out)
    }

    private struct ViewsFallback: Decodable {
        let views: [String]
    }
}

public enum StepJEPAMaskPlanner: Sendable {
    public struct Segment: Sendable, Equatable {
        public var role: StepJEPARole
        public var length: Int
        public var parentSegment: Int?

        public init(role: StepJEPARole, length: Int, parentSegment: Int? = nil) {
            self.role = role
            self.length = length
            self.parentSegment = parentSegment
        }
    }

    public static func adjacency(segments: [Segment]) -> [[Bool]] {
        let total = segments.reduce(0) { $0 + max(0, $1.length) }
        guard total > 0 else { return [] }
        var offsets: [Range<Int>] = []
        var cursor = 0
        for seg in segments {
            let end = cursor + max(0, seg.length)
            offsets.append(cursor ..< end)
            cursor = end
        }
        var grid = Array(repeating: Array(repeating: false, count: total), count: total)
        for (qIdx, qSeg) in segments.enumerated() {
            for qPos in offsets[qIdx] {
                for (kIdx, _) in segments.enumerated() where canAttend(queryIdx: qIdx, querySegment: qSeg, keyIdx: kIdx, segments: segments) {
                    let upper = qIdx == kIdx ? (qPos + 1) : offsets[kIdx].upperBound
                    for kPos in offsets[kIdx].lowerBound ..< min(upper, offsets[kIdx].upperBound) {
                        grid[qPos][kPos] = true
                    }
                }
            }
        }
        return grid
    }

    private static func canAttend(queryIdx: Int, querySegment: Segment, keyIdx: Int, segments: [Segment]) -> Bool {
        guard keyIdx <= queryIdx else { return false }
        if keyIdx == queryIdx { return true }
        switch querySegment.role {
        case .encode:
            return querySegment.parentSegment == keyIdx
        case .predict:
            return segments[keyIdx].role == .encode || segments[keyIdx].role == .predict
        case .decode:
            return querySegment.parentSegment == keyIdx
        case .answer:
            return segments[keyIdx].role == .encode || segments[keyIdx].role == .predict || querySegment.parentSegment == keyIdx
        }
    }
}

extension GenerationResponse {
    public func withStepJEPATrace(_ trace: StepJEPARolloutTrace?) -> GenerationResponse {
        var copy = self
        copy.stepJEPATrace = trace
        return copy
    }
}

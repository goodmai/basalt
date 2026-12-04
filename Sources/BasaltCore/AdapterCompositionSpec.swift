import Foundation

public enum AdapterMergeStrategy: Sendable, Codable, Equatable {
    case blockStack
    case taskArithmetic(scale: Float = 1.0, svdRank: Int? = nil)
    case ties(density: Float = 0.2, scalingLambda: Float = 1.0, svdRank: Int? = nil)
    case dareLinear(dropRate: Float = 0.5, scalingLambda: Float = 1.0, seed: UInt64 = 42, svdRank: Int? = nil)
    case dareTies(density: Float = 0.2, dropRate: Float = 0.5, scalingLambda: Float = 1.0, seed: UInt64 = 42, svdRank: Int? = nil)

    public func validate(prefix: String = "merge") throws(BasaltError) {
        switch self {
        case .blockStack:
            return
        case .taskArithmetic(let scale, let svdRank):
            try Self.requireFinite(scale, name: "scale", prefix: prefix)
            try Self.validateSVDRank(svdRank, prefix: prefix)
        case .ties(let density, let scalingLambda, let svdRank):
            try Self.validateDensity(density, prefix: prefix)
            try Self.requireFinite(scalingLambda, name: "scalingLambda", prefix: prefix)
            try Self.validateSVDRank(svdRank, prefix: prefix)
        case .dareLinear(let dropRate, let scalingLambda, _, let svdRank):
            try Self.validateDropRate(dropRate, prefix: prefix)
            try Self.requireFinite(scalingLambda, name: "scalingLambda", prefix: prefix)
            try Self.validateSVDRank(svdRank, prefix: prefix)
        case .dareTies(let density, let dropRate, let scalingLambda, _, let svdRank):
            try Self.validateDensity(density, prefix: prefix)
            try Self.validateDropRate(dropRate, prefix: prefix)
            try Self.requireFinite(scalingLambda, name: "scalingLambda", prefix: prefix)
            try Self.validateSVDRank(svdRank, prefix: prefix)
        }
    }

    private static func requireFinite(_ value: Float, name: String, prefix: String) throws(BasaltError) {
        guard value.isFinite else {
            throw .invalidRequestStructure(details: "\(prefix): \(name) must be finite, got \(value)")
        }
    }

    private static func validateDensity(_ density: Float, prefix: String) throws(BasaltError) {
        guard density.isFinite, density > 0, density <= 1.0 else {
            throw .invalidRequestStructure(details: "\(prefix): TIES density must be in (0, 1], got \(density)")
        }
    }

    private static func validateDropRate(_ dropRate: Float, prefix: String) throws(BasaltError) {
        guard dropRate.isFinite, dropRate >= 0, dropRate < 1.0 else {
            throw .invalidRequestStructure(details: "\(prefix): DARE dropRate must be in [0, 1), got \(dropRate)")
        }
    }

    private static func validateSVDRank(_ svdRank: Int?, prefix: String) throws(BasaltError) {
        if let svdRank {
            guard (1 ... 512).contains(svdRank) else {
                throw .invalidRequestStructure(details: "\(prefix): svdRank must be in 1...512, got \(svdRank)")
            }
        }
    }
}

public struct MoELoRAConfig: Sendable, Codable, Equatable {
    public var rank: Int
    public var numExperts: Int
    public var topK: Int?
    public var sharedA: Bool
    public var scale: Float
    public var loadBalanceWeight: Float
    public var layers: [Int]?
    public var targetSuffixes: [String]?

    public init(
        rank: Int = 8,
        numExperts: Int = 4,
        topK: Int? = 2,
        sharedA: Bool = true,
        scale: Float = 10.0
    ) {
        self.rank = rank
        self.numExperts = numExperts
        self.topK = topK
        self.sharedA = sharedA
        self.scale = scale
        self.loadBalanceWeight = 0.01
        self.layers = nil
        self.targetSuffixes = nil
    }

    public func validate(prefix: String = "moe_lora") throws(BasaltError) {
        guard (1 ... 128).contains(rank) else {
            throw .invalidRequestStructure(details: "\(prefix): rank must be in 1...128, got \(rank)")
        }
        guard (2 ... 32).contains(numExperts) else {
            throw .invalidRequestStructure(details: "\(prefix): numExperts must be in 2...32, got \(numExperts)")
        }
        if let topK {
            guard (1 ... numExperts).contains(topK) else {
                throw .invalidRequestStructure(details: "\(prefix): topK must be in 1...\(numExperts), got \(topK)")
            }
        }
        guard scale.isFinite else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite")
        }
        guard loadBalanceWeight.isFinite, loadBalanceWeight >= 0 else {
            throw .invalidRequestStructure(details: "\(prefix): loadBalanceWeight must be finite and >= 0")
        }
    }

    public func parameterCount(inputDim: Int, outputDim: Int) -> Int {
        guard inputDim > 0, outputDim > 0 else { return 0 }
        let gateParams = inputDim * numExperts
        let aParams = (sharedA ? 1 : numExperts) * inputDim * rank
        let bParams = numExperts * rank * outputDim
        return gateParams + aParams + bParams
    }
}

public struct CATSoupConfig: Sendable, Codable, Equatable {
    public var iterations: Int = 20
    public var learningRate: Float = 5e-2
    public var batchSize: Int = 2
    public var maxSeqLen: Int = 256
    public var perLayer: Bool = true
    public var normalizeWeights: Bool = false
    public var seed: UInt64 = 42

    public init(
        iterations: Int = 20,
        learningRate: Float = 5e-2,
        batchSize: Int = 2,
        maxSeqLen: Int = 256,
        perLayer: Bool = true,
        seed: UInt64 = 42
    ) {
        self.iterations = iterations
        self.learningRate = learningRate
        self.batchSize = batchSize
        self.maxSeqLen = maxSeqLen
        self.perLayer = perLayer
        self.normalizeWeights = false
        self.seed = seed
    }

    public func validate(prefix: String = "cat") throws(BasaltError) {
        guard (1 ... 10_000).contains(iterations) else {
            throw .invalidRequestStructure(details: "\(prefix): iterations must be in 1...10000")
        }
        guard learningRate.isFinite, learningRate > 0, learningRate <= 10.0 else {
            throw .invalidRequestStructure(details: "\(prefix): learningRate must be finite and in (0, 10]")
        }
        guard (1 ... 64).contains(batchSize) else {
            throw .invalidRequestStructure(details: "\(prefix): batchSize must be in 1...64")
        }
        guard (16 ... 32_768).contains(maxSeqLen) else {
            throw .invalidRequestStructure(details: "\(prefix): maxSeqLen must be in 16...32768")
        }
    }
}

public struct CATSoupReport: Sendable, Equatable, Codable {
    public var losses: [Float]
    public var calibrationLossBefore: Float
    public var calibrationLossAfter: Float
    public var sourceNames: [String]
    public var learnedAlphas: [[Float]]
    public var outputPath: String

    public init(
        losses: [Float],
        calibrationLossBefore: Float,
        calibrationLossAfter: Float,
        sourceNames: [String],
        learnedAlphas: [[Float]],
        outputPath: String = ""
    ) {
        self.losses = losses
        self.calibrationLossBefore = calibrationLossBefore
        self.calibrationLossAfter = calibrationLossAfter
        self.sourceNames = sourceNames
        self.learnedAlphas = learnedAlphas
        self.outputPath = outputPath
    }
}

public enum AdapterMergeMath {
    public static func dareRescale(values: [Float], dropRate: Float, seed: UInt64) -> [Float] {
        guard dropRate > 0 else { return values }
        let keepProb = Double(1.0 - dropRate)
        let invKeep = Float(1.0 / keepProb)
        var rng = SplitMix64(seed: seed)
        return values.map { value in
            let draw = Double(rng.next() >> 11) / Double(1 << 53)
            return draw < keepProb ? value * invKeep : 0
        }
    }

    public static func trimTopK(values: [Float], density: Float) -> [Float] {
        guard !values.isEmpty else { return [] }
        guard density < 1.0 else { return values }
        let k = max(1, min(values.count, Int(Float(values.count) * density)))
        let threshold = values.map { Swift.abs($0) }.sorted(by: >)[k - 1]
        return values.map { Swift.abs($0) >= threshold ? $0 : 0 }
    }

    public static func tiesMerge(
        deltas: [[Float]],
        weights: [Float],
        density: Float,
        scalingLambda: Float = 1.0
    ) -> [Float] {
        guard let count = deltas.first?.count, count > 0, deltas.count == weights.count else { return [] }
        let trimmed: [[Float]] = zip(deltas, weights).map { delta, weight in
            trimTopK(values: delta, density: density).map { $0 * weight }
        }
        var out = Array(repeating: Float(0), count: count)
        for index in 0 ..< count {
            var totalWeighted: Float = 0
            for row in trimmed { totalWeighted += row[index] }
            let electedSign: Float = totalWeighted > 0 ? 1 : (totalWeighted < 0 ? -1 : 0)
            guard electedSign != 0 else { continue }
            var alignedSum: Float = 0
            var alignedCount = 0
            for row in trimmed where row[index] != 0 {
                let rowSign: Float = row[index] > 0 ? 1 : -1
                if rowSign == electedSign {
                    alignedSum += row[index]
                    alignedCount += 1
                }
            }
            if alignedCount > 0 {
                out[index] = scalingLambda * (alignedSum / Float(alignedCount))
            }
        }
        return out
    }

    public static func batchSlice<Item>(
        from items: [Item],
        batchSize: Int,
        order: inout [Int],
        cursor: inout Int,
        rng: inout SplitMix64
    ) -> [Item] {
        let count = min(max(1, batchSize), items.count)
        var batch: [Item] = []
        batch.reserveCapacity(count)
        for _ in 0 ..< count {
            if cursor >= order.count {
                order = Array(items.indices)
                order.shuffle(using: &rng)
                cursor = 0
            }
            batch.append(items[order[cursor]])
            cursor += 1
        }
        return batch
    }
}

public struct CalibrationTextPair: Sendable, Equatable {
    public let prompt: String
    public let completion: String

    public init(prompt: String, completion: String) {
        self.prompt = prompt
        self.completion = completion
    }
}

public enum AdapterCalibrationLoader {
    public static func load(from path: String) throws(BasaltError) -> [CalibrationTextPair] {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        let text: String
        do {
            text = try String(contentsOf: url, encoding: .utf8)
        } catch {
            throw .invalidRequestStructure(details: "cat: cannot read calibration file \(url.path)")
        }
        return try parse(jsonl: text, sourceName: url.lastPathComponent)
    }

    public static func parse(jsonl: String, sourceName: String = "cat.jsonl") throws(BasaltError) -> [CalibrationTextPair] {
        let lines = jsonl.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
        var out: [CalibrationTextPair] = []
        for (index, raw) in lines.enumerated() {
            let trimmed = raw.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty { continue }
            guard let obj = try? JSONSerialization.jsonObject(with: Data(trimmed.utf8)) as? [String: Any],
                  let prompt = extractPrompt(from: obj),
                  let completion = nonEmpty(obj["completion"] ?? obj["chosen"] ?? obj["response"] ?? obj["output"]) else {
                throw .invalidRequestStructure(details: "cat: line \(index + 1) of \(sourceName) requires non-empty prompt and completion")
            }
            out.append(CalibrationTextPair(prompt: prompt, completion: completion))
        }
        guard !out.isEmpty else {
            throw .invalidRequestStructure(details: "cat: calibration file \(sourceName) is empty")
        }
        return out
    }

    private static func extractPrompt(from object: [String: Any]) -> String? {
        if let direct = nonEmpty(object["prompt"]) { return direct }
        guard let messages = object["messages"] as? [[String: Any]], !messages.isEmpty else { return nil }
        let parts = messages.compactMap { msg -> String? in
            guard let content = nonEmpty(msg["content"]) else { return nil }
            let role = (msg["role"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            return messages.count == 1 || role.isEmpty ? content : "\(role): \(content)"
        }
        return parts.isEmpty ? nil : parts.joined(separator: "\n")
    }

    private static func nonEmpty(_ value: Any?) -> String? {
        guard let text = value as? String, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        return text
    }
}

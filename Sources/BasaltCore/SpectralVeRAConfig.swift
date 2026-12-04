import Foundation

public enum AdapterInitMethod: String, Sendable, Codable, CaseIterable, Equatable {
    case standard
    case pissa
    case olora

    public func validate(prefix: String = "adapter") throws(BasaltError) {
        switch self {
        case .standard, .pissa, .olora:
            return
        }
    }
}

public struct VeRAConfig: Sendable, Codable, Equatable {
    public static let allowedRanks = 1...4096

    public var rank: Int
    public var dInitial: Float
    public var scale: Float
    public var seed: UInt64
    public var layers: [Int]?
    public var targetSuffixes: [String]?

    enum CodingKeys: String, CodingKey {
        case rank
        case dInitial = "d_initial"
        case scale
        case seed
        case layers
        case targetSuffixes = "target_suffixes"
    }

    public init(
        rank: Int = 256,
        dInitial: Float = 0.1,
        scale: Float = 1.0,
        seed: UInt64 = 42,
        layers: [Int]? = nil,
        targetSuffixes: [String]? = nil
    ) {
        self.rank = rank
        self.dInitial = dInitial
        self.scale = scale
        self.seed = seed
        self.layers = layers
        self.targetSuffixes = targetSuffixes
    }

    public func validate(prefix: String = "vera") throws(BasaltError) {
        guard Self.allowedRanks.contains(rank) else {
            throw .invalidRequestStructure(details: "\(prefix): rank must lie in \(Self.allowedRanks)")
        }
        guard dInitial.isFinite, dInitial != 0 else {
            throw .invalidRequestStructure(details: "\(prefix): dInitial must be finite and non-zero")
        }
        guard scale.isFinite, scale > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): scale must be finite and positive")
        }
        if let layers, layers.isEmpty || layers.contains(where: { $0 < 0 }) {
            throw .invalidRequestStructure(details: "\(prefix): layers must be a non-empty list of non-negative indices")
        }
        if let targetSuffixes, targetSuffixes.isEmpty || targetSuffixes.contains(where: \.isEmpty) {
            throw .invalidRequestStructure(details: "\(prefix): targetSuffixes must contain non-empty strings")
        }
    }

    public func validate(inputDim: Int, outputDim: Int, prefix: String = "vera") throws(BasaltError) {
        try validate(prefix: prefix)
        guard inputDim > 0, outputDim > 0 else {
            throw .invalidRequestStructure(details: "\(prefix): inputDim (\(inputDim)) and outputDim (\(outputDim)) must be positive")
        }
    }

    public func parameterCount(inputDim: Int, outputDim: Int, layerCount: Int = 1) -> Int {
        guard layerCount > 0, inputDim > 0, outputDim > 0, rank > 0 else { return 0 }
        return layerCount * (rank + outputDim)
    }

    public func parameterCount(projections: [(inputDim: Int, outputDim: Int)]) -> Int {
        let valid = projections.filter { $0.inputDim > 0 && $0.outputDim > 0 }
        guard !valid.isEmpty, rank > 0 else { return 0 }
        return valid.reduce(0) { $0 + rank + $1.outputDim }
    }
}

public enum LoRAPlusMath: Sendable {
    public static let defaultRatio: Float = 1.0
    public static let maxRatio: Float = 256.0
    public static let fastParameterLeaves: Set<String> = ["lora_b", "vera_lambda_b", "moe_b", "lora_p"]

    public static func validate(ratio: Float, prefix: String = "optimizer") throws(BasaltError) {
        guard ratio.isFinite, ratio > 0, ratio <= maxRatio else {
            throw .invalidRequestStructure(details: "\(prefix): loraPlusRatio must be finite and in (0, \(maxRatio)]")
        }
    }

    public static func fastLearningRate(baseLR: Float, ratio: Float) -> Float {
        baseLR * ratio
    }

    public static func isFastGroupParameter(key: String) -> Bool {
        let leaf = key.split(separator: ".").last.map(String.init) ?? key
        return fastParameterLeaves.contains(leaf)
    }
}

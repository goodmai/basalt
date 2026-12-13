import Foundation

public enum HardExcisionError: Error, Sendable, Equatable {
    case invalidExpertCount(total: Int, remove: Int, topK: Int)
    case expertIndexOutOfBounds(index: Int, total: Int)
    case duplicateExpertIndex(index: Int)
    case shapeMismatch(expected: String, actual: String)
    case nonFiniteTensor(name: String)
    case unsupportedQuantizedFormat(format: String)
    case invalidConfigJSON(details: String)
    case resurrectionGateFailed(score: Double, threshold: Double, reason: String)
    case evaluationFailed(details: String)
}

public enum TrainedScaleRuleMode: String, Sendable, Codable, Equatable {
    case preserveRenorm
    case keepRaw
}

public struct FirstOrderSaliencySpec: Sendable, Codable, Equatable {
    public let frequencyExponent: Int
    public let gateExponent: Int
    public let normExponent: Int

    public init(frequencyExponent: Int, gateExponent: Int, normExponent: Int) {
        self.frequencyExponent = frequencyExponent
        self.gateExponent = gateExponent
        self.normExponent = normExponent
    }

    public static let reap = FirstOrderSaliencySpec(frequencyExponent: 1, gateExponent: 1, normExponent: 1)
    public static let reapSum = FirstOrderSaliencySpec(frequencyExponent: 0, gateExponent: 1, normExponent: 1)
    public static let man = FirstOrderSaliencySpec(frequencyExponent: 1, gateExponent: 0, normExponent: 1)
    public static let msan = FirstOrderSaliencySpec(frequencyExponent: 1, gateExponent: 0, normExponent: 2)
    public static let frequency = FirstOrderSaliencySpec(frequencyExponent: 0, gateExponent: 0, normExponent: 0)
    public static let seer = FirstOrderSaliencySpec(frequencyExponent: 0, gateExponent: 1, normExponent: 0)
    public static let ean = FirstOrderSaliencySpec(frequencyExponent: 0, gateExponent: 0, normExponent: 1)
}

public struct ParameterFootprint: Sendable, Codable, Equatable {
    public let parameters: Int
    public let bytes: Int64

    public init(parameters: Int, bytes: Int64) {
        self.parameters = parameters
        self.bytes = bytes
    }
}

public struct HardExcisionConfigManifest: Sendable, Codable, Equatable {
    public let originalNumExperts: Int
    public let retainedNumExperts: Int
    public let numExpertsPerToken: Int
    public let excisedExpertIndices: [Int]
    public let retainedExpertIndices: [Int]
    public let scaleRule: TrainedScaleRuleMode
    public let configKeyUpdates: [String: Int]

    public init(
        originalNumExperts: Int,
        numExpertsPerToken: Int,
        excisedExpertIndices: [Int],
        scaleRule: TrainedScaleRuleMode,
        configKeyUpdates: [String: Int]? = nil
    ) throws(HardExcisionError) {
        let validated = try HardExcisionSelectionPlanner.validateExcision(
            totalExperts: originalNumExperts,
            removeIndices: excisedExpertIndices,
            topK: numExpertsPerToken
        )
        self.originalNumExperts = originalNumExperts
        self.retainedNumExperts = validated.retained.count
        self.numExpertsPerToken = numExpertsPerToken
        self.excisedExpertIndices = validated.excised
        self.retainedExpertIndices = validated.retained
        self.scaleRule = scaleRule
        self.configKeyUpdates = configKeyUpdates ?? ["num_experts": validated.retained.count]
    }

    public func applyToConfigJSON(_ data: Data) throws(HardExcisionError) -> Data {
        let parsed: Any
        do {
            parsed = try JSONSerialization.jsonObject(with: data, options: [])
        } catch {
            throw .invalidConfigJSON(details: "failed to parse config.json: \(error)")
        }
        guard var root = parsed as? [String: Any] else {
            throw .invalidConfigJSON(details: "config.json root must be a JSON object")
        }
        let knownKeys = ["num_experts", "num_local_experts", "n_routed_experts"]
        var matchedAny = false
        for key in knownKeys where root[key] != nil && !(root[key] is NSNull) {
            root[key] = retainedNumExperts
            matchedAny = true
        }
        if var textConfig = root["text_config"] as? [String: Any] {
            var updatedNested = false
            for key in knownKeys where textConfig[key] != nil && !(textConfig[key] is NSNull) {
                textConfig[key] = retainedNumExperts
                updatedNested = true
                matchedAny = true
            }
            if updatedNested {
                root["text_config"] = textConfig
            }
        }
        if !matchedAny {
            for (key, value) in configKeyUpdates {
                root[key] = value
            }
        }
        do {
            return try JSONSerialization.data(withJSONObject: root, options: [.sortedKeys, .prettyPrinted])
        } catch {
            throw .invalidConfigJSON(details: "failed to encode updated config.json: \(error)")
        }
    }
}

public struct HardExcisionCompactionReport: Sendable, Codable, Equatable {
    public let manifest: HardExcisionConfigManifest
    public let layersCompacted: Int
    public let before: ParameterFootprint
    public let after: ParameterFootprint
    public let ewuApplied: Bool

    public init(
        manifest: HardExcisionConfigManifest,
        layersCompacted: Int,
        before: ParameterFootprint,
        after: ParameterFootprint,
        ewuApplied: Bool
    ) {
        self.manifest = manifest
        self.layersCompacted = layersCompacted
        self.before = before
        self.after = after
        self.ewuApplied = ewuApplied
    }

    public var parametersBefore: Int { before.parameters }
    public var parametersAfter: Int { after.parameters }
    public var bytesBefore: Int64 { before.bytes }
    public var bytesAfter: Int64 { after.bytes }

    public var parameterReductionRatio: Double {
        guard before.parameters > 0 else { return 0 }
        return Double(before.parameters - after.parameters) / Double(before.parameters)
    }

    public var byteReductionRatio: Double {
        guard before.bytes > 0 else { return 0 }
        return Double(before.bytes - after.bytes) / Double(before.bytes)
    }
}

public struct OptEPSelectionPlan: Sendable, Codable, Equatable {
    public let continuousMask: [Double]
    public let excisedIndices: [Int]
    public let retainedIndices: [Int]
    public let objectiveHistory: [Double]

    public init(
        continuousMask: [Double],
        excisedIndices: [Int],
        retainedIndices: [Int],
        objectiveHistory: [Double]
    ) {
        self.continuousMask = continuousMask
        self.excisedIndices = excisedIndices
        self.retainedIndices = retainedIndices
        self.objectiveHistory = objectiveHistory
    }
}

public struct ReroutedExpertWeights: Sendable, Codable, Equatable {
    public let weights: [Double]
    public let localIndices: [Int]
    public let globalIndices: [Int]

    public init(weights: [Double], localIndices: [Int], globalIndices: [Int]) {
        self.weights = weights
        self.localIndices = localIndices
        self.globalIndices = globalIndices
    }
}

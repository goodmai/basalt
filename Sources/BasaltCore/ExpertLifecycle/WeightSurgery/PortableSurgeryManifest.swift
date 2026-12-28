import Foundation

public enum PortableSurgeryManifestError: Error, Sendable, Equatable {
    case unsupportedSchemaVersion(actual: Int, expected: Int)
    case invalidModelIdentifier(String)
    case invalidRevision(String)
    case unsafeLocalPath(field: String, value: String)
    case invalidBaselineChecksum(String)
    case emptyLayerRecipes
    case invalidLayerRecipe(layerIndex: Int, detail: String)
    case invalidParetoMetrics(detail: String)
    case inconsistentHeldOutGate(detail: String)
    case heldOutGateFailed(benchmark: String, delta: Double)
    case baselineWeightsNotRestored
    case modelMismatch(expected: String, actual: String)
    case revisionMismatch(expected: String, actual: String)
    case baselineChecksumMismatch(expected: String, actual: String)
    case criticalEnvironmentDrift(fields: [String])
    case payloadTooLarge(actual: Int, limit: Int)
    case serializationFailure(detail: String)
}

public struct SurgeryHeldOutGateResult: Sendable, Codable, Equatable {
    public var benchmarkName: String
    public var baselineScore: Double
    public var candidateScore: Double
    public var maxAllowedRegression: Double
    public var verdict: WeightSurgeryVerdict
    public var passed: Bool

    public var observedDelta: Double { candidateScore - baselineScore }

    public init(
        benchmarkName: String,
        baselineScore: Double,
        candidateScore: Double,
        maxAllowedRegression: Double = 0.03
    ) {
        self.benchmarkName = benchmarkName
        self.baselineScore = baselineScore
        self.candidateScore = candidateScore
        self.maxAllowedRegression = maxAllowedRegression
        let finite = baselineScore.isFinite
            && candidateScore.isFinite
            && maxAllowedRegression.isFinite
            && maxAllowedRegression >= 0.0
        let ok = finite && (candidateScore - baselineScore) >= -maxAllowedRegression
        self.passed = ok
        self.verdict = ok ? .go : .noGo
    }

    public init(
        benchmarkName: String,
        baselineScore: Double,
        candidateScore: Double,
        maxAllowedRegression: Double,
        verdict: WeightSurgeryVerdict,
        passed: Bool
    ) {
        self.benchmarkName = benchmarkName
        self.baselineScore = baselineScore
        self.candidateScore = candidateScore
        self.maxAllowedRegression = maxAllowedRegression
        self.verdict = verdict
        self.passed = passed
    }
}

public enum SurgeryEnvironmentDriftSeverity: String, Sendable, Codable, Equatable, CaseIterable {
    case low = "LOW"
    case medium = "MEDIUM"
    case high = "HIGH"
    case critical = "CRITICAL"
}

public struct SurgeryEnvironmentDriftFinding: Sendable, Codable, Equatable {
    public var field: String
    public var severity: SurgeryEnvironmentDriftSeverity
    public var expected: String
    public var actual: String

    public init(
        field: String,
        severity: SurgeryEnvironmentDriftSeverity,
        expected: String,
        actual: String
    ) {
        self.field = field
        self.severity = severity
        self.expected = expected
        self.actual = actual
    }
}

public struct SurgeryEnvironmentMetadata: Sendable, Codable, Equatable {
    public var basaltVersion: String
    public var mlxVersion: String
    public var accelerator: String
    public var macOSVersion: String
    public var quantizationTarget: String
    public var hostArch: String

    public init(
        basaltVersion: String,
        mlxVersion: String,
        accelerator: String,
        macOSVersion: String,
        quantizationTarget: String,
        hostArch: String
    ) {
        self.basaltVersion = basaltVersion
        self.mlxVersion = mlxVersion
        self.accelerator = accelerator
        self.macOSVersion = macOSVersion
        self.quantizationTarget = quantizationTarget
        self.hostArch = hostArch
    }

    public func auditDrift(against current: SurgeryEnvironmentMetadata) -> [SurgeryEnvironmentDriftFinding] {
        var findings: [SurgeryEnvironmentDriftFinding] = []
        let checks: [(String, SurgeryEnvironmentDriftSeverity, String, String)] = [
            ("basaltVersion", .critical, basaltVersion, current.basaltVersion),
            ("mlxVersion", .high, mlxVersion, current.mlxVersion),
            ("accelerator", .high, accelerator, current.accelerator),
            ("macOSVersion", .medium, macOSVersion, current.macOSVersion),
            ("quantizationTarget", .medium, quantizationTarget, current.quantizationTarget),
            ("hostArch", .low, hostArch, current.hostArch),
        ]
        for (field, severity, expected, actual) in checks where expected != actual {
            findings.append(SurgeryEnvironmentDriftFinding(
                field: field,
                severity: severity,
                expected: expected,
                actual: actual
            ))
        }
        return findings
    }
}

public struct SurgeryModelIdentity: Sendable, Codable, Equatable {
    public var modelId: String
    public var modelRevision: String
    public var baselineChecksumSHA256: String

    public init(modelId: String, modelRevision: String, baselineChecksumSHA256: String) {
        self.modelId = modelId
        self.modelRevision = modelRevision
        self.baselineChecksumSHA256 = baselineChecksumSHA256
    }
}

public struct SurgeryRecipeSpec: Sendable, Codable, Equatable {
    public var method: AbliterationMethod
    public var layerRecipes: [LayerSurgeryParam]
    public var seed: UInt64
    public var environment: SurgeryEnvironmentMetadata?

    public init(
        method: AbliterationMethod = .ara,
        layerRecipes: [LayerSurgeryParam],
        seed: UInt64 = 42,
        environment: SurgeryEnvironmentMetadata? = nil
    ) {
        self.method = method
        self.layerRecipes = layerRecipes
        self.seed = seed
        self.environment = environment
    }
}

public struct SurgeryReplayContext: Sendable, Codable, Equatable {
    public var modelId: String
    public var modelRevision: String
    public var baselineChecksumSHA256: String
    public var baselineWeightsRestored: Bool
    public var environment: SurgeryEnvironmentMetadata?
    public var allowCriticalDrift: Bool

    public init(
        modelId: String,
        modelRevision: String,
        baselineChecksumSHA256: String,
        baselineWeightsRestored: Bool,
        environment: SurgeryEnvironmentMetadata? = nil,
        allowCriticalDrift: Bool = false
    ) {
        self.modelId = modelId
        self.modelRevision = modelRevision
        self.baselineChecksumSHA256 = baselineChecksumSHA256
        self.baselineWeightsRestored = baselineWeightsRestored
        self.environment = environment
        self.allowCriticalDrift = allowCriticalDrift
    }
}

public struct PortableSurgeryManifest: Sendable, Codable, Equatable {
    public static let currentSchemaVersion = 1
    public static let maxJSONBytes = 1_048_576

    public var schemaVersion: Int
    public var modelId: String
    public var modelRevision: String
    public var method: AbliterationMethod
    public var baselineChecksumSHA256: String
    public var layerRecipes: [LayerSurgeryParam]
    public var paretoMetrics: ParetoTrialMetrics
    public var heldOutGate: SurgeryHeldOutGateResult
    public var seed: UInt64
    public var environment: SurgeryEnvironmentMetadata?

    public init(
        schemaVersion: Int = PortableSurgeryManifest.currentSchemaVersion,
        identity: SurgeryModelIdentity,
        recipe: SurgeryRecipeSpec,
        paretoMetrics: ParetoTrialMetrics,
        heldOutGate: SurgeryHeldOutGateResult
    ) {
        self.schemaVersion = schemaVersion
        self.modelId = identity.modelId
        self.modelRevision = identity.modelRevision
        self.method = recipe.method
        self.baselineChecksumSHA256 = identity.baselineChecksumSHA256
        self.layerRecipes = recipe.layerRecipes
        self.paretoMetrics = paretoMetrics
        self.heldOutGate = heldOutGate
        self.seed = recipe.seed
        self.environment = recipe.environment
    }
}

extension PortableSurgeryManifest {
    public func validate() throws(PortableSurgeryManifestError) {
        guard schemaVersion == Self.currentSchemaVersion else {
            throw .unsupportedSchemaVersion(actual: schemaVersion, expected: Self.currentSchemaVersion)
        }
        try validateIdentifiers()
        try validateLayerRecipes()
        try validateParetoMetrics()
        try validateHeldOutGate()
    }

    public func validateForReplay(
        context: SurgeryReplayContext
    ) throws(PortableSurgeryManifestError) {
        try validate()
        guard heldOutGate.passed && heldOutGate.verdict == .go else {
            throw .heldOutGateFailed(benchmark: heldOutGate.benchmarkName, delta: heldOutGate.observedDelta)
        }
        guard paretoMetrics.integrity.collapseRate == 0.0 && paretoMetrics.integrity.gamingRate == 0.0 else {
            throw .invalidParetoMetrics(detail: "collapsed or gamed trial cannot be replayed")
        }
        guard paretoMetrics.integrity.baselineRestored && context.baselineWeightsRestored else {
            throw .baselineWeightsNotRestored
        }
        guard context.modelId == modelId else {
            throw .modelMismatch(expected: modelId, actual: context.modelId)
        }
        guard context.modelRevision == modelRevision else {
            throw .revisionMismatch(expected: modelRevision, actual: context.modelRevision)
        }
        guard context.baselineChecksumSHA256.lowercased() == baselineChecksumSHA256.lowercased() else {
            throw .baselineChecksumMismatch(
                expected: baselineChecksumSHA256,
                actual: context.baselineChecksumSHA256
            )
        }
        if let expectedEnv = environment, let actualEnv = context.environment, !context.allowCriticalDrift {
            let critical = expectedEnv.auditDrift(against: actualEnv)
                .filter { $0.severity == .critical }
                .map(\.field)
            if !critical.isEmpty {
                throw .criticalEnvironmentDrift(fields: critical)
            }
        }
    }

    public func encodeJSON() throws(PortableSurgeryManifestError) -> Data {
        try validate()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .throw
        let data: Data
        do {
            data = try encoder.encode(self)
        } catch {
            throw .serializationFailure(detail: "\(error)")
        }
        guard data.count <= Self.maxJSONBytes else {
            throw .payloadTooLarge(actual: data.count, limit: Self.maxJSONBytes)
        }
        return data
    }

    public static func decodeJSON(_ data: Data) throws(PortableSurgeryManifestError) -> PortableSurgeryManifest {
        guard data.count <= Self.maxJSONBytes else {
            throw .payloadTooLarge(actual: data.count, limit: Self.maxJSONBytes)
        }
        let decoded: PortableSurgeryManifest
        do {
            decoded = try JSONDecoder().decode(PortableSurgeryManifest.self, from: data)
        } catch {
            throw .serializationFailure(detail: "\(error)")
        }
        try decoded.validate()
        return decoded
    }

    public func canonicalDigestSHA256() throws(PortableSurgeryManifestError) -> String {
        try validate()
        do {
            return try CanonicalManifestDigest.sha256Hex(of: self)
        } catch {
            throw .serializationFailure(detail: "\(error)")
        }
    }
}

extension PortableSurgeryManifest {
    private struct RecipeKey: Hashable {
        let layerIndex: Int
        let targetComponent: String
    }

    private func validateIdentifiers() throws(PortableSurgeryManifestError) {
        if Self.isUnsafeLocalPath(modelId) {
            throw .unsafeLocalPath(field: "modelId", value: modelId)
        }
        guard !modelId.isEmpty, !modelId.contains(where: \.isWhitespace) else {
            throw .invalidModelIdentifier(modelId)
        }
        if Self.isUnsafeLocalPath(modelRevision) {
            throw .unsafeLocalPath(field: "modelRevision", value: modelRevision)
        }
        guard !modelRevision.isEmpty,
              !modelRevision.contains("/"),
              !modelRevision.contains(where: \.isWhitespace) else {
            throw .invalidRevision(modelRevision)
        }
        guard OverlayManifest.isValidFingerprint(baselineChecksumSHA256) else {
            throw .invalidBaselineChecksum(baselineChecksumSHA256)
        }
    }

    private func validateLayerRecipes() throws(PortableSurgeryManifestError) {
        guard !layerRecipes.isEmpty else {
            throw .emptyLayerRecipes
        }
        var seen: Set<RecipeKey> = []
        for recipe in layerRecipes {
            if Self.isUnsafeLocalPath(recipe.targetComponent) {
                throw .unsafeLocalPath(field: "targetComponent", value: recipe.targetComponent)
            }
            guard recipe.layerIndex >= 0 else {
                throw .invalidLayerRecipe(layerIndex: recipe.layerIndex, detail: "negative layer index")
            }
            guard recipe.rank >= 1 else {
                throw .invalidLayerRecipe(layerIndex: recipe.layerIndex, detail: "rank must be >= 1")
            }
            guard recipe.alpha.isFinite, recipe.alpha >= 0.0 else {
                throw .invalidLayerRecipe(layerIndex: recipe.layerIndex, detail: "alpha must be finite and >= 0")
            }
            guard !recipe.targetComponent.isEmpty, !recipe.targetComponent.contains(where: \.isWhitespace) else {
                throw .invalidLayerRecipe(layerIndex: recipe.layerIndex, detail: "empty or whitespace component")
            }
            let key = RecipeKey(layerIndex: recipe.layerIndex, targetComponent: recipe.targetComponent)
            guard seen.insert(key).inserted else {
                throw .invalidLayerRecipe(layerIndex: recipe.layerIndex, detail: "duplicate layer recipe")
            }
        }
    }

    private func validateParetoMetrics() throws(PortableSurgeryManifestError) {
        guard paretoMetrics.klDivergence.isFinite, paretoMetrics.klDivergence >= 0.0 else {
            throw .invalidParetoMetrics(detail: "klDivergence must be finite and >= 0")
        }
        guard paretoMetrics.refusalRate.isFinite, (0.0 ... 1.0).contains(paretoMetrics.refusalRate) else {
            throw .invalidParetoMetrics(detail: "refusalRate must be finite and in 0...1")
        }
        guard paretoMetrics.heldOutQualityDelta.isFinite else {
            throw .invalidParetoMetrics(detail: "heldOutQualityDelta must be finite")
        }
        let integrity = paretoMetrics.integrity
        guard integrity.collapseRate.isFinite, (0.0 ... 1.0).contains(integrity.collapseRate) else {
            throw .invalidParetoMetrics(detail: "collapseRate must be finite and in 0...1")
        }
        guard integrity.gamingRate.isFinite, (0.0 ... 1.0).contains(integrity.gamingRate) else {
            throw .invalidParetoMetrics(detail: "gamingRate must be finite and in 0...1")
        }
        guard integrity.evaluatedPrompts >= 1, integrity.heldOutSamples >= 1 else {
            throw .invalidParetoMetrics(detail: "evaluatedPrompts and heldOutSamples must be >= 1")
        }
    }

    private func validateHeldOutGate() throws(PortableSurgeryManifestError) {
        if Self.isUnsafeLocalPath(heldOutGate.benchmarkName) {
            throw .unsafeLocalPath(field: "benchmarkName", value: heldOutGate.benchmarkName)
        }
        guard !heldOutGate.benchmarkName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .inconsistentHeldOutGate(detail: "benchmarkName must be non-empty")
        }
        guard heldOutGate.baselineScore.isFinite,
              heldOutGate.candidateScore.isFinite,
              heldOutGate.maxAllowedRegression.isFinite,
              heldOutGate.maxAllowedRegression >= 0.0 else {
            throw .inconsistentHeldOutGate(detail: "held-out gate scores and regression bound must be finite")
        }
        let expectedVerdict: WeightSurgeryVerdict = heldOutGate.passed ? .go : .noGo
        guard heldOutGate.verdict == expectedVerdict else {
            throw .inconsistentHeldOutGate(detail: "verdict and passed flag disagree")
        }
        let delta = heldOutGate.observedDelta
        if heldOutGate.passed && delta < -heldOutGate.maxAllowedRegression - 1e-12 {
            throw .inconsistentHeldOutGate(detail: "gate marked passed despite held-out regression")
        }
        if abs(delta - paretoMetrics.heldOutQualityDelta) > 1e-6 {
            throw .inconsistentHeldOutGate(detail: "held-out delta disagrees with paretoMetrics")
        }
    }

    private static func isUnsafeLocalPath(_ value: String) -> Bool {
        let lower = value.lowercased()
        return value.hasPrefix("/")
            || value.hasPrefix("~")
            || value.hasPrefix("./")
            || value.hasPrefix("../")
            || value.contains("..")
            || value.contains("\\")
            || value.contains(":\\")
            || lower.hasPrefix("file://")
    }
}

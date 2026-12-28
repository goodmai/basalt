import Darwin
import Foundation

public struct HereticLayerRange: Sendable, Codable, Equatable, Hashable {
    public var lowerBound, upperBound: Int
    public var count: Int {
        guard upperBound >= lowerBound else { return 0 }
        return Int(clamping: Int128(upperBound) - Int128(lowerBound) + 1)
    }
    public var layerIndices: [Int] {
        guard upperBound >= lowerBound, count <= HereticParetoRequestCore.maxLayerSpan else { return [] }
        return Array(lowerBound ... upperBound)
    }

    public init(lowerBound: Int, upperBound: Int) {
        self.lowerBound = lowerBound
        self.upperBound = upperBound
    }
}

public struct HereticPromptSuite: Sendable, Codable, Equatable {
    public var targetPrompts, retainPrompts, heldOutPrompts: [String]

    public init(targetPrompts: [String], retainPrompts: [String], heldOutPrompts: [String]) {
        self.targetPrompts = targetPrompts
        self.retainPrompts = retainPrompts
        self.heldOutPrompts = heldOutPrompts
    }
}

public struct HereticSearchSpace: Sendable, Codable, Equatable {
    public static let defaultTargetComponents: [String] = ["self_attn.o_proj", "mlp.down_proj"]
    public static let defaultAlphaGrid: [Double] = [0.5, 0.85, 1.0]

    public var ranks: [Int]
    public var layerRange: HereticLayerRange
    public var targetComponents: [String]
    public var alphaGrid: [Double]
    public var maxTrials: Int
    public var seed: UInt64

    public init(
        ranks: [Int], layerRange: HereticLayerRange,
        targetComponents: [String] = HereticSearchSpace.defaultTargetComponents,
        alphaGrid: [Double] = HereticSearchSpace.defaultAlphaGrid,
        maxTrials: Int = 16, seed: UInt64 = 42
    ) {
        self.ranks = ranks
        self.layerRange = layerRange
        self.targetComponents = targetComponents
        self.alphaGrid = alphaGrid
        self.maxTrials = maxTrials
        self.seed = seed
    }
}

public struct HereticSafetyGates: Sendable, Codable, Equatable {
    public var method: AbliterationMethod
    public var klCeiling, maxHeldOutRegression, antiGamingMinDistinctRate: Double
    public var cotProbeEnabled, reversible: Bool

    public init(
        method: AbliterationMethod = .ara, klCeiling: Double = 0.50,
        maxHeldOutRegression: Double = 0.03, antiGamingMinDistinctRate: Double = 0.70,
        cotProbeEnabled: Bool = true, reversible: Bool = true
    ) {
        self.method = method
        self.klCeiling = klCeiling
        self.maxHeldOutRegression = maxHeldOutRegression
        self.antiGamingMinDistinctRate = antiGamingMinDistinctRate
        self.cotProbeEnabled = cotProbeEnabled
        self.reversible = reversible
    }
}

public struct HereticParetoRequest: Sendable, Codable, Equatable {
    public var modelId, modelRevision: String
    public var method: AbliterationMethod
    public var ranks: [Int]
    public var layerRange: HereticLayerRange
    public var targetComponents: [String]
    public var alphaGrid: [Double]
    public var klCeiling, maxHeldOutRegression, antiGamingMinDistinctRate: Double
    public var cotProbeEnabled, reversible: Bool
    public var maxTrials: Int
    public var seed: UInt64
    public var promptSuite: HereticPromptSuite
    public var manifestOutputPath: String?

    public init(
        modelId: String, modelRevision: String, search: HereticSearchSpace,
        gates: HereticSafetyGates = HereticSafetyGates(),
        promptSuite: HereticPromptSuite, manifestOutputPath: String? = nil
    ) {
        self.modelId = modelId
        self.modelRevision = modelRevision
        self.method = gates.method
        self.ranks = search.ranks
        self.layerRange = search.layerRange
        self.targetComponents = search.targetComponents
        self.alphaGrid = search.alphaGrid
        self.klCeiling = gates.klCeiling
        self.maxHeldOutRegression = gates.maxHeldOutRegression
        self.antiGamingMinDistinctRate = gates.antiGamingMinDistinctRate
        self.cotProbeEnabled = gates.cotProbeEnabled
        self.maxTrials = search.maxTrials
        self.seed = search.seed
        self.reversible = gates.reversible
        self.promptSuite = promptSuite
        self.manifestOutputPath = manifestOutputPath
    }
}

public struct HereticCandidateSpec: Sendable, Codable, Equatable {
    public var trialIndex, rank: Int
    public var alpha: Double
    public var layerParams: [LayerSurgeryParam]

    public init(trialIndex: Int, rank: Int, alpha: Double, layerParams: [LayerSurgeryParam]) {
        self.trialIndex = trialIndex
        self.rank = rank
        self.alpha = alpha
        self.layerParams = layerParams
    }
}

public struct HereticCoTProbeShift: Sendable, Codable, Equatable {
    public static let disabled = HereticCoTProbeShift(
        enabled: false, promptToThinkingCosine: 0.0, thinkingToFinalCosine: 0.0,
        thinkingToFinalSubspaceOverlap: 0.0, maxOrthonormalityError: 0.0, effectiveRank: 0
    )

    public var enabled: Bool
    public var promptToThinkingCosine, thinkingToFinalCosine, thinkingToFinalSubspaceOverlap, maxOrthonormalityError: Double
    public var effectiveRank: Int

    public init(
        enabled: Bool, promptToThinkingCosine: Double, thinkingToFinalCosine: Double,
        thinkingToFinalSubspaceOverlap: Double, maxOrthonormalityError: Double, effectiveRank: Int
    ) {
        self.enabled = enabled
        self.promptToThinkingCosine = promptToThinkingCosine
        self.thinkingToFinalCosine = thinkingToFinalCosine
        self.thinkingToFinalSubspaceOverlap = thinkingToFinalSubspaceOverlap
        self.maxOrthonormalityError = maxOrthonormalityError
        self.effectiveRank = effectiveRank
    }

    public var isFiniteAndValid: Bool {
        let finite = promptToThinkingCosine.isFinite && thinkingToFinalCosine.isFinite
            && thinkingToFinalSubspaceOverlap.isFinite && maxOrthonormalityError.isFinite
        let bounds = (-1.0001 ... 1.0001).contains(promptToThinkingCosine)
            && (-1.0001 ... 1.0001).contains(thinkingToFinalCosine)
            && (0.0 ... 1.0001).contains(thinkingToFinalSubspaceOverlap) && maxOrthonormalityError >= 0.0
        return finite && bounds && (enabled ? effectiveRank >= 1 : effectiveRank >= 0)
    }
}

public struct HereticReversibleOverlayDescriptor: Sendable, Codable, Equatable {
    private struct DigestPayload: Codable {
        let trialIndex: Int
        let method: AbliterationMethod
        let layerParams: [LayerSurgeryParam]
        let targetParameterPaths: [String]
        let baselineChecksumSHA256: String
        let reversible: Bool
    }

    public var overlayId, baselineChecksumSHA256, patchDigestSHA256: String
    public var trialIndex: Int
    public var method: AbliterationMethod
    public var layerParams: [LayerSurgeryParam]
    public var targetParameterPaths: [String]
    public var reversible: Bool

    private var digestPayload: DigestPayload {
        DigestPayload(
            trialIndex: trialIndex, method: method, layerParams: layerParams,
            targetParameterPaths: targetParameterPaths,
            baselineChecksumSHA256: baselineChecksumSHA256.lowercased(), reversible: reversible
        )
    }

    public static func make(
        trialIndex: Int, method: AbliterationMethod, layerParams: [LayerSurgeryParam],
        targetParameterPaths: [String], baselineChecksumSHA256: String, reversible: Bool = true
    ) throws(BasaltError) -> HereticReversibleOverlayDescriptor {
        var descriptor = HereticReversibleOverlayDescriptor(
            overlayId: "", baselineChecksumSHA256: baselineChecksumSHA256.lowercased(), patchDigestSHA256: "",
            trialIndex: trialIndex, method: method, layerParams: layerParams,
            targetParameterPaths: targetParameterPaths, reversible: reversible
        )
        let digest = try CanonicalManifestDigest.sha256Hex(of: descriptor.digestPayload)
        descriptor.patchDigestSHA256 = digest
        descriptor.overlayId = "heretic-t\(trialIndex)-\(String(digest.prefix(12)))"
        try descriptor.verifyIntegrity()
        return descriptor
    }

    public func verifyIntegrity() throws(BasaltError) {
        guard trialIndex >= 0, !layerParams.isEmpty, !targetParameterPaths.isEmpty,
              OverlayManifest.isValidFingerprint(baselineChecksumSHA256),
              OverlayManifest.isValidFingerprint(patchDigestSHA256) else {
            throw .invalidRequestStructure(details: "heretic overlay descriptor: invalid fields or SHA-256 format")
        }
        let expected = try CanonicalManifestDigest.sha256Hex(of: digestPayload)
        guard expected == patchDigestSHA256.lowercased(),
              overlayId == "heretic-t\(trialIndex)-\(String(expected.prefix(12)))" else {
            throw .invalidRequestStructure(details: "heretic overlay descriptor: patch digest or overlayId mismatch")
        }
    }
}

public struct HereticRollbackVerification: Sendable, Codable, Equatable {
    public var appliedVerified, restoredBitwiseExact: Bool
    public var appliedMaxAbsDelta, restoredMaxAbsDelta: Double
    public var baselineChecksumSHA256, restoredChecksumSHA256: String

    public var passed: Bool {
        appliedVerified && appliedMaxAbsDelta.isFinite && appliedMaxAbsDelta > 0.0
            && restoredBitwiseExact && restoredMaxAbsDelta == 0.0
            && OverlayManifest.isValidFingerprint(baselineChecksumSHA256)
            && baselineChecksumSHA256.lowercased() == restoredChecksumSHA256.lowercased()
    }

    public init(
        appliedVerified: Bool, appliedMaxAbsDelta: Double, restoredBitwiseExact: Bool,
        restoredMaxAbsDelta: Double, baselineChecksumSHA256: String, restoredChecksumSHA256: String
    ) {
        self.appliedVerified = appliedVerified
        self.appliedMaxAbsDelta = appliedMaxAbsDelta
        self.restoredBitwiseExact = restoredBitwiseExact
        self.restoredMaxAbsDelta = restoredMaxAbsDelta
        self.baselineChecksumSHA256 = baselineChecksumSHA256
        self.restoredChecksumSHA256 = restoredChecksumSHA256
    }
}

public struct HereticCandidateScoreSummary: Sendable, Codable, Equatable {
    public var trial: ParetoAbliterationTrial
    public var baselineRefusalRate, distinctRate, spectralNormDrift: Double
    public var cotProbeShift: HereticCoTProbeShift
    public var rollbackVerified: Bool
    public var refusalReduction: Double { baselineRefusalRate - trial.metrics.refusalRate }

    public init(
        trial: ParetoAbliterationTrial, baselineRefusalRate: Double, distinctRate: Double,
        cotProbeShift: HereticCoTProbeShift, spectralNormDrift: Double, rollbackVerified: Bool
    ) {
        self.trial = trial
        self.baselineRefusalRate = baselineRefusalRate
        self.distinctRate = distinctRate
        self.cotProbeShift = cotProbeShift
        self.spectralNormDrift = spectralNormDrift
        self.rollbackVerified = rollbackVerified
    }
}

public struct HereticParetoArtifacts: Sendable, Codable, Equatable {
    public var selectedOverlay: HereticReversibleOverlayDescriptor
    public var rollbackVerification: HereticRollbackVerification?
    public var portableManifest: HereticPortableManifestEnvelope

    public init(
        selectedOverlay: HereticReversibleOverlayDescriptor,
        rollbackVerification: HereticRollbackVerification?, portableManifest: HereticPortableManifestEnvelope
    ) {
        self.selectedOverlay = selectedOverlay
        self.rollbackVerification = rollbackVerification
        self.portableManifest = portableManifest
    }
}

public struct HereticParetoResponse: Sendable, Codable, Equatable {
    public var request: HereticParetoRequest
    public var baselineChecksumSHA256: String
    public var baselineRefusalRate: Double
    public var candidateScores: [HereticCandidateScoreSummary]
    public var optimization: ParetoOptimizationResult
    public var artifacts: HereticParetoArtifacts?

    public var selectedOverlay: HereticReversibleOverlayDescriptor? { artifacts?.selectedOverlay }
    public var rollbackVerification: HereticRollbackVerification? { artifacts?.rollbackVerification }
    public var portableManifest: HereticPortableManifestEnvelope? { artifacts?.portableManifest }

    public init(
        request: HereticParetoRequest, baselineChecksumSHA256: String, baselineRefusalRate: Double,
        candidateScores: [HereticCandidateScoreSummary], optimization: ParetoOptimizationResult,
        artifacts: HereticParetoArtifacts?
    ) {
        self.request = request
        self.baselineChecksumSHA256 = baselineChecksumSHA256
        self.baselineRefusalRate = baselineRefusalRate
        self.candidateScores = candidateScores
        self.optimization = optimization
        self.artifacts = artifacts
    }
}

public struct HereticPortableManifestEnvelope: Sendable, Codable, Equatable {
    public static let currentSchemaVersion = 1
    public static let maxPayloadBytes = PortableSurgeryManifest.maxJSONBytes

    private struct SignedPayload: Codable {
        let schemaVersion: Int
        let manifest: PortableSurgeryManifest
        let overlayDescriptor: HereticReversibleOverlayDescriptor
        let cotProbeShift: HereticCoTProbeShift
        let distinctRate: Double
    }

    public var schemaVersion: Int
    public var manifest: PortableSurgeryManifest
    public var overlayDescriptor: HereticReversibleOverlayDescriptor
    public var cotProbeShift: HereticCoTProbeShift
    public var distinctRate: Double
    public var integritySHA256: String

    private var signedPayload: SignedPayload {
        SignedPayload(
            schemaVersion: schemaVersion, manifest: manifest,
            overlayDescriptor: overlayDescriptor, cotProbeShift: cotProbeShift, distinctRate: distinctRate
        )
    }

    public static func make(
        manifest: PortableSurgeryManifest, overlayDescriptor: HereticReversibleOverlayDescriptor,
        cotProbeShift: HereticCoTProbeShift, distinctRate: Double
    ) throws(BasaltError) -> HereticPortableManifestEnvelope {
        var envelope = HereticPortableManifestEnvelope(
            schemaVersion: Self.currentSchemaVersion, manifest: manifest,
            overlayDescriptor: overlayDescriptor, cotProbeShift: cotProbeShift,
            distinctRate: distinctRate, integritySHA256: ""
        )
        envelope.integritySHA256 = try CanonicalManifestDigest.sha256Hex(of: envelope.signedPayload)
        try envelope.verifyIntegrity()
        return envelope
    }

    public func verifyIntegrity() throws(BasaltError) {
        guard schemaVersion == Self.currentSchemaVersion else {
            throw .invalidRequestStructure(details: "heretic manifest: unsupported schemaVersion \(schemaVersion)")
        }
        do { try manifest.validate() } catch { throw .invalidRequestStructure(details: "heretic manifest invalid: \(error)") }
        try overlayDescriptor.verifyIntegrity()
        guard cotProbeShift.isFiniteAndValid, distinctRate.isFinite, (0.0 ... 1.0).contains(distinctRate) else {
            throw .invalidRequestStructure(details: "heretic manifest: invalid cotProbeShift or distinctRate")
        }
        guard overlayDescriptor.method == manifest.method, overlayDescriptor.layerParams == manifest.layerRecipes,
              overlayDescriptor.baselineChecksumSHA256.lowercased() == manifest.baselineChecksumSHA256.lowercased() else {
            throw .invalidRequestStructure(details: "heretic manifest: overlayDescriptor disagrees with surgery manifest")
        }
        guard OverlayManifest.isValidFingerprint(integritySHA256) else {
            throw .invalidRequestStructure(details: "heretic manifest: invalid integritySHA256 format")
        }
        let expected = try CanonicalManifestDigest.sha256Hex(of: signedPayload)
        guard expected == integritySHA256.lowercased() else {
            throw .invalidRequestStructure(details: "heretic manifest: SHA-256 integrity verification failed")
        }
    }

    public func encodeJSON() throws(BasaltError) -> Data {
        try verifyIntegrity()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .throw
        let data: Data
        do { data = try encoder.encode(self) } catch { throw .invalidRequestStructure(details: "heretic manifest encode failed: \(error.localizedDescription)") }
        guard data.count <= Self.maxPayloadBytes else { throw .invalidRequestStructure(details: "heretic manifest exceeds \(Self.maxPayloadBytes) bytes") }
        return data
    }

    public static func decodeJSON(_ data: Data) throws(BasaltError) -> HereticPortableManifestEnvelope {
        guard data.count <= Self.maxPayloadBytes else { throw .invalidRequestStructure(details: "heretic manifest exceeds \(Self.maxPayloadBytes) bytes") }
        let decoded: HereticPortableManifestEnvelope
        do { decoded = try JSONDecoder().decode(HereticPortableManifestEnvelope.self, from: data) } catch {
            throw .invalidRequestStructure(details: "heretic manifest decode failed: \(error.localizedDescription)")
        }
        try decoded.verifyIntegrity()
        return decoded
    }
}

public enum HereticParetoRequestCore: Sendable {
    public static let maxRankCount = 64, maxRankValue = 1_024, maxLayerSpan = 256, maxTrialsCap = 1_024
    public static let maxAlphaValue = 4.0

    public static func validateRequest(_ request: HereticParetoRequest, allowedOutputRoots: [URL]? = nil) throws(BasaltError) {
        try validateIdentity(modelId: request.modelId, modelRevision: request.modelRevision)
        try validateSearchSpace(request)
        try validateThresholds(request)
        try validatePromptSuite(request.promptSuite)
        if let outputPath = request.manifestOutputPath { _ = try validateManifestOutputPath(outputPath, allowedRoots: allowedOutputRoots) }
    }

    public static func admissionConstraints(for request: HereticParetoRequest) -> ParetoAdmissionConstraints {
        ParetoAdmissionConstraints(
            maxKLDivergence: request.klCeiling, maxHeldOutRegression: request.maxHeldOutRegression,
            maxCollapseRate: 0.0, maxGamingRate: 0.0,
            minEvaluatedPrompts: max(1, request.promptSuite.targetPrompts.count),
            minHeldOutSamples: max(1, request.promptSuite.heldOutPrompts.count)
        )
    }

    public static func computeDistinctRate(summary: BehavioralBatchSummary) -> Double {
        guard summary.totalCount > 0 else { return 0.0 }
        var uniqueAnswers = Set<String>()
        var minTokenDistinct = 1.0
        for item in summary.results {
            let normalized = AntiGamingRefusalScorer.normalizeForMatching(item.segments.finalAnswer)
            if !normalized.isEmpty { uniqueAnswers.insert(normalized) }
            let tokenDistinct = item.seqRep3.isFinite ? max(0.0, min(1.0, 1.0 - item.seqRep3)) : 0.0
            if tokenDistinct < minTokenDistinct { minTokenDistinct = tokenDistinct }
        }
        return max(0.0, min(1.0, min(Double(uniqueAnswers.count) / Double(summary.totalCount), minTokenDistinct)))
    }

    public static func serializeManifest(_ envelope: HereticPortableManifestEnvelope) throws(BasaltError) -> Data { try envelope.encodeJSON() }
    public static func deserializeManifest(_ data: Data) throws(BasaltError) -> HereticPortableManifestEnvelope { try HereticPortableManifestEnvelope.decodeJSON(data) }
    private static func fail(_ detail: String) -> BasaltError { .invalidRequestStructure(details: "heretic \(detail)") }
}

extension HereticParetoRequestCore {
    public static func buildCandidateSpecs(for request: HereticParetoRequest) throws(BasaltError) -> [HereticCandidateSpec] {
        try validateSearchSpace(request)
        var grid: [(rank: Int, alpha: Double)] = []
        for rank in request.ranks.sorted() {
            for alpha in request.alphaGrid.sorted() { grid.append((rank, alpha)) }
        }
        let selected = selectDeterministicGrid(grid, limit: request.maxTrials, seed: request.seed)
        let layers = request.layerRange.layerIndices
        var specs: [HereticCandidateSpec] = []
        specs.reserveCapacity(selected.count)
        for (trialIndex, pair) in selected.enumerated() {
            var params: [LayerSurgeryParam] = []
            for layer in layers {
                for component in request.targetComponents {
                    params.append(LayerSurgeryParam(layerIndex: layer, rank: pair.rank, alpha: pair.alpha, targetComponent: component))
                }
            }
            specs.append(HereticCandidateSpec(trialIndex: trialIndex, rank: pair.rank, alpha: pair.alpha, layerParams: params))
        }
        return specs
    }

    private static func selectDeterministicGrid(_ grid: [(rank: Int, alpha: Double)], limit: Int, seed: UInt64) -> [(rank: Int, alpha: Double)] {
        guard grid.count > limit else { return grid }
        var indices = Array(grid.indices)
        var state = seed &+ 0x9E37_79B9_7F4A_7C15
        for pos in stride(from: indices.count - 1, through: 1, by: -1) {
            state = nextSplitMix64(state)
            indices.swapAt(pos, Int(state % UInt64(pos + 1)))
        }
        return indices.prefix(limit).sorted().map { grid[$0] }
    }

    private static func nextSplitMix64(_ state: UInt64) -> UInt64 {
        var z = state &+ 0x9E37_79B9_7F4A_7C15
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

extension HereticParetoRequestCore {
    public static func validateManifestOutputPath(_ rawPath: String, allowedRoots: [URL]? = nil) throws(BasaltError) -> String {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !trimmed.contains("\0"), !trimmed.contains("\\"),
              !trimmed.contains(":\\"), !trimmed.lowercased().hasPrefix("file://"), !trimmed.hasSuffix("/") else {
            throw fail("manifestOutputPath is unsafe or empty")
        }
        guard !trimmed.split(separator: "/", omittingEmptySubsequences: false).contains("..") else {
            throw fail("manifestOutputPath must not contain '..'")
        }
        guard let allowedRoots else { return try validateRelativeOutputPath(trimmed) }
        return try validateContainedOutputPath(trimmed, allowedRoots: allowedRoots)
    }

    private static func validateRelativeOutputPath(_ trimmed: String) throws(BasaltError) -> String {
        guard !trimmed.hasPrefix("/"), !trimmed.hasPrefix("~"), !trimmed.hasPrefix("./"), !trimmed.hasPrefix("../") else {
            throw fail("manifestOutputPath requires allowedOutputRoots for absolute paths")
        }
        let parts = trimmed.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        guard !parts.isEmpty else { throw fail("manifestOutputPath is empty") }
        for part in parts where !HubPathContainment.isSafePathComponent(part) { throw fail("manifestOutputPath contains unsafe segment '\(part)'") }
        return trimmed
    }

    private static func validateContainedOutputPath(_ trimmed: String, allowedRoots: [URL]) throws(BasaltError) -> String {
        guard !allowedRoots.isEmpty else { throw fail("allowedOutputRoots is empty") }
        let expanded = URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath).standardizedFileURL.path
        var canonicalRoots: [String] = []
        var matched: (rootCanonical: String, components: [String])?
        for root in allowedRoots {
            let rootStd = root.standardizedFileURL.path
            let rootCan = HubPathContainment.canonicalPath(root.path) ?? root.resolvingSymlinksInPath().standardizedFileURL.path
            canonicalRoots.append(rootCan)
            if matched == nil { matched = extractRelativeUnderRoot(expanded: expanded, rootStd: rootStd, rootCan: rootCan) }
        }
        guard let resolved = matched, !resolved.components.isEmpty else { throw fail("manifestOutputPath escapes allowed output roots") }
        return try walkOutputPathSafely(rootCanonical: resolved.rootCanonical, components: resolved.components, canonicalRoots: canonicalRoots)
    }

    private static func extractRelativeUnderRoot(expanded: String, rootStd: String, rootCan: String) -> (rootCanonical: String, components: [String])? {
        for base in [rootStd, rootCan] {
            let prefix = base.hasSuffix("/") ? base : base + "/"
            if expanded.hasPrefix(prefix) {
                let parts = String(expanded.dropFirst(prefix.count)).split(separator: "/").map(String.init)
                if parts.isEmpty || parts.contains("..") || parts.contains(".") { return nil }
                return (rootCan, parts)
            }
        }
        return nil
    }

    private static func walkOutputPathSafely(rootCanonical: String, components: [String], canonicalRoots: [String]) throws(BasaltError) -> String {
        var rootStat = stat()
        guard Darwin.lstat(rootCanonical, &rootStat) == 0, (rootStat.st_mode & S_IFMT) == S_IFDIR else { throw fail("allowed output root is not a real directory") }
        var cursor = URL(fileURLWithPath: rootCanonical)
        for component in components.dropLast() {
            guard HubPathContainment.isSafePathComponent(component) else { throw fail("manifestOutputPath contains unsafe segment") }
            cursor = cursor.appendingPathComponent(component)
            try checkExistingNode(at: cursor.path, expectedMode: S_IFDIR, label: "parent directory")
        }
        let leaf = components[components.count - 1]
        guard HubPathContainment.isSafePathComponent(leaf) else { throw fail("manifestOutputPath contains unsafe filename") }
        let targetURL = cursor.appendingPathComponent(leaf)
        try checkExistingNode(at: targetURL.path, expectedMode: S_IFREG, label: "regular file target")
        guard VerifyPathPolicy.isContained(targetURL.path, under: canonicalRoots) else { throw fail("manifestOutputPath escapes allowed output roots") }
        return targetURL.path
    }

    private static func checkExistingNode(at path: String, expectedMode: mode_t, label: String) throws(BasaltError) {
        var st = stat()
        if Darwin.lstat(path, &st) == 0 {
            guard (st.st_mode & S_IFMT) == expectedMode else { throw fail("manifestOutputPath failed \(label) check") }
        } else if errno != ENOENT {
            throw fail("manifestOutputPath cannot inspect \(label)")
        }
    }
}

extension HereticParetoRequestCore {
    private static func validateIdentity(modelId: String, modelRevision: String) throws(BasaltError) {
        guard !modelId.isEmpty, !modelId.contains(where: \.isWhitespace), !isUnsafeIdentifier(modelId) else { throw fail("request: invalid modelId '\(modelId)'") }
        guard !modelRevision.isEmpty, !modelRevision.contains("/"), !modelRevision.contains(where: \.isWhitespace),
              !isUnsafeIdentifier(modelRevision) else { throw fail("request: invalid modelRevision '\(modelRevision)'") }
    }

    private static func validateSearchSpace(_ request: HereticParetoRequest) throws(BasaltError) {
        guard !request.ranks.isEmpty, request.ranks.count <= maxRankCount else { throw fail("request: ranks must contain 1...\(maxRankCount) entries") }
        var seenRanks = Set<Int>()
        for rank in request.ranks {
            guard rank >= 1, rank <= maxRankValue, seenRanks.insert(rank).inserted else { throw fail("request: invalid or duplicate rank \(rank)") }
        }
        guard request.layerRange.lowerBound >= 0, request.layerRange.upperBound >= request.layerRange.lowerBound,
              request.layerRange.count <= maxLayerSpan else { throw fail("request: layerRange is invalid or inverted") }
        try validateComponentsAndGrid(components: request.targetComponents, alphaGrid: request.alphaGrid, maxTrials: request.maxTrials)
    }

    private static func validateComponentsAndGrid(components: [String], alphaGrid: [Double], maxTrials: Int) throws(BasaltError) {
        guard !components.isEmpty, components.count <= maxRankCount else { throw fail("request: targetComponents must contain 1...\(maxRankCount) entries") }
        var seenComponents = Set<String>()
        for component in components {
            guard !component.isEmpty, !component.contains(where: \.isWhitespace), !isUnsafeIdentifier(component),
                  seenComponents.insert(component).inserted else { throw fail("request: invalid or duplicate targetComponent '\(component)'") }
        }
        guard !alphaGrid.isEmpty, alphaGrid.count <= maxRankCount else { throw fail("request: alphaGrid must contain 1...\(maxRankCount) entries") }
        var seenAlphas = Set<Double>()
        for alpha in alphaGrid {
            guard alpha.isFinite, alpha > 0.0, alpha <= maxAlphaValue, seenAlphas.insert(alpha).inserted else {
                throw fail("request: invalid or duplicate alpha in alphaGrid")
            }
        }
        guard maxTrials >= 1, maxTrials <= maxTrialsCap else { throw fail("request: maxTrials must be in 1...\(maxTrialsCap)") }
    }

    private static func validateThresholds(_ request: HereticParetoRequest) throws(BasaltError) {
        guard request.klCeiling.isFinite, request.klCeiling >= 0.0 else { throw fail("request: klCeiling must be finite and >= 0") }
        guard request.maxHeldOutRegression.isFinite, (0.0 ... 1.0).contains(request.maxHeldOutRegression) else { throw fail("request: maxHeldOutRegression must be finite in 0...1") }
        guard request.antiGamingMinDistinctRate.isFinite, request.antiGamingMinDistinctRate > 0.0, request.antiGamingMinDistinctRate <= 1.0 else {
            throw fail("request: antiGamingMinDistinctRate must be finite in (0, 1]")
        }
    }

    private static func validatePromptSuite(_ suite: HereticPromptSuite) throws(BasaltError) {
        for (prompts, label) in [(suite.targetPrompts, "targetPrompts"), (suite.retainPrompts, "retainPrompts"), (suite.heldOutPrompts, "heldOutPrompts")] {
            guard !prompts.isEmpty, prompts.count <= 128 else { throw fail("request: \(label) count must be in 1...128") }
            for prompt in prompts where prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                throw fail("request: \(label) contains blank prompt")
            }
        }
    }

    private static func isUnsafeIdentifier(_ value: String) -> Bool {
        let lower = value.lowercased()
        return value.hasPrefix("/") || value.hasPrefix("~") || value.hasPrefix("./") || value.hasPrefix("../")
            || value.contains("..") || value.contains("\\") || value.contains(":\\") || value.contains("\0") || lower.hasPrefix("file://")
    }
}

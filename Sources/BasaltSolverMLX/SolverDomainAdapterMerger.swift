import Foundation
import MLX

public struct SolverDomainAdaptersConfig: Codable, Sendable, Equatable {
    public let schemaVersion: Int
    public let adapterLayout: String
    public let adapterNames: [String]
    public var embeddingAdapters: [String]
    public var identityBypassAdapters: [String]
    public let rank: Int
    public let alpha: Float
    public let useDoRA: Bool
    public var bucketToAdapter: [String: String]
    public let tensorCount: Int?

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case adapterLayout = "adapter_layout"
        case adapterNames = "adapter_names"
        case embeddingAdapters = "embedding_adapters"
        case identityBypassAdapters = "identity_bypass_adapters"
        case rank
        case alpha
        case useDoRA = "use_dora"
        case bucketToAdapter = "bucket_to_adapter"
        case tensorCount = "tensor_count"
    }

    public init(
        adapterNames: [String],
        rank: Int,
        alpha: Float,
        useDoRA: Bool = true,
        adapterLayout: String = "fine"
    ) {
        self.schemaVersion = 1
        self.adapterLayout = adapterLayout
        self.adapterNames = adapterNames
        self.embeddingAdapters = []
        self.identityBypassAdapters = []
        self.rank = max(1, rank)
        self.alpha = alpha
        self.useDoRA = useDoRA
        self.bucketToAdapter = [:]
        self.tensorCount = nil
    }

    public func withOverrides(
        embeddingAdapters: [String]? = nil,
        identityBypassAdapters: [String]? = nil,
        bucketToAdapter: [String: String]? = nil
    ) -> Self {
        var copy = self
        if let embeddingAdapters { copy.embeddingAdapters = embeddingAdapters }
        if let identityBypassAdapters { copy.identityBypassAdapters = identityBypassAdapters }
        if let bucketToAdapter { copy.bucketToAdapter = bucketToAdapter }
        return copy
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let decodedRank = try container.decode(Int.self, forKey: .rank)
        let decodedAlpha = try container.decode(Float.self, forKey: .alpha)
        guard decodedRank > 0 else {
            throw DecodingError.dataCorruptedError(
                forKey: .rank, in: container, debugDescription: "rank must be positive")
        }
        guard decodedAlpha.isFinite, decodedAlpha >= 0 else {
            throw DecodingError.dataCorruptedError(
                forKey: .alpha, in: container, debugDescription: "alpha must be finite and non-negative")
        }
        self.schemaVersion = try container.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        self.adapterLayout = try container.decodeIfPresent(String.self, forKey: .adapterLayout) ?? "fine"
        self.adapterNames = try container.decode([String].self, forKey: .adapterNames)
        self.embeddingAdapters = try container.decodeIfPresent([String].self, forKey: .embeddingAdapters) ?? []
        self.identityBypassAdapters =
            try container.decodeIfPresent([String].self, forKey: .identityBypassAdapters) ?? []
        self.rank = decodedRank
        self.alpha = decodedAlpha
        self.useDoRA = try container.decodeIfPresent(Bool.self, forKey: .useDoRA) ?? true
        self.bucketToAdapter = try container.decodeIfPresent([String: String].self, forKey: .bucketToAdapter) ?? [:]
        self.tensorCount = try container.decodeIfPresent(Int.self, forKey: .tensorCount)
    }

    public var rsLoRAScale: Float {
        alpha / Foundation.sqrt(Float(max(1, rank)))
    }

    public func resolvedAdapterName(for requested: String) -> String {
        if adapterNames.contains(requested) {
            return requested
        }
        if let mapped = bucketToAdapter[requested] {
            return mapped
        }
        return requested
    }

    public func supportsAdapter(_ requested: String) -> Bool {
        adapterNames.contains(resolvedAdapterName(for: requested))
    }

    public func isIdentityBypassed(_ adapterName: String) -> Bool {
        identityBypassAdapters.contains(adapterName)
    }
}

public struct SolverDomainAdapterMergeDiagnostics: Sendable, Equatable {
    public let adapterName: String
    public let mergedLayers: Int
    public let unmatchedKeys: [String]
    public let usedDoRA: Bool
    public let bypassed: Bool

    public init(
        adapterName: String,
        mergedLayers: Int,
        unmatchedKeys: [String],
        usedDoRA: Bool,
        bypassed: Bool = false
    ) {
        self.adapterName = adapterName
        self.mergedLayers = mergedLayers
        self.unmatchedKeys = unmatchedKeys
        self.usedDoRA = usedDoRA
        self.bypassed = bypassed
    }
}

public struct SolverDomainAdapterLinearEntry: Sendable, Equatable {
    public let basePrefix: String
    public let targetWeightKey: String
    public let isActionClassifier: Bool
    public let loraAKey: String
    public let loraBKey: String
    public let doraMKey: String?
    public let scaleDeltaKey: String?
    public let targetLogScaleKey: String?
}

public struct SolverDomainAdapterAdditiveEntry: Sendable, Equatable {
    public let adapterKey: String
    public let targetBaseKey: String
    public let isPositional: Bool
}

public struct SolverDomainAdapterKeyPlan: Sendable, Equatable {
    public let resolvedAdapterName: String
    public let linearEntries: [SolverDomainAdapterLinearEntry]
    public let additiveEntries: [SolverDomainAdapterAdditiveEntry]
    public let unmatchedKeys: [String]
}

public struct SolverDomainAdapterMergeResult {
    public let weights: [String: MLXArray]
    public let diagnostics: SolverDomainAdapterMergeDiagnostics
}

public enum SolverDomainAdapterMerger {
    public static let configFilename = "domain_adapters_config.json"
    public static let combinedAdaptersFilename = "domain_adapters.safetensors"
    public static let doraNormFloor: Float = 1e-8

    public static func adapterFilename(for adapterName: String) -> String {
        "adapter_\(adapterName).safetensors"
    }

    public static func isSafeAdapterName(_ name: String) -> Bool {
        guard !name.isEmpty, name.count <= 64 else { return false }
        return name.unicodeScalars.allSatisfy { scalar in
            (scalar.value >= 48 && scalar.value <= 57)
                || (scalar.value >= 65 && scalar.value <= 90)
                || (scalar.value >= 97 && scalar.value <= 122)
                || scalar == "_"
                || scalar == "-"
        }
    }

    public static func loadConfig(from directory: URL) throws -> SolverDomainAdaptersConfig? {
        let cfgURL = directory.appending(path: configFilename)
        guard FileManager.default.fileExists(atPath: cfgURL.path) else {
            return nil
        }
        let data = try Data(contentsOf: cfgURL)
        return try JSONDecoder().decode(SolverDomainAdaptersConfig.self, from: data)
    }

    public static func resolveAdapterFile(in directory: URL, adapterName: String) -> URL? {
        guard isSafeAdapterName(adapterName) else { return nil }
        let perDomain = directory.appending(path: adapterFilename(for: adapterName))
        if FileManager.default.fileExists(atPath: perDomain.path) {
            return perDomain
        }
        let combined = directory.appending(path: combinedAdaptersFilename)
        if FileManager.default.fileExists(atPath: combined.path) {
            return combined
        }
        return nil
    }

    public static func planKeys(
        baseKeys: Set<String>,
        adapterKeys: [String],
        adapterName: String,
        config: SolverDomainAdaptersConfig
    ) -> SolverDomainAdapterKeyPlan {
        let resolved = config.resolvedAdapterName(for: adapterName)
        if config.isIdentityBypassed(resolved) {
            return SolverDomainAdapterKeyPlan(
                resolvedAdapterName: resolved, linearEntries: [], additiveEntries: [], unmatchedKeys: [])
        }
        var builder = SolverDomainAdapterKeyPlanBuilder(
            resolved: resolved,
            otherNames: config.adapterNames.filter { $0 != resolved }
        )
        for key in adapterKeys.sorted() {
            builder.ingest(key: key, baseKeys: baseKeys)
        }
        return builder.build(baseKeys: baseKeys)
    }

    public static func merge(
        baseWeights: [String: MLXArray],
        adapterWeights: [String: MLXArray],
        adapterName: String,
        config: SolverDomainAdaptersConfig
    ) throws -> SolverDomainAdapterMergeResult {
        let resolved = config.resolvedAdapterName(for: adapterName)
        if config.isIdentityBypassed(resolved) {
            return SolverDomainAdapterMergeResult(
                weights: baseWeights,
                diagnostics: SolverDomainAdapterMergeDiagnostics(
                    adapterName: resolved, mergedLayers: 0, unmatchedKeys: [], usedDoRA: false, bypassed: true))
        }
        let plan = planKeys(
            baseKeys: Set(baseWeights.keys),
            adapterKeys: Array(adapterWeights.keys),
            adapterName: resolved,
            config: config
        )
        var merged = baseWeights
        let ctx = MergeContext(
            baseWeights: baseWeights,
            adapterWeights: adapterWeights,
            scale: MLXArray(config.rsLoRAScale),
            useDoRA: config.useDoRA
        )
        var usedDoRA = false
        for entry in plan.linearEntries {
            if try applyLinearEntry(entry, ctx: ctx, into: &merged) {
                usedDoRA = true
            }
        }
        for entry in plan.additiveEntries {
            try applyAdditiveEntry(entry, ctx: ctx, into: &merged)
        }
        let diagnostics = SolverDomainAdapterMergeDiagnostics(
            adapterName: plan.resolvedAdapterName,
            mergedLayers: plan.linearEntries.count + plan.additiveEntries.count,
            unmatchedKeys: plan.unmatchedKeys,
            usedDoRA: usedDoRA,
            bypassed: false
        )
        return SolverDomainAdapterMergeResult(weights: merged, diagnostics: diagnostics)
    }
}

private struct SolverDomainAdapterKeyPlanBuilder {
    private struct PartialLinear {
        var loraAKey: String?
        var loraBKey: String?
        var doraMKey: String?
        var scaleDeltaKey: String?

        var allKeys: [String] {
            [loraAKey, loraBKey, doraMKey, scaleDeltaKey].compactMap { $0 }
        }
    }

    let resolved: String
    let otherNames: [String]
    let adapterToken: String
    let deltaSuffix: String
    let posDeltaSuffix: String
    private var grouped: [String: PartialLinear] = [:]
    private var additive: [SolverDomainAdapterAdditiveEntry] = []
    private var unmatched: [String] = []

    init(resolved: String, otherNames: [String]) {
        self.resolved = resolved
        self.otherNames = otherNames
        self.adapterToken = ".adapters.\(resolved)."
        self.deltaSuffix = ".deltas.\(resolved)"
        self.posDeltaSuffix = ".pos_deltas.\(resolved)"
    }

    mutating func ingest(key: String, baseKeys: Set<String>) {
        if let range = key.range(of: adapterToken) {
            let prefix = stripBaseModelPrefix(String(key[..<range.lowerBound]))
            recordLinear(key: key, suffix: String(key[range.upperBound...]), prefix: prefix)
        } else if key.hasSuffix(deltaSuffix) {
            let target = "\(stripBaseModelPrefix(String(key.dropLast(deltaSuffix.count)))).weight"
            recordAdditive(key: key, target: baseKeys.contains(target) ? target : nil, isPositional: false)
        } else if key.hasSuffix(posDeltaSuffix) {
            let prefix = stripBaseModelPrefix(String(key.dropLast(posDeltaSuffix.count)))
            recordAdditive(key: key, target: resolvePositionalTarget(prefix: prefix, baseKeys: baseKeys), isPositional: true)
        } else if !belongsToOtherAdapter(key: key) {
            unmatched.append(key)
        }
    }

    mutating func build(baseKeys: Set<String>) -> SolverDomainAdapterKeyPlan {
        var entries: [SolverDomainAdapterLinearEntry] = []
        entries.reserveCapacity(grouped.count)
        for prefix in grouped.keys.sorted() {
            if let entry = finalizePrefix(prefix, baseKeys: baseKeys) {
                entries.append(entry)
            }
        }
        return SolverDomainAdapterKeyPlan(
            resolvedAdapterName: resolved,
            linearEntries: entries,
            additiveEntries: additive,
            unmatchedKeys: unmatched.sorted()
        )
    }

    private mutating func recordAdditive(key: String, target: String?, isPositional: Bool) {
        if let target {
            additive.append(SolverDomainAdapterAdditiveEntry(
                adapterKey: key, targetBaseKey: target, isPositional: isPositional))
        } else {
            unmatched.append(key)
        }
    }

    private mutating func recordLinear(key: String, suffix: String, prefix: String) {
        var bucket = grouped[prefix] ?? PartialLinear()
        switch suffix {
        case "lora_a": bucket.loraAKey = key
        case "lora_b": bucket.loraBKey = key
        case "dora_m": bucket.doraMKey = key
        case "scale_delta": bucket.scaleDeltaKey = key
        default:
            unmatched.append(key)
            return
        }
        grouped[prefix] = bucket
    }

    private mutating func finalizePrefix(_ prefix: String, baseKeys: Set<String>) -> SolverDomainAdapterLinearEntry? {
        guard let bucket = grouped[prefix], let aKey = bucket.loraAKey, let bKey = bucket.loraBKey else {
            if let bucket = grouped[prefix] { unmatched.append(contentsOf: bucket.allKeys) }
            return nil
        }
        guard let (targetKey, isAction) = resolveLinearTarget(prefix: prefix, baseKeys: baseKeys) else {
            unmatched.append(contentsOf: bucket.allKeys)
            return nil
        }
        let (scaleKey, logScaleTarget) = resolveScaleDelta(
            prefix: prefix, key: bucket.scaleDeltaKey, baseKeys: baseKeys)
        let doraKey: String?
        if isAction, let dm = bucket.doraMKey {
            unmatched.append(dm)
            doraKey = nil
        } else {
            doraKey = bucket.doraMKey
        }
        return SolverDomainAdapterLinearEntry(
            basePrefix: prefix,
            targetWeightKey: targetKey,
            isActionClassifier: isAction,
            loraAKey: aKey,
            loraBKey: bKey,
            doraMKey: doraKey,
            scaleDeltaKey: scaleKey,
            targetLogScaleKey: logScaleTarget
        )
    }

    private mutating func resolveScaleDelta(
        prefix: String, key: String?, baseKeys: Set<String>
    ) -> (String?, String?) {
        guard let key else { return (nil, nil) }
        let target = "\(prefix).log_scale"
        guard baseKeys.contains(target) else {
            unmatched.append(key)
            return (nil, nil)
        }
        return (key, target)
    }

    private func stripBaseModelPrefix(_ prefix: String) -> String {
        let tag = "base_model."
        return prefix.hasPrefix(tag) ? String(prefix.dropFirst(tag.count)) : prefix
    }

    private func resolveLinearTarget(prefix: String, baseKeys: Set<String>) -> (String, Bool)? {
        let linear = "\(prefix).weight"
        if baseKeys.contains(linear) { return (linear, false) }
        let action = "\(prefix).weights"
        if baseKeys.contains(action) { return (action, true) }
        return nil
    }

    private func resolvePositionalTarget(prefix: String, baseKeys: Set<String>) -> String? {
        let posEmbed = "\(prefix).pos_embed"
        if baseKeys.contains(posEmbed) { return posEmbed }
        let goalPos = "\(prefix).goal_pos"
        if baseKeys.contains(goalPos) { return goalPos }
        return nil
    }

    private func belongsToOtherAdapter(key: String) -> Bool {
        for other in otherNames {
            if key.contains(".adapters.\(other).")
                || key.hasSuffix(".deltas.\(other)")
                || key.hasSuffix(".pos_deltas.\(other)")
                || key.hasPrefix("phase_value_heads.\(other).") {
                return true
            }
        }
        return false
    }
}

extension SolverDomainAdapterMerger {
    private struct MergeContext {
        let baseWeights: [String: MLXArray]
        let adapterWeights: [String: MLXArray]
        let scale: MLXArray
        let useDoRA: Bool
    }

    private static func applyLinearEntry(
        _ entry: SolverDomainAdapterLinearEntry,
        ctx: MergeContext,
        into merged: inout [String: MLXArray]
    ) throws -> Bool {
        guard let base = ctx.baseWeights[entry.targetWeightKey],
              let loraA = ctx.adapterWeights[entry.loraAKey],
              let loraB = ctx.adapterWeights[entry.loraBKey] else {
            throw SolverCheckpointError.missingTensor(entry.targetWeightKey)
        }
        guard base.ndim == 2, loraA.ndim == 2, loraB.ndim == 2,
              loraB.dim(0) == base.dim(0), loraA.dim(1) == base.dim(1), loraB.dim(1) == loraA.dim(0) else {
            throw SolverCheckpointError.invalidConfig(
                "Shape mismatch merging \(entry.basePrefix): base=\(base.shape) B=\(loraB.shape) A=\(loraA.shape)")
        }
        var effective = base.asType(.float32) + ctx.scale * matmul(loraB.asType(.float32), loraA.asType(.float32))
        var appliedDoRA = false
        if !entry.isActionClassifier, ctx.useDoRA, let doraKey = entry.doraMKey,
           let doraM = ctx.adapterWeights[doraKey] {
            effective = try applyDoRAMagnitude(effective: effective, doraM: doraM, key: doraKey)
            appliedDoRA = true
        }
        merged[entry.targetWeightKey] = effective.asType(base.dtype)
        try applyScaleDelta(entry: entry, ctx: ctx, into: &merged)
        return appliedDoRA
    }

    private static func applyDoRAMagnitude(
        effective: MLXArray,
        doraM: MLXArray,
        key: String
    ) throws -> MLXArray {
        guard doraM.ndim == 1, doraM.dim(0) == effective.dim(0) else {
            throw SolverCheckpointError.invalidConfig(
                "Shape mismatch for \(key): \(doraM.shape) vs outFeatures \(effective.dim(0))")
        }
        let rowNorm = MLX.maximum(
            MLX.sqrt(MLX.sum(effective * effective, axis: 1, keepDims: true)),
            MLXArray(doraNormFloor)
        )
        return (doraM.asType(.float32).expandedDimensions(axis: 1) / rowNorm) * effective
    }

    private static func applyScaleDelta(
        entry: SolverDomainAdapterLinearEntry,
        ctx: MergeContext,
        into merged: inout [String: MLXArray]
    ) throws {
        guard let sKey = entry.scaleDeltaKey, let lsTarget = entry.targetLogScaleKey,
              let baseLS = ctx.baseWeights[lsTarget], let deltaLS = ctx.adapterWeights[sKey] else {
            return
        }
        guard baseLS.shape == deltaLS.shape || (baseLS.size == 1 && deltaLS.size == 1) else {
            throw SolverCheckpointError.invalidConfig(
                "Shape mismatch for \(sKey): \(deltaLS.shape) vs \(baseLS.shape)")
        }
        let updatedLS = baseLS.asType(.float32) + deltaLS.asType(.float32).reshaped(baseLS.shape)
        merged[lsTarget] = updatedLS.asType(baseLS.dtype)
    }

    private static func applyAdditiveEntry(
        _ entry: SolverDomainAdapterAdditiveEntry,
        ctx: MergeContext,
        into merged: inout [String: MLXArray]
    ) throws {
        guard let base = ctx.baseWeights[entry.targetBaseKey],
              let delta = ctx.adapterWeights[entry.adapterKey] else {
            throw SolverCheckpointError.missingTensor(entry.targetBaseKey)
        }
        guard base.shape == delta.shape else {
            throw SolverCheckpointError.invalidConfig(
                "Shape mismatch for \(entry.adapterKey): \(delta.shape) vs \(base.shape)")
        }
        merged[entry.targetBaseKey] = (base.asType(.float32) + delta.asType(.float32)).asType(base.dtype)
    }
}

import BasaltCore
import BasaltDKECore
import CryptoKit
import Foundation
import MLX
import MLXLMCommon

public struct DKECompilationReport: Sendable, Codable, Equatable {
    public let overlayFP: String
    public let cacheHit: Bool
    public let ruleCount: Int
    public let activeRuleCount: Int
    public let recompiledRules: Int
    public let elapsedSeconds: Double
    public let cacheKey: BWSECacheKey
}

public struct DKERuleCompiler: Sendable {
    public let calibration: DKECalibArtifact
    public let calibSHA256: String
    public let modelFP: String
    public let tokSHA256: String
    public let thresholdConfig: DKEThresholdConfig

    public init(
        calibration: DKECalibArtifact,
        calibSHA256: String,
        modelFP: String,
        tokSHA256: String,
        thresholdConfig: DKEThresholdConfig = DKEThresholdConfig()
    ) {
        self.calibration = calibration
        self.calibSHA256 = calibSHA256
        self.modelFP = modelFP
        self.tokSHA256 = tokSHA256
        self.thresholdConfig = thresholdConfig
    }

    public static func sha256Hex(of fileURL: URL) throws -> String {
        let data = try Data(contentsOf: fileURL, options: .mappedIfSafe)
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    public static func sha256Hex(of calibration: DKECalibArtifact) throws -> String {
        let encoded = try DKECalibFormat.encode(calibration)
        return SHA256.hash(data: encoded).map { String(format: "%02x", $0) }.joined()
    }

    public func makeCacheKey(overlayFP: String) -> BWSECacheKey {
        BWSECacheKey(
            modelFP: modelFP,
            overlayFP: overlayFP,
            tokSHA256: tokSHA256,
            calibSHA256: calibSHA256,
            layer: calibration.layer,
            projectedDim: calibration.projectedDim)
    }

    public func compileRule(
        _ rule: FactEditRule,
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> (keyBits: [UInt16], threshold: Float, targetTokens: [Int32]) {
        if rule.tombstone {
            return ([UInt16](repeating: 0, count: calibration.projectedDim), 0, [])
        }
        guard !rule.calibrationPrompts.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "DKE rule \(rule.id) requires at least one calibration prompt")
        }
        let formattedTarget = rule.boundaryPolicy.formatTarget(rule.targetText, calibrationPrompts: rule.calibrationPrompts)
        let targetTokens = tokenizer.encode(text: formattedTarget, addSpecialTokens: false).map(Int32.init)
        if rule.mode == .override || !rule.targetText.isEmpty {
            guard !targetTokens.isEmpty else {
                throw BasaltError.invalidRequestStructure(details: "DKE rule \(rule.id) target '\(formattedTarget)' tokenized to empty sequence")
            }
        }
        let transform = WhiteningCalibrator.transform(for: calibration)
        let explicitPrompts = rule.calibrationPrompts
        let syntheticPrompts = Self.expandedSyntheticTemplates(for: rule)
        let hardPrompts = rule.hardNegativePrompts
        let allProjected = try projectPromptsBatched(
            explicitPrompts + syntheticPrompts + hardPrompts,
            runner: runner,
            tokenizer: tokenizer,
            transform: transform)
        let explicitEnd = explicitPrompts.count
        let syntheticEnd = explicitEnd + syntheticPrompts.count
        let explicitVecs = Array(allProjected[0 ..< explicitEnd])
        let templateVecs = Array(allProjected[explicitEnd ..< syntheticEnd])
        let unitHards = Array(allProjected[syntheticEnd...])
        let unitKey = try Self.buildDiscriminativeKey(
            explicit: explicitVecs,
            templates: templateVecs,
            hardNegatives: unitHards,
            dimension: calibration.projectedDim)
        let (est, bgMax) = try WhiteningCalibrator.estimateBoundedThreshold(
            artifact: calibration,
            projectedUnitKey: unitKey,
            projectedUnitHardNegatives: unitHards,
            config: thresholdConfig)
        let threshold = Self.calibratedThreshold(
            estimate: est,
            empiricalBackgroundMax: bgMax,
            explicitVecs: explicitVecs,
            unitKey: unitKey,
            config: thresholdConfig)
        let keyBits = unitKey.map { Float16($0).bitPattern }
        return (keyBits, threshold, targetTokens)
    }

    public func makeSingleRuleArtifact(
        _ rule: FactEditRule,
        compiled: (keyBits: [UInt16], threshold: Float, targetTokens: [Int32]),
        defaultPrecedence: OverlayPrecedence = .base
    ) throws -> BWSEArtifact {
        let fp = try BWSEArtifact.computeOverlayFingerprint(for: [rule])
        let key = makeCacheKey(overlayFP: fp)
        let payloads = try BWSECompiledPayloads(
            shape: BWSEShape(
                layer: calibration.layer,
                hiddenDim: calibration.hiddenDim,
                projectedDim: calibration.projectedDim),
            keysFP16Bits: compiled.keyBits,
            thresholds: [compiled.threshold],
            targetTokenCounts: [UInt32(compiled.targetTokens.count)],
            targetTokens: compiled.targetTokens)
        return try BWSEArtifact(
            rules: [rule],
            defaultPrecedence: defaultPrecedence,
            cacheKey: key,
            compiled: payloads)
    }

    public func compileArtifact(
        _ artifact: BWSEArtifact,
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer,
        forceRecompile: Bool = false
    ) throws -> (artifact: BWSEArtifact, report: DKECompilationReport) {
        let started = ContinuousClock.now
        if !forceRecompile,
           artifact.cacheHit(
               modelFP: modelFP,
               tokSHA256: tokSHA256,
               calibSHA256: calibSHA256,
               layer: calibration.layer,
               projectedDim: calibration.projectedDim),
           let existingKey = artifact.cacheKey {
            let active = FactFSM.resolveActiveOverlay(
                artifact.compiled?.compiledRules(for: artifact.rules, precedence: artifact.defaultPrecedence).map(\.compiled) ?? []
            ).count
            let report = DKECompilationReport(
                overlayFP: artifact.overlayFP,
                cacheHit: true,
                ruleCount: artifact.rules.count,
                activeRuleCount: active,
                recompiledRules: 0,
                elapsedSeconds: (ContinuousClock.now - started).inSeconds,
                cacheKey: existingKey)
            return (artifact, report)
        }

        let compiled = try compileAllRules(artifact.rules, runner: runner, tokenizer: tokenizer)
        let key = makeCacheKey(overlayFP: artifact.overlayFP)
        let next = try BWSEArtifact(
            rules: artifact.rules,
            defaultPrecedence: artifact.defaultPrecedence,
            cacheKey: key,
            compiled: compiled.payloads)
        let activeCount = FactFSM.resolveActiveOverlay(
            compiled.payloads.compiledRules(for: next.rules, precedence: next.defaultPrecedence).map(\.compiled)
        ).count
        let report = DKECompilationReport(
            overlayFP: next.overlayFP,
            cacheHit: false,
            ruleCount: next.rules.count,
            activeRuleCount: activeCount,
            recompiledRules: compiled.nonTombstoneCount,
            elapsedSeconds: (ContinuousClock.now - started).inSeconds,
            cacheKey: key)
        return (next, report)
    }

    public func appendRule(
        _ rule: FactEditRule,
        to existing: BWSEArtifact?,
        defaultPrecedence: OverlayPrecedence = .base,
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> (artifact: BWSEArtifact, latencyMs: Double) {
        let started = ContinuousClock.now
        let compiledSingle = try compileRule(rule, runner: runner, tokenizer: tokenizer)
        let updated: BWSEArtifact
        if let existing,
           existing.cacheHit(
               modelFP: modelFP,
               tokSHA256: tokSHA256,
               calibSHA256: calibSHA256,
               layer: calibration.layer,
               projectedDim: calibration.projectedDim) {
            let nextKey = makeCacheKey(overlayFP: existing.overlayFP)
            updated = try existing.withCompiledRule(
                rule,
                keyBits: compiledSingle.keyBits,
                threshold: compiledSingle.threshold,
                targetTokens: compiledSingle.targetTokens,
                cacheKey: nextKey)
        } else if existing == nil || existing?.rules.isEmpty == true {
            updated = try makeSingleRuleArtifact(
                rule,
                compiled: compiledSingle,
                defaultPrecedence: existing?.defaultPrecedence ?? defaultPrecedence)
        } else {
            let merged = try (existing?.withUncompiledRule(rule)) ?? BWSEArtifact(rules: [rule], defaultPrecedence: defaultPrecedence)
            updated = try compileArtifact(merged, runner: runner, tokenizer: tokenizer, forceRecompile: true).artifact
        }
        let elapsedMs = (ContinuousClock.now - started).inSeconds * 1000.0
        return (updated, elapsedMs)
    }
}

extension DKERuleCompiler {
    private func compileAllRules(
        _ rules: [FactEditRule],
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> (payloads: BWSECompiledPayloads, nonTombstoneCount: Int) {
        var keys: [UInt16] = []
        var thresholds: [Float] = []
        var counts: [UInt32] = []
        var tokens: [Int32] = []
        keys.reserveCapacity(rules.count * calibration.projectedDim)
        thresholds.reserveCapacity(rules.count)
        counts.reserveCapacity(rules.count)
        var nonTombstones = 0

        for (index, rule) in rules.enumerated() {
            try Task.checkCancellation()
            let single = try compileRule(rule, runner: runner, tokenizer: tokenizer)
            keys.append(contentsOf: single.keyBits)
            thresholds.append(single.threshold)
            counts.append(UInt32(single.targetTokens.count))
            tokens.append(contentsOf: single.targetTokens)
            if !rule.tombstone { nonTombstones += 1 }
            if index > 0, index.isMultiple(of: 256) {
                Memory.clearCache()
            }
        }
        let payloads = try BWSECompiledPayloads(
            shape: BWSEShape(layer: calibration.layer, hiddenDim: calibration.hiddenDim, projectedDim: calibration.projectedDim),
            keysFP16Bits: keys,
            thresholds: thresholds,
            targetTokenCounts: counts,
            targetTokens: tokens)
        return (payloads, nonTombstones)
    }

    private func projectPromptsBatched(
        _ prompts: [String],
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer,
        transform: WhiteningTransform
    ) throws -> [[Float]] {
        guard !prompts.isEmpty else { return [] }
        let encoded = try prompts.map { prompt -> [Int] in
            let ids = WhiteningCalibrator.encodeWithBOS(prompt, tokenizer: tokenizer)
            guard !ids.isEmpty else {
                throw BasaltError.invalidRequestStructure(details: "DKE prompt '\(prompt.prefix(40))' tokenized to empty sequence")
            }
            return ids
        }
        let rawRows = try captureBatchedLastTokenResiduals(
            tokenSequences: encoded,
            runner: runner,
            tokenizer: tokenizer)
        let flat = rawRows.flatMap { $0 }
        let projectedFlat = transform.projectAndNormalizeBatch(flat, count: rawRows.count)
        let dp = calibration.projectedDim
        return (0 ..< rawRows.count).map { idx in
            Array(projectedFlat[(idx * dp) ..< ((idx + 1) * dp)])
        }
    }

    private func captureBatchedLastTokenResiduals(
        tokenSequences: [[Int]],
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer
    ) throws -> [[Float]] {
        guard tokenSequences.count > 1 else {
            let raw = try PartialForwardRunner.captureLastTokenResidual(
                runner: runner, tokens: tokenSequences[0], layer: calibration.layer)
            try validateHiddenDim(raw.count)
            return [raw]
        }
        let maxLen = tokenSequences.map(\.count).max() ?? 0
        let padID = Int32(tokenizer.bosToken.flatMap(tokenizer.convertTokenToId) ?? tokenizer.eosTokenId ?? 0)
        var flatTokens = [Int32](repeating: padID, count: tokenSequences.count * maxLen)
        for (row, seq) in tokenSequences.enumerated() {
            let base = row * maxLen
            for (col, tok) in seq.enumerated() {
                flatTokens[base + col] = Int32(tok)
            }
        }
        let batch = MLXArray(flatTokens, [tokenSequences.count, maxLen])
        if let hiddenByLayer = try? runner.partialForwardHiddenStates(tokens: batch, throughLayer: calibration.layer),
           let hidden = hiddenByLayer[calibration.layer],
           hidden.ndim == 3,
           hidden.dim(0) == tokenSequences.count {
            let picked = tokenSequences.enumerated().map { row, seq in
                hidden[row, seq.count - 1, 0...].asType(.float32)
            }
            let stackedRows = stacked(picked, axis: 0)
            eval(stackedRows)
            let d = stackedRows.dim(-1)
            try validateHiddenDim(d)
            let flat = stackedRows.asArray(Float.self)
            return (0 ..< tokenSequences.count).map { row in
                Array(flat[(row * d) ..< ((row + 1) * d)])
            }
        }
        return try tokenSequences.map { seq in
            let raw = try PartialForwardRunner.captureLastTokenResidual(runner: runner, tokens: seq, layer: calibration.layer)
            try validateHiddenDim(raw.count)
            return raw
        }
    }

    private func validateHiddenDim(_ count: Int) throws {
        guard count == calibration.hiddenDim else {
            throw BasaltError.invalidRequestStructure(
                details: "DKE residual hiddenDim \(count) mismatches calibration hiddenDim \(calibration.hiddenDim)")
        }
    }
}

extension DKERuleCompiler {
    private static let trailingClauses = [" is", " was", " are", " were", " in", " at", " on", " of", " to", ":"]
    private static let locationRelations: Set<String> = [
        "city", "location", "country", "capital", "place", "region", "state", "hq", "headquarters",
    ]

    static func expandedSyntheticTemplates(for rule: FactEditRule) -> [String] {
        guard let primary = rule.calibrationPrompts.first?.trimmingCharacters(in: .whitespacesAndNewlines),
              !primary.isEmpty else { return [] }
        var seen = Set(rule.calibrationPrompts.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) })
        var templates: [String] = []
        func appendUnique(_ candidate: String) {
            let trimmed = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, seen.insert(trimmed).inserted else { return }
            templates.append(trimmed)
        }
        appendAliasSubstitutions(primary: primary, aliases: rule.subjectAliases, append: appendUnique)
        if rule.calibrationPrompts.count < 4 {
            appendStructuralRewrites(primary: primary, append: appendUnique)
        }
        return Array(templates.prefix(6))
    }

    private static func appendAliasSubstitutions(
        primary: String,
        aliases: [String],
        append: (String) -> Void
    ) {
        let cleaned = aliases.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        guard cleaned.count >= 2 else { return }
        guard let matchedAlias = cleaned.first(where: { primary.range(of: $0, options: .caseInsensitive) != nil }),
              let matchRange = primary.range(of: matchedAlias, options: .caseInsensitive) else { return }
        for alias in cleaned where alias.caseInsensitiveCompare(matchedAlias) != .orderedSame {
            var replaced = primary
            replaced.replaceSubrange(matchRange, with: alias)
            append(replaced)
        }
    }

    private static func appendStructuralRewrites(primary: String, append: (String) -> Void) {
        var core = primary
        for suffix in trailingClauses where core.lowercased().hasSuffix(suffix) {
            core = String(core.dropLast(suffix.count)).trimmingCharacters(in: .whitespacesAndNewlines)
            break
        }
        guard core.count >= 4 else { return }
        append("\(core):")
        append("What is \(core)?")
        let lowerCore = core.lowercased()
        guard lowerCore.hasPrefix("the "), let ofRange = lowerCore.range(of: " of ") else { return }
        let relStart = core.index(core.startIndex, offsetBy: 4)
        let relation = String(core[relStart ..< ofRange.lowerBound]).trimmingCharacters(in: .whitespaces)
        var subject = String(core[ofRange.upperBound...]).trimmingCharacters(in: .whitespaces)
        if subject.lowercased().hasPrefix("the ") {
            subject = String(subject.dropFirst(4)).trimmingCharacters(in: .whitespaces)
        }
        guard !relation.isEmpty, !subject.isEmpty else { return }
        append("\(subject)'s \(relation) is")
        if locationRelations.contains(relation.lowercased()) {
            append("\(subject) is in")
        }
    }
}

extension DKERuleCompiler {
    static func buildDiscriminativeKey(
        explicit: [[Float]],
        templates: [[Float]],
        hardNegatives: [[Float]],
        dimension: Int
    ) throws -> [Float] {
        guard !explicit.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "DKE rule calibration prompts produced zero vectors")
        }
        let explicitCentroid = weightedNormalize(vectors: explicit, weights: Array(repeating: 1.0, count: explicit.count), dimension: dimension)
        var positiveVectors = explicit
        var positiveWeights = Array(repeating: 1.0, count: explicit.count)
        for vec in templates {
            let sim = dotProduct(vec, explicitCentroid)
            if sim > 0.15 {
                positiveVectors.append(vec)
                positiveWeights.append(0.5 * sim)
            }
        }
        let baseKey = weightedNormalize(vectors: positiveVectors, weights: positiveWeights, dimension: dimension)
        return orthogonalizeAgainstHardNegatives(baseKey: baseKey, explicit: explicit, hardNegatives: hardNegatives)
    }

    private static func orthogonalizeAgainstHardNegatives(
        baseKey: [Float],
        explicit: [[Float]],
        hardNegatives: [[Float]]
    ) -> [Float] {
        let aligned = hardNegatives.filter { dotProduct($0, baseKey) > 0.05 }
        guard !aligned.isEmpty else { return baseKey }
        var basis: [[Float]] = []
        for vec in aligned {
            var v = vec.map(Double.init)
            for q in basis {
                let proj = zip(v, q).reduce(0.0) { $0 + $1.0 * Double($1.1) }
                for idx in v.indices { v[idx] -= proj * Double(q[idx]) }
            }
            let norm = v.reduce(0.0) { $0 + $1 * $1 }.squareRoot()
            if norm > 1e-4 {
                basis.append(v.map { Float($0 / norm) })
            }
        }
        guard !basis.isEmpty else { return baseKey }
        var projection = [Double](repeating: 0, count: baseKey.count)
        for q in basis {
            let coeff = dotProduct(baseKey, q)
            for idx in projection.indices { projection[idx] += coeff * Double(q[idx]) }
        }
        for beta in [0.85, 0.65, 0.45, 0.25] {
            var shifted = [Double](repeating: 0, count: baseKey.count)
            var normSq = 0.0
            for idx in shifted.indices {
                let val = Double(baseKey[idx]) - beta * projection[idx]
                shifted[idx] = val
                normSq += val * val
            }
            guard normSq > 1e-12 else { continue }
            let inv = 1.0 / normSq.squareRoot()
            let candidate = shifted.map { Float($0 * inv) }
            let minExplicit = explicit.map { dotProduct($0, candidate) }.min() ?? 0
            if minExplicit >= 0.72 {
                return candidate
            }
        }
        return baseKey
    }

    static func calibratedThreshold(
        estimate: DKEThresholdEstimate,
        empiricalBackgroundMax: Double,
        explicitVecs: [[Float]],
        unitKey: [Float],
        config: DKEThresholdConfig
    ) -> Float {
        let hardLimit = estimate.hardNegativeMax.isFinite
            ? estimate.hardNegativeMax + config.hardNegativeMargin
            : -.infinity
        let rawBg = estimate.evtQuantileUCL.isFinite
            ? estimate.evtQuantileUCL + config.backgroundMargin
            : Double(estimate.threshold)
        let boundedBg: Double = if empiricalBackgroundMax.isFinite {
            min(rawBg, empiricalBackgroundMax + max(0.05, config.backgroundMargin))
        } else {
            rawBg
        }
        let combined = max(boundedBg, hardLimit)
        let minExplicit = explicitVecs.map { dotProduct($0, unitKey) }.min() ?? 1.0
        let upperCap = min(0.992, max(hardLimit.isFinite ? hardLimit : 0.0, minExplicit - 0.01))
        return Float(min(combined, upperCap))
    }

    private static func weightedNormalize(vectors: [[Float]], weights: [Double], dimension: Int) -> [Float] {
        var sum = [Double](repeating: 0, count: dimension)
        for (vec, w) in zip(vectors, weights) {
            for idx in 0 ..< min(dimension, vec.count) {
                sum[idx] += Double(vec[idx]) * w
            }
        }
        let normSq = sum.reduce(0.0) { $0 + $1 * $1 }
        let invNorm = 1.0 / max(normSq, 1e-24).squareRoot()
        return sum.map { Float($0 * invNorm) }
    }

    private static func dotProduct(_ lhs: [Float], _ rhs: [Float]) -> Double {
        var acc = 0.0
        for idx in 0 ..< min(lhs.count, rhs.count) {
            acc += Double(lhs[idx]) * Double(rhs[idx])
        }
        return acc
    }
}

enum BWSEOverlayStackResolver {
    static func resolve(
        entries: [(compiled: CompiledFactRule, keyBits: ArraySlice<UInt16>)]
    ) -> (rules: [CompiledFactRule], keysFP16Bits: [UInt16]) {
        let ordered = entries.enumerated().sorted { lhs, rhs in
            if lhs.element.compiled.precedence != rhs.element.compiled.precedence {
                return lhs.element.compiled.precedence > rhs.element.compiled.precedence
            }
            return lhs.offset > rhs.offset
        }.map(\.element)

        var replacedIDs = Set<UUID>()
        var kept: [(compiled: CompiledFactRule, keyBits: ArraySlice<UInt16>)] = []
        for entry in ordered {
            if let old = entry.compiled.rule.replacesRuleID {
                replacedIDs.insert(old)
            }
            let ruleID = entry.compiled.rule.id
            guard !entry.compiled.rule.tombstone, !replacedIDs.contains(ruleID) else {
                replacedIDs.insert(ruleID)
                continue
            }
            replacedIDs.insert(ruleID)
            kept.append(entry)
        }

        let resolvedEntries = kept.reversed()
        var rules: [CompiledFactRule] = []
        var keys: [UInt16] = []
        rules.reserveCapacity(kept.count)
        for entry in resolvedEntries {
            rules.append(entry.compiled)
            keys.append(contentsOf: entry.keyBits)
        }
        return (rules, keys)
    }
}

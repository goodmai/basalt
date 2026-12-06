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
        let unitKey = try averageNormalizedKey(
            prompts: rule.calibrationPrompts,
            runner: runner,
            tokenizer: tokenizer,
            transform: transform)
        let unitHards = try projectPrompts(
            rule.hardNegativePrompts,
            runner: runner,
            tokenizer: tokenizer,
            transform: transform)
        let est = try WhiteningCalibrator.estimateThreshold(
            artifact: calibration,
            projectedUnitKey: unitKey,
            projectedUnitHardNegatives: unitHards,
            config: thresholdConfig)
        let threshold = min(est.threshold, Float(0.992))
        let keyBits = unitKey.map { Float16($0).bitPattern }
        return (keyBits, threshold, targetTokens)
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

    private func averageNormalizedKey(
        prompts: [String],
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer,
        transform: WhiteningTransform
    ) throws -> [Float] {
        let projected = try projectPrompts(prompts, runner: runner, tokenizer: tokenizer, transform: transform)
        guard let first = projected.first else {
            throw BasaltError.invalidRequestStructure(details: "DKE rule calibration prompts produced zero vectors")
        }
        if projected.count == 1 { return first }
        var sum = [Double](repeating: 0, count: calibration.projectedDim)
        for vector in projected {
            for idx in 0 ..< calibration.projectedDim { sum[idx] += Double(vector[idx]) }
        }
        var normSq = 0.0
        for value in sum { normSq += value * value }
        let invNorm = 1.0 / max(normSq, 1e-24).squareRoot()
        return sum.map { Float($0 * invNorm) }
    }

    private func projectPrompts(
        _ prompts: [String],
        runner: any PartialForwardCapable,
        tokenizer: any MLXLMCommon.Tokenizer,
        transform: WhiteningTransform
    ) throws -> [[Float]] {
        var result: [[Float]] = []
        result.reserveCapacity(prompts.count)
        for prompt in prompts {
            let ids = tokenizer.encode(text: prompt, addSpecialTokens: false)
            guard !ids.isEmpty else {
                throw BasaltError.invalidRequestStructure(details: "DKE prompt '\(prompt.prefix(40))' tokenized to empty sequence")
            }
            let raw = try PartialForwardRunner.captureLastTokenResidual(runner: runner, tokens: ids, layer: calibration.layer)
            guard raw.count == calibration.hiddenDim else {
                throw BasaltError.invalidRequestStructure(
                    details: "DKE residual hiddenDim \(raw.count) mismatches calibration hiddenDim \(calibration.hiddenDim)")
            }
            result.append(transform.projectAndNormalize(raw))
        }
        return result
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

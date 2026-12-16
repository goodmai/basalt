import Foundation

public struct HyMT3CardBaseline: Sendable, Codable, Equatable {
    public let modelID: String
    public let zhEnChrFPP: Double
    public let overall6DirChrFPP: Double?
    public let source: String

    public init(modelID: String, zhEnChrFPP: Double, overall6DirChrFPP: Double?, source: String) {
        self.modelID = modelID
        self.zhEnChrFPP = zhEnChrFPP
        self.overall6DirChrFPP = overall6DirChrFPP
        self.source = source
    }
}

public struct HyMT3TierFitRow: Sendable, Codable, Equatable {
    public let tier: ComposeMemoryTier
    public let assessment: HyMT3FitAssessment
    public let composeProfileID: String?
    public let composeProfileMatched: Bool
    public let composePeakGB: Double?
}

public struct HyMT3VariantSpec: Sendable, Codable, Equatable, Identifiable {
    public let variant: HyMT3Variant
    public let lineFamily: String
    public let quantizationLabel: String
    public let bitWidth: Int
    public let modelID: String
    public let modelType: String
    public let isMoE: Bool
    public let activeParametersB: Double
    public let totalParametersB: Double
    public let composeProfileIDs: [String]
    public let cardBaseline: HyMT3CardBaseline?

    public var id: String { variant.rawValue }

    public static let defaultTiers: [ComposeMemoryTier] = [.gb16, .gb24, .gb36, .gb64]

    public static let all: [HyMT3VariantSpec] = [
        HyMT3VariantSpec(
            variant: .dense1_8B,
            lineFamily: "1.8B",
            quantizationLabel: "8-bit",
            bitWidth: 8,
            modelID: HyMT3Variant.dense1_8B.modelID,
            modelType: HyMT3Variant.dense1_8B.modelType,
            isMoE: false,
            activeParametersB: 1.8,
            totalParametersB: 1.8,
            composeProfileIDs: ["16gb-translate-hymt3-1.8b"],
            cardBaseline: nil
        ),
        HyMT3VariantSpec(
            variant: .dense7B,
            lineFamily: "7B",
            quantizationLabel: "4-bit",
            bitWidth: 4,
            modelID: HyMT3Variant.dense7B.modelID,
            modelType: HyMT3Variant.dense7B.modelType,
            isMoE: false,
            activeParametersB: 7.0,
            totalParametersB: 7.0,
            composeProfileIDs: ["24gb-translate-hymt3-7b"],
            cardBaseline: nil
        ),
        HyMT3VariantSpec(
            variant: .moe30B4Bit,
            lineFamily: "30B-A3B",
            quantizationLabel: "4-bit",
            bitWidth: 4,
            modelID: HyMT3Variant.moe30B4Bit.modelID,
            modelType: HyMT3Variant.moe30B4Bit.modelType,
            isMoE: true,
            activeParametersB: 3.0,
            totalParametersB: 30.0,
            composeProfileIDs: ["24gb-translate-hymt3-30b", "36gb-translate-hymt3-30b"],
            cardBaseline: HyMT3CardBaseline(
                modelID: ComposeProfileCatalog.hyMT330BPack,
                zhEnChrFPP: 52.27,
                overall6DirChrFPP: 43.77,
                source: "model-card"
            )
        ),
        HyMT3VariantSpec(
            variant: .moe30B8Bit,
            lineFamily: "30B-A3B",
            quantizationLabel: "8-bit",
            bitWidth: 8,
            modelID: HyMT3Variant.moe30B8Bit.modelID,
            modelType: HyMT3Variant.moe30B8Bit.modelType,
            isMoE: true,
            activeParametersB: 3.0,
            totalParametersB: 30.0,
            composeProfileIDs: [],
            cardBaseline: HyMT3CardBaseline(
                modelID: HyMT3Variant.moe30B8Bit.modelID,
                zhEnChrFPP: 52.40,
                overall6DirChrFPP: 43.91,
                source: "model-card"
            )
        ),
    ]

    public static func spec(for variant: HyMT3Variant) -> HyMT3VariantSpec {
        all.first { $0.variant == variant } ?? all[0]
    }

    public static func spec(modelID: String) -> HyMT3VariantSpec? {
        let trimmed = modelID.trimmingCharacters(in: .whitespacesAndNewlines)
        return all.first { $0.modelID == trimmed || $0.variant.rawValue == trimmed }
    }

    public func verifyComposeProfiles() -> Bool {
        composeProfileIDs.allSatisfy { id in
            guard let profile = ComposeProfileCatalog.resolve(id: id) else { return false }
            return profile.primaryModel == modelID && profile.estimatedResidentGB <= profile.tier.workingSetGB
        }
    }

    public func assessTiers(_ tiers: [ComposeMemoryTier] = Self.defaultTiers) throws(BasaltError) -> [HyMT3TierFitRow] {
        var rows: [HyMT3TierFitRow] = []
        for tier in tiers {
            let assessment = try HyMT3FitAnalyzer.assess(variant, tier: tier)
            let matchedProfile = composeProfileIDs
                .compactMap { ComposeProfileCatalog.resolve(id: $0) }
                .first { $0.tier == tier }
            let matched = matchedProfile.map { profile in
                profile.primaryModel == modelID
                    && profile.estimatedResidentGB <= tier.workingSetGB
                    && assessment.fitsWorkingSet
                    && assessment.recommendedProfileID == profile.id
            } ?? true
            rows.append(HyMT3TierFitRow(
                tier: tier,
                assessment: assessment,
                composeProfileID: matchedProfile?.id,
                composeProfileMatched: matched,
                composePeakGB: matchedProfile?.estimatedResidentGB
            ))
        }
        return rows
    }
}

public struct HyMT3VariantFitSummary: Sendable, Codable, Equatable {
    public let spec: HyMT3VariantSpec
    public let tierRows: [HyMT3TierFitRow]
    public let allComposeProfilesValid: Bool
}

public struct HyMT3LineFitMatrix: Sendable, Codable, Equatable {
    public let tiers: [ComposeMemoryTier]
    public let rows: [HyMT3VariantFitSummary]
    public let allComposeProfilesConsistent: Bool

    public static func build(
        tiers: [ComposeMemoryTier] = HyMT3VariantSpec.defaultTiers
    ) throws(BasaltError) -> HyMT3LineFitMatrix {
        var summaries: [HyMT3VariantFitSummary] = []
        for spec in HyMT3VariantSpec.all {
            let tierRows = try spec.assessTiers(tiers)
            let valid = spec.verifyComposeProfiles() && tierRows.allSatisfy(\.composeProfileMatched)
            summaries.append(HyMT3VariantFitSummary(
                spec: spec,
                tierRows: tierRows,
                allComposeProfilesValid: valid
            ))
        }
        return HyMT3LineFitMatrix(
            tiers: tiers,
            rows: summaries,
            allComposeProfilesConsistent: summaries.allSatisfy(\.allComposeProfilesValid)
        )
    }

    public func row(for variant: HyMT3Variant, tier: ComposeMemoryTier) -> HyMT3TierFitRow? {
        rows.first { $0.spec.variant == variant }?.tierRows.first { $0.tier == tier }
    }

    public func markdownTable() -> String {
        var lines = [
            "### Hy-MT3 UMA Fit & Compose Matrix",
            "",
            "| Variant | Model | Type | Total GiB | Non-Expert GiB | Tier | Peak GiB | Mode | Compose Profile |",
            "|---|---|---|---:|---:|---|---:|---|---|",
        ]
        for summary in rows {
            for tierRow in summary.tierRows {
                let fit = tierRow.assessment
                let mode = fit.fitsResident ? "resident" : (fit.fitsWorkingSet ? "streamed" : "exceeds")
                let profile = tierRow.composeProfileID ?? "-"
                lines.append(String(
                    format: "| `%@` | `%@` | `%@` | %.3f | %.3f | `%@` | %.2f | %@ | `%@` |",
                    summary.spec.id,
                    summary.spec.modelID,
                    summary.spec.modelType,
                    fit.totalGiB,
                    fit.nonExpertGiB,
                    tierRow.tier.rawValue,
                    fit.streamedPeakGiB,
                    mode,
                    profile
                ))
            }
        }
        return lines.joined(separator: "\n")
    }

    public func jsonString(prettyPrinted: Bool = true) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = prettyPrinted
            ? [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            : [.sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(self)
        return String(decoding: data, as: UTF8.self)
    }
}

public struct HyMT3VariantBenchmarkSummary: Sendable, Codable, Equatable {
    public let variant: HyMT3Variant
    public let modelID: String
    public let lineFamily: String
    public let segmentCount: Int
    public let enRuChrFPP: Double?
    public let ruEnChrFPP: Double?
    public let zhEnChrFPP: Double?
    public let meanDirectionalChrFPP: Double
    public let corpusChrFPP: Double
    public let cardBaselineZhEn: Double?
    public let zhEnDeltaFromBaseline: Double?
    public let meetsZhEnBaseline: Bool?
    public let missingPairs: [String]
    public let composeProfileIDs: [String]
    public let composeProfilesConsistent: Bool
    public let meanLatencyMs: Double?
}

public struct HyMT3LineBenchmarkReport: Sendable, Codable, Equatable {
    public static let defaultRequiredPairs: [String] = ["en-ru", "ru-en", "zh-en"]

    public let requiredPairs: [String]
    public let variants: [HyMT3VariantBenchmarkSummary]
    public let coveredLineFamilies: [String]
    public let meanDirectionalChrFPP: Double
    public let allRequiredPairsCovered: Bool
    public let allBaselinesMet: Bool
    public let allComposeProfilesConsistent: Bool

    public static func aggregate(
        reports: [ChrFPPReport],
        requiredPairs: [String] = defaultRequiredPairs
    ) throws(BasaltError) -> HyMT3LineBenchmarkReport {
        guard !reports.isEmpty else {
            throw .invalidRequestStructure(details: "HyMT3LineBenchmarkReport requires at least one ChrFPPReport")
        }
        var seen: Set<HyMT3Variant> = []
        var summaries: [HyMT3VariantBenchmarkSummary] = []
        for report in reports {
            let checked = try report.validatedFinite()
            guard let spec = HyMT3VariantSpec.spec(modelID: checked.modelID) else {
                throw .invalidRequestStructure(details: "unknown Hy-MT3 modelID '\(checked.modelID)'")
            }
            guard seen.insert(spec.variant).inserted else {
                throw .invalidRequestStructure(details: "duplicate Hy-MT3 variant '\(spec.id)' in line report")
            }
            summaries.append(try summarize(report: checked, spec: spec, requiredPairs: requiredPairs))
        }
        let families = Set(summaries.map(\.lineFamily)).sorted()
        let overallMean = summaries.map(\.meanDirectionalChrFPP).reduce(0.0, +) / Double(summaries.count)
        guard overallMean.isFinite else {
            throw .invalidRequestStructure(details: "non-finite Hy-MT3 line mean chrF++")
        }
        let allPairs = summaries.allSatisfy { $0.missingPairs.isEmpty }
        let allBaselines = summaries.allSatisfy { $0.meetsZhEnBaseline ?? true }
        let allCompose = summaries.allSatisfy(\.composeProfilesConsistent)
        return HyMT3LineBenchmarkReport(
            requiredPairs: requiredPairs,
            variants: summaries,
            coveredLineFamilies: families,
            meanDirectionalChrFPP: overallMean,
            allRequiredPairsCovered: allPairs,
            allBaselinesMet: allBaselines,
            allComposeProfilesConsistent: allCompose
        )
    }

    public func summary(for variant: HyMT3Variant) -> HyMT3VariantBenchmarkSummary? {
        variants.first { $0.variant == variant }
    }

    public func markdownTable() -> String {
        var lines = [
            "### Hy-MT3 Line chrF++ Report",
            "",
            "| Variant | Family | en->ru | ru->en | zh->en | Card zh-en | Delta | Mean dir | Compose |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for item in variants {
            lines.append(String(
                format: "| `%@` | `%@` | %@ | %@ | %@ | %@ | %@ | %.2f | %@ |",
                item.variant.rawValue,
                item.lineFamily,
                formatOpt(item.enRuChrFPP),
                formatOpt(item.ruEnChrFPP),
                formatOpt(item.zhEnChrFPP),
                formatOpt(item.cardBaselineZhEn),
                formatDelta(item.zhEnDeltaFromBaseline),
                item.meanDirectionalChrFPP,
                item.composeProfilesConsistent ? "ok" : "mismatch"
            ))
        }
        return lines.joined(separator: "\n")
    }

    public func jsonString(prettyPrinted: Bool = true) throws -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = prettyPrinted
            ? [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            : [.sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(self)
        return String(decoding: data, as: UTF8.self)
    }

    private static func summarize(
        report: ChrFPPReport,
        spec: HyMT3VariantSpec,
        requiredPairs: [String]
    ) throws(BasaltError) -> HyMT3VariantBenchmarkSummary {
        var byPair: [String: ChrFPPDirectionSummary] = [:]
        byPair.reserveCapacity(report.directions.count)
        for dir in report.directions {
            let key = dir.langPair.lowercased()
            guard byPair[key] == nil else {
                throw .invalidRequestStructure(details: "duplicate Hy-MT3 direction report for '\(key)'")
            }
            byPair[key] = dir
        }
        let enRu = byPair["en-ru"]?.corpusScore
        let ruEn = byPair["ru-en"]?.corpusScore
        let zhEn = byPair["zh-en"]?.corpusScore
        let missing = requiredPairs.filter { byPair[$0.lowercased()] == nil }
        let baseline = spec.cardBaseline?.zhEnChrFPP
        let delta: Double? = if let zhEn, let baseline { zhEn - baseline } else { nil }
        let meets: Bool? = delta.map { $0 >= 0.0 }
        let latencies = report.segments.compactMap(\.latencyMs)
        let meanLatency = latencies.isEmpty ? nil : latencies.reduce(0.0, +) / Double(latencies.count)
        if let delta, !delta.isFinite {
            throw .invalidRequestStructure(details: "non-finite Hy-MT3 baseline delta")
        }
        return HyMT3VariantBenchmarkSummary(
            variant: spec.variant,
            modelID: spec.modelID,
            lineFamily: spec.lineFamily,
            segmentCount: report.segmentCount,
            enRuChrFPP: enRu,
            ruEnChrFPP: ruEn,
            zhEnChrFPP: zhEn,
            meanDirectionalChrFPP: report.meanDirectionalScore,
            corpusChrFPP: report.corpusScore,
            cardBaselineZhEn: baseline,
            zhEnDeltaFromBaseline: delta,
            meetsZhEnBaseline: meets,
            missingPairs: missing,
            composeProfileIDs: spec.composeProfileIDs,
            composeProfilesConsistent: spec.verifyComposeProfiles(),
            meanLatencyMs: meanLatency
        )
    }

    private func formatOpt(_ value: Double?) -> String {
        value.map { String(format: "%.2f", $0) } ?? "-"
    }

    private func formatDelta(_ value: Double?) -> String {
        value.map { String(format: "%+.2f", $0) } ?? "-"
    }
}

public enum HYV3AuditSeverity: String, Sendable, Codable, Equatable {
    case critical
    case nit
    case verification
}

public enum HYV3AuditStatus: String, Sendable, Codable, Equatable {
    case resolved
    case open
}

public struct HYV3AuditItem: Sendable, Codable, Equatable, Identifiable {
    public let id: String
    public let title: String
    public let severity: HYV3AuditSeverity
    public let status: HYV3AuditStatus
    public let lineHint: Int
    public let detail: String
}

public struct HYV3AuditReport: Sendable, Codable, Equatable {
    public let items: [HYV3AuditItem]

    public var resolvedCount: Int { items.filter { $0.status == .resolved }.count }
    public var openCount: Int { items.filter { $0.status == .open }.count }
    public var openItems: [HYV3AuditItem] { items.filter { $0.status == .open } }
    public var resolvedIDs: [String] { items.filter { $0.status == .resolved }.map(\.id) }
    public var openIDs: [String] { openItems.map(\.id) }
    public var hasCriticalOpen: Bool { openItems.contains { $0.severity == .critical } }

    public func item(id: String) -> HYV3AuditItem? {
        items.first { $0.id == id }
    }
}

public enum HYV3AuditCatalog {
    public static let checkoutRelativePath = ".build/checkouts/mlx-swift-lm/Libraries/MLXLLM/Models/HYV3.swift"

    public static let baselineItems: [HYV3AuditItem] = [
        HYV3AuditItem(
            id: "optional-shared-mlp",
            title: "Optional shared_mlp when num_shared_experts == 0",
            severity: .critical,
            status: .resolved,
            lineHint: 93,
            detail: "HYV3MoE declares optional sharedMLP and only builds or adds it when numSharedExperts > 0."
        ),
        HYV3AuditItem(
            id: "sanitize-no-force-unwrap",
            title: "Safe expert tensor stacking without force-unwraps in sanitize",
            severity: .critical,
            status: .resolved,
            lineHint: 262,
            detail: "HYV3Model.sanitize uses compactMap and checks parts.count == keys.count before stacking."
        ),
        HYV3AuditItem(
            id: "forward-probe-hooks",
            title: "ForwardProbe hooks for attention, router, and residual",
            severity: .verification,
            status: .resolved,
            lineHint: 122,
            detail: "HYV3Attention, HYV3MoE, and HYV3ModelInner propagate currentForwardProbe."
        ),
        HYV3AuditItem(
            id: "sanitize-dense-layer-range-guard",
            title: "Clamp firstKDenseReplace against hiddenLayers in sanitize",
            severity: .nit,
            status: .open,
            lineHint: 252,
            detail: "for l in configuration.firstKDenseReplace ..< layerCount traps if firstKDenseReplace > hiddenLayers."
        ),
        HYV3AuditItem(
            id: "config-decode-invariants",
            title: "Validate HYV3Configuration invariants at decode time",
            severity: .nit,
            status: .open,
            lineHint: 318,
            detail: "HYV3Configuration.init(from:) does not reject numExpertsPerToken <= 0 or invalid GQA head ratios."
        ),
        HYV3AuditItem(
            id: "tied-lm-head-fp32-consistency",
            title: "Honor enableLMHeadFP32 for tied embedding head",
            severity: .nit,
            status: .open,
            lineHint: 227,
            detail: "callAsFunction returns embedTokens.asLinear(out) before checking configuration.enableLMHeadFP32."
        ),
    ]

    public static func evaluate(source: String) -> HYV3AuditReport {
        let statuses = auditStatuses(for: source)
        let items = baselineItems.map { item in
            HYV3AuditItem(
                id: item.id,
                title: item.title,
                severity: item.severity,
                status: statuses[item.id] ?? item.status,
                lineHint: item.lineHint,
                detail: item.detail
            )
        }
        return HYV3AuditReport(items: items)
    }

    private static func auditStatuses(for source: String) -> [String: HYV3AuditStatus] {
        let sanitizeBlock = extractSanitizeBlock(from: source)
        let checks: [(String, Bool)] = [
            ("optional-shared-mlp", hasOptionalSharedMLP(in: source)),
            ("sanitize-no-force-unwrap", hasSafeSanitize(in: sanitizeBlock)),
            ("forward-probe-hooks", hasForwardProbes(in: source)),
            ("sanitize-dense-layer-range-guard", hasSanitizeRangeGuard(in: source, sanitizeBlock: sanitizeBlock)),
            ("config-decode-invariants", hasConfigValidation(in: source)),
            ("tied-lm-head-fp32-consistency", !source.contains("guard let lmHead else { return model.embedTokens.asLinear(out) }")),
        ]
        return Dictionary(uniqueKeysWithValues: checks.map { ($0.0, $0.1 ? .resolved : .open) })
    }

    private static func hasOptionalSharedMLP(in source: String) -> Bool {
        source.contains("var sharedMLP: HYV3MLP?")
            && source.contains("if args.numSharedExperts > 0")
            && source.contains("guard let sharedMLP else")
    }

    private static func hasSafeSanitize(in sanitizeBlock: String) -> Bool {
        sanitizeBlock.contains("compactMap")
            && sanitizeBlock.contains("guard parts.count == keys.count")
            && !sanitizeBlock.contains("sanitized[$0]!")
            && !sanitizeBlock.contains("sanitized[key]!")
    }

    private static func hasForwardProbes(in source: String) -> Bool {
        source.contains("currentForwardProbe")
            && source.contains("maskedRouterLogits")
            && source.contains("routerTopK")
    }

    private static func hasSanitizeRangeGuard(in source: String, sanitizeBlock: String) -> Bool {
        sanitizeBlock.contains("min(configuration.firstKDenseReplace, layerCount)")
            || source.contains("guard firstKDenseReplace <= hiddenLayers")
    }

    private static func hasConfigValidation(in source: String) -> Bool {
        source.contains("numExpertsPerToken >= 1") || source.contains("numExpertsPerToken > 0")
    }

    public static func evaluateCheckout(at url: URL) throws(BasaltError) -> HYV3AuditReport {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: "unable to read HYV3.swift: \(error.localizedDescription)")
        }
        guard let source = String(data: data, encoding: .utf8) else {
            throw .modelConfigurationInvalid(path: url.path, reason: "HYV3.swift is not valid UTF-8")
        }
        return evaluate(source: source)
    }

    private static func extractSanitizeBlock(from source: String) -> String {
        guard let start = source.range(of: "func sanitize(weights:")?.lowerBound else {
            return ""
        }
        let tail = source[start...]
        if let end = tail.range(of: "public struct HYV3Configuration")?.lowerBound {
            return String(tail[..<end])
        }
        return String(tail)
    }
}

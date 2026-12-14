import Foundation

public enum AppleSiliconUMATier: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case uma16GB = "16gb"
    case uma24GB = "24gb"
    case uma32GB = "32gb"
    case uma64GB = "64gb"
    case uma128PlusGB = "128plus_gb"

    public var displayName: String {
        switch self {
        case .uma16GB: "16 GB UMA"
        case .uma24GB: "24 GB UMA"
        case .uma32GB: "32 GB UMA"
        case .uma64GB: "64 GB UMA"
        case .uma128PlusGB: "128+ GB UMA"
        }
    }

    public var totalUMAGiB: Double {
        switch self {
        case .uma16GB: 16.0
        case .uma24GB: 24.0
        case .uma32GB: 32.0
        case .uma64GB: 64.0
        case .uma128PlusGB: 128.0
        }
    }

    public var systemAndMetalReserveGiB: Double {
        switch self {
        case .uma16GB: 4.5
        case .uma24GB: 5.5
        case .uma32GB: 6.0
        case .uma64GB: 8.0
        case .uma128PlusGB: 12.0
        }
    }

    public var kvAndScratchBudgetGiB: Double {
        switch self {
        case .uma16GB: 2.0
        case .uma24GB: 2.5
        case .uma32GB: 3.5
        case .uma64GB: 6.0
        case .uma128PlusGB: 12.0
        }
    }

    public var zeroSwapHeadroom: ZeroSwapMemoryHeadroom {
        ZeroSwapMemoryHeadroom(
            tier: self,
            totalUMAGiB: totalUMAGiB,
            systemAndMetalReserveGiB: systemAndMetalReserveGiB,
            kvAndScratchBudgetGiB: kvAndScratchBudgetGiB
        )
    }
}

public struct ZeroSwapMemoryHeadroom: Sendable, Codable, Equatable {
    public let tier: AppleSiliconUMATier
    public let totalUMAGiB: Double
    public let systemAndMetalReserveGiB: Double
    public let kvAndScratchBudgetGiB: Double
    public let safePeakRSSCeilingGiB: Double
    public let safeResidentWeightCeilingGiB: Double

    public init(
        tier: AppleSiliconUMATier,
        totalUMAGiB: Double,
        systemAndMetalReserveGiB: Double,
        kvAndScratchBudgetGiB: Double
    ) {
        self.tier = tier
        self.totalUMAGiB = totalUMAGiB
        self.systemAndMetalReserveGiB = systemAndMetalReserveGiB
        self.kvAndScratchBudgetGiB = kvAndScratchBudgetGiB
        let peakCeiling = max(0.0, totalUMAGiB - systemAndMetalReserveGiB)
        self.safePeakRSSCeilingGiB = peakCeiling
        self.safeResidentWeightCeilingGiB = max(0.0, peakCeiling - kvAndScratchBudgetGiB)
    }

    public func fitsWithoutSwap(estimatedWeightGiB: Double, kvOverheadGiB: Double = 0.0) -> Bool {
        guard estimatedWeightGiB.isFinite, kvOverheadGiB.isFinite,
              estimatedWeightGiB > 0, kvOverheadGiB >= 0 else {
            return false
        }
        return estimatedWeightGiB <= safeResidentWeightCeilingGiB
            && (estimatedWeightGiB + kvOverheadGiB) <= safePeakRSSCeilingGiB
    }
}

public enum QuantModelClass: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case denseSmall = "dense_small"
    case denseMid = "dense_mid"
    case sparseMoE = "sparse_moe"
    case vlm = "vlm"

    public var displayName: String {
        switch self {
        case .denseSmall: "Dense Small (<= 9B)"
        case .denseMid: "Dense Mid (12B-35B)"
        case .sparseMoE: "Sparse MoE + PLE"
        case .vlm: "Vision-Multimodal (VLM)"
        }
    }

    public var defaultParamsBillions: Double {
        switch self {
        case .denseSmall: 8.0
        case .denseMid: 27.0
        case .sparseMoE: 35.0
        case .vlm: 8.0
        }
    }

    public var paretoArchetype: ParetoModelArchetype {
        switch self {
        case .denseSmall, .denseMid: .dense
        case .sparseMoE: .sparseMoEPLE
        case .vlm: .visionMultimodal
        }
    }
}

public struct QuantizationParetoRecommendation: Sendable, Codable, Equatable {
    public let tier: AppleSiliconUMATier
    public let modelClass: QuantModelClass
    public let weightParamsBillions: Double
    public let prefersSpeed: Bool
    public let recommendedMethod: QuantizationParetoMethod
    public let fallbackMethod: QuantizationParetoMethod
    public let targetSpec: String
    public let targetEffectiveBPW: Double
    public let estimatedWeightGiB: Double
    public let headroom: ZeroSwapMemoryHeadroom
    public let fitsResidentWithoutSwap: Bool
    public let requiresExpertStreaming: Bool
    public let rationale: String
    public let empiricalAnchor: String

    enum CodingKeys: String, CodingKey {
        case tier, headroom, rationale
        case modelClass = "model_class"
        case weightParamsBillions = "weight_params_billions"
        case prefersSpeed = "prefers_speed"
        case recommendedMethod = "recommended_method"
        case fallbackMethod = "fallback_method"
        case targetSpec = "target_spec"
        case targetEffectiveBPW = "target_effective_bpw"
        case estimatedWeightGiB = "estimated_weight_gib"
        case fitsResidentWithoutSwap = "fits_resident_without_swap"
        case requiresExpertStreaming = "requires_expert_streaming"
        case empiricalAnchor = "empirical_anchor"
    }
}

private struct QuantCandidateProfile {
    let method: QuantizationParetoMethod
    let fallback: QuantizationParetoMethod
    let spec: String
    let bpw: Double
    let rationale: String
}

public enum QuantizationParetoDecisionMatrix: Sendable {
    public static func estimatedWeightGiB(weightParamsBillions: Double, effectiveBPW: Double) -> Double {
        guard weightParamsBillions.isFinite, effectiveBPW.isFinite,
              weightParamsBillions > 0, effectiveBPW > 0 else {
            return 0.0
        }
        return (weightParamsBillions * 1_000_000_000.0 * effectiveBPW) / (8.0 * 1_073_741_824.0)
    }

    public static func recommend(
        tier: AppleSiliconUMATier,
        modelClass: QuantModelClass,
        prefersSpeed: Bool = false
    ) -> QuantizationParetoRecommendation {
        recommend(
            tier: tier,
            modelClass: modelClass,
            weightParamsBillions: modelClass.defaultParamsBillions,
            prefersSpeed: prefersSpeed
        )
    }

    public static func recommend(
        tier: AppleSiliconUMATier,
        modelClass: QuantModelClass,
        weightParamsBillions: Double,
        prefersSpeed: Bool = false
    ) -> QuantizationParetoRecommendation {
        let params = (weightParamsBillions.isFinite && weightParamsBillions > 0)
            ? weightParamsBillions
            : modelClass.defaultParamsBillions
        let headroom = tier.zeroSwapHeadroom
        let candidates = candidateLadder(tier: tier, modelClass: modelClass, prefersSpeed: prefersSpeed)
        let chosen = candidates.first {
            headroom.fitsWithoutSwap(estimatedWeightGiB: estimatedWeightGiB(weightParamsBillions: params, effectiveBPW: $0.bpw))
        } ?? candidates[candidates.count - 1]
        let weightGiB = estimatedWeightGiB(weightParamsBillions: params, effectiveBPW: chosen.bpw)
        let fits = headroom.fitsWithoutSwap(estimatedWeightGiB: weightGiB)
        let streamNeeded = !fits && modelClass == .sparseMoE
        return QuantizationParetoRecommendation(
            tier: tier,
            modelClass: modelClass,
            weightParamsBillions: params,
            prefersSpeed: prefersSpeed,
            recommendedMethod: chosen.method,
            fallbackMethod: chosen.fallback,
            targetSpec: chosen.spec,
            targetEffectiveBPW: chosen.bpw,
            estimatedWeightGiB: weightGiB,
            headroom: headroom,
            fitsResidentWithoutSwap: fits,
            requiresExpertStreaming: streamNeeded,
            rationale: chosen.rationale,
            empiricalAnchor: empiricalAnchorText(tier: tier, modelClass: modelClass)
        )
    }

    public static func fullMatrix(prefersSpeed: Bool = false) -> [QuantizationParetoRecommendation] {
        AppleSiliconUMATier.allCases.flatMap { tier in
            QuantModelClass.allCases.map { modelClass in
                recommend(tier: tier, modelClass: modelClass, prefersSpeed: prefersSpeed)
            }
        }
    }
}

extension QuantizationParetoDecisionMatrix {
    private static func candidateLadder(
        tier: AppleSiliconUMATier,
        modelClass: QuantModelClass,
        prefersSpeed: Bool
    ) -> [QuantCandidateProfile] {
        switch modelClass {
        case .denseSmall: denseSmallLadder(tier: tier, prefersSpeed: prefersSpeed)
        case .denseMid: denseMidLadder(tier: tier, prefersSpeed: prefersSpeed)
        case .sparseMoE: sparseMoELadder(tier: tier, prefersSpeed: prefersSpeed)
        case .vlm: vlmLadder(tier: tier, prefersSpeed: prefersSpeed)
        }
    }

    private static func denseSmallLadder(tier: AppleSiliconUMATier, prefersSpeed: Bool) -> [QuantCandidateProfile] {
        let bf16 = QuantCandidateProfile(
            method: .bf16, fallback: .mxfp4, spec: "dense:bf16", bpw: 16.0,
            rationale: "Unquantized BF16 fits comfortably inside UMA ceiling for zero-loss reference fidelity."
        )
        let eightBit = QuantCandidateProfile(
            method: .affineRTN, fallback: .macaqHadamard, spec: "affine:8:64", bpw: 8.5,
            rationale: "8-bit affine preserves near-BF16 logits when 16-bit exceeds tight KV budget."
        )
        let macaq4 = QuantCandidateProfile(
            method: .macaqHadamard, fallback: .mxfp4, spec: "macaq:affine:4:64", bpw: 4.52,
            rationale: "MACaQ-Hadamard 4-bit cuts RAM vs 8-bit while holding valKL near 0.0044 on 9B dense."
        )
        let mxfp4 = QuantCandidateProfile(
            method: .mxfp4, fallback: .affineRTN, spec: "mxfp4", bpw: 4.25,
            rationale: "MXFP4 or stock affine 4-bit maximizes decode tok/s for memory-bandwidth-bound <= 9B dense."
        )
        let macaq3 = QuantCandidateProfile(
            method: .pvTuning, fallback: .macaqHadamard, spec: "macaq:affine:3:64", bpw: 3.52,
            rationale: "3-bit PV-MACaQ fallback when larger small-class checkpoint exceeds 16 GB ceiling."
        )
        if prefersSpeed {
            return [mxfp4, macaq4, macaq3]
        }
        return (tier == .uma64GB || tier == .uma128PlusGB)
            ? [bf16, eightBit, macaq4, mxfp4, macaq3]
            : [macaq4, mxfp4, macaq3]
    }

    private static func denseMidLadder(tier: AppleSiliconUMATier, prefersSpeed: Bool) -> [QuantCandidateProfile] {
        let bf16 = QuantCandidateProfile(
            method: .bf16, fallback: .affineRTN, spec: "dense:bf16", bpw: 16.0,
            rationale: "128+ GB UMA holds 27B-35B dense weights in BF16 alongside long-context KV cache."
        )
        let eightBit = QuantCandidateProfile(
            method: .affineRTN, fallback: .macaqHadamard, spec: "affine:8:64", bpw: 8.5,
            rationale: "8-bit affine fits 27B-35B dense cleanly inside 64 GB zero-swap ceiling."
        )
        let pv4 = QuantCandidateProfile(
            method: .pvTuning, fallback: .macaqHadamard, spec: "macaq:affine:4:64", bpw: 4.52,
            rationale: "PV-MACaQ 4-bit achieves KL 0.0145 and 96.68% top-1 on 27B while staying resident in 24-32 GB."
        )
        let mxfp4 = QuantCandidateProfile(
            method: .mxfp4, fallback: .macaqHadamard, spec: "mxfp4", bpw: 4.25,
            rationale: "4.25 bpw microscaling trades minimal overhead for higher Metal decode bandwidth."
        )
        let pv32 = QuantCandidateProfile(
            method: .pvTuning, fallback: .macaqHadamard, spec: "macaq:affine:3:64", bpw: 3.2,
            rationale: "Mixed 3.2 bpw PV-MACaQ keeps 31B-class models under 24 GB zero-swap ceiling where 4-bit OOMs."
        )
        let low3 = QuantCandidateProfile(
            method: .pvTuning, fallback: .macaqVQ, spec: "macaq:affine:2:64", bpw: 2.52,
            rationale: "Sub-3-bit PV-refined fallback when 16 GB UMA cannot host 3.2 bpw mid-dense weights."
        )
        if prefersSpeed {
            return (tier == .uma64GB || tier == .uma128PlusGB)
                ? [mxfp4, pv4, pv32, low3]
                : [mxfp4, pv32, low3]
        }
        return [bf16, eightBit, pv4, mxfp4, pv32, low3]
    }

    private static func sparseMoELadder(tier: AppleSiliconUMATier, prefersSpeed: Bool) -> [QuantCandidateProfile] {
        let bf16 = QuantCandidateProfile(
            method: .bf16, fallback: .affineRTN, spec: "dense:bf16", bpw: 16.0,
            rationale: "128+ GB UMA supports resident BF16 on 35B-class sparse MoE checkpoints."
        )
        let eightBit = QuantCandidateProfile(
            method: .affineRTN, fallback: .mxfp4, spec: "affine:8:64", bpw: 8.5,
            rationale: "64 GB UMA hosts 35B-40B sparse MoE in 8-bit without SSD expert streaming."
        )
        let mxfp4 = QuantCandidateProfile(
            method: .mxfp4, fallback: .macaqHadamard, spec: "mxfp4", bpw: 4.25,
            rationale: "4.25 bpw resident MoE avoids streaming cache misses when weight footprint fits UMA."
        )
        let macaq3 = QuantCandidateProfile(
            method: .macaqHadamard, fallback: .hybridMoE, spec: "macaq:affine:3:64", bpw: 3.52,
            rationale: "Single-pass switch WHT 3-bit MoE reaches 64.0-74.7 tok/s resident on 24 GB UMA."
        )
        let hybrid = QuantCandidateProfile(
            method: .hybridMoE, fallback: .pvTuning, spec: "macaq:moe:3.20", bpw: 3.20,
            rationale: "Mixed 3/4/6-bit MACaQ + streamed experts enforces zero-swap under 16-24 GB UMA."
        )
        if prefersSpeed {
            return [mxfp4, macaq3, hybrid]
        }
        return (tier == .uma64GB || tier == .uma128PlusGB)
            ? [bf16, eightBit, mxfp4, macaq3, hybrid]
            : [mxfp4, macaq3, hybrid]
    }

    private static func vlmLadder(tier: AppleSiliconUMATier, prefersSpeed: Bool) -> [QuantCandidateProfile] {
        let bf16 = QuantCandidateProfile(
            method: .bf16, fallback: .affineRTN, spec: "dense:bf16", bpw: 16.0,
            rationale: "64-128+ GB UMA preserves full-precision vision projector and ViT attention weights."
        )
        let pv4 = QuantCandidateProfile(
            method: .pvTuning, fallback: .macaqHadamard, spec: "macaq:affine:4:64", bpw: 4.52,
            rationale: "4-bit PV-MACaQ protects sensitive vision towers while achieving 95.3-305.9 tok/s on 2B-8B VLMs."
        )
        let mxfp4 = QuantCandidateProfile(
            method: .mxfp4, fallback: .macaqHadamard, spec: "mxfp4", bpw: 4.25,
            rationale: "4.25 bpw microscaling maximizes VLM decode speed inside 16-32 GB UMA."
        )
        let pv32 = QuantCandidateProfile(
            method: .pvTuning, fallback: .macaqHadamard, spec: "macaq:affine:3:64", bpw: 3.52,
            rationale: "3.52 bpw backbone compression with protected vision layers for tight UMA tiers."
        )
        if prefersSpeed {
            return [mxfp4, pv4, pv32]
        }
        return (tier == .uma64GB || tier == .uma128PlusGB)
            ? [bf16, pv4, mxfp4, pv32]
            : [pv4, mxfp4, pv32]
    }

    private static func empiricalAnchorText(tier: AppleSiliconUMATier, modelClass: QuantModelClass) -> String {
        guard tier == .uma24GB else {
            return "Pending controlled hardware sweep on \(tier.displayName)"
        }
        switch modelClass {
        case .denseSmall:
            return "M4 Pro 24 GB: Raon-1-nano affine4 58.55 tok/s; Qwen3.5-9B PV-MACaQ-4bit 6.68 GB, valKL 0.0044, 35.6-41.6 tok/s"
        case .denseMid:
            return "M4 Pro 24 GB: Qwen3.8-27B PV-MACaQ-4bit KL 0.0145, 96.68% top-1, 15.3 GB; gemma-4-31B 3.2bpw 15.1 GB"
        case .sparseMoE:
            return "M4 Pro 24 GB: Qwen4-35B-A3B MACaQ-3bit 16.15 GB 34.27 tok/s; Ornith-35B-A3B 14.64 GB 64.0-74.7 tok/s; Raon-1-mini nvfp4 swapped"
        case .vlm:
            return "M4 Pro 24 GB: granite-docling-v2-2b PV-MACaQ-4bit 1889 MB 95.29 tok/s; Unlimited-SVG 2426 MB 305.95 tok/s"
        }
    }
}

extension QuantizationParetoDecisionMatrix {
    public static func renderMarkdownMatrix(prefersSpeed: Bool = false) -> String {
        let rows = fullMatrix(prefersSpeed: prefersSpeed)
        let modeLabel = prefersSpeed ? "Throughput-Prioritized" : "Quality-First Zero-Swap"
        var lines = [
            "# Apple Silicon UMA Quantization Decision Matrix (\(modeLabel))",
            "",
            "| UMA Tier | Safe Weight Ceiling | Model Class | Method | Target Spec | BPW | Est. Weight GiB | Fits Resident | Empirical Anchor (`docs/models.md`) |",
            "|---|---:|---|---|---|---:|---:|:---:|---|",
        ]
        for row in rows {
            let ceiling = fmt(row.headroom.safeResidentWeightCeilingGiB, 1)
            let bpw = fmt(row.targetEffectiveBPW, 2)
            let estGiB = fmt(row.estimatedWeightGiB, 2)
            let resident = row.fitsResidentWithoutSwap ? "Yes" : (row.requiresExpertStreaming ? "Stream" : "No")
            lines.append(
                "| \(row.tier.displayName) | \(ceiling) GiB | \(row.modelClass.displayName) | `\(row.recommendedMethod.rawValue)` | `\(row.targetSpec)` | \(bpw) | \(estGiB) | \(resident) | \(row.empiricalAnchor) |"
            )
        }
        lines.append("")
        lines.append("Note: Method cells without direct M4 Pro 24 GB measurements (`sinq`, `macaq_procrustes`, `flatquant`, `macaq_lv`, `macaq_vq`, `nf4`, `mxfp4`, `nvfp4` side-by-side sweeps, and `16/32/64/128+ GB` UMA tiers) remain marked pending hardware sweep.")
        return lines.joined(separator: "\n")
    }

    public static func renderBlogChartJSON(
        samples: [QuantizationParetoSample],
        hardwareLabel: String = "Apple M4 Pro (24 GiB UMA)",
        objective: ParetoQualityObjective = .wikiTextPPLAndKL
    ) throws(BasaltError) -> String {
        try QuantizationParetoAnalyzer.renderSiteChartJSON(
            samples: samples,
            hardwareLabel: hardwareLabel,
            objective: objective
        )
    }

    public static func renderBlogHTML(
        samples: [QuantizationParetoSample],
        hardwareLabel: String = "Apple M4 Pro (24 GiB UMA)",
        title: String = "Apple Silicon Quantization Pareto Study (2026)",
        objective: ParetoQualityObjective = .wikiTextPPLAndKL,
        prefersSpeed: Bool = false
    ) throws(BasaltError) -> String {
        let chartJSON = try renderBlogChartJSON(samples: samples, hardwareLabel: hardwareLabel, objective: objective)
        let matrixRows = renderHTMLMatrixRows(prefersSpeed: prefersSpeed)
        let frontierRows = renderHTMLFrontierRows(samples: samples, objective: objective)
        let escapedTitle = htmlEscape(title)
        let escapedHW = htmlEscape(hardwareLabel)
        return [
            "<!DOCTYPE html>",
            "<html lang=\"en\">",
            "<head><meta charset=\"utf-8\"><title>\(escapedTitle)</title></head>",
            "<body>",
            "<article data-study-id=\"apple-silicon-quantization-pareto-2026\">",
            "<h1>\(escapedTitle)</h1>",
            "<p>Hardware baseline: \(escapedHW). Zero-Swap Watchdog enforced (vm_compressions == 0 &amp;&amp; vm_swapouts == 0).</p>",
            "<section id=\"uma-decision-matrix\"><h2>UMA Practitioner Decision Matrix</h2>",
            "<table><thead><tr><th>UMA Tier</th><th>Weight Ceiling</th><th>Model Class</th><th>Method</th><th>Target</th><th>BPW</th><th>Resident</th></tr></thead>",
            "<tbody>\(matrixRows)</tbody></table></section>",
            "<section id=\"pareto-frontier\"><h2>Zero-Swap Pareto Frontier</h2>",
            "<table><thead><tr><th>Archetype</th><th>Model</th><th>Method</th><th>BPW</th><th>WikiText PPL</th><th>KL</th><th>Decode tok/s</th></tr></thead>",
            "<tbody>\(frontierRows)</tbody></table></section>",
            "<script type=\"application/json\" id=\"pareto-chart-payload\">\(chartJSON)</script>",
            "</article></body></html>",
        ].joined(separator: "\n")
    }

    private static func renderHTMLMatrixRows(prefersSpeed: Bool) -> String {
        fullMatrix(prefersSpeed: prefersSpeed).map { row in
            let resident = row.fitsResidentWithoutSwap ? "Yes" : (row.requiresExpertStreaming ? "Stream" : "No")
            return "<tr><td>\(htmlEscape(row.tier.displayName))</td><td>\(fmt(row.headroom.safeResidentWeightCeilingGiB, 1)) GiB</td><td>\(htmlEscape(row.modelClass.displayName))</td><td><code>\(row.recommendedMethod.rawValue)</code></td><td><code>\(htmlEscape(row.targetSpec))</code></td><td>\(fmt(row.targetEffectiveBPW, 2))</td><td>\(resident)</td></tr>"
        }.joined(separator: "\n")
    }

    private static func renderHTMLFrontierRows(
        samples: [QuantizationParetoSample],
        objective: ParetoQualityObjective
    ) -> String {
        let admissible = QuantizationParetoAnalyzer.admissibleSamples(from: samples)
        return ParetoModelArchetype.allCases.flatMap { archetype in
            QuantizationParetoAnalyzer.paretoFrontier(samples: admissible, archetype: archetype, objective: objective).map { s in
                "<tr><td>\(htmlEscape(s.archetype.displayName))</td><td><code>\(htmlEscape(s.modelID))</code></td><td><code>\(s.method.rawValue)</code></td><td>\(fmt(s.effectiveBPW, 2))</td><td>\(fmt(s.wikiTextPPL, 4))</td><td>\(fmt(s.logitKLDivergence, 4))</td><td>\(fmt(s.decodeTokPerSec, 1))</td></tr>"
            }
        }.joined(separator: "\n")
    }

    private static func htmlEscape(_ text: String) -> String {
        text.replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;")
    }

    private static func fmt(_ value: Double, _ decimals: Int) -> String {
        String(format: "%.\(decimals)f", locale: Locale(identifier: "en_US_POSIX"), value)
    }
}

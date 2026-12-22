import Foundation

private struct NemotronModelSlot: Sendable {
    let source: String
    let keep: ComposeSpec.Keep
    let idleSeconds: Int?
    let drafterRepo: String?

    init(_ source: String, keep: ComposeSpec.Keep, idle: Int? = nil, drafter: String? = nil) {
        self.source = source
        self.keep = keep
        self.idleSeconds = idle
        self.drafterRepo = drafter
    }

    func yamlLines(role: String) -> [String] {
        var lines = [
            "  \(role):",
            "    source: \(source)",
            "    keep: \(keep.rawValue)",
        ]
        if let idleSeconds { lines.append("    idle_unload: \(idleSeconds)s") }
        if let drafterRepo {
            lines += [
                "    speculative:",
                "      mode: dflash",
                "      drafter: dflash2",
                "      block_size: 8",
                "      verify: spectr",
                "  dflash2:",
                "    source: \(drafterRepo)",
                "    keep: resident",
            ]
        }
        return lines
    }
}

private struct NemotronStackTierSpec: Sendable {
    let tier: ComposeMemoryTier
    let memoryMode: PipelineMemory
    let expertCacheGB: Double?
    let estimatedPeakGB: Double
    let badges: [String]
    let slots: [(role: String, slot: NemotronModelSlot)]

    func makeProfile() -> V22ComposeSpecialist {
        let id = "\(tier.rawValue)-nemotron-stack"
        let primary = slots.first(where: { $0.role == "cascade" })?.slot.source ?? ""
        return V22ComposeSpecialist(
            id: id,
            tier: tier,
            archetype: .codingAgent,
            primaryModel: primary,
            estimatedPeakGB: estimatedPeakGB,
            badges: badges,
            yaml: (headerLines(id: id) + modelLines() + Self.graphLines).joined(separator: "\n")
        )
    }

    private func headerLines(id: String) -> [String] {
        var lines = [
            "version: 3",
            "name: \(id)",
            "memory: \(memoryMode.rawValue)",
        ]
        if let cacheGB = expertCacheGB {
            lines += [
                "experimental:",
                "  expert_streaming: true",
                "  expert_cache_gb: \(String(format: "%.1f", cacheGB))",
            ]
        }
        lines += [
            "mcp:",
            "  enabled: true",
            "  rest: true",
        ]
        return lines
    }

    private func modelLines() -> [String] {
        var lines = ["models:"]
        for entry in slots {
            lines += entry.slot.yamlLines(role: entry.role)
        }
        return lines
    }

    private static let graphLines: [String] = [
        "graphs:",
        "  default:",
        "    steps:",
        "      - id: triage",
        "        type: decide",
        "        cascade: [decision]",
        "        abstain_below: 0.75",
        "        min_margin: 0.1",
        "        in:",
        "          state: \"{{$input.text}}\"",
        "        out: decision",
        "      - id: respond",
        "        type: model",
        "        needs: [triage]",
        "        model: cascade",
        "        in:",
        "          prompt: \"{{$input.text}}\"",
        "        out: text",
        "    output: respond",
    ]
}

private enum NemotronStackSpecs {
    private static let d3 = ComposeProfileCatalog.nemotronDecision3Bit
    private static let d4 = ComposeProfileCatalog.nemotronDecision4Bit
    private static let dBF = ComposeProfileCatalog.nemotronDecisionBF16
    private static let c3 = ComposeProfileCatalog.nemotronCascade3Bit
    private static let c4 = ComposeProfileCatalog.nemotronCascade4Bit
    private static let cBF = ComposeProfileCatalog.nemotronCascadeBF16
    private static let df4 = ComposeProfileCatalog.nemotronDFlash24Bit
    private static let df8 = ComposeProfileCatalog.nemotronDFlash28Bit
    private static let dfBF = ComposeProfileCatalog.nemotronDFlash2BF16

    static let all: [NemotronStackTierSpec] = [
        NemotronStackTierSpec(
            tier: .gb16, memoryMode: .auto, expertCacheGB: 4.5, estimatedPeakGB: 9.5,
            badges: ["Compose v3", "Decision-8B 3-bit", "Cascade-3 Stream"],
            slots: [
                ("decision", NemotronModelSlot(d3, keep: .resident)),
                ("cascade", NemotronModelSlot(c3, keep: .onDemand, idle: 120)),
            ]
        ),
        NemotronStackTierSpec(
            tier: .gb24, memoryMode: .auto, expertCacheGB: nil, estimatedPeakGB: 16.3,
            badges: ["Compose v3", "0 Swap", "Decision+Cascade+DFlash2"],
            slots: [
                ("decision", NemotronModelSlot(d3, keep: .resident)),
                ("cascade", NemotronModelSlot(c3, keep: .resident, drafter: df4)),
            ]
        ),
        NemotronStackTierSpec(
            tier: .gb36, memoryMode: .auto, expertCacheGB: nil, estimatedPeakGB: 21.4,
            badges: ["Compose v3", "Decision-8B 4-bit", "Cascade-3 4-bit"],
            slots: [
                ("decision", NemotronModelSlot(d4, keep: .resident)),
                ("cascade", NemotronModelSlot(c4, keep: .resident, drafter: df4)),
            ]
        ),
        NemotronStackTierSpec(
            tier: .gb48, memoryMode: .auto, expertCacheGB: nil, estimatedPeakGB: 21.7,
            badges: ["Compose v3", "Cascade-3 4-bit", "DFlash2 8-bit"],
            slots: [
                ("decision", NemotronModelSlot(d4, keep: .resident)),
                ("cascade", NemotronModelSlot(c4, keep: .resident, drafter: df8)),
            ]
        ),
        NemotronStackTierSpec(
            tier: .gb64, memoryMode: .auto, expertCacheGB: nil, estimatedPeakGB: 21.7,
            badges: ["Compose v3", "All-3 Resident", "DFlash2 8-bit"],
            slots: [
                ("decision", NemotronModelSlot(d4, keep: .resident)),
                ("cascade", NemotronModelSlot(c4, keep: .resident, drafter: df8)),
            ]
        ),
        NemotronStackTierSpec(
            tier: .gb96, memoryMode: .resident, expertCacheGB: nil, estimatedPeakGB: 33.5,
            badges: ["Compose v3", "Decision BF16", "DFlash2 8-bit"],
            slots: [
                ("decision", NemotronModelSlot(dBF, keep: .resident)),
                ("cascade", NemotronModelSlot(c4, keep: .resident, drafter: df8)),
            ]
        ),
        NemotronStackTierSpec(
            tier: .gb128, memoryMode: .auto, expertCacheGB: nil, estimatedPeakGB: 78.5,
            badges: ["Compose v3", "Decision BF16", "Cascade-3 BF16"],
            slots: [
                ("decision", NemotronModelSlot(dBF, keep: .resident)),
                ("cascade", NemotronModelSlot(cBF, keep: .resident, drafter: dfBF)),
            ]
        ),
        NemotronStackTierSpec(
            tier: .gb192, memoryMode: .resident, expertCacheGB: nil, estimatedPeakGB: 78.5,
            badges: ["Compose v3", "Cascade-3 BF16", "Full BF16 Resident"],
            slots: [
                ("decision", NemotronModelSlot(dBF, keep: .resident)),
                ("cascade", NemotronModelSlot(cBF, keep: .resident, drafter: dfBF)),
            ]
        ),
        NemotronStackTierSpec(
            tier: .gb256, memoryMode: .resident, expertCacheGB: nil, estimatedPeakGB: 78.5,
            badges: ["Compose v3", "Full BF16", "Full Stack Resident"],
            slots: [
                ("decision", NemotronModelSlot(dBF, keep: .resident)),
                ("cascade", NemotronModelSlot(cBF, keep: .resident, drafter: dfBF)),
            ]
        ),
    ]
}

extension ComposeProfileCatalog {
    public static let nemotronDecision3Bit = "goodmai/NVIDIA-Nemotron-3.5-Decision-8B-PV-MACaQ-3bit"
    public static let nemotronDecision4Bit = "goodmai/NVIDIA-Nemotron-3.5-Decision-8B-PV-MACaQ-4bit"
    public static let nemotronDecisionBF16 = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
    public static let nemotronCascade3Bit = "goodmai/Nemotron-Labs-Cascade-3-30B-A3B-PV-MACaQ-3bit"
    public static let nemotronCascade4Bit = "goodmai/Nemotron-Labs-Cascade-3-30B-A3B-PV-MACaQ-4bit"
    public static let nemotronCascadeBF16 = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
    public static let nemotronDFlash24Bit = "goodmai/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-PV-MACaQ-4bit"
    public static let nemotronDFlash28Bit = "goodmai/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-PV-MACaQ-8bit"
    public static let nemotronDFlash2BF16 = "leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2"

    public static let nemotronStackProfiles: [V22ComposeSpecialist] =
        NemotronStackSpecs.all.map { $0.makeProfile() }
}

import Foundation

private struct NemotronCheckpoint: Sendable {
    let source: String
    let bytes: Int

    func yamlLines(role: String) -> [String] {
        ["  \(role):", "    source: \(source)", "    keep: resident"]
    }
}

private struct NemotronStackTierSpec: Sendable {
    let tier: ComposeMemoryTier
    let memoryMode: PipelineMemory
    let decision: NemotronCheckpoint
    let responder: NemotronCheckpoint
    let drafter: NemotronCheckpoint?
    let badges: [String]

    private var role: String {
        responder.source == ComposeProfileCatalog.nemotronNano4Bit ? "nano" : "cascade"
    }

    private var estimatedPeakGB: Double {
        let bytes = decision.bytes + responder.bytes + (drafter?.bytes ?? 0)
        let overheadGB = 2.0
        return (Double(bytes) / 100_000_000).rounded(.up) / 10 + overheadGB
    }

    func makeProfile() -> V22ComposeSpecialist {
        let id = "\(tier.rawValue)-nemotron-stack"
        return V22ComposeSpecialist(
            id: id,
            tier: tier,
            archetype: .codingAgent,
            primaryModel: responder.source,
            estimatedPeakGB: estimatedPeakGB,
            badges: badges,
            yaml: (headerLines(id: id) + modelLines() + graphLines).joined(separator: "\n")
        )
    }

    private func headerLines(id: String) -> [String] {
        [
            "version: 3",
            "name: \(id)",
            "memory: \(memoryMode.rawValue)",
            "mcp:",
            "  enabled: true",
            "  rest: true",
        ]
    }

    private func modelLines() -> [String] {
        var lines = ["models:"] + decision.yamlLines(role: "decision") + responder.yamlLines(role: role)
        if let drafter {
            lines += [
                "    speculative:",
                "      mode: dflash",
                "      drafter: dflash2",
                "      block_size: 8",
                "      verify: spectr",
            ]
            lines += drafter.yamlLines(role: "dflash2")
        }
        return lines
    }

    private var graphLines: [String] {
        [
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
            "        model: \(role)",
        ] + (role == "nano" ? ["        enable_thinking: false"] : []) + [
            "        in:",
            "          prompt: \"{{$input.text}}\"",
            "        out: text",
            "    output: respond",
        ]
    }
}

private enum NemotronStackSpecs {
    private static let d3 = NemotronCheckpoint(source: ComposeProfileCatalog.nemotronDecision3Bit, bytes: 6_417_224_320)
    private static let d4 = NemotronCheckpoint(source: ComposeProfileCatalog.nemotronDecision4Bit, bytes: 7_262_377_320)
    private static let dBF = NemotronCheckpoint(source: ComposeProfileCatalog.nemotronDecisionBF16, bytes: 16_979_143_792)
    private static let nano = NemotronCheckpoint(source: ComposeProfileCatalog.nemotronNano4Bit, bytes: 2_237_078_664)
    private static let c3 = NemotronCheckpoint(source: ComposeProfileCatalog.nemotronCascade3Bit, bytes: 17_284_566_392)
    private static let c4 = NemotronCheckpoint(source: ComposeProfileCatalog.nemotronCascade4Bit, bytes: 20_956_417_400)
    private static let cBF = NemotronCheckpoint(source: ComposeProfileCatalog.nemotronCascadeBF16, bytes: 63_156_689_416)
    private static let df4 = NemotronCheckpoint(source: ComposeProfileCatalog.nemotronDFlash24Bit, bytes: 472_895_296)
    private static let df8 = NemotronCheckpoint(source: ComposeProfileCatalog.nemotronDFlash28Bit, bytes: 675_893_056)
    private static let dfBF = NemotronCheckpoint(source: ComposeProfileCatalog.nemotronDFlash2BF16, bytes: 1_056_256_072)

    static let all: [NemotronStackTierSpec] = [
        NemotronStackTierSpec(
            tier: .gb16, memoryMode: .auto, decision: d3, responder: nano, drafter: nil,
            badges: ["Compose v3", "Decision-8B 3-bit", "Nano 4B 4-bit"]
        ),
        NemotronStackTierSpec(
            tier: .gb24, memoryMode: .auto, decision: d4, responder: nano, drafter: nil,
            badges: ["Compose v3", "Decision-8B 4-bit", "Nano 4B 4-bit"]
        ),
        NemotronStackTierSpec(
            tier: .gb36, memoryMode: .auto, decision: d3, responder: c3, drafter: df4,
            badges: ["Compose v3", "Cascade-3 3-bit", "DFlash2 4-bit"]
        ),
        NemotronStackTierSpec(
            tier: .gb48, memoryMode: .auto, decision: d4, responder: c4, drafter: df8,
            badges: ["Compose v3", "Cascade-3 4-bit", "DFlash2 8-bit"]
        ),
        NemotronStackTierSpec(
            tier: .gb64, memoryMode: .auto, decision: d4, responder: c4, drafter: df8,
            badges: ["Compose v3", "Cascade-3 4-bit", "DFlash2 8-bit"]
        ),
        NemotronStackTierSpec(
            tier: .gb96, memoryMode: .resident, decision: dBF, responder: c4, drafter: df8,
            badges: ["Compose v3", "Decision BF16", "DFlash2 8-bit"]
        ),
        NemotronStackTierSpec(
            tier: .gb128, memoryMode: .auto, decision: dBF, responder: cBF, drafter: dfBF,
            badges: ["Compose v3", "Cascade-3 BF16", "DFlash2 BF16"]
        ),
        NemotronStackTierSpec(
            tier: .gb192, memoryMode: .resident, decision: dBF, responder: cBF, drafter: dfBF,
            badges: ["Compose v3", "Cascade-3 BF16", "DFlash2 BF16"]
        ),
        NemotronStackTierSpec(
            tier: .gb256, memoryMode: .resident, decision: dBF, responder: cBF, drafter: dfBF,
            badges: ["Compose v3", "Cascade-3 BF16", "DFlash2 BF16"]
        ),
    ]
}

extension ComposeProfileCatalog {
    public static let nemotronNano4Bit = "goodmai/NVIDIA-Nemotron-3-Nano-4B-4bit"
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

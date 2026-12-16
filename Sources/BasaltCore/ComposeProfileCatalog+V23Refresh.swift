import Foundation

extension ComposeProfileCatalog {
    public static let v23RefreshSpecialists: [V22ComposeSpecialist] = [
        make16GBLAMQTurbo4Fast(),
        make24GBPHOTON16xUltraFast(),
        make24GBPHOTONGemma4Speculative(),
        make24GBGigaChat4DFlash2Sieve(),
        make24GBQwen3CoderNextAudit(),
        make48GBQwen3CoderNext4Bit(),
        make24GBVideoLTX25Diff4Diff(),
    ]

    private static func make16GBLAMQTurbo4Fast() -> V22ComposeSpecialist {
        let model = "shinmegamiboson/Qwen3.5-4B-LookAtMyQuant-Turbo4-3.6GB"
        return V22ComposeSpecialist(
            id: "16gb-lamq-turbo4-fast",
            tier: .gb16,
            archetype: .dailyChat,
            primaryModel: model,
            estimatedPeakGB: 3.7,
            badges: ["LookAtMyQuant", "Turbo4", "83.3 tok/s"],
            yaml: """
                version: "2.2"
                name: 16gb-lamq-turbo4-fast
                memory: auto
                experimental:
                  smallm_kernel: true
                models:
                  chat:
                    source: \(model)
                pipeline:
                  answer: chat
                """
        )
    }

    private static func make24GBPHOTON16xUltraFast() -> V22ComposeSpecialist {
        let model = "goodmai/gemma-4-12b-it-PHOTON-16x-MACaQ-4bit-MLX"
        return V22ComposeSpecialist(
            id: "24gb-photon-16x-ultrafast",
            tier: .gb24,
            archetype: .dailyChat,
            primaryModel: model,
            estimatedPeakGB: 7.4,
            badges: ["PHOTON-16x", "UltraFast", "MACaQ 4-bit"],
            yaml: """
                version: "2.2"
                name: 24gb-photon-16x-ultrafast
                memory: auto
                experimental:
                  smallm_kernel: true
                models:
                  chat:
                    source: \(model)
                pipeline:
                  answer: chat
                """
        )
    }

    private static func make24GBPHOTONGemma4Speculative() -> V22ComposeSpecialist {
        let target = "goodmai/gemma-4-12B-it-qat-4bit"
        let drafter = "goodmai/gemma-4-12b-it-PHOTON-16x-MACaQ-3bit-MLX"
        return V22ComposeSpecialist(
            id: "24gb-photon-gemma4-speculative",
            tier: .gb24,
            archetype: .reasoningLab,
            primaryModel: target,
            estimatedPeakGB: 13.4,
            badges: ["PHOTON Drafter", "Gemma4-12B", "Lossless"],
            yaml: """
                version: "2.2"
                name: 24gb-photon-gemma4-speculative
                memory: auto
                models:
                  chat:
                    source: \(target)
                    speculative:
                      mode: draft
                      drafter: \(drafter)
                      block_size: 4
                      verify: greedy
                pipeline:
                  answer: chat
                """
        )
    }

    private static func make24GBGigaChat4DFlash2Sieve() -> V22ComposeSpecialist {
        let model = "goodmai/GigaChat4-37B-A4B-PV-MACaQ-3bit-Affine-MLX"
        return V22ComposeSpecialist(
            id: "24gb-gigachat4-dflash2-sieve",
            tier: .gb24,
            archetype: .moeFrontier,
            primaryModel: model,
            estimatedPeakGB: 16.5,
            badges: ["DFlash2", "SIEVE/PSR", "PV-MACaQ 3-bit"],
            yaml: """
                version: "2.2"
                name: 24gb-gigachat4-dflash2-sieve
                memory: auto
                experimental:
                  expert_streaming: true
                  expert_cache_gb: 6.5
                models:
                  chat:
                    source: \(model)
                    speculative:
                      mode: dflash
                      block_size: 8
                      verify: greedy
                pipeline:
                  answer: chat
                """
        )
    }
}

extension ComposeProfileCatalog {
    private static func make24GBQwen3CoderNextAudit() -> V22ComposeSpecialist {
        let model = "goodmai/Qwen3-Coder-Next-PV-MACaQ-3bit-Affine-MLX"
        return V22ComposeSpecialist(
            id: "24gb-qwen3-coder-next-audit",
            tier: .gb24,
            archetype: .codingAgent,
            primaryModel: model,
            estimatedPeakGB: 14.8,
            badges: ["Qwen3-Coder-Next", "Formal Audit MCP", "SIEVE"],
            yaml: """
                version: "2.2"
                name: 24gb-qwen3-coder-next-audit
                memory: auto
                experimental:
                  smallm_kernel: true
                  expert_streaming: true
                  expert_cache_gb: 4.5
                mcp:
                  enabled: true
                  rest: true
                models:
                  coder:
                    source: \(model)
                pipeline:
                  answer: coder
                """
        )
    }

    private static func make48GBQwen3CoderNext4Bit() -> V22ComposeSpecialist {
        let model = "goodmai/Qwen3-Coder-Next-PV-MACaQ-4bit-Affine-MLX"
        return V22ComposeSpecialist(
            id: "48gb-qwen3-coder-next-4bit",
            tier: .gb48,
            archetype: .codingAgent,
            primaryModel: model,
            estimatedPeakGB: 24.5,
            badges: ["Qwen3-Coder-Next", "PV-MACaQ 4-bit", "Formal Audit MCP"],
            yaml: """
                version: "2.2"
                name: 48gb-qwen3-coder-next-4bit
                memory: auto
                experimental:
                  smallm_kernel: true
                mcp:
                  enabled: true
                  rest: true
                models:
                  coder:
                    source: \(model)
                pipeline:
                  answer: coder
                """
        )
    }

    private static func make24GBVideoLTX25Diff4Diff() -> V22ComposeSpecialist {
        let vid = "goodmai/LTX-2.5-PV-MACaQ-4bit-Affine-MLX"
        return V22ComposeSpecialist(
            id: "24gb-video-ltx25-diff4diff",
            tier: .gb24,
            archetype: .videoStudio,
            primaryModel: vid,
            estimatedPeakGB: 16.2,
            badges: ["LTX-2.5", "Diff4Diff W4A4", "3D-VAE Tiled"],
            yaml: """
                version: "2.2"
                name: 24gb-video-ltx25-diff4diff
                memory: sequential
                experimental:
                  expert_streaming: true
                  expert_cache_gb: 8
                models:
                  director:
                    source: goodmai/gemma-4-12b-it-PHOTON-16x-MACaQ-4bit-MLX
                  cinema:
                    source: \(vid)
                    keep: on-demand
                    idle_unload: 180s
                video:
                  model: cinema
                  vae_tiling: true
                  sta_sparse: true
                  fps: 24
                  frames: 121
                pipeline:
                  answer: director
                """
        )
    }
}

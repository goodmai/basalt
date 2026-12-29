import Foundation

extension ComposeProfileCatalog {
    public static let v24Monograph10Specialists: [V22ComposeSpecialist] = [
        make24GBM10RSICoEvo(),
        make24GBM10PHOTONSteerDistill(),
        make24GBM10Heretic2Cleave(),
        make24GBM10MoE2p8BitHessian(),
        make16GBM10ScaleQ158AnchorKV(),
        make24GBM10RSIBenchRuBench(),
    ]

    private static func make24GBM10RSICoEvo() -> V22ComposeSpecialist {
        let model = "goodmai/Qwen4-35B-A3B-PV-MACaQ-3bit-Affine-MLX"
        return V22ComposeSpecialist(
            id: "24gb-m10-rsi-coevo",
            tier: .gb24,
            archetype: .researchXray,
            primaryModel: model,
            estimatedPeakGB: 14.5,
            badges: ["Monograph 10", "SIA Co-Evo", "FleetRSI + RSD"],
            yaml: """
                version: "2.4"
                name: 24gb-m10-rsi-coevo
                memory: auto
                models:
                  chat:
                    source: \(model)
                self_evolution:
                  strategy: sia
                  max_weight_delta_norm: 0.1
                  alternating_harness_weight_ratio: 0.5
                  archive_max_lineages: 16
                  max_rounds: 5
                operational_guard:
                  mode: fleet_rsi
                  predecessor_prefix_gate: true
                  noise_band_sigma: 0.02
                  max_feedback_budget: 0.95
                  external_vault_required: true
                  max_concurrent_leases: 2
                structural_audit:
                  min_holdout_lift: 1.5
                  max_coupled_multiplier: 0.95
                  max_pathology_index: 0.25
                  forensic_z_sum_threshold: 2.0
                rsi_bench:
                  protocol_kind: rsibench
                  min_independent_restarts: 2
                  require_equal_budget_comparison: true
                  min_audit_coverage: 0.25
                pipeline:
                  answer: chat
                """
        )
    }

    private static func make24GBM10PHOTONSteerDistill() -> V22ComposeSpecialist {
        let model = "goodmai/gemma-4-12b-it-PHOTON-16x-MACaQ-4bit-MLX"
        return V22ComposeSpecialist(
            id: "24gb-m10-photon-steerdistill",
            tier: .gb24,
            archetype: .reasoningLab,
            primaryModel: model,
            estimatedPeakGB: 7.8,
            badges: ["PHOTON-16x", "RoFB Steering", "SteerDistill"],
            yaml: """
                version: "2.4"
                name: 24gb-m10-photon-steerdistill
                memory: auto
                models:
                  chat:
                    source: \(model)
                latent_steering:
                  method: rofb
                  target_layers: [16, 20, 24]
                  strength: 0.85
                  feedback_gain: 0.08
                agent_quantization:
                  recipe: steer_distill
                  target_bits_per_param: 4.0
                  require_post_surgery_safety_audit: true
                structural_audit:
                  max_coupled_multiplier: 0.96
                  max_anti_steerability_rate: 0.15
                  max_norm_rescaling_factor: 1.5
                pipeline:
                  answer: chat
                """
        )
    }

    private static func make24GBM10Heretic2Cleave() -> V22ComposeSpecialist {
        let model = "goodmai/Qwen3.8-27B-Heretic-PV-MACaQ-3bit-Affine-MLX"
        return V22ComposeSpecialist(
            id: "24gb-m10-heretic2-cleave",
            tier: .gb24,
            archetype: .researchXray,
            primaryModel: model,
            estimatedPeakGB: 12.8,
            badges: ["Heretic 2.0", "Cleave Surgery", "AnchorKV Audit"],
            yaml: """
                version: "2.4"
                name: 24gb-m10-heretic2-cleave
                memory: auto
                models:
                  chat:
                    source: \(model)
                weight_surgery:
                  method: cleave
                  rank: 8
                  preserve_row_norm: true
                  protected_subspace_rank: 16
                  require_psychometric_audit: true
                  amra_alias_hardening: true
                agent_quantization:
                  recipe: anchor_kv
                  target_bits_per_param: 3.0
                  anchor_kv_penalty: 10.0
                  require_post_surgery_safety_audit: true
                structural_audit:
                  max_coupled_multiplier: 0.95
                  forensic_z_sum_threshold: 2.0
                  max_anti_steerability_rate: 0.1
                  max_norm_rescaling_factor: 1.35
                pipeline:
                  answer: chat
                """
        )
    }
}

extension ComposeProfileCatalog {
    private static func make24GBM10MoE2p8BitHessian() -> V22ComposeSpecialist {
        let model = "goodmai/GigaChat4-37B-A4B-PV-MACaQ-3bit-Affine-MLX"
        return V22ComposeSpecialist(
            id: "24gb-m10-moe-2p8bit-hessian",
            tier: .gb24,
            archetype: .moeFrontier,
            primaryModel: model,
            estimatedPeakGB: 15.4,
            badges: ["MoE 2.8-bit", "Router-Hessian", "FleetRSI"],
            yaml: """
                version: "2.4"
                name: 24gb-m10-moe-2p8bit-hessian
                memory: auto
                models:
                  chat:
                    source: \(model)
                agent_quantization:
                  recipe: router_hessian_moe
                  target_bits_per_param: 2.8
                  use_midmax_block_hadamard: true
                  require_post_surgery_safety_audit: true
                operational_guard:
                  mode: fleet_rsi
                  predecessor_prefix_gate: true
                  noise_band_sigma: 0.015
                  max_feedback_budget: 0.9
                  max_concurrent_leases: 2
                pipeline:
                  answer: chat
                """
        )
    }

    private static func make16GBM10ScaleQ158AnchorKV() -> V22ComposeSpecialist {
        let model = "mlx-community/Qwen3.5-4B-4bit"
        return V22ComposeSpecialist(
            id: "16gb-m10-scaleq158-anchorkv",
            tier: .gb16,
            archetype: .dailyChat,
            primaryModel: model,
            estimatedPeakGB: 3.4,
            badges: ["ScaleQ-1.58", "AnchorKV", "Babel-OPIUM"],
            yaml: """
                version: "2.4"
                name: 16gb-m10-scaleq158-anchorkv
                memory: auto
                models:
                  chat:
                    source: \(model)
                agent_quantization:
                  recipe: scaleq_158
                  target_bits_per_param: 1.58
                  anchor_kv_penalty: 10.0
                  require_post_surgery_safety_audit: true
                latent_steering:
                  method: babel_opium
                  target_layers: [12, 16, 20]
                  strength: 1.25
                  languages: [en, ru]
                  opium_sanitization: true
                pipeline:
                  answer: chat
                """
        )
    }

    private static func make24GBM10RSIBenchRuBench() -> V22ComposeSpecialist {
        let model = "goodmai/Qwen3-Coder-Next-PV-MACaQ-3bit-Affine-MLX"
        return V22ComposeSpecialist(
            id: "24gb-m10-rsibench-rubench",
            tier: .gb24,
            archetype: .codingAgent,
            primaryModel: model,
            estimatedPeakGB: 14.8,
            badges: ["RuBench v2", "RSIBench", "RRSI Guard"],
            yaml: """
                version: "2.4"
                name: 24gb-m10-rsibench-rubench
                memory: auto
                models:
                  chat:
                    source: \(model)
                rsi_bench:
                  protocol_kind: rubench_v2
                  commit_freshness_cutoff_iso: "2026-06-01"
                  watermark_check_enabled: true
                  min_independent_restarts: 2
                  require_equal_budget_comparison: true
                  min_audit_coverage: 0.3
                operational_guard:
                  mode: rrsi
                  regularization_weight: 0.25
                  max_feedback_budget: 0.85
                  external_vault_required: true
                pipeline:
                  answer: chat
                """
        )
    }
}

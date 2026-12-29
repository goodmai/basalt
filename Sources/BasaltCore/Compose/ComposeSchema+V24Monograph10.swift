extension ComposeSchema {
    static let v24Monograph10RootFields: [Field] = [
        Field("self_evolution", .section("self_evolution"), since: 2),
        Field("operational_guard", .section("operational_guard"), since: 2),
        Field("structural_audit", .section("structural_audit"), since: 2),
        Field("rsi_bench", .section("rsi_bench"), since: 2),
        Field("latent_steering", .section("latent_steering"), since: 2),
        Field("weight_surgery", .section("weight_surgery"), since: 2),
        Field("agent_quantization", .section("agent_quantization"), since: 2),
    ]

    package static func requiredV24Monograph10Field(in section: String) -> String? {
        switch section {
        case "self_evolution": "strategy"
        case "operational_guard": "mode"
        case "rsi_bench": "protocol_kind"
        case "latent_steering", "weight_surgery": "method"
        case "agent_quantization": "recipe"
        default: nil
        }
    }

    static let v24Monograph10Sections: [String: [Field]] = [
        "self_evolution": [
            Field("strategy", .choice(ComposeSelfEvolutionSpec.validStrategies.sorted())),
            Field("max_weight_delta_norm", .number),
            Field("alternating_harness_weight_ratio", .number),
            Field("archive_max_lineages", .integer),
            Field("visit_cooling_exponent", .number),
            Field("canonicalize_skill_dag", .boolean),
            Field("max_rounds", .integer),
        ],
        "operational_guard": [
            Field("mode", .choice(ComposeOperationalGuardSpec.validModes.sorted())),
            Field("predecessor_prefix_gate", .boolean),
            Field("noise_band_sigma", .number),
            Field("max_feedback_budget", .number),
            Field("regularization_weight", .number),
            Field("external_vault_required", .boolean),
            Field("max_concurrent_leases", .integer),
        ],
        "structural_audit": [
            Field("min_holdout_lift", .number),
            Field("max_coupled_multiplier", .number),
            Field("max_pathology_index", .number),
            Field("forensic_z_sum_threshold", .number),
            Field("max_anti_steerability_rate", .number),
            Field("max_norm_rescaling_factor", .number),
            Field("parent_checkpoint_sha256", .string),
        ],
        "rsi_bench": [
            Field("protocol_kind", .choice(ComposeRSIBenchSpec.validProtocolKinds.sorted())),
            Field("isolated_holdout_digest", .string),
            Field("commit_freshness_cutoff_iso", .string),
            Field("watermark_check_enabled", .boolean),
            Field("min_independent_restarts", .integer),
            Field("require_equal_budget_comparison", .boolean),
            Field("min_audit_coverage", .number),
        ],
        "latent_steering": [
            Field("method", .choice(ComposeLatentSteeringSpec.validMethods.sorted())),
            Field("target_layers", .integers),
            Field("strength", .number),
            Field("target_sparsity_k", .integer),
            Field("feedback_gain", .number),
            Field("languages", .names),
            Field("opium_sanitization", .boolean),
        ],
        "weight_surgery": [
            Field("method", .choice(ComposeWeightSurgerySpec.validMethods.sorted())),
            Field("rank", .integer),
            Field("preserve_row_norm", .boolean),
            Field("sparse_column_fraction", .number),
            Field("protected_subspace_rank", .integer),
            Field("require_psychometric_audit", .boolean),
            Field("amra_alias_hardening", .boolean),
        ],
        "agent_quantization": [
            Field("recipe", .choice(ComposeAgentQuantizationSpec.validRecipes.sorted())),
            Field("target_bits_per_param", .number),
            Field("use_midmax_block_hadamard", .boolean),
            Field("opqspec_drafter_bits", .integer),
            Field("anchor_kv_penalty", .number),
            Field("require_post_surgery_safety_audit", .boolean),
        ],
    ]
}

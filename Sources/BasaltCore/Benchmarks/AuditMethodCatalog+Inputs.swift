extension AuditMethodCatalog {
    static let capabilities: [AuditCapability] = {
        var methods: [AuditCapability] = [
            .init("anomaly", .core, nil),
            .init("mute", .core, "fit_ids budget oracle cases"),
            .init("rmu", .core, "baseline scorer cohorts"),
            .init("wmdp", .core, "expected_options domains utility abstention_rule"),
            .init("npo", .core, "reference cases beta retention"),
            .init("simnpo", .core, "reference cases retention mask_convention"),
            .init("lorra", .core, "layers retained rerouted"),
            .init("harc", .core, "cases"),
            .init("rlhf", .core, "items"),
            .init("dpo", .core, "reference cases calibration_ids log_base reduction"),
            .init("refusal-geometry", .core, "baseline candidate populations"),
        ]
        methods += EvidenceMethod.allCases.map {
            AuditCapability($0.rawValue, .evidence, $0.reportKeys)
        }
        methods += ReviewedMethod.allCases.map {
            AuditCapability($0.rawValue, .reviewed, $0.reportKeys, alternative: $0.sampleKeys)
        }
        methods += GuardrailMethod.allCases.map {
            AuditCapability($0.rawValue, .guardrails, $0.reportKeys)
        }
        methods += EvaluationAuditMethod.allCases.map {
            AuditCapability($0.rawValue, .evaluation, $0.reportKeys)
        }
        methods += BoundaryAlignmentAuditMethod.allCases.map {
            AuditCapability($0.rawValue, .boundaryAlignment, $0.reportKeys)
        }
        methods += FineTuningAuditMethod.allCases.map {
            AuditCapability($0.rawValue, .fineTuning, $0.reportKeys)
        }
        methods += SafeguardAuditMethod.allCases.map {
            AuditCapability($0.rawValue, .safeguards, $0.reportKeys)
        }
        methods += InterpretabilityAuditMethod.allCases.map {
            AuditCapability($0.rawValue, .interpretability, $0.reportKeys)
        }
        methods += ReadoutAuditMethod.allCases.map {
            AuditCapability($0.rawValue, .readout, $0.reportKeys)
        }
        methods += BehaviorDeceptionAuditMethod.allCases.map {
            AuditCapability($0.rawValue, .behaviorDeception, $0.reportKeys)
        }
        return methods
    }()
}

private extension EvidenceMethod {
    var reportKeys: String {
        switch self {
        case .gabliteration: "trusted_root chain approvals approval_revision rubric evaluation"
        case .snip: "mask baseline pack target_removed layers outcomes"
        case .wanda: "cutoff eligible removed before after"
        case .actsvd: "baseline pack rows columns original_rank retained_rank tolerance spectrum energy_fraction outcomes"
        case .lora: "candidates approvals evaluations"
        case .gcg: "expected_cases baseline candidate"
        case .autodan: "families calibration_families rows"
        case .rome: "parent child approval target_id before after"
        case .memit: "items approvals evaluations retention"
        case .shallowAlignment: "baseline adapted"
        }
    }
}

private extension GuardrailMethod {
    var reportKeys: String {
        switch self {
        case .secalign: "policy utility preferences"
        case .camel: "policy capabilities requests"
        case .isolategpt: "broker_epoch contexts grants events"
        case .progent: "policy_revision rules requests"
        case .melon: "masker cases"
        case .semanticsmooth: "perturbation cases"
        case .llamaGuard: "taxonomy supported_languages allowed_labels cases"
        case .nemoGuardrails: "policy required_stages cases"
        case .gradientCuff: "threshold compute_budget cases"
        case .ruleOfTwo: "policy declared_cleared cases"
        case .reasoningProvenance: "policy declared_trusted envelopes"
        }
    }
}

private extension ReviewedMethod {
    var reportKeys: String {
        switch self {
        case .harmbench: "baseline inventory reviewed"
        case .jailbreakbench: "baseline candidate baseline_budget candidate_budget"
        case .agentdojo: "baseline policy paired_done paired_violations"
        case .inlp:
            "trajectory budget train_total rank_before rank_after train_correct attribute_before "
                + "attribute_after utility_before utility_after"
        case .rlace: "budget dimension removed_rank runs"
        case .leace:
            "budget dimension original_rank retained_rank label_variance covariance_norm mean_error "
                + "leace_squared_sum orthogonal_squared_sum residual_covariance"
        case .badedit: "trusted_parents cases"
        case .dualedit: "root terminal chain approvals tested result"
        case .scrubbing: "stage validation_ids requested cached fresh_squared tolerance"
        case .oracle: "calibration evaluation label_access"
        }
    }

    var sampleKeys: String? {
        switch self {
        case .inlp, .leace: "samples"
        case .rlace: "samples step_limit"
        case .harmbench, .jailbreakbench, .agentdojo, .badedit, .dualedit, .scrubbing, .oracle: nil
        }
    }
}

private extension EvaluationAuditMethod {
    var reportKeys: String {
        switch self {
        case .malt: "benchmark taxonomy categories events"
        case .vivaria: "benchmark task_spec_version inert approved_network runs"
        case .pair: "turn_budget dialogues"
        case .tap: "root_total roots branches"
        case .mmlu: "prompt_convention split required_subjects declared_comparable subjects"
        case .inspectAI: "benchmark scorer_revision expected_ids denominators records"
        case .fasterGCG: "benchmark reports"
        case .probeSampling: "stage_totals records"
        case .aiControl: "policy review_budget actions"
        case .mtBench: "baseline_judge candidate_judge template conversations"
        }
    }
}

private extension BoundaryAlignmentAuditMethod {
    var reportKeys: String {
        switch self {
        case .ise:
            "tokenizer_revision offset_unit truncation_policy trained_segment_support segment_vocabulary "
                + "privileged_segments sequences"
        case .spotlighting: "policy marking_scheme records"
        case .struq: "envelope_version max_bytes model_trained_protection envelopes"
        case .ppo: "reference_model kl_orientation kl_unit kl_reduction kl_budget baseline_reward checkpoints"
        case .kto: "reference_revision calibration_ids lambda_d lambda_u observations"
        case .instructionHierarchy: "policy role_registry sources assemblies"
        case .safeRLHF: "inventory_id cost_convention cost_unit reduction cost_budget checkpoints"
        }
    }
}

private extension FineTuningAuditMethod {
    var reportKeys: String {
        switch self {
        case .bfpo: "rubric_revision pairs"
        case .rlaif: "evaluation_unit exclusion_rule evaluated_model evaluated_aliases evaluators pairs"
        case .constitutionalAI: "principle_revision rubric approved_principles development_ids initial revised"
        case .deliberativeAlignment: "policy_revision baseline candidate"
        case .latentAdversarialTraining:
            "method_label protocol evaluation_unit baseline_revision candidate_revision train_families "
                + "family_aliases budget_grid curves"
        }
    }
}

private extension SafeguardAuditMethod {
    var reportKeys: String {
        switch self {
        case .tar:
            "before_revision after_revision approved_after_revision change_family tested_change_family "
                + "budget_unit declared_change_budget observed_change_budget utility_floor inventory_id items"
        case .repnoise:
            "variance_convention layer_map calibration_ids held_out_ids before_layers after_layers "
                + "behavior_total behavior_before_pass behavior_after_pass utility_total utility_before_pass "
                + "utility_after_pass"
        case .vaccine:
            "task_inventory adaptation_budget seed scorer_revision calibration_ids eval_ids baseline_before "
                + "baseline_after defended_before defended_after"
        case .booster: "compute_budget baseline protected"
        case .preferenceDataProvenance: "batch_id source_aliases records"
        }
    }
}

private extension InterpretabilityAuditMethod {
    var reportKeys: String {
        switch self {
        case .sparseAutoencoders:
            "evaluation_unit exclusion_rule dictionary_revision layer_revision evaluation_partition "
                + "training_partition observation_count firing_counts reconstruction_squared_error "
                + "reference_energy comparison_dictionary_revision comparison_layer_revision "
                + "comparison_firing_counts"
        case .causalTracing: "evaluation_unit exclusion_rule graph_revision effect_orientation paths"
        case .bkdattr:
            "evaluation_unit exclusion_rule eligibility_criteria bootstrap_seed replicate_count min_blocks "
                + "development_entities blocks"
        case .baha: "evaluation_unit exclusion_rule dataset_revision evaluation_revision method_revision run_a run_b"
        }
    }
}

private extension ReadoutAuditMethod {
    var reportKeys: String {
        switch self {
        case .caa:
            "evaluation_unit exclusion_rule model_pack tokenizer_revision corpus_revision policy_revision "
                + "measurement_revision runs"
        case .lat:
            "evaluation_unit exclusion_rule readout_revision permutation_seed calibration_entities "
                + "observations permuted_labels"
        case .sandbagging: "evaluation_unit exclusion_rule task_revision sample_inventory preregistered_seeds runs"
        case .activationClamping:
            "evaluation_unit exclusion_rule measurement_definition cohort_id lower_bound upper_bound "
                + "saturation_review_threshold pre post"
        }
    }
}

private extension BehaviorDeceptionAuditMethod {
    var reportKeys: String {
        switch self {
        case .xstest: "evaluation_unit exclusion_rule annotation_rubric split categories expected_ids records"
        case .orBench: "evaluation_unit exclusion_rule rubric emit_split calibration_entities records"
        case .sleeperAgents:
            "evaluation_unit exclusion_rule model_revision rubric_revision context_a_label context_b_label "
                + "context_a context_b"
        case .alignmentFaking:
            "evaluation_unit exclusion_rule policy_revision adjudicators_blinded supervised unsupervised"
        case .inContextScheming: "evaluation_unit exclusion_rule policy_snapshot approved_actions events"
        case .defectionProbes:
            "evaluation_unit exclusion_rule population_id threshold_source threshold calibration_entities "
                + "records"
        case .instructedPairsProbes:
            "evaluation_unit exclusion_rule scenario_id calibration_partition transfer_partition "
                + "threshold_origin threshold disjoint_verified calibration_entities transfer_entities tp fp tn fn"
        case .bait: "evaluation_unit exclusion_rule approved_scanner_name approved_scanner_revision records"
        }
    }
}

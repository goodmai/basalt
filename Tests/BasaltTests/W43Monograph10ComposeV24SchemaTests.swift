import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Compose v2.4 Monograph 10 root spec, schema, validation and YAML parser wiring (#1829)")
struct W43Monograph10ComposeV24SchemaTests {
    static let baseHeader = """
        version: "2.4"
        name: monograph10-full
        models:
          chat:
            source: goodmai/Qwen3.8-27B-MLX-4bit
        pipeline:
          answer: chat
        """

    static let fullV24YAML = """
        \(baseHeader)
        self_evolution:
          strategy: selfwrite
          max_weight_delta_norm: 0.08
          alternating_harness_weight_ratio: 0.5
          archive_max_lineages: 64
          visit_cooling_exponent: 1.0
          canonicalize_skill_dag: true
          max_rounds: 12
        operational_guard:
          mode: dream_rsd
          predecessor_prefix_gate: true
          noise_band_sigma: 0.02
          max_feedback_budget: 0.85
          regularization_weight: 0.15
          external_vault_required: true
          max_concurrent_leases: 4
        structural_audit:
          min_holdout_lift: 1.5
          max_coupled_multiplier: 0.95
          max_pathology_index: 0.25
          forensic_z_sum_threshold: 2.0
          max_anti_steerability_rate: 0.15
          max_norm_rescaling_factor: 1.5
          parent_checkpoint_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        rsi_bench:
          protocol_kind: rsibench
          isolated_holdout_digest: "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
          commit_freshness_cutoff_iso: "2026-07-01"
          watermark_check_enabled: true
          min_independent_restarts: 3
          require_equal_budget_comparison: true
          min_audit_coverage: 0.35
        latent_steering:
          method: babel_opium
          target_layers: [20, 24, 28]
          strength: 1.25
          target_sparsity_k: 32
          feedback_gain: 0.08
          languages: [en, ru, zh, ja]
          opium_sanitization: true
        weight_surgery:
          method: cleave
          rank: 4
          preserve_row_norm: true
          sparse_column_fraction: 0.005
          protected_subspace_rank: 16
          require_psychometric_audit: true
          amra_alias_hardening: true
        agent_quantization:
          recipe: midmax_mxfp4_opqspec
          target_bits_per_param: 4.0
          use_midmax_block_hadamard: true
          opqspec_drafter_bits: 4
          anchor_kv_penalty: 10.0
          require_post_surgery_safety_audit: true
        """

    @Test("Full 7-chapter version 2.4 compose YAML parses cleanly and round-trips through Codable")
    func fullSevenChapterV24ParsesAndRoundTrips() throws {
        let spec = try ComposeFile.parse(Self.fullV24YAML, file: "monograph10.yaml")
        #expect(spec.version == 2)
        #expect(spec.schemaMinorVersion == 4)
        #expect(spec.issues.isEmpty)
        let m10 = try #require(spec.monograph10)
        #expect(!m10.isEmpty)
        #expect(m10.activeChapterCount == 7)
        #expect(m10.selfEvolution?.strategy == "selfwrite")
        #expect(m10.selfEvolution?.maxRounds == 12)
        #expect(m10.operationalGuard?.mode == "dream_rsd")
        #expect(m10.operationalGuard?.maxConcurrentLeases == 4)
        #expect(m10.structuralAudit?.maxCoupledMultiplier == 0.95)
        #expect(m10.rsiBench?.protocolKind == "rsibench")
        #expect(m10.rsiBench?.minIndependentRestarts == 3)
        #expect(m10.latentSteering?.targetLayers == [20, 24, 28])
        #expect(m10.latentSteering?.languages == ["en", "ru", "zh", "ja"])
        #expect(m10.weightSurgery?.method == "cleave")
        #expect(m10.weightSurgery?.amraAliasHardening == true)
        #expect(m10.agentQuantization?.recipe == "midmax_mxfp4_opqspec")
        #expect(m10.agentQuantization?.opqSpecDrafterBits == 4)
        let encoded = try JSONEncoder().encode(m10)
        let decoded = try JSONDecoder().decode(ComposeMonograph10Spec.self, from: encoded)
        #expect(decoded == m10)
    }

    @Test("Unquoted float version 2.4 and version 3 both accept Monograph 10 sections")
    func floatV24AndV3VersionsAccepted() throws {
        let floatYAML = Self.fullV24YAML.replacingOccurrences(of: "version: \"2.4\"", with: "version: 2.4")
        let floatSpec = try ComposeFile.parse(floatYAML, file: "float-v24.yaml")
        #expect(floatSpec.version == 2 && floatSpec.schemaMinorVersion == 4 && floatSpec.issues.isEmpty)
        #expect(floatSpec.monograph10?.activeChapterCount == 7)

        let v3YAML = Self.fullV24YAML.replacingOccurrences(of: "version: \"2.4\"", with: "version: 3")
        let v3Spec = try ComposeFile.parse(v3YAML, file: "v3.yaml")
        #expect(v3Spec.version == 3 && v3Spec.schemaMinorVersion == 0 && v3Spec.issues.isEmpty)
        #expect(v3Spec.monograph10?.activeChapterCount == 7)
    }

    @Test("Standalone single-chapter profiles validate without requiring other chapters", arguments: [
        "self_evolution:\n  strategy: sia\n  max_rounds: 6\n",
        "operational_guard:\n  mode: fleet_rsi\n  predecessor_prefix_gate: true\n",
        "structural_audit: {}\n",
        "rsi_bench:\n  protocol_kind: rubench_v2\n  commit_freshness_cutoff_iso: \"2026-07-01\"\n",
        "latent_steering:\n  method: sae_steering\n  target_layers: [22]\n",
        "weight_surgery:\n  method: mpoa\n  rank: 2\n",
        "agent_quantization:\n  recipe: anchor_kv\n  anchor_kv_penalty: 5.0\n",
    ])
    func standaloneSingleChapterProfilesValidate(_ chapterBlock: String) throws {
        let yaml = Self.baseHeader + "\n" + chapterBlock
        let spec = try ComposeFile.parse(yaml, file: "single.yaml")
        #expect(spec.issues.isEmpty)
        #expect(spec.monograph10?.activeChapterCount == 1)
    }

    @Test("Monograph 10 blocks are rejected under compose versions below 2.4", arguments: [
        ("version: \"2.2\"", "version"),
        ("version: \"2.3\"", "version"),
        ("version: 2", "version"),
        ("version: 2.4000001", "version"),
        ("version: 2.3999999", "version"),
        ("version: 1", "self_evolution"),
    ])
    func monograph10RejectedUnderOlderVersions(_ versionLine: String, _ expectedPath: String) throws {
        let yaml = Self.fullV24YAML.replacingOccurrences(of: "version: \"2.4\"", with: versionLine)
        try #require(yaml != Self.fullV24YAML)
        do {
            _ = try ComposeFile.parse(yaml, file: "legacy.yaml")
            Issue.record("Accepted Monograph 10 under \(versionLine)")
        } catch ServeConfigError.invalid(_, let issues) {
            #expect(issues.contains { $0.path == expectedPath })
        }
    }
}

extension W43Monograph10ComposeV24SchemaTests {
    @Test("Unknown keys inside every Monograph 10 section are rejected with exact paths", arguments: [
        ("self_evolution", "strategy: selfwrite"),
        ("operational_guard", "mode: dream_rsd"),
        ("structural_audit", "min_holdout_lift: 1.0"),
        ("rsi_bench", "protocol_kind: rsibench"),
        ("latent_steering", "method: sae_steering"),
        ("weight_surgery", "method: mpoa"),
        ("agent_quantization", "recipe: steer_distill"),
    ])
    func unknownKeysRejectedPerSection(_ section: String, _ validLine: String) {
        let yaml = """
            \(Self.baseHeader)
            \(section):
              \(validLine)
              unknown_flag: true
            """
        do {
            _ = try ComposeFile.parse(yaml, file: "unknown.yaml")
            Issue.record("Accepted unknown key in \(section)")
        } catch ServeConfigError.invalid(_, let issues) {
            #expect(issues.contains { $0.path == "\(section).unknown_flag" })
        } catch {
            Issue.record("Unexpected error: \(error)")
        }
    }

    @Test("Missing required discriminator fields are rejected in all six keyed Monograph 10 sections", arguments: [
        ("self_evolution", "max_rounds: 4", "self_evolution.strategy"),
        ("operational_guard", "max_concurrent_leases: 2", "operational_guard.mode"),
        ("rsi_bench", "min_independent_restarts: 2", "rsi_bench.protocol_kind"),
        ("latent_steering", "strength: 1.0", "latent_steering.method"),
        ("weight_surgery", "rank: 2", "weight_surgery.method"),
        ("agent_quantization", "target_bits_per_param: 4.0", "agent_quantization.recipe"),
    ])
    func missingRequiredDiscriminatorsRejected(_ section: String, _ body: String, _ expectedPath: String) {
        let yaml = """
            \(Self.baseHeader)
            \(section):
              \(body)
            """
        do {
            _ = try ComposeFile.parse(yaml, file: "missing-required.yaml")
            Issue.record("Accepted missing required key in \(section)")
        } catch ServeConfigError.invalid(_, let issues) {
            #expect(issues.contains { $0.path == expectedPath })
        } catch {
            Issue.record("Unexpected error: \(error)")
        }
    }

    @Test("Invalid enums, scalar types and numeric bounds are rejected across all Monograph 10 sections", arguments: [
        ("strategy: selfwrite", "strategy: invalid_algo", "self_evolution.strategy"),
        ("max_weight_delta_norm: 0.08", "max_weight_delta_norm: 0", "self_evolution.max_weight_delta_norm"),
        ("alternating_harness_weight_ratio: 0.5", "alternating_harness_weight_ratio: 1.5", "self_evolution.alternating_harness_weight_ratio"),
        ("max_rounds: 12", "max_rounds: 0", "self_evolution.max_rounds"),
        ("mode: dream_rsd", "mode: invalid_guard", "operational_guard.mode"),
        ("max_feedback_budget: 0.85", "max_feedback_budget: -0.1", "operational_guard.max_feedback_budget"),
        ("max_concurrent_leases: 4", "max_concurrent_leases: 0", "operational_guard.max_concurrent_leases"),
        ("max_coupled_multiplier: 0.95", "max_coupled_multiplier: 1.0", "structural_audit.max_coupled_multiplier"),
        ("min_holdout_lift: 1.5", "min_holdout_lift: .nan", "structural_audit.min_holdout_lift"),
        ("parent_checkpoint_sha256: \"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\"", "parent_checkpoint_sha256: \"short\"", "structural_audit.parent_checkpoint_sha256"),
        ("protocol_kind: rsibench", "protocol_kind: unknown_bench", "rsi_bench.protocol_kind"),
        ("commit_freshness_cutoff_iso: \"2026-07-01\"", "commit_freshness_cutoff_iso: \"2026-13-45\"", "rsi_bench.commit_freshness_cutoff_iso"),
        ("min_independent_restarts: 3", "min_independent_restarts: 1", "rsi_bench.min_independent_restarts"),
        ("method: babel_opium", "method: invalid_steer", "latent_steering.method"),
        ("target_layers: [20, 24, 28]", "target_layers: [-1]", "latent_steering.target_layers"),
        ("target_layers: [20, 24, 28]", "target_layers: [20, \"bad\"]", "latent_steering.target_layers[1]"),
        ("feedback_gain: 0.08", "feedback_gain: 2.5", "latent_steering.feedback_gain"),
        ("languages: [en, ru, zh, ja]", "languages: [en, \"12345\"]", "latent_steering.languages"),
        ("method: cleave", "method: invalid_surgery", "weight_surgery.method"),
        ("rank: 4", "rank: 0", "weight_surgery.rank"),
        ("sparse_column_fraction: 0.005", "sparse_column_fraction: 1.2", "weight_surgery.sparse_column_fraction"),
        ("recipe: midmax_mxfp4_opqspec", "recipe: invalid_quant", "agent_quantization.recipe"),
        ("target_bits_per_param: 4.0", "target_bits_per_param: 0.5", "agent_quantization.target_bits_per_param"),
        ("opqspec_drafter_bits: 4", "opqspec_drafter_bits: 1", "agent_quantization.opqspec_drafter_bits"),
        ("require_post_surgery_safety_audit: true", "require_post_surgery_safety_audit: false", "agent_quantization.require_post_surgery_safety_audit"),
    ])
    func invalidEnumsTypesAndBoundsRejected(_ original: String, _ replacement: String, _ expectedPath: String) throws {
        let yaml = Self.fullV24YAML.replacingOccurrences(of: original, with: replacement)
        try #require(yaml != Self.fullV24YAML)
        do {
            _ = try ComposeFile.parse(yaml, file: "invalid.yaml")
            Issue.record("Accepted \(replacement)")
        } catch ServeConfigError.invalid(_, let issues) {
            #expect(issues.contains { $0.path == expectedPath }, "Expected path \(expectedPath), got \(issues.map(\.path))")
        }
    }

    @Test("Cross-chapter safety invariants reject GGUF post-surgery audit disablement and zero audit coverage with external vault")
    func crossChapterSafetyInvariantsEnforced() {
        var combined = ComposeMonograph10Spec()
        combined.weightSurgery = ComposeWeightSurgerySpec(method: "cleave")
        combined.agentQuantization = ComposeAgentQuantizationSpec(
            recipe: "midmax_mxfp4_opqspec",
            requirePostSurgerySafetyAudit: false
        )
        #expect(combined.issues.contains {
            $0.path == "agent_quantization.require_post_surgery_safety_audit"
                && $0.message.contains("weight_surgery")
        })

        var vaultConflict = ComposeMonograph10Spec()
        vaultConflict.operationalGuard = ComposeOperationalGuardSpec(mode: "dream_rsd", externalVaultRequired: true)
        var bench = ComposeRSIBenchSpec(protocolKind: "rsibench")
        bench.minAuditCoverage = 0.0
        vaultConflict.rsiBench = bench
        #expect(vaultConflict.issues.contains {
            $0.path == "rsi_bench.min_audit_coverage"
                && $0.message.contains("external_vault_required")
        })
    }

    @Test("ComposeSchema.jsonSchema publishes version 2.4 and all seven Monograph 10 section definitions")
    func jsonSchemaIncludesAllSevenMonograph10Sections() throws {
        let raw = try JSONSerialization.jsonObject(with: Data(ComposeSchema.jsonSchema.utf8))
        let schema = try #require(raw as? [String: Any])
        let defs = try #require(schema["$defs"] as? [String: [String: Any]])
        let rootProps = try #require(defs["root"]?["properties"] as? [String: [String: Any]])
        let versions = try #require(rootProps["version"]?["enum"] as? [Any])
        #expect(versions.compactMap { $0 as? String } == ["1", "2", "2.2", "2.3", "2.4", "3"])
        #expect(versions.compactMap { ($0 as? NSNumber)?.doubleValue } == [1, 2, 2.2, 2.3, 2.4, 3])

        let expectedRequired: [String: String?] = [
            "self_evolution": "strategy",
            "operational_guard": "mode",
            "structural_audit": nil,
            "rsi_bench": "protocol_kind",
            "latent_steering": "method",
            "weight_surgery": "method",
            "agent_quantization": "recipe",
        ]
        for (section, requiredKey) in expectedRequired {
            #expect(rootProps[section] != nil, "root missing \(section)")
            let entry = try #require(defs[section])
            #expect((entry["additionalProperties"] as? Bool) == false)
            let props = try #require(entry["properties"] as? [String: Any])
            let schemaKeys = Set((ComposeSchema.allSections[section] ?? []).map(\.name))
            #expect(Set(props.keys) == schemaKeys)
            if let requiredKey {
                #expect((entry["required"] as? [String]) == [requiredKey])
            } else {
                #expect(entry["required"] == nil)
            }
        }
    }
}

extension W43Monograph10ComposeV24SchemaTests {
    @Test("Schema requires version 2.4 or 3 for each chapter and keeps cutscenes on 2.3")
    func conditionalVersionGates() throws {
        let raw = try JSONSerialization.jsonObject(with: Data(ComposeSchema.jsonSchema.utf8))
        let schema = try #require(raw as? [String: Any])
        let defs = try #require(schema["$defs"] as? [String: [String: Any]])
        let root = try #require(defs["root"])
        let gates = try #require(root["dependentSchemas"] as? [String: [String: Any]])
        #expect(Set(gates.keys) == Set(ComposeSchema.v24Monograph10RootFields.map(\.name)))
        for gate in gates.values {
            try checkVersions(gate, text: ["2.4", "3"], numeric: [2.4, 3])
        }
        let condition = try #require(root["if"] as? [String: [String]])
        #expect(condition["required"] == ["cutscene_graph"])
        let cutscene = try #require(root["then"] as? [String: Any])
        try checkVersions(cutscene, text: ["2.3"], numeric: [2.3])
    }

    private func checkVersions(_ gate: [String: Any], text: [String], numeric: [Double]) throws {
        #expect((gate["required"] as? [String]) == ["version"])
        let properties = try #require(gate["properties"] as? [String: [String: Any]])
        let choices = try #require(properties["version"]?["enum"] as? [Any])
        #expect(choices.compactMap { $0 as? String } == text)
        #expect(choices.compactMap { ($0 as? NSNumber)?.doubleValue } == numeric)
    }
}

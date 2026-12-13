import Foundation

public struct ExecutionPlanControlTokensSummary: Sendable, Equatable, Codable {
    public let family: String
    public let tokenCount: Int
    public let staticTokenCount: Int
    public let dynamicDiscoveredCount: Int
    public let supportsFIM: Bool
    public let fimTriplet: FIMTokenTriplet?
    public let reasoningMode: String

    enum CodingKeys: String, CodingKey {
        case family
        case tokenCount = "token_count"
        case staticTokenCount = "static_token_count"
        case dynamicDiscoveredCount = "dynamic_discovered_count"
        case supportsFIM = "supports_fim"
        case fimTriplet = "fim_triplet"
        case reasoningMode = "reasoning_mode"
    }

    public static func build(
        sourcePath: String,
        modelType: String?,
        modelIdentifier: String?
    ) -> ExecutionPlanControlTokensSummary {
        let directory = URL(fileURLWithPath: sourcePath)
        let catalog = ResolvedControlTokenCatalog.resolve(
            modelDirectory: directory,
            profileName: nil,
            modelType: modelType,
            modelID: modelIdentifier
        )
        return ExecutionPlanControlTokensSummary(
            family: catalog.activeFamily.rawValue,
            tokenCount: catalog.entries.count,
            staticTokenCount: catalog.staticTokenCount,
            dynamicDiscoveredCount: catalog.dynamicTokenCount,
            supportsFIM: catalog.fimTriplet != nil,
            fimTriplet: catalog.fimTriplet,
            reasoningMode: catalog.reasoningMode
        )
    }

    public func formatLine() -> String {
        let fimLabel = supportsFIM ? "yes" : "no"
        return "ControlTokens: family=\(family) tokens=\(tokenCount) "
            + "(static=\(staticTokenCount), dynamic=\(dynamicDiscoveredCount)) "
            + "fim=\(fimLabel) reasoning=\(reasoningMode)"
    }
}

enum ExecutionPlanJSONSchema {
    static func render() -> String {
        let root: [String: TopologyConfigValue] = [
            "$schema": .string("https://json-schema.org/draft/2020-12/schema"),
            "$id": .string("https://basalt.local/schemas/execution-plan-manifest/1.0.0.json"),
            "title": .string("ExecutionPlanManifest"),
            "type": .string("object"),
            "additionalProperties": .bool(false),
            "required": .array([
                .string("schema_version"), .string("model"), .string("kernels"),
                .string("uma"), .string("quantization"), .string("speculative"), .string("performance"),
                .string("control_tokens"), .string("native_kernel_status"),
            ]),
            "properties": .object([
                "schema_version": .object(["type": .string("string"), "const": .string(ExecutionPlanManifest.currentSchemaVersion)]),
                "model": objectSchema(["model_identifier", "checkpoint_path", "architecture_family", "resolution_mode", "layer_count", "d_model", "confidence", "unmapped_tensor_count", "total_parameters", "active_parameters"]),
                "kernels": objectSchema(["gated_delta_fast_path", "quantized_gemm_modes", "macaq_descriptor_count", "flat_quant_descriptor_count", "lir_quant_descriptor_count", "active_kernels"]),
                "uma": objectSchema(["chip_model", "platform", "available_bytes", "gamma", "gamma_budget_bytes", "ceiling_bytes", "weights_bytes", "tiered_kv_l0_bytes", "tiered_kv_l1_bytes", "tiered_kv_l2_bytes", "activations_bytes", "scratch_bytes", "total_required_bytes", "fits", "fit_verdict"]),
                "quantization": objectSchema(["primary_scheme", "effective_weight_bits", "mean_estimated_sqnr_db", "min_estimated_sqnr_db", "bit_budget_compliant", "layers"]),
                "speculative": objectSchema(["draft_head_detected", "spec_tr_ot_compatible", "eagle3_compatible", "compatible_tap_layers", "supported_methods"]),
                "performance": objectSchema(["prompt_tokens", "memory_bandwidth_gbs", "peak_compute_tflops", "prefill_ms", "itl_ms_per_token", "decode_tok_per_sec", "prefill_regime"]),
                "control_tokens": objectSchema(["family", "token_count", "static_token_count", "dynamic_discovered_count", "supports_fim", "reasoning_mode"]),
                "native_kernel_status": objectSchema(["metal_backend_active", "active_backend", "device_name", "gpu_architecture", "fused_sdpa_hits", "unfused_sdpa_fallbacks", "fused_sdpa_hit_rate", "custom_kernel_hits", "custom_kernel_fallbacks", "all_critical_kernels_native", "silent_fallback_detected", "warnings", "kernels"]),
            ]),
        ]
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data = (try? encoder.encode(root)) ?? Data("{}".utf8)
        return String(decoding: data, as: UTF8.self)
    }

    private static func objectSchema(_ requiredKeys: [String]) -> TopologyConfigValue {
        .object(["type": .string("object"), "required": .array(requiredKeys.map(TopologyConfigValue.string))])
    }
}

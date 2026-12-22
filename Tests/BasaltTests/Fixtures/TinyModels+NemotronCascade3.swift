import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
@testable import BasaltInference

extension TinyModel {
    static let cascade3Pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"

    static func nemotronCascade3Config(
        eosTokenIdsJSON: String = "11",
        pattern: String = "ME*E",
        nRoutedExperts: Int = 8,
        expertWidth: Int = 32,
        extraJSON: String = ""
    ) -> String {
        let extra = extraJSON.isEmpty ? "" : "\(extraJSON), "
        return """
            {\(extra)"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h",
             "dtype": "float32", "torch_dtype": "bfloat16", "eos_token_id": \(eosTokenIdsJSON),
             "vocab_size": 256, "hidden_size": 64, "num_hidden_layers": \(pattern.count),
             "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
             "mamba_num_heads": 4, "mamba_head_dim": 16, "ssm_state_size": 16,
             "conv_kernel": 4, "n_groups": 2, "intermediate_size": 128,
             "moe_intermediate_size": \(expertWidth), "moe_shared_expert_intermediate_size": 64,
             "n_routed_experts": \(nRoutedExperts), "num_experts_per_tok": 2, "n_shared_experts": 1,
             "n_group": 1, "topk_group": 1, "norm_topk_prob": true, "routed_scaling_factor": 2.5,
             "mlp_hidden_act": "relu2", "rescale_prenorm_residual": true,
             "max_position_embeddings": 1048576, "hybrid_override_pattern": "\(pattern)",
             "layer_norm_epsilon": 1e-5, "tie_word_embeddings": true}
            """
    }

    static func makeNemotronCascade3(
        seed: UInt64 = 16850,
        eosTokenIdsJSON: String = "11",
        pattern: String = "ME*E",
        nRoutedExperts: Int = 8,
        expertWidth: Int = 32,
        extraJSON: String = ""
    ) throws -> NemotronLightningModel {
        let cfg = nemotronCascade3Config(
            eosTokenIdsJSON: eosTokenIdsJSON,
            pattern: pattern,
            nRoutedExperts: nRoutedExperts,
            expertWidth: expertWidth,
            extraJSON: extraJSON
        )
        let model = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            try NemotronLightningModel(configurationData: Data(cfg.utf8))
        }
        eval(model)
        return model
    }
}

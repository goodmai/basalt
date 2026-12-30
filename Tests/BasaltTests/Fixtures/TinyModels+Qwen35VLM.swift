import Foundation
import MLX
import MLXLMCommon
import MLXVLM

extension TinyModel {
    static func makeQwen35VLMUntied() throws -> MLXVLM::Qwen35 {
        let json = """
        {"model_type": "qwen3_5",
         "text_config": {
           "model_type": "qwen3_5_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
           "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
           "linear_num_value_heads": 4, "linear_num_key_heads": 2,
           "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
           "full_attention_interval": 2, "rms_norm_eps": 1e-6, "vocab_size": 256,
           "partial_rotary_factor": 0.25, "tie_word_embeddings": false
         },
         "vision_config": {
           "model_type": "qwen3_5", "depth": 1, "hidden_size": 16, "intermediate_size": 32,
           "out_hidden_size": 64, "num_heads": 2, "patch_size": 2, "spatial_merge_size": 2,
           "temporal_patch_size": 2, "num_position_embeddings": 16
         }}
        """
        let cfg = try JSONDecoder.json5().decode(MLXVLM::Qwen35Configuration.self, from: Data(json.utf8))
        let vlm = withRandomState(MLXRandom.RandomState(seed: 501848)) { MLXVLM::Qwen35(cfg) }
        eval(vlm)
        return vlm
    }
}

import Foundation

extension TinyModel.Family {
    static let dory2Config = """
        {"model_type":"dory2","architectures":["Dory2ForCausalLM"],"vocab_size":256,
         "hidden_size":64,"intermediate_size":128,"hidden_act":"relu2",
         "num_hidden_layers":9,"n_input_layers":3,"n_recurrent_layers":3,"n_output_layers":3,
         "n_recurrent_loops":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
         "layer_types":["linear_attention","full_attention","mlp","linear_attention","full_attention","mlp","linear_attention","full_attention","mlp"],
         "linear_num_key_heads":2,"linear_key_head_dim":16,"linear_num_value_heads":4,"linear_value_head_dim":16,
         "linear_conv_kernel_dim":4,"linear_num_householder":3,
         "loop_conditioning_hidden_size":16,"loop_conditioning_max_loops":4,"loop_adapter_rank":16,
         "loop_input_mixing":true,"recurrent_kv_cache_mode":"per_loop",
         "rms_norm_eps":1e-5,"max_position_embeddings":1024,"tie_word_embeddings":false}
        """
}

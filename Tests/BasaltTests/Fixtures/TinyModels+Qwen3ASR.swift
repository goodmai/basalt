import Foundation

extension TinyModel.Family {
    static let qwen3ASRConfig = """
        {"model_type":"qwen3_asr","architectures":["Qwen3ASRForConditionalGeneration"],
         "audio_token_id":250,"audio_start_token_id":248,"audio_end_token_id":249,"timestamp_token_id":251,
         "audio_config":{"model_type":"qwen3_asr_encoder","num_mel_bins":16,"downsample_hidden_size":8,
          "d_model":32,"encoder_layers":2,"encoder_attention_heads":4,"encoder_ffn_dim":64,"output_dim":64,
          "n_window":4,"n_window_infer":16,"conv_chunksize":2,"max_source_positions":64,"activation_function":"gelu"},
         "text_config":{"model_type":"qwen3","vocab_size":256,"hidden_size":64,"intermediate_size":128,
          "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
          "rms_norm_eps":1e-6,"rope_theta":10000.0,"max_position_embeddings":1024,"attention_bias":false,
          "hidden_act":"silu","tie_word_embeddings":false,"eos_token_id":[255]}}
        """

    static let qwen3ForcedAlignerConfig = """
        {"model_type":"qwen3_asr","architectures":["Qwen3ASRForTokenClassification"],
         "audio_token_id":250,"audio_start_token_id":248,"audio_end_token_id":249,"timestamp_token_id":251,
         "timestamp_segment_time":80,"classify_num":32,
         "audio_config":{"model_type":"qwen3_asr_encoder","num_mel_bins":16,"downsample_hidden_size":8,
          "d_model":32,"encoder_layers":2,"encoder_attention_heads":4,"encoder_ffn_dim":64,"output_dim":64,
          "n_window":4,"n_window_infer":16,"conv_chunksize":2,"max_source_positions":64,"activation_function":"gelu"},
         "text_config":{"model_type":"qwen3","vocab_size":256,"hidden_size":64,"intermediate_size":128,
          "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
          "rms_norm_eps":1e-6,"rope_theta":10000.0,"max_position_embeddings":1024,"attention_bias":false,
          "hidden_act":"silu","tie_word_embeddings":false,"eos_token_id":[255]}}
        """
}

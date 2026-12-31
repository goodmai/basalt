import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

extension TinyModel.Family {
    static let qwenAudioJevConfig = """
        {"model_type":"qwen_audio_jev","architectures":["JevForAudioDecision"],"hidden_size":64,"max_choice_options":64,"max_score_levels":10,"ar_head_removed":true,"variant":"tiny","audio_token_id":250,"audio_config":{"input_size":16,"conv_dim":24,"encoder_dim":32,"num_blocks":2,"attention_heads":4,"kv_heads":2,"head_dim":16,"intermediate_size":64,"kernel_size":31,"conv_kernel_size":3,"block_causal_size":4,"adaptor_downsample_rate":2,"adaptor_num_layers":0,"adaptor_ffn_dim":48,"window_size":64,"rms_norm_eps":1e-6,"rope_theta":1000000.0},"text_config":{"model_type":"qwen3_5_text","hidden_size":64,"num_hidden_layers":4,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"full_attention_interval":4,"vocab_size":256,"rms_norm_eps":1e-6,"rope_theta":10000000.0,"partial_rotary_factor":0.25,"max_position_embeddings":512,"use_cache":false}}
        """

    static let qwenAudioJevFullTinyConfig = """
        {"model_type":"qwen_audio_jev","architectures":["JevForAudioDecision"],"hidden_size":64,"max_choice_options":64,"max_score_levels":10,"ar_head_removed":true,"audio_token_id":250,"audio_config":{"input_size":16,"encoder_dim":32,"num_blocks":2,"attention_heads":4,"kernel_size":31,"adaptor_downsample_rate":2,"adaptor_num_layers":2,"adaptor_ffn_dim":48,"adaptor_attention_heads":4,"window_size":64,"rope_theta":10000.0},"text_config":{"model_type":"qwen3_5_text","hidden_size":64,"num_hidden_layers":4,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"full_attention_interval":4,"vocab_size":256,"partial_rotary_factor":0.25,"use_cache":false}}
        """

    static let hfQwenAudioJevTinyConfig = """
        {"model_type":"qwen_audio_jev","architectures":["JevForAudioDecision"],"hidden_size":1024,"max_choice_options":64,"max_score_levels":10,"ar_head_removed":true,"variant":"tiny","audio_config":{"input_size":128,"conv_dim":1280,"encoder_dim":1536,"num_blocks":5,"attention_heads":16,"kv_heads":8,"head_dim":128,"intermediate_size":4608,"kernel_size":31,"block_causal_size":4,"adaptor_downsample_rate":4,"adaptor_num_layers":0,"adaptor_ffn_dim":2048,"window_size":6000,"rms_norm_eps":1e-6,"rope_theta":1000000.0},"text_config":{"model_type":"qwen3_5_text","hidden_size":1024,"num_hidden_layers":24,"intermediate_size":3584,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":16,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"full_attention_interval":4,"vocab_size":248320,"partial_rotary_factor":0.25,"use_cache":false}}
        """

    static let hfQwenAudioJevFullConfig = """
        {"model_type":"qwen_audio_jev","architectures":["JevForAudioDecision"],"hidden_size":2048,"max_choice_options":64,"max_score_levels":10,"ar_head_removed":true,"audio_config":{"input_size":128,"encoder_dim":1280,"num_blocks":32,"attention_heads":20,"kernel_size":31,"adaptor_downsample_rate":2,"adaptor_num_layers":2,"adaptor_ffn_dim":2048,"adaptor_attention_heads":8,"window_size":6000,"rope_theta":10000.0},"text_config":{"model_type":"qwen3_5_text","hidden_size":2048,"num_hidden_layers":24,"intermediate_size":6144,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"full_attention_interval":4,"vocab_size":248320,"partial_rotary_factor":0.25,"use_cache":false}}
        """
}

extension TinyModel {
    static func makeQwenAudioJev() throws -> QwenAudioJevModel {
        try #require(try make(.qwenAudioJev) as? QwenAudioJevModel)
    }

    static func makeQwenAudioJevFullVariant(seed: UInt64 = 1865) throws -> QwenAudioJevModel {
        let model = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let built = try QwenAudioJevModel(configurationData: Data(Family.qwenAudioJevFullTinyConfig.utf8))
            seedSpecialParameters(built, family: .qwenAudioJev)
            return built
        }
        try model.prepare()
        eval(model)
        return model
    }

    static func makeQwenAudioJevMel(frames: Int, bins: Int = 16, seed: UInt64 = 77) -> MLXArray {
        let mel = MLXRandom.normal([1, frames, bins], key: MLXRandom.key(seed)).asType(.float32) * Float(0.25)
        eval(mel)
        return mel
    }

    static func makeQwenAudioJevInputIds(
        length: Int,
        audioStart: Int,
        audioCount: Int,
        audioTokenId: Int32 = 250
    ) -> MLXArray {
        var ids = (0 ..< length).map { Int32(($0 * 7 + 5) % 240) }
        for offset in 0 ..< audioCount where audioStart + offset < length {
            ids[audioStart + offset] = audioTokenId
        }
        return MLXArray(ids, [1, length])
    }
}

import Foundation
import MLXLMCommon
@testable import BasaltInference

extension TinyModel.Family {
    var frontierModel: (any LanguageModel)? {
        get throws {
            let data = Data(config.utf8)
            return switch self {
            case .llama4: try Llama4Model(configurationData: data)
            case .kimiK2: try KimiK2Model(configurationData: data)
            case .frontierSparseMoE: try FrontierSparseMoEModel(configurationData: data)
            case .matformer: try MatFormerModel(configurationData: data)
            case .hnet: try HNetModel(configurationData: data)
            case .llada2Moe: try LLaDA2MoEModel(configurationData: data)
            case .gatedDeltaNet: try GatedDeltaNetStandaloneModel(configurationData: data)
            default: nil
            }
        }
    }

    var frontierConfig: String? {
        switch self {
        case .llama4: Llama4Model.tinyConfigJSON
        case .kimiK2: KimiK2Model.tinyConfigJSON
        case .frontierSparseMoE: FrontierSparseMoEModel.tinyConfigJSON
        case .matformer: #"{"model_type":"matformer","architectures":["MatFormerForCausalLM"],"hidden_size":64,"num_hidden_layers":2,"intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":256,"rms_norm_eps":1e-5,"rope_theta":10000.0,"tie_word_embeddings":false}"#
        case .hnet: #"{"model_type":"hnet","stages":1,"d_model":[16,24],"d_intermediate":[32,48],"arch_layout":["m1","T1","m1"],"num_heads":[2,2],"num_kv_heads":[2,2],"target_ratios":[2.0],"vocab_size":256,"is_byte_level":true}"#
        case .llada2Moe: #"{"model_type":"llada2_moe","architectures":["LLaDA2MoeModelLM"],"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"intermediate_size":128,"moe_intermediate_size":32,"num_experts":4,"num_experts_per_tok":2,"num_shared_experts":1,"first_k_dense_replace":1,"vocab_size":256,"rms_norm_eps":1e-5,"rope_theta":10000.0,"mask_token_id":255,"block_length":4}"#
        case .gatedDeltaNet: #"{"model_type":"gated_deltanet","architectures":["GatedDeltaNetForCausalLM"],"hidden_size":64,"num_hidden_layers":2,"num_heads":4,"head_dim":16,"expand_v":1.0,"intermediate_size":128,"conv_size":4,"vocab_size":256,"attn_layers":[1],"norm_eps":1e-5}"#
        default: nil
        }
    }
}

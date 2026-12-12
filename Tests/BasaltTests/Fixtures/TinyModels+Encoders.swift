import Foundation
import MLX
import MLXLMCommon
import MLXNN
@testable import BasaltCore
@testable import BasaltInference

extension TinyModel {
    enum EncoderFamily: String, CaseIterable, Sendable {
        case modernBert
        case modernBertMLM
        case dinov2
        case dinov2WithRegisters
        case dinov3
        case siglip2
        case siglip2Text

        var seed: UInt64 {
            switch self {
            case .modernBert: 12921
            case .modernBertMLM: 12922
            case .dinov2: 12923
            case .dinov2WithRegisters: 12924
            case .dinov3: 12925
            case .siglip2: 12926
            case .siglip2Text: 12927
            }
        }

        var configJSON: String {
            switch self {
            case .modernBert, .modernBertMLM:
                """
                {"model_type":"modernbert","vocab_size":64,"hidden_size":32,"intermediate_size":48,
                 "num_hidden_layers":4,"num_attention_heads":4,"max_position_embeddings":64,
                 "norm_eps":1e-5,"norm_bias":false,"global_attn_every_n_layers":3,"local_attention":4,
                 "global_rope_theta":160000.0,"local_rope_theta":10000.0,"attention_bias":false,
                 "mlp_bias":false,"classifier_bias":false,"classifier_pooling":"mean","decoder_bias":true,
                 "tie_word_embeddings":true,"pad_token_id":0,"mask_token_id":4}
                """
            case .dinov2:
                """
                {"model_type":"dinov2","hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,
                 "mlp_ratio":2,"hidden_act":"gelu","layer_norm_eps":1e-6,"layerscale_value":0.25,
                 "image_size":8,"patch_size":4,"num_channels":3,"qkv_bias":true,"use_swiglu_ffn":false,
                 "num_register_tokens":0}
                """
            case .dinov2WithRegisters:
                """
                {"model_type":"dinov2_with_registers","hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,
                 "mlp_ratio":4,"hidden_act":"gelu","layer_norm_eps":1e-6,"layerscale_value":0.25,
                 "image_size":8,"patch_size":4,"num_channels":3,"qkv_bias":true,"use_swiglu_ffn":true,
                 "num_register_tokens":2}
                """
            case .dinov3:
                """
                {"model_type":"dinov3_vit","hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,
                 "num_attention_heads":2,"num_channels":3,"image_size":8,"patch_size":4,"hidden_act":"gelu",
                 "layer_norm_eps":1e-5,"layerscale_value":0.25,"num_register_tokens":2,"rope_theta":100.0,
                 "query_bias":true,"key_bias":false,"value_bias":true,"proj_bias":true,"mlp_bias":true,
                 "use_gated_mlp":true}
                """
            case .siglip2:
                """
                {"model_type":"siglip2",
                 "vision_config":{"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,
                  "num_attention_heads":4,"num_channels":3,"image_size":8,"patch_size":4,
                  "hidden_act":"gelu_pytorch_tanh","layer_norm_eps":1e-6,"num_patches":4},
                 "text_config":{"vocab_size":32,"hidden_size":16,"intermediate_size":32,
                  "num_hidden_layers":2,"num_attention_heads":4,"max_position_embeddings":8,
                  "hidden_act":"gelu_pytorch_tanh","layer_norm_eps":1e-6,"projection_size":16,
                  "pad_token_id":0,"eos_token_id":1}}
                """
            case .siglip2Text:
                """
                {"model_type":"siglip2_text_model","vocab_size":32,"hidden_size":16,"intermediate_size":32,
                 "num_hidden_layers":2,"num_attention_heads":4,"max_position_embeddings":8,
                 "hidden_act":"gelu_pytorch_tanh","layer_norm_eps":1e-6,"projection_size":16,
                 "pad_token_id":0,"eos_token_id":1}
                """
            }
        }

        func build(_ data: Data) throws -> any BaseLanguageModel {
            switch self {
            case .modernBert:
                return ModernBERTModel(try ModernBERTConfiguration.decode(from: data, path: "tiny-modernbert"), includeMLMHead: false)
            case .modernBertMLM:
                return ModernBERTModel(try ModernBERTConfiguration.decode(from: data, path: "tiny-modernbert-mlm"), includeMLMHead: true)
            case .dinov2, .dinov2WithRegisters:
                return DINOv2ViTModel(try DINOv2ViTConfiguration.decode(from: data, path: "tiny-dinov2"))
            case .dinov3:
                return DINOv3ViTModel(try VisionEmbeddingContainer.decodeDINOv3Config(data, path: "tiny-dinov3"))
            case .siglip2:
                let cfg = try SigLIP2Configuration.decode(from: data, path: "tiny-siglip2", kind: .siglip2)
                guard let text = cfg.text else {
                    throw BasaltError.modelConfigurationInvalid(path: "tiny-siglip2", reason: "missing text_config")
                }
                return SigLIP2Model(vision: cfg.vision, text: text)
            case .siglip2Text:
                return SigLIP2TextModel(try SigLIP2Configuration.decodeTextOnly(from: data, path: "tiny-siglip2-text"))
            }
        }
    }

    static func makeEncoder(_ family: EncoderFamily) throws -> any BaseLanguageModel {
        let model = try withRandomState(MLXRandom.RandomState(seed: family.seed)) {
            let created = try family.build(Data(family.configJSON.utf8))
            seedEncoderSpecialParams(created)
            return created
        }
        model.train(false)
        eval(model)
        return model
    }

    private static func seedEncoderSpecialParams(_ model: any BaseLanguageModel) {
        let suffixes = ["cls_token", "register_tokens", "position_embeddings", ".probe", ".lambda1", "logit_scale", "logit_bias", "decoder.bias"]
        let matching = model.parameters().flattened().filter { key, _ in
            suffixes.contains { key.hasSuffix($0) }
        }
        guard !matching.isEmpty else { return }
        let updates = matching.map { ($0.0, MLXRandom.normal($0.1.shape) * Float(0.2)) }
        model.update(parameters: ModuleParameters.unflattened(updates))
    }
}

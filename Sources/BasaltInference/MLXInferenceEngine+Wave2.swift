import BasaltCore
import Foundation
import MLXLMCommon

extension MLXInferenceEngine {
    static func resolveTurnToken(in tokenizer: any MLXLMCommon::Tokenizer) -> Int? {
        for piece in ["<|im_start|>", "<|start_header_id|>", "<start_of_turn>", "<|turn>", "<turn|>", "<s>"] {
            if let id = tokenizer.convertTokenToId(piece) {
                return id
            }
        }
        return nil
    }

    static func validateLoadedModel(_ model: any LanguageModel, modelPath: String) throws(BasaltError) {
        let family: String
        switch model {
        case is GigaChat35OmniModel: family = "gigachat3_5"
        case is GigaChat4Model: family = "gigachat4"
        case is GigaChatAudioModel: family = "gigachat_audio"
        case is KimiK2Model: family = "kimi_k2"
        case is BailingHybridModel: family = "bailing_hybrid"
        case is any LatentMLACacheModel: family = "deepseek_v3"
        default: return
        }
        do {
            try model.prepare()
        } catch {
            throw .modelConfigurationInvalid(path: modelPath, reason: "\(family) MLA projection validation failed: \(error.localizedDescription)")
        }
    }

    func startResidencyKeepAliveIfNeeded() async {
        if residencyKeepAlive == nil {
            let keepAlive = MetalResidencyKeepAlive()
            residencyKeepAlive = keepAlive
            await keepAlive.start()
        } else {
            await residencyKeepAlive?.recordActivity()
        }
    }

    func noteResidencyKeepAliveActivity() async {
        await residencyKeepAlive?.recordActivity()
    }

    func stopResidencyKeepAlive() async {
        let keepAlive = residencyKeepAlive
        residencyKeepAlive = nil
        await withTaskCancellationShield {
            await keepAlive?.stop()
        }
    }

    public func residencyKeepAliveTelemetry() async -> MetalKeepAliveTelemetry? {
        await residencyKeepAlive?.telemetry()
    }
}

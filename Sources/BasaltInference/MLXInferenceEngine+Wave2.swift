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
        guard let deepseek = model as? any LatentMLACacheModel else { return }
        do {
            try deepseek.prepare()
        } catch {
            throw .modelConfigurationInvalid(path: modelPath, reason: "deepseek_v3 MLA projection validation failed: \(error.localizedDescription)")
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

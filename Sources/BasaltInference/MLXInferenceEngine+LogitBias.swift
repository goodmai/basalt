import BasaltCore
import Foundation
import MLX
import MLXLMCommon

private final class LogitBiasVectorCache {
    var entry: (key: String, vocab: Int, array: MLXArray)?
}

struct LogitBiasProcessor: LogitProcessor {
    let bias: ValidatedLogitBias
    private let cache = LogitBiasVectorCache()

    init(bias: ValidatedLogitBias) {
        self.bias = bias
    }

    mutating func prompt(_ prompt: MLXArray) {}

    func process(logits: MLXArray) -> MLXArray {
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        guard vocab > 0 else { return logits }
        let biasVector = denseArray(vocabSize: vocab).asType(logits.dtype)
        return logits + biasVector
    }

    mutating func didSample(token: MLXArray) {}

    func denseArray(vocabSize: Int) -> MLXArray {
        if let existing = cache.entry, existing.key == bias.cacheKey, existing.vocab == vocabSize {
            return existing.array
        }
        let created = MLXArray(bias.denseVector(vocabSize: vocabSize))
        cache.entry = (bias.cacheKey, vocabSize, created)
        return created
    }
}

extension MLXInferenceEngine {
    static let engineCapabilitiesInfo: [String: String] = [
        "logit_bias": "1",
        "batch_mtp": "1",
        "deterministic": "1",
    ]

    func applyingLogitBias(
        _ request: GenerationRequest,
        to components: GenerationComponents
    ) -> GenerationComponents {
        guard let logitBias = request.logitBias else { return components }
        let existingFactory = components.logitProcessorFactory
        return GenerationComponents(
            logitProcessorFactory: {
                let biasProc = LogitBiasProcessor(bias: logitBias)
                guard let existing = existingFactory?() else { return biasProc }
                var chain = (existing as? LogitProcessorChain) ?? LogitProcessorChain(single: existing)
                chain.prepend(biasProc)
                return chain
            },
            parameterValidator: components.parameterValidator
        )
    }
}

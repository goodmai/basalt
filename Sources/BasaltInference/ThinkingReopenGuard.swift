import MLX
import MLXLMCommon

struct ThinkingReopenGuard: LogitProcessor {
    let opener: Int
    let closer: Int
    private var closed = MLXArray(false)

    init(opener: Int, closer: Int) {
        self.opener = opener
        self.closer = closer
    }

    mutating func prompt(_ prompt: MLXArray) {
        closed = MLXArray(false)
    }

    func process(logits: MLXArray) -> MLXArray {
        guard opener >= 0, opener < logits.dim(-1) else { return logits }
        let index = MLXArray([Int32(opener)]).reshaped(Array(repeating: 1, count: max(0, logits.ndim - 1)) + [1])
        let blocked = MLX.where(closed, MLXArray(-Float.infinity).asType(logits.dtype), takeAlong(logits, index, axis: -1))
        return putAlong(logits, index, values: blocked, axis: -1)
    }

    mutating func didSample(token: MLXArray) {
        closed = closed .|| (token .== MLXArray(Int32(closer))).any()
    }
}

extension GenerationComponents {
    func closingThinkingForTheTurn(_ reasoning: ReasoningConfig, tokenizer: any MLXLMCommon.Tokenizer) -> GenerationComponents {
        let opener = tokenizer.encode(text: reasoning.startDelimiter, addSpecialTokens: false)
        let closer = tokenizer.encode(text: reasoning.endDelimiter, addSpecialTokens: false)
        guard opener.count == 1, closer.count == 1 else { return self }
        let ids = (opener: opener[0], closer: closer[0])
        return appendingBasaltProcessor { ThinkingReopenGuard(opener: ids.opener, closer: ids.closer) as any LogitProcessor }
    }
}

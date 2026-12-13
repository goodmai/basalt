import Foundation
import MLX
import MLXLMCommon

package enum BasaltChunkedPrefill {
    package static func prefillAllButTail(
        model: any LanguageModel,
        input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> LMInput.Text {
        let stepSize = prefill.resolvedStepSize()
        let text = input.text
        let total = text.tokens.size
        guard total > stepSize else { return text }

        var processed = 0
        try withPreparedCache(cache, lengths: text.sequenceLengths) {
            var currentState = state
            processed = try prefill.forEachChunk(
                total: total,
                reserving: prefill.chunking == .remainder ? stepSize : 1
            ) { range in
                let chunk = text[.newAxis, range]
                let output = model(chunk, cache: cache.isEmpty ? nil : cache, state: currentState)
                currentState = output.state
                asyncEval(cache)
            }
            if processed > 0 {
                eval(cache)
            }
        }
        return text[processed...]
    }
}

import ArgumentParser
import BasaltCore
import BasaltInference

struct MarlinLoopedOptions: ParsableArguments {
    @Option(
        name: .customLong("marlin-loops"),
        help: "Marlin-4B parameter-free recurrent KV memory prefill loops in 1...16 (1 disables looping with stock parity)"
    )
    var loops: Int?

    @Option(
        name: .customLong("marlin-slots"),
        help: "Number of Marlin virtual KV memory prefix slots injected after BOS in 1...512 (default: 8)"
    )
    var virtualSlots: Int?

    @Option(
        name: .customLong("marlin-topk"),
        help: "Top-k manifold projection width for Marlin soft_decode_topk (default: 128)"
    )
    var topK: Int?

    @Option(
        name: .customLong("marlin-tau"),
        help: "Softmax temperature tau > 0 for Marlin soft_decode_topk projection (default: 1.0)"
    )
    var temperature: Float?

    @Option(
        name: .customLong("marlin-thinking-budget"),
        help: "Bounded thinking token budget for Marlin looped reasoning (default: 512)"
    )
    var thinkingBudget: Int?

    var isExplicit: Bool {
        loops != nil || virtualSlots != nil || topK != nil || temperature != nil || thinkingBudget != nil
    }

    func resolvedConfig() throws -> MarlinLoopedMemoryConfig? {
        guard isExplicit else { return nil }
        let softDecode = MarlinSoftDecodeOptions(
            topK: topK ?? MarlinModelPreset.defaultTopK,
            temperature: temperature ?? MarlinModelPreset.defaultTemperature,
            matchEmbeddingRMS: true
        )
        let candidate = MarlinLoopedMemoryConfig(
            loops: loops ?? 1,
            virtualSlots: virtualSlots ?? MarlinModelPreset.defaultVirtualSlots,
            softDecode: softDecode,
            bosCount: 1,
            boundedThinkingBudget: thinkingBudget ?? MarlinModelPreset.defaultBoundedThinkingBudget
        )
        do {
            return try candidate.validated()
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func validate(modeState: MarlinExecutionModeState = MarlinExecutionModeState()) throws {
        let resolved = try resolvedConfig()
        do {
            try modeState.validate(marlin: resolved)
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    func configure(_ configuration: inout EngineConfiguration) throws {
        configuration.marlinMemory = try resolvedConfig()
    }
}

import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("PHOTON P193-C launch and sampler parity (#1492, #228)")
struct W41PHOTONRepeatGuardProcessorTests {
    private static let enabled = #""scb_key_visibility_mode":"prompt_only_clamped","repeat_guard":{"enabled":true},"#

    private static func model(_ extra: String = enabled) throws -> PHOTONModel {
        try #require(TinyModel.make(.photon, adding: extra) as? PHOTONModel)
    }

    private static func options(tools: [ToolSpec]? = nil) -> LaunchOptions {
        LaunchOptions(params: GenerateParameters(temperature: 0), tools: tools)
    }

    @Test("An explicit stop list overrides turn defaults even after a configuration round trip")
    func configuredStops() throws {
        for stops: Set<Int>? in [nil, [], [1, 106], [42]] {
            let config = PHOTONRepeatGuardConfig.p193C(stopTokenIDs: stops)
            let data = try JSONEncoder().encode(config)
            let restored = try JSONDecoder().decode(PHOTONRepeatGuardConfig.self, from: data)
            #expect(restored == config)
            #expect(restored.forTurn(withTools: false).stopTokenIDs == (stops ?? [1, 106]))
            #expect(restored.forTurn(withTools: true).stopTokenIDs == (stops ?? [1, 49, 50, 106]))
        }
    }

    @Test("Prompt-only policy and greedy decoding are opt-in. Non-PHOTON requests stay unchanged")
    func launchEligibility() throws {
        let options = Self.options()
        let enabled = try Self.model()
        let defaultGuard = try Self.model("")
        let stock = try Self.model(#""repeat_guard":{"enabled":true},"#)
        #expect(enabled.scbKeyVisibilityMode == .promptOnlyClamped)
        #expect(stock.scbKeyVisibilityMode == .unrestrictedStock)
        for model: any LanguageModel in [defaultGuard, stock, try TinyModel.make(.qwen3Small)] {
            #expect(options.applyingPHOTONRepeatGuard(to: model).components.logitProcessorFactory == nil)
        }
        try stock.configureSCBKeyVisibilityMode(.promptOnlyClamped)
        #expect(options.applyingPHOTONRepeatGuard(to: stock).components.logitProcessorFactory != nil)
        var unsupported = options
        unsupported.params.temperature = 0.1
        #expect(unsupported.applyingPHOTONRepeatGuard(to: enabled).components.logitProcessorFactory == nil)
        unsupported = options
        unsupported.mtp = true
        #expect(unsupported.applyingPHOTONRepeatGuard(to: enabled).components.logitProcessorFactory == nil)
        unsupported = options
        unsupported.lookup.speculative = true
        #expect(unsupported.applyingPHOTONRepeatGuard(to: enabled).components.logitProcessorFactory == nil)
    }

    @Test("Sampling uses only committed tokens and copies history independently")
    func samplingAndCopies() throws {
        let model = try Self.model()
        let options = Self.options().applyingPHOTONRepeatGuard(to: model)
        let make = try #require(options.components.logitProcessorFactory)
        let processor = try #require(make() as? PHOTONRepeatGuardProcessor)
        processor.prompt(MLXArray(Array(repeating: Int32(120), count: 8)))
        #expect(processor.state.committedTokenCount == 0)
        for _ in 0 ..< 5 { processor.didSample(token: MLXArray(Int32(120))) }
        let fork = processor.copy()
        let fresh = try #require(make() as? PHOTONRepeatGuardProcessor)
        #expect(fresh.state.committedTokenCount == 0)
        #expect(fork !== processor && fork.state == processor.state)
        fork.didSample(token: MLXArray(Int32(121)))
        #expect(fork.state.committedTokens.last == 121)
        #expect(processor.state.committedTokenCount == 5)
        processor.prompt(MLXArray([Int32(1)]))
        #expect(processor.state.committedTokenCount == 0 && fork.state.committedTokenCount == 6)
    }

    @Test("Each tool stop must be eligible only during a tool turn", arguments: [49, 50])
    func toolStopEligibility(runner: Int) throws {
        let model = try Self.model()
        let prompt = MLXArray([Int32(3), 7, 11, 15]).reshaped(1, 4)
        let raw = model(prompt, cache: try model.newCache(parameters: nil))[0..., -1, 0...]
        var bias = Array(repeating: Float.zero, count: model.vocabularySize)
        bias[120] = 60
        bias[runner] = 30
        let logits = raw + MLXArray(bias).reshaped(1, model.vocabularySize)
        let stock = argMax(logits, axis: -1).item(Int.self)
        try #require(stock == 120)
        for tools: [ToolSpec]? in [nil, [], [["name": "lookup"]]] {
            let isTool = tools?.isEmpty == false
            let options = Self.options(tools: tools).applyingPHOTONRepeatGuard(to: model)
            let processor = try #require(options.components.makeProcessor(parameters: options.params) as? PHOTONRepeatGuardProcessor)
            processor.prompt(prompt)
            for _ in 0 ..< 5 {
                let sampled = argMax(processor.process(logits: logits), axis: -1)
                #expect(sampled.item(Int.self) == stock)
                processor.didSample(token: sampled)
            }
            let processed = processor.process(logits: logits)
            let sampled = argMax(processed, axis: -1)
            #expect(processor.state.committedTokenCount == 5)
            #expect(sampled.item(Int.self) == (isTool ? runner : stock))
            #expect(processor.state.telemetry.runnerStops == (isTool ? 1 : 0))
            processor.didSample(token: sampled)
            #expect(processor.state.committedTokens.last == (isTool ? runner : stock))
        }
    }

    @Test("The P193-C processor preserves logit bias and intervenes once on both PHOTON token iterators")
    func iteratorComposition() throws {
        let prompt = LMInput(tokens: MLXArray([Int32(3), 7, 11, 15]))
        var options = Self.options()
        options.params.maxTokens = 7
        options.components = GenerationComponents(logitProcessorFactory: {
            LogitBiasProcessor(bias: ValidatedLogitBias(entries: [
                LogitBiasEntry(tokenId: 120, bias: 60),
                LogitBiasEntry(tokenId: 121, bias: 30)
            ]))
        })
        let model = try Self.model()
        let guarded = options.applyingPHOTONRepeatGuard(to: model)
        var stock = try ProbedTokenIterator(
            input: prompt, model: model, parameters: options.params, components: options.components
        )
        let baseline = (0 ..< 7).compactMap { _ in stock.next() }
        try #require(baseline == Array(repeating: 120, count: 7))
        var standard = try ProbedTokenIterator(
            input: prompt, model: model, parameters: guarded.params, components: guarded.components
        )
        let emitted = (0 ..< 7).compactMap { _ in standard.next() }
        #expect(emitted == [120, 120, 120, 120, 120, 121, 120])
        var boosted = try PHOTONDecodeBoostTokenIterator(
            input: prompt, model: model, parameters: guarded.params, components: guarded.components
        )
        let other = (0 ..< 7).compactMap { _ in boosted.next() }
        #expect(other == emitted)
    }
}

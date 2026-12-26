import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltInference

@Suite("Last-row prefill runs Gemma 4's KV-shared layers on the last prompt row only, with the same tokens and cache (#939, #228)", .serialized)
struct Gemma4SharedLayerPrefillTests {
    static func prompt(_ count: Int) -> MLXArray {
        MLXArray((0 ..< count).map { Int32(($0 * 31 + 7) % 256) })
    }

    static func identical(_ a: [any KVCache], _ b: [any KVCache]) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { left, right in
            left.offset == right.offset && left.state.count == right.state.count
                && zip(left.state, right.state).allSatisfy { $0.shape == $1.shape && allClose($0, $1, rtol: 0, atol: 0).item(Bool.self) }
        }
    }

    @Test("On tiny Gemma 4 the last-row prefill hands back one logits row within 1e-4 of the full forward's last row and leaves the default prefill's cache")
    func lastRowPrefillTakesThePrunedPath() throws {
        let model = try TinyModel.make(.gemma4)
        let input = LMInput(tokens: Self.prompt(12))
        let parameters = GenerateParameters(temperature: 0)
        #expect(parameters.lastRowPrefill.prefill.lastRowLogitsOnly && !parameters.prefill.lastRowLogitsOnly)

        let fullCache = try model.newCache(parameters: nil)
        guard case .tokens(let tail) = try model.prepare(input, cache: fullCache, state: nil, prefill: parameters.prefill) else {
            Issue.record("The default prefill leaves the prompt to the iterator")
            return
        }
        let full = model(tail.tokens[.newAxis], cache: fullCache)

        let prunedCache = try model.newCache(parameters: nil)
        guard case .logits(let pruned) = try model.prepare(input, cache: prunedCache, state: nil, prefill: parameters.lastRowPrefill.prefill) else {
            Issue.record("The last-row prefill runs the tail forward inside prepare")
            return
        }
        eval(full, pruned.logits)

        #expect(full.dim(1) == 12)
        #expect(pruned.logits.dim(1) == 1)
        #expect(abs(pruned.logits[0..., -1, 0...].asType(.float32) - full[0..., -1, 0...].asType(.float32)).max().item(Float.self) < 1e-4)
        #expect(Self.identical(fullCache, prunedCache))
    }

    @Test("Greedy tokens with the last-row prefill equal the full prefill's on the MLXLLM text model and the MLXVLM unified backbone, for a prompt in one forward and one prefilled in chunks",
          arguments: [(TinyModel.Family.gemma4, 12, 512), (.gemma4, 40, 16), (.gemma4Unified, 12, 512), (.gemma4Unified, 40, 16)])
    func greedyTokensMatch(family: TinyModel.Family, promptTokens: Int, stepSize: Int) throws {
        let model = try TinyModel.make(family)
        var parameters = GenerateParameters(maxTokens: 12, temperature: 0)
        parameters.prefill = PrefillParameters(stepSize: stepSize, chunking: .remainder)
        func greedy(_ parameters: GenerateParameters) throws -> [Int] {
            Array(try TokenIterator(
                input: LMInput(tokens: Self.prompt(promptTokens)), model: model, cache: try model.newCache(parameters: nil), parameters: parameters))
        }
        let full = try greedy(parameters)
        #expect(full.count == 12)
        #expect(try greedy(parameters.lastRowPrefill) == full)
    }

    @Test("PromptLookupTokenIterator with lastRowPrefill matches stock TokenIterator greedy tokens on tiny Gemma 4 and Gemma 4 Unified",
          arguments: [TinyModel.Family.gemma4, TinyModel.Family.gemma4Unified])
    func promptLookupLastRowPrefillMatchesStock(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let ids = (0 ..< 48).map { ($0 * 31 + 7) % 256 }
        let input = LMInput(tokens: MLXArray(ids.map(Int32.init)))
        var params = GenerateParameters(maxTokens: 10, temperature: 0)
        params.prefill = PrefillParameters(stepSize: 16, chunking: .remainder)
        let stock = Array(try TokenIterator(input: input, model: model, cache: try model.newCache(parameters: nil), parameters: params))
        var iterator = try PromptLookupTokenIterator(
            prompt: PromptLookupTokenIterator.Prompt(input: input, history: ids),
            model: model,
            cache: try model.newCache(parameters: nil),
            decoding: DecodingSettings(processor: nil, parameters: params.lastRowPrefill, forwardProbe: nil),
            lookup: LookupOptions(speculative: true))
        var lookup: [Int] = []
        while let token = iterator.next() { lookup.append(token) }
        #expect(lookup == stock)
    }
}

private final class Gemma4NoopProbe: ForwardProbe {
    var observedLayers = 0
    func residual(layer _: Int, _ hidden: MLXArray) -> MLXArray {
        observedLayers += 1
        return hidden
    }
    func attentionWeights(layer _: Int, _: MLXArray) {}
    func wantsAttention(layer _: Int) -> Bool { false }
    func headMask(layer _: Int) -> MLXArray? { nil }
    func routerLogits(layer _: Int, _: MLXArray) {}
    func expertMask(layer _: Int) -> MLXArray? { nil }
}

@Suite("Gemma 4 Zero-Shared-Layer Scoped Last-Row Prefill Parity (#228)", .serialized)
struct Gemma4ZeroSharedLastRowPrefillTests {
    private static func makeZeroSharedUnified(
        seed: UInt64 = 2812, quantize4Bit: Bool = false, tieWordEmbeddings: Bool = true
    ) throws -> Gemma4Unified {
        let json = """
            {"model_type": "gemma4_unified", "vocab_size": 256, "image_token_id": 255, "audio_token_id": 254, "video_token_id": 253,
             "boa_token_id": 252, "eoa_token_index": 251,
             "text_config": {"model_type": "gemma4_unified_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
              "num_attention_heads": 4, "num_key_value_heads": 2, "num_global_key_value_heads": 1, "head_dim": 16, "global_head_dim": 32,
              "num_kv_shared_layers": 0, "hidden_size_per_layer_input": 0, "vocab_size": 256,
              "sliding_window": 32, "sliding_window_pattern": 2, "attention_k_eq_v": true, "use_double_wide_mlp": false,
              "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
              "tie_word_embeddings": \(tieWordEmbeddings ? "true" : "false")},
             "vision_config": null, "audio_config": null}
            """
        let model = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            Gemma4Unified(try JSONDecoder.json5().decode(Gemma4UnifiedConfiguration.self, from: Data(json.utf8)))
        }
        if quantize4Bit {
            quantize(model: model, groupSize: 32, bits: 4, mode: .affine)
        }
        model.train(false)
        eval(model)
        return model
    }

    private static func assertScopedParity(label: String, model: any LanguageModel, tol: Float) throws {
        let input = LMInput(tokens: Gemma4SharedLayerPrefillTests.prompt(12))
        var parameters = GenerateParameters(temperature: 0)
        parameters.prefill = PrefillParameters(chunking: .unchunked)
        let root = model as Module
        let origNamed = root.namedModules()
        let origHead = try #require(
            origNamed.first { $0.0 == "language_model.lm_head" || $0.0 == "lm_head" }?.1
                ?? origNamed.first { $0.0 == "language_model.model.embed_tokens" || $0.0 == "model.embed_tokens" }?.1)
        let fullCache = try model.newCache(parameters: nil)
        #expect(Gemma4LastRowPrefillHead.needsScopedHead(model: model, cacheCount: fullCache.count), "\(label)")

        let fullLogits: MLXArray
        switch try model.prepare(input, cache: fullCache, state: nil, prefill: parameters.prefill) {
        case .tokens(let tail): fullLogits = model(tail.tokens[.newAxis], cache: fullCache)
        case .logits(let out): fullLogits = out.logits
        }

        let scopedCache = try model.newCache(parameters: nil)
        let scopedPrepared = try Gemma4LastRowPrefillHead.withScopedHead(
            model: model, cacheCount: scopedCache.count, prefill: parameters.lastRowPrefill.prefill, probe: nil
        ) {
            try model.prepare(input, cache: scopedCache, state: nil, prefill: parameters.lastRowPrefill.prefill)
        }
        guard case .logits(let scopedOut) = scopedPrepared else {
            Issue.record("\(label): expected .logits from lastRowPrefill prepare")
            return
        }
        eval(fullLogits, scopedOut.logits)
        #expect(fullLogits.dim(1) == 12, "\(label) full prefill rows")
        #expect(scopedOut.logits.dim(1) == 1, "\(label) scoped last-row prefill rows")
        let gap = abs(scopedOut.logits[0..., -1, 0...].asType(.float32) - fullLogits[0..., -1, 0...].asType(.float32)).max().item(Float.self)
        #expect(gap < tol, "\(label) last-row logits drift \(gap)")
        #expect(Gemma4SharedLayerPrefillTests.identical(fullCache, scopedCache), "\(label) KV cache drift")

        let restoredNamed = root.namedModules()
        let restoredHead = try #require(
            restoredNamed.first { $0.0 == "language_model.lm_head" || $0.0 == "lm_head" }?.1
                ?? restoredNamed.first { $0.0 == "language_model.model.embed_tokens" || $0.0 == "model.embed_tokens" }?.1)
        #expect(restoredHead === origHead, "\(label) output head must be restored identically")

        let verifyOut = model(Gemma4SharedLayerPrefillTests.prompt(4)[.newAxis], cache: scopedCache)
        eval(verifyOut)
        #expect(verifyOut.dim(1) == 4, "\(label) post-prefill multi-row verify must keep all rows")

        let probe = Gemma4NoopProbe()
        let probeCache = try model.newCache(parameters: nil)
        let probePrepared = try Gemma4LastRowPrefillHead.withScopedHead(
            model: model, cacheCount: probeCache.count, prefill: parameters.lastRowPrefill.prefill, probe: probe
        ) {
            try withBasaltForwardProbe(probe) {
                try model.prepare(input, cache: probeCache, state: nil, prefill: parameters.lastRowPrefill.prefill)
            }
        }
        if case .logits(let probeOut) = probePrepared {
            eval(probeOut.logits)
            #expect(probeOut.logits.dim(1) == 12, "\(label) probed prefill must keep full rows")
        }
        #expect(probe.observedLayers > 0)
    }

    @Test("Scoped last-row head prunes output projection on num_kv_shared_layers == 0 Gemma 4 variants, matches last-row logits and cache, restores module identity, and respects probes (#228)")
    func scopedLastRowHeadParityAndRestore() throws {
        let shared = try TinyModel.make(.gemma4)
        let sharedUnified = try TinyModel.make(.gemma4Unified)
        #expect(!Gemma4LastRowPrefillHead.needsScopedHead(model: shared, cacheCount: try shared.newCache(parameters: nil).count))
        #expect(!Gemma4LastRowPrefillHead.needsScopedHead(model: sharedUnified, cacheCount: try sharedUnified.newCache(parameters: nil).count))

        let models: [(String, any LanguageModel, Float)] = [
            ("gemma4Unified_float", try Self.makeZeroSharedUnified(seed: 2812, quantize4Bit: false), 1e-4),
            ("gemma4Unified_q4", try Self.makeZeroSharedUnified(seed: 2813, quantize4Bit: true), 1e-3),
            ("gemma4Unified_untied", try Self.makeZeroSharedUnified(seed: 2815, quantize4Bit: false, tieWordEmbeddings: false), 1e-4),
            ("gemma4KEqV", try TinyModel.make(.gemma4KEqV), 1e-4),
            ("gemma4Vision", try TinyModel.make(.gemma4Vision), 1e-4),
        ]
        for (label, model, tol) in models {
            try Self.assertScopedParity(label: label, model: model, tol: tol)
        }
    }

    @Test("ProbedTokenIterator and PromptLookupTokenIterator with lastRowPrefill match stock TokenIterator greedy tokens on zero-shared Gemma 4 Unified",
          arguments: [(12, 512, false), (40, 16, false), (12, 512, true)])
    func iteratorParityOnZeroSharedGemma4Unified(spec: (Int, Int, Bool)) throws {
        let (promptTokens, stepSize, quantize4Bit) = spec
        let model = try Self.makeZeroSharedUnified(seed: 2814, quantize4Bit: quantize4Bit)
        let ids = (0 ..< promptTokens).map { ($0 * 31 + 7) % 256 }
        let input = LMInput(tokens: MLXArray(ids.map(Int32.init)))
        var params = GenerateParameters(maxTokens: 10, temperature: 0)
        params.prefill = PrefillParameters(stepSize: stepSize, chunking: .remainder)

        let stock = Array(try TokenIterator(
            input: input, model: model, cache: try model.newCache(parameters: nil), parameters: params))
        var probed = try ProbedTokenIterator(
            input: input, model: model, cache: try model.newCache(parameters: nil), parameters: params.lastRowPrefill)
        var probedTokens: [Int] = []
        while let tok = probed.next() { probedTokens.append(tok) }

        var lookup = try PromptLookupTokenIterator(
            prompt: PromptLookupTokenIterator.Prompt(input: input, history: ids),
            model: model,
            cache: try model.newCache(parameters: nil),
            decoding: DecodingSettings(processor: nil, parameters: params.lastRowPrefill, forwardProbe: nil),
            lookup: LookupOptions(speculative: true))
        var lookupTokens: [Int] = []
        while let tok = lookup.next() { lookupTokens.append(tok) }

        #expect(stock.count == 10)
        #expect(probedTokens == stock)
        #expect(lookupTokens == stock)
    }
}

extension Gemma4ZeroSharedLastRowPrefillTests {
    private enum ScopedProbeError: Error { case intentional }

    @Test("Gemma4LastRowPrefillHead leaves original training and trainable parameter state unchanged on both success and throw")
    func scopedHeadPreservesOriginalTrainingAndFreezeState() throws {
        let cases: [(String, any LanguageModel, String)] = [
            ("tied", try Self.makeZeroSharedUnified(seed: 2821, quantize4Bit: false, tieWordEmbeddings: true), "language_model.model.embed_tokens"),
            ("untied", try Self.makeZeroSharedUnified(seed: 2822, quantize4Bit: false, tieWordEmbeddings: false), "language_model.lm_head"),
        ]
        let prefill = GenerateParameters(temperature: 0).lastRowPrefill.prefill
        for (label, model, headPath) in cases {
            let root = model as Module
            let head = try #require(root.namedModules().first { $0.0 == headPath }?.1)
            head.unfreeze(recursive: true)
            head.train(true)
            let beforeTrainable = Set(head.trainableParameters().flattened().map(\.0))
            #expect(head.training && !beforeTrainable.isEmpty, "\(label) setup")
            let cacheCount = try model.newCache(parameters: nil).count

            _ = Gemma4LastRowPrefillHead.withScopedHead(model: model, cacheCount: cacheCount, prefill: prefill, probe: nil) { 1 }
            #expect(head.training, "\(label) training mutated on success")
            #expect(Set(head.trainableParameters().flattened().map(\.0)) == beforeTrainable, "\(label) frozen on success")

            #expect(throws: ScopedProbeError.self) {
                try Gemma4LastRowPrefillHead.withScopedHead(model: model, cacheCount: cacheCount, prefill: prefill, probe: nil) {
                    throw ScopedProbeError.intentional
                }
            }
            #expect(head.training, "\(label) training mutated on throw")
            #expect(Set(head.trainableParameters().flattened().map(\.0)) == beforeTrainable, "\(label) frozen on throw")
        }
    }
}

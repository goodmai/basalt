import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("PHOTON Ultra-Fast Stack Audit (#1421)")
struct PHOTONUltraFastStackAuditTests {
    private static func makeVariant(
        chunkFactors: [Int] = [4, 2],
        mode: PHOTONDecodingMode = .hierGen,
        tieWordEmbeddings: Bool = false,
        quantizeBits: Int? = 4
    ) throws -> PHOTONModel {
        let base = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        var cfg = base.configuration
        cfg.chunkFactors = chunkFactors
        cfg.decodingMode = mode
        cfg.tieWordEmbeddings = tieWordEmbeddings
        cfg.encoderEmbedDim = cfg.hiddenDim
        cfg.chunkerType = .linear
        let model = PHOTONModel(cfg)
        if let bits = quantizeBits {
            MLXNN.quantize(model: model, groupSize: 32, bits: bits)
        }
        model.train(false)
        return model
    }

    private static func makeCodecPlan(codec: VocabCodec, vocabSize: Int) -> VocabCodecPlan {
        VocabCodecCore.buildPlan(codec: codec, vocabSize: vocabSize, specialTokenIDs: [0, 1]) { id in
            switch codec {
            case .full:
                return "t\(id)"
            case .latin:
                return id.isMultiple(of: 3) ? "t\(id)" : "\u{4E00}"
            case .latinCyrillic:
                if id.isMultiple(of: 3) { return "t\(id)" }
                if id.isMultiple(of: 5) { return "\u{0410}\(id)" }
                return "\u{4E00}"
            }
        }
    }

    private static func drain<T: TokenIteratorProtocol>(_ iterator: inout T, limit: Int) -> [Int] {
        var tokens: [Int] = []
        tokens.reserveCapacity(limit)
        for _ in 0 ..< limit {
            guard let tok = iterator.next() else { break }
            tokens.append(tok)
        }
        return tokens
    }

    @Test(
        "DFlash-4 composes with opt-in VocabCodec and fused top-2 argmax with exact greedy parity",
        arguments: [VocabCodec.full, .latin, .latinCyrillic], [PHOTONDecodingMode.hierGen, .recGen]
    )
    func dflash4VocabCodecAndFusedTop2Parity(codec: VocabCodec, mode: PHOTONDecodingMode) throws {
        let model = try Self.makeVariant(chunkFactors: [4, 2], mode: mode, tieWordEmbeddings: false, quantizeBits: 4)
        let plan: VocabCodecPlan? = codec == .full ? nil : Self.makeCodecPlan(codec: codec, vocabSize: model.vocabularySize)
        let prompt = [1, 3, 5, 7, 9, 11, 13, 15]

        let baselineConfig = PHOTONUltraFastConfig(vocabCodec: codec, useFusedTop2Argmax: false, enableDFlash4: false)
        let baselineEval = try PHOTONUltraFastEvaluator(model: model, config: baselineConfig, vocabPlan: plan)
        let expected = try baselineEval.generateGreedy(promptTokens: prompt, maxTokens: 12, mode: mode)

        let ultraConfig = PHOTONUltraFastConfig(vocabCodec: codec, useFusedTop2Argmax: true, enableDFlash4: true)
        let ultraEval = try PHOTONUltraFastEvaluator(model: model, config: ultraConfig, vocabPlan: plan)
        let actual = try ultraEval.generateGreedy(promptTokens: prompt, maxTokens: 12, mode: mode)

        #expect(actual == expected)
        #expect(actual.count == 12)
        if let plan {
            let kept = Set(plan.keptTokenIDs)
            #expect(actual.allSatisfy { kept.contains($0) })
        }
        let telemetry = ultraEval.telemetry()
        #expect(telemetry.vocabCodec == codec)
        #expect(telemetry.dflashChunksAttempted > 0)
        #expect(telemetry.dflashDraftedTokens > 0)
        if Device.defaultDevice() == .gpu {
            #expect(telemetry.fusedTop2Calls > 0)
        }
    }

    @Test("Unanchored stepDFlash4Chunk honors VocabCodec slicing and fused top-2 argmax")
    func unanchoredDFlash4RespectsVocabCodecAndFusedTop2() throws {
        let model = try Self.makeVariant(chunkFactors: [4, 2], mode: .hierGen, tieWordEmbeddings: true, quantizeBits: 4)
        let plan = Self.makeCodecPlan(codec: .latin, vocabSize: model.vocabularySize)
        let kept = Set(plan.keptTokenIDs)
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8]

        let baselineConfig = PHOTONUltraFastConfig(vocabCodec: .latin, useFusedTop2Argmax: false, enableDFlash4: false)
        let baselineEval = try PHOTONUltraFastEvaluator(model: model, config: baselineConfig, vocabPlan: plan)
        let expected = try baselineEval.generateGreedy(promptTokens: prompt, maxTokens: 5, mode: .hierGen)

        let ultraConfig = PHOTONUltraFastConfig(vocabCodec: .latin, useFusedTop2Argmax: true, enableDFlash4: true)
        let ultraEval = try PHOTONUltraFastEvaluator(model: model, config: ultraConfig, vocabPlan: plan)
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        _ = model.forward(MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count), cache: caches, mode: .hierGen)

        let step = ultraEval.stepDFlash4Chunk(anchorToken: nil, caches: caches, mode: .hierGen, completeBoundary: true)
        #expect(step.draftedCount == 4)
        #expect(!step.emittedTokens.isEmpty)
        #expect(step.emittedTokens.allSatisfy { kept.contains($0) })
        #expect(step.emittedTokens[0] == expected[0])
        if let next = step.nextPendingToken {
            #expect(kept.contains(next))
        }
        if Device.defaultDevice() == .gpu {
            #expect(ultraEval.telemetry().fusedTop2Calls >= 2)
        }
    }
}

extension PHOTONUltraFastStackAuditTests {
    @Test("Evaluator validates VocabCodecPlan mismatches, NaN temperatures, and threads explicit prefill mode")
    func configPlanValidationAndPrefillModeThreading() throws {
        let model = try Self.makeVariant(chunkFactors: [4, 2], mode: .recGen, tieWordEmbeddings: false, quantizeBits: 4)
        let latinPlan = Self.makeCodecPlan(codec: .latin, vocabSize: model.vocabularySize)
        let wrongVocabPlan = Self.makeCodecPlan(codec: .latin, vocabSize: model.vocabularySize / 2)

        #expect(throws: BasaltError.self) {
            _ = try PHOTONUltraFastEvaluator(
                model: model,
                config: PHOTONUltraFastConfig(vocabCodec: .full),
                vocabPlan: latinPlan
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUltraFastEvaluator(
                model: model,
                config: PHOTONUltraFastConfig(vocabCodec: .latinCyrillic),
                vocabPlan: latinPlan
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUltraFastEvaluator(
                model: model,
                config: PHOTONUltraFastConfig(vocabCodec: .latin),
                vocabPlan: wrongVocabPlan
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONUltraFastEvaluator(
                model: model,
                config: PHOTONUltraFastConfig(vocabCodec: .latin),
                vocabPlan: nil
            )
        }

        let nanCfg = PHOTONUltraFastConfig(
            vocabCodec: .full,
            useFusedTop2Argmax: true,
            lowTempThreshold: .nan,
            enableDFlash4: false,
            useVectorizedHierGenPrefill: false
        )
        #expect(nanCfg.lowTempThreshold == 0)
        let evaluator = try PHOTONUltraFastEvaluator(model: model, config: nanCfg)
        let hidden = MLXRandom.normal([1, 1, model.configuration.hiddenDim]) * 0.25
        #expect(!evaluator.canUseFusedTop2(for: hidden, temperature: .nan))
        #expect(evaluator.selectGreedyTokens(hidden: hidden, temperature: .nan) == nil)

        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        let text = LMInput.Text(tokens: MLXArray([Int32(1), 2, 3, 4, 5, 6, 7, 8, 9]))
        _ = try evaluator.prefill(text: text, caches: caches, mode: .hierGen)
        #expect(caches[0].encoderReleased == false)
    }
}

extension PHOTONUltraFastStackAuditTests {
    @Test("PHOTONDecodeBoostOptions decodes legacy JSON and wires fused top-2 into PHOTONDecodeBoostTokenIterator")
    func decodeBoostOptionsAndFusedTop2IteratorParity() throws {
        let legacyJSON = Data("{\"lmHeadShortlistSize\":64,\"parallelL0\":\"verify\",\"trunkQuant\":\"none\"}".utf8)
        let decoded = try JSONDecoder().decode(PHOTONDecodeBoostOptions.self, from: legacyJSON)
        #expect(decoded.lmHeadShortlistSize == 64)
        #expect(decoded.parallelL0 == .verify)
        #expect(decoded.useFusedTop2Argmax == false)
        #expect(PHOTONDecodeBoostOptions.disabled.isActive == false)
        #expect(PHOTONDecodeBoostOptions.disabled.requiresCustomIterator == false)

        let fusedOnly = PHOTONDecodeBoostOptions(useFusedTop2Argmax: true)
        #expect(fusedOnly.isActive)
        #expect(fusedOnly.requiresCustomIterator)

        for tieEmbeddings in [false, true] {
            let model = try Self.makeVariant(
                chunkFactors: [4, 2],
                mode: .hierGen,
                tieWordEmbeddings: tieEmbeddings,
                quantizeBits: 4
            )
            let prompt = LMInput(tokens: MLXArray([Int32(1), 3, 5, 7, 9, 11]))
            let params = GenerateParameters(maxTokens: 10, temperature: 0)

            var baseline = try ProbedTokenIterator(input: prompt, model: model, parameters: params)
            let expected = Self.drain(&baseline, limit: 10)

            try model.installDecodeBoost(PHOTONDecodeBoostOptions(useFusedTop2Argmax: true))
            var boosted = try PHOTONDecodeBoostTokenIterator(input: prompt, model: model, parameters: params)
            let actual = Self.drain(&boosted, limit: 10)

            #expect(actual == expected)
            if Device.defaultDevice() == .gpu {
                #expect(boosted.fusedTop2Calls > 0)
            }
        }
    }

    @Test("PHOTONDecodeBoostTokenIterator isolates per-request speculative telemetry and guards stochastic direct mode")
    func perRequestSpeculativeTelemetryAndStochasticDirectGuard() throws {
        let model = try Self.makeVariant(chunkFactors: [4, 2], mode: .recGen, tieWordEmbeddings: false, quantizeBits: nil)
        let prompt = LMInput(tokens: MLXArray([Int32(1), 2, 3, 4, 5, 6, 7, 8]))

        try model.installDecodeBoost(PHOTONDecodeBoostOptions(parallelL0: .verify))
        var greedyFirst = try PHOTONDecodeBoostTokenIterator(
            input: prompt, model: model, parameters: GenerateParameters(maxTokens: 12, temperature: 0)
        )
        _ = Self.drain(&greedyFirst, limit: 12)
        let firstTelemetry = try #require(greedyFirst.speculativeDecodingTelemetry)
        #expect(firstTelemetry.roundCount > 0)
        #expect(firstTelemetry.targetVerifiedTokenCount == firstTelemetry.draftTokenCount)
        #expect(firstTelemetry.acceptedDraftTokenCount == model.decodeBoostRuntime?.parallelAcceptedTokens)

        var stochasticSecond = try PHOTONDecodeBoostTokenIterator(
            input: prompt, model: model, parameters: GenerateParameters(maxTokens: 12, temperature: 0.9)
        )
        _ = Self.drain(&stochasticSecond, limit: 12)
        #expect(stochasticSecond.speculativeDecodingTelemetry == nil)

        var greedyThird = try PHOTONDecodeBoostTokenIterator(
            input: prompt, model: model, parameters: GenerateParameters(maxTokens: 12, temperature: 0)
        )
        _ = Self.drain(&greedyThird, limit: 12)
        let thirdTelemetry = try #require(greedyThird.speculativeDecodingTelemetry)
        #expect(thirdTelemetry.roundCount == firstTelemetry.roundCount)
        #expect(thirdTelemetry.draftTokenCount == firstTelemetry.draftTokenCount)
        #expect(greedyFirst.speculativeDecodingTelemetry == firstTelemetry)
        #expect(stochasticSecond.speculativeDecodingTelemetry == nil)

        try model.installDecodeBoost(PHOTONDecodeBoostOptions(parallelL0: .direct))
        var stochasticDirect = try PHOTONDecodeBoostTokenIterator(
            input: prompt, model: model, parameters: GenerateParameters(maxTokens: 12, temperature: 0.9)
        )
        let emitted = Self.drain(&stochasticDirect, limit: 12)
        #expect(emitted.count == 12)
        #expect(stochasticDirect.speculativeDecodingTelemetry == nil)
        #expect(model.decodeBoostRuntime?.parallelChunksAttempted == 0)
        #expect(greedyFirst.speculativeDecodingTelemetry == firstTelemetry)
        #expect(greedyThird.speculativeDecodingTelemetry == thirdTelemetry)
    }

    @Test("PHOTON bridges, SparseCopyBypass, Engram, and Loop AdaLN are protected from 3/4-bit quantization")
    func photonBridgeAndBypassQuantizationProtection() {
        let excludedLinearPaths = [
            "sparse_copy_bypass.q_proj.weight",
            "sparse_copy_bypass.o_proj.weight",
            "l0_bridge.proj.weight",
            "l1_bridge.proj.weight",
            "encoder_engram_proj.weight",
            "decoder_engram_proj.weight",
            "hc_trunk_proj.weight",
            "loop_adaln.down_proj.weight",
            "block_attn_res.query.weight",
        ]
        let spec = PVMACaQProtectedBridgeSpec()
        for key in excludedLinearPaths {
            #expect(!WeightConverter.isLinearPath(key), "Protected PHOTON weight must not quantize: \(key)")
            #expect(spec.isProtectedTensorKey(key), "PVMACaQProtectedBridgeSpec must protect: \(key)")
        }
        for bridgeKey in ["levels.0.chunker.proj.weight", "levels.0.converter.proj.weight", "levels.1.converter.up_proj.weight"] {
            #expect(spec.isProtectedTensorKey(bridgeKey), "PVMACaQProtectedBridgeSpec must protect bridge: \(bridgeKey)")
        }
        for scalarKey in ["sparse_copy_bypass.gate_alpha", "sparse_copy_bypass.sink_logit", "levels.0.bos_latent", "levels.0.decoder.layers.0.layer_scalar"] {
            #expect(spec.isProtectedTensorKey(scalarKey), "PVMACaQProtectedBridgeSpec must protect scalar: \(scalarKey)")
        }
        let quantizablePaths = [
            "levels.1.encoder.layers.0.self_attn.q_proj.weight",
            "levels.1.encoder.layers.12.mlp.gate_proj.weight",
            "levels.0.decoder.layers.0.self_attn.v_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        ]
        for key in quantizablePaths {
            #expect(WeightConverter.isLinearPath(key), "Trunk/decoder linear should remain quantizable: \(key)")
            #expect(!spec.isProtectedTensorKey(key), "Trunk/decoder linear must not be bridge-protected: \(key)")
        }
    }
}

extension PHOTONUltraFastStackAuditTests {
    @Test("Verified L0 counts only a matching draft prefix and commits the correction once")
    func parallelL0VerifiedPrefix() {
        let target = [4, 8, 15]
        for matched in 0...target.count {
            var draft = target
            if matched < draft.count {
                draft[matched] = 16
            }
            let round = PHOTONParallelL0Round.verified(drafts: draft, targets: target)
            #expect(round.accepted == matched)
            #expect(round.committed == min(target.count, matched + 1))
            #expect(round.verifyPasses == 1)
        }
        let single = PHOTONParallelL0Round.verified(drafts: [4], targets: [4])
        #expect(single.verifyPasses == 0)
        #expect(single.accepted == 1)
        #expect(single.committed == 1)
    }

    @Test(
        "Interleaving greedy L0 requests keeps tokens and verify stats independent",
        arguments: [PHOTONParallelL0Mode.verify, .direct]
    )
    func interleavedL0Requests(mode: PHOTONParallelL0Mode) throws {
        let model = try Self.makeVariant(chunkFactors: [4, 2], mode: .recGen, tieWordEmbeddings: false, quantizeBits: nil)
        let prompt = LMInput(tokens: MLXArray([Int32(1), 2, 3, 4, 5, 6, 7, 8]))
        let parameters = GenerateParameters(maxTokens: 12, temperature: 0)
        try model.installDecodeBoost(PHOTONDecodeBoostOptions(parallelL0: mode))
        var single = try PHOTONDecodeBoostTokenIterator(input: prompt, model: model, parameters: parameters)
        let tokens = Self.drain(&single, limit: 12)
        let expected = try #require(single.speculativeDecodingTelemetry)
        let verified = mode == .verify ? expected.draftTokenCount : 0
        #expect(expected.targetVerifiedTokenCount == verified)
        var a = try PHOTONDecodeBoostTokenIterator(input: prompt, model: model, parameters: parameters)
        var b = try PHOTONDecodeBoostTokenIterator(input: prompt, model: model, parameters: parameters)
        for token in tokens {
            #expect(a.next() == token)
            let afterA = a.speculativeDecodingTelemetry
            #expect(b.next() == token)
            #expect(a.speculativeDecodingTelemetry == afterA)
        }
        #expect(a.speculativeDecodingTelemetry == expected)
        #expect(b.speculativeDecodingTelemetry == expected)
        let aggregate = try #require(model.decodeBoostRuntime?.telemetrySnapshot())
        #expect(aggregate.parallelChunksAttempted == 3 * expected.roundCount)
        #expect(aggregate.parallelAcceptedTokens == 3 * expected.acceptedDraftTokenCount)
        #expect(aggregate.parallelDraftedTokens == 3 * expected.draftTokenCount)
    }
}

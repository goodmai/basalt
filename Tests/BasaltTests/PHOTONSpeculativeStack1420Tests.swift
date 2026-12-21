@testable import BasaltCLI
import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("PHOTON-16x speculative stack policy, CLI options, and #228 parity (#1420, #1421)", .serialized)
struct PHOTONSpeculativeStack1420Tests {
    private static func unspeculatedGreedy(
        model: any LanguageModel,
        prompt: [Int],
        count: Int
    ) throws -> [Int] {
        let cache = try model.newCache(parameters: nil)
        let promptTensor = MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count)
        let prefill = model(LMInput.Text(tokens: promptTensor), cache: cache, state: nil)
        var state = prefill.state
        var next = MLX.argMax(prefill.logits[0, -1, 0...], axis: -1)
        eval(cache.flatMap { $0.innerState() } + [next])
        var out: [Int] = []
        out.reserveCapacity(count)
        for idx in 0 ..< count {
            let tok = Int(next.item(Int32.self))
            out.append(tok)
            if idx == count - 1 { break }
            let step = MLXArray([Int32(tok)]).reshaped(1, 1)
            let stepOut = model(LMInput.Text(tokens: step), cache: cache, state: state)
            state = stepOut.state
            next = MLX.argMax(stepOut.logits[0, -1, 0...], axis: -1)
            eval(cache.flatMap { $0.innerState() } + [next])
        }
        return out
    }

    private static func makeCodecPlan(codec: VocabCodec, vocabSize: Int) -> VocabCodecPlan {
        VocabCodecCore.buildPlan(codec: codec, vocabSize: vocabSize, specialTokenIDs: [0, 1]) { id in
            switch codec {
            case .full: "t\(id)"
            case .latin: id.isMultiple(of: 3) ? "t\(id)" : "\u{4E00}"
            case .latinCyrillic:
                if id.isMultiple(of: 3) { "t\(id)" }
                else if id.isMultiple(of: 5) { "\u{0410}\(id)" }
                else { "\u{4E00}" }
            }
        }
    }

    @Test("Policy accepts chunk-aligned K in {4, 8, 16} and round-trips Codable", arguments: [4, 8, 16])
    func policyAcceptsSupportedChunkLengths(k: Int) throws {
        let policy = PHOTONSpeculativeStackPolicy(
            draftChunkK: k,
            enableDFlash4: true,
            enableUltraFast: true,
            vocab: PHOTONStackVocabPolicy(
                sharedVocabSize: 256,
                drafterTokenizer: "google/gemma-4-12B@rev1",
                targetTokenizer: "google/gemma-4-12B@rev1",
                codec: .latin,
                useFusedTop2Argmax: true
            ),
            decodeBoost: PHOTONDecodeBoostOptions(trunkQuant: .lamqRTR2)
        )
        let validated = try policy.validated()
        #expect(validated.draftChunkK == k)
        #expect(validated.resolvedMode == .ultraFast)
        #expect(validated.effectiveUseFusedTop2Argmax == true)
        let encoded = try JSONEncoder().encode(validated)
        let decoded = try JSONDecoder().decode(PHOTONSpeculativeStackPolicy.self, from: encoded)
        #expect(decoded == validated)
        let specCfg = try PHOTONSpeculativeDrafter.makeSpeculativeConfig(policy: validated)
        #expect(specCfg.maxDraftLength == k)
        #expect(specCfg.initialDraftLength == k)
        let ultraCfg = try PHOTONSpeculativeDrafter.makeUltraFastConfig(policy: validated)
        #expect(ultraCfg.vocabCodec == .latin)
        #expect(ultraCfg.useFusedTop2Argmax == true)
        #expect(ultraCfg.enableDFlash4 == true)
        #expect(ultraCfg.useVectorizedHierGenPrefill == true)
    }

    @Test("Policy rejects invalid draft chunk lengths outside {4, 8, 16}", arguments: [-4, 0, 1, 2, 3, 5, 6, 7, 12, 32])
    func policyRejectsInvalidChunkLengths(k: Int) {
        let policy = PHOTONSpeculativeStackPolicy(draftChunkK: k)
        #expect(throws: BasaltError.self) {
            _ = try policy.validated()
        }
    }

    @Test("Policy enforces mutual exclusion and PHOTONDecodeBoostOptions composition matrix")
    func policyConflictMatrix() throws {
        let invalidPolicies: [PHOTONSpeculativeStackPolicy] = [
            PHOTONSpeculativeStackPolicy(enableDFlash4: true, enableWeaver: true),
            PHOTONSpeculativeStackPolicy(enableWeaver: true, enableUltraFast: true),
            PHOTONSpeculativeStackPolicy(enableWeaver: true, vocab: .init(codec: .latin)),
            PHOTONSpeculativeStackPolicy(enableWeaver: true, vocab: .init(useFusedTop2Argmax: true)),
            PHOTONSpeculativeStackPolicy(enableWeaver: true, decodeBoost: .init(useFusedTop2Argmax: true)),
            PHOTONSpeculativeStackPolicy(
                enableDFlash4: true,
                vocab: .init(codec: .latin),
                decodeBoost: .init(lmHeadShortlistSize: 64)
            ),
            PHOTONSpeculativeStackPolicy(enableDFlash4: true, decodeBoost: .init(parallelL0: .verify)),
            PHOTONSpeculativeStackPolicy(enableUltraFast: true, decodeBoost: .init(parallelL0: .direct)),
            PHOTONSpeculativeStackPolicy(enableWeaver: true, decodeBoost: .init(parallelL0: .verify)),
            PHOTONSpeculativeStackPolicy(decodeBoost: .init(lmHeadShortlistSize: 0)),
            PHOTONSpeculativeStackPolicy(vocab: .init(sharedVocabSize: 0)),
            PHOTONSpeculativeStackPolicy(vocab: .init(drafterTokenizer: "tok-a", targetTokenizer: "tok-b")),
        ]
        for policy in invalidPolicies {
            #expect(throws: BasaltError.self) {
                _ = try policy.validated()
            }
        }
        let weaverPolicy = try PHOTONSpeculativeStackPolicy(
            draftChunkK: 4, enableWeaver: true, decodeBoost: .init(trunkQuant: .lamqRTR2)
        ).validated()
        #expect(weaverPolicy.resolvedMode == .weaver)
        #expect(throws: BasaltError.self) {
            _ = try PHOTONSpeculativeDrafter.makeUltraFastConfig(policy: weaverPolicy)
        }
        let standaloneBoost = try PHOTONSpeculativeStackPolicy(
            draftChunkK: 8,
            vocab: .init(codec: .full, useFusedTop2Argmax: false),
            decodeBoost: .init(parallelL0: .verify, useFusedTop2Argmax: true)
        ).validated()
        #expect(standaloneBoost.resolvedMode == .standard)
        #expect(standaloneBoost.effectiveUseFusedTop2Argmax == true)
    }

    @Test("Policy validates sharedVocabSize and tokenizer identity compatibility")
    func vocabAndTokenizerCompatibility() throws {
        try PHOTONSpeculativeStackPolicy.validateCompatibility(
            drafterVocabSize: 256, targetVocabSize: 256,
            expectedSharedVocabSize: 256,
            drafterTokenizer: "  org/tok@main  ", targetTokenizer: "org/tok@main"
        )
        try PHOTONSpeculativeStackPolicy.validateCompatibility(
            drafterVocabSize: 256, targetVocabSize: 256,
            drafterTokenizer: "org/tok@main", targetTokenizer: nil
        )
        let badCases: [(Int, Int, Int?, String?, String?)] = [
            (0, 256, nil, nil, nil),
            (256, 0, nil, nil, nil),
            (128, 256, nil, nil, nil),
            (256, 256, 512, nil, nil),
            (256, 256, 0, nil, nil),
            (256, 256, 256, "org/tok@rev1", "org/tok@rev2"),
        ]
        for (dVocab, tVocab, shared, dTok, tTok) in badCases {
            #expect(throws: BasaltError.self) {
                try PHOTONSpeculativeStackPolicy.validateCompatibility(
                    drafterVocabSize: dVocab, targetVocabSize: tVocab,
                    expectedSharedVocabSize: shared,
                    drafterTokenizer: dTok, targetTokenizer: tTok
                )
            }
        }
    }
}

extension PHOTONSpeculativeStack1420Tests {
    @Test("PHOTONStackOptions parses valid flags and delegates conflict validation to policy")
    func cliOptionsParsingAndValidation() throws {
        let defaults = try PHOTONStackOptions.parse([])
        #expect(defaults.draftChunkK == 8)
        #expect(defaults.makePolicy().resolvedMode == .standard)
        #expect(defaults.makePolicy().effectiveUseFusedTop2Argmax == false)

        let dflash = try PHOTONStackOptions.parse(["--photon-draft-chunk-k", "4", "--photon-dflash4"])
        #expect(dflash.draftChunkK == 4)
        #expect(dflash.makePolicy().resolvedMode == .dflash4)

        let ultra = try PHOTONStackOptions.parse(["--photon-draft-chunk-k", "16", "--photon-ultra-fast"])
        let ultraPolicy = try ultra.makePolicy().validated()
        #expect(ultraPolicy.resolvedMode == .ultraFast)
        #expect(ultraPolicy.enableDFlash4 == true)
        #expect(ultraPolicy.effectiveUseFusedTop2Argmax == true)

        let combined = try PHOTONStackOptions.parse(["--photon-dflash4", "--photon-ultra-fast"])
        #expect(combined.makePolicy().resolvedMode == .ultraFast)

        let weaver = try PHOTONStackOptions.parse(["--photon-draft-chunk-k", "8", "--photon-weaver"])
        #expect(weaver.makePolicy().resolvedMode == .weaver)
        #expect(weaver.makePolicy().effectiveUseFusedTop2Argmax == false)

        let invalidArgs: [[String]] = [
            ["--photon-dflash4", "--photon-weaver"],
            ["--photon-ultra-fast", "--photon-weaver"],
            ["--photon-draft-chunk-k", "6"],
            ["--photon-draft-chunk-k", "0"],
            ["--photon-draft-chunk-k", "12", "--photon-dflash4"],
        ]
        for args in invalidArgs {
            #expect(throws: (any Error).self) {
                _ = try PHOTONStackOptions.parse(args)
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try ultra.makePolicy(
                vocabCodec: .latin,
                decodeBoost: PHOTONDecodeBoostOptions(lmHeadShortlistSize: 32)
            ).validated()
        }
    }

    @Test(
        "TinyModel(.photon) + TinyModel(.gemma4) preserves exact greedy parity across stack modes (#228)",
        arguments: [PHOTONSpeculativeStackMode.standard, .dflash4, .ultraFast, .weaver]
    )
    func tinyPhotonExternalGemma4StackParity(stackMode: PHOTONSpeculativeStackMode) throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let gemma4 = try TinyModel.make(.gemma4)
        let prompt = (0 ..< 10).map { ($0 * 7 + 3) % 256 }
        let expected = try Self.unspeculatedGreedy(model: gemma4, prompt: prompt, count: 14)

        let policy = PHOTONSpeculativeStackPolicy(
            draftChunkK: 8,
            enableDFlash4: stackMode == .dflash4,
            enableWeaver: stackMode == .weaver,
            enableUltraFast: stackMode == .ultraFast,
            vocab: PHOTONStackVocabPolicy(
                sharedVocabSize: 256,
                drafterTokenizer: "tiny-byte",
                targetTokenizer: "tiny-byte",
                codec: .full,
                useFusedTop2Argmax: stackMode == .ultraFast
            )
        )
        let drafter = try PHOTONSpeculativeDrafter.validated(drafter: photon, target: gemma4, policy: policy)
        let result = try drafter.runValidatedStack(
            promptTokens: prompt, maxNewTokens: 14, inputs: PHOTONSpeculativeStackInputs(policy: policy)
        )
        #expect(result.mode == stackMode)
        #expect(result.generatedTokens == expected)
        #expect(result.tokens == prompt + expected)
        let telemetry = try #require(result.telemetry)
        #expect(telemetry.roundCount > 0)

        var badVocabPolicy = policy
        badVocabPolicy.sharedVocabSize = 128
        #expect(throws: BasaltError.self) {
            _ = try PHOTONSpeculativeDrafter.validated(drafter: photon, target: gemma4, policy: badVocabPolicy)
        }
        #expect(throws: BasaltError.self) {
            _ = try drafter.runValidatedStack(
                promptTokens: [], maxNewTokens: 4, inputs: PHOTONSpeculativeStackInputs(policy: policy)
            )
        }
        let zero = try drafter.runValidatedStack(
            promptTokens: prompt, maxNewTokens: 0, inputs: PHOTONSpeculativeStackInputs(policy: policy)
        )
        #expect(zero.generatedTokens.isEmpty)
        let single = try drafter.runValidatedStack(
            promptTokens: prompt, maxNewTokens: 1, inputs: PHOTONSpeculativeStackInputs(policy: policy)
        )
        #expect(single.generatedTokens == Array(expected.prefix(1)))
        if stackMode == .weaver {
            let eos = expected[4]
            let stopped = try drafter.runValidatedStack(
                promptTokens: prompt, maxNewTokens: 14, inputs: PHOTONSpeculativeStackInputs(policy: policy), eosTokenId: eos
            )
            #expect(stopped.generatedTokens == Array(expected.prefix { $0 != eos }) + [eos])
        }
    }
}

extension PHOTONSpeculativeStack1420Tests {
    @Test(
        "TinyModel(.photon) self-speculative stack matches baseline greedy decode across DFlash-4, Ultra-Fast, and Weaver (#228)",
        arguments: [PHOTONSpeculativeStackMode.dflash4, .ultraFast, .weaver]
    )
    func tinyPhotonSelfSpeculativeParity(stackMode: PHOTONSpeculativeStackMode) throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let prompt = [1, 3, 5, 7, 9, 11, 13, 15]
        let expected = try Self.unspeculatedGreedy(model: photon, prompt: prompt, count: 12)
        let policy = PHOTONSpeculativeStackPolicy(
            draftChunkK: 4,
            enableDFlash4: stackMode == .dflash4,
            enableWeaver: stackMode == .weaver,
            enableUltraFast: stackMode == .ultraFast,
            vocab: PHOTONStackVocabPolicy(sharedVocabSize: 256, codec: .full, useFusedTop2Argmax: stackMode == .ultraFast)
        )
        let drafter = try PHOTONSpeculativeDrafter.validated(drafter: photon, target: photon, policy: policy)
        let result = try drafter.runValidatedStack(
            promptTokens: prompt, maxNewTokens: 12, inputs: PHOTONSpeculativeStackInputs(policy: policy)
        )
        #expect(result.mode == stackMode)
        #expect(result.generatedTokens == expected)
        #expect(result.tokens == prompt + expected)
        let telemetry = try #require(result.telemetry)
        #expect(telemetry.emittedTokenCount == 12)

        let eos = expected[3]
        let expectedStopCount = (expected.firstIndex(of: eos) ?? 3) + 1
        let stopped = try drafter.runValidatedStack(
            promptTokens: prompt, maxNewTokens: 12,
            inputs: PHOTONSpeculativeStackInputs(policy: policy), eosTokenId: eos
        )
        #expect(stopped.generatedTokens == Array(expected.prefix(expectedStopCount)))
        #expect(stopped.generatedTokens.last == eos)
    }

    @Test("TinyModel(.photon) ultra-fast stack with VocabCodec.latin preserves codec parity and rollback exactness (#228)")
    func tinyPhotonUltraFastLatinAndExternalRollback() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let plan = Self.makeCodecPlan(codec: .latin, vocabSize: photon.vocabularySize)
        let prompt = [1, 3, 5, 7, 9, 11]
        let baselineEval = try PHOTONUltraFastEvaluator(
            model: photon,
            config: PHOTONUltraFastConfig(
                vocabCodec: .latin, useFusedTop2Argmax: false, enableDFlash4: false, useVectorizedHierGenPrefill: false
            ),
            vocabPlan: plan
        )
        let expectedLatin = try baselineEval.generateGreedy(promptTokens: prompt, maxTokens: 10)
        let policy = PHOTONSpeculativeStackPolicy(
            draftChunkK: 16, enableUltraFast: true,
            vocab: PHOTONStackVocabPolicy(sharedVocabSize: 256, codec: .latin, useFusedTop2Argmax: true)
        )
        let selfDrafter = try PHOTONSpeculativeDrafter.validated(drafter: photon, target: photon, policy: policy)
        let actual = try selfDrafter.runValidatedStack(
            promptTokens: prompt, maxNewTokens: 10,
            inputs: PHOTONSpeculativeStackInputs(policy: policy, vocabPlan: plan)
        )
        #expect(actual.generatedTokens == expectedLatin)
        let kept = Set(plan.keptTokenIDs)
        #expect(actual.generatedTokens.allSatisfy { kept.contains($0) })
        #expect(actual.ultraFastTelemetry?.vocabCodec == .latin)

        let gemma4 = try TinyModel.make(.gemma4)
        let expectedGemma = try Self.unspeculatedGreedy(model: gemma4, prompt: prompt, count: 10)
        let extDrafter = try PHOTONSpeculativeDrafter.validated(drafter: photon, target: gemma4, policy: policy)
        let extEvaluator = try PHOTONUltraFastEvaluator(
            model: photon,
            config: try PHOTONSpeculativeDrafter.makeUltraFastConfig(policy: policy),
            vocabPlan: plan
        )
        var session = try extDrafter.beginSession(promptTokens: prompt, mode: .hierGen)
        let (drafted, snaps) = try extDrafter.draftUltraFastBlock(
            evaluator: extEvaluator, anchorToken: session.anchor, count: 4,
            caches: session.drafterCaches, mode: .hierGen
        )
        #expect(drafted.count == 4)
        var forced = drafted
        forced[0] = (expectedGemma[1] + 1) % 256
        _ = try extDrafter.verifyAndCommit(
            session: &session, draftTokens: forced, stepSnapshots: snaps, eosTokenId: nil, mode: .greedy
        )
        #expect(session.targetCache[0].offset == prompt.count + 1)
        #expect(session.drafterCaches[0].offset == session.targetCache[0].offset)
        #expect(session.generatedTokens == Array(expectedGemma.prefix(2)))
    }

    @Test("Enforces #1420/#1421 review regressions: token bounds, negative budget, drafter dim mismatch, policy K mismatch, and standard codec rejection")
    func reviewRegressionsH1ToM1() throws {
        let photon = try #require(TinyModel.make(.photon) as? PHOTONModel)
        let policy8 = PHOTONSpeculativeStackPolicy(draftChunkK: 8, enableUltraFast: true)
        let drafter = try PHOTONSpeculativeDrafter.validated(drafter: photon, target: photon, policy: policy8)
        let badPrompt = [[-1], [photon.vocabularySize], [Int.max]]
        for prompt in badPrompt {
            #expect(throws: BasaltError.self) {
                _ = try drafter.runValidatedStack(promptTokens: prompt, maxNewTokens: 4, inputs: PHOTONSpeculativeStackInputs(policy: policy8))
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try drafter.runValidatedStack(promptTokens: [1, 2], maxNewTokens: -1, inputs: PHOTONSpeculativeStackInputs(policy: policy8))
        }
        #expect(throws: BasaltError.self) {
            _ = try drafter.runValidatedStack(promptTokens: [1, 2], maxNewTokens: 4, inputs: PHOTONSpeculativeStackInputs(policy: policy8), eosTokenId: photon.vocabularySize)
        }
        let policy4 = PHOTONSpeculativeStackPolicy(draftChunkK: 4, enableUltraFast: true)
        #expect(throws: BasaltError.self) {
            _ = try drafter.runValidatedStack(promptTokens: [1, 2], maxNewTokens: 4, inputs: PHOTONSpeculativeStackInputs(policy: policy4))
        }
        let stdBad = PHOTONSpeculativeStackPolicy(
            draftChunkK: 8,
            vocab: PHOTONStackVocabPolicy(codec: .latin, useFusedTop2Argmax: true)
        )
        #expect(throws: BasaltError.self) {
            _ = try drafter.runValidatedStack(promptTokens: [1, 2], maxNewTokens: 4, inputs: PHOTONSpeculativeStackInputs(policy: stdBad))
        }
        let wrongConfig = PHOTONLevel0DFlashConfig(hiddenDim: photon.configuration.hiddenDim + 8, chunkFactor: 4)
        let wrongDrafter = PHOTONLevel0DFlashDrafter(wrongConfig)
        #expect(throws: BasaltError.self) {
            _ = try drafter.runValidatedStack(
                promptTokens: [1, 2], maxNewTokens: 4,
                inputs: PHOTONSpeculativeStackInputs(policy: policy8, dflashDrafter: wrongDrafter)
            )
        }
        let selfRun = try drafter.runValidatedStack(
            promptTokens: [1, 2, 3], maxNewTokens: 6,
            inputs: PHOTONSpeculativeStackInputs(policy: policy8)
        )
        #expect(selfRun.draftLengthsUsed.isEmpty)

        #expect(throws: BasaltError.self) {
            _ = try drafter.runValidatedStack(
                promptTokens: [1, 2], maxNewTokens: Int.max,
                inputs: PHOTONSpeculativeStackInputs(policy: policy8)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try drafter.runValidatedStack(
                promptTokens: [1, 2], maxNewTokens: PHOTONSpeculativeDrafter.maxSupportedNewTokens + 1,
                inputs: PHOTONSpeculativeStackInputs(policy: policy8)
            )
        }
        let baseline = try Self.unspeculatedGreedy(model: photon, prompt: [1, 2, 3], count: 4)
        let eosFirst = try drafter.runValidatedStack(
            promptTokens: [1, 2, 3], maxNewTokens: 6,
            inputs: PHOTONSpeculativeStackInputs(policy: policy8),
            eosTokenId: baseline[0]
        )
        #expect(eosFirst.generatedTokens == [baseline[0]])
        #expect(eosFirst.telemetry == nil)
        #expect(eosFirst.ultraFastTelemetry != nil)
    }
}

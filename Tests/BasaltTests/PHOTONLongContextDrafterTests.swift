import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("PHOTON long-context lossless speculative drafter (#1420, #228)", .serialized)
struct PHOTONLongContextDrafterTests {
    private static func makePhoton16xModel(
        levels: Int = 2,
        chunks: [Int] = [4, 4],
        conds: [Int] = [2, 2],
        mode: PHOTONDecodingMode = .hierGen,
        vocabSize: Int = 256
    ) -> PHOTONModel {
        var cfg = PHOTONConfiguration(
            vocabSize: vocabSize,
            levels: levels,
            chunkFactors: chunks,
            conditioningLengths: conds,
            decodingMode: mode,
            recursiveLossAlpha: 0.3
        )
        cfg.hiddenDim = 64
        cfg.intermediateDim = 128
        cfg.numLayers = 1
        cfg.numHeads = 4
        cfg.numKVHeads = 2
        cfg.headDim = 16
        return withRandomState(MLXRandom.RandomState(seed: 1420)) {
            let model = PHOTONModel(cfg)
            eval(model)
            return model
        }
    }

    private static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        eval(a, b)
        return abs(a - b).max().item(Float.self)
    }

    private static func unspeculatedDenseMultiTurn(
        model: any LanguageModel,
        prompt1: [Int],
        count1: Int,
        prompt2: [Int],
        count2: Int
    ) throws -> (turn1: [Int], turn2: [Int]) {
        let cache = try model.newCache(parameters: nil)
        var state: LMOutput.State?
        func decodeTurn(input: [Int], count: Int) -> [Int] {
            let tensor = MLXArray(input.map(Int32.init)).reshaped(1, input.count)
            let pre = model(LMInput.Text(tokens: tensor), cache: cache, state: state)
            state = pre.state
            var nextTensor = MLX.argMax(pre.logits[0, -1, 0...], axis: -1)
            eval(cache.flatMap { $0.innerState() } + [nextTensor])
            var out: [Int] = []
            for idx in 0 ..< count {
                let tok = Int(nextTensor.item(Int32.self))
                out.append(tok)
                if idx == count - 1 { break }
                let step = MLXArray([Int32(tok)]).reshaped(1, 1)
                let stepOut = model(LMInput.Text(tokens: step), cache: cache, state: state)
                state = stepOut.state
                nextTensor = MLX.argMax(stepOut.logits[0, -1, 0...], axis: -1)
                eval(cache.flatMap { $0.innerState() } + [nextTensor])
            }
            return out
        }
        let t1 = decodeTurn(input: prompt1, count: count1)
        let t2 = decodeTurn(input: [t1[t1.count - 1]] + prompt2, count: count2)
        return (t1, t2)
    }

    @Test("PHOTONLevelCache snapshot/restore preserves bit-exact logits across chunk boundaries 4 and 16 (#228)", arguments: [PHOTONDecodingMode.hierGen, .recGen])
    func snapshotRestoreBitExactAcross4And16(mode: PHOTONDecodingMode) throws {
        let model = Self.makePhoton16xModel(levels: 2, chunks: [4, 4], conds: [2, 2], mode: mode)
        let seq = (0 ..< 22).map { ($0 * 7 + 5) % 256 }
        let serialCaches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        var snapshots: [Int: PHOTONCacheSnapshot] = [:]
        var serialLogits: [MLXArray] = []
        for idx in 0 ..< seq.count {
            let tok = MLXArray([Int32(seq[idx])]).reshaped(1, 1)
            let out = model.forward(tok, cache: serialCaches, mode: mode)
            eval(out)
            serialLogits.append(out)
            if idx + 1 == 4 {
                if mode == .recGen {
                    model.releaseLowerEncoderCaches(in: serialCaches)
                }
                snapshots[4] = serialCaches.captureSnapshot()
            }
            if [3, 5, 15, 16, 17].contains(idx + 1) {
                snapshots[idx + 1] = serialCaches.captureSnapshot()
            }
        }
        for checkpoint in [4, 15, 16, 17] {
            let snap = try #require(snapshots[checkpoint])
            serialCaches.restore(from: snap)
            #expect(serialCaches[0].offset == checkpoint)
            for idx in checkpoint ..< seq.count {
                let tok = MLXArray([Int32(seq[idx])]).reshaped(1, 1)
                let replayed = model.forward(tok, cache: serialCaches, mode: mode)
                #expect(Self.maxAbsDiff(replayed, serialLogits[idx]) == 0)
            }
        }
    }

    @Test("PHOTONLevelCache trim(toTokenOffset:) maintains bit-exact intra-chunk parity across Level-0, Level-1, and Level-2 (#228)")
    func hierarchicalTrimAcrossThreeLevels() throws {
        let model = Self.makePhoton16xModel(levels: 3, chunks: [4, 2, 2], conds: [2, 2, 2], mode: .recGen, vocabSize: 64)
        let seq = (0 ..< 19).map { ($0 * 3 + 1) % 64 }
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        var refLogits: [MLXArray] = []
        for idx in 0 ..< 16 {
            let tok = MLXArray([Int32(seq[idx])]).reshaped(1, 1)
            refLogits.append(model.forward(tok, cache: caches, mode: .hierGen))
        }
        model.releaseLowerEncoderCaches(in: caches)
        for idx in 16 ..< 19 {
            let tok = MLXArray([Int32(seq[idx])]).reshaped(1, 1)
            refLogits.append(model.forward(tok, cache: caches, mode: .recGen))
        }
        eval(refLogits)

        let intraExact = caches.trim(toTokenOffset: 16)
        #expect(intraExact == true)
        #expect(caches.allSatisfy { $0.offset == 16 })
        #expect(caches[0].encoderKVPositions == 0)
        #expect(caches[2].encoderKVPositions == 1)
        #expect(caches[2].bufferedDecoderReconstructionCount == 0)
        for idx in 16 ..< 19 {
            let tok = MLXArray([Int32(seq[idx])]).reshaped(1, 1)
            let afterTrim = model.forward(tok, cache: caches, mode: .recGen)
            #expect(Self.maxAbsDiff(afterTrim, refLogits[idx]) == 0)
        }

        let crossed = caches.trim(toTokenOffset: 15)
        #expect(crossed == false)
        #expect(caches[0].offset == 19)
        #expect(caches[2].encoderKVPositions == 1)
    }
}

extension PHOTONLongContextDrafterTests {
    @Test("validateVocabParity accepts 2-level PHOTON with dense Gemma4 and rejects mismatched vocabs or tokenizers (#228)")
    func vocabParityGuard() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let gemma4 = try TinyModel.make(.gemma4)
        try PHOTONSpeculativeDrafter.validateVocabParity(drafter: photon, target: gemma4)
        let drafter = try PHOTONSpeculativeDrafter(drafter: photon, target: gemma4)
        #expect(drafter.drafter.configuration.levels == 2)

        let mismatchPhoton = Self.makePhoton16xModel(vocabSize: 128)
        #expect(throws: BasaltError.self) {
            try PHOTONSpeculativeDrafter.validateVocabParity(drafter: mismatchPhoton, target: gemma4)
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONSpeculativeDrafter(drafter: mismatchPhoton, target: gemma4)
        }
        #expect(throws: BasaltError.self) {
            try PHOTONSpeculativeDecodeCore.validateVocabParity(
                drafterVocabSize: 256,
                targetVocabSize: 256,
                tokenizersMatch: false
            )
        }
    }

    @Test("PHOTONSpeculativeDecodeCore adapts chunk-aligned draft lengths across K = 4, 8, 16")
    func adaptiveChunkAlignedDraftLengths() {
        #expect(PHOTONSpeculativeConfig.supportedDraftLengths == [4, 8, 16])
        let cfg = PHOTONSpeculativeConfig(minDraftLength: 4, maxDraftLength: 16, initialDraftLength: 4)
        var budget = PHOTONSpeculativeBudgetState(config: cfg)
        #expect(budget.nextDraftLength(chunkFactor: 4, remainingNewTokens: 32, config: cfg) == 4)
        budget.observeRound(accepted: 4, drafted: 4, verifiedCount: 5, config: cfg)
        #expect(budget.nextDraftLength(chunkFactor: 4, remainingNewTokens: 32, config: cfg) == 8)
        budget.observeRound(accepted: 8, drafted: 8, verifiedCount: 9, config: cfg)
        #expect(budget.nextDraftLength(chunkFactor: 4, remainingNewTokens: 32, config: cfg) == 16)
        #expect(budget.nextDraftLength(chunkFactor: 4, remainingNewTokens: 10, config: cfg) == 8)
        #expect(budget.nextDraftLength(chunkFactor: 4, remainingNewTokens: 1, config: cfg) == 0)

        budget.observeRound(accepted: 0, drafted: 16, verifiedCount: 17, config: cfg)
        #expect(budget.currentDraftLength == 8)
        budget.observeRound(accepted: 0, drafted: 8, verifiedCount: 9, config: cfg)
        #expect(budget.currentDraftLength == 4)
    }

    @Test("TinyModel(.photon) + TinyModel(.gemma4) multi-turn speculative decode matches unspeculated dense target (#228)", arguments: [PHOTONDecodingMode.hierGen, .recGen])
    func multiTurnParityWithTinyPhotonAndGemma4(mode: PHOTONDecodingMode) throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let gemma4 = try TinyModel.make(.gemma4)
        let prompt1 = (0 ..< 10).map { ($0 * 11 + 3) % 256 }
        let prompt2 = (0 ..< 7).map { ($0 * 17 + 9) % 256 }

        let stockTurn1 = Array(try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt1.map(Int32.init))),
            model: gemma4,
            cache: try gemma4.newCache(parameters: nil),
            parameters: GenerateParameters(maxTokens: 14, temperature: 0)
        ))
        let baseline = try Self.unspeculatedDenseMultiTurn(
            model: gemma4,
            prompt1: prompt1,
            count1: 14,
            prompt2: prompt2,
            count2: 10
        )
        #expect(baseline.turn1 == stockTurn1)

        let specConfig = PHOTONSpeculativeConfig(
            minDraftLength: 4,
            maxDraftLength: 16,
            initialDraftLength: 4,
            decodingMode: mode
        )
        let speculative = try PHOTONSpeculativeDrafter(drafter: photon, target: gemma4, config: specConfig)
        var session = try speculative.beginSession(promptTokens: prompt1, mode: mode)
        while session.generatedTokens.count < 14 {
            let remaining = 14 - session.generatedTokens.count
            if try speculative.stepRound(session: &session, remainingNewTokens: remaining) {
                break
            }
        }
        #expect(session.generatedTokens == baseline.turn1)
        #expect(session.drafterCaches[0].offset == session.targetCache[0].offset)

        let turn2 = try speculative.continueTurn(session: &session, userPromptTokens: prompt2, maxNewTokens: 10)
        #expect(turn2.generatedTokens == baseline.turn2)
        #expect(turn2.telemetry.roundCount > 0)
    }

    @Test("Forced rejection rollback across chunk boundaries 4 and 16 preserves HybridTreeVerifier and dense target equivalence (#228)")
    func forcedRejectionRollbackAcross4And16() throws {
        let photon16x = Self.makePhoton16xModel(levels: 2, chunks: [4, 4], conds: [2, 2], mode: .hierGen)
        let gemma4 = try TinyModel.make(.gemma4)
        let prompt = (0 ..< 14).map { ($0 * 13 + 7) % 256 }
        let baseline = try Self.unspeculatedDenseMultiTurn(
            model: gemma4, prompt1: prompt, count1: 24, prompt2: [1, 2], count2: 2
        )
        let drafter = try PHOTONSpeculativeDrafter(
            drafter: photon16x,
            target: gemma4,
            config: PHOTONSpeculativeConfig(minDraftLength: 4, maxDraftLength: 16, initialDraftLength: 8, decodingMode: .hierGen)
        )
        var session = try drafter.beginSession(promptTokens: prompt, mode: .hierGen)
        let (draft16, snaps16) = drafter.draftBlock(
            anchorToken: session.anchor, count: 16, caches: session.drafterCaches, mode: .hierGen
        )
        #expect(session.drafterCaches[0].offset == 30)
        var forced = draft16
        forced[0] = (baseline.turn1[1] + 1) % 256
        let topology = try PHOTONSpeculativeDecodeCore.buildLinearTopology(anchorToken: session.anchor, draftTokens: forced)
        let outcome = try drafter.verify(
            topology: topology,
            targetCache: session.targetCache,
            drafterCaches: session.drafterCaches,
            drafterSnapshots: snaps16,
            drafterBaseOffset: 14,
            mode: .greedy
        )
        #expect(outcome.acceptedCount == 0)
        #expect(session.drafterCaches[0].offset == 15)
        #expect(session.targetCache[0].offset == 15)
        session.generatedTokens.append(contentsOf: outcome.emittedTokens)
        session.anchor = outcome.emittedTokens[outcome.emittedTokens.count - 1]

        let (draft4, snaps4) = drafter.draftBlock(
            anchorToken: session.anchor, count: 4, caches: session.drafterCaches, mode: .hierGen
        )
        var forced4 = draft4
        let startIdx = session.generatedTokens.count
        forced4[0] = baseline.turn1[startIdx]
        forced4[1] = baseline.turn1[startIdx + 1]
        forced4[2] = (baseline.turn1[startIdx + 2] + 1) % 256
        _ = try drafter.verifyAndCommit(
            session: &session, draftTokens: forced4, stepSnapshots: snaps4, eosTokenId: nil, mode: .greedy
        )
        #expect(session.generatedTokens == Array(baseline.turn1.prefix(startIdx + 3)))
        #expect(session.drafterCaches[0].offset == 18)

        let fullRun = try drafter.generate(promptTokens: prompt, maxNewTokens: 24, mode: .hierGen)
        #expect(fullRun.generatedTokens == baseline.turn1)
        #expect(!fullRun.draftLengthsUsed.isEmpty)
    }
}

extension PHOTONLongContextDrafterTests {
    private static func makeGemma4StylePhotonModel(mode: PHOTONDecodingMode) -> PHOTONModel {
        var cfg = PHOTONConfiguration(
            vocabSize: 256, levels: 2, chunkFactors: [4, 4], conditioningLengths: [2, 2],
            decodingMode: mode, recursiveLossAlpha: 0.3
        )
        cfg.hiddenDim = 64
        cfg.intermediateDim = 128
        cfg.numLayers = 1
        cfg.numHeads = 4
        cfg.numKVHeads = 2
        cfg.headDim = 16
        cfg.gemma4.donorArchitecture = "gemma4_unified_text"
        cfg.gemma4.fourNormBlock = true
        cfg.gemma4.vNorm = true
        cfg.gemma4.layerScalar = true
        cfg.gemma4.attentionKEqV = true
        cfg.gemma4.useEncoderBOSLatent = true
        cfg.gemma4.levelSpecs = [
            PHOTONLevelSpec(encoderLayerTypes: ["sliding_attention", "full_attention"], decoderLayerTypes: ["full_attention"]),
            PHOTONLevelSpec(encoderLayerTypes: ["full_attention"], decoderLayerTypes: ["sliding_attention", "full_attention"]),
        ]
        return withRandomState(MLXRandom.RandomState(seed: 14201)) {
            let model = PHOTONModel(cfg)
            eval(model)
            return model
        }
    }

    @Test("PHOTONLevelCache trim refuses forward offsets and single-level cross-boundary trims without mutating state")
    func atomicTrimGuardsAndMismatchedSnapshotRefusal() throws {
        let model = Self.makePhoton16xModel(levels: 2, chunks: [4, 4], conds: [2, 2], mode: .hierGen)
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        for tok in 0 ..< 5 {
            _ = model.forward(MLXArray([Int32(tok)]).reshaped(1, 1), cache: caches, mode: .hierGen)
        }
        eval(caches.flatMap { $0.innerState() })

        #expect(caches.trim(toTokenOffset: 9) == false)
        #expect(caches[0].offset == 5)
        let encBefore = caches[0].encoderKVPositions
        let decBefore = caches[0].decoderWindowPositions
        #expect(caches[0].trim(toTokenOffset: 3, cumulativePreviousFactor: 1) == false)
        #expect(caches[0].offset == 5)
        #expect(caches[0].encoderKVPositions == encBefore)
        #expect(caches[0].decoderWindowPositions == decBefore)

        let badSnap = PHOTONLevelCacheSnapshot(
            encoderLayers: caches[0].encoderLayers, decoderLayers: caches[0].decoderLayers,
            chunkFactor: caches[0].chunkFactor + 1, maxDecoderSpan: caches[0].maxDecoderSpan,
            offset: 1, encoderReleased: false, slots: Array(repeating: nil, count: caches[0].slots.count)
        )
        caches[0].restore(from: badSnap)
        #expect(caches[0].offset == 5)
    }

    @Test("Gemma-4-style PHOTON with BOS latent and asymmetric layers preserves bit-exact boundary-snapshot rollback (#228)", arguments: [PHOTONDecodingMode.hierGen, .recGen])
    func gemma4StyleSparseSnapshotRollbackParity(mode: PHOTONDecodingMode) throws {
        let model = Self.makeGemma4StylePhotonModel(mode: mode)
        let gemma4 = try TinyModel.make(.gemma4KEqV)
        let drafter = try PHOTONSpeculativeDrafter(drafter: model, target: gemma4)
        let seq = (0 ..< 22).map { ($0 * 9 + 1) % 256 }
        let caches = model.resolveLevelCaches(try model.newCache(parameters: nil))
        var sparseSnapshots: [Int: PHOTONCacheSnapshot] = [0: caches.captureSnapshot()]
        var serialLogits: [MLXArray] = []
        for idx in 0 ..< seq.count {
            let out = model.forward(MLXArray([Int32(seq[idx])]).reshaped(1, 1), cache: caches, mode: mode)
            eval(out)
            serialLogits.append(out)
            let off = idx + 1
            if off == 4 && mode == .recGen { model.releaseLowerEncoderCaches(in: caches) }
            if (off + 1).isMultiple(of: 4) { sparseSnapshots[off] = caches.captureSnapshot() }
        }
        let endSnap = caches.captureSnapshot()
        for targetOffset in [4, 5, 6, 14, 16, 17, 18] {
            caches.restore(from: endSnap)
            try drafter.rollbackDrafterCaches(caches, toOffset: targetOffset, snapshots: sparseSnapshots, acceptedTokenIfFull: nil, mode: mode)
            #expect(caches[0].offset == targetOffset)
            for idx in targetOffset ..< seq.count {
                let replayed = model.forward(MLXArray([Int32(seq[idx])]).reshaped(1, 1), cache: caches, mode: mode)
                #expect(Self.maxAbsDiff(replayed, serialLogits[idx]) == 0)
            }
        }
    }
}

extension PHOTONLongContextDrafterTests {
    @Test("draftBlock stores chunk-boundary snapshots only and rolls back wrapped Gemma4KEqV RotatingKVCache on stochastic EOS (#228)")
    func stochasticEOSRollbackOnWrappedGemma4RotatingCache() throws {
        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        let gemma4 = try TinyModel.make(.gemma4KEqV)
        let prompt1 = (0 ..< 12).map { ($0 * 5 + 3) % 256 }
        let prompt2 = (0 ..< 6).map { ($0 * 7 + 11) % 256 }
        let fullTurn1 = try Self.unspeculatedDenseMultiTurn(model: gemma4, prompt1: prompt1, count1: 6, prompt2: prompt2, count2: 6).turn1
        let eosToken = fullTurn1[2]
        let expectedTurn1Count = (fullTurn1.dropFirst().firstIndex(of: eosToken) ?? 2) + 1
        let expectedTurn2 = try Self.unspeculatedDenseMultiTurn(
            model: gemma4, prompt1: prompt1, count1: expectedTurn1Count, prompt2: prompt2, count2: 6
        ).turn2

        let drafter = try PHOTONSpeculativeDrafter(drafter: photon, target: gemma4)
        var session = try drafter.beginSession(promptTokens: prompt1, mode: .hierGen)
        let (_, snaps16) = drafter.draftBlock(anchorToken: session.anchor, count: 16, caches: session.drafterCaches, mode: .hierGen)
        let chunkSize = Swift.max(1, photon.configuration.chunkFactors.first ?? 1)
        #expect(snaps16.count <= (16 / chunkSize) + 2)
        #expect(snaps16.count < 16)
        try drafter.rollbackDrafterCaches(session.drafterCaches, toOffset: prompt1.count, snapshots: snaps16, acceptedTokenIfFull: nil, mode: .hierGen)
        #expect(session.drafterCaches[0].offset == prompt1.count)

        let (_, snaps4) = drafter.draftBlock(anchorToken: session.anchor, count: 4, caches: session.drafterCaches, mode: .hierGen)
        let forced = Array(fullTurn1[1 ... 4])
        let hitEOS = try drafter.verifyAndCommit(
            session: &session, draftTokens: forced, stepSnapshots: snaps4,
            eosTokenId: eosToken, mode: .stochastic(temperature: 1e-6, seed: 42)
        )
        #expect(hitEOS == true)
        #expect(session.generatedTokens == Array(fullTurn1.prefix(expectedTurn1Count)))
        #expect(session.targetCache[0].offset == prompt1.count + expectedTurn1Count - 1)
        #expect(session.drafterCaches[0].offset == session.targetCache[0].offset)

        let turn2 = try drafter.continueTurn(session: &session, userPromptTokens: prompt2, maxNewTokens: 6)
        #expect(turn2.generatedTokens == expectedTurn2)
    }

    @Test("Long-context vectorized hierGen prefill, empty-draft verify, and model_type photon directory detection (#228)")
    func longPrefillEmptyDraftAndPhotonDirectoryDetection() throws {
        let photon16x = Self.makePhoton16xModel(levels: 2, chunks: [4, 4], conds: [2, 2], mode: .hierGen)
        let gemma4 = try TinyModel.make(.gemma4)
        let prompt24 = (0 ..< 24).map { ($0 * 13 + 5) % 256 }
        let baseline = try Self.unspeculatedDenseMultiTurn(model: gemma4, prompt1: prompt24, count1: 10, prompt2: [1], count2: 1).turn1
        let drafter = try PHOTONSpeculativeDrafter(drafter: photon16x, target: gemma4)
        var session = try drafter.beginSession(promptTokens: prompt24, mode: .hierGen)
        #expect(session.drafterCaches[0].offset == 24)
        #expect(session.drafterCaches[0].encoderReleased == false)
        _ = try drafter.verifyAndCommit(session: &session, draftTokens: [], stepSnapshots: [:], eosTokenId: nil, mode: .greedy)
        #expect(session.drafterCaches[0].offset == 25)
        #expect(session.targetCache[0].offset == 25)
        #expect(session.generatedTokens == Array(baseline.prefix(2)))
        let run = try drafter.generate(promptTokens: prompt24, maxNewTokens: 10, mode: .hierGen)
        #expect(run.generatedTokens == baseline)

        let tempDir = FileManager.default.temporaryDirectory.appending(component: "photon-drafter-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let photonCfg = #"{"model_type":"photon","vocab_size":262144,"levels":2,"chunk_factors":[4,4],"conditioning_lengths":[2,2],"hidden_dim":64,"intermediate_dim":128,"num_layers":2,"num_heads":4,"num_kv_heads":2,"head_dim":16}"#
        try Data(photonCfg.utf8).write(to: tempDir.appending(component: "config.json"))
        #expect(PHOTONSpeculativeDrafter.isPHOTONDrafterDirectory(tempDir) == true)
        #expect(PHOTONSpeculativeDrafter.fitsPHOTONDrafter(directory: tempDir, targetVocabSize: 262_144) == true)
        #expect(PHOTONSpeculativeDrafter.fitsPHOTONDrafter(directory: tempDir, targetVocabSize: 128_000) == false)
        let nonPhoton = #"{"model_type":"gemma4_assistant","vocab_size":262144}"#
        try Data(nonPhoton.utf8).write(to: tempDir.appending(component: "config.json"))
        #expect(PHOTONSpeculativeDrafter.isPHOTONDrafterDirectory(tempDir) == false)
        #expect(PHOTONSpeculativeDrafter.fitsPHOTONDrafter(directory: tempDir, targetVocabSize: 262_144) == false)
    }

    @Test("Unaligned stochastic full acceptance with EOS on first draft token restores pre-boundary snapshot and matches serial decode (#228)")
    func unalignedFullStochasticEOSRewindsAcrossBoundary() throws {
        let photon = Self.makePhoton16xModel(levels: 2, chunks: [4, 4], conds: [2, 2], mode: .hierGen)
        let gemma4 = try TinyModel.make(.gemma4)
        let prompt1 = [5]
        let prompt2 = [7, 11, 13]
        let fullTurn1 = try Self.unspeculatedDenseMultiTurn(model: gemma4, prompt1: prompt1, count1: 5, prompt2: prompt2, count2: 5).turn1
        let eosToken = fullTurn1[1]
        let expectedTurn2 = try Self.unspeculatedDenseMultiTurn(model: gemma4, prompt1: prompt1, count1: 2, prompt2: prompt2, count2: 5).turn2

        let drafter = try PHOTONSpeculativeDrafter(drafter: photon, target: gemma4)
        var session = try drafter.beginSession(promptTokens: prompt1, mode: .hierGen)
        #expect(session.drafterCaches[0].offset == 1)
        let (_, snaps2) = drafter.draftBlock(anchorToken: session.anchor, count: 2, caches: session.drafterCaches, mode: .hierGen)
        #expect(session.drafterCaches[0].offset == 3)
        #expect(snaps2[3] != nil)

        let forced = Array(fullTurn1[1 ... 2])
        let hitEOS = try drafter.verifyAndCommit(
            session: &session, draftTokens: forced, stepSnapshots: snaps2,
            eosTokenId: eosToken, mode: .stochastic(temperature: 1e-6, seed: 99)
        )
        #expect(hitEOS == true)
        #expect(session.targetCache[0].offset == 2)
        #expect(session.drafterCaches[0].offset == 2)

        let refCaches = photon.resolveLevelCaches(try photon.newCache(parameters: nil))
        for tok in [prompt1[0], fullTurn1[0]] {
            _ = photon.forward(MLXArray([Int32(tok)]).reshaped(1, 1), cache: refCaches, mode: .hierGen)
        }
        let probe = MLXArray([Int32(eosToken)]).reshaped(1, 1)
        let restoredCopy = photon.resolveLevelCaches(try photon.newCache(parameters: nil))
        restoredCopy.restore(from: session.drafterCaches.captureSnapshot())
        let restoredLogits = photon.forward(probe, cache: restoredCopy, mode: .hierGen)
        let serialLogits = photon.forward(probe, cache: refCaches, mode: .hierGen)
        #expect(Self.maxAbsDiff(restoredLogits, serialLogits) == 0)

        let turn2 = try drafter.continueTurn(session: &session, userPromptTokens: prompt2, maxNewTokens: 5)
        #expect(turn2.generatedTokens == expectedTurn2)

        let unrecoverable = photon.resolveLevelCaches(try photon.newCache(parameters: nil))
        _ = photon.forward(MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4), cache: unrecoverable, mode: .hierGen)
        #expect(throws: BasaltError.self) {
            try drafter.rollbackDrafterCaches(unrecoverable, toOffset: 2, snapshots: [:], acceptedTokenIfFull: nil, mode: .hierGen)
        }
    }
}

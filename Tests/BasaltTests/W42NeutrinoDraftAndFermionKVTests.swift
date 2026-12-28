import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Wave 42 #1783: Neutrino-2 FEAG3M01 EAGLE-3 speculative runner on Inkling2, 4-bit Fermion-KV cache, and 131K memory budget gate", .serialized)
struct W42NeutrinoDraftAndFermionKVTests {
    static let samplePrompt: [Int] = [5, 19, 42, 7, 13, 29]

    static func makeInkling2() throws -> Inkling2Model {
        try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
    }

    static func makeDraftHead(
        for model: Inkling2Model,
        maxDraftTokens: Int = 16,
        contextCutoff: Int = 32_768,
        shortlistVocabIds: [Int]? = nil,
        seed: UInt64 = 42_101
    ) throws -> NeutrinoEagle3DraftHead {
        let geometry = Inkling2NeutrinoGeometry(model: model)
        let header = NeutrinoEagle3Header(
            identity: NeutrinoEagle3Identity(version: 2),
            shape: NeutrinoEagle3ModelShape(
                vocabSize: model.vocabularySize,
                hiddenSize: model.config.hiddenSize,
                intermediateSize: model.config.hiddenSize * 2,
                numLayers: 2,
                shortlistSize: shortlistVocabIds?.count
            ),
            attention: NeutrinoEagle3AttentionConfig(
                numAttentionHeads: model.config.heads,
                numKeyValueHeads: model.config.kvHeads,
                headDim: model.config.headDim,
                layerWindows: [64, 64],
                targetLayerIds: geometry.fourTapVisitIds,
                finalLogitSoftcapping: model.config.finalLogitSoftcap
            ),
            limits: NeutrinoEagle3DraftLimits(
                maxDraftTokens: maxDraftTokens,
                contextCutoff: contextCutoff,
                nf4GroupSize: 128
            )
        )
        return try withRandomState(MLXRandom.RandomState(seed: seed)) {
            try NeutrinoEagle3DraftHead(header: header, shortlistVocabIds: shortlistVocabIds)
        }
    }

    static func generateSoloGreedy(
        model: Inkling2Model,
        promptTokens: [Int],
        maxNewTokens: Int,
        cache: [any KVCache]
    ) throws -> [Int] {
        let promptTensor = MLXArray(promptTokens.map(Int32.init)).reshaped(1, promptTokens.count)
        let prefillLogits = model(promptTensor, cache: cache)
        let firstRow = MLX.contiguous(prefillLogits[0, promptTokens.count - 1, 0...].asType(.float32))
        eval(firstRow)
        var token = try NeutrinoRejectionSampler.argMax(firstRow.asArray(Float.self))
        var emitted = [token]
        emitted.reserveCapacity(maxNewTokens)
        while emitted.count < maxNewTokens {
            let stepTensor = MLXArray([Int32(token)]).reshaped(1, 1)
            let stepLogits = model(stepTensor, cache: cache)
            let row = MLX.contiguous(stepLogits[0, 0, 0...].asType(.float32))
            eval(row)
            token = try NeutrinoRejectionSampler.argMax(row.asArray(Float.self))
            emitted.append(token)
        }
        return emitted
    }

    static func disjointShortlist(avoiding forbidden: [Int], vocabSize: Int, count: Int = 16) -> [Int] {
        let blocked = Set(forbidden)
        var picked: [Int] = []
        picked.reserveCapacity(count)
        for token in 0 ..< vocabSize where !blocked.contains(token) {
            picked.append(token)
            if picked.count == count { break }
        }
        return picked
    }
}

extension W42NeutrinoDraftAndFermionKVTests {
    @Test(
        "#228 bit-exact greedy parity: NeutrinoInkling2SpeculativeRunner matches Inkling2Model solo for 16 tokens on stock KV and 4-bit Fermion-KV",
        arguments: [4, 16]
    )
    func greedyParityAcrossDraftDepthsAndFermionKV(maxSteps: Int) throws {
        let model = try Self.makeInkling2()
        let draftHead = try Self.makeDraftHead(for: model, maxDraftTokens: 16, seed: 42_100 + UInt64(maxSteps))

        let soloStockCache = try model.newCache(parameters: nil)
        let soloStockTokens = try Self.generateSoloGreedy(
            model: model, promptTokens: Self.samplePrompt, maxNewTokens: 16, cache: soloStockCache
        )
        let specStockCache = NeutrinoInkling2SpeculativeRunner.makeTargetCache(
            for: model, options: NeutrinoTargetCacheOptions(useFermion4BitKV: false, maxDraftSteps: maxSteps)
        )
        let specStock = try NeutrinoInkling2SpeculativeRunner.generate(
            model: model,
            draftHead: draftHead,
            promptTokens: Self.samplePrompt,
            options: NeutrinoSpeculativeOptions(maxNewTokens: 16, maxSteps: maxSteps, temperature: 0, seed: 1783),
            targetCache: specStockCache
        )
        #expect(specStock.generatedTokens == soloStockTokens)
        #expect(specStock.generatedTokens.count == 16)
        #expect(specStock.rounds > 0 && specStock.totalDraftedTokens > 0)
        #expect(specStock.snapshotRollbacks == 0)
        #expect(specStock.finalDraftCacheOffset == specStock.finalTargetCacheOffset - 1)

        let fermionOpts = NeutrinoTargetCacheOptions(useFermion4BitKV: true, groupSize: 32, maxDraftSteps: maxSteps)
        let soloFermionCache = NeutrinoInkling2SpeculativeRunner.makeTargetCache(for: model, options: fermionOpts)
        let soloFermionTokens = try Self.generateSoloGreedy(
            model: model, promptTokens: Self.samplePrompt, maxNewTokens: 16, cache: soloFermionCache
        )
        let specFermionCache = NeutrinoInkling2SpeculativeRunner.makeTargetCache(for: model, options: fermionOpts)
        let specFermion = try NeutrinoInkling2SpeculativeRunner.generate(
            model: model,
            draftHead: draftHead,
            promptTokens: Self.samplePrompt,
            options: NeutrinoSpeculativeOptions(maxNewTokens: 16, maxSteps: maxSteps, temperature: 0, seed: 1783),
            targetCache: specFermionCache
        )
        #expect(specFermion.generatedTokens == soloFermionTokens)
        #expect(specFermion.targetFermionEstimatedBytes > 0)
        #expect(specFermion.snapshotRollbacks == 0)
        #expect(specFermion.finalDraftCacheOffset == specFermion.finalTargetCacheOffset - 1)
    }

    @Test("#228 forced-mismatch parity: 0% acceptance drafts at maxSteps 4 and 16 roll back target and draft caches bit-exactly")
    func forcedMismatchZeroAcceptanceExactRollback() throws {
        let model = try Self.makeInkling2()
        let solo20 = try Self.generateSoloGreedy(
            model: model, promptTokens: Self.samplePrompt, maxNewTokens: 20, cache: try model.newCache(parameters: nil)
        )
        let solo16 = Array(solo20.prefix(16))
        let mismatchShortlist = Self.disjointShortlist(avoiding: solo20, vocabSize: model.vocabularySize, count: 16)
        let badDrafter = try Self.makeDraftHead(
            for: model, maxDraftTokens: 16, shortlistVocabIds: mismatchShortlist, seed: 42_199
        )

        for (steps, targetTokens) in [(4, solo16), (16, solo16), (16, solo20)] {
            let targetCache = NeutrinoInkling2SpeculativeRunner.makeTargetCache(
                for: model, options: NeutrinoTargetCacheOptions(useFermion4BitKV: false, maxDraftSteps: steps)
            )
            let run = try NeutrinoInkling2SpeculativeRunner.generate(
                model: model,
                draftHead: badDrafter,
                promptTokens: Self.samplePrompt,
                options: NeutrinoSpeculativeOptions(maxNewTokens: targetTokens.count, maxSteps: steps, temperature: 0, seed: 7),
                targetCache: targetCache
            )
            #expect(run.generatedTokens == targetTokens)
            #expect(run.totalAcceptedTokens == 0)
            #expect(run.totalRejectedTokens == run.totalDraftedTokens && run.totalRejectedTokens > 0)
            #expect(run.targetTrimmedTokens == run.totalRejectedTokens)
            #expect(run.draftTrimmedTokens > 0)
            #expect(run.snapshotRollbacks == 0)
            #expect(run.finalTargetCacheOffset == Self.samplePrompt.count + targetTokens.count - 1)
            #expect(run.finalDraftCacheOffset == run.finalTargetCacheOffset - 1)
        }

        let defaultCacheRun = try NeutrinoInkling2SpeculativeRunner.generate(
            model: model,
            draftHead: badDrafter,
            promptTokens: Self.samplePrompt,
            options: NeutrinoSpeculativeOptions(maxNewTokens: 20, maxSteps: 16, temperature: 0, seed: 7),
            targetCache: try model.newCache(parameters: nil)
        )
        #expect(defaultCacheRun.generatedTokens == solo20)
        #expect(defaultCacheRun.snapshotRollbacks > 0)
        #expect(defaultCacheRun.finalDraftCacheOffset == defaultCacheRun.finalTargetCacheOffset - 1)
    }
}

extension W42NeutrinoDraftAndFermionKVTests {
    @Test("Partial acceptance verifies 2 accepted and 2 rejected tokens, rolling back both target Fermion-KV and draft caches exactly")
    func partialAcceptanceExactRollbackAndContinuation() throws {
        let model = try Self.makeInkling2()
        let fermionOpts = NeutrinoTargetCacheOptions(useFermion4BitKV: true, groupSize: 32, maxDraftSteps: 4)
        let soloTokens = try Self.generateSoloGreedy(
            model: model,
            promptTokens: Self.samplePrompt,
            maxNewTokens: 16,
            cache: NeutrinoInkling2SpeculativeRunner.makeTargetCache(for: model, options: fermionOpts)
        )
        let draftHead = try Self.makeDraftHead(for: model, maxDraftTokens: 4, seed: 42_155)
        var session = try NeutrinoInkling2SpeculativeRunner.startSession(
            model: model,
            draftHead: draftHead,
            promptTokens: Self.samplePrompt,
            options: NeutrinoSpeculativeOptions(maxNewTokens: 16, maxSteps: 4, temperature: 0, seed: 11),
            targetCache: NeutrinoInkling2SpeculativeRunner.makeTargetCache(for: model, options: fermionOpts)
        )
        #expect(session.generatedTokens == [soloTokens[0]])
        let rolled = try session.draftNext(maxSteps: 4)
        #expect(rolled.count == 4)
        let wrongToken = try #require(Self.disjointShortlist(avoiding: soloTokens, vocabSize: model.vocabularySize, count: 1).first)
        let partialProposal = NeutrinoDraftProposal(
            tokens: [soloTokens[1], soloTokens[2], wrongToken, wrongToken],
            draftLogits: rolled.draftLogits,
            confidences: rolled.confidences,
            disabledByContextCutoff: false
        )
        let verdict = try session.verifyAndRollback(proposal: partialProposal)
        #expect(verdict.acceptedCount == 2 && verdict.rejectedCount == 2)
        #expect(verdict.emittedTokens == [soloTokens[1], soloTokens[2], soloTokens[3]])
        #expect(session.targetCaches.first?.offset == Self.samplePrompt.count + 3)
        #expect(session.draftCaches.first?.offset == Self.samplePrompt.count + 2)
        #expect(session.targetTrimmedTokens == 2 && session.draftTrimmedTokens == 3)

        while !session.isFinished {
            let nextDraft = try session.draftNext()
            _ = try session.verifyAndRollback(proposal: nextDraft)
        }
        let result = session.buildResult()
        #expect(result.generatedTokens == soloTokens)
        #expect(result.totalAcceptedTokens >= 2)
        #expect(result.finalDraftCacheOffset == result.finalTargetCacheOffset - 1)
    }

    @Test("Stochastic temperature > 0 runs deterministically per seed, context cutoff falls back losslessly, and invalid inputs fail closed")
    func stochasticDeterminismCutoffAndValidation() throws {
        let model = try Self.makeInkling2()
        let draftHead = try Self.makeDraftHead(for: model, maxDraftTokens: 4, contextCutoff: 32_768, seed: 42_166)
        let stoOpts = NeutrinoSpeculativeOptions(maxNewTokens: 10, maxSteps: 4, temperature: 0.75, seed: 99_123)
        let runA = try NeutrinoInkling2SpeculativeRunner.generate(
            model: model, draftHead: draftHead, promptTokens: Self.samplePrompt, options: stoOpts
        )
        let runB = try NeutrinoInkling2SpeculativeRunner.generate(
            model: model, draftHead: draftHead, promptTokens: Self.samplePrompt, options: stoOpts
        )
        #expect(runA.generatedTokens == runB.generatedTokens && runA.generatedTokens.count == 10)
        #expect(runA.generatedTokens.allSatisfy { (0 ..< model.vocabularySize).contains($0) })
        #expect(runA.finalDraftCacheOffset == runA.finalTargetCacheOffset - 1)

        let soloTokens = try Self.generateSoloGreedy(
            model: model, promptTokens: Self.samplePrompt, maxNewTokens: 12, cache: try model.newCache(parameters: nil)
        )
        let lowCutoffDraft = try Self.makeDraftHead(for: model, maxDraftTokens: 4, contextCutoff: 8, seed: 42_166)
        let cutoffRun = try NeutrinoInkling2SpeculativeRunner.generate(
            model: model,
            draftHead: lowCutoffDraft,
            promptTokens: Self.samplePrompt,
            options: NeutrinoSpeculativeOptions(maxNewTokens: 12, maxSteps: 4, temperature: 0, seed: 1),
            targetCache: NeutrinoInkling2SpeculativeRunner.makeTargetCache(
                for: model, options: NeutrinoTargetCacheOptions(useFermion4BitKV: false, maxDraftSteps: 4)
            )
        )
        #expect(cutoffRun.draftCutoffTriggered)
        #expect(cutoffRun.generatedTokens == soloTokens)

        #expect(throws: NeutrinoSpeculativeError.emptyPrompt) {
            _ = try NeutrinoInkling2SpeculativeRunner.generate(model: model, draftHead: draftHead, promptTokens: [])
        }
        #expect(throws: NeutrinoSpeculativeError.invalidMaxSteps(17)) {
            _ = try NeutrinoInkling2SpeculativeRunner.generate(
                model: model, draftHead: draftHead, promptTokens: Self.samplePrompt,
                options: NeutrinoSpeculativeOptions(maxNewTokens: 4, maxSteps: 17)
            )
        }
        #expect(throws: NeutrinoSpeculativeError.invalidTemperature(-0.1)) {
            _ = try NeutrinoInkling2SpeculativeRunner.generate(
                model: model, draftHead: draftHead, promptTokens: Self.samplePrompt,
                options: NeutrinoSpeculativeOptions(maxNewTokens: 4, maxSteps: 4, temperature: -0.1)
            )
        }
        #expect(throws: NeutrinoSpeculativeError.invalidTokenID(999, vocabSize: model.vocabularySize)) {
            _ = try NeutrinoInkling2SpeculativeRunner.generate(model: model, draftHead: draftHead, promptTokens: [1, 999])
        }
        #expect(throws: NeutrinoSpeculativeError.self) {
            _ = try NeutrinoInkling2SpeculativeRunner.generate(
                model: model, draftHead: draftHead, promptTokens: Self.samplePrompt, targetCache: []
            )
        }
    }
}

extension W42NeutrinoDraftAndFermionKVTests {
    @Test(
        "Inkling2Fermion4BitKVCache supports incremental 1-token and multi-token updates, exact trim rollback, finite output, and < 0.35x BF16 bytes",
        arguments: [32, 64]
    )
    func fermion4BitRoundTripIncrementalTrimAndByteBudget(groupSize: Int) throws {
        let rng = MLXRandom.RandomState(seed: 42_200 + UInt64(groupSize))
        let allK = MLXRandom.normal([1, 8, 64, 128], dtype: .float32, key: rng).asType(.bfloat16)
        let allV = MLXRandom.normal([1, 8, 64, 128], dtype: .float32, key: rng).asType(.bfloat16)
        eval(allK, allV)

        let cache = Inkling2Fermion4BitKVCache(groupSize: groupSize)
        _ = cache.update(keys: allK[0..., 0..., 0 ..< 48, 0...], values: allV[0..., 0..., 0 ..< 48, 0...])
        for pos in 48 ..< 64 {
            _ = cache.update(keys: allK[0..., 0..., pos ..< (pos + 1), 0...], values: allV[0..., 0..., pos ..< (pos + 1), 0...])
        }
        let (baseK, baseV) = try #require(cache.dequantizedState())
        eval(baseK, baseV)
        #expect(cache.offset == 64 && cache.isTrimmable)
        #expect(baseK.shape == allK.shape && baseV.shape == allV.shape)
        #expect(isFinite(baseK).all().item(Bool.self) && isFinite(baseV).all().item(Bool.self))

        let bf16Bytes = 1 * 8 * 64 * 128 * 2 * 2
        #expect(cache.bf16EquivalentBytes == bf16Bytes)
        let ratio = Double(cache.estimatedBytes) / Double(bf16Bytes)
        #expect(ratio > 0 && ratio < 0.35)
        let bytesBeforeSpec = cache.estimatedBytes

        let flatRef = allK.asType(.float32).reshaped(-1)
        let flatHat = baseK.asType(.float32).reshaped(-1)
        let cosSim = ((flatRef * flatHat).sum() / (sqrt((flatRef * flatRef).sum()) * sqrt((flatHat * flatHat).sum()))).item(Float.self)
        #expect(cosSim > 0.99)

        let specK = MLXRandom.normal([1, 8, 12, 128], dtype: .float32, key: rng).asType(.bfloat16)
        let specV = MLXRandom.normal([1, 8, 12, 128], dtype: .float32, key: rng).asType(.bfloat16)
        _ = cache.update(keys: specK, values: specV)
        #expect(cache.offset == 76 && cache.estimatedBytes > bytesBeforeSpec)
        #expect(cache.trim(12) == 12 && cache.offset == 64)
        #expect(cache.estimatedBytes == bytesBeforeSpec)
        let (rolledK, rolledV) = try #require(cache.dequantizedState())
        eval(rolledK, rolledV)
        #expect(MLX.max(MLX.abs(rolledK.asType(.float32) - baseK.asType(.float32))).item(Float.self) == 0)
        #expect(MLX.max(MLX.abs(rolledV.asType(.float32) - baseV.asType(.float32))).item(Float.self) == 0)
    }

    @Test("Inkling2Fermion4BitKVCache preserves exact unquantized sink and hot-tail zones, rolls back across zones, and restores transactionally")
    func fermion4BitSinkHotTailZonesAndTinyHeadDim() throws {
        let rng = MLXRandom.RandomState(seed: 42_250)
        let keys = MLXRandom.normal([1, 8, 128, 128], dtype: .float32, key: rng).asType(.bfloat16)
        let values = MLXRandom.normal([1, 8, 128, 128], dtype: .float32, key: rng).asType(.bfloat16)
        eval(keys, values)

        let cache = Inkling2Fermion4BitKVCache(groupSize: 64, sinkTokens: 4, hotTailTokens: 4)
        let (outK, outV) = cache.update(keys: keys[0..., 0..., 0 ..< 120, 0...], values: values[0..., 0..., 0 ..< 120, 0...])
        eval(outK, outV)
        let (fullK, fullV) = cache.update(keys: keys[0..., 0..., 120 ..< 128, 0...], values: values[0..., 0..., 120 ..< 128, 0...])
        eval(fullK, fullV)

        #expect(cache.offset == 128 && cache.sinkCount == 4 && cache.quantizedCount == 120 && cache.hotTailCount == 4)
        #expect(MLX.max(MLX.abs(fullK[0..., 0..., 0 ..< 4, 0...].asType(.float32) - keys[0..., 0..., 0 ..< 4, 0...].asType(.float32))).item(Float.self) == 0)
        #expect(MLX.max(MLX.abs(fullV[0..., 0..., 124 ..< 128, 0...].asType(.float32) - values[0..., 0..., 124 ..< 128, 0...].asType(.float32))).item(Float.self) == 0)
        #expect(Double(cache.estimatedBytes) / Double(cache.bf16EquivalentBytes) < 0.35)

        let savedState = cache.state
        let savedMeta = cache.metaState
        let restoredA = Inkling2Fermion4BitKVCache(groupSize: 32, sinkTokens: 4, hotTailTokens: 4)
        restoredA.state = savedState
        restoredA.metaState = savedMeta
        let restoredB = Inkling2Fermion4BitKVCache(groupSize: 32, sinkTokens: 4, hotTailTokens: 4)
        restoredB.metaState = savedMeta
        restoredB.state = savedState
        #expect(restoredA.offset == 128 && restoredB.offset == 128 && restoredA.groupSize == 64 && restoredB.groupSize == 64)
        let (rkA, _) = try #require(restoredA.dequantizedState())
        let (rkB, _) = try #require(restoredB.dequantizedState())
        eval(rkA, rkB)
        #expect(MLX.max(MLX.abs(rkA.asType(.float32) - fullK.asType(.float32))).item(Float.self) == 0)
        #expect(MLX.max(MLX.abs(rkB.asType(.float32) - fullK.asType(.float32))).item(Float.self) == 0)

        restoredA.metaState = ["bad"]
        #expect(restoredA.offset == 128)
        #expect(cache.trim(3) == 3 && cache.hotTailCount == 1 && cache.offset == 125)
        #expect(cache.trim(122) == 122 && cache.hotTailCount == 0 && cache.quantizedCount == 0 && cache.sinkCount == 3)
        #expect(cache.trim(3) == 3 && cache.offset == 0 && cache.estimatedBytes == 0)

        let tinyCache = Inkling2Fermion4BitKVCache(groupSize: 64)
        let tinyK = MLXRandom.normal([1, 2, 12, 16], dtype: .float32, key: rng).asType(.float16)
        let tinyV = MLXRandom.normal([1, 2, 12, 16], dtype: .float32, key: rng).asType(.float16)
        let (deqTinyK, deqTinyV) = tinyCache.update(keys: tinyK, values: tinyV)
        eval(deqTinyK, deqTinyV)
        #expect(deqTinyK.shape == [1, 2, 12, 16] && deqTinyV.shape == [1, 2, 12, 16])
        #expect(isFinite(deqTinyK).all().item(Bool.self) && tinyCache.trim(4) == 4 && tinyCache.offset == 8)
    }
}

extension W42NeutrinoDraftAndFermionKVTests {
    @Test("FermionKVMemoryBudgetCore admits 131,072-token Neutrino-2 with 4.84 GB weights + 131 MB draft head under 6.3 GB on 16 GB Mac")
    func budgetGate131KNeutrino2On16GBMac() throws {
        let est = try FermionKVMemoryBudgetCore.admit(
            contextTokens: FermionKVMemoryBudgetCore.neutrino2TargetContextTokens,
            config: .neutrino2Mac16GB,
            includeDraftHead: true
        )
        #expect(est.contextTokens == 131_072)
        #expect(est.weightBytes == 4_841_920_896)
        #expect(est.draftHeadBytes == 137_539_456)
        #expect(est.globalKVBytes == 1_207_959_552)
        #expect(est.localKVBytes == 47_185_920)
        #expect(est.totalBytes == 6_236_522_752)
        #expect(est.fitsEnvelope && est.fits16GBMacEnvelope && est.fitLevel.fitsResident)
        #expect(est.kvRatioVsBF16 > 0 && est.kvRatioVsBF16 < 0.35)
        #expect(try FermionKVMemoryBudgetCore.maxAdmissibleContextTokens(config: .neutrino2Mac16GB, includeDraftHead: true) == 131_072)

        let g32Config = try FermionKVBudgetConfig(
            architecture: .neutrino2, quantization: .compact4BitG32, footprint: .neutrino2Mac16GB, maxContextTokens: 131_072
        )
        let g32NoDraft = try FermionKVMemoryBudgetCore.admit(contextTokens: 131_072, config: g32Config, includeDraftHead: false)
        #expect(g32NoDraft.fitsEnvelope && g32NoDraft.totalBytes == 6_238_443_904)
        #expect(throws: FermionKVBudgetError.exceedsMemoryEnvelope(requiredBytes: 6_375_983_360, envelopeBytes: 6_300_000_000)) {
            _ = try FermionKVMemoryBudgetCore.admit(contextTokens: 131_072, config: g32Config, includeDraftHead: true)
        }

        let bf16Spec = try FermionKVQuantizationSpec(globalBits: 16, localBits: 16, groupSize: 64)
        let bf16Config = try FermionKVBudgetConfig(
            architecture: .neutrino2, quantization: bf16Spec, footprint: .neutrino2Mac16GB, maxContextTokens: 131_072
        )
        #expect(throws: FermionKVBudgetError.self) {
            _ = try FermionKVMemoryBudgetCore.admit(contextTokens: 131_072, config: bf16Config, includeDraftHead: false)
        }
    }

    @Test("FermionKVMemoryBudgetCore rejects invalid group sizes, invalid bit widths, overflowed context lengths, and malformed JSON payloads")
    func budgetGateRejectsInvalidAndOverflowConfigs() throws {
        for badGroup in [0, 16, 48, 256] {
            #expect(throws: FermionKVBudgetError.invalidGroupSize(badGroup)) {
                _ = try FermionKVQuantizationSpec(globalBits: 4, localBits: 4, groupSize: badGroup)
            }
            #expect(throws: FermionKVBudgetError.invalidGroupSize(badGroup)) {
                _ = try FermionKVMemoryBudgetCore.bytesPerVisitToken(kvHeads: 8, headDim: 128, bits: 4, groupSize: badGroup)
            }
        }
        for badBits in [0, 2, 3, 12] {
            #expect(throws: FermionKVBudgetError.invalidBits(badBits)) {
                _ = try FermionKVQuantizationSpec(globalBits: badBits, localBits: 4, groupSize: 64)
            }
        }
        let nonDivisibleArch = try FermionKVArchitecture(globalVisits: 8, localVisits: 40, localWindow: 1024, kvHeads: 8, headDim: 80)
        #expect(throws: FermionKVBudgetError.self) {
            _ = try FermionKVBudgetConfig(architecture: nonDivisibleArch, quantization: .compact4BitG64)
        }
        #expect(throws: FermionKVBudgetError.invalidContextTokens(-1)) {
            _ = try FermionKVMemoryBudgetCore.admit(contextTokens: -1)
        }
        #expect(throws: FermionKVBudgetError.contextExceedsLimit(requested: 131_073, limit: 131_072)) {
            _ = try FermionKVMemoryBudgetCore.admit(contextTokens: 131_073)
        }
        #expect(throws: FermionKVBudgetError.budgetOverflow("globalKVBytes")) {
            _ = try FermionKVMemoryBudgetCore.estimate(contextTokens: Int.max)
        }
        let hugeMaxConfig = try FermionKVBudgetConfig(maxContextTokens: Int.max)
        #expect(try FermionKVMemoryBudgetCore.maxAdmissibleContextTokens(config: hugeMaxConfig, includeDraftHead: true) == 137_959)

        let encoded = try JSONEncoder().encode(FermionKVBudgetConfig.neutrino2Mac16GB)
        #expect(try JSONDecoder().decode(FermionKVBudgetConfig.self, from: encoded) == .neutrino2Mac16GB)
        let badGroupJSON = Data(#"{"globalBits":4,"localBits":4,"groupSize":24,"sinkTokens":0,"hotTailTokens":0}"#.utf8)
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(FermionKVQuantizationSpec.self, from: badGroupJSON)
        }
        let negKVJSON = Data(#"{"globalBytes":-1,"localBytes":0,"fixedConvBytes":0,"bf16EquivalentBytes":0}"#.utf8)
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(FermionKVBudgetEstimate.KVBreakdown.self, from: negKVJSON)
        }
    }
}

extension W42NeutrinoDraftAndFermionKVTests {
    @Test("An accepted final token remains pending and the unreturned bonus never reaches either cache")
    func roundCappedWithinAcceptedDraft() throws {
        let model = try Self.makeInkling2()
        let head = try Self.makeDraftHead(for: model)
        let solo = try Self.generateSoloGreedy(
            model: model, promptTokens: Self.samplePrompt, maxNewTokens: 3, cache: try model.newCache(parameters: nil)
        )
        try #require(solo.count == 3)
        let proposals = NeutrinoDraftProposal(
            tokens: Array(solo.dropFirst()),
            draftLogits: Array(repeating: Array(repeating: 0, count: model.vocabularySize), count: 2),
            confidences: [1, 1],
            disabledByContextCutoff: false
        )
        var session = try NeutrinoInkling2SpeculativeRunner.startSession(
            model: model, draftHead: head, promptTokens: Self.samplePrompt,
            options: NeutrinoSpeculativeOptions(maxNewTokens: 3, maxSteps: 4, temperature: 0),
            targetCache: try model.newCache(parameters: nil)
        )
        let rollout = try session.draftNext()
        #expect(rollout.count == 1)
        let verdict = try session.verifyAndRollback(proposal: proposals)
        #expect(verdict.acceptedCount == 2 && verdict.kvRollbackCount == 1)
        #expect(verdict.emittedTokens == Array(solo.dropFirst()))
        #expect(session.isFinished && session.generatedTokens == solo)
        #expect(session.pendingToken == solo[2])
        #expect(session.targetCaches.first?.offset == Self.samplePrompt.count + 2)
        #expect(session.draftCaches.first?.offset == Self.samplePrompt.count + 1)
        let prior = session.buildResult()
        let terminal = try session.draftNext()
        #expect(terminal.isEmpty)
        #expect(throws: NeutrinoSpeculativeError.self) {
            _ = try session.verifyAndRollback(proposal: terminal)
        }
        #expect(session.buildResult() == prior)
    }

    @Test("EOS inside an accepted span retains exactly the prefix through EOS, including under a tighter cap")
    func eosInsideAcceptedSpan() {
        let verified = NeutrinoVerificationResult(acceptedCount: 3, emittedTokens: [7, 42, 19, 53], draftedCount: 4)
        let ended = verified.stopping(after: 4, eosTokenID: 42)
        #expect(ended.emittedTokens == [7, 42])
        #expect(ended.acceptedCount == 2 && ended.rejectedCount == 2)
        #expect(ended.kvRollbackCount == 3 && ended.cachedDraftCount == 1)
        let capped = verified.stopping(after: 1, eosTokenID: 42)
        #expect(capped.emittedTokens == [7])
        #expect(capped.acceptedCount == 1 && capped.kvRollbackCount == 4)
        #expect(verified.stopping(after: 8, eosTokenID: 53) == verified)
        #expect(verified.stopping(after: .max, eosTokenID: nil).kvRollbackCount == 1)
    }

    @Test("Malformed and nonfinite draft scores leave a stochastic session reusable")
    func failedProposalPreservesState() throws {
        let model = try Self.makeInkling2()
        let head = try Self.makeDraftHead(for: model)
        var session = try NeutrinoInkling2SpeculativeRunner.startSession(
            model: model, draftHead: head, promptTokens: Self.samplePrompt,
            options: NeutrinoSpeculativeOptions(maxNewTokens: 5, maxSteps: 2, temperature: 0.75)
        )
        let prior = session.buildResult()
        let offsets = session.targetCaches.map { $0.offset }
        for logits in [[Float](), Array(repeating: .nan, count: model.vocabularySize)] {
            let bad = NeutrinoDraftProposal(
                tokens: [5], draftLogits: [logits], confidences: [1], disabledByContextCutoff: false
            )
            #expect(throws: NeutrinoSpeculativeError.self) {
                _ = try session.verifyAndRollback(proposal: bad)
            }
            #expect(session.targetCaches.map { $0.offset } == offsets)
            #expect(session.buildResult() == prior)
        }
        let proposal = try session.draftNext()
        _ = try session.verifyAndRollback(proposal: proposal)
        #expect(session.rounds == 1)
    }
}

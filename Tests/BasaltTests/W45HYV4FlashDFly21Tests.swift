@testable import BasaltInference
import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private struct HYV4FlashDFlyTinySpec {
    var numHiddenLayers: Int = 10
    var swaPattern: [Int] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 0]
    var slidingWindow: Int = 4
    var dflyLayers: Int = 5
    var targetKVLayers: [Int] = [0, 2, 4, 6, 8]
    var logitCorrectionRank: Int = 128

    init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }
}

private struct HYV4FlashDFlyRollbackFixtures {
    let config: HYV4FlashConfiguration
    let targetLayers: [HYV4FlashAttention]
    let drafter: HYV4FlashDFly21Drafter
    let prefix: MLXArray
    let candidateBlock: MLXArray
    let acceptedSlice: MLXArray
    let followUp: MLXArray
    let draftEmbeds: MLXArray
    let nextEmbed: MLXArray
}

private struct HYV4FlashDFlyParityOutputs {
    let targetNext: MLXArray
    let draftHidden: MLXArray
    let draftConfidence: MLXArray
    let targetOffsets: [Int]
    let draftOffsets: [Int]
}

private enum HYV4FlashDFlyTestHelpers {
    static func makeTinyConfig(_ spec: HYV4FlashDFlyTinySpec = HYV4FlashDFlyTinySpec()) -> HYV4FlashConfiguration {
        HYV4FlashConfiguration { cfg in
            cfg.hiddenSize = 32
            cfg.numHiddenLayers = spec.numHiddenLayers
            cfg.vocabSize = 64
            cfg.rmsNormEps = 1e-5
            cfg.sandwichNorm = true
            cfg.numAttentionHeads = 4
            cfg.swaNumAttentionHeads = 4
            cfg.qLoraRank = 16
            cfg.kvLoraRank = 16
            cfg.qkNopeHeadDim = 4
            cfg.qkRopeHeadDim = 8
            cfg.vHeadDim = 4
            cfg.slidingWindow = spec.slidingWindow
            cfg.ropeTheta = 10_000_000
            cfg.swaRopeTheta = 10_000
            cfg.mropeSection = [2, 1, 1]
            cfg.gatedMLA = true
            cfg.learnableSink = true
            cfg.qkNorm = true
            cfg.swaPattern = spec.swaPattern
            cfg.enableIHC = false
            cfg.firstKDenseReplace = spec.numHiddenLayers
            cfg.intermediateSize = 64
            cfg.nRoutedExperts = 0
            cfg.swigluLimit = 10.0
            cfg.compressedIndexer = nil
            cfg.dflyConfig = HYV4FlashDFlyConfig { dfly in
                dfly.blockSize = 8
                dfly.numLayers = spec.dflyLayers
                dfly.targetKVLayers = spec.targetKVLayers
                dfly.intermediateSize = 64
                dfly.enableIHC = false
                dfly.attnCausal = true
                dfly.logitCorrectionRank = spec.logitCorrectionRank
                dfly.logitCorrectionNumSlots = 7
                dfly.hasOwnLMHead = false
            }
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = MLX.abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func runTargetLayers(
        _ layers: [HYV4FlashAttention],
        input: MLXArray,
        caches: [any KVCache]
    ) -> MLXArray {
        var x = input
        for (idx, layer) in layers.enumerated() {
            x = x + layer(x, mask: .causal, cache: caches[idx])
        }
        eval(x)
        return x
    }

    static func makeDeterministicDrafter(
        config: HYV4FlashConfiguration,
        seed: UInt64 = 45
    ) -> HYV4FlashDFly21Drafter {
        let drafter = withRandomState(MLXRandom.RandomState(seed: seed)) {
            HYV4FlashDFly21Drafter(config: config)
        }
        eval(drafter)
        return drafter
    }

    static func makeTargetAttentions(
        config: HYV4FlashConfiguration,
        seed: UInt64 = 101
    ) -> [HYV4FlashAttention] {
        let layers = withRandomState(MLXRandom.RandomState(seed: seed)) {
            (0 ..< config.numHiddenLayers).map { HYV4FlashAttention(config: config, layerIndex: $0) }
        }
        for layer in layers {
            eval(layer)
        }
        return layers
    }

    static func makeRollbackFixtures(slidingWindow: Int) -> HYV4FlashDFlyRollbackFixtures {
        let config = makeTinyConfig(HYV4FlashDFlyTinySpec { spec in
            spec.numHiddenLayers = 4
            spec.swaPattern = [0, 1, 0, 1]
            spec.slidingWindow = slidingWindow
            spec.dflyLayers = 2
            spec.targetKVLayers = [0, 2]
            spec.logitCorrectionRank = 16
        })
        let candidateBlock = MLXRandom.normal([1, 4, config.hiddenSize], key: MLXRandom.key(51)).asType(.float32)
        return HYV4FlashDFlyRollbackFixtures(
            config: config,
            targetLayers: makeTargetAttentions(config: config, seed: 303),
            drafter: makeDeterministicDrafter(config: config, seed: 404),
            prefix: MLXRandom.normal([1, 3, config.hiddenSize], key: MLXRandom.key(50)).asType(.float32),
            candidateBlock: candidateBlock,
            acceptedSlice: candidateBlock[0..., 0 ..< 2, 0...],
            followUp: MLXRandom.normal([1, 1, config.hiddenSize], key: MLXRandom.key(52)).asType(.float32),
            draftEmbeds: MLXRandom.normal([1, 4, config.hiddenSize], key: MLXRandom.key(53)).asType(.float32),
            nextEmbed: MLXRandom.normal([1, 1, config.hiddenSize], key: MLXRandom.key(54)).asType(.float32)
        )
    }
}

@Suite("W45HYV4FlashDFly21Tests", .serialized)
struct W45HYV4FlashDFly21Tests {
    @Test("HYV4FlashDFlyVerifierCore greedy verification preserves exact token identity across full, partial, and zero-accept blocks")
    func greedyVerificationFullPartialAndZeroAccept() {
        let target: [Int32] = [10, 20, 30, 40, 50, 60, 70, 80, 90]

        let full = HYV4FlashDFlyVerifierCore.verifyGreedy(
            draftTokens: [10, 20, 30, 40, 50, 60, 70, 80],
            targetGreedyTokens: target
        )
        #expect(full.acceptedCount == 8)
        #expect(full.acceptedTokens == target)
        #expect(full.rollbackTokens == 0)

        for matchPrefix in [1, 3, 5, 7] {
            var draft = Array(target.prefix(8))
            draft[matchPrefix] = 999
            let partial = HYV4FlashDFlyVerifierCore.verifyGreedy(
                draftTokens: draft,
                targetGreedyTokens: target
            )
            #expect(partial.acceptedCount == matchPrefix)
            #expect(partial.acceptedTokens == Array(target.prefix(matchPrefix + 1)))
            #expect(partial.rollbackTokens == 8 - matchPrefix)
        }

        let zero = HYV4FlashDFlyVerifierCore.verifyGreedy(
            draftTokens: [999, 20, 30, 40, 50, 60, 70, 80],
            targetGreedyTokens: target
        )
        #expect(zero.acceptedCount == 0)
        #expect(zero.acceptedTokens == [10])
        #expect(zero.rollbackTokens == 8)

        let empty = HYV4FlashDFlyVerifierCore.verifyGreedy(draftTokens: [], targetGreedyTokens: [42])
        #expect(empty.acceptedCount == 0)
        #expect(empty.acceptedTokens == [42])
        #expect(empty.rollbackTokens == 0)
    }

    @Test("Multi-round greedy speculative decoding matches target-only greedy oracle and maintains exact KV cache offsets")
    func multiRoundGreedyOracleIdentity() {
        let oracle: [Int32] = (0 ..< 32).map { Int32(100 + $0) }
        let mismatchSchedule = [8, 0, 3, 8, 5, 1, 8]
        var emitted: [Int32] = [oracle[0]]
        var kvOffset = 10
        var round = 0

        while emitted.count < oracle.count {
            let cursor = emitted.count
            let remaining = oracle.count - cursor
            let blockLen = min(8, remaining)
            let mismatchAt = mismatchSchedule[round % mismatchSchedule.count]
            var draft = Array(oracle[cursor ..< (cursor + blockLen)])
            if mismatchAt < blockLen {
                draft[mismatchAt] = -77
            }
            let targetEnd = min(oracle.count, cursor + blockLen + 1)
            let targetWindow = Array(oracle[cursor ..< targetEnd])

            kvOffset += 1 + blockLen
            let verified = HYV4FlashDFlyVerifierCore.verifyGreedy(
                draftTokens: draft,
                targetGreedyTokens: targetWindow
            )
            kvOffset -= verified.rollbackTokens
            emitted.append(contentsOf: verified.acceptedTokens)
            round += 1
        }

        #expect(emitted == oracle)
        #expect(kvOffset == 10 + oracle.count - 1)
    }

    @Test("Leviathan rejection sampling conserves the exact target distribution and computes exact block rollbacks")
    func rejectionSamplingDistributionConservationAndBlockRollbacks() {
        let target: [Float] = [0.05, 0.50, 0.15, 0.25, 0.05]
        let draft: [Float] = [0.35, 0.10, 0.30, 0.20, 0.05]
        let residual = HYV4FlashDFlyVerifierCore.residualDistribution(
            target: target.map(Double.init),
            draft: draft.map(Double.init)
        )
        let sumMin = zip(target, draft).reduce(0.0) { $0 + min(Double($1.0), Double($1.1)) }
        for token in 0 ..< target.count {
            let exact = min(Double(target[token]), Double(draft[token])) + (1.0 - sumMin) * residual[token]
            #expect(abs(exact - Double(target[token])) < 1e-12)
        }

        let grid = 100
        var empirical = [Double](repeating: 0.0, count: target.count)
        let cellWeight = 1.0 / Double(grid * grid)
        for proposed in 0 ..< draft.count {
            let qProb = Double(draft[proposed])
            for uIdx in 0 ..< grid {
                let u = Float((Double(uIdx) + 0.5) / Double(grid))
                for fIdx in 0 ..< grid {
                    let f = Float((Double(fIdx) + 0.5) / Double(grid))
                    let res = HYV4FlashDFlyVerifierCore.verifyRejectionSampling(
                        draftTokens: [Int32(proposed)],
                        draftProbs: [draft],
                        targetProbs: [target],
                        uniformDraws: [u],
                        fallbackDraws: [f]
                    )
                    empirical[Int(res.acceptedTokens[0])] += qProb * cellWeight
                }
            }
        }
        for token in 0 ..< target.count {
            #expect(abs(empirical[token] - Double(target[token])) < 1e-2)
        }

        let draftRows = Array(repeating: draft, count: 8)
        let targetRows = Array(repeating: target, count: 9)
        let fullAccept = HYV4FlashDFlyVerifierCore.verifyRejectionSampling(
            draftTokens: Array(repeating: Int32(1), count: 8),
            draftProbs: draftRows,
            targetProbs: targetRows,
            uniformDraws: Array(repeating: Float(0.5), count: 8),
            fallbackDraws: Array(repeating: Float(0.6), count: 9)
        )
        #expect(fullAccept.acceptedCount == 8)
        #expect(fullAccept.acceptedTokens.count == 9)
        #expect(fullAccept.rollbackTokens == 0)

        let partialReject = HYV4FlashDFlyVerifierCore.verifyRejectionSampling(
            draftTokens: [1, 1, 1, 0, 1, 1, 1, 1],
            draftProbs: draftRows,
            targetProbs: targetRows,
            uniformDraws: [0.5, 0.5, 0.5, 0.9, 0.1, 0.1, 0.1, 0.1],
            fallbackDraws: [0.1, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1]
        )
        #expect(partialReject.acceptedCount == 3)
        #expect(partialReject.acceptedTokens == [1, 1, 1, 1])
        #expect(partialReject.rollbackTokens == 5)
    }

    @Test("Rejection sampling safely handles zero draft probability, zero target probability, NaN draws, and invalid distributions")
    func rejectionSamplingEdgeCasesAndNaNGuards() {
        let zeroDraft = HYV4FlashDFlyVerifierCore.verifyRejectionSampling(
            draftTokens: [0, 1],
            draftProbs: [[0.0, 0.5, 0.5], [0.2, 0.8, 0.0]],
            targetProbs: [[0.4, 0.4, 0.2], [0.1, 0.9, 0.0], [0.3, 0.3, 0.4]],
            uniformDraws: [0.0, 0.0],
            fallbackDraws: [0.1, 0.1]
        )
        #expect(zeroDraft.acceptedCount == 0)
        #expect(zeroDraft.rollbackTokens == 2)
        #expect(zeroDraft.acceptedTokens == [0])

        let zeroTarget = HYV4FlashDFlyVerifierCore.verifyRejectionSampling(
            draftTokens: [0],
            draftProbs: [[0.9, 0.1, 0.0]],
            targetProbs: [[0.0, 0.3, 0.7]],
            uniformDraws: [0.0],
            fallbackDraws: [0.5]
        )
        #expect(zeroTarget.acceptedCount == 0)
        #expect(zeroTarget.acceptedTokens == [2])
        #expect(zeroTarget.rollbackTokens == 1)

        let nanGuard = HYV4FlashDFlyVerifierCore.verifyRejectionSampling(
            draftTokens: [1, 2],
            draftProbs: [[Float.nan, -1.0, Float.infinity], [0.5, 0.5, 0.0]],
            targetProbs: [[Float.nan, 0.0, 1.0], [0.5, 0.5, 0.0]],
            uniformDraws: [Float.nan, 0.1],
            fallbackDraws: [Float.nan, 0.5]
        )
        #expect(nanGuard.acceptedCount == 0)
        #expect(nanGuard.acceptedTokens == [2])
        #expect(nanGuard.rollbackTokens == 2)

        let outOfRange = HYV4FlashDFlyVerifierCore.verifyRejectionSampling(
            draftTokens: [-3],
            draftProbs: [[0.5, 0.5]],
            targetProbs: [[Float.nan, Float.nan]],
            uniformDraws: [0.0],
            fallbackDraws: [0.75]
        )
        #expect(outOfRange.acceptedCount == 0)
        #expect(outOfRange.acceptedTokens == [1])
        #expect(outOfRange.rollbackTokens == 1)
    }
}

extension W45HYV4FlashDFly21Tests {
    @Test("HYV4FlashDFlyConfig defaults match Tencent Hy4.1-Flash DFly 2.1 architecture")
    func dflyConfigDefaultsMatchArchitecture() {
        let defaults = HYV4FlashDFlyConfig()
        #expect(defaults.blockSize == 8)
        #expect(defaults.numLayers == 5)
        #expect(defaults.intermediateSize == 9216)
        #expect(defaults.enableIHC == false)
        #expect(defaults.targetKVLayers == [25, 29, 33, 37, 41])
        #expect(defaults.logitCorrectionNumSlots == 7)
        #expect(defaults.logitCorrectionRank == 128)
    }

    @Test("HYV4FlashDFly21Drafter runs 5-layer forward pass with fuse012, target KV conditioning, and confidence in (0, 1)")
    func drafterFiveLayerForwardAndConfidenceRange() throws {
        let config = try HYV4FlashDFlyTestHelpers.makeTinyConfig().validated()
        let drafter = HYV4FlashDFlyTestHelpers.makeDeterministicDrafter(config: config)
        let targetLayers = HYV4FlashDFlyTestHelpers.makeTargetAttentions(config: config)
        let targetCaches = targetLayers.map { $0.makeCache() }
        let draftCaches = drafter.makeDraftCaches()

        #expect(drafter.dflyLayers.count == 5)
        #expect(drafter.targetKVLayers == [0, 2, 4, 6, 8])
        #expect(draftCaches.count == 5)

        let prefix = MLXRandom.normal([1, 4, config.hiddenSize], key: MLXRandom.key(7)).asType(.float32)
        _ = HYV4FlashDFlyTestHelpers.runTargetLayers(targetLayers, input: prefix, caches: targetCaches)

        let hidden = MLXRandom.normal([1, 8, config.hiddenSize], key: MLXRandom.key(8)).asType(.float32)
        let embeds = MLXRandom.normal([1, 8, config.hiddenSize], key: MLXRandom.key(9)).asType(.float32)
        let stepped = drafter.draftHidden(
            hiddenStates: hidden,
            tokenEmbeddings: embeds,
            targetCaches: targetCaches,
            draftCaches: draftCaches
        )
        let prediction = drafter.predict(
            baseLogits: MLXArray.zeros([1, 8, config.vocabSize]), hidden: stepped, previous: embeds, slot: 0
        )
        eval(stepped, prediction.confidence)

        #expect(stepped.shape == [1, 8, config.hiddenSize])
        #expect(prediction.confidence.shape == [1, 8, 1])
        let confValues = prediction.confidence.asArray(Float.self)
        #expect(confValues.count == 8)
        for value in confValues {
            #expect(value.isFinite)
            #expect(value > 0.0 && value < 1.0)
        }
        #expect(draftCaches.allSatisfy { $0.offset == 8 })
        #expect(targetCaches.allSatisfy { $0.offset == 4 })

        let emptyTargetRun = drafter.draftHidden(
            hiddenStates: hidden,
            tokenEmbeddings: embeds,
            targetCaches: [],
            draftCaches: drafter.makeDraftCaches()
        )
        eval(emptyTargetRun)
        #expect(HYV4FlashDFlyTestHelpers.maxAbsDiff(stepped, emptyTargetRun) > 1e-4)

        try drafter.mtpFusion.update(
            parameters: ModuleParameters.unflattened([("gate1", MLXArray.full([config.hiddenSize], values: MLXArray(Float(0.5))))]),
            verify: [.noUnusedKeys, .shapeMismatch]
        )
        eval(drafter.mtpFusion.gate, drafter.mtpFusion.gate1, drafter.mtpFusion.gate2)
        #expect(abs(drafter.mtpFusion.gate[0].item(Float.self) - 1.0) < 1e-6)
        #expect(abs(drafter.mtpFusion.gate1[0].item(Float.self) - 0.5) < 1e-6)
        #expect(abs(drafter.mtpFusion.gate2[0].item(Float.self) - 0.0) < 1e-6)
    }

    @Test("HYV4FlashDFlyLogitCorrection applies 7-slot rank-128 residual adjustments and clamps out-of-range slots")
    func logitCorrectionSevenSlotRank128AndClamping() throws {
        let config = HYV4FlashDFlyTestHelpers.makeTinyConfig(HYV4FlashDFlyTinySpec { spec in
            spec.dflyLayers = 2
            spec.targetKVLayers = [0, 2]
            spec.logitCorrectionRank = 128
        })
        let drafter = HYV4FlashDFlyTestHelpers.makeDeterministicDrafter(config: config, seed: 77)
        let correction = try #require(drafter.logitCorrection)
        #expect(correction.numSlots == 7)
        #expect(correction.rank == 128)
        #expect(correction.gateProj.weight.shape == [32, 64])
        #expect(correction.downProj.weight.shape == [128, 32])
        #expect(correction.slotScale.shape == [7])

        let scales = MLXArray([Float(0.0), 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
        try correction.update(
            parameters: ModuleParameters.unflattened([("slot_scale", scales)]),
            verify: [.noUnusedKeys, .shapeMismatch]
        )

        let baseLogits = MLXRandom.normal([1, 4, config.vocabSize], key: MLXRandom.key(21)).asType(.float32)
        let hidden = MLXRandom.normal([1, 4, config.hiddenSize], key: MLXRandom.key(22)).asType(.float32)

        let previous = MLXRandom.normal(hidden.shape, key: MLXRandom.key(23)).asType(.float32)
        let features = concatenated([correction.hiddenNorm(hidden), correction.embedNorm(previous)], axis: -1)
        let gate = matmul(features, correction.gateProj.weight.T)
        let mixed = (gate * sigmoid(gate)) * matmul(features, correction.upProj.weight.T)
        let reduced = matmul(mixed, correction.downProj.weight.T)
        let confidence = drafter.confidenceHead.proj
        let bias = try #require(confidence.bias)
        for slot in [-5, 0, 1, 2, 3, 4, 5, 6, 99] {
            let actual = drafter.predict(baseLogits: baseLogits, hidden: hidden, previous: previous, slot: slot)
            let low = reduced * scales[min(max(0, slot), 6)]
            let expected = baseLogits + matmul(low, correction.outProj.weight.T)
            let joined = concatenated([hidden, low], axis: -1)
            let score = sigmoid(matmul(joined, confidence.weight.T) + bias)
            #expect(HYV4FlashDFlyTestHelpers.maxAbsDiff(actual.logits, expected) < 1e-4)
            #expect(HYV4FlashDFlyTestHelpers.maxAbsDiff(actual.confidence, score) < 1e-5)
        }

        var disabled = config
        disabled.dflyConfig?.logitCorrectionRank = 0
        let plain = HYV4FlashDFly21Drafter(config: disabled)
        let output = plain.predict(baseLogits: baseLogits, hidden: hidden, previous: previous, slot: 3)
        #expect(plain.logitCorrection == nil)
        #expect(plain.confidenceHead.proj.weight.shape == [1, config.hiddenSize])
        #expect(HYV4FlashDFlyTestHelpers.maxAbsDiff(output.logits, baseLogits) == 0)
    }
}

extension W45HYV4FlashDFly21Tests {
    @Test("Combined PrefixCache + DFly + SWA cache-trim rollback preserves exact parity before and across SWA wrap (DJ-21)")
    func prefixCacheDFlySWARollbackParity() throws {
        verifyPrefixDFlySWAParity(slidingWindow: 4, expectSnapshotRollback: true)
        verifyPrefixDFlySWAParity(slidingWindow: 16, expectSnapshotRollback: false)
    }

    private func verifyPrefixDFlySWAParity(slidingWindow: Int, expectSnapshotRollback: Bool) {
        let fixtures = HYV4FlashDFlyTestHelpers.makeRollbackFixtures(slidingWindow: slidingWindow)
        let cold = runColdReference(fixtures)
        let spec = runSpeculativeRollback(fixtures, expectSnapshotRollback: expectSnapshotRollback)
        #expect(spec.targetOffsets == cold.targetOffsets)
        #expect(spec.draftOffsets == cold.draftOffsets)
        #expect(HYV4FlashDFlyTestHelpers.maxAbsDiff(spec.targetNext, cold.targetNext) < 1e-4)
        #expect(HYV4FlashDFlyTestHelpers.maxAbsDiff(spec.draftHidden, cold.draftHidden) < 1e-4)
        #expect(HYV4FlashDFlyTestHelpers.maxAbsDiff(spec.draftConfidence, cold.draftConfidence) < 1e-4)
    }

    private func runColdReference(_ fixtures: HYV4FlashDFlyRollbackFixtures) -> HYV4FlashDFlyParityOutputs {
        let targetCaches = fixtures.targetLayers.map { $0.makeCache() }
        _ = HYV4FlashDFlyTestHelpers.runTargetLayers(fixtures.targetLayers, input: fixtures.prefix, caches: targetCaches)
        let draftCaches = fixtures.drafter.makeDraftCaches()
        _ = fixtures.drafter.draftHidden(
            hiddenStates: fixtures.acceptedSlice,
            tokenEmbeddings: fixtures.draftEmbeds[0..., 0 ..< 2, 0...],
            targetCaches: targetCaches,
            draftCaches: draftCaches
        )
        let draftNext = fixtures.drafter.draftHidden(
            hiddenStates: fixtures.followUp,
            tokenEmbeddings: fixtures.nextEmbed,
            targetCaches: targetCaches,
            draftCaches: draftCaches
        )
        _ = HYV4FlashDFlyTestHelpers.runTargetLayers(fixtures.targetLayers, input: fixtures.acceptedSlice, caches: targetCaches)
        let targetNext = HYV4FlashDFlyTestHelpers.runTargetLayers(fixtures.targetLayers, input: fixtures.followUp, caches: targetCaches)
        let prediction = fixtures.drafter.predict(
            baseLogits: MLXArray.zeros([1, 1, fixtures.config.vocabSize]),
            hidden: draftNext, previous: fixtures.nextEmbed, slot: 0
        )
        eval(draftNext, prediction.confidence)
        return HYV4FlashDFlyParityOutputs(
            targetNext: targetNext,
            draftHidden: draftNext,
            draftConfidence: prediction.confidence,
            targetOffsets: targetCaches.map(\.offset),
            draftOffsets: draftCaches.map(\.offset)
        )
    }

    private func runSpeculativeRollback(
        _ fixtures: HYV4FlashDFlyRollbackFixtures,
        expectSnapshotRollback: Bool
    ) -> HYV4FlashDFlyParityOutputs {
        let warmCaches = fixtures.targetLayers.map { $0.makeCache() }
        _ = HYV4FlashDFlyTestHelpers.runTargetLayers(fixtures.targetLayers, input: fixtures.prefix, caches: warmCaches)
        let storedPrefix = PromptCache(warmCaches).trimmedRotatingSnapshot(at: 3, state: nil)
        #expect(storedPrefix.isHybrid)
        #expect(storedPrefix.tokenCount == 3)

        var targetCaches = storedPrefix.layers.map { $0.copy() }
        let draftCaches = fixtures.drafter.makeDraftCaches()
        let needsSnapshot = HYV4FlashDFly21Drafter.requiresSnapshotRollback(caches: targetCaches, pendingTokens: 4)
        #expect(needsSnapshot == expectSnapshotRollback)

        _ = fixtures.drafter.draftHidden(
            hiddenStates: fixtures.candidateBlock,
            tokenEmbeddings: fixtures.draftEmbeds,
            targetCaches: targetCaches,
            draftCaches: draftCaches
        )
        let preVerifySnapshot = needsSnapshot ? targetCaches.map { $0.copy() } : nil
        _ = HYV4FlashDFlyTestHelpers.runTargetLayers(fixtures.targetLayers, input: fixtures.candidateBlock, caches: targetCaches)

        let verified = HYV4FlashDFlyVerifierCore.verifyGreedy(
            draftTokens: [1, 2, 3, 4],
            targetGreedyTokens: [1, 2, 99, 4, 5]
        )
        #expect(verified.acceptedCount == 2)
        #expect(verified.rollbackTokens == 2)

        let needsReplay = HYV4FlashDFly21Drafter.rollbackCaches(
            targetCaches: &targetCaches,
            draftCaches: draftCaches,
            rollbackTokens: verified.rollbackTokens,
            targetSnapshot: preVerifySnapshot
        )
        #expect(needsReplay == expectSnapshotRollback)

        let draftNext = fixtures.drafter.draftHidden(
            hiddenStates: fixtures.followUp,
            tokenEmbeddings: fixtures.nextEmbed,
            targetCaches: storedPrefix.layers,
            draftCaches: draftCaches
        )
        if needsReplay {
            _ = HYV4FlashDFlyTestHelpers.runTargetLayers(fixtures.targetLayers, input: fixtures.acceptedSlice, caches: targetCaches)
        }
        let targetNext = HYV4FlashDFlyTestHelpers.runTargetLayers(fixtures.targetLayers, input: fixtures.followUp, caches: targetCaches)
        let prediction = fixtures.drafter.predict(
            baseLogits: MLXArray.zeros([1, 1, fixtures.config.vocabSize]),
            hidden: draftNext, previous: fixtures.nextEmbed, slot: 0
        )
        eval(draftNext, prediction.confidence)
        return HYV4FlashDFlyParityOutputs(
            targetNext: targetNext,
            draftHidden: draftNext,
            draftConfidence: prediction.confidence,
            targetOffsets: targetCaches.map(\.offset),
            draftOffsets: draftCaches.map(\.offset)
        )
    }
}

import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("NemotronMambaCache opt-in rewind contract, split 2+2 writes and pre-mutation overflow guard (#1692)", .serialized)
struct NemotronMambaRewindContractTests {
    private static func mambaLayers(in cache: [any KVCache]) -> [NemotronMambaCache] {
        cache.compactMap { $0 as? NemotronMambaCache }
    }

    private static func assertCachesMatch(
        _ lhsCache: [any KVCache],
        _ rhsCache: [any KVCache],
        model: NemotronLightningModel,
        continuation: MLXArray
    ) throws {
        for (lhs, rhs) in zip(lhsCache, rhsCache) {
            #expect(lhs.offset == rhs.offset)
            if let lm = lhs as? NemotronMambaCache, let rm = rhs as? NemotronMambaCache {
                let l0 = try #require(lm[0])
                let r0 = try #require(rm[0])
                let l1 = try #require(lm[1])
                let r1 = try #require(rm[1])
                eval(l0, r0, l1, r1)
                #expect(abs(l0.asType(.float32) - r0.asType(.float32)).max().item(Float.self) <= 1e-5)
                #expect(abs(l1.asType(.float32) - r1.asType(.float32)).max().item(Float.self) <= 1e-5)
            }
        }
        let lhsNext = model(continuation, cache: lhsCache)
        let rhsNext = model(continuation, cache: rhsCache)
        eval(lhsNext, rhsNext)
        #expect(abs(lhsNext.asType(.float32) - rhsNext.asType(.float32)).max().item(Float.self) <= 1e-4)
        #expect(argMax(lhsNext, axis: -1).asArray(Int.self) == argMax(rhsNext, axis: -1).asArray(Int.self))
    }

    private static func captureLayerSnapshots(_ cache: [any KVCache]) -> [(offset: Int, c0: MLXArray?, c1: MLXArray?)] {
        cache.map { layer in
            guard let mamba = layer as? NemotronMambaCache else {
                return (layer.offset, nil, nil)
            }
            return (mamba.offset, mamba[0].map { contiguous($0) }, mamba[1].map { contiguous($0) })
        }
    }

    private static func assertSnapshotsUnchanged(
        _ cache: [any KVCache],
        expected: [(offset: Int, c0: MLXArray?, c1: MLXArray?)]
    ) throws {
        for (layer, before) in zip(cache, expected) {
            #expect(layer.offset == before.offset)
            if let mamba = layer as? NemotronMambaCache {
                if let b0 = before.c0, let a0 = mamba[0] {
                    eval(b0, a0)
                    #expect(abs(a0.asType(.float32) - b0.asType(.float32)).max().item(Float.self) == 0)
                }
                if let b1 = before.c1, let a1 = mamba[1] {
                    eval(b1, a1)
                    #expect(abs(a1.asType(.float32) - b1.asType(.float32)).max().item(Float.self) == 0)
                }
            }
        }
    }

    @Test("Unarmed ordinary NemotronMambaCache refuses beginRound and pushes zero checkpoints across prefill and decode")
    func unarmedCacheRefusesBeginRoundAndSkipsCheckpoints() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16921)
        let cache = try model.newCache(parameters: nil)
        let mambas = Self.mambaLayers(in: cache)
        #expect(!mambas.isEmpty)
        #expect(mambas.allSatisfy {
            !$0.isRewindArmed && $0.checkpointCount == 0 && !$0.isTrimmable
                && !$0.canTrimNow(1) && $0.isTrimmable(after: 0) && !$0.isTrimmable(after: 4)
        })

        let prompt = MLXArray([Int32(2), 5, 9, 13]).reshaped(1, 4)
        let outPrompt = model(prompt, cache: cache)
        eval(outPrompt)
        #expect(cache.allSatisfy { $0.offset == 4 })
        #expect(mambas.allSatisfy { $0.checkpointCount == 0 && !$0.isTrimmable && !$0.isTrimmable(after: 1) })

        let storage = KVCacheStorage(cache)
        #expect(storage.beginRound(maximumPositions: 4) == nil)
        #expect(cache.allSatisfy { $0.offset == 4 })

        let step = model(MLXArray([Int32(17)]).reshaped(1, 1), cache: cache)
        eval(step)
        #expect(cache.allSatisfy { $0.offset == 5 })
        #expect(mambas.allSatisfy { $0.checkpointCount == 0 && !$0.isTrimmable && !$0.canTrimNow(1) })
    }
}

extension NemotronMambaRewindContractTests {
    @Test("Armed cache after restoreCache handles two successive 2-token non-emitting writes for rollback and partial commit")
    func armedSplitTwoPlusTwoNonEmittingWrites() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16922)
        let prompt = MLXArray([Int32(2), 5, 9, 13]).reshaped(1, 4)
        let firstHalf = MLXArray([Int32(17), 21]).reshaped(1, 2)
        let secondHalf = MLXArray([Int32(25), 29]).reshaped(1, 2)
        let continuation = MLXArray([Int32(41)]).reshaped(1, 1)

        let base = try model.newCache(parameters: nil)
        _ = model(prompt, cache: base)
        let snapshot = model.snapshotCache(base)

        let rollbackCache = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: rollbackCache)
        #expect(Self.mambaLayers(in: rollbackCache).allSatisfy { !$0.isRewindArmed && $0.checkpointCount == 0 })
        let rbStorage = KVCacheStorage(rollbackCache)
        #expect(rbStorage.beginRound(maximumPositions: 4) == nil)

        NemotronLightningModel.armRewind(in: rollbackCache)
        #expect(Self.mambaLayers(in: rollbackCache).allSatisfy {
            $0.isRewindArmed && $0.checkpointCount == 1 && !$0.isTrimmable
                && !$0.canTrimNow(1) && $0.isTrimmable(after: 4)
        })
        let rbRound = try #require(rbStorage.beginRound(maximumPositions: 4))
        let rbOut1 = model(firstHalf, cache: rbRound.caches)
        let rbOut2 = model(secondHalf, cache: rbRound.caches)
        eval(rbOut1, rbOut2)
        #expect(Self.mambaLayers(in: rollbackCache).allSatisfy { $0.checkpointCount == 5 && $0.armedWrittenCount == 4 })
        _ = rbStorage.rollback(rbRound)
        NemotronLightningModel.disarmRewind(in: rollbackCache)
        #expect(Self.mambaLayers(in: rollbackCache).allSatisfy { $0.checkpointCount == 0 && !$0.isRewindArmed })
        let rbRef = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: rbRef)
        try Self.assertCachesMatch(rollbackCache, rbRef, model: model, continuation: continuation)

        let commitCache = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: commitCache)
        NemotronLightningModel.armRewind(in: commitCache)
        let cmStorage = KVCacheStorage(commitCache)
        let cmRound = try #require(cmStorage.beginRound(maximumPositions: 4))
        let cmOut1 = model(firstHalf, cache: cmRound.caches)
        let cmOut2 = model(secondHalf, cache: cmRound.caches)
        eval(cmOut1, cmOut2)
        _ = cmStorage.commit(cmRound, retaining: 1)
        NemotronLightningModel.disarmRewind(in: commitCache)
        let cmRef = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: cmRef)
        _ = model(MLXArray([Int32(17)]).reshaped(1, 1), cache: cmRef)
        try Self.assertCachesMatch(commitCache, cmRef, model: model, continuation: continuation)
    }

    @Test("Armed cache supports widths 1, 4 and 16 for emit on and off, and refuses width 17 and cumulative overflow pre-mutation")
    func widthsAndPreMutationOverflowRefusal() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16923)
        let prompt = MLXArray([Int32(3), 7, 11]).reshaped(1, 3)
        let base = try model.newCache(parameters: nil)
        _ = model(prompt, cache: base)
        let snapshot = model.snapshotCache(base)

        for emitFlag in [false, true] {
            var state = LMOutput.State()
            if emitFlag { state[mtpEmitFlagKey] = true }
            for width in [1, 4, 16] {
                let cache = try model.newCache(parameters: nil)
                model.restoreCache(snapshot, into: cache)
                NemotronLightningModel.armRewind(in: cache)
                let storage = KVCacheStorage(cache)
                let round = try #require(storage.beginRound(maximumPositions: width))
                let tokens = MLXArray((0 ..< width).map { Int32(10 + $0) }).reshaped(1, width)
                let out = model(LMInput.Text(tokens: tokens), cache: round.caches, state: emitFlag ? state : nil)
                eval(out.logits)
                #expect(out.logits.shape == [1, width, 256])
                if emitFlag { #expect(out.state?[mtpLastHiddenStatesKey] != nil) }
                _ = storage.rollback(round)
                #expect(cache.allSatisfy { $0.offset == 3 })
                NemotronLightningModel.disarmRewind(in: cache)
            }
        }

        let overflowCache = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: overflowCache)
        NemotronLightningModel.armRewind(in: overflowCache)
        let overflowStorage = KVCacheStorage(overflowCache)
        #expect(overflowStorage.beginRound(maximumPositions: 17) == nil)
        let before17 = Self.captureLayerSnapshots(overflowCache)
        let wide17 = MLXArray((0 ..< 17).map { Int32(20 + $0) }).reshaped(1, 17)
        let refused17 = model(wide17, cache: overflowCache)
        eval(refused17)
        #expect(refused17.dim(1) == 0)
        try Self.assertSnapshotsUnchanged(overflowCache, expected: before17)

        let cumRound = try #require(overflowStorage.beginRound(maximumPositions: 16))
        let tenTokens = MLXArray((0 ..< 10).map { Int32(40 + $0) }).reshaped(1, 10)
        let tenOut = model(tenTokens, cache: cumRound.caches)
        eval(tenOut)
        let beforeCum = Self.captureLayerSnapshots(overflowCache)
        let sevenTokens = MLXArray((0 ..< 7).map { Int32(50 + $0) }).reshaped(1, 7)
        let refusedCum = model(sevenTokens, cache: cumRound.caches)
        eval(refusedCum)
        #expect(refusedCum.dim(1) == 0)
        try Self.assertSnapshotsUnchanged(overflowCache, expected: beforeCum)
        #expect(Self.mambaLayers(in: overflowCache).allSatisfy { $0.armedWrittenCount == 10 && $0.checkpointCount == 11 })
        _ = overflowStorage.rollback(cumRound)
        #expect(overflowCache.allSatisfy { $0.offset == 3 })
        NemotronLightningModel.disarmRewind(in: overflowCache)
    }

    @Test("Partial arming refuses pre-mutation, copy stays unarmed, full retain and disarm return cleanly to zero checkpoints")
    func partialArmCopyFullRetainAndDisarm() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16924, pattern: "ME*EM")
        let prompt = MLXArray([Int32(2), 6, 10]).reshaped(1, 3)
        let base = try model.newCache(parameters: nil)
        _ = model(prompt, cache: base)
        let snapshot = model.snapshotCache(base)

        let partialCache = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: partialCache)
        let partialMambas = Self.mambaLayers(in: partialCache)
        #expect(partialMambas.count == 2)
        partialMambas[0].armRewind()
        #expect(KVCacheStorage(partialCache).beginRound(maximumPositions: 4) == nil)
        let beforePartial = Self.captureLayerSnapshots(partialCache)
        let refusedPartial = model(MLXArray([Int32(14), 18]).reshaped(1, 2), cache: partialCache)
        eval(refusedPartial)
        #expect(refusedPartial.dim(1) == 0)
        try Self.assertSnapshotsUnchanged(partialCache, expected: beforePartial)
        let copied = try #require(partialMambas[0].copy() as? NemotronMambaCache)
        #expect(!copied.isRewindArmed && copied.checkpointCount == 0 && copied.offset == 3)
        NemotronLightningModel.disarmRewind(in: partialCache)

        let lifecycleCache = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: lifecycleCache)
        NemotronLightningModel.armRewind(in: lifecycleCache)
        let storage = KVCacheStorage(lifecycleCache)
        let fullRound = try #require(storage.beginRound(maximumPositions: 4))
        let four = MLXArray([Int32(12), 16, 20, 24]).reshaped(1, 4)
        let outFull = model(four, cache: fullRound.caches)
        eval(outFull)
        let commitFull = storage.commit(fullRound, retaining: 4)
        #expect(commitFull.committedPositions == 4 && commitFull.discardedPositions == 0)

        let oneRejectRound = try #require(storage.beginRound(maximumPositions: 4))
        let outOne = model(MLXArray([Int32(28), 32, 36, 40]).reshaped(1, 4), cache: oneRejectRound.caches)
        eval(outOne)
        let commitOne = storage.commit(oneRejectRound, retaining: 3)
        #expect(commitOne.committedPositions == 3 && commitOne.discardedPositions == 1)
        #expect(storage.rewindLastRound(2) == 2)
        #expect(lifecycleCache.allSatisfy { $0.offset == 8 })

        NemotronLightningModel.disarmRewind(in: lifecycleCache)
        let ordinaryOut = model(MLXArray([Int32(44)]).reshaped(1, 1), cache: lifecycleCache)
        eval(ordinaryOut)
        #expect(lifecycleCache.allSatisfy { $0.offset == 9 })
        #expect(Self.mambaLayers(in: lifecycleCache).allSatisfy {
            !$0.isRewindArmed && $0.checkpointCount == 0 && !$0.isTrimmable && !$0.isTrimmable(after: 1)
        })
    }
}

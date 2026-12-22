import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("NemotronMambaCache opt-in rewind contract, rotating/masked parity and pre-mutation guards (#1692)", .serialized)
struct NemotronMambaRewindContractTests {
    private static func mambaLayers(in cache: [any KVCache]) -> [NemotronMambaCache] {
        cache.compactMap { $0 as? NemotronMambaCache }
    }

    static func assertCachesMatch(
        _ lhsCache: [any KVCache],
        _ rhsCache: [any KVCache],
        model: NemotronLightningModel,
        continuation: MLXArray
    ) throws {
        for (lhs, rhs) in zip(lhsCache, rhsCache) {
            #expect(lhs.offset == rhs.offset)
            if let lm = lhs as? NemotronMambaCache, let rm = rhs as? NemotronMambaCache {
                #expect((lm[0] == nil) == (rm[0] == nil))
                #expect((lm[1] == nil) == (rm[1] == nil))
                if let l0 = lm[0], let r0 = rm[0] {
                    eval(l0, r0)
                    #expect(abs(l0.asType(.float32) - r0.asType(.float32)).max().item(Float.self) <= 1e-5)
                }
                if let l1 = lm[1], let r1 = rm[1] {
                    eval(l1, r1)
                    #expect(abs(l1.asType(.float32) - r1.asType(.float32)).max().item(Float.self) <= 1e-5)
                }
            }
        }
        let lhsNext = model(continuation, cache: lhsCache)
        let rhsNext = model(continuation, cache: rhsCache)
        eval(lhsNext, rhsNext)
        #expect(abs(lhsNext.asType(.float32) - rhsNext.asType(.float32)).max().item(Float.self) <= 1e-4)
        #expect(argMax(lhsNext, axis: -1).asArray(Int.self) == argMax(rhsNext, axis: -1).asArray(Int.self))
    }

    static func captureLayerSnapshots(_ cache: [any KVCache]) -> [(offset: Int, c0: MLXArray?, c1: MLXArray?)] {
        cache.map { layer in
            guard let mamba = layer as? NemotronMambaCache else {
                return (layer.offset, nil, nil)
            }
            return (mamba.offset, mamba[0].map { contiguous($0) }, mamba[1].map { contiguous($0) })
        }
    }

    static func assertSnapshotsUnchanged(
        _ cache: [any KVCache],
        expected: [(offset: Int, c0: MLXArray?, c1: MLXArray?)]
    ) throws {
        for (layer, before) in zip(cache, expected) {
            #expect(layer.offset == before.offset)
            if let mamba = layer as? NemotronMambaCache {
                #expect((before.c0 == nil) == (mamba[0] == nil))
                #expect((before.c1 == nil) == (mamba[1] == nil))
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

    @Test("Unarmed ordinary cache refuses beginRound, skips checkpoints, and rejects overflow without Int trap")
    func unarmedAndOverflowArithmeticGuard() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16921)
        let cache = try model.newCache(parameters: nil)
        let mambas = Self.mambaLayers(in: cache)
        #expect(!mambas.isEmpty)
        #expect(mambas.allSatisfy {
            !$0.isRewindArmed && $0.checkpointCount == 0 && !$0.isTrimmable
                && !$0.canTrimNow(1) && $0.isTrimmable(after: 0) && !$0.isTrimmable(after: 4)
        })
        let prompt = MLXArray([Int32(2), 5, 9, 13]).reshaped(1, 4)
        eval(model(prompt, cache: cache))
        #expect(cache.allSatisfy { $0.offset == 4 })
        #expect(KVCacheStorage(cache).beginRound(maximumPositions: 4) == nil)
        eval(model(MLXArray([Int32(17)]).reshaped(1, 1), cache: cache))
        #expect(cache.allSatisfy { $0.offset == 5 })
        #expect(mambas.allSatisfy { $0.checkpointCount == 0 && !$0.isTrimmable && !$0.canTrimNow(1) })

        NemotronLightningModel.armRewind(in: cache)
        #expect(mambas.allSatisfy { !$0.isTrimmable(after: Int.max) && !$0.canAcceptArmedWrite(Int.max) })
        #expect(mambas.allSatisfy { !$0.isTrimmable(after: -1) && !$0.canAcceptArmedWrite(-1) })
        eval(model(MLXArray([Int32(21)]).reshaped(1, 1), cache: cache))
        #expect(mambas.allSatisfy { $0.armedWrittenCount == 1 })
        #expect(mambas.allSatisfy { !$0.isTrimmable(after: Int.max) && !$0.canAcceptArmedWrite(Int.max) })
        NemotronLightningModel.disarmRewind(in: cache)
    }
}

extension NemotronMambaRewindContractTests {
    @Test("Armed cache after restoreCache handles split 2+2 non-emitting writes for rollback and partial commit")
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
        let rbStorage = KVCacheStorage(rollbackCache)
        #expect(rbStorage.beginRound(maximumPositions: 4) == nil)
        NemotronLightningModel.armRewind(in: rollbackCache)
        let rbRound = try #require(rbStorage.beginRound(maximumPositions: 4))
        eval(model(firstHalf, cache: rbRound.caches), model(secondHalf, cache: rbRound.caches))
        #expect(Self.mambaLayers(in: rollbackCache).allSatisfy { $0.checkpointCount == 5 && $0.armedWrittenCount == 4 })
        _ = rbStorage.rollback(rbRound)
        NemotronLightningModel.disarmRewind(in: rollbackCache)
        let rbRef = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: rbRef)
        try Self.assertCachesMatch(rollbackCache, rbRef, model: model, continuation: continuation)

        let commitCache = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: commitCache)
        NemotronLightningModel.armRewind(in: commitCache)
        let cmStorage = KVCacheStorage(commitCache)
        let cmRound = try #require(cmStorage.beginRound(maximumPositions: 4))
        eval(model(firstHalf, cache: cmRound.caches), model(secondHalf, cache: cmRound.caches))
        _ = cmStorage.commit(cmRound, retaining: 1)
        NemotronLightningModel.disarmRewind(in: commitCache)
        let cmRef = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: cmRef)
        _ = model(MLXArray([Int32(17)]).reshaped(1, 1), cache: cmRef)
        try Self.assertCachesMatch(commitCache, cmRef, model: model, continuation: continuation)
    }

    @Test("Widths 1, 4 and 16 match continuation parity on emit on/off, and overflow 17 and 10+7 refuse pre-mutation")
    func widthsAndOverflowWithEmitAndContinuation() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16923)
        let prompt = MLXArray([Int32(3), 7, 11]).reshaped(1, 3)
        let continuation = MLXArray([Int32(61)]).reshaped(1, 1)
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
                NemotronLightningModel.disarmRewind(in: cache)
                let ref = try model.newCache(parameters: nil)
                model.restoreCache(snapshot, into: ref)
                try Self.assertCachesMatch(cache, ref, model: model, continuation: continuation)
            }
        }

        for emitFlag in [false, true] {
            try assertOverflowRefused(model: model, snapshot: snapshot, continuation: continuation, emitFlag: emitFlag)
        }
    }

    private func assertOverflowRefused(
        model: NemotronLightningModel,
        snapshot: HybridCacheCheckpoint,
        continuation: MLXArray,
        emitFlag: Bool
    ) throws {
        var state = LMOutput.State()
        if emitFlag { state[mtpEmitFlagKey] = true }
        let cache = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: cache)
        NemotronLightningModel.armRewind(in: cache)
        let storage = KVCacheStorage(cache)
        #expect(storage.beginRound(maximumPositions: 17) == nil)
        let before17 = Self.captureLayerSnapshots(cache)
        let wide17 = MLXArray((0 ..< 17).map { Int32(20 + $0) }).reshaped(1, 17)
        let out17 = model(LMInput.Text(tokens: wide17), cache: cache, state: emitFlag ? state : nil)
        eval(out17.logits)
        #expect(out17.logits.dim(1) == 0 && out17.state == nil)
        try Self.assertSnapshotsUnchanged(cache, expected: before17)

        let cumRound = try #require(storage.beginRound(maximumPositions: 16))
        let tenOut = model(LMInput.Text(tokens: MLXArray((0 ..< 10).map { Int32(40 + $0) }).reshaped(1, 10)), cache: cumRound.caches, state: emitFlag ? state : nil)
        eval(tenOut.logits)
        let beforeCum = Self.captureLayerSnapshots(cache)
        let sevenOut = model(LMInput.Text(tokens: MLXArray((0 ..< 7).map { Int32(50 + $0) }).reshaped(1, 7)), cache: cumRound.caches, state: emitFlag ? state : nil)
        eval(sevenOut.logits)
        #expect(sevenOut.logits.dim(1) == 0 && sevenOut.state == nil)
        try Self.assertSnapshotsUnchanged(cache, expected: beforeCum)
        _ = storage.rollback(cumRound)
        NemotronLightningModel.disarmRewind(in: cache)
        let ref = try model.newCache(parameters: nil)
        model.restoreCache(snapshot, into: ref)
        try Self.assertCachesMatch(cache, ref, model: model, continuation: continuation)
    }
}

extension NemotronMambaRewindContractTests {
    @Test("RotatingKVCache with keep=0 and keep=2 is refused pre-mutation by supportsSpeculativeRewind and canAcceptArmedWrite (#1692)", arguments: [0, 2])
    func rotatingKVCacheRefusedPreMutation(keep: Int) throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16926, pattern: "ME*EM")
        let prompt = MLXArray((0 ..< 8).map { Int32(2 + $0) }).reshaped(1, 8)
        let write = MLXArray([Int32(20), 21]).reshaped(1, 2)
        let cache = try model.newCache(parameters: nil).map { layer -> any KVCache in
            layer is NemotronMambaCache ? layer : RotatingKVCache(maxSize: 6, keep: keep)
        }
        eval(model(prompt, cache: cache))
        #expect(!NemotronLightningModel.supportsSpeculativeRewind(in: cache))
        NemotronLightningModel.armRewind(in: cache)
        #expect(!NemotronLightningModel.canAcceptArmedWrite(in: cache, seqLen: 2))
        let storage = KVCacheStorage(cache)
        let round = try #require(storage.beginRound(maximumPositions: 4))
        #expect(!NemotronLightningModel.canAcceptArmedWrite(in: round.caches, seqLen: 2))
        let before = Self.captureLayerSnapshots(cache)
        let refused = model(write, cache: round.caches)
        eval(refused)
        #expect(refused.dim(1) == 0)
        try Self.assertSnapshotsUnchanged(cache, expected: before)
        _ = storage.rollback(round)
        NemotronLightningModel.disarmRewind(in: cache)
    }

    @Test("KVCacheSimple + NemotronMambaCache staged split 2+2 commit retaining >=2 and rewind matches plain per-step logits and continuation (#1692)")
    func simpleKVStagedSplitParityAndRewind() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16926, pattern: "ME*EM")
        let prompt = MLXArray((0 ..< 8).map { Int32(2 + $0) }).reshaped(1, 8)
        let firstHalf = MLXArray([Int32(20), 21]).reshaped(1, 2)
        let secondHalf = MLXArray([Int32(22), 23]).reshaped(1, 2)
        let continuation = MLXArray([Int32(31)]).reshaped(1, 1)

        let cache = try model.newCache(parameters: nil)
        eval(model(prompt, cache: cache))
        #expect(NemotronLightningModel.supportsSpeculativeRewind(in: cache))
        let refSteps = try model.newCache(parameters: nil)
        eval(model(prompt, cache: refSteps))
        let refFirst = model(firstHalf, cache: refSteps)
        let refSecond = model(secondHalf, cache: refSteps)
        eval(refFirst, refSecond)

        NemotronLightningModel.armRewind(in: cache)
        let storage = KVCacheStorage(cache)
        let round = try #require(storage.beginRound(maximumPositions: 4))
        let stagedFirst = model(firstHalf, cache: round.caches)
        let stagedSecond = model(secondHalf, cache: round.caches)
        eval(stagedFirst, stagedSecond)
        #expect(abs(stagedFirst.asType(.float32) - refFirst.asType(.float32)).max().item(Float.self) <= 1e-4)
        #expect(abs(stagedSecond.asType(.float32) - refSecond.asType(.float32)).max().item(Float.self) <= 1e-4)
        _ = storage.commit(round, retaining: 3)
        #expect(storage.rewindLastRound(1) == 1)
        NemotronLightningModel.disarmRewind(in: cache)

        let refKept = try model.newCache(parameters: nil)
        eval(model(prompt, cache: refKept))
        eval(model(firstHalf, cache: refKept))
        try Self.assertCachesMatch(cache, refKept, model: model, continuation: continuation)
    }

    @Test("Masked NemotronMambaCache refuses admission and forward, partial arm refuses pre-mutation, copy stays unarmed")
    func maskedPartialCopyAndDisarm() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16924, pattern: "ME*EM")
        let maskedCache = try model.newCache(parameters: nil)
        let maskedMambas = Self.mambaLayers(in: maskedCache)
        maskedMambas[0].prepare(lengths: [2])
        NemotronLightningModel.armRewind(in: maskedCache)
        #expect(!maskedMambas[0].isTrimmable(after: 4))
        #expect(KVCacheStorage(maskedCache).beginRound(maximumPositions: 4) == nil)
        #expect(!NemotronLightningModel.canAcceptArmedWrite(in: maskedCache, seqLen: 2))
        let beforeMask = Self.captureLayerSnapshots(maskedCache)
        let maskOut = model(MLXArray([Int32(5), 6]).reshaped(1, 2), cache: maskedCache)
        eval(maskOut)
        #expect(maskOut.dim(1) == 0)
        try Self.assertSnapshotsUnchanged(maskedCache, expected: beforeMask)
        NemotronLightningModel.disarmRewind(in: maskedCache)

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
    }
}

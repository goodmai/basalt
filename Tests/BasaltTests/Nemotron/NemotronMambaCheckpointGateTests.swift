import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Nemotron Mamba checkpoint gating and byte-exact rewind parity (#1692)", .serialized)
struct NemotronMambaCheckpointGateTests {
    private struct LayerByteSnapshot {
        let offset: Int
        let convBytes: [UInt8]?
        let recurrentBytes: [UInt8]?
    }

    private static func mambaLayers(in cache: [any KVCache]) -> [NemotronMambaCache] {
        cache.compactMap { $0 as? NemotronMambaCache }
    }

    private static func rawBytes(of array: MLXArray) -> [UInt8] {
        let flatBytes = contiguous(array).reshaped(-1).view(dtype: .uint8)
        eval(flatBytes)
        return flatBytes.asArray(UInt8.self)
    }

    private static func captureByteSnapshots(_ cache: [any KVCache]) -> [LayerByteSnapshot] {
        mambaLayers(in: cache).map { layer in
            LayerByteSnapshot(
                offset: layer.offset,
                convBytes: layer[0].map(rawBytes),
                recurrentBytes: layer[1].map(rawBytes)
            )
        }
    }

    private static func expectByteSnapshotsEqual(
        _ actual: [LayerByteSnapshot],
        _ expected: [LayerByteSnapshot]
    ) {
        #expect(actual.count == expected.count)
        for (lhs, rhs) in zip(actual, expected) {
            #expect(lhs.offset == rhs.offset)
            #expect(lhs.convBytes == rhs.convBytes)
            #expect(lhs.recurrentBytes == rhs.recurrentBytes)
        }
    }

    @Test("Normal unarmed seqLen=1 decode performs zero checkpoints and matches armed greedy logits and states byte-for-byte")
    func unarmedDecodeSkipsCheckpointsAndMatchesArmedGreedyParity() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16928, pattern: "ME*EM")
        model.train(false)
        let prompt = MLXArray([Int32(2), 5, 9, 13, 17, 21]).reshaped(1, 6)
        let unarmedCache = try model.newCache(parameters: nil)
        let armedCache = try model.newCache(parameters: nil)
        let unarmedMambas = Self.mambaLayers(in: unarmedCache)
        let armedMambas = Self.mambaLayers(in: armedCache)
        #expect(!unarmedMambas.isEmpty)
        #expect(unarmedMambas.count == armedMambas.count)

        var unarmedLogits = model(prompt, cache: unarmedCache)
        var armedLogits = model(prompt, cache: armedCache)
        eval(unarmedLogits, armedLogits)
        #expect(unarmedMambas.allSatisfy { !$0.isRewindArmed && $0.checkpointCount == 0 && !$0.hasCheckpoints })
        #expect(armedMambas.allSatisfy { !$0.isRewindArmed && $0.checkpointCount == 0 && !$0.hasCheckpoints })

        NemotronLightningModel.armRewind(in: armedCache)
        #expect(armedMambas.allSatisfy { $0.isRewindArmed && $0.checkpointCount == 1 && $0.hasCheckpoints })

        for step in 0 ..< 8 {
            let unarmedToken = argMax(unarmedLogits[0..., -1, 0...], axis: -1).item(Int.self)
            let armedToken = argMax(armedLogits[0..., -1, 0...], axis: -1).item(Int.self)
            #expect(unarmedToken == armedToken)

            let nextToken = MLXArray([Int32(unarmedToken)]).reshaped(1, 1)
            unarmedLogits = model(nextToken, cache: unarmedCache)
            armedLogits = model(nextToken, cache: armedCache)
            eval(unarmedLogits, armedLogits)

            #expect(Self.rawBytes(of: unarmedLogits) == Self.rawBytes(of: armedLogits))
            #expect(unarmedMambas.allSatisfy {
                !$0.isRewindArmed && $0.checkpointCount == 0 && !$0.hasCheckpoints && !$0.isTrimmable
            })
            #expect(armedMambas.allSatisfy {
                $0.isRewindArmed && $0.checkpointCount == step + 2 && $0.hasCheckpoints && $0.isTrimmable
            })
            Self.expectByteSnapshotsEqual(
                Self.captureByteSnapshots(unarmedCache),
                Self.captureByteSnapshots(armedCache)
            )
        }
        NemotronLightningModel.disarmRewind(in: armedCache)
    }

    @Test("Active rewind session captures exact snapshots, rewinds byte-for-byte, and resumes zero-checkpoint decode after disarm")
    func activeRewindCapturesAndRewindsStateByteForByte() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16929, pattern: "ME*EM")
        model.train(false)
        let prompt = MLXArray([Int32(3), 7, 11, 15]).reshaped(1, 4)
        let cache = try model.newCache(parameters: nil)
        let mambas = Self.mambaLayers(in: cache)
        eval(model(prompt, cache: cache))
        let preArmSnapshot = Self.captureByteSnapshots(cache)

        NemotronLightningModel.armRewind(in: cache)
        #expect(mambas.allSatisfy { $0.isRewindArmed && $0.checkpointCount == 1 && $0.armedWrittenCount == 0 })

        let stepTokens: [Int32] = [19, 23, 27, 31]
        var stepOneLogitBytes: [UInt8] = []
        var stepTwoSnapshot: [LayerByteSnapshot] = []
        for (index, token) in stepTokens.enumerated() {
            let logits = model(MLXArray([token]).reshaped(1, 1), cache: cache)
            eval(logits)
            if index == 0 { stepOneLogitBytes = Self.rawBytes(of: logits) }
            if index == 1 { stepTwoSnapshot = Self.captureByteSnapshots(cache) }
        }
        #expect(mambas.allSatisfy { $0.checkpointCount == 5 && $0.armedWrittenCount == 4 })

        for layer in cache {
            #expect(layer.trim(2) == 2)
        }
        #expect(mambas.allSatisfy { $0.checkpointCount == 3 && $0.armedWrittenCount == 2 })
        Self.expectByteSnapshotsEqual(Self.captureByteSnapshots(cache), stepTwoSnapshot)

        for layer in cache {
            #expect(layer.trim(2) == 2)
        }
        #expect(mambas.allSatisfy { $0.checkpointCount == 1 && $0.armedWrittenCount == 0 })
        Self.expectByteSnapshotsEqual(Self.captureByteSnapshots(cache), preArmSnapshot)

        NemotronLightningModel.disarmRewind(in: cache)
        #expect(mambas.allSatisfy { !$0.isRewindArmed && $0.checkpointCount == 0 && !$0.hasCheckpoints })

        let replayLogits = model(MLXArray([stepTokens[0]]).reshaped(1, 1), cache: cache)
        eval(replayLogits)
        #expect(Self.rawBytes(of: replayLogits) == stepOneLogitBytes)
        #expect(mambas.allSatisfy { !$0.isRewindArmed && $0.checkpointCount == 0 && !$0.hasCheckpoints })
    }

    @Test("restoreCache disarms rewind and preserves zero-checkpoint decode parity against an unarmed baseline")
    func restoreCacheDisarmsAndResumesZeroCheckpointDecode() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16930, pattern: "ME*EM")
        model.train(false)
        let prompt = MLXArray([Int32(4), 8, 12, 16]).reshaped(1, 4)
        let baselineCache = try model.newCache(parameters: nil)
        eval(model(prompt, cache: baselineCache))
        let snapshot = model.snapshotCache(baselineCache)

        let restoredCache = try model.newCache(parameters: nil)
        NemotronLightningModel.armRewind(in: restoredCache)
        model.restoreCache(snapshot, into: restoredCache)
        let restoredMambas = Self.mambaLayers(in: restoredCache)
        #expect(restoredMambas.allSatisfy { !$0.isRewindArmed && $0.checkpointCount == 0 && !$0.hasCheckpoints })

        for token: Int32 in [20, 24, 28, 32] {
            let input = MLXArray([token]).reshaped(1, 1)
            let baseLogits = model(input, cache: baselineCache)
            let restoredLogits = model(input, cache: restoredCache)
            eval(baseLogits, restoredLogits)
            #expect(Self.rawBytes(of: restoredLogits) == Self.rawBytes(of: baseLogits))
            #expect(restoredMambas.allSatisfy { !$0.isRewindArmed && $0.checkpointCount == 0 && !$0.hasCheckpoints })
        }
        Self.expectByteSnapshotsEqual(
            Self.captureByteSnapshots(restoredCache),
            Self.captureByteSnapshots(baselineCache)
        )
    }

    @Test("Unarmed emit-hidden forward skips Mamba checkpoints across prefill and seqLen=1 decode")
    func emitHiddenUnarmedDecodeSkipsCheckpoints() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16931, pattern: "ME*EM")
        model.train(false)
        let cache = try model.newCache(parameters: nil)
        let mambas = Self.mambaLayers(in: cache)
        var emitState = LMOutput.State()
        emitState[mtpEmitFlagKey] = true

        let prefillOut = model(
            LMInput.Text(tokens: MLXArray([Int32(2), 6, 10, 14]).reshaped(1, 4)),
            cache: cache,
            state: emitState
        )
        eval(prefillOut.logits)
        #expect(prefillOut.state?[mtpLastHiddenStatesKey] != nil)
        #expect(mambas.allSatisfy { !$0.isRewindArmed && $0.checkpointCount == 0 && $0.offset == 4 })

        let stepOut = model(
            LMInput.Text(tokens: MLXArray([Int32(18)]).reshaped(1, 1)),
            cache: cache,
            state: emitState
        )
        eval(stepOut.logits)
        #expect(stepOut.state?[mtpLastHiddenStatesKey] != nil)
        #expect(mambas.allSatisfy { !$0.isRewindArmed && $0.checkpointCount == 0 && $0.offset == 5 })
    }
}

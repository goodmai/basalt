import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W58D10CacheSnapshotDefectTests", .serialized)
struct W58D10CacheSnapshotDefectTests {
    @Test("DSALatentKVCache fails closed on Int.max offset, scalar/low-rank arrays, bad flags, and state-first mismatches without poisoning trim")
    func dsaLatentCacheMalformedSnapshotsFailClosed() {
        let validLat = MLXArray.ones([1, 1, 2, 4], dtype: .float32)
        let oneTokLat = MLXArray.ones([1, 1, 1, 4], dtype: .float32)
        let scalar = MLXArray(Float(1.0))
        let lowRank = MLXArray.ones([1, 2], dtype: .float32)
        let badSeqGate = MLXArray.ones([1, 1, 3, 1], dtype: .float32)

        let baseline = DSALatentKVCache()
        _ = baseline.updateLatent(latent: validLat, kPe: nil)
        let savedMeta = baseline.metaState

        baseline.metaState = [String(Int.max), "0", "0", "0"]
        #expect(baseline.offset == 2 && baseline.metaState == savedMeta)
        baseline.state = [oneTokLat]
        #expect(baseline.offset == 2 && baseline.cachedLatent?.dim(2) == 2)
        baseline.state = [oneTokLat]
        baseline.metaState = [String(Int.max), "0", "0", "0"]
        #expect(baseline.offset == 2 && baseline.cachedLatent?.dim(2) == 2)
        #expect(baseline.trim(1) == 1 && baseline.offset == 1)

        let freshA = DSALatentKVCache()
        freshA.metaState = [String(Int.max), "0", "0", "0"]
        freshA.state = [oneTokLat]
        #expect(freshA.offset == 0 && freshA.cachedLatent == nil && freshA.trim(1) == 0)

        let freshB = DSALatentKVCache()
        freshB.state = [oneTokLat]
        freshB.metaState = [String(Int.max), "0", "0", "0"]
        #expect(freshB.offset == 0 && freshB.cachedLatent == nil && freshB.trim(1) == 0)

        let freshC = DSALatentKVCache()
        freshC.state = [oneTokLat]
        freshC.metaState = ["1", "yes", "0", "0"]
        #expect(freshC.offset == 0 && freshC.cachedLatent == nil)

        for bad in [[scalar], [lowRank], [oneTokLat, badSeqGate]] {
            let legacy = DSALatentKVCache()
            legacy.state = bad
            #expect(legacy.offset == 0 && legacy.cachedLatent == nil)
        }
        let metaBadLen = DSALatentKVCache()
        metaBadLen.metaState = ["1", "0", "0", "1"]
        metaBadLen.state = [oneTokLat, badSeqGate]
        #expect(metaBadLen.offset == 0 && metaBadLen.cachedLatent == nil && metaBadLen.cachedValueGate == nil)
    }

    @Test("CSAHCAKVCache fails closed on overflow metaState, scalar arrays, mode mismatch, bad flags, and length mismatch in both orders")
    func csaHcaCacheMalformedSnapshotsFailClosed() {
        var hcaCfg = CSAHCAConfiguration(
            hiddenSize: 32, numHeads: 2, kvCompressRank: 8, qkNopeHeadDim: 8, qkRopeHeadDim: 0, vHeadDim: 8
        )
        hcaCfg.mode = .hca
        hcaCfg.coarseRank = 4
        hcaCfg.localWindow = 4
        hcaCfg.chunkSize = 2
        let validLocal = MLXArray.ones([1, 1, 2, 8], dtype: .float32)
        let scalar = MLXArray(Float(1.0))

        let badMetas: [[String]] = [
            ["hca", String(Int.max), "0", String(Int.max), "0", "0", "1", "0"],
            ["hca", "0", String(Int.max), "1", "1", "0", "1", "0"],
            ["csa", "2", "2", "0", "1", "0", "0", "0"],
            ["hca", "2", "2", "0", "yes", "0", "0", "0"],
            ["hca", "4", "4", "0", "1", "0", "0", "0"],
        ]
        for badMeta in badMetas {
            let metaFirst = CSAHCAKVCache(config: hcaCfg)
            metaFirst.metaState = badMeta
            metaFirst.state = [validLocal]
            #expect(metaFirst.offset == 0 && metaFirst.localLatent == nil)

            let stateFirst = CSAHCAKVCache(config: hcaCfg)
            stateFirst.state = [validLocal]
            stateFirst.metaState = badMeta
            #expect(stateFirst.offset == 0 && stateFirst.localLatent == nil)
        }

        let scalarLegacy = CSAHCAKVCache(config: hcaCfg)
        scalarLegacy.state = [scalar]
        #expect(scalarLegacy.offset == 0 && scalarLegacy.localLatent == nil)

        let scalarMetaFirst = CSAHCAKVCache(config: hcaCfg)
        scalarMetaFirst.metaState = ["hca", "1", "1", "0", "1", "0", "0", "0"]
        scalarMetaFirst.state = [scalar]
        #expect(scalarMetaFirst.offset == 0 && scalarMetaFirst.localLatent == nil)

        var ropeCfg = hcaCfg
        ropeCfg.qkRopeHeadDim = 4
        let badLegacyPair = CSAHCAKVCache(config: ropeCfg)
        badLegacyPair.state = [validLocal, MLXArray.ones([1, 1, 3, 4], dtype: .float32)]
        #expect(badLegacyPair.offset == 0 && badLegacyPair.localLatent == nil)
    }

    @Test("CSAHCAKVCache rejects wrong widths, non-singleton heads, RoPE/NoPE PE mismatches, and Int32-exceeding ends")
    func csaHcaCacheWidthPEAndInt32BoundsFailClosed() {
        var hcaCfg = CSAHCAConfiguration(
            hiddenSize: 32, numHeads: 2, kvCompressRank: 8, qkNopeHeadDim: 8, qkRopeHeadDim: 0, vHeadDim: 8
        )
        hcaCfg.mode = .hca
        hcaCfg.coarseRank = 4
        hcaCfg.localWindow = 4
        hcaCfg.chunkSize = 2
        var ropeCfg = hcaCfg
        ropeCfg.qkRopeHeadDim = 4

        let validLocal = MLXArray.ones([1, 1, 2, 8], dtype: .float32)
        let wrongWidthLocal = MLXArray.ones([1, 1, 2, 7], dtype: .float32)
        let wrongHeadLocal = MLXArray.ones([1, 2, 2, 8], dtype: .float32)
        let wrongCoarseWidth = MLXArray.ones([1, 1, 1, 5], dtype: .float32)
        let validCoarse = MLXArray.ones([1, 1, 1, 4], dtype: .float32)
        let validPe = MLXArray.ones([1, 1, 2, 4], dtype: .float32)
        let wrongPeWidth = MLXArray.ones([1, 1, 2, 3], dtype: .float32)

        let cases: [(CSAHCAConfiguration, [String], [MLXArray])] = [
            (hcaCfg, ["hca", "2", "2", "0", "1", "0", "0", "0"], [wrongWidthLocal]),
            (hcaCfg, ["hca", "2", "2", "0", "1", "0", "0", "0"], [wrongHeadLocal]),
            (hcaCfg, ["hca", "4", "2", "1", "1", "0", "1", "0"], [validLocal, wrongCoarseWidth]),
            (hcaCfg, ["hca", "2", "2", "0", "1", "1", "0", "0"], [validLocal, validPe]),
            (ropeCfg, ["hca", "2", "2", "0", "1", "0", "0", "0"], [validLocal]),
            (ropeCfg, ["hca", "2", "2", "0", "1", "1", "0", "0"], [validLocal, wrongPeWidth]),
        ]
        for (cfg, meta, arrays) in cases {
            let mFirst = CSAHCAKVCache(config: cfg)
            mFirst.metaState = meta
            mFirst.state = arrays
            #expect(mFirst.offset == 0 && mFirst.localLatent == nil)
            let sFirst = CSAHCAKVCache(config: cfg)
            sFirst.state = arrays
            sFirst.metaState = meta
            #expect(sFirst.offset == 0 && sFirst.localLatent == nil)
        }

        let badLegacyWidth = CSAHCAKVCache(config: hcaCfg)
        badLegacyWidth.state = [wrongWidthLocal]
        #expect(badLegacyWidth.offset == 0 && badLegacyWidth.localLatent == nil)
        let badLegacyMissingPe = CSAHCAKVCache(config: ropeCfg)
        badLegacyMissingPe.state = [validLocal]
        #expect(badLegacyMissingPe.offset == 0 && badLegacyMissingPe.localLatent == nil)

        var hugeChunkCfg = hcaCfg
        hugeChunkCfg.chunkSize = Int(Int32.max) + 1
        let hugeEnd = CSAHCAKVCache(config: hugeChunkCfg)
        hugeEnd.metaState = ["hca", String(Int(Int32.max) + 1), "0", "1", "0", "0", "1", "0"]
        hugeEnd.state = [validCoarse]
        #expect(hugeEnd.offset == 0 && hugeEnd.coarseLatent == nil)
    }
}

import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W45HYV4FlashCompressedIndexerTests", .serialized)
struct W45HYV4FlashCompressedIndexerTests {
    private struct Scenario {
        let batch: Int
        let tq: Int
        let tk: Int
        let offset: Int
        let groupTopK: Int
        let candTopK: Int
    }

    private static func makeIndexer(
        hiddenSize: Int = 32,
        numHeads: Int = 4,
        headDim: Int = 16,
        compressRatio: Int = 4,
        groupTopK: Int = 2,
        candidateTopK: Int = 8
    ) -> HYV4FlashCompressedIndexer {
        let config = HYV4FlashCompressedIndexerConfig {
            $0.numHeads = numHeads
            $0.headDim = headDim
            $0.compressRatio = compressRatio
            $0.keyPooling = "gated"
            $0.groupTopK = groupTopK
            $0.candidateTopK = candidateTopK
            $0.ropeHeadDim = headDim / 2
            $0.intraGroupAPE = true
        }
        return HYV4FlashCompressedIndexer(
            hiddenSize: hiddenSize,
            config: config,
            ropeTheta: 10_000_000,
            mropeSection: [12, 10, 10],
            rmsNormEps: 1e-5
        )
    }

    @Test(arguments: [10_000, 10_000_000])
    func rotaryChannelsUseAdjacentPairs(theta: Int) {
        let channels = (0..<64).map { Float($0 - 31) / 32 }
        let input = MLXArray(channels, [1, 1, 1, 64])
        let positions = HYV4FlashMRoPE.defaultPositions(batchSize: 1, seqLen: 1, offset: 17)
        let actual = HYV4FlashMRoPE.apply(input, positions: positions, mropeSection: [12, 10, 10], theta: Float(theta))
        var expected: [Float] = []
        for i in stride(from: 0, to: 64, by: 2) {
            let angle = 17 / pow(Double(theta), Double(i) / 64)
            let c = Float(cos(angle)), s = Float(sin(angle))
            expected.append(channels[i] * c - channels[i + 1] * s)
            expected.append(channels[i] * s + channels[i + 1] * c)
        }
        #expect(abs(actual - MLXArray(expected)).max().item(Float.self) < 2e-6)
    }

    @Test func rotaryAxesUseIndependentAngles() {
        let input = MLXArray([Float(1), 0, 1, 0, 1, 0], [1, 1, 1, 6])
        let positions = MLXArray([Int32(1), 2, 3], [3, 1, 1])
        let actual = HYV4FlashMRoPE.apply(input, positions: positions, mropeSection: [1, 1, 1], theta: 1000)
        let angles: [Double] = [1, 0.2, 0.03]
        let expected = angles.flatMap { [Float(cos($0)), Float(sin($0))] }
        #expect(abs(actual - MLXArray(expected)).max().item(Float.self) < 1e-6)
    }

    @Test func sparseIndexerRotatesEachPairOnce() throws {
        let config = HYV4FlashCompressedIndexerConfig {
            $0.numHeads = 1
            $0.headDim = 6
            $0.ropeHeadDim = 4
            $0.compressRatio = 1
            $0.groupTopK = 2
            $0.candidateTopK = 2
            $0.keyPooling = "mean"
        }
        let indexer = HYV4FlashCompressedIndexer(hiddenSize: 6, config: config)
        let identity = MLXArray((0..<36).map { $0 % 7 == 0 ? Float(1) : 0 }, [6, 6])
        let q = MLXArray([Float(0), 0, 1, 0, 0, 0], [1, 1, 6])
        try indexer.update(parameters: ModuleParameters.unflattened([
            "query_projection.weight": identity, "token_key_projection.weight": identity,
            "key_value_projection.weight": identity, "head_weight_projection.weight": q.reshaped(1, 6),
        ]), verify: [.noUnusedKeys, .shapeMismatch])
        let keys = MLXArray([Float(0), 0, -1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0], [1, 3, 6])
        let out = indexer.selectCandidates(queriesHidden: q, keysHidden: keys, queryOffset: 2)
        let scores = [-cos(2.0), sin(1.0)]
        let best = scores[1] > scores[0] ? Int32(1) : Int32(0)
        #expect(Set(out.candidateIndices.asArray(Int32.self)) == [2, best])
        #expect(out.candidateMask.asArray(Float.self) == [-1e9, 0, 0])
    }

    @Test("HYV4FlashMRoPE preserves shapes, dtypes, and L2 norms for 1D and 3D interleaved positions and matches identically when T == H == W")
    func mRoPE1DAnd3DShapeNormAndDiagonalIdentity() {
        let pos2D = HYV4FlashMRoPE.defaultPositions(batchSize: 2, seqLen: 6, offset: 4)
        #expect(pos2D.shape == [2, 6])
        #expect(pos2D.dtype == .int32)
        #expect(pos2D.asArray(Int32.self) == [4, 5, 6, 7, 8, 9, 4, 5, 6, 7, 8, 9])
        #expect(HYV4FlashMRoPE.defaultPositions(batchSize: 2, seqLen: 0, offset: 0).shape == [2, 0])

        let x = MLXRandom.normal([2, 3, 6, 64], dtype: .float32, key: MLXRandom.key(4501))
        let pos1D = MLXArray(Int32(4) ..< Int32(10))
        let pos3DDiag = MLX.stacked([pos2D, pos2D, pos2D], axis: 0)
        let section = [12, 10, 10]
        let theta: Float = 10_000_000

        let y1D = HYV4FlashMRoPE.apply(x, positions: pos1D, mropeSection: section, theta: theta)
        let y2D = HYV4FlashMRoPE.apply(x, positions: pos2D, mropeSection: section, theta: theta)
        let y3DDiag = HYV4FlashMRoPE.apply(x, positions: pos3DDiag, mropeSection: section, theta: theta)

        #expect(y1D.shape == [2, 3, 6, 64])
        #expect(y2D.shape == [2, 3, 6, 64])
        #expect(y3DDiag.shape == [2, 3, 6, 64])
        #expect(y1D.dtype == .float32)
        #expect(abs(y1D - y2D).max().item(Float.self) < 1e-6)
        #expect(abs(y2D - y3DDiag).max().item(Float.self) < 1e-6)

        let normBefore = MLX.sqrt((x * x).sum(axis: -1))
        let normAfter = MLX.sqrt((y3DDiag * y3DDiag).sum(axis: -1))
        #expect(abs(normAfter - normBefore).max().item(Float.self) < 1e-4)

        let pos3DMixed = MLX.stacked([pos2D, pos2D + Int32(17), pos2D + Int32(31)], axis: 0)
        let y3DMixed = HYV4FlashMRoPE.apply(x, positions: pos3DMixed, mropeSection: section, theta: theta)
        let normMixed = MLX.sqrt((y3DMixed * y3DMixed).sum(axis: -1))
        #expect(abs(normMixed - normBefore).max().item(Float.self) < 1e-4)
        #expect(abs(y3DMixed - y3DDiag).max().item(Float.self) > 1e-3)
        #expect(abs(y3DMixed[0..., 0..., 0..., 0 ..< 1] - y3DDiag[0..., 0..., 0..., 0 ..< 1]).max().item(Float.self) < 1e-6)

        let xBF16 = x.asType(.bfloat16)
        let yBF16 = HYV4FlashMRoPE.apply(xBF16, positions: pos3DMixed, mropeSection: section, theta: theta)
        #expect(yBF16.dtype == .bfloat16)
        #expect(yBF16.shape == xBF16.shape)
        let empty = MLXArray.zeros([1, 2, 0, 16], dtype: .float32)
        #expect(HYV4FlashMRoPE.apply(empty, positions: pos1D, mropeSection: section, theta: theta).shape == [1, 2, 0, 16])
    }

    @Test("HYV4FlashCompressedIndexer registers exact checkpoint parameter keys and shapes without aliased arrays")
    func checkpointParameterKeysAndShapesMatchContract() throws {
        let indexer = Self.makeIndexer(hiddenSize: 32, numHeads: 4, headDim: 16, compressRatio: 4)
        let params = Dictionary(uniqueKeysWithValues: indexer.parameters().flattened())
        let expectedShapes: [String: [Int]] = [
            "query_projection.weight": [64, 32],
            "key_norm.weight": [16],
            "key_gate_projection.weight": [16, 16],
            "key_value_projection.weight": [16, 16],
            "head_weight_projection.weight": [4, 32],
            "token_key_projection.weight": [16, 32],
            "token_key_norm.weight": [16],
            "intra_group_ape": [4, 16],
        ]
        #expect(Set(params.keys) == Set(expectedShapes.keys))
        for (key, shape) in expectedShapes {
            let tensor = try #require(params[key])
            #expect(tensor.shape == shape)
        }
    }

    @Test("HYV4FlashCompressedIndexer pads non-divisible tails cleanly without leaking padded intra_group_ape slots")
    func tailPaddingWhenSequenceNotDivisibleByCompressRatio() throws {
        for tk in [1, 3, 5, 7, 11] {
            let indexer = Self.makeIndexer(hiddenSize: 24, numHeads: 2, headDim: 16, compressRatio: 4, groupTopK: 2, candidateTopK: 6)
            let ape = MLXRandom.normal([4, 16], dtype: .float32, key: MLXRandom.key(UInt64(4510 + tk)))
            try indexer.update(parameters: ModuleParameters.unflattened(["intra_group_ape": ape]), verify: .noUnusedKeys)
            let hidden = MLXRandom.normal([2, tk, 24], dtype: .float32, key: MLXRandom.key(UInt64(4520 + tk)))
            let out = indexer.selectCandidates(queriesHidden: hidden, keysHidden: hidden, queryOffset: 0)
            #expect(out.candidateIndices.dtype == .int32)
            #expect(out.candidateIndices.shape[0] == 2)
            #expect(out.candidateIndices.shape[1] == tk)
            #expect(out.candidateIndices.shape[2] <= tk)
            #expect(out.candidateMask.shape == [2, 1, tk, tk])
            #expect(MLX.all(MLX.isFinite(out.candidateMask)).item(Bool.self))
            let indices = out.candidateIndices.asArray(Int32.self)
            #expect(indices.allSatisfy { $0 == -1 || ($0 >= 0 && Int($0) < tk) })
        }
        try assertPaddedTailAPEInvariance()
        assertMeanPoolingWithoutAPE()
    }
}

extension W45HYV4FlashCompressedIndexerTests {
    private func assertPaddedTailAPEInvariance() throws {
        let indexerA = Self.makeIndexer(hiddenSize: 24, numHeads: 2, headDim: 16, compressRatio: 4, groupTopK: 1, candidateTopK: 2)
        let indexerB = Self.makeIndexer(hiddenSize: 24, numHeads: 2, headDim: 16, compressRatio: 4, groupTopK: 1, candidateTopK: 2)
        try indexerB.update(parameters: indexerA.parameters(), verify: .all)
        let row0 = MLXArray.ones([1, 16], dtype: .float32) * Float(0.25)
        let row1 = MLXArray.ones([1, 16], dtype: .float32) * Float(-0.5)
        let padZero = MLXArray.zeros([2, 16], dtype: .float32)
        let padHuge = MLXArray.ones([2, 16], dtype: .float32) * Float(500.0)
        try indexerA.update(parameters: ModuleParameters.unflattened(["intra_group_ape": concatenated([row0, row1, padZero], axis: 0)]), verify: .noUnusedKeys)
        try indexerB.update(parameters: ModuleParameters.unflattened(["intra_group_ape": concatenated([row0, row1, padHuge], axis: 0)]), verify: .noUnusedKeys)
        let shortHidden = MLXRandom.normal([1, 2, 24], dtype: .float32, key: MLXRandom.key(4535))
        let outA = indexerA.selectCandidates(queriesHidden: shortHidden, keysHidden: shortHidden, queryOffset: 0)
        let outB = indexerB.selectCandidates(queriesHidden: shortHidden, keysHidden: shortHidden, queryOffset: 0)
        #expect(outA.candidateIndices.asArray(Int32.self) == outB.candidateIndices.asArray(Int32.self))
        #expect(abs(outA.candidateMask - outB.candidateMask).max().item(Float.self) == 0)
    }

    private func assertMeanPoolingWithoutAPE() {
        let meanConfig = HYV4FlashCompressedIndexerConfig {
            $0.numHeads = 2
            $0.headDim = 16
            $0.compressRatio = 4
            $0.keyPooling = "mean"
            $0.groupTopK = 2
            $0.candidateTopK = 4
            $0.ropeHeadDim = 8
            $0.intraGroupAPE = false
        }
        let meanIndexer = HYV4FlashCompressedIndexer(hiddenSize: 24, config: meanConfig)
        let meanOut = meanIndexer.selectCandidates(
            queriesHidden: MLXRandom.normal([1, 5, 24], dtype: .float32, key: MLXRandom.key(4536)),
            keysHidden: MLXRandom.normal([1, 5, 24], dtype: .float32, key: MLXRandom.key(4537)),
            queryOffset: 0
        )
        #expect(meanOut.candidateMask.shape == [1, 1, 5, 5])
        #expect(MLX.all(MLX.isFinite(meanOut.candidateMask)).item(Bool.self))
    }

    @Test("Exact #228 parity: when candidateTopK >= Tk the emitted mask equals the standard causal mask with zero dropped valid positions")
    func parityFullCausalMaskWhenCandidateTopKCoversSequence() {
        let scenarios = [
            Scenario(batch: 2, tq: 10, tk: 10, offset: 0, groupTopK: 1, candTopK: 10),
            Scenario(batch: 1, tq: 7, tk: 7, offset: 0, groupTopK: 2, candTopK: 16),
            Scenario(batch: 2, tq: 3, tk: 11, offset: 8, groupTopK: 1, candTopK: 12),
        ]
        for (idx, sc) in scenarios.enumerated() {
            let indexer = Self.makeIndexer(
                hiddenSize: 24,
                numHeads: 4,
                headDim: 16,
                compressRatio: 4,
                groupTopK: sc.groupTopK,
                candidateTopK: sc.candTopK
            )
            let qHidden = MLXRandom.normal([sc.batch, sc.tq, 24], dtype: .float32, key: MLXRandom.key(UInt64(4540 + idx * 2)))
            let kHidden = MLXRandom.normal([sc.batch, sc.tk, 24], dtype: .float32, key: MLXRandom.key(UInt64(4541 + idx * 2)))
            let basePos = HYV4FlashMRoPE.defaultPositions(batchSize: sc.batch, seqLen: sc.tk, offset: 0)
            let pos3D = MLX.stacked([basePos, basePos + Int32(1), basePos + Int32(2)], axis: 0)
            let out = indexer.selectCandidates(
                queriesHidden: qHidden,
                keysHidden: kHidden,
                queryOffset: sc.offset,
                positions: pos3D
            )
            verifyFullCausalMask(out.candidateMask, scenario: sc)
        }
    }

    private func verifyFullCausalMask(_ mask: MLXArray, scenario sc: Scenario) {
        #expect(mask.shape == [sc.batch, 1, sc.tq, sc.tk])
        let maskVals = mask.asArray(Float.self)
        var droppedValid = 0
        var leakedFuture = 0
        for b in 0 ..< sc.batch {
            for q in 0 ..< sc.tq {
                let qPos = sc.offset + q
                for k in 0 ..< sc.tk {
                    let val = maskVals[(b * sc.tq + q) * sc.tk + k]
                    if k <= qPos {
                        if val != 0 { droppedValid += 1 }
                    } else if val != Float(-1e9) {
                        leakedFuture += 1
                    }
                }
            }
        }
        #expect(droppedValid == 0)
        #expect(leakedFuture == 0)
    }
}

extension W45HYV4FlashCompressedIndexerTests {
    @Test("Sparse selection with candidateTopK < Tk keeps at most candidateTopK unmasked keys per query, enforces strict causality, and stays consistent with candidateIndices")
    func sparseSelectionRespectsBudgetAndStrictCausality() {
        let scenarios = [
            Scenario(batch: 2, tq: 15, tk: 15, offset: 0, groupTopK: 2, candTopK: 5),
            Scenario(batch: 1, tq: 1, tk: 15, offset: 14, groupTopK: 2, candTopK: 5),
            Scenario(batch: 2, tq: 4, tk: 15, offset: 11, groupTopK: 2, candTopK: 6),
        ]
        for (idx, sc) in scenarios.enumerated() {
            let indexer = Self.makeIndexer(
                hiddenSize: 24,
                numHeads: 4,
                headDim: 16,
                compressRatio: 4,
                groupTopK: sc.groupTopK,
                candidateTopK: sc.candTopK
            )
            let qHidden = MLXRandom.normal([sc.batch, sc.tq, 24], dtype: .float32, key: MLXRandom.key(UInt64(4560 + idx * 2)))
            let kHidden = MLXRandom.normal([sc.batch, sc.tk, 24], dtype: .float32, key: MLXRandom.key(UInt64(4561 + idx * 2)))
            let out = indexer.selectCandidates(queriesHidden: qHidden, keysHidden: kHidden, queryOffset: sc.offset)
            let repeatOut = indexer.selectCandidates(queriesHidden: qHidden, keysHidden: kHidden, queryOffset: sc.offset)
            #expect(out.candidateIndices.asArray(Int32.self) == repeatOut.candidateIndices.asArray(Int32.self))
            #expect(abs(out.candidateMask - repeatOut.candidateMask).max().item(Float.self) == 0)
            verifySparseSelection(out, scenario: sc)
        }
    }

    private func verifySparseSelection(_ out: HYV4FlashIndexerOutput, scenario sc: Scenario) {
        let kDim = out.candidateIndices.dim(2)
        #expect(kDim <= sc.candTopK)
        #expect(kDim <= sc.tk)
        let maskVals = out.candidateMask.asArray(Float.self)
        let idxVals = out.candidateIndices.asArray(Int32.self)
        for b in 0 ..< sc.batch {
            for q in 0 ..< sc.tq {
                let maxAllowed = sc.offset + q
                var unmaskedKeys: Set<Int> = []
                for k in 0 ..< sc.tk {
                    let v = maskVals[(b * sc.tq + q) * sc.tk + k]
                    if v == 0 {
                        #expect(k <= maxAllowed)
                        unmaskedKeys.insert(k)
                    } else {
                        #expect(v == Float(-1e9))
                    }
                }
                #expect(unmaskedKeys.count >= 1)
                #expect(unmaskedKeys.count <= min(sc.candTopK, min(maxAllowed + 1, sc.tk)))
                var indexKeys: Set<Int> = []
                for j in 0 ..< kDim {
                    let chosen = Int(idxVals[(b * sc.tq + q) * kDim + j])
                    if chosen >= 0 {
                        #expect(chosen < sc.tk)
                        #expect(chosen <= maxAllowed)
                        #expect(indexKeys.insert(chosen).inserted)
                    } else {
                        #expect(chosen == -1)
                    }
                }
                #expect(indexKeys == unmaskedKeys)
            }
        }
    }

    @Test("Empty inputs and zero candidateTopK return valid empty indices without crashing")
    func emptyAndZeroBudgetGuards() {
        let indexer = Self.makeIndexer(hiddenSize: 16, numHeads: 2, headDim: 8, compressRatio: 4, groupTopK: 1, candidateTopK: 4)
        let emptyQ = MLXArray.zeros([1, 0, 16], dtype: .float32)
        let validK = MLXArray.zeros([1, 4, 16], dtype: .float32)
        let emptyOut = indexer.selectCandidates(queriesHidden: emptyQ, keysHidden: validK, queryOffset: 0)
        #expect(emptyOut.candidateIndices.shape == [1, 0, 0])
        #expect(emptyOut.candidateMask.shape == [1, 1, 0, 4])

        let zeroCfg = HYV4FlashCompressedIndexerConfig {
            $0.numHeads = 2
            $0.headDim = 8
            $0.compressRatio = 4
            $0.groupTopK = 1
            $0.candidateTopK = 0
            $0.ropeHeadDim = 4
        }
        let zeroIndexer = HYV4FlashCompressedIndexer(hiddenSize: 16, config: zeroCfg)
        let zeroOut = zeroIndexer.selectCandidates(queriesHidden: validK, keysHidden: validK, queryOffset: 0)
        #expect(zeroOut.candidateIndices.shape == [1, 4, 0])
        #expect(zeroOut.candidateMask.shape == [1, 1, 4, 4])
        #expect(zeroOut.candidateMask.asArray(Float.self).allSatisfy { $0 == Float(-1e9) })
    }
}

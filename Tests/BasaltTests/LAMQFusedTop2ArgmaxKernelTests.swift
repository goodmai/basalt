import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum Top2TestOracle {
    static func packBitStream(_ codes: [UInt32], rows: Int, inFeatures k: Int, bits: Int) -> MLXArray {
        let bpr = (k * bits + 7) / 8
        var bytes = [UInt8](repeating: 0, count: rows * bpr)
        let mask = UInt64((1 << bits) - 1)
        for r in 0 ..< rows {
            for c in 0 ..< k {
                let bitPos = c * bits
                let byteIdx = r * bpr + (bitPos >> 3)
                let shift = bitPos & 7
                let val = UInt64(codes[r * k + c]) & mask
                let shifted = val << UInt64(shift)
                bytes[byteIdx] |= UInt8(truncatingIfNeeded: shifted)
                if shift + bits > 8 {
                    bytes[byteIdx + 1] |= UInt8(truncatingIfNeeded: shifted >> 8)
                }
            }
        }
        return MLXArray(bytes, [rows, bpr])
    }

    static func makeCodebookBucket(
        rows: Int, inFeatures k: Int, bits: Int, groupSize: Int, seed: UInt64
    ) -> LAMQVocabBucket {
        let levels = MLXArray(LAMQCodebooks.gaussianCentroids(count: 1 << bits))
        let count = rows * k
        let raw = (0 ..< count).map { idx -> UInt32 in
            let mix = UInt64(idx) &* 6364136223846793005 &+ seed
            return UInt32((mix >> 24) % UInt64(1 << bits))
        }
        let codes = packBitStream(raw, rows: rows, inFeatures: k, bits: bits)
        let groups = (k + groupSize - 1) / groupSize
        let scales = MLXArray((0 ..< (rows * groups)).map { Float(0.03 + 0.004 * Double($0 % 11)) }).reshaped(rows, groups)
        let layout = LAMQVocabBucketLayout(bits: bits, inFeatures: k, groupSize: groupSize)
        return .codebook(codes: codes, scales: scales, levels: levels, layout: layout)
    }

    static func makeAffineBucket5Bit(
        rows: Int, inFeatures k: Int, groupSize: Int, seed: UInt64
    ) -> LAMQVocabBucket {
        let raw = (0 ..< (rows * k)).map { idx -> UInt32 in
            let mix = UInt64(idx) &* 2862933555777941757 &+ seed
            return UInt32((mix >> 20) & 31)
        }
        let bpr = (k * 5 + 7) / 8
        let wpr = (bpr + 3) / 4
        let u8 = packBitStream(raw, rows: rows, inFeatures: k, bits: 5)
        let padBytes = wpr * 4 - bpr
        let padded = padBytes == 0 ? u8 : concatenated([u8, MLXArray.zeros([rows, padBytes], dtype: .uint8)], axis: 1)
        let codes = padded.view(dtype: .uint32).reshaped(rows, wpr)
        let groups = (k + groupSize - 1) / groupSize
        let scales = MLXArray((0 ..< (rows * groups)).map { Float(0.02 + 0.003 * Double($0 % 7)) }).reshaped(rows, groups)
        let zeros = MLXArray((0 ..< (rows * groups)).map { Float(-0.3 + 0.04 * Double($0 % 9)) }).reshaped(rows, groups)
        let layout = LAMQVocabBucketLayout(bits: 5, inFeatures: k, groupSize: groupSize)
        return .affine(codes: codes, scales: scales, zeroBiases: zeros, layout: layout)
    }

    static func exactSortTop2(logits: MLXArray, rowIds: [UInt32]) -> (scores: [[Float]], ids: [[UInt32]]) {
        let rows = logits.dim(0)
        let vocab = logits.dim(1)
        eval(logits)
        let host = logits.asType(.float32).asArray(Float.self)
        var outScores: [[Float]] = []
        var outIds: [[UInt32]] = []
        for r in 0 ..< rows {
            var pairs: [(score: Float, id: UInt32)] = []
            var seen: Set<UInt32> = []
            pairs.reserveCapacity(vocab)
            for c in 0 ..< vocab {
                let id = rowIds[c]
                if id == UInt32.max || !seen.insert(id).inserted { continue }
                pairs.append((host[r * vocab + c], id))
            }
            pairs.sort { lhs, rhs in
                if lhs.score != rhs.score { return lhs.score > rhs.score }
                return lhs.id < rhs.id
            }
            let first: (score: Float, id: UInt32) = pairs.first ?? (-Float.infinity, UInt32.max)
            let second: (score: Float, id: UInt32) = pairs.count > 1 ? pairs[1] : (-Float.infinity, UInt32.max)
            outScores.append([first.score, second.score])
            outIds.append([first.id, second.id])
        }
        return (outScores, outIds)
    }

    static func assertExactMatch(
        got: LAMQTop2Result, expectedLogits: MLXArray, rowIds: [UInt32], tolerance: Float
    ) {
        let rows = expectedLogits.dim(0)
        let (wantScores, wantIds) = exactSortTop2(logits: expectedLogits, rowIds: rowIds)
        let gotScoresF = got.scores.asType(.float32).reshaped(rows, 2)
        let gotIdsU = got.ids.asType(.uint32).reshaped(rows, 2)
        eval(gotScoresF, gotIdsU)
        let gs = gotScoresF.asArray(Float.self)
        let gi = gotIdsU.asArray(UInt32.self)
        for r in 0 ..< rows {
            #expect(gi[r * 2] == wantIds[r][0])
            #expect(gi[r * 2 + 1] == wantIds[r][1])
            assertScoreEqual(gs[r * 2], wantScores[r][0], tolerance: tolerance)
            assertScoreEqual(gs[r * 2 + 1], wantScores[r][1], tolerance: tolerance)
        }
    }

    private static func assertScoreEqual(_ got: Float, _ want: Float, tolerance: Float) {
        if want.isInfinite {
            #expect(got == want)
        } else {
            #expect(abs(got - want) <= tolerance)
        }
    }

    static func tolerance(for dtype: DType) -> Float {
        switch dtype {
        case .float32: 1e-4
        case .float16: 2e-2
        default: 5e-2
        }
    }
}

@Suite("LAMQ Fused Top-2 Argmax GEMV Metal Kernel (#1393)", .serialized)
struct LAMQFusedTop2ArgmaxKernelTests {
    @Test("Single-row and multi-token codebook 4/5/6/8-bit kernels match materialized matmul and exact top-2 sort",
          arguments: [4, 5, 6, 8], [1, 2, 5, 9])
    func codebookBitWidthsAndMultiTokenParity(bits: Int, batchRows: Int) throws {
        let k = 128
        let vocab = 137
        let bucket = Top2TestOracle.makeCodebookBucket(rows: vocab, inFeatures: k, bits: bits, groupSize: 64, seed: UInt64(bits * 97 + batchRows))
        let wF32 = LAMQFusedTop2ArgmaxKernel.dequantizeBucket(bucket, dtype: .float32)
        for dtype in [DType.float32, .float16, .bfloat16] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(bits * 13 + batchRows))) {
                MLXRandom.normal([batchRows, k])
            }.asType(dtype)
            let got = LAMQFusedTop2ArgmaxKernel.top2(x, buckets: [bucket])
            let logits = matmul(x.asType(.float32), wF32.T)
            let rowIds = (0 ..< vocab).map { UInt32($0) }
            Top2TestOracle.assertExactMatch(
                got: got, expectedLogits: logits, rowIds: rowIds, tolerance: Top2TestOracle.tolerance(for: dtype)
            )
            #expect(got.top1Id.shape == [batchRows] && got.top2Id.shape == [batchRows])
            #expect(got.top1Score.shape == [batchRows] && got.top2Score.shape == [batchRows])
        }
    }

    @Test("Affine quantized 4/6/8-bit MLX.quantized and 5-bit affine match dequantized matmul and exact top-2 sort",
          arguments: [4, 6, 8], [1, 3, 8])
    func affineQuantizedParity(bits: Int, batchRows: Int) throws {
        let k = 128
        let vocab = 96
        let rawW = withRandomState(MLXRandom.RandomState(seed: UInt64(bits * 41 + batchRows))) {
            MLXRandom.normal([vocab, k]) * Float(0.15)
        }.asType(.float16)
        let (wq, sc, zb) = quantized(rawW, groupSize: 64, bits: bits, mode: .affine)
        let rowBias = MLXArray((0 ..< vocab).map { Float($0 % 13) * 0.02 - 0.1 })
        let weights = AffineQuantizedWeights(weight: wq, scales: sc, biases: zb, bias: rowBias, groupSize: 64, bits: bits)
        let deqW = dequantized(wq, scales: sc, biases: zb, groupSize: 64, bits: bits, mode: .affine, dtype: .float32)
        let x = withRandomState(MLXRandom.RandomState(seed: UInt64(batchRows * 19 + bits))) {
            MLXRandom.normal([batchRows, k])
        }.asType(.float16)
        let got = LAMQFusedTop2ArgmaxKernel.top2(x, weights: weights)
        let logits = matmul(x.asType(.float32), deqW.T) + rowBias.reshaped(1, vocab)
        Top2TestOracle.assertExactMatch(
            got: got, expectedLogits: logits, rowIds: (0 ..< vocab).map { UInt32($0) }, tolerance: 2e-2
        )

        let b5 = Top2TestOracle.makeAffineBucket5Bit(rows: vocab, inFeatures: k, groupSize: 64, seed: 505)
        let w5 = LAMQFusedTop2ArgmaxKernel.dequantizeBucket(b5, dtype: .float32)
        let got5 = LAMQFusedTop2ArgmaxKernel.top2(x, buckets: [b5])
        Top2TestOracle.assertExactMatch(
            got: got5, expectedLogits: matmul(x.asType(.float32), w5.T),
            rowIds: (0 ..< vocab).map { UInt32($0) }, tolerance: 2e-2
        )
    }

    @Test("Bucketed mixed-width 4/5/6/8-bit codebook and affine buckets with LAMQCodebooks 3D packing and permuted rowIds")
    func bucketedMixedWidthAndLAMQCodebooksParity() throws {
        let k = 128
        let rawW = withRandomState(MLXRandom.RandomState(seed: 139301)) {
            MLXRandom.normal([40, k]) * Float(0.25)
        }
        let (codes3D, scalesLM) = LAMQCodebooks.encodeLloydMax(rawW, bits: 6, groupSize: 64)
        let levels6 = MLXArray(LAMQCodebooks.gaussianCentroids(count: 64))
        let b0 = LAMQVocabBucket.codebook(
            codes: codes3D, scales: scalesLM, levels: levels6,
            layout: LAMQVocabBucketLayout(bits: 6, inFeatures: k, groupSize: 64)
        )
        let lmRef = LAMQCodebooks.decodeLloydMax(codes: codes3D, scales: scalesLM, shape: [40, k], bits: 6, groupSize: 64, dtype: .float32)
        let b0Deq = LAMQFusedTop2ArgmaxKernel.dequantizeBucket(b0, dtype: .float32)
        let diffLM = abs(lmRef - b0Deq).max()
        eval(diffLM)
        #expect(diffLM.item(Float.self) < 1e-5)
        let b1 = Top2TestOracle.makeCodebookBucket(rows: 35, inFeatures: k, bits: 8, groupSize: k, seed: 801)
        let b2 = Top2TestOracle.makeAffineBucket5Bit(rows: 27, inFeatures: k, groupSize: 32, seed: 502)
        let (wq4, sc4, zb4) = quantized(rawW[0 ..< 25].asType(.float16), groupSize: 64, bits: 4, mode: .affine)
        let b3 = LAMQVocabBucket.affine(
            codes: wq4, scales: sc4, zeroBiases: try #require(zb4),
            layout: LAMQVocabBucketLayout(bits: 4, inFeatures: k, groupSize: 64)
        )
        let buckets = [b0, b1, b2, b3]
        let totalVocab = buckets.reduce(0) { $0 + $1.rows }
        let fullW = concatenated(buckets.map { LAMQFusedTop2ArgmaxKernel.dequantizeBucket($0, dtype: .float32) }, axis: 0)
        let x = withRandomState(MLXRandom.RandomState(seed: 139302)) { MLXRandom.normal([4, k]) }.asType(.float32)
        let logits = matmul(x, fullW.T)
        let got = LAMQFusedTop2ArgmaxKernel.top2(x, buckets: buckets)
        Top2TestOracle.assertExactMatch(
            got: got, expectedLogits: logits, rowIds: (0 ..< totalVocab).map { UInt32($0) }, tolerance: 1e-4
        )

        let permIds = Array((0 ..< totalVocab).reversed()).map { UInt32($0) }
        var offset = 0
        let mappedBuckets = buckets.map { bucket -> LAMQVocabBucket in
            let ids = MLXArray(Array(permIds[offset ..< (offset + bucket.rows)]))
            offset += bucket.rows
            return bucket.kind == .affine
                ? .affine(codes: bucket.codes, scales: bucket.scales, zeroBiases: bucket.zeroBiases!, layout: bucket.layout, rowIds: ids)
                : .codebook(codes: bucket.codes, scales: bucket.scales, levels: bucket.levels!, layout: bucket.layout, rowIds: ids)
        }
        let gotPerm = LAMQFusedTop2ArgmaxKernel.top2(x, buckets: mappedBuckets)
        Top2TestOracle.assertExactMatch(got: gotPerm, expectedLogits: logits, rowIds: permIds, tolerance: 1e-4)
    }

    @Test("Split-K chunk reduction across cs=1,2,4,8 and 1D/3D shapes matches dequantized matmul",
          arguments: [1, 2, 4, 8])
    func splitKReductionAndRankShapesParity(splitK: Int) throws {
        let k = 256
        let b0 = Top2TestOracle.makeCodebookBucket(rows: 45, inFeatures: k, bits: 4, groupSize: 64, seed: 101)
        let b1 = Top2TestOracle.makeAffineBucket5Bit(rows: 37, inFeatures: k, groupSize: 64, seed: 202)
        let fullW = concatenated([
            LAMQFusedTop2ArgmaxKernel.dequantizeBucket(b0, dtype: .float32),
            LAMQFusedTop2ArgmaxKernel.dequantizeBucket(b1, dtype: .float32),
        ], axis: 0)
        let rowIds = (0 ..< 82).map { UInt32($0) }
        let x3D = withRandomState(MLXRandom.RandomState(seed: UInt64(splitK * 77))) {
            MLXRandom.normal([2, 3, k])
        }.asType(.float32)
        let got3D = LAMQFusedTop2ArgmaxKernel.top2(x3D, buckets: [b0, b1], splitK: splitK)
        #expect(got3D.scores.shape == [2, 3, 2] && got3D.ids.shape == [2, 3, 2])
        let logits3D = matmul(x3D.reshaped(6, k), fullW.T)
        Top2TestOracle.assertExactMatch(got: got3D, expectedLogits: logits3D, rowIds: rowIds, tolerance: 1e-4)

        let x1D = x3D[0, 0]
        let got1D = LAMQFusedTop2ArgmaxKernel.top2(x1D, buckets: [b0, b1], splitK: splitK)
        #expect(got1D.scores.shape == [2] && got1D.ids.shape == [2])
        Top2TestOracle.assertExactMatch(got: got1D, expectedLogits: logits3D[0 ..< 1], rowIds: rowIds, tolerance: 1e-4)
    }
}

extension LAMQFusedTop2ArgmaxKernelTests {
    @Test("Tie-breaking selects smallest IDs and guards against duplicate row IDs")
    func tieBreakingAndDuplicateIdGuard() throws {
        let k = 64
        let rows = 40
        let codes = MLXArray.zeros([rows, k / 2], dtype: .uint8)
        let scales = MLXArray.ones([rows, 1], dtype: .float32)
        let levels = MLXArray([Float](repeating: 0.0, count: 16))
        let rowBias = MLXArray((0 ..< rows).map { [3, 9, 17, 29].contains($0) ? Float(2.5) : Float(-10.0) })
        let bucket = LAMQVocabBucket.codebook(
            codes: codes, scales: scales, levels: levels,
            layout: LAMQVocabBucketLayout(bits: 4, inFeatures: k), rowBias: rowBias
        )
        let x = MLXArray.ones([2, k], dtype: .float32)
        let tieGot = LAMQFusedTop2ArgmaxKernel.top2(x, buckets: [bucket], splitK: 2)
        eval(tieGot.ids, tieGot.scores)
        #expect(tieGot.ids.asArray(UInt32.self) == [3, 9, 3, 9])
        #expect(abs(tieGot.scores.asArray(Float.self)[0] - 2.5) < 1e-5)
        #expect(abs(tieGot.scores.asArray(Float.self)[1] - 2.5) < 1e-5)

        let dupIds = MLXArray((0 ..< rows).map { $0 == 9 ? UInt32(3) : UInt32($0) })
        let dupBucket = LAMQVocabBucket.codebook(
            codes: codes, scales: scales, levels: levels,
            layout: LAMQVocabBucketLayout(bits: 4, inFeatures: k), rowBias: rowBias, rowIds: dupIds
        )
        let dupGot = LAMQFusedTop2ArgmaxKernel.top2(x, buckets: [dupBucket])
        eval(dupGot.ids)
        let dIds = dupGot.ids.asArray(UInt32.self)
        #expect(dIds[0] == 3 && dIds[1] == 17)
    }

    @Test("All-negative logits and single-row vocab (V=1) return exact top-2 and -inf sentinel")
    func negativeLogitsAndSingleVocabRow() throws {
        let k = 64
        let rows = 40
        let codes = MLXArray.zeros([rows, k / 2], dtype: .uint8)
        let scales = MLXArray.ones([rows, 1], dtype: .float32)
        let levels = MLXArray([Float](repeating: 0.0, count: 16))
        let negBias = MLXArray((0 ..< rows).map { idx -> Float in
            idx == 12 ? -1.25 : (idx == 34 ? -2.5 : -50.0 - Float(idx))
        })
        let negBucket = LAMQVocabBucket.codebook(
            codes: codes, scales: scales, levels: levels,
            layout: LAMQVocabBucketLayout(bits: 4, inFeatures: k), rowBias: negBias
        )
        let negGot = LAMQFusedTop2ArgmaxKernel.top2(MLXArray.ones([2, k], dtype: .float32), buckets: [negBucket])
        eval(negGot.ids, negGot.scores)
        #expect(negGot.ids.asArray(UInt32.self) == [12, 34, 12, 34])
        #expect(abs(negGot.scores.asArray(Float.self)[0] - (-1.25)) < 1e-5)
        #expect(abs(negGot.scores.asArray(Float.self)[1] - (-2.5)) < 1e-5)

        let singleBucket = LAMQVocabBucket.codebook(
            codes: MLXArray.zeros([1, k / 2], dtype: .uint8),
            scales: MLXArray([Float(1.0)], [1, 1]),
            levels: levels,
            layout: LAMQVocabBucketLayout(bits: 4, inFeatures: k),
            rowBias: MLXArray([Float(-7.5)], [1])
        )
        let singleGot = LAMQFusedTop2ArgmaxKernel.top2(MLXArray.ones([1, k]), buckets: [singleBucket])
        eval(singleGot.ids, singleGot.scores)
        #expect(singleGot.ids.asArray(UInt32.self) == [0, UInt32.max])
        #expect(abs(singleGot.scores.asArray(Float.self)[0] - (-7.5)) < 1e-5)
        #expect(singleGot.scores.asArray(Float.self)[1] == -Float.infinity)
    }

    @Test("Large mixed-width vocab (16,384 rows across 4/5/6/8-bit) matches materialized matmul and exact top-2 sort")
    func largeVocabMixedWidthParity() throws {
        let k = 128
        let buckets = [
            Top2TestOracle.makeCodebookBucket(rows: 2048, inFeatures: k, bits: 8, groupSize: 64, seed: 8001),
            Top2TestOracle.makeCodebookBucket(rows: 4096, inFeatures: k, bits: 6, groupSize: 64, seed: 6002),
            Top2TestOracle.makeAffineBucket5Bit(rows: 4096, inFeatures: k, groupSize: 64, seed: 5003),
            Top2TestOracle.makeCodebookBucket(rows: 6144, inFeatures: k, bits: 4, groupSize: 64, seed: 4004),
        ]
        let totalVocab = buckets.reduce(0) { $0 + $1.rows }
        let fullW = concatenated(buckets.map { LAMQFusedTop2ArgmaxKernel.dequantizeBucket($0, dtype: .float32) }, axis: 0)
        for batchRows in [1, 5] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(139390 + batchRows))) {
                MLXRandom.normal([batchRows, k])
            }.asType(.float16)
            let got = LAMQFusedTop2ArgmaxKernel.top2(x, buckets: buckets)
            let logits = matmul(x.asType(.float32), fullW.T)
            Top2TestOracle.assertExactMatch(
                got: got, expectedLogits: logits, rowIds: (0 ..< totalVocab).map { UInt32($0) }, tolerance: 3e-2
            )
        }
    }

    @Test("Adversarial DJ-12 (<8 elements), odd widths, non-contiguous slices, and CPU fallback")
    func adversarialSmallBuffersOddShapesAndCPUFallback() throws {
        for vocab in [3, 7, 17, 33, 65] {
            for k in [6, 8, 24, 40] {
                let bucket = Top2TestOracle.makeCodebookBucket(
                    rows: vocab, inFeatures: k, bits: 5, groupSize: k == 6 ? 6 : 8, seed: UInt64(vocab * 31 + k)
                )
                let batchRows = vocab == 65 ? 1 : 2
                let xWide = withRandomState(MLXRandom.RandomState(seed: UInt64(vocab + k))) {
                    MLXRandom.normal([batchRows, k + 7])
                }.asType(.float32)
                let xSliced = xWide[0..., 0 ..< k]
                let gotMetal = LAMQFusedTop2ArgmaxKernel.top2(xSliced, buckets: [bucket], splitK: 2)
                let gotCPU = Device.withDefaultDevice(.cpu) {
                    LAMQFusedTop2ArgmaxKernel.top2(xSliced, buckets: [bucket])
                }
                let refW = LAMQFusedTop2ArgmaxKernel.dequantizeBucket(bucket, dtype: .float32)
                let logits = matmul(xSliced, refW.T)
                let rowIds = (0 ..< vocab).map { UInt32($0) }
                Top2TestOracle.assertExactMatch(got: gotMetal, expectedLogits: logits, rowIds: rowIds, tolerance: 1e-4)
                Top2TestOracle.assertExactMatch(got: gotCPU, expectedLogits: logits, rowIds: rowIds, tolerance: 1e-4)
            }
        }
    }

    @Test("TinyModel(.qwen3Small) lm_head quantized top-2 parity across prefill and decode steps (#228)")
    func tinyModelQwen3SmallLMHeadParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let qwen = try #require(model as? Qwen3Model)
        let lmHeadEntry = try #require(qwen.leafModules().flattened().first { $0.0 == "lm_head" }?.1 as? Linear)
        let qHead = try #require(lmHeadEntry.toQuantized(groupSize: 64, bits: 4, mode: .affine) as? QuantizedLinear)
        let deqHead = dequantized(
            qHead.weight, scales: qHead.scales, biases: qHead.biases,
            groupSize: qHead.groupSize, bits: qHead.bits, mode: qHead.mode, dtype: .float32
        )
        let mixedBuckets = [8, 6, 5, 4].enumerated().map { idx, bits -> LAMQVocabBucket in
            let slice = lmHeadEntry.weight[(idx * 64) ..< ((idx + 1) * 64)].asType(.float32)
            let (codes, scales) = LAMQCodebooks.encodeLloydMax(slice, bits: bits, groupSize: 64)
            let levels = MLXArray(LAMQCodebooks.gaussianCentroids(count: 1 << bits))
            return .codebook(codes: codes, scales: scales, levels: levels, layout: LAMQVocabBucketLayout(bits: bits, inFeatures: 64))
        }
        let mixedWeight = concatenated(mixedBuckets.map { LAMQFusedTop2ArgmaxKernel.dequantizeBucket($0, dtype: .float32) }, axis: 0)
        let cache = try qwen.newCache(parameters: nil)
        let prefillHidden = qwen.model(MLXArray([Int32(3), 17, 42, 9]).reshaped(1, 4), cache: cache).reshaped(4, 64)
        let decodeHidden = qwen.model(MLXArray([Int32(19)]).reshaped(1, 1), cache: cache).reshaped(1, 64)
        let rowIds = (0 ..< deqHead.dim(0)).map { UInt32($0) }

        for hidden in [prefillHidden, decodeHidden] {
            let gotAffine = LAMQFusedTop2ArgmaxKernel.top2(hidden, linear: qHead)
            Top2TestOracle.assertExactMatch(
                got: gotAffine, expectedLogits: matmul(hidden.asType(.float32), deqHead.T), rowIds: rowIds, tolerance: 2e-2
            )
            let stockTop1 = argMax(qHead(hidden).asType(.float32), axis: -1).asType(.uint32)
            eval(stockTop1, gotAffine.top1Id)
            #expect(gotAffine.top1Id.asArray(UInt32.self) == stockTop1.asArray(UInt32.self))

            let gotMixed = LAMQFusedTop2ArgmaxKernel.top2(hidden, buckets: mixedBuckets)
            Top2TestOracle.assertExactMatch(
                got: gotMixed, expectedLogits: matmul(hidden.asType(.float32), mixedWeight.T), rowIds: rowIds, tolerance: 2e-2
            )
        }
    }
}

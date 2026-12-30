import BasaltCore
import Foundation
import MLX
import Testing
@testable import BasaltInference

@Suite("W52 MACaQ-VQ bucket accumulation and precomputed LDLQ parity (#1800)")
struct W52MACaQVQBucketAndLDLQParityTests {
    @Test("Chunked one-hot bucket accumulation matches scatter_add across 256/512 buckets and empty bins", arguments: [
        (256, 4, 12_288),
        (512, 4, 8_192),
        (256, 2, 9_000),
        (256, 4, 128),
    ])
    func bucketAccumulationMatchesScatterAdd(bucketCount: Int, dim: Int, count: Int) {
        let key = MLXRandom.key(UInt64(bucketCount * 31 + dim * 7 + count))
        let rawCodes = MLXRandom.randInt(low: 0, high: bucketCount - 4, [count], key: key).asType(.int32)
        let numerIn = MLXRandom.normal([count, dim], dtype: .float32, key: MLXRandom.key(101))
        let denomIn = abs(MLXRandom.normal([count, dim], dtype: .float32, key: MLXRandom.key(202))) + Float(0.05)

        let fast = MACaQBucketAccumulation.accumulatePairs(
            codesFlat: rawCodes, bucketCount: bucketCount, numerValues: numerIn, denomValues: denomIn, chunkSize: 2048)
        let refNumer = MLXArray.zeros([bucketCount, dim], dtype: .float32).at[rawCodes].add(numerIn)
        let refDenom = MLXArray.zeros([bucketCount, dim], dtype: .float32).at[rawCodes].add(denomIn)
        eval(fast.numer, fast.denom, refNumer, refDenom)

        let maxNumErr = abs(fast.numer - refNumer).max().item(Float.self)
        let maxDenErr = abs(fast.denom - refDenom).max().item(Float.self)
        let tailEmpty = fast.denom[(bucketCount - 4) ..< bucketCount].max().item(Float.self)
        #expect(maxNumErr.isFinite && maxNumErr < 1e-3)
        #expect(maxDenErr.isFinite && maxDenErr < 1e-3)
        #expect(tailEmpty == 0)
    }

    @Test("Precomputed whitened LDLQ with blockCols=64 matches blockCols=16 and multi-chunk parity on residual2x8 and singleU8")
    func precomputedLDLQMatchesBlock16AndChunkParity() throws {
        let rows = 32
        let cols = 128
        let w = MLXRandom.normal([rows, cols], dtype: .float32, key: MLXRandom.key(77)) * Float(0.25)
        let basis = MLXRandom.normal([cols, cols], dtype: .float32, key: MLXRandom.key(88)) * Float(0.1)
        let hessian = matmul(basis.T, basis) + eye(cols, dtype: .float32) * Float(0.5)

        for layout in [MACaQVQLayout.residual2x8, .singleU8] {
            let cbShape = layout == .residual2x8 ? [2, 256, 4] : [256, 4]
            let codebook = MLXRandom.normal(cbShape, dtype: .float32, key: MLXRandom.key(99)).asType(.bfloat16)
            let q64 = try MACaQVQHessianRefiner.quantizeBlockLDLQ(
                weight: w, hessian: hessian, codebook: codebook, groupSize: 64, layout: layout,
                options: MACaQBlockLDLQOptions(blockCols: 64, damp: 0.01, rowChunkElements: 33_554_432))
            let q16 = try MACaQVQHessianRefiner.quantizeBlockLDLQ(
                weight: w, hessian: hessian, codebook: codebook, groupSize: 64, layout: layout,
                options: MACaQBlockLDLQOptions(blockCols: 16, damp: 0.01, rowChunkElements: 33_554_432))
            let qChunked = try MACaQVQHessianRefiner.quantizeBlockLDLQ(
                weight: w, hessian: hessian, codebook: codebook, groupSize: 64, layout: layout,
                options: MACaQBlockLDLQOptions(blockCols: 64, damp: 0.01, rowChunkElements: 1024))

            let l64 = MACaQVQHessianRefiner.hessianLoss(
                values: try MACaQVQHessianRefiner.dequantizeV2(q64, dtype: .float32), target: w, hessian: hessian)
            let l16 = MACaQVQHessianRefiner.hessianLoss(
                values: try MACaQVQHessianRefiner.dequantizeV2(q16, dtype: .float32), target: w, hessian: hessian)
            let lChunked = MACaQVQHessianRefiner.hessianLoss(
                values: try MACaQVQHessianRefiner.dequantizeV2(qChunked, dtype: .float32), target: w, hessian: hessian)
            #expect(l64.isFinite && l16.isFinite && lChunked.isFinite)
            #expect(abs(l64 - lChunked) <= 1e-4 * max(l64, 1.0))
            #expect(l64 <= l16 * 1.005 + 1e-5)
        }
    }

    @Test("Precomputed whitened LDLQ preserves monotone Hessian accept guard under cond(H)=1e4")
    func precomputedLDLQIllConditionedHessianGuard() throws {
        let rows = 24
        let cols = 128
        let w = MLXRandom.normal([rows, cols], dtype: .float32, key: MLXRandom.key(301)) * Float(0.3)
        let diagScale = MLXArray((0 ..< cols).map { i in Float(pow(10.0, 4.0 * Double(i) / Double(cols - 1))) })
        let basis = MLXRandom.normal([cols, cols], dtype: .float32, key: MLXRandom.key(302)) * Float(0.05)
        let hessian = matmul(basis.T, basis) + diag(diagScale)
        let cb = MLXRandom.normal([2, 256, 4], dtype: .float32, key: MLXRandom.key(303)).asType(.bfloat16)

        let baseline = try MACaQVQHessianRefiner.quantizeHessianDiagonal(
            weight: w, hDiag: diagonal(hessian), codebook: cb, groupSize: 64, layout: .residual2x8)
        let ldlq = try MACaQVQHessianRefiner.quantizeBlockLDLQ(
            weight: w, hessian: hessian, codebook: cb, groupSize: 64, layout: .residual2x8)
        let baseLoss = MACaQVQHessianRefiner.hessianLoss(
            values: try MACaQVQHessianRefiner.dequantizeV2(baseline, dtype: .float32), target: w, hessian: hessian)
        let ldlqLoss = MACaQVQHessianRefiner.hessianLoss(
            values: try MACaQVQHessianRefiner.dequantizeV2(ldlq, dtype: .float32), target: w, hessian: hessian)
        #expect(baseLoss.isFinite && ldlqLoss.isFinite)
        #expect(ldlqLoss <= baseLoss * 1.0001 + 1e-4)
    }

    @Test("Whitened codebook precompute refuses K>1024 V1 singleU16 and over-budget vector counts without allocation")
    func precomputeBudgetGuardRejectsLargeCodebooks() {
        #expect(MACaQVQHessianRefiner.shouldPrecomputeWhitenedCodebooks(vectorCount: 2560, entries: 256, vectorDim: 4, tables: 2))
        #expect(!MACaQVQHessianRefiner.shouldPrecomputeWhitenedCodebooks(vectorCount: 2560, entries: 65_536, vectorDim: 4, tables: 1))
        #expect(!MACaQVQHessianRefiner.shouldPrecomputeWhitenedCodebooks(vectorCount: 20_000, entries: 256, vectorDim: 4, tables: 2))
        #expect(!MACaQVQHessianRefiner.shouldPrecomputeWhitenedCodebooks(vectorCount: 0, entries: 256, vectorDim: 4, tables: 1))
        #expect(!MACaQVQHessianRefiner.shouldPrecomputeWhitenedCodebooks(vectorCount: 1, entries: 256, vectorDim: Int.max, tables: 1))
    }

    @Test("LDLQ and flip cap centroid score tiles on tall narrow projections")
    func centroidTileBudget() {
        let options = MACaQBlockLDLQOptions()
        for entries in [256, 512, 1024, 1025, 65_536] {
            for topK in [1, 8, 32, entries] {
                let rows = options.chunkRows(rows: 1_048_576, columns: 32, entries: entries, topK: topK)
                #expect(rows > 0)
                #expect(rows * min(1024, entries) <= 8_388_608)
                #expect(rows * topK * 4 <= 8_388_608)
                #expect(rows * min(entries, topK * ((entries + 1023) / 1024)) <= 8_388_608)
            }
        }
        #expect(options.chunkRows(rows: 10_240, columns: 2560, entries: 512, topK: 8) == 10_240)
        #expect(options.chunkRows(rows: 2560, columns: 10_240, entries: 256) == 2560)
        #expect(options.chunkRows(rows: 10_240, columns: 2560, entries: 65_536) == 819)
        #expect(options.chunkRows(rows: .max, columns: .max, entries: .max, topK: .max) == 1)
        let small = MACaQBlockLDLQOptions(rowChunkElements: 192)
        #expect(small.chunkRows(rows: 1024, columns: 64, entries: 512) == 3)
    }
}

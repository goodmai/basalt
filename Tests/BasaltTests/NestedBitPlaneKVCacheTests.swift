import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("Nested 4->3->2 bit-plane KV cache with O(1) plane drop & 2-bit-K block scorer (#1397)", .serialized)
struct NestedBitPlaneKVCacheTests {
    @Test("Deterministic RHT-128 involution and 4->3->2 bit-plane quantize/dequantize parity (#228)", arguments: [1, 3, 7, 17, 33, 65, 129])
    func rht128AndNestedRoundTrip(rows: Int) {
        let rng = MLXRandom.RandomState(seed: UInt64(13970 + rows))
        let x = MLXRandom.normal([rows, 128], dtype: .float32, key: rng)
        for dtype in [DType.float32, .float16, .bfloat16] {
            let xTyped = x.asType(dtype)
            let rot = NestedBitPlaneMetalKernels.rht128Rows(xTyped)
            let inv = NestedBitPlaneMetalKernels.rht128Rows(rot)
            let cpuRot = Device.withDefaultDevice(.cpu) { NestedBitPlaneMetalKernels.rht128Rows(xTyped) }
            eval(rot, inv, cpuRot)
            let invTol: Float = dtype == .bfloat16 ? 2.5e-2 : (dtype == .float16 ? 5e-3 : 1e-4)
            #expect(MLX.abs(inv.asType(.float32) - xTyped.asType(.float32)).max().item(Float.self) < invTol)
            #expect(MLX.abs(rot.asType(.float32) - cpuRot.asType(.float32)).max().item(Float.self) < invTol)
        }

        let x16 = x.asType(.float16)
        var qGpu = NestedBitPlaneMetalKernels.quantize(x16)
        var qCpu = Device.withDefaultDevice(.cpu) { NestedBitPlaneMetalKernels.quantize(x16) }
        #expect(qGpu.base.shape == [rows, 2, 4] && qGpu.scales.shape == [rows])
        #expect(qGpu.p2?.shape == [rows, 4] && qGpu.p3?.shape == [rows, 4])
        #expect(qGpu.activeBits == .bit4 && qGpu.bitsPerValue == 4.125)
        #expect((qGpu.base .== qCpu.base).all().item(Bool.self))
        #expect((qGpu.p2! .== qCpu.p2!).all().item(Bool.self))
        #expect((qGpu.p3! .== qCpu.p3!).all().item(Bool.self))

        let d4 = NestedBitPlaneMetalKernels.dequantize(qGpu, dtype: .float32)
        qGpu.dropTo3Bit(); qCpu.dropTo3Bit()
        #expect(qGpu.activeBits == .bit3 && qGpu.bitsPerValue == 3.125 && qGpu.p3 == nil)
        let d3 = NestedBitPlaneMetalKernels.dequantize(qGpu, dtype: .float32)
        let d3Cpu = Device.withDefaultDevice(.cpu) { NestedBitPlaneMetalKernels.dequantize(qCpu, dtype: .float32) }
        qGpu.dropTo2Bit(); qCpu.dropTo2Bit()
        #expect(qGpu.activeBits == .bit2 && qGpu.bitsPerValue == 2.125 && qGpu.p2 == nil)
        let d2 = NestedBitPlaneMetalKernels.dequantize(qGpu, dtype: .float32)
        let d2Cpu = Device.withDefaultDevice(.cpu) { NestedBitPlaneMetalKernels.dequantize(qCpu, dtype: .float32) }

        #expect(MLX.abs(d3 - d3Cpu).max().item(Float.self) < 1e-4)
        #expect(MLX.abs(d2 - d2Cpu).max().item(Float.self) < 1e-4)
        let mse4 = MLX.mean(MLX.square(d4 - x)).item(Float.self)
        let mse3 = MLX.mean(MLX.square(d3 - x)).item(Float.self)
        let mse2 = MLX.mean(MLX.square(d2 - x)).item(Float.self)
        #expect(mse4 < mse3 && mse3 < mse2)
    }

    @Test("O(1) dropTo3Bit/dropTo2Bit releases plane buffers and preserves top-2 bits identically")
    func o1RateDropAndSelectivePromotion() throws {
        let rng = MLXRandom.RandomState(seed: 13971)
        let (hKV, tokens) = (2, 160)
        let keys = MLXRandom.normal([1, hKV, tokens, 128], dtype: .float32, key: rng).asType(.float16)
        let values = MLXRandom.normal([1, hKV, tokens, 128], dtype: .float32, key: rng).asType(.float16)
        let cache = NestedBitPlaneKVCache(initialBits: .bit4)
        _ = cache.update(keys: keys, values: values)
        #expect(cache.offset == tokens && cache.blockCount == 3)
        #expect(cache.hasResidentP2 && cache.hasResidentP3 && cache.maxResidentBits == .bit4)
        #expect(cache.innerState().count == 4)

        let origBlocks = try (0 ..< cache.blockCount).map { try #require(cache.quantizedBlock(at: $0)) }
        let copied = try #require(cache.copy() as? NestedBitPlaneKVCache)
        copied.dropTo2Bit()
        #expect(copied.maxResidentBits == .bit2 && !copied.hasResidentP2 && !copied.hasResidentP3)
        #expect(cache.maxResidentBits == .bit4 && cache.hasResidentP2 && cache.hasResidentP3)

        cache.demoteBlocks([0], to: .bit2)
        #expect(cache.residentBits(atBlock: 0) == .bit2 && cache.residentBits(atBlock: 1) == .bit4)
        cache.promoteBlocks([0], to: .bit4)
        #expect(cache.residentBits(atBlock: 0) == .bit4)

        cache.dropTo3Bit()
        #expect(cache.maxResidentBits == .bit3 && cache.hasResidentP2 && !cache.hasResidentP3)
        #expect(cache.innerState().count == 3)
        for blk in 0 ..< cache.blockCount {
            let b3 = try #require(cache.quantizedBlock(at: blk))
            #expect(b3.activeBits == .bit3 && b3.p3 == nil)
            #expect((b3.base .== origBlocks[blk].base).all().item(Bool.self))
            #expect((b3.scales .== origBlocks[blk].scales).all().item(Bool.self))
            #expect((try #require(b3.p2) .== #require(origBlocks[blk].p2)).all().item(Bool.self))
        }

        cache.dropTo2Bit()
        #expect(cache.maxResidentBits == .bit2 && !cache.hasResidentP2 && !cache.hasResidentP3)
        #expect(cache.innerState().count == 2)
        for blk in 0 ..< cache.blockCount {
            let b2 = try #require(cache.quantizedBlock(at: blk))
            #expect(b2.activeBits == .bit2 && b2.p2 == nil && b2.p3 == nil)
            #expect((b2.base .== origBlocks[blk].base).all().item(Bool.self))
            #expect((b2.scales .== origBlocks[blk].scales).all().item(Bool.self))
        }
    }

    @Test("coarseScoreColdBlocks matches 2-bit-K reference dot products and ranks top cold blocks for promotion (#228)")
    func coarseScoreColdBlocksParityAndPromotion() throws {
        let rng = MLXRandom.RandomState(seed: 13972)
        let (hQ, hKV, numBlocks, tokens) = (6, 2, 4, 256)
        let scale = 1.0 / Float(128).squareRoot()
        let query = (MLXRandom.normal([1, hQ, 6, 128], dtype: .float32, key: rng) * 0.5).asType(.float16)
        let (keys, values) = Self.plantedBlockKeysValues(query: query, hQ: hQ, hKV: hKV, tokens: tokens, rng: rng)
        let cache = NestedBitPlaneKVCache(initialBits: .bit4)
        _ = cache.update(keys: keys, values: values)
        cache.demoteBlocks([0, 1, 2, 3], to: .bit2)

        let k2Only = try Self.reconstructed2BitKeys(cache: cache)
        let refScores = Self.referenceBlockMaxScores(query: query, k2: k2Only, scale: scale, blockTokens: 64)
        let gpuPerQ = cache.coarseScoreColdBlocks(queries: query, scale: scale, causal: false, reduceQ: false)
        let gpuReduced = cache.coarseScoreColdBlocks(queries: query, scale: scale, causal: false, reduceQ: true)
        let gpuLast = cache.coarseScoreColdBlocks(queries: query[0..., 0..., 5 ..< 6, 0...], scale: scale, causal: false, reduceQ: true)
        let cpuPerQ = Device.withDefaultDevice(.cpu) {
            cache.coarseScoreColdBlocks(queries: query, scale: scale, causal: false, reduceQ: false)
        }
        eval(gpuPerQ, gpuReduced, gpuLast, cpuPerQ, refScores)

        #expect(gpuPerQ.shape == [1, 6, hKV, numBlocks])
        #expect(gpuReduced.shape == [1, hKV, numBlocks])
        #expect(MLX.abs(gpuPerQ - refScores).max().item(Float.self) < 1.5e-2)
        #expect(MLX.abs(gpuPerQ - cpuPerQ).max().item(Float.self) < 1.5e-2)
        #expect(MLX.abs(gpuReduced - refScores.max(axis: 1)).max().item(Float.self) < 1.5e-2)
        #expect(gpuLast.shape == [1, hKV, numBlocks])

        let topCold = cache.topColdBlocks(queries: query, scale: scale, coldBlocks: [0, 1, 2, 3], topK: 2)
        #expect(Set(topCold) == Set([1, 3]))
        cache.promoteBlocks(topCold, to: .bit4)
        #expect(cache.residentBits(atBlock: 1) == .bit4 && cache.residentBits(atBlock: 3) == .bit4)
        #expect(cache.residentBits(atBlock: 0) == .bit2 && cache.residentBits(atBlock: 2) == .bit2)

        let mixedOut = cache.updateAndAttend(
            queries: query[0..., 0..., 0 ..< 1, 0...],
            keys: (MLXRandom.normal([1, hKV, 1, 128], dtype: .float32, key: rng) * 0.2).asType(.float16),
            values: (MLXRandom.normal([1, hKV, 1, 128], dtype: .float32, key: rng) * 0.2).asType(.float16),
            scale: scale,
            mask: .none
        ).asType(.float32)
        let (deqK, deqV) = try #require(cache.dequantize(dtype: .float32))
        let refAttn = MLXFast.scaledDotProductAttention(
            queries: query[0..., 0..., 0 ..< 1, 0...].asType(.float32),
            keys: deqK, values: deqV, scale: scale, mask: .none
        )
        #expect(MLX.abs(mixedOut - refAttn).max().item(Float.self) < 2e-2)
    }

    @Test("DJ-12 <8-element buffers, zero/extreme FP16 rows, empty/all-masked SDPA, and Split-K parity (#228)")
    func smallBuffersDJ12AndAdversarialEdges() {
        let oneRow = MLXRandom.normal([1, 128]).asType(.float16)
        let qOne = NestedBitPlaneMetalKernels.quantize(oneRow)
        #expect(qOne.scales.size == 1 && qOne.p2?.size == 4 && qOne.p3?.size == 4)
        let dOne4 = NestedBitPlaneMetalKernels.dequantize(qOne, dtype: .float16)
        var qOne3 = qOne; qOne3.dropTo3Bit()
        let dOne3 = NestedBitPlaneMetalKernels.dequantize(qOne3, dtype: .float16)
        var qOne2 = qOne; qOne2.dropTo2Bit()
        let dOne2 = NestedBitPlaneMetalKernels.dequantize(qOne2, dtype: .float16)
        eval(dOne4, dOne3, dOne2)
        #expect(!MLX.isNaN(dOne4).any().item(Bool.self) && !MLX.isNaN(dOne3).any().item(Bool.self) && !MLX.isNaN(dOne2).any().item(Bool.self))

        let zeros = MLXArray.zeros([3, 128], dtype: .float16)
        let dZero = NestedBitPlaneMetalKernels.dequantize(NestedBitPlaneMetalKernels.quantize(zeros), dtype: .float32)
        let extreme = MLXArray([Float](repeating: 65504.0, count: 128)).reshaped(1, 128).asType(.float16)
        let dExt = NestedBitPlaneMetalKernels.dequantize(NestedBitPlaneMetalKernels.quantize(extreme), dtype: .float32)
        #expect(!MLX.isNaN(dZero).any().item(Bool.self) && !MLX.isInf(dZero).any().item(Bool.self))
        #expect(!MLX.isNaN(dExt).any().item(Bool.self) && !MLX.isInf(dExt).any().item(Bool.self))

        let kv = MLXRandom.normal([6, 64, 2, 2, 128]).asType(.float16)
        let qPool = NestedBitPlaneMetalKernels.quantize(kv)
        let pool = NestedPagedPool(base: qPool.base, scales: qPool.scales, p2: qPool.p2, p3: qPool.p3)
        let q = (MLXRandom.normal([1, 4, 2, 128]) * 0.4).asType(.float16)
        let scale = 1.0 / Float(128).squareRoot()

        let emptyLayout = NestedPagedLayout(
            blockTable: MLXArray([UInt32(0)], [1, 1]), blockP2: MLXArray([Int32(0)]), blockP3: MLXArray([Int32(0)]),
            seqLens: MLXArray([UInt32(0)]), qPos0: MLXArray([UInt32(0)])
        )
        let emptyOut = NestedBitPlaneMetalKernels.pagedNestedSDPA(
            NestedPagedAttentionRequest(queries: q, pool: pool, layout: emptyLayout, options: NestedAttentionOptions(scale: scale, causal: false))
        )
        #expect(!MLX.isNaN(emptyOut).any().item(Bool.self) && MLX.abs(emptyOut).max().item(Float.self) == 0)

        let maskedLayout = NestedPagedLayout(
            blockTable: MLXArray([UInt32](0 ..< 6), [1, 6]),
            blockP2: MLXArray((0 ..< 6).map(Int32.init)), blockP3: MLXArray((0 ..< 6).map(Int32.init)),
            seqLens: MLXArray([UInt32(384)]), qPos0: MLXArray([UInt32(382)]),
            activeBlockMask: MLXArray([UInt32](repeating: 0, count: 6), [1, 6])
        )
        let maskedOut = NestedBitPlaneMetalKernels.pagedNestedSDPA(
            NestedPagedAttentionRequest(queries: q, pool: pool, layout: maskedLayout, options: NestedAttentionOptions(scale: scale, causal: true))
        )
        #expect(!MLX.isNaN(maskedOut).any().item(Bool.self) && MLX.abs(maskedOut).max().item(Float.self) == 0)

        let splitLayout = NestedPagedLayout(
            blockTable: MLXArray([UInt32](0 ..< 6), [1, 6]),
            blockP2: MLXArray([Int32(0), -1, 2, 3, -1, 5]), blockP3: MLXArray([Int32(0), -1, -1, 3, -1, 5]),
            seqLens: MLXArray([UInt32(384)]), qPos0: MLXArray([UInt32(382)])
        )
        let splitReq = NestedPagedAttentionRequest(queries: q, pool: pool, layout: splitLayout, options: NestedAttentionOptions(scale: scale, causal: true))
        let gpuSplit = NestedBitPlaneMetalKernels.pagedNestedSDPA(splitReq).asType(.float32)
        let cpuSplit = Device.withDefaultDevice(.cpu) { NestedBitPlaneMetalKernels.pagedNestedSDPA(splitReq).asType(.float32) }
        #expect(MLX.abs(gpuSplit - cpuSplit).max().item(Float.self) < 1e-2)
    }

}

extension NestedBitPlaneKVCacheTests {
    @Test("NestedBitPlaneKVCache runs through KVCacheAttentionProtocol on TinyModel (#228)")
    func tinyModelEndToEndCompatibility() throws {
        let model128 = try TinyModel.make(.qwen3, adding: "\"head_dim\": 128, ")
        model128.train(false)
        #expect(try NestedBitPlaneKVCache.modelAttendsThroughCache(model128))

        let prompt = Array(repeating: [3, 5, 7, 11, 13, 17, 19, 23], count: 10).flatMap { $0 }
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
        let params = GenerateParameters(maxTokens: 4, temperature: 0)
        let baseline = Array(try TokenIterator(input: input, model: model128, parameters: params))

        let nestedCaches = NestedBitPlaneKVCache.replacingFullAttention(try model128.newCache(parameters: nil), initialBits: .bit4)
        let nestedTokens = Array(try TokenIterator(input: input, model: model128, cache: nestedCaches, parameters: params))
        #expect(nestedTokens.count == baseline.count)
        let instances = nestedCaches.compactMap { $0 as? NestedBitPlaneKVCache }
        #expect(!instances.isEmpty && instances.allSatisfy { $0.nestedAttentionSteps > 0 && !$0.materializedForCaller })

        for cache in instances { cache.dropTo3Bit() }
        let step3 = model128(LMInput.Text(tokens: MLXArray([Int32(5)]).reshaped(1, 1)), cache: nestedCaches, state: nil)
        #expect(!MLX.isNaN(step3.logits).any().item(Bool.self))

        for cache in instances { cache.dropTo2Bit() }
        let step2 = model128(LMInput.Text(tokens: MLXArray([Int32(7)]).reshaped(1, 1)), cache: nestedCaches, state: nil)
        #expect(!MLX.isNaN(step2.logits).any().item(Bool.self))
        #expect(instances.allSatisfy { $0.maxResidentBits == .bit2 && $0.offset == prompt.count + baseline.count + 2 })

        let gemma = try TinyModel.make(.gemma4KEqV)
        gemma.train(false)
        let gemmaCaches = NestedBitPlaneKVCache.replacingFullAttention(try gemma.newCache(parameters: nil))
        #expect(!gemmaCaches.filter { type(of: $0) == RotatingKVCache.self }.isEmpty && !gemmaCaches.compactMap { $0 as? NestedBitPlaneKVCache }.isEmpty)
        let gemmaTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray([Int32](repeating: 4, count: 24))), model: gemma, cache: gemmaCaches, parameters: params))
        #expect(gemmaTokens.count == 4)
    }

    private static func plantedBlockKeysValues(
        query: MLXArray, hQ: Int, hKV: Int, tokens: Int, rng: MLXRandom.RandomState
    ) -> (MLXArray, MLXArray) {
        var kArr = (MLXRandom.normal([1, hKV, tokens, 128], dtype: .float32, key: rng) * 0.25).asArray(Float.self)
        let vArr = (MLXRandom.normal([1, hKV, tokens, 128], dtype: .float32, key: rng) * 0.25).asArray(Float.self)
        let qArr = query.asType(.float32).asArray(Float.self)
        let gqa = hQ / hKV
        for kvh in 0 ..< hKV {
            let qBase = (kvh * gqa) * (query.dim(2) * 128)
            for (rank, pos) in [199, 80].enumerated() {
                let scale: Float = rank == 0 ? 5.0 : 4.0
                let kBase = (kvh * tokens + pos) * 128
                for d in 0 ..< 128 { kArr[kBase + d] = qArr[qBase + d] * scale }
            }
        }
        return (MLXArray(kArr, [1, hKV, tokens, 128]).asType(.float16), MLXArray(vArr, [1, hKV, tokens, 128]).asType(.float16))
    }

    private static func reconstructed2BitKeys(cache: NestedBitPlaneKVCache) throws -> MLXArray {
        var pieces: [MLXArray] = []
        for blk in 0 ..< cache.blockCount {
            var qb = try #require(cache.quantizedBlock(at: blk))
            qb.dropTo2Bit()
            pieces.append(NestedBitPlaneMetalKernels.dequantize(qb, dtype: .float32))
        }
        let merged = concatenated(pieces, axis: 0)
        return merged[0..., 0, 0..., 0...].transposed(1, 0, 2).expandedDimensions(axis: 0)
    }

    private static func referenceBlockMaxScores(query: MLXArray, k2: MLXArray, scale: Float, blockTokens: Int) -> MLXArray {
        let (hQ, seqT) = (query.dim(1), query.dim(2))
        let (hKV, tokens) = (k2.dim(1), k2.dim(2))
        let numBlocks = tokens / blockTokens
        let qGrouped = query.asType(.float32).reshaped(1, hKV, hQ / hKV, seqT, 128).expandedDimensions(axis: 3)
        let kBlocked = k2.asType(.float32).reshaped(1, hKV, 1, numBlocks, blockTokens, 128)
        let scores = matmul(qGrouped, kBlocked.swappedAxes(-1, -2)) * scale
        return scores.max(axis: -1).max(axis: 2).transposed(0, 3, 1, 2)
    }
}

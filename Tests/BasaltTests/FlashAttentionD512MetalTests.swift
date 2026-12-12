import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("FlashAttentionD512Metal pure-CPU tile planning and dispatch gates")
struct FlashAttentionD512MetalPlanTests {
    @Test("Tile geometry keeps score tiles within 16 MB L2 budget and threadgroup SRAM within 32 KB")
    func tileGeometryAndSramBudget() {
        for dtype in [DType.bfloat16, .float16, .float32] {
            for qHeads in [4, 8, 16, 32] {
                for qLen in [1, 7, 16, 64, 128, 256, 513, 2048] {
                    let geom = FlashAttentionD512Metal.tileGeometry(dtype: dtype, qLen: qLen, qHeads: qHeads)
                    let smem = FlashAttentionD512Metal.threadgroupMemoryBytes(dtype: dtype, qLen: qLen, qHeads: qHeads)
                    #expect(geom.blockK >= 256)
                    #expect(geom.blockK <= FlashAttentionD512Metal.maxBlockK)
                    #expect(geom.softmaxThreads == 256)
                    #expect(geom.accumThreads == 128)
                    #expect(smem > 0)
                    #expect(smem <= FlashAttentionD512Metal.maxThreadgroupMemoryBytes)
                }
            }
        }
        let bf512 = FlashAttentionD512Metal.tileGeometry(dtype: .bfloat16, qLen: 512, qHeads: 16)
        #expect(bf512.blockQ == 128)
        #expect(bf512.blockK == 2_048)

        let bf2048 = FlashAttentionD512Metal.tileGeometry(dtype: .bfloat16, qLen: 2048, qHeads: 16)
        #expect(bf2048.blockQ == 256)
        #expect(bf2048.blockK == 2_048)
        #expect(bf2048.scoreTileBytes <= FlashAttentionD512Metal.maxScoreTileBytes)

        let f32Geom = FlashAttentionD512Metal.tileGeometry(dtype: .float32, qLen: 1024, qHeads: 16)
        #expect(f32Geom.blockQ == 256)
        #expect(f32Geom.blockK == 1_024)
    }

    @Test("Config stores scale, optional causalOffset, and optional logitSoftcap cleanly as Sendable value")
    func configValueSemantics() {
        let base = FlashAttentionD512Metal.Config(scale: 1.0)
        #expect(base.scale == 1.0)
        #expect(base.causalOffset == nil)
        #expect(base.logitSoftcap == nil)

        let full = FlashAttentionD512Metal.Config(scale: 0.05, causalOffset: 64, logitSoftcap: 30.0)
        #expect(full.scale == 0.05)
        #expect(full.causalOffset == 64)
        #expect(full.logitSoftcap == 30.0)
        #expect(full != base)
    }
}

@Suite("FlashAttentionD512Metal GPU parity and microbenchmarks (#768, #228)", .serialized)
struct FlashAttentionD512MetalTests {
    @Test("Dispatch gate rejects NAX GPUs, single-token decode (T==1), non-512 head dims, and invalid GQA")
    func dispatchGateChecks() {
        let qDecode = MLXArray.zeros([1, 16, 1, 512], dtype: .bfloat16)
        let kPrefill = MLXArray.zeros([1, 2, 16, 512], dtype: .bfloat16)
        #expect(!FlashAttentionD512Metal.shouldDispatch(
            queries: qDecode, keys: kPrefill, values: kPrefill, mask: .causal, nax: false))

        let qPrefill = MLXArray.zeros([1, 16, 16, 512], dtype: .bfloat16)
        #expect(FlashAttentionD512Metal.shouldDispatch(
            queries: qPrefill, keys: kPrefill, values: kPrefill, mask: .causal, nax: false))
        #expect(!FlashAttentionD512Metal.shouldDispatch(
            queries: qPrefill, keys: kPrefill, values: kPrefill, mask: .causal, nax: true))

        let wrongDim = MLXArray.zeros([1, 16, 16, 256], dtype: .bfloat16)
        #expect(!FlashAttentionD512Metal.shouldDispatch(
            queries: wrongDim, keys: wrongDim, values: wrongDim, mask: .causal, nax: false))

        let badGQAQ = MLXArray.zeros([1, 5, 16, 512], dtype: .bfloat16)
        #expect(!FlashAttentionD512Metal.shouldDispatch(
            queries: badGQAQ, keys: kPrefill, values: kPrefill, mask: .causal, nax: false))
    }
    struct Spec {
        let batch: Int
        let qHeads: Int
        let kvHeads: Int
        let qLen: Int
        let kLen: Int
        let dtype: DType
        var scale: Float = 1.0 / sqrt(512.0)
        var amplitude: Float = 0.125
        var kEqualsV: Bool = false
    }

    static func makeQKV(_ spec: Spec, seed: UInt64, nonContiguous: Bool = false) -> (MLXArray, MLXArray, MLXArray) {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            if nonContiguous {
                let q = (MLXRandom.normal([spec.batch, spec.qLen, spec.qHeads, 512]) * spec.amplitude)
                    .asType(spec.dtype).transposed(0, 2, 1, 3)
                let k = (MLXRandom.normal([spec.batch, spec.kLen, spec.kvHeads, 512]) * spec.amplitude)
                    .asType(spec.dtype).transposed(0, 2, 1, 3)
                let v = spec.kEqualsV
                    ? k
                    : (MLXRandom.normal([spec.batch, spec.kLen, spec.kvHeads, 512]) * spec.amplitude)
                        .asType(spec.dtype).transposed(0, 2, 1, 3)
                return (q, k, v)
            }
            let q = (MLXRandom.normal([spec.batch, spec.qHeads, spec.qLen, 512]) * spec.amplitude).asType(spec.dtype)
            let k = (MLXRandom.normal([spec.batch, spec.kvHeads, spec.kLen, 512]) * spec.amplitude).asType(spec.dtype)
            let v = spec.kEqualsV
                ? k
                : (MLXRandom.normal([spec.batch, spec.kvHeads, spec.kLen, 512]) * spec.amplitude).asType(spec.dtype)
            return (q, k, v)
        }
    }

    static func manualFP32Reference(
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        scale: Float,
        causalOffset: Int?,
        logitSoftcap: Float?
    ) -> MLXArray {
        let qf = q.asType(.float32)
        let kf = k.asType(.float32)
        let vf = v.asType(.float32)
        let gqa = qf.dim(1) / kf.dim(1)
        let kExp = gqa == 1 ? kf : MLX.repeated(kf, count: gqa, axis: 1)
        let vExp = gqa == 1 ? vf : MLX.repeated(vf, count: gqa, axis: 1)
        var scores = MLX.matmul(qf, kExp.transposed(0, 1, 3, 2)) * scale
        if let cap = logitSoftcap, cap > 0 {
            scores = cap * MLX.tanh(scores / cap)
        }
        if let off = causalOffset {
            let qIdx = MLXArray(Int32(0) ..< Int32(qf.dim(2)))[0..., .newAxis] + Int32(off)
            let kIdx = MLXArray(Int32(0) ..< Int32(kf.dim(2)))[.newAxis, 0...]
            let keep = (qIdx .>= kIdx).reshaped([1, 1, qf.dim(2), kf.dim(2)])
            scores = MLX.where(keep, scores, MLXArray(-Float.infinity))
        }
        let probs = MLX.softmax(scores, axis: -1)
        let hasValid = MLX.any(scores .> MLXArray(-Float.infinity), axis: -1, keepDims: true)
        let cleanProbs = MLX.where(hasValid, probs, MLXArray(Float(0)))
        return MLX.matmul(cleanProbs, vExp)
    }

    static func assertParity(
        _ spec: Spec,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        tolerance: Float,
        seed: UInt64,
        nonContiguous: Bool = false
    ) throws {
        let (q, k, v) = makeQKV(spec, seed: seed, nonContiguous: nonContiguous)
        let fused = try #require(FlashAttentionD512Metal.attention(
            queries: q, keys: k, values: v, scale: spec.scale, mask: mask))
        let stock = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: spec.scale, mask: mask)
        eval(fused, stock)
        #expect(fused.shape == [spec.batch, spec.qHeads, spec.qLen, 512])
        #expect(fused.dtype == spec.dtype)
        let maxDiff = abs(fused.asType(.float32) - stock.asType(.float32)).max().item(Float.self)
        #expect(maxDiff.isFinite)
        #expect(maxDiff <= tolerance)
    }

    @Test(
        "Causal parity vs stock SDPA across T={1, 7, 37, 128, 513, 2048}, offset={0, 64}, GQA 16:2, K==V and K!=V",
        arguments: [
            (1, 0, false), (1, 64, true),
            (7, 0, false), (7, 64, true),
            (37, 0, false), (37, 64, true),
            (128, 0, false), (128, 64, true),
            (513, 0, false), (513, 64, true),
            (2048, 0, false),
            (37, 4200, false),
        ]
    )
    func causalSeqLenAndOffsetMatrix(qLen: Int, offset: Int, kEqualsV: Bool) throws {
        let spec = Spec(
            batch: 1, qHeads: 16, kvHeads: 2, qLen: qLen, kLen: qLen + offset,
            dtype: .bfloat16, kEqualsV: kEqualsV)
        try Self.assertParity(spec, mask: .causal, tolerance: 2e-3, seed: UInt64(11000 + qLen * 17 + offset))
    }

    @Test("Multi-tile online softmax and output accumulation (3+ K tiles) match stock SDPA across bf16, fp16, and fp32")
    func multiTileOnlineSoftmaxAccumParity() throws {
        let cases: [(DType, Int, Int, Float)] = [
            (.bfloat16, 32, 4_200, 2e-3),
            (.float16, 32, 4_200, 1e-3),
            (.float32, 16, 2_200, 1e-4),
        ]
        for (idx, entry) in cases.enumerated() {
            let (dtype, qLen, kLen, tol) = entry
            let spec = Spec(
                batch: 1, qHeads: 16, kvHeads: 2, qLen: qLen, kLen: kLen,
                dtype: dtype, kEqualsV: idx == 1)
            try Self.assertParity(spec, mask: .causal, tolerance: tol, seed: UInt64(11500 + idx))
        }
    }

    @Test(
        "DType and GQA parity matrix (bf16/fp16/fp32, 16:1 and 16:2, K==V and K!=V, causal and array masks)",
        arguments: [
            (DType.bfloat16, 1, false, Float(2e-3)),
            (DType.bfloat16, 1, true, Float(2e-3)),
            (DType.bfloat16, 2, false, Float(2e-3)),
            (DType.float16, 2, false, Float(1e-3)),
            (DType.float16, 1, true, Float(1e-3)),
            (DType.float32, 2, false, Float(1e-4)),
            (DType.float32, 1, true, Float(1e-4)),
        ]
    )
    func dtypeAndGQAMatrix(dtype: DType, kvHeads: Int, kEqualsV: Bool, tol: Float) throws {
        for qLen in [15, 37] {
            let kLen = qLen + 24
            let spec = Spec(
                batch: 1, qHeads: 16, kvHeads: kvHeads, qLen: qLen, kLen: kLen,
                dtype: dtype, kEqualsV: kEqualsV)
            let seed = UInt64(12000 + qLen * 31 + kvHeads * 7 + (kEqualsV ? 1 : 0))
            try Self.assertParity(spec, mask: .causal, tolerance: tol, seed: seed)
            try Self.assertParity(spec, mask: .none, tolerance: tol, seed: seed + 100)
            let qIdx = MLXArray(Int32(0) ..< Int32(qLen))[0..., .newAxis] + Int32(kLen - qLen)
            let kIdx = MLXArray(Int32(0) ..< Int32(kLen))[.newAxis, 0...]
            let boolMask = (qIdx .>= kIdx).reshaped([1, 1, qLen, kLen])
            try Self.assertParity(spec, mask: .array(boolMask), tolerance: tol, seed: seed + 200)
            let addMask = MLX.where(boolMask, MLXArray(Float(0)), MLXArray(-Float.infinity)).asType(dtype)
            try Self.assertParity(spec, mask: .array(addMask), tolerance: tol, seed: seed + 300)
        }
    }

    @Test("Explicit causalOffset, logitSoftcap (including fast-math tanh saturation), and strided views match FP32 reference")
    func causalOffsetSoftcapAndStridedParity() throws {
        let spec = Spec(batch: 1, qHeads: 8, kvHeads: 2, qLen: 35, kLen: 67, dtype: .bfloat16, scale: 1.0, amplitude: 0.125)
        let (q, k, v) = Self.makeQKV(spec, seed: 13001)
        let customOffset = 12
        let fusedOffset = try #require(FlashAttentionD512Metal.attention(
            queries: q, keys: k, values: v, mask: .causal,
            config: FlashAttentionD512Metal.Config(scale: spec.scale, causalOffset: customOffset)))
        let refOffset = Self.manualFP32Reference(
            q: q, k: k, v: v, scale: spec.scale, causalOffset: customOffset, logitSoftcap: nil)
        eval(fusedOffset, refOffset)
        #expect(abs(fusedOffset.asType(.float32) - refOffset).max().item(Float.self) <= 4e-3)

        for cap in [Float(30.0), Float(50.0)] {
            let fusedCap = try #require(FlashAttentionD512Metal.attention(
                queries: q, keys: k, values: v, mask: .causal,
                config: FlashAttentionD512Metal.Config(scale: 1.0, logitSoftcap: cap)))
            let refCap = Self.manualFP32Reference(
                q: q, k: k, v: v, scale: 1.0, causalOffset: spec.kLen - spec.qLen, logitSoftcap: cap)
            eval(fusedCap, refCap)
            let diffF32 = abs(fusedCap.asType(.float32) - refCap).max().item(Float.self)
            #expect(diffF32.isFinite)
            #expect(diffF32 <= 4e-3)
        }

        let satSpec = Spec(batch: 1, qHeads: 8, kvHeads: 2, qLen: 35, kLen: 67, dtype: .float32, scale: 8.0, amplitude: 0.4)
        let (qs, ks, vs) = Self.makeQKV(satSpec, seed: 13003)
        let f32Cap = try #require(FlashAttentionD512Metal.attention(
            queries: qs, keys: ks, values: vs, mask: .causal,
            config: FlashAttentionD512Metal.Config(scale: 8.0, causalOffset: customOffset, logitSoftcap: 30.0)))
        let f32CapRef = Self.manualFP32Reference(
            q: qs, k: ks, v: vs, scale: 8.0, causalOffset: customOffset, logitSoftcap: 30.0)
        eval(f32Cap, f32CapRef)
        #expect(abs(f32Cap - f32CapRef).max().item(Float.self) <= 1e-4)

        let stridedSpec = Spec(batch: 2, qHeads: 8, kvHeads: 2, qLen: 33, kLen: 49, dtype: .bfloat16)
        try Self.assertParity(stridedSpec, mask: .causal, tolerance: 2e-3, seed: 13002, nonContiguous: true)
    }
}

extension FlashAttentionD512MetalTests {
    @Test("DJ-5, DJ-12, and DJ-18 safety: empty dims, fully-masked rows, large finite mask, NaN isolation, and <8-elem mask")
    func numericalAndSafetyEdges() throws {
        let emptyQ = MLXArray.zeros([1, 4, 0, 512], dtype: .bfloat16)
        let kSmall = MLXArray.ones([1, 1, 16, 512], dtype: .bfloat16)
        let emptyOut = try #require(FlashAttentionD512Metal.attention(
            queries: emptyQ, keys: kSmall, values: kSmall, scale: 0.05, mask: .none))
        #expect(emptyOut.shape == [1, 4, 0, 512])

        let qOnes = MLXArray.ones([1, 4, 32, 512], dtype: .bfloat16)
        let scalarBoolMask = MLXArray([true]).reshaped([1, 1, 1, 1])
        let tinyMaskOut = try #require(FlashAttentionD512Metal.attention(
            queries: qOnes, keys: kSmall, values: kSmall, scale: 0.05, mask: .array(scalarBoolMask)))
        let tinyMaskRef = MLXFast.scaledDotProductAttention(
            queries: qOnes, keys: kSmall, values: kSmall, scale: 0.05, mask: .array(scalarBoolMask))
        eval(tinyMaskOut, tinyMaskRef)
        #expect(abs(tinyMaskOut.asType(.float32) - tinyMaskRef.asType(.float32)).max().item(Float.self) <= 2e-3)

        let allFalse = MLXArray.zeros([1, 1, 32, 16], dtype: .bool)
        let maskedOut = try #require(FlashAttentionD512Metal.attention(
            queries: qOnes, keys: kSmall, values: kSmall, scale: 0.05, mask: .array(allFalse)))
        eval(maskedOut)
        #expect(abs(maskedOut.asType(.float32)).max().item(Float.self) == 0)

        let f32Spec = Spec(batch: 1, qHeads: 4, kvHeads: 1, qLen: 17, kLen: 33, dtype: .float32)
        let (qf, kf, vf) = Self.makeQKV(f32Spec, seed: 14001)
        let hugeNeg = MLXArray.full([1, 1, 17, 33], values: MLXArray(-Float.greatestFiniteMagnitude))
        let hugeOut = try #require(FlashAttentionD512Metal.attention(
            queries: qf, keys: kf, values: vf, scale: f32Spec.scale, mask: .array(hugeNeg)))
        let hugeRef = MLXFast.scaledDotProductAttention(
            queries: qf, keys: kf, values: vf, scale: f32Spec.scale, mask: .array(hugeNeg))
        eval(hugeOut, hugeRef)
        #expect(abs(hugeOut - hugeRef).max().item(Float.self) <= 1e-4)

        var qData = [Float](repeating: 0.1, count: 4 * 32 * 512)
        qData[19 * 512] = Float.nan
        let qNaN = MLXArray(qData, [1, 4, 32, 512])
        let kF32 = MLXArray.ones([1, 1, 32, 512], dtype: .float32)
        let nanOut = try #require(FlashAttentionD512Metal.attention(
            queries: qNaN, keys: kF32, values: kF32, scale: 0.05, mask: .none))
        eval(nanOut)
        #expect(!nanOut[0, 0, 0, 0].item(Float.self).isNaN)
        #expect(nanOut[0, 0, 19, 0].item(Float.self).isNaN)

        var kData = [Float](repeating: 0.2, count: 32 * 512)
        kData[31 * 512] = Float.nan
        let kTailNaN = MLXArray(kData, [1, 1, 32, 512])
        let prefixMask = (MLXArray(Int32(0) ..< Int32(32)) .< Int32(16)).reshaped([1, 1, 1, 32])
        let isolated = try #require(FlashAttentionD512Metal.attention(
            queries: MLXArray.ones([1, 4, 32, 512], dtype: .float32),
            keys: kTailNaN, values: kF32, scale: 0.05, mask: .array(prefixMask)))
        eval(isolated)
        #expect(!isolated.sum().item(Float.self).isNaN)
    }

    @Test("TinyModel .gemma4KEqV512 end-to-end prefill, resumed KV-cache chunk, and decode token parity (#228)")
    func tinyModelGemma4EndToEndParity() throws {
        let model = try TinyModel.make(.gemma4KEqV512)
        model.train(false)
        let prefix = (0 ..< 48).map { Int32(5 + ($0 * 7) % 120) }
        let suffix = (48 ..< 84).map { Int32(5 + ($0 * 7) % 120) }

        let stockCaches = try model.newCache(parameters: nil)
        let plan = FusedPrefillD512Plan(layerIndices: [1, 3], coversAllD512Layers: true)
        let fusedCaches = plan.wrap(try model.newCache(parameters: nil))
        let wrappers = fusedCaches.compactMap { $0 as? FusedPrefillD512KVCache }
        #expect(wrappers.count == 2)

        let prefixIn = LMInput.Text(tokens: MLXArray(prefix).reshaped(1, prefix.count))
        let stockPre = model(prefixIn, cache: stockCaches, state: nil)
        let fusedPre = model(prefixIn, cache: fusedCaches, state: nil)
        eval(stockPre.logits, fusedPre.logits)
        #expect(abs(fusedPre.logits - stockPre.logits).max().item(Float.self) <= 1e-4)

        let suffixIn = LMInput.Text(tokens: MLXArray(suffix).reshaped(1, suffix.count))
        var stockOut = model(suffixIn, cache: stockCaches, state: stockPre.state)
        var fusedOut = model(suffixIn, cache: fusedCaches, state: fusedPre.state)
        eval(stockOut.logits, fusedOut.logits)
        #expect(abs(fusedOut.logits - stockOut.logits).max().item(Float.self) <= 1e-4)
        #expect(wrappers.allSatisfy { $0.fusedInvocationCount == 2 })

        var stockTokens: [Int] = []
        var fusedTokens: [Int] = []
        for _ in 0 ..< 6 {
            let sTok = Int(argMax(stockOut.logits[0, -1, 0...], axis: -1).item(Int32.self))
            let fTok = Int(argMax(fusedOut.logits[0, -1, 0...], axis: -1).item(Int32.self))
            stockTokens.append(sTok)
            fusedTokens.append(fTok)
            stockOut = model(LMInput.Text(tokens: MLXArray([Int32(sTok)]).reshaped(1, 1)), cache: stockCaches, state: stockOut.state)
            fusedOut = model(LMInput.Text(tokens: MLXArray([Int32(fTok)]).reshaped(1, 1)), cache: fusedCaches, state: fusedOut.state)
        }
        #expect(fusedTokens == stockTokens)
        #expect(wrappers.allSatisfy { $0.fusedInvocationCount == 2 })
    }

    @Test("Multi-chunk K==V reuse persists across chunks and reverts cleanly on divergence")
    func multiChunkKEqualsVReuseAndDivergence() throws {
        let cache = FusedPrefillD512KVCache()
        let ref = KVCacheSimple()
        let scale = Float(1.0 / sqrt(512.0))

        for chunkIdx in 0 ..< 3 {
            let spec = Spec(batch: 1, qHeads: 8, kvHeads: 1, qLen: 20, kLen: 20, dtype: .float16, kEqualsV: chunkIdx < 2)
            let (q, k, v) = Self.makeQKV(spec, seed: UInt64(15000 + chunkIdx))
            let fused = cache.updateAndAttend(queries: q, keys: k, values: v, scale: scale, mask: .causal)
            let (rk, rv) = ref.update(keys: k, values: v)
            let stock = MLXFast.scaledDotProductAttention(queries: q, keys: rk, values: rv, scale: scale, mask: .causal)
            eval(fused, stock)
            #expect(abs(fused.asType(.float32) - stock.asType(.float32)).max().item(Float.self) <= 1e-3)
        }
        #expect(cache.fusedInvocationCount == 3)
    }
}

extension FlashAttentionD512MetalTests {
    @Test(
        "Microbenchmark: D=512 prefill latency and peak memory at T={512, 2048, 8192}",
        .enabled(if: ProcessInfo.processInfo.environment["BASALT_BENCH_FLASH_D512"] == "1")
    )
    func microbenchmarkPrefillD512() throws {
        let clock = ContinuousClock()
        let scale = Float(1.0 / sqrt(512.0))
        for seqLen in [512, 2048, 8192] {
            for kvHeads in [2, 1] {
                let spec = Spec(batch: 1, qHeads: 16, kvHeads: kvHeads, qLen: seqLen, kLen: seqLen, dtype: .bfloat16)
                let (q, k, v) = Self.makeQKV(spec, seed: UInt64(16000 + seqLen + kvHeads))
                eval(q, k, v)
                let reps = seqLen >= 8192 ? 3 : 6
                let stock = try Self.timePath(clock: clock, reps: reps) {
                    MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .causal)
                }
                let legacy = try Self.timePath(clock: clock, reps: reps) {
                    try #require(FusedPrefillD512Kernel.attention(queries: q, keys: k, values: v, scale: scale, mask: .causal))
                }
                let flash = try Self.timePath(clock: clock, reps: reps) {
                    try #require(FlashAttentionD512Metal.attention(queries: q, keys: k, values: v, scale: scale, mask: .causal))
                }
                let flashKeqV = try Self.timePath(clock: clock, reps: reps) {
                    try #require(FlashAttentionD512Metal.attention(queries: q, keys: k, values: k, scale: scale, mask: .causal))
                }
                let flops = 2.0 * Double(16) * Double(seqLen) * Double(seqLen) * Double(512)
                let line = String(
                    format: "BENCH T=%d Hkv=%d | stock=%.2fms (%.2fTF, pk=%.1fMB) | legacy=%.2fms (%.2fTF, pk=%.1fMB) | flash=%.2fms (%.2fTF, %.2fx vs stock, %.2fx vs legacy, pk=%.1fMB) | flashK==V=%.2fms (%.2fTF, pk=%.1fMB)",
                    seqLen, kvHeads,
                    stock.ms, flops / (stock.ms * 1e9), stock.peakMB,
                    legacy.ms, flops / (legacy.ms * 1e9), legacy.peakMB,
                    flash.ms, flops / (flash.ms * 1e9), stock.ms / flash.ms, legacy.ms / flash.ms, flash.peakMB,
                    flashKeqV.ms, flops / (flashKeqV.ms * 1e9), flashKeqV.peakMB
                )
                print(line)
                #expect(flash.ms > 0)
            }
        }
    }

    private static func timePath(
        clock: ContinuousClock,
        reps: Int,
        _ body: () throws -> MLXArray
    ) throws -> (ms: Double, peakMB: Double) {
        let warm = try body()
        eval(warm)
        Memory.clearCache()
        Memory.peakMemory = 0
        var times: [Double] = []
        for _ in 0 ..< reps {
            let start = clock.now
            let out = try body()
            eval(out)
            let dt = start.duration(to: clock.now)
            let ms = Double(dt.components.seconds) * 1e3 + Double(dt.components.attoseconds) * 1e-15
            times.append(ms)
        }
        times.sort()
        let median = times[times.count / 2]
        let peakMB = Double(Memory.peakMemory) / Double(1 << 20)
        return (median, peakMB)
    }
}

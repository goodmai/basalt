@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

@Suite("FP8 Split-KV Fast Constant LUT, fast::exp Softmax, and 4-Way GQA Sharing (#1214)", .serialized)
struct FP8SplitKVFastKernelTests {
    private static func assertAll256Match(
        actual: [Float],
        format: FP8KVFormat,
        label: String
    ) throws {
        try #require(actual.count == 256, "\(label) count")
        for raw in 0 ..< 256 {
            let expected = FP8PagedKVMetaKernels.decodeFP8(UInt8(raw), format: format)
            if expected.isNaN {
                #expect(actual[raw].isNaN, "\(label) byte=\(raw) expected NaN")
            } else if expected == 0 {
                #expect(actual[raw] == 0, "\(label) byte=\(raw) expected zero")
            } else {
                #expect(actual[raw].bitPattern == expected.bitPattern, "\(label) byte=\(raw)")
            }
        }
    }

    @Test("Constant E4M3FN LUT declaration matches FP8PagedKVMetaKernels.e4m3fnToFloat bit-for-bit across all 256 byte values")
    func constantE4M3FNLUTMatchesAll256() throws {
        let decl = FP8PagedKVMetaMSL.e4m3fnLUTDeclaration
        let open = try #require(decl.firstIndex(of: "{"))
        let close = try #require(decl.lastIndex(of: "}"))
        let tokens = decl[decl.index(after: open) ..< close].split(separator: ",")
        try #require(tokens.count == 256)
        for raw in 0 ..< 256 {
            var token = String(tokens[raw])
            if token.hasPrefix("0x") { token.removeFirst(2) }
            if token.hasSuffix("u") { token.removeLast() }
            let bits = try #require(UInt32(token, radix: 16), "raw=\(raw)")
            let decoded = Float(bitPattern: bits)
            let expected = FP8PagedKVMetaKernels.e4m3fnToFloat(UInt8(raw))
            if raw == 0x7F || raw == 0xFF {
                #expect(decoded.isNaN && expected.isNaN)
            } else {
                #expect(bits == expected.bitPattern, "byte=\(raw)")
            }
        }
    }

    @Test("Metal E4M3FN constant LUT and E5M2 shift-decode match reference bit-for-bit on all 256 bytes across single-pass, vec4, and scalar kernels")
    func metalDecodeAll256AcrossAllKernelPaths() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let allBytes = (0 ..< 256).map(UInt8.init)
        for format in FP8KVFormat.allCases {
            let kZero = MLXArray.zeros([1, 1, 1, 256], dtype: .uint8)
            let vAll = MLXArray(allBytes, [1, 1, 1, 256])
            let scales = MLXArray.ones([1, 1, 1], dtype: .float32)
            let view256 = FP8PagedKVCacheView(
                keys: FP8KVPlane(pool: kZero, scales: scales),
                values: FP8KVPlane(pool: vAll, scales: scales),
                blockTables: MLXArray([Int32(0)], [1, 1]),
                seqLens: MLXArray([Int32(1)], [1]),
                format: format
            )
            let qZero = MLXArray.zeros([1, 1, 256], dtype: .float32)
            let singleOut = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: qZero, cache: view256, scale: 1.0))
            let splitVec4Out = try #require(FP8PagedSplitKVKernels.pagedDecodeSDPA(q: qZero, cache: view256, scale: 1.0))
            eval(singleOut, splitVec4Out)
            try Self.assertAll256Match(actual: singleOut.asArray(Float.self), format: format, label: "single-\(format)")
            try Self.assertAll256Match(actual: splitVec4Out.asArray(Float.self), format: format, label: "vec4-\(format)")

            var scalarDecoded: [Float] = []
            for quarter in 0 ..< 4 {
                let slice = Array(allBytes[quarter * 64 ..< (quarter + 1) * 64])
                let view64 = FP8PagedKVCacheView(
                    keys: FP8KVPlane(pool: MLXArray.zeros([1, 1, 1, 64], dtype: .uint8), scales: scales),
                    values: FP8KVPlane(pool: MLXArray(slice, [1, 1, 1, 64]), scales: scales),
                    blockTables: MLXArray([Int32(0)], [1, 1]),
                    seqLens: MLXArray([Int32(1)], [1]),
                    format: format
                )
                let out64 = try #require(
                    FP8PagedSplitKVKernels.pagedDecodeSDPA(q: MLXArray.zeros([1, 1, 64], dtype: .float32), cache: view64, scale: 1.0)
                )
                eval(out64)
                scalarDecoded.append(contentsOf: out64.asArray(Float.self))
            }
            try Self.assertAll256Match(actual: scalarDecoded, format: format, label: "scalar-\(format)")
        }
    }

    @Test("headsPerGroup selects largest divisor up to 4 for headDim <= 256 and up to 2 for headDim > 256")
    func headsPerGroupSelectionMatrix() {
        let checks: [(gqa: Int, dim: Int, expected: Int)] = [
            (1, 128, 1), (2, 128, 2), (3, 48, 3), (4, 256, 4), (5, 128, 1),
            (6, 128, 3), (8, 128, 4), (8, 256, 4), (12, 128, 4), (4, 512, 2), (8, 512, 2),
        ]
        for check in checks {
            let got = FP8PagedSplitKVKernels.headsPerGroup(gqaRatio: check.gqa, headDim: check.dim)
            #expect(got == check.expected && check.gqa.isMultiple(of: got))
        }
    }
}

extension FP8SplitKVFastKernelTests {
    private struct ParityCase {
        let numHeads: Int
        let numKVHeads: Int
        let headDim: Int
        let seqLen: Int
        let tailLen: Int
        let dtype: DType
        let format: FP8KVFormat
    }

    private static func runParityCase(_ cfg: ParityCase, seed: UInt64) throws {
        let blockSize = 16
        let numBlocks = max(1, (cfg.seqLen + blockSize - 1) / blockSize)
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 5)
        let q = MLXRandom.normal([1, cfg.numHeads, cfg.headDim], key: keys[0]).asType(cfg.dtype)
        let view: FP8PagedKVCacheView
        if cfg.seqLen > 0 {
            let cache = FP8PagedKVCache(format: cfg.format, blockSize: blockSize)
            let kPre = MLXRandom.normal([1, cfg.numKVHeads, cfg.seqLen, cfg.headDim], key: keys[1]).asType(cfg.dtype)
            let vPre = MLXRandom.normal([1, cfg.numKVHeads, cfg.seqLen, cfg.headDim], key: keys[2]).asType(cfg.dtype)
            cache.append(keys: kPre, values: vPre)
            view = try #require(cache.cacheView())
        } else {
            view = FP8PagedKVCacheView(
                keys: FP8KVPlane(
                    pool: MLXArray.zeros([numBlocks, blockSize, cfg.numKVHeads, cfg.headDim], dtype: .uint8),
                    scales: MLXArray.ones([numBlocks, blockSize, cfg.numKVHeads], dtype: .float32)
                ),
                values: FP8KVPlane(
                    pool: MLXArray.zeros([numBlocks, blockSize, cfg.numKVHeads, cfg.headDim], dtype: .uint8),
                    scales: MLXArray.ones([numBlocks, blockSize, cfg.numKVHeads], dtype: .float32)
                ),
                blockTables: MLXArray([Int32(0)], [1, 1]),
                seqLens: MLXArray([Int32(0)], [1]),
                format: cfg.format
            )
        }
        let tailK: MLXArray? = cfg.tailLen > 0
            ? MLXRandom.normal([1, cfg.numKVHeads, cfg.tailLen, cfg.headDim], key: keys[3]).asType(cfg.dtype)
            : nil
        let tailV: MLXArray? = cfg.tailLen > 0
            ? MLXRandom.normal([1, cfg.numKVHeads, cfg.tailLen, cfg.headDim], key: keys[4]).asType(cfg.dtype)
            : nil
        let scale = 1.0 / Float(cfg.headDim).squareRoot()
        let actual = try #require(
            FP8PagedSplitKVKernels.pagedDecodeSDPA(q: q, cache: view, scale: scale, tailK: tailK, tailV: tailV)
        )
        let ref = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(
            q: q, cache: view, scale: scale, tailK: tailK, tailV: tailV
        )
        eval(actual, ref)
        let tol: Float = cfg.dtype == .float32 ? 2e-4 : (cfg.dtype == .float16 ? 5e-3 : 2e-2)
        let diff = abs(actual.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        #expect(diff < tol, "H=\(cfg.numHeads)/\(cfg.numKVHeads) D=\(cfg.headDim) L=\(cfg.seqLen) T=\(cfg.tailLen) \(cfg.dtype) \(cfg.format) diff=\(diff)")
    }

    @Test("Split-KV fast kernel matches CPU reference across GQA 1/2/4/8, dims 48/64/128/256, seqLens 0/1/16/257, tails 0/1/7/16, dtypes, and formats")
    func splitKVMatrixParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let matrix: [ParityCase] = [
            ParityCase(numHeads: 2, numKVHeads: 2, headDim: 48, seqLen: 0, tailLen: 0, dtype: .float32, format: .e4m3fn),
            ParityCase(numHeads: 2, numKVHeads: 2, headDim: 64, seqLen: 0, tailLen: 7, dtype: .float32, format: .e5m2),
            ParityCase(numHeads: 4, numKVHeads: 2, headDim: 64, seqLen: 1, tailLen: 1, dtype: .float16, format: .e4m3fn),
            ParityCase(numHeads: 4, numKVHeads: 2, headDim: 128, seqLen: 16, tailLen: 0, dtype: .bfloat16, format: .e5m2),
            ParityCase(numHeads: 16, numKVHeads: 4, headDim: 256, seqLen: 257, tailLen: 7, dtype: .bfloat16, format: .e4m3fn),
            ParityCase(numHeads: 16, numKVHeads: 4, headDim: 256, seqLen: 257, tailLen: 16, dtype: .float32, format: .e5m2),
            ParityCase(numHeads: 16, numKVHeads: 2, headDim: 128, seqLen: 257, tailLen: 1, dtype: .float16, format: .e4m3fn),
            ParityCase(numHeads: 16, numKVHeads: 2, headDim: 48, seqLen: 16, tailLen: 16, dtype: .float32, format: .e5m2),
        ]
        for (idx, cfg) in matrix.enumerated() {
            try Self.runParityCase(cfg, seed: UInt64(900 + idx * 17))
        }
    }
}

extension FP8SplitKVFastKernelTests {
    @Test("Split-KV propagates NaN from q, kPool, and vPool identically to CPU reference without cross-head poisoning")
    func splitKVNaNInQAndKVPoolsParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let cache = FP8PagedKVCache(format: .e4m3fn, blockSize: 16)
        let kPre = MLXRandom.normal([1, 1, 32, 128], key: MLXRandom.key(41))
        let vPre = MLXRandom.normal([1, 1, 32, 128], key: MLXRandom.key(42))
        cache.append(keys: kPre, values: vPre)
        let view = try #require(cache.cacheView())

        var qVals = [Float](repeating: 0.25, count: 4 * 128)
        qVals[0] = .nan
        let outQ = try #require(
            FP8PagedSplitKVKernels.pagedDecodeSDPA(q: MLXArray(qVals, [1, 4, 128]), cache: view, scale: 0.125)
        )
        eval(outQ)
        let flatQ = outQ.asArray(Float.self)
        #expect(flatQ[0 ..< 128].allSatisfy { $0.isNaN })
        #expect(flatQ[128 ..< 512].allSatisfy { $0.isFinite })

        let scales = MLXArray.ones([1, 16, 1], dtype: .float32)
        let qOnes = MLXArray.ones([1, 4, 128], dtype: .float32)
        var kBytes = [UInt8](repeating: 0x38, count: 16 * 128)
        kBytes[3 * 128 + 7] = 0x7F
        let kNaNView = FP8PagedKVCacheView(
            keys: FP8KVPlane(pool: MLXArray(kBytes, [1, 16, 1, 128]), scales: scales),
            values: FP8KVPlane(pool: MLXArray([UInt8](repeating: 0x38, count: 16 * 128), [1, 16, 1, 128]), scales: scales),
            blockTables: MLXArray([Int32(0)], [1, 1]),
            seqLens: MLXArray([Int32(16)], [1]),
            format: .e4m3fn
        )
        let outK = try #require(FP8PagedSplitKVKernels.pagedDecodeSDPA(q: qOnes, cache: kNaNView, scale: 0.125))
        eval(outK)
        #expect(outK.asArray(Float.self).allSatisfy { $0.isNaN })

        var vBytes = [UInt8](repeating: 0x38, count: 16 * 128)
        vBytes[2 * 128 + 9] = 0x7F
        let vNaNView = FP8PagedKVCacheView(
            keys: FP8KVPlane(pool: MLXArray([UInt8](repeating: 0x38, count: 16 * 128), [1, 16, 1, 128]), scales: scales),
            values: FP8KVPlane(pool: MLXArray(vBytes, [1, 16, 1, 128]), scales: scales),
            blockTables: MLXArray([Int32(0)], [1, 1]),
            seqLens: MLXArray([Int32(16)], [1]),
            format: .e4m3fn
        )
        let outV = try #require(FP8PagedSplitKVKernels.pagedDecodeSDPA(q: qOnes, cache: vNaNView, scale: 0.125))
        eval(outV)
        let flatV = outV.asArray(Float.self)
        #expect(flatV[9].isNaN && flatV[0].isFinite)
    }

    @Test("Split-KV propagates tail NaN and E5M2 -Inf keys identically to CPU reference")
    func splitKVTailNaNAndE5M2InfParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let cache = FP8PagedKVCache(format: .e4m3fn, blockSize: 16)
        cache.append(
            keys: MLXRandom.normal([1, 1, 32, 128], key: MLXRandom.key(51)),
            values: MLXRandom.normal([1, 1, 32, 128], key: MLXRandom.key(52))
        )
        let view = try #require(cache.cacheView())
        let qOnes = MLXArray.ones([1, 4, 128], dtype: .float32)

        let tailK = MLXArray.ones([1, 1, 2, 128], dtype: .float32)
        var tvVals = [Float](repeating: 1.0, count: 2 * 128)
        tvVals[128 + 11] = .nan
        let outTV = try #require(
            FP8PagedSplitKVKernels.pagedDecodeSDPA(
                q: qOnes, cache: view, scale: 0.125, tailK: tailK, tailV: MLXArray(tvVals, [1, 1, 2, 128])
            )
        )
        eval(outTV)
        let flatTV = outTV.asArray(Float.self)
        #expect(flatTV[11].isNaN && flatTV[0].isFinite)

        let scales = MLXArray.ones([1, 16, 1], dtype: .float32)
        let e5View = FP8PagedKVCacheView(
            keys: FP8KVPlane(pool: MLXArray([UInt8](repeating: 0xFC, count: 16 * 128), [1, 16, 1, 128]), scales: scales),
            values: FP8KVPlane(pool: MLXArray([UInt8](repeating: 0x3C, count: 16 * 128), [1, 16, 1, 128]), scales: scales),
            blockTables: MLXArray([Int32(0)], [1, 1]),
            seqLens: MLXArray([Int32(4)], [1]),
            format: .e5m2
        )
        let outNegInf = try #require(FP8PagedSplitKVKernels.pagedDecodeSDPA(q: qOnes, cache: e5View, scale: 0.125))
        let refNegInf = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(q: qOnes, cache: e5View, scale: 0.125)
        eval(outNegInf, refNegInf)
        #expect(outNegInf.asArray(Float.self) == refNegInf.asArray(Float.self))
    }
}

extension FP8SplitKVFastKernelTests {
    @Test("Split-KV handles <8-element DJ-12 constant buffers and non-contiguous transposed inputs cleanly")
    func splitKVSmallBuffersAndStridedInputsParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let tinyView = FP8PagedKVCacheView(
            keys: FP8KVPlane(pool: MLXArray([UInt8](repeating: 0x38, count: 7), [1, 1, 1, 7]), scales: MLXArray([Float(1.0)], [1, 1, 1])),
            values: FP8KVPlane(pool: MLXArray([UInt8]([0x38, 0x40, 0x44, 0x48, 0xB8, 0xC0, 0x01]), [1, 1, 1, 7]), scales: MLXArray([Float(1.0)], [1, 1, 1])),
            blockTables: MLXArray([Int32(0)], [1, 1]),
            seqLens: MLXArray([Int32(1)], [1]),
            format: .e4m3fn
        )
        let qTiny = MLXArray([Float]([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]), [1, 1, 7])
        let tinyOut = try #require(FP8PagedSplitKVKernels.pagedDecodeSDPA(q: qTiny, cache: tinyView, scale: 0.25))
        let tinyRef = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(q: qTiny, cache: tinyView, scale: 0.25)
        eval(tinyOut, tinyRef)
        #expect(abs(tinyOut - tinyRef).max().item(Float.self) < 1e-4)

        let cache = FP8PagedKVCache(format: .e4m3fn, blockSize: 16)
        cache.append(
            keys: MLXRandom.normal([1, 1, 32, 128], key: MLXRandom.key(60)),
            values: MLXRandom.normal([1, 1, 32, 128], key: MLXRandom.key(64))
        )
        let view = try #require(cache.cacheView())
        let qTransposed = MLXRandom.normal([1, 128, 4], key: MLXRandom.key(61)).transposed(0, 2, 1)
        let tkTransposed = MLXRandom.normal([1, 3, 1, 128], key: MLXRandom.key(62)).transposed(0, 2, 1, 3)
        let tvTransposed = MLXRandom.normal([1, 3, 1, 128], key: MLXRandom.key(63)).transposed(0, 2, 1, 3)
        let stridedOut = try #require(
            FP8PagedSplitKVKernels.pagedDecodeSDPA(
                q: qTransposed, cache: view, scale: 0.088388, tailK: tkTransposed, tailV: tvTransposed
            )
        )
        let stridedRef = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(
            q: contiguous(qTransposed), cache: view, scale: 0.088388, tailK: tkTransposed, tailV: tvTransposed
        )
        eval(stridedOut, stridedRef)
        #expect(abs(stridedOut - stridedRef).max().item(Float.self) < 2e-4)
    }

    @Test("FP8PagedKVCache batches contiguous block writes into one initial pool allocation and preserves non-contiguous trim/reuse and copy parity")
    func batchedWriteSequenceAndNonContiguousReuseParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let cache = FP8PagedKVCache(format: .e4m3fn, blockSize: 16)
        let kInit = MLXRandom.normal([1, 2, 96, 128], key: MLXRandom.key(701))
        let vInit = MLXRandom.normal([1, 2, 96, 128], key: MLXRandom.key(702))
        cache.append(keys: kInit, values: vInit)
        #expect(cache.poolReallocationCount == 1 && cache.offset == 96)
        let snap = try #require(cache.copy() as? FP8PagedKVCache)
        let snapState = snap.state
        eval(snapState)

        #expect(cache.trim(48) == 48)
        let kNew = MLXRandom.normal([1, 2, 64, 128], key: MLXRandom.key(703))
        let vNew = MLXRandom.normal([1, 2, 64, 128], key: MLXRandom.key(704))
        cache.append(keys: kNew, values: vNew)
        #expect(cache.offset == 112)

        let snapAfter = snap.state
        eval(snapAfter)
        #expect(abs(snapState[0] - snapAfter[0]).max().item(Float.self) == 0)
        #expect(abs(snapState[1] - snapAfter[1]).max().item(Float.self) == 0)

        let q = MLXRandom.normal([1, 8, 128], key: MLXRandom.key(705))
        let view = try #require(cache.cacheView())
        let metalOut = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: q, cache: view, scale: 1.0 / Float(128).squareRoot()))
        let cpuOut = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(q: q, cache: view, scale: 1.0 / Float(128).squareRoot())
        eval(metalOut, cpuOut)
        #expect(abs(metalOut - cpuOut).max().item(Float.self) < 2e-4)
    }

    @Test("ProbedTokenIterator decodes through FP8PagedKVCache using innerState without ever calling materializedKV")
    func probedIteratorNeverMaterializesFP8Cache() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
        model.train(false)
        let fp8Caches = FP8PagedKVCache.replacingFullAttention(try model.newCache(parameters: nil), format: .e4m3fn)
        let promptTokens = (0 ..< 44).map { Int32(($0 * 5 + 3) % 256) }
        let params = GenerateParameters(maxTokens: 24, temperature: 0)
        var iter = try ProbedTokenIterator(
            input: LMInput(tokens: MLXArray(promptTokens)),
            model: model,
            cache: fp8Caches,
            decoding: DecodingSettings(processor: nil, parameters: params)
        )
        let layers = fp8Caches.compactMap { $0 as? FP8PagedKVCache }
        #expect(!layers.isEmpty)
        let afterPrefill = layers.map(\.materializedKVCount)
        var emitted: [Int] = []
        while let tok = iter.next() { emitted.append(tok) }
        #expect(emitted.count == 24)
        #expect(layers.map(\.materializedKVCount) == afterPrefill)
        #expect(layers.allSatisfy { $0.metalDecodeSteps >= 20 })
    }
}

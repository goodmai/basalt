@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

@Suite("KIVI2BitFlashDecodeKernel Metal NSG=8 parity and KIVI2BitKVCache attention wiring (#228, #1214)", .serialized)
struct KIVI2FlashDecodeTests {
    private static func relError(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = a.asType(.float32) - b.asType(.float32)
        let denom = sqrt(sum(b.asType(.float32) * b.asType(.float32)).item(Float.self)) + 1e-6
        return sqrt(sum(diff * diff).item(Float.self)) / denom
    }

    @Test("TinyModel qwen3Small live decode runs KIVI2BitFlashDecodeKernel and matches stock KVCacheSimple")
    func tinyModelLiveKIVI2FlashDecodeParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
        let kiviCaches = KIVI2BitKVCache.replacingFullAttention(try model.newCache(parameters: nil), residualWindowSize: 8, precision: .fp16)
        let kiviLayers = kiviCaches.compactMap { $0 as? KIVI2BitKVCache }
        #expect(!kiviLayers.isEmpty)
        let prompt = MLXArray((0 ..< 72).map { Int32($0 % 256) }, [1, 72])
        _ = model(prompt, cache: kiviCaches)
        #expect(kiviLayers.allSatisfy { $0.quantizedTokenCount == 64 && $0.residualTokenCount == 8 })

        let stockRef = try model.newCache(parameters: nil)
        for i in 0 ..< stockRef.count {
            let st = kiviLayers[i].state
            (stockRef[i] as? KVCacheSimple)?.state = [st[0], st[1]]
        }
        let stepToken = MLXArray([Int32(17)], [1, 1])
        let kiviLogits = model(stepToken, cache: kiviCaches)
        let refLogits = model(stepToken, cache: stockRef)
        eval(kiviLogits, refLogits)
        #expect(kiviLayers.allSatisfy { $0.metalDecodeSteps == 1 })
        #expect(Self.relError(kiviLogits, refLogits) < 5e-3)
        #expect(argMax(kiviLogits, axis: -1).item(Int32.self) == argMax(refLogits, axis: -1).item(Int32.self))
    }

    @Test("KIVI2BitFlashDecodeKernel matches dense decoded SDPA across fp16/fp32, odd headDim, multi-chunk, and residual tails")
    func directKernelParityMatrix() throws {
        guard Device.defaultDevice() == .gpu else { return }
        for precision in [KIVIScalePrecision.fp16, .fp32] {
            for headDim in [32, 13] {
                for tailLen in [0, 5, 19] {
                    let cache = KIVI2BitKVCache(residualWindowSize: tailLen, flushChunkSize: 8, precision: precision)
                    let totalLen = 20 + tailLen
                    let count = 1 * 2 * totalLen * headDim
                    let kVals = (0 ..< count).map { Float(sin(Double($0) * 0.23) * 1.4) }
                    let vVals = (0 ..< count).map { Float(cos(Double($0) * 0.19) * 1.1) }
                    _ = cache.update(keys: MLXArray(kVals, [1, 2, totalLen, headDim]), values: MLXArray(vVals, [1, 2, totalLen, headDim]))
                    let extraK = (0 ..< (1 * 2 * 1 * headDim)).map { Float(sin(Double($0) * 0.31) * 0.9) }
                    let extraV = (0 ..< (1 * 2 * 1 * headDim)).map { Float(cos(Double($0) * 0.27) * 0.7) }
                    let qVals = (0 ..< (1 * 4 * headDim)).map { Float(sin(Double($0) * 0.17) * 0.8) }
                    let q = MLXArray(qVals, [1, 4, 1, headDim])
                    let clone = try #require(cache.copy() as? KIVI2BitKVCache)
                    let scale = Float(1.0 / Double(headDim).squareRoot())
                    let got = cache.updateAndAttend(queries: q, keys: MLXArray(extraK, [1, 2, 1, headDim]), values: MLXArray(extraV, [1, 2, 1, headDim]), scale: scale, mask: .none)
                    let (refK, refV) = clone.update(keys: MLXArray(extraK, [1, 2, 1, headDim]), values: MLXArray(extraV, [1, 2, 1, headDim]))
                    let expected = MLXFast.scaledDotProductAttention(queries: q, keys: refK, values: refV, scale: scale, mask: .none)
                    eval(got, expected)
                    #expect(cache.metalDecodeSteps == 1)
                    #expect(Self.relError(got, expected) < 1e-4, "p=\(precision) d=\(headDim) tail=\(tailLen)")
                }
            }
        }
    }

    @Test("KIVI2BitFlashDecodeKernel propagates NaN under zero weight and updateAndAttend rejects shape mismatches safely")
    func nanPropagationAndAdmissionGuard() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let d = 32
        let kPacked = MLXArray.zeros([1, 1, 2, d / 4], dtype: .uint8)
        let kMins = MLXArray([Float](repeating: 1.0, count: d) + [Float](repeating: -1.0, count: d), [1, 1, 2, d])
        let kScales = MLXArray.zeros([1, 1, 2, d], dtype: .float32)
        let vPacked = MLXArray.zeros([1, 1, 2, d / 4], dtype: .uint8)
        let vMins = MLXArray([Float(1.0), Float.nan], [1, 1, 2])
        let vScales = MLXArray.zeros([1, 1, 2], dtype: .float32)
        let cids = MLXArray([Int32(0), Int32(1)], [2])
        let dummy = MLXArray.zeros([1, 1, 1, d], dtype: .float32)
        let view = KIVI2BitFlashDecodeView(
            kPacked: kPacked, kMins: kMins, kScales: kScales,
            vPacked: vPacked, vMins: vMins, vScales: vScales,
            tokenChunkIds: cids, tailK: dummy, tailV: dummy,
            headDim: d, quantizedTokens: 2, tailTokens: 0
        )
        let out = try #require(KIVI2BitFlashDecodeKernel.decodeSDPA(q: MLXArray.ones([1, 1, d]), view: view, scale: 2.0))
        eval(out)
        let allNaN = contiguous(out.asType(.float32)).asArray(Float.self).allSatisfy(\.isNaN)
        #expect(allNaN)

        let cache = KIVI2BitKVCache(residualWindowSize: 0, flushChunkSize: 4, precision: .fp16)
        _ = cache.update(keys: MLXArray.ones([1, 1, 4, 16]), values: MLXArray.ones([1, 1, 4, 16]))
        let mismatch = cache.updateAndAttend(queries: MLXArray.ones([1, 1, 1, 32]), keys: MLXArray.ones([1, 1, 1, 32]), values: MLXArray.ones([1, 1, 1, 32]), scale: 0.25, mask: .none)
        eval(mismatch)
        #expect(mismatch.shape == [1, 1, 1, 32] && cache.offset == 4 && cache.shapeMismatchRejections == 1 && cache.quantizedTokenCount == 4)
    }

    @Test("KIVI2BitFlashDecodeKernel matches fp16/bf16 rounded dequant tie and falls back on mixed dtypes")
    func roundedDequantLowPrecisionTie() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let tieCache = KIVI2BitKVCache(residualWindowSize: 1, flushChunkSize: 2, precision: .fp16)
        let k0 = MLXArray.zeros([1, 1, 1, 32], dtype: .float16)
        let k1 = MLXArray.ones([1, 1, 1, 32], dtype: .float16)
        let preK = concatenated([k0, k1], axis: 2)
        let preV = concatenated([k0, k1], axis: 2)
        _ = tieCache.update(keys: preK, values: preV)
        var qData = [Float](repeating: 0, count: 32)
        qData[0] = 4096
        let qTie = MLXArray(qData, [1, 1, 1, 32]).asType(.float16)
        let tieClone = try #require(tieCache.copy() as? KIVI2BitKVCache)
        let gotTie = tieCache.updateAndAttend(queries: qTie, keys: k1, values: k0, scale: 1.0, mask: .none)
        let (tk, tv) = tieClone.update(keys: k1, values: k0)
        let expTie = MLXFast.scaledDotProductAttention(queries: qTie, keys: tk, values: tv, scale: 1.0, mask: .none)
        eval(gotTie, expTie)
        #expect(tieCache.metalDecodeSteps == 1)
        #expect(abs(gotTie[0, 0, 0, 0].asType(.float32).item(Float.self) - 0.5) < 1e-2)
        #expect(Self.relError(gotTie, expTie) < 1e-3)

        let mixedOut = tieCache.updateAndAttend(queries: qTie.asType(.float32), keys: k1, values: k0, scale: 1.0, mask: .none)
        eval(mixedOut)
        #expect(tieCache.metalDecodeSteps == 1)

        let bfCache = KIVI2BitKVCache(residualWindowSize: 1, flushChunkSize: 2, precision: .fp16)
        _ = bfCache.update(keys: preK.asType(.bfloat16), values: preV.asType(.bfloat16))
        let bfClone = try #require(bfCache.copy() as? KIVI2BitKVCache)
        let bfQ = qTie.asType(.bfloat16)
        let gotBf = bfCache.updateAndAttend(queries: bfQ, keys: k1.asType(.bfloat16), values: k0.asType(.bfloat16), scale: 1.0, mask: .none)
        let (bk, bv) = bfClone.update(keys: k1.asType(.bfloat16), values: k0.asType(.bfloat16))
        let expBf = MLXFast.scaledDotProductAttention(queries: bfQ, keys: bk, values: bv, scale: 1.0, mask: .none)
        eval(gotBf, expBf)
        #expect(bfCache.metalDecodeSteps == 1)
        #expect(Self.relError(gotBf, expBf) < 1e-2)
    }

    @Test("KIVI2BitFlashDecodeKernel enforces maxHeadDim and handles multi-flush D=65 zero tail")
    func maxHeadDimGuardAndMultiFlushZeroTail() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let bigD = KIVI2BitFlashDecodeKernel.maxHeadDim + 1
        let bigCache = KIVI2BitKVCache(residualWindowSize: 0, flushChunkSize: 2, precision: .fp16)
        _ = bigCache.update(keys: MLXArray.ones([1, 1, 2, bigD]), values: MLXArray.ones([1, 1, 2, bigD]))
        let bigOut = bigCache.updateAndAttend(queries: MLXArray.ones([1, 1, 1, bigD]), keys: MLXArray.ones([1, 1, 1, bigD]), values: MLXArray.ones([1, 1, 1, bigD]), scale: 0.05, mask: .none)
        eval(bigOut)
        #expect(bigCache.metalDecodeSteps == 0 && bigOut.shape == [1, 1, 1, bigD])

        let d = 65
        let mfCache = KIVI2BitKVCache(residualWindowSize: 0, flushChunkSize: 4, precision: .fp16)
        _ = mfCache.update(
            keys: MLXArray((0 ..< (4 * d)).map { Float($0 % 7) * 0.15 }, [1, 1, 4, d]),
            values: MLXArray((0 ..< (4 * d)).map { Float(cos(Double($0) * 0.11)) }, [1, 1, 4, d])
        )
        _ = mfCache.update(
            keys: MLXArray((0 ..< (4 * d)).map { -2.0 + Float($0 % 11) * 0.5 }, [1, 1, 4, d]),
            values: MLXArray((0 ..< (4 * d)).map { Float(sin(Double($0) * 0.17)) }, [1, 1, 4, d])
        )
        _ = mfCache.update(
            keys: MLXArray((0 ..< (3 * d)).map { 0.5 + Float(sin(Double($0) * 0.29)) }, [1, 1, 3, d]),
            values: MLXArray((0 ..< (3 * d)).map { Float(cos(Double($0) * 0.23)) }, [1, 1, 3, d])
        )
        let mfClone = try #require(mfCache.copy() as? KIVI2BitKVCache)
        let lastK = MLXArray((0 ..< d).map { -0.4 + Float(cos(Double($0) * 0.31)) }, [1, 1, 1, d])
        let lastV = MLXArray((0 ..< d).map { Float(sin(Double($0) * 0.37)) }, [1, 1, 1, d])
        let qMF = MLXArray((0 ..< d).map { Float(sin(Double($0) * 0.13)) * 0.7 }, [1, 1, 1, d])
        let scaleMF = Float(1.0 / Double(d).squareRoot())
        let gotMF = mfCache.updateAndAttend(queries: qMF, keys: lastK, values: lastV, scale: scaleMF, mask: .none)
        let (mk, mv) = mfClone.update(keys: lastK, values: lastV)
        let expMF = MLXFast.scaledDotProductAttention(queries: qMF, keys: mk, values: mv, scale: scaleMF, mask: .none)
        eval(gotMF, expMF)
        #expect(mfCache.quantizedTokenCount == 12 && mfCache.residualTokenCount == 0 && mfCache.metalDecodeSteps == 1)
        #expect(Self.relError(gotMF, expMF) < 1e-4)
    }
}

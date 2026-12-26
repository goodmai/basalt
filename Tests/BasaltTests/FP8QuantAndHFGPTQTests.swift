@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

@Suite("FP8 fused Metal quant kernel, in-place pool writes, copy isolation, and Decision guard (#228, #1214)", .serialized)
struct FP8QuantAndHFGPTQTests {
    @Test("Fused Metal quantizeToFP8 matches reference byte-for-byte across E4M3FN/E5M2, dtypes, odd headDim, zero/NaN/Inf, midpoints, and tiny normal floor")
    func fusedFP8QuantMatchesReference() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let edgeValues: [Float] = [
            0.0, -0.0, 57_344.0, -57_344.0, Float(1.125).nextUp, -Float(1.125).nextUp,
            Float(1.0 / 65_536.0), Float(1.0 / 1024.0), 448.0, -448.0, .infinity, -.infinity, .nan,
        ]
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            for dtype in [DType.float32, .float16, .bfloat16] {
                for headDim in [13, 64] {
                    var vals = [Float](repeating: 0, count: 2 * 2 * 3 * headDim)
                    for i in 0 ..< vals.count {
                        vals[i] = Float(sin(Double(i) * 0.37) * 12.5)
                    }
                    for j in 0 ..< min(edgeValues.count, headDim) {
                        vals[j] = edgeValues[j]
                    }
                    let zeroRowStart = 2 * headDim
                    for j in 0 ..< headDim { vals[zeroRowStart + j] = 0.0 }
                    let x = MLXArray(vals, [2, 2, 3, headDim]).asType(dtype)
                    let fused = try #require(FP8PagedKVQuantKernel.quantize(x, format: format))
                    let ref = FP8PagedKVMetaKernels.quantizeToFP8Reference(x, format: format)
                    eval(fused.codes, fused.scales, ref.codes, ref.scales)
                    #expect(fused.codes.shape == ref.codes.shape && fused.scales.shape == ref.scales.shape)
                    #expect(fused.codes.asArray(UInt8.self) == ref.codes.asArray(UInt8.self))
                    let scaleDiff = abs(fused.scales - ref.scales).max().item(Float.self)
                    #expect(scaleDiff <= 1e-6)
                }
            }
            let minN = Float.leastNormalMagnitude
            let tinyMixed = MLXArray([0.0, minN, -minN, 2 * minN], [1, 1, 1, 4])
            let fusedTiny = try #require(FP8PagedKVQuantKernel.quantize(tinyMixed, format: format))
            let refTiny = FP8PagedKVMetaKernels.quantizeToFP8Reference(tinyMixed, format: format)
            eval(fusedTiny.codes, fusedTiny.scales, refTiny.codes, refTiny.scales)
            #expect(fusedTiny.codes.asArray(UInt8.self) == refTiny.codes.asArray(UInt8.self))
            #expect(fusedTiny.scales.item(Float.self) >= minN)
            #expect(refTiny.scales.item(Float.self) >= minN)
            let recon = FP8PagedKVMetaKernels.dequantizeFromFP8(
                codes: fusedTiny.codes, scales: fusedTiny.scales, format: format, dtype: .float32
            )
            eval(recon)
            #expect(recon.asArray(Float.self).allSatisfy { $0.isFinite })
        }
    }

    @Test("TinyModel qwen3Small FP8 paged cache matches independent quantized-at-flush stock reference logits and argmax across all 10 decode steps")
    func tinyModelFP8InPlaceParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            let fp8Caches = FP8PagedKVCache.replacingFullAttention(try model.newCache(parameters: nil), format: format, blockSize: 4)
            let fp8Layers = fp8Caches.compactMap { $0 as? FP8PagedKVCache }
            let firstFP8 = try #require(fp8Layers.first)
            let refCaches: [any KVCache] = try model.newCache(parameters: nil).map {
                type(of: $0) == KVCacheSimple.self ? ReferenceQuantizedAtFlushCache(format: format, blockSize: 4) : $0
            }
            let prompt = MLXArray((0 ..< 19).map { Int32($0 % 128) }, [1, 19])
            _ = model(prompt, cache: fp8Caches)
            _ = model(prompt, cache: refCaches)
            var tok = MLXArray([Int32(7)], [1, 1])
            for step in 0 ..< 10 {
                let lF = model(tok, cache: fp8Caches)
                let lR = model(tok, cache: refCaches)
                eval(lF, lR)
                let a = lF.asType(.float32)
                let b = lR.asType(.float32)
                let relErr = abs(a - b).max().item(Float.self) / max(Float(1e-5), abs(b).max().item(Float.self))
                let argF = argMax(a[0..., -1, 0...], axis: -1).item(Int32.self)
                let argR = argMax(b[0..., -1, 0...], axis: -1).item(Int32.self)
                #expect(relErr < 1e-3, "format=\(format) step=\(step) relErr=\(relErr)")
                #expect(argF == argR, "format=\(format) step=\(step)")
                tok = MLXArray([argR], [1, 1])
            }
            #expect(fp8Layers.allSatisfy { $0.metalDecodeSteps == 10 && !$0.denseFallbackActive })
            let view = try #require(firstFP8.cacheView())
            let qProbe = MLXArray.ones([1, view.kPool.dim(2), view.kPool.dim(3)], dtype: .float32) * Float(0.25)
            let metalOut = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: qProbe, cache: view, scale: 0.125))
            let cpuOut = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(q: qProbe, cache: view, scale: 0.125)
            eval(metalOut, cpuOut)
            #expect(abs(metalOut - cpuOut).max().item(Float.self) < 1e-4)
        }
    }

    @Test("FP8PagedKVCache copy unshares on trim-and-overwrite for both K and V planes in both write directions")
    func fp8CloneIsolationBothDirections() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let base = FP8PagedKVCache(format: .e4m3fn, blockSize: 4)
        let k0 = MLXArray(Array(repeating: Float(1.5), count: 1 * 2 * 12 * 8), [1, 2, 12, 8])
        let v0 = MLXArray(Array(repeating: Float(-2.5), count: 1 * 2 * 12 * 8), [1, 2, 12, 8])
        base.append(keys: k0, values: v0)
        let clone = try #require(base.copy() as? FP8PagedKVCache)
        let cloneSnap = clone.state
        eval(cloneSnap)

        #expect(base.trim(8) == 8)
        let k1 = MLXArray(Array(repeating: Float(11.0), count: 1 * 2 * 8 * 8), [1, 2, 8, 8])
        let v1 = MLXArray(Array(repeating: Float(-13.0), count: 1 * 2 * 8 * 8), [1, 2, 8, 8])
        base.append(keys: k1, values: v1)

        let cloneAfterBase = clone.state
        eval(cloneAfterBase)
        #expect(abs(cloneSnap[0].asType(.float32) - cloneAfterBase[0].asType(.float32)).max().item(Float.self) == 0)
        #expect(abs(cloneSnap[1].asType(.float32) - cloneAfterBase[1].asType(.float32)).max().item(Float.self) == 0)

        let clone2 = try #require(clone.copy() as? FP8PagedKVCache)
        #expect(clone2.trim(8) == 8)
        let k2 = MLXArray(Array(repeating: Float(23.0), count: 1 * 2 * 8 * 8), [1, 2, 8, 8])
        let v2 = MLXArray(Array(repeating: Float(-29.0), count: 1 * 2 * 8 * 8), [1, 2, 8, 8])
        clone2.append(keys: k2, values: v2)

        let cloneAfterClone2 = clone.state
        eval(cloneAfterClone2)
        #expect(abs(cloneSnap[0].asType(.float32) - cloneAfterClone2[0].asType(.float32)).max().item(Float.self) == 0)
        #expect(abs(cloneSnap[1].asType(.float32) - cloneAfterClone2[1].asType(.float32)).max().item(Float.self) == 0)
        let baseState = base.state
        eval(baseState)
        #expect(abs(baseState[0][0..., 0..., 4 ..< 12, 0...].asType(.float32) - k1).max().item(Float.self) < 0.2)
        #expect(abs(baseState[1][0..., 0..., 4 ..< 12, 0...].asType(.float32) - v1).max().item(Float.self) < 0.2)
    }

    @Test("Both MACaQNativeLoader and common MLXInferenceEngine.loadContainer refuse Nemotron Decision bundles with a basalt decide hint")
    func decisionBundleRefusedAtCommonAndDirectEntries() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "decision-guard-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let cfg = #"{"architectures":["NemotronForDecision"],"model_type":"ministral3","macaq_quantization":{"version":1,"alpha":1.0,"modules":{}}}"#
        try Data(cfg.utf8).write(to: dir.appending(component: "config.json"))
        try Data(#"{"labels":{"choice":["A","B"]}}"#.utf8).write(to: dir.appending(component: "decision.json"))
        do {
            _ = try await MACaQNativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
            Issue.record("Expected MACaQNativeLoader to refuse Nemotron Decision bundle")
        } catch let error as BasaltError {
            #expect(error.localizedDescription.contains("basalt decide"))
        }
        let engine = MLXInferenceEngine()
        do {
            _ = try await engine.loadContainer(from: dir)
            Issue.record("Expected MLXInferenceEngine.loadContainer to refuse Nemotron Decision bundle")
        } catch let error as BasaltError {
            #expect(error.localizedDescription.contains("basalt decide"))
        }
    }

}

extension FP8QuantAndHFGPTQTests {
    @Test("FP8 LUT + block-loop SDPA matches CPU reference for blockSize < NSG (4) and >= NSG (16) including zero-weight NaN propagation")
    func fp8LUTBlockLoopParityAndZeroWeightNaN() throws {
        guard Device.defaultDevice() == .gpu else { return }
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            for blockSize in [4, 16] {
                let cache = FP8PagedKVCache(format: format, blockSize: blockSize)
                let seqLen = blockSize * 2 + 3
                var kVals = [Float](repeating: 0, count: 1 * 2 * seqLen * 32)
                var vVals = [Float](repeating: 0, count: 1 * 2 * seqLen * 32)
                for i in 0 ..< kVals.count {
                    kVals[i] = Float(sin(Double(i) * 0.23) * 3.0)
                    vVals[i] = Float(cos(Double(i) * 0.19) * 2.5)
                }
                cache.append(keys: MLXArray(kVals, [1, 2, seqLen, 32]), values: MLXArray(vVals, [1, 2, seqLen, 32]))
                let view = try #require(cache.cacheView())
                let q = MLXArray((0 ..< (1 * 4 * 32)).map { Float(sin(Double($0) * 0.41)) }, [1, 4, 32])
                let metalOut = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: q, cache: view, scale: 0.125))
                let cpuOut = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(q: q, cache: view, scale: 0.125)
                eval(metalOut, cpuOut)
                #expect(abs(metalOut - cpuOut).max().item(Float.self) < 1e-4, "format=\(format) bs=\(blockSize)")
            }
            let nanByte: UInt8 = format == .e5m2 ? 0x7E : 0x7F
            var kBytes = [UInt8](repeating: 0, count: 4 * 8)
            kBytes[0] = format == .e5m2 ? 0x44 : 0x48
            var vBytes = [UInt8](repeating: 0, count: 4 * 8)
            for j in 0 ..< 8 { vBytes[8 + j] = nanByte }
            let kPool = MLXArray(kBytes, [1, 4, 1, 8])
            let vPool = MLXArray(vBytes, [1, 4, 1, 8])
            let scales = MLXArray.ones([1, 4, 1], dtype: .float32)
            let nanView = FP8PagedKVCacheView(
                keys: FP8KVPlane(pool: kPool, scales: scales),
                values: FP8KVPlane(pool: vPool, scales: scales),
                blockTables: MLXArray([Int32(0)], [1, 1]),
                seqLens: MLXArray([Int32(2)], [1]),
                format: format
            )
            let qHi = MLXArray([Float(4096), 0, 0, 0, 0, 0, 0, 0], [1, 1, 8])
            let metalNan = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: qHi, cache: nanView, scale: 1.0))
            eval(metalNan)
            #expect(metalNan.asArray(Float.self).allSatisfy { $0.isNaN })
        }
    }

    @Test("FP8 Split-KV GQA-shared vec4 and scalar kernels match CPU reference with and without tail buffers and NaN")
    func fp8SplitKVGQAVec4AndTailParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let cases: [(numHeads: Int, numKVHeads: Int, headDim: Int, blocks: Int, tailLen: Int, dtype: DType)] = [
            (16, 4, 256, 10, 0, .float32),
            (16, 4, 256, 10, 7, .bfloat16),
            (6, 2, 48, 9, 3, .float32),
        ]
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            for cfg in cases {
                let blockSize = 16
                let prefixLen = cfg.blocks * blockSize - 3
                let cache = FP8PagedKVCache(format: format, blockSize: blockSize)
                let kPre = MLXRandom.normal([1, cfg.numKVHeads, prefixLen, cfg.headDim], key: MLXRandom.key(11)).asType(cfg.dtype)
                let vPre = MLXRandom.normal([1, cfg.numKVHeads, prefixLen, cfg.headDim], key: MLXRandom.key(17)).asType(cfg.dtype)
                cache.append(keys: kPre, values: vPre)
                let view = try #require(cache.cacheView())
                let q = MLXRandom.normal([1, cfg.numHeads, cfg.headDim], key: MLXRandom.key(23)).asType(cfg.dtype)
                let tailK: MLXArray? = cfg.tailLen > 0
                    ? MLXRandom.normal([1, cfg.numKVHeads, cfg.tailLen, cfg.headDim], key: MLXRandom.key(31)).asType(cfg.dtype)
                    : nil
                let tailV: MLXArray? = cfg.tailLen > 0
                    ? MLXRandom.normal([1, cfg.numKVHeads, cfg.tailLen, cfg.headDim], key: MLXRandom.key(37)).asType(cfg.dtype)
                    : nil
                let scale = 1.0 / Float(cfg.headDim).squareRoot()
                let metalOut = try #require(
                    FP8PagedKVMetaKernels.pagedDecodeSDPA(q: q, cache: view, scale: scale, tailK: tailK, tailV: tailV)
                )
                let cpuOut = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(
                    q: q, cache: view, scale: scale, tailK: tailK, tailV: tailV
                )
                eval(metalOut, cpuOut)
                let tol: Float = cfg.dtype == .bfloat16 ? 2e-2 : 2e-4
                let diff = abs(metalOut.asType(.float32) - cpuOut.asType(.float32)).max().item(Float.self)
                #expect(diff < tol, "fmt=\(format) D=\(cfg.headDim) tail=\(cfg.tailLen) diff=\(diff)")
            }
        }
        let cache = FP8PagedKVCache(format: .e4m3fn, blockSize: 16)
        cache.append(keys: MLXArray.ones([1, 1, 16, 128]), values: MLXArray.ones([1, 1, 16, 128]))
        let view = try #require(cache.cacheView())
        let q = MLXArray.ones([1, 4, 128])
        let nanTailK = MLXArray([Float](repeating: .nan, count: 128), [1, 1, 1, 128])
        let tailV = MLXArray.ones([1, 1, 1, 128])
        let mNan = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: q, cache: view, scale: 0.125, tailK: nanTailK, tailV: tailV))
        let cNan = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(q: q, cache: view, scale: 0.125, tailK: nanTailK, tailV: tailV)
        eval(mNan, cNan)
        #expect(mNan.asArray(Float.self).allSatisfy { $0.isNaN } && cNan.asArray(Float.self).allSatisfy { $0.isNaN })
    }
}

private final class ReferenceQuantizedAtFlushCache: KVCache {
    let format: FP8KVFormat
    let blockSize: Int
    var prefixK: MLXArray?
    var prefixV: MLXArray?
    var tailK: MLXArray?
    var tailV: MLXArray?

    init(format: FP8KVFormat, blockSize: Int) {
        self.format = format
        self.blockSize = blockSize
    }

    var offset: Int { (prefixK?.dim(2) ?? 0) + (tailK?.dim(2) ?? 0) }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { false }
    var state: [MLXArray] {
        get { [] }
        set {}
    }
    var metaState: [String] {
        get { [] }
        set {}
    }
    func innerState() -> [MLXArray] { [prefixK, prefixV, tailK, tailV].compactMap { $0 } }
    func trim(_ n: Int) -> Int { 0 }
    func copy() -> any KVCache { self }
    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        n > 1 ? .causal : .none
    }

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        tailK = tailK.map { concatenated([$0, keys], axis: 2) } ?? keys
        tailV = tailV.map { concatenated([$0, values], axis: 2) } ?? values
        let curTail = tailK?.dim(2) ?? 0
        let flushCount = (curTail / blockSize) * blockSize
        if flushCount > 0, let tk = tailK, let tv = tailV {
            let kHead = tk[0..., 0..., 0 ..< flushCount, 0...]
            let vHead = tv[0..., 0..., 0 ..< flushCount, 0...]
            let kQ = FP8PagedKVMetaKernels.quantizeToFP8Reference(kHead, format: format)
            let vQ = FP8PagedKVMetaKernels.quantizeToFP8Reference(vHead, format: format)
            let kRec = FP8PagedKVMetaKernels.dequantizeFromFP8(codes: kQ.codes, scales: kQ.scales, format: format, dtype: keys.dtype)
            let vRec = FP8PagedKVMetaKernels.dequantizeFromFP8(codes: vQ.codes, scales: vQ.scales, format: format, dtype: values.dtype)
            prefixK = prefixK.map { concatenated([$0, kRec], axis: 2) } ?? kRec
            prefixV = prefixV.map { concatenated([$0, vRec], axis: 2) } ?? vRec
            tailK = flushCount < curTail ? tk[0..., 0..., flushCount ..< curTail, 0...] : nil
            tailV = flushCount < curTail ? tv[0..., 0..., flushCount ..< curTail, 0...] : nil
        }
        let fullK = [prefixK, tailK].compactMap { $0 }
        let fullV = [prefixV, tailV].compactMap { $0 }
        return (
            fullK.count == 1 ? fullK[0] : concatenated(fullK, axis: 2),
            fullV.count == 1 ? fullV[0] : concatenated(fullV, axis: 2)
        )
    }
}

@Suite("FP8PagedKVCache rollback across flush, state roundtrip, and extreme blockSize bounds (#1214)", .serialized)
struct FP8PagedKVCacheRollbackAndBoundsTests {
    private static func makeAlternatingKV(rows: Int, shift: Int = 0) -> (MLXArray, MLXArray) {
        let count = 1 * 2 * rows * 16
        let kVals = (0 ..< count).map { Float(($0 + shift).isMultiple(of: 2) ? 1.0 : 0.3) }
        let vPattern: [Float] = [0.9, -0.25, 0.4, -0.7]
        let vVals = (0 ..< count).map { vPattern[($0 + shift) % vPattern.count] }
        return (MLXArray(kVals, [1, 2, rows, 16]), MLXArray(vVals, [1, 2, rows, 16]))
    }

    private static func assertExactCacheStateAndAttention(
        _ clean: FP8PagedKVCache,
        _ spec: FP8PagedKVCache,
        label: String
    ) throws {
        let stClean = clean.state
        let stSpec = spec.state
        try #require(stClean.count == 2 && stSpec.count == 2)
        eval(stClean[0], stClean[1], stSpec[0], stSpec[1])
        #expect(abs(stClean[0] - stSpec[0]).max().item(Float.self) == 0, "\(label) K state drift")
        #expect(abs(stClean[1] - stSpec[1]).max().item(Float.self) == 0, "\(label) V state drift")
        let q = MLXArray(Array(repeating: Float(0.5), count: 1 * 4 * 1 * 16), [1, 4, 1, 16])
        let (accK, accV) = makeAlternatingKV(rows: 1, shift: 1)
        let outClean = clean.updateAndAttend(queries: q, keys: accK, values: accV, scale: 0.25, mask: .none)
        let outSpec = spec.updateAndAttend(queries: q, keys: accK, values: accV, scale: 0.25, mask: .none)
        eval(outClean, outSpec)
        #expect(abs(outClean - outSpec).max().item(Float.self) < 1e-6, "\(label) attn drift")
    }

    @Test("Full rejection, 1/2 partial acceptance, initial 32 trim(1), and multi-block 30+18 trim(15) match clean canonical state and attention before next flush")
    func trimAcrossFlushMatchesCleanCopy() throws {
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            let (seedK, seedV) = Self.makeAlternatingKV(rows: 30)
            let (draft2K, draft2V) = Self.makeAlternatingKV(rows: 2, shift: 1)
            let (draft18K, draft18V) = Self.makeAlternatingKV(rows: 18, shift: 1)

            let clean0 = FP8PagedKVCache(format: format, blockSize: 16)
            clean0.append(keys: seedK, values: seedV)
            let spec0 = try #require(clean0.copy() as? FP8PagedKVCache)
            spec0.append(keys: draft2K, values: draft2V)
            #expect(spec0.trim(2) == 2 && spec0.offset == 30)
            try Self.assertExactCacheStateAndAttention(clean0, spec0, label: "reject-2/2 \(format)")

            let clean1 = FP8PagedKVCache(format: format, blockSize: 16)
            clean1.append(keys: seedK, values: seedV)
            clean1.append(keys: draft2K[0..., 0..., 0 ..< 1, 0...], values: draft2V[0..., 0..., 0 ..< 1, 0...])
            let spec1 = FP8PagedKVCache(format: format, blockSize: 16)
            spec1.append(keys: seedK, values: seedV)
            spec1.append(keys: draft2K, values: draft2V)
            #expect(spec1.trim(1) == 1 && spec1.offset == 31)
            try Self.assertExactCacheStateAndAttention(clean1, spec1, label: "partial-1/2 \(format)")

            let (init32K, init32V) = Self.makeAlternatingKV(rows: 32)
            let clean31 = FP8PagedKVCache(format: format, blockSize: 16)
            clean31.append(keys: init32K[0..., 0..., 0 ..< 31, 0...], values: init32V[0..., 0..., 0 ..< 31, 0...])
            let spec31 = FP8PagedKVCache(format: format, blockSize: 16)
            spec31.append(keys: init32K, values: init32V)
            #expect(spec31.trim(1) == 1 && spec31.offset == 31)
            try Self.assertExactCacheStateAndAttention(clean31, spec31, label: "init32-trim1 \(format)")

            let clean33 = FP8PagedKVCache(format: format, blockSize: 16)
            clean33.append(keys: seedK, values: seedV)
            clean33.append(keys: draft18K[0..., 0..., 0 ..< 3, 0...], values: draft18V[0..., 0..., 0 ..< 3, 0...])
            let spec33 = FP8PagedKVCache(format: format, blockSize: 16)
            spec33.append(keys: seedK, values: seedV)
            spec33.append(keys: draft18K, values: draft18V)
            #expect(spec33.trim(15) == 15 && spec33.offset == 33)
            try Self.assertExactCacheStateAndAttention(clean33, spec33, label: "multi30+18-trim15 \(format)")
        }
    }

    @Test("State export and import roundtrip preserves non-trivial dense tail on 32+16 rows for both FP8 formats")
    func stateRoundtripPreservesDenseTail() throws {
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            let cache = FP8PagedKVCache(format: format, blockSize: 16)
            let k1 = MLXRandom.normal([1, 2, 32, 16], key: MLXRandom.key(41))
            let v1 = MLXRandom.normal([1, 2, 32, 16], key: MLXRandom.key(42))
            let (k2, v2) = Self.makeAlternatingKV(rows: 16)
            let k2Q = FP8PagedKVMetaKernels.quantizeToFP8Reference(k2, format: format)
            let v2Q = FP8PagedKVMetaKernels.quantizeToFP8Reference(v2, format: format)
            let k2Rec = FP8PagedKVMetaKernels.dequantizeFromFP8(codes: k2Q.codes, scales: k2Q.scales, format: format, dtype: .float32)
            let v2Rec = FP8PagedKVMetaKernels.dequantizeFromFP8(codes: v2Q.codes, scales: v2Q.scales, format: format, dtype: .float32)
            eval(k2Rec, v2Rec)
            #expect(abs(k2Rec - k2).max().item(Float.self) > 1e-3, "K tail must be lossy under FP8 \(format)")
            #expect(abs(v2Rec - v2).max().item(Float.self) > 1e-3, "V tail must be lossy under FP8 \(format)")

            cache.append(keys: k1, values: v1)
            cache.append(keys: k2, values: v2)
            let exported = cache.state
            try #require(exported.count == 2)
            eval(exported)
            #expect(abs(exported[0][0..., 0..., 32 ..< 48, 0...] - k2).max().item(Float.self) == 0, "exported K tail lost \(format)")
            #expect(abs(exported[1][0..., 0..., 32 ..< 48, 0...] - v2).max().item(Float.self) == 0, "exported V tail lost \(format)")

            let imported = FP8PagedKVCache(format: format, blockSize: 16)
            imported.state = exported
            let reExported = imported.state
            try #require(reExported.count == 2)
            eval(reExported)
            #expect(abs(reExported[0][0..., 0..., 32 ..< 48, 0...] - k2).max().item(Float.self) == 0, "imported K tail lost \(format)")
            #expect(abs(reExported[1][0..., 0..., 32 ..< 48, 0...] - v2).max().item(Float.self) == 0, "imported V tail lost \(format)")

            let q = MLXArray.ones([1, 4, 1, 16]) * Float(0.2)
            let (stepK, stepV) = Self.makeAlternatingKV(rows: 1, shift: 1)
            let o1 = cache.updateAndAttend(queries: q, keys: stepK, values: stepV, scale: 0.25, mask: .none)
            let o2 = imported.updateAndAttend(queries: q, keys: stepK, values: stepV, scale: 0.25, mask: .none)
            eval(o1, o2)
            #expect(abs(o1 - o2).max().item(Float.self) < 1e-5, "roundtrip attn drift \(format)")
        }
    }

    @Test("Multi-flush rollback 31+1+16 trim(17) matches clean 31 exactly and out-of-coverage 31+257 rejects trim before mutation")
    func multiFlushRollbackAndOutOfCoverageTrimGuard() throws {
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            let totalRows = 31 + 1 + 16
            var kVals: [Float] = []
            var vVals: [Float] = []
            kVals.reserveCapacity(1 * 2 * totalRows * 16)
            vVals.reserveCapacity(1 * 2 * totalRows * 16)
            for h in 0 ..< 2 {
                for r in 0 ..< totalRows {
                    let rowScale = Float(1.0 + Double(r % 13) * 0.07 + Double(h) * 0.11)
                    for d in 0 ..< 16 {
                        kVals.append(d.isMultiple(of: 2) ? rowScale : rowScale * 0.31)
                        vVals.append(d.isMultiple(of: 3) ? -rowScale * 0.85 : rowScale * 0.27)
                    }
                }
            }
            let allK = MLXArray(kVals, [1, 2, totalRows, 16])
            let allV = MLXArray(vVals, [1, 2, totalRows, 16])
            let seedK = allK[0..., 0..., 0 ..< 31, 0...]
            let seedV = allV[0..., 0..., 0 ..< 31, 0...]

            let clean = FP8PagedKVCache(format: format, blockSize: 16)
            clean.append(keys: seedK, values: seedV)
            let multi = FP8PagedKVCache(format: format, blockSize: 16)
            multi.append(keys: seedK, values: seedV)
            #expect(multi.isTrimmable(after: 17))
            multi.append(keys: allK[0..., 0..., 31 ..< 32, 0...], values: allV[0..., 0..., 31 ..< 32, 0...])
            multi.append(keys: allK[0..., 0..., 32 ..< 48, 0...], values: allV[0..., 0..., 32 ..< 48, 0...])
            #expect(multi.trim(17) == 17 && multi.offset == 31)
            try Self.assertExactCacheStateAndAttention(clean, multi, label: "multi-flush-31+1+16 \(format)")

            let over = FP8PagedKVCache(format: format, blockSize: 16)
            over.append(keys: seedK, values: seedV)
            #expect(!over.isTrimmable(after: 257), "31+257 exceeds bounded rollback \(format)")
            let (bigK, bigV) = Self.makeAlternatingKV(rows: 257, shift: 1)
            over.append(keys: bigK, values: bigV)
            let beforeState = over.state
            try #require(beforeState.count == 2)
            eval(beforeState)
            #expect(over.trim(257) == 0, "out-of-coverage trim must reject without mutating \(format)")
            #expect(over.offset == 288)
            let afterState = over.state
            try #require(afterState.count == 2)
            eval(afterState)
            #expect(abs(beforeState[0] - afterState[0]).max().item(Float.self) == 0, "mutated K on rejected trim \(format)")
            #expect(abs(beforeState[1] - afterState[1]).max().item(Float.self) == 0, "mutated V on rejected trim \(format)")
        }
    }
}

extension FP8PagedKVCacheRollbackAndBoundsTests {
    @Test("isTrimmable(after:) handles negative, Int.max overflow, valid counts, cacheView non-mutation, and bounded flush-segment memory")
    func trimmableOverflowCacheViewIsolationAndBoundedHistory() throws {
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            let cache = FP8PagedKVCache(format: format, blockSize: 16)
            let (seed31K, seed31V) = Self.makeAlternatingKV(rows: 31)
            cache.append(keys: seed31K, values: seed31V)
            #expect(!cache.isTrimmable(after: -1))
            #expect(!cache.isTrimmable(after: Int.max))
            #expect(cache.isTrimmable(after: 1))
            #expect(cache.isTrimmable(after: 17))

            let view31 = try #require(cache.cacheView())
            eval(view31.seqLens)
            #expect(view31.seqLens.asArray(Int32.self) == [31])

            let (next17K, next17V) = Self.makeAlternatingKV(rows: 17, shift: 1)
            let (oneK, oneV) = Self.makeAlternatingKV(rows: 1, shift: 2)
            cache.append(keys: next17K, values: next17V)
            #expect(cache.isTrimmable && cache.isTrimmable(after: 1))
            cache.append(keys: oneK, values: oneV)
            #expect(cache.trim(1) == 1 && cache.offset == 48)

            let clean = FP8PagedKVCache(format: format, blockSize: 16)
            clean.append(keys: seed31K, values: seed31V)
            clean.append(keys: next17K, values: next17V)
            try Self.assertExactCacheStateAndAttention(clean, cache, label: "cacheView-31+17+1-trim1 \(format)")
        }

        let denseCache = FP8PagedKVCache(format: .e4m3fn, blockSize: 16)
        denseCache.append(keys: MLXArray.ones([1, 2, 1, 16]), values: MLXArray.ones([1, 2, 1, 24]))
        #expect(denseCache.denseFallbackActive)
        #expect(!denseCache.isTrimmable(after: -1))
        #expect(!denseCache.isTrimmable(after: Int.max))
        #expect(denseCache.isTrimmable(after: 1))

        let longCache = FP8PagedKVCache(format: .e4m3fn, blockSize: 16)
        let qBig = MLXArray.ones([1, 8, 1, 128], dtype: .float32) * Float(0.25)
        let kChunk = MLXArray(Array(repeating: Float(0.7), count: 1 * 8 * 16 * 128), [1, 8, 16, 128])
        let vChunk = MLXArray(Array(repeating: Float(-0.4), count: 1 * 8 * 16 * 128), [1, 8, 16, 128])
        eval(qBig, kChunk, vChunk)
        for step in 0 ..< 48 {
            let scale = Float(1.0 + Double(step % 5) * 0.05)
            let out = longCache.updateAndAttend(queries: qBig, keys: kChunk * scale, values: vChunk * scale, scale: 0.088, mask: .none)
            eval(out)
        }
        let historyRows = longCache.flushSegments.reduce(0) { $0 + $1.count }
        let historyBytes = longCache.flushHistoryArrays.reduce(0) { $0 + $1.nbytes }
        let maxHistoryBytes = longCache.maxRollbackTokens * 8 * 128 * 4 * 2
        #expect(historyRows == longCache.maxRollbackTokens)
        #expect(historyBytes <= maxHistoryBytes)
        #expect(longCache.innerState().count >= 2 * longCache.flushSegments.count)
        let expectedOffset = longCache.offset - 33
        #expect(longCache.trim(33) == 33 && longCache.offset == expectedOffset)
    }

    @Test("FP8PagedKVCache bounds extreme blockSize values without overflowing flushThreshold")
    func extremeBlockSizeBoundedSafely() {
        let cache = FP8PagedKVCache(format: .e4m3fn, blockSize: Int.max)
        #expect(cache.blockSize == FP8PagedKVCache.maxBlockSize)
        let k = MLXArray.ones([1, 2, 1, 16])
        let v = MLXArray.ones([1, 2, 1, 16])
        cache.append(keys: k, values: v)
        #expect(cache.offset == 1)
    }
}

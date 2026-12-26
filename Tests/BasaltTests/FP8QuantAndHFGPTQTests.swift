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
    @Test("Draft append crossing flush followed by trim restores exact dense tail matching clean branch across both FP8 formats")
    func trimAcrossFlushMatchesCleanCopy() throws {
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            let clean = FP8PagedKVCache(format: format, blockSize: 16)
            var seedVals = [Float](repeating: 0, count: 1 * 2 * 30 * 16)
            for i in 0 ..< seedVals.count { seedVals[i] = i.isMultiple(of: 2) ? 1.0 : 0.3 }
            let seedK = MLXArray(seedVals, [1, 2, 30, 16])
            let seedV = MLXArray(seedVals.map { -$0 * 0.7 }, [1, 2, 30, 16])
            clean.append(keys: seedK, values: seedV)
            let spec = try #require(clean.copy() as? FP8PagedKVCache)

            let draftK = MLXArray(Array(repeating: Float(2.5), count: 1 * 2 * 2 * 16), [1, 2, 2, 16])
            let draftV = MLXArray(Array(repeating: Float(-1.7), count: 1 * 2 * 2 * 16), [1, 2, 2, 16])
            spec.append(keys: draftK, values: draftV)
            #expect(spec.offset == 32)
            #expect(spec.trim(2) == 2)
            #expect(spec.offset == 30)

            let accK = MLXArray(Array(repeating: Float(0.65), count: 1 * 2 * 1 * 16), [1, 2, 1, 16])
            let accV = MLXArray(Array(repeating: Float(0.35), count: 1 * 2 * 1 * 16), [1, 2, 1, 16])
            let q = MLXArray(Array(repeating: Float(0.5), count: 1 * 4 * 1 * 16), [1, 4, 1, 16])
            let outClean = clean.updateAndAttend(queries: q, keys: accK, values: accV, scale: 0.25, mask: .none)
            let outSpec = spec.updateAndAttend(queries: q, keys: accK, values: accV, scale: 0.25, mask: .none)
            let stClean = clean.state
            let stSpec = spec.state
            eval(outClean, outSpec, stClean[0], stClean[1], stSpec[0], stSpec[1])
            #expect(abs(stClean[0] - stSpec[0]).max().item(Float.self) == 0, "K drift format=\(format)")
            #expect(abs(stClean[1] - stSpec[1]).max().item(Float.self) == 0, "V drift format=\(format)")
            #expect(abs(outClean - outSpec).max().item(Float.self) < 1e-6, "attn drift format=\(format)")
        }
    }

    @Test("State export and import roundtrip preserves dense tail on 32+16 rows for both FP8 formats")
    func stateRoundtripPreservesDenseTail() throws {
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            let cache = FP8PagedKVCache(format: format, blockSize: 16)
            let k1 = MLXRandom.normal([1, 2, 32, 16], key: MLXRandom.key(41))
            let v1 = MLXRandom.normal([1, 2, 32, 16], key: MLXRandom.key(42))
            let k2 = MLXArray(Array(repeating: Float(0.3), count: 1 * 2 * 16 * 16), [1, 2, 16, 16])
            let v2 = MLXArray(Array(repeating: Float(-0.3), count: 1 * 2 * 16 * 16), [1, 2, 16, 16])
            cache.append(keys: k1, values: v1)
            cache.append(keys: k2, values: v2)
            let exported = cache.state
            eval(exported)

            let imported = FP8PagedKVCache(format: format, blockSize: 16)
            imported.state = exported
            let reExported = imported.state
            eval(reExported)
            #expect(abs(reExported[0][0..., 0..., 32 ..< 48, 0...] - k2).max().item(Float.self) == 0, "K tail lost format=\(format)")
            #expect(abs(reExported[1][0..., 0..., 32 ..< 48, 0...] - v2).max().item(Float.self) == 0, "V tail lost format=\(format)")
            let q = MLXArray.ones([1, 4, 1, 16]) * Float(0.2)
            let stepK = MLXArray.ones([1, 2, 1, 16]) * Float(0.1)
            let stepV = MLXArray.ones([1, 2, 1, 16]) * Float(0.4)
            let o1 = cache.updateAndAttend(queries: q, keys: stepK, values: stepV, scale: 0.25, mask: .none)
            let o2 = imported.updateAndAttend(queries: q, keys: stepK, values: stepV, scale: 0.25, mask: .none)
            eval(o1, o2)
            #expect(abs(o1 - o2).max().item(Float.self) < 1e-5, "roundtrip attn drift format=\(format)")
        }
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

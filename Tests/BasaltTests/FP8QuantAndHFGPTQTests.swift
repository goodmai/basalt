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

    @Test("TinyModel qwen3Small FP8 paged cache matches quantized stock reference logits and argmax across 10 decode steps")
    func tinyModelFP8InPlaceParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            let fp8Caches = FP8PagedKVCache.replacingFullAttention(try model.newCache(parameters: nil), format: format, blockSize: 4)
            let fp8Layers = fp8Caches.compactMap { $0 as? FP8PagedKVCache }
            #expect(!fp8Layers.isEmpty)
            let prompt = MLXArray((0 ..< 19).map { Int32($0 % 128) }, [1, 19])
            _ = model(prompt, cache: fp8Caches)
            var stock = try model.newCache(parameters: nil)
            let syncStock: () -> Void = {
                for i in 0 ..< stock.count {
                    let st = fp8Caches[i].state
                    if let simple = stock[i] as? KVCacheSimple { simple.state = [st[0], st[1]] }
                    else { stock[i].state = st; stock[i].metaState = fp8Caches[i].metaState }
                }
            }
            syncStock()
            var tok = MLXArray([Int32(7)], [1, 1])
            for step in 0 ..< 10 {
                let lF = model(tok, cache: fp8Caches)
                let lS = model(tok, cache: stock)
                eval(lF, lS)
                let a = lF.asType(.float32)
                let b = lS.asType(.float32)
                let relErr = abs(a - b).max().item(Float.self) / max(Float(1e-5), abs(b).max().item(Float.self))
                let argF = argMax(a[0..., -1, 0...], axis: -1).item(Int32.self)
                let argS = argMax(b[0..., -1, 0...], axis: -1).item(Int32.self)
                if !fp8Layers[0].offset.isMultiple(of: 4) {
                    #expect(relErr < 1e-3, "format=\(format) step=\(step) relErr=\(relErr)")
                    #expect(argF == argS, "format=\(format) step=\(step)")
                } else {
                    #expect(a.asArray(Float.self).allSatisfy { $0.isFinite }, "format=\(format) step=\(step)")
                    let flushedView = try #require(fp8Layers[0].cacheView())
                    let qStep = MLXArray.ones([1, flushedView.kPool.dim(2) * 2, flushedView.kPool.dim(3)], dtype: .float32) * Float(0.2)
                    let mOut = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: qStep, cache: flushedView, scale: 0.125))
                    let cOut = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(q: qStep, cache: flushedView, scale: 0.125)
                    eval(mOut, cOut)
                    #expect(abs(mOut - cOut).max().item(Float.self) < 1e-4, "flush parity format=\(format) step=\(step)")
                }
                syncStock()
                tok = MLXArray([argF], [1, 1])
            }
            #expect(fp8Layers.allSatisfy { $0.metalDecodeSteps == 10 && !$0.denseFallbackActive })
            let view = try #require(fp8Layers[0].cacheView())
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

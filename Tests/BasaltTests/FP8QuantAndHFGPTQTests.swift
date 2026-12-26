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
            for i in 0 ..< stock.count {
                let st = fp8Caches[i].state
                if let simple = stock[i] as? KVCacheSimple {
                    simple.state = [st[0], st[1]]
                } else {
                    stock[i].state = st
                    stock[i].metaState = fp8Caches[i].metaState
                }
            }
            var tok = MLXArray([Int32(7)], [1, 1])
            for step in 0 ..< 10 {
                let lF = model(tok, cache: fp8Caches)
                let lS = model(tok, cache: stock)
                eval(lF, lS)
                let a = lF.asType(.float32)
                let b = lS.asType(.float32)
                let denom = max(Float(1e-5), abs(b).max().item(Float.self))
                let relErr = abs(a - b).max().item(Float.self) / denom
                let singleTokenQuantTol: Float = format == .e5m2 ? 0.05 : 0.02
                #expect(relErr < singleTokenQuantTol, "format=\(format) step=\(step) relErr=\(relErr)")
                let argF = argMax(a[0..., -1, 0...], axis: -1).item(Int32.self)
                let argS = argMax(b[0..., -1, 0...], axis: -1).item(Int32.self)
                #expect(argF == argS, "format=\(format) step=\(step)")
                for i in 0 ..< stock.count {
                    let st = fp8Caches[i].state
                    if let simple = stock[i] as? KVCacheSimple {
                        simple.state = [st[0], st[1]]
                    } else {
                        stock[i].state = st
                        stock[i].metaState = fp8Caches[i].metaState
                    }
                }
                tok = MLXArray([argS], [1, 1])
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

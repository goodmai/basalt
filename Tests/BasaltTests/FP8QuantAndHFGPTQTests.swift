@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

@Suite("FP8 fused Metal quant kernel, in-place pool writes, HF GPTQ native loader, and Decision guard (#228, #1214)", .serialized)
struct FP8QuantAndHFGPTQTests {
    @Test("Fused Metal quantizeToFP8 matches reference byte-for-byte across E4M3FN/E5M2, dtypes, odd headDim, zero/NaN/Inf, and midpoints")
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
                    let fusedBytes = fused.codes.asArray(UInt8.self)
                    let refBytes = ref.codes.asArray(UInt8.self)
                    #expect(fusedBytes == refBytes, "format=\(format) dtype=\(dtype) d=\(headDim)")
                    let scaleDiff = abs(fused.scales - ref.scales).max().item(Float.self)
                    #expect(scaleDiff <= 1e-6, "format=\(format) dtype=\(dtype) d=\(headDim) diff=\(scaleDiff)")
                }
            }
        }
        let tiny = MLXArray([Float(57_344.0), Float(1.125).nextUp, -Float(1.125).nextUp, 0.0], [1, 1, 1, 4])
        let e5m2 = try #require(FP8PagedKVQuantKernel.quantize(tiny, format: .e5m2))
        eval(e5m2.codes, e5m2.scales)
        let bytes = e5m2.codes.asArray(UInt8.self)
        #expect(bytes == tiny.asArray(Float.self).map { FP8CodecCore.encodeE5M2($0, saturate: true) })
    }

    @Test("TinyModel qwen3Small FP8 paged cache decodes in-place with unshare-on-copy safety")
    func tinyModelFP8InPlaceAndCopyIsolation() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
        for format in [FP8KVFormat.e4m3fn, .e5m2] {
            let fp8Caches = FP8PagedKVCache.replacingFullAttention(try model.newCache(parameters: nil), format: format, blockSize: 4)
            let fp8Layers = fp8Caches.compactMap { $0 as? FP8PagedKVCache }
            #expect(!fp8Layers.isEmpty)
            let stock = try model.newCache(parameters: nil)
            let prompt = MLXArray((0 ..< 19).map { Int32($0 % 128) }, [1, 19])
            _ = model(prompt, cache: fp8Caches)
            _ = model(prompt, cache: stock)
            let clone = try #require(fp8Layers[0].copy() as? FP8PagedKVCache)
            let cloneBefore = clone.state
            eval(cloneBefore)
            var tok = MLXArray([Int32(7)], [1, 1])
            for _ in 0 ..< 10 {
                let lF = model(tok, cache: fp8Caches)
                let lS = model(tok, cache: stock)
                eval(lF, lS)
                #expect(lF.shape == lS.shape)
                tok = argMax(lS[0..., -1, 0...], axis: -1).reshaped(1, 1)
            }
            #expect(fp8Layers.allSatisfy { $0.metalDecodeSteps == 10 && !$0.denseFallbackActive })
            let cloneAfter = clone.state
            eval(cloneAfter)
            #expect(cloneBefore[0].shape == cloneAfter[0].shape)
            #expect(abs(cloneBefore[0].asType(.float32) - cloneAfter[0].asType(.float32)).max().item(Float.self) == 0)
        }
    }

    @Test("HFGPTQNativeLoader detects raw GPTQ checkpoints, dequantizes qweight, and rejects missing scales")
    func hfGPTQNativeLoaderDequantizesAndValidates() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "gptq-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let gptqCfg = #"{"model_type":"qwen2","quantization_config":{"quant_method":"gptq","bits":4,"group_size":8,"sym":true,"desc_act":false}}"#
        try Data(gptqCfg.utf8).write(to: dir.appending(component: "config.json"))
        let qweight = MLXArray(Array(repeating: Int32(bitPattern: 0x9999_9999), count: 8), [1, 8])
        let scales = MLXArray([Float16](repeating: Float16(0.5), count: 8), [1, 8])
        let qzeros = MLXArray([Int32](repeating: Int32(bitPattern: 0x7777_7777), count: 1), [1, 1])
        try save(
            arrays: [
                "model.layers.0.mlp.up_proj.qweight": qweight,
                "model.layers.0.mlp.up_proj.scales": scales,
                "model.layers.0.mlp.up_proj.qzeros": qzeros,
                "model.embed_tokens.weight": MLXArray.zeros([8, 8], dtype: .float16),
            ],
            url: dir.appending(component: "model.safetensors")
        )
        #expect(HFGPTQNativeLoader.isGPTQOrAWQCheckpoint(at: dir))

        let cfg = HFPackedInt4Config(method: .gptq, bits: 4, groupSize: 8, symmetric: true, activationOrder: false)
        let deq = try HFGPTQNativeLoader.dequantizeWeights(
            [
                "model.layers.0.mlp.up_proj.qweight": qweight,
                "model.layers.0.mlp.up_proj.scales": scales,
                "model.layers.0.mlp.up_proj.qzeros": qzeros,
                "model.embed_tokens.weight": MLXArray.zeros([8, 8], dtype: .float16),
            ],
            config: cfg,
            dtype: .float16
        )
        let weight = try #require(deq["model.layers.0.mlp.up_proj.weight"])
        eval(weight)
        #expect(weight.shape == [8, 8])
        #expect(deq["model.layers.0.mlp.up_proj.qweight"] == nil)
        #expect(deq["model.layers.0.mlp.up_proj.scales"] == nil)
        #expect(weight.asType(.float32).asArray(Float.self).allSatisfy { abs($0 - 0.5) < 1e-3 })

        #expect(throws: BasaltError.self) {
            _ = try HFGPTQNativeLoader.dequantizeWeights(
                ["model.layers.0.mlp.up_proj.qweight": qweight],
                config: cfg,
                dtype: .float16
            )
        }

        let mlxCfg = #"{"model_type":"qwen2","quantization":{"bits":4,"group_size":64}}"#
        try Data(mlxCfg.utf8).write(to: dir.appending(component: "config.json"))
        #expect(!HFGPTQNativeLoader.isGPTQOrAWQCheckpoint(at: dir))
    }

    @Test("MACaQNativeLoader refuses Nemotron Decision bundles with a basalt decide hint")
    func macaqRefusesNemotronDecisionBundleClearly() async throws {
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
    }
}

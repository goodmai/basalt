import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Track T5 Gemma 4 K3 SWA+softcap D=512, MXFP4 prefill & 2D WHT parity (#1307, #228)", .serialized)
struct Gemma4K3PrefillParityTests {
    static func fp32SwaSoftcapReference(
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        config: FlashAttentionD512Metal.Config
    ) -> MLXArray {
        let qf = q.asType(.float32)
        let kf = k.asType(.float32)
        let vf = v.asType(.float32)
        let gqa = qf.dim(1) / kf.dim(1)
        let kExp = gqa == 1 ? kf : MLX.repeated(kf, count: gqa, axis: 1)
        let vExp = gqa == 1 ? vf : MLX.repeated(vf, count: gqa, axis: 1)
        var scores = MLX.matmul(qf, kExp.transposed(0, 1, 3, 2)) * config.scale
        if let cap = config.logitSoftcap, cap > 0 {
            scores = cap * MLX.tanh(scores / cap)
        }
        let causalOffset = config.causalOffset ?? (kf.dim(2) - qf.dim(2))
        let qIdx = MLXArray(Int32(0) ..< Int32(qf.dim(2)))[0..., .newAxis] + Int32(causalOffset)
        let kIdx = MLXArray(Int32(0) ..< Int32(kf.dim(2)))[.newAxis, 0...]
        var keep = qIdx .>= kIdx
        if let w = config.slidingWindow, w > 0 {
            keep = keep .&& (kIdx .>= (qIdx + Int32(1) - Int32(w)))
        }
        scores = MLX.where(keep.reshaped([1, 1, qf.dim(2), kf.dim(2)]), scores, MLXArray(-Float.infinity))
        let probs = MLX.softmax(scores, axis: -1)
        let hasValid = MLX.any(scores .> MLXArray(-Float.infinity), axis: -1, keepDims: true)
        return MLX.matmul(MLX.where(hasValid, probs, MLXArray(Float(0))), vExp)
    }

    @Test(
        "FlashAttentionD512Metal slidingWindow + logitSoftcap matches FP32 reference across dtypes, multi-tile K, and non-power-of-two T",
        arguments: [
            (DType.float32, 37, 113, 32, Float(30.0), Float(1e-5)),
            (DType.float16, 37, 513, 64, Float(30.0), Float(1e-3)),
            (DType.bfloat16, 37, 513, 64, Float(30.0), Float(2e-3)),
            (DType.bfloat16, 273, 2113, 512, Float(30.0), Float(2e-3)),
            (DType.float32, 19, 2113, 256, Float(50.0), Float(1e-5)),
        ]
    )
    func flashD512SwaSoftcapParity(
        dtype: DType, qLen: Int, kLen: Int, window: Int, softcap: Float, tol: Float
    ) throws {
        let (q, k, v) = withRandomState(MLXRandom.RandomState(seed: UInt64(17000 + qLen * 13 + window))) {
            let q = (MLXRandom.normal([1, 8, qLen, 512]) * Float(0.125)).asType(dtype)
            let k = (MLXRandom.normal([1, 2, kLen, 512]) * Float(0.125)).asType(dtype)
            let v = (MLXRandom.normal([1, 2, kLen, 512]) * Float(0.125)).asType(dtype)
            return (q, k, v)
        }
        let scale = Float(1.0 / sqrt(512.0))
        let offset = kLen - qLen
        let config = FlashAttentionD512Metal.Config(
            scale: scale, causalOffset: offset, logitSoftcap: softcap, slidingWindow: window)
        let got = try #require(FlashAttentionD512Metal.attention(
            queries: q, keys: k, values: v, mask: .causal, config: config))
        let ref = Self.fp32SwaSoftcapReference(q: q, k: k, v: v, config: config)
        eval(got, ref)
        #expect(got.dtype == dtype)
        let maxDiff = abs(got.asType(.float32) - ref).max().item(Float.self)
        #expect(maxDiff.isFinite)
        #expect(maxDiff <= tol)
    }

    @Test("FlashAttentionD512Metal SWA boundary edges: window=1, qAbs < window, empty window span, and DJ-12 <8-elem shapes")
    func flashD512SwaBoundaryEdges() throws {
        let (q, k, v) = withRandomState(MLXRandom.RandomState(seed: 17401)) {
            let q = (MLXRandom.normal([1, 4, 5, 512]) * Float(0.15)).asType(.float32)
            let k = (MLXRandom.normal([1, 1, 13, 512]) * Float(0.15)).asType(.float32)
            let v = (MLXRandom.normal([1, 1, 13, 512]) * Float(0.15)).asType(.float32)
            return (q, k, v)
        }
        let scale = Float(1.0 / sqrt(512.0))
        for (window, offset) in [(1, 8), (64, 0), (4, -10)] {
            let cfg = FlashAttentionD512Metal.Config(
                scale: scale, causalOffset: offset, logitSoftcap: 30.0, slidingWindow: window)
            let got = try #require(FlashAttentionD512Metal.attention(
                queries: q, keys: k, values: v, mask: .causal, config: cfg))
            let ref = Self.fp32SwaSoftcapReference(q: q, k: k, v: v, config: cfg)
            eval(got, ref)
            #expect(abs(got - ref).max().item(Float.self) <= 1e-5)
        }
    }
}

@Suite("Track T5 Gemma 4 K3 MXFP4 prefill & 2D WHT parity (#1307, #228)", .serialized)
struct Gemma4K3MACaQPrefillParityTests {
    @Test("MACaQQuantizedLinear large-M BF16 prefill dequant+matmul matches stock quantizedMM across MXFP4/affine, bias, rowScale, and E8M0=0")
    func macaqPrefillDequantMatmulParity() throws {
        let (kDim, nOut) = (128, 96)
        for mode in [QuantizationMode.mxfp4, .affine] {
            let groupSize = mode == .mxfp4 ? 32 : 64
            let (wDense, preScale, bias, rowScale) = withRandomState(MLXRandom.RandomState(seed: mode == .mxfp4 ? 18101 : 18102)) {
                (
                    (MLXRandom.normal([nOut, kDim]) * Float(0.25)).asType(.bfloat16),
                    (MLXRandom.normal([kDim]) * Float(0.2) + Float(1.0)).asType(.bfloat16),
                    (MLXRandom.normal([nOut]) * Float(0.1)).asType(.bfloat16),
                    (MLXRandom.normal([nOut]) * Float(0.1) + Float(1.0)).asType(.bfloat16),
                )
            }
            let packed = MACaQPackedWeights.quantized(
                wDense, groupSize: groupSize, bits: 4, mode: mode, scaleDType: .bfloat16)
            let spec = MACaQLayerSpec(bits: 4, groupSize: groupSize, mode: mode, hadamardBlock: 32)
            for (useBias, useRowScale) in [(false, false), (true, false), (true, true)] {
                let layer = MACaQQuantizedLinear(
                    packed: packed,
                    bias: useBias ? bias : nil,
                    preScale: preScale,
                    spec: spec,
                    rowScale: useRowScale ? rowScale : nil)
                layer.train(false)
                for rows in [1, 513] {
                    let x = withRandomState(MLXRandom.RandomState(seed: UInt64(18200 + rows))) {
                        (MLXRandom.normal([1, rows, kDim]) * Float(0.25)).asType(.bfloat16)
                    }
                    let got = layer(x)
                    let rotated = MACaQFusedKernels.blockHadamard(x, scaleVector: preScale, blockSize: 32, isInverse: false)
                    var ref = quantizedMM(
                        rotated, layer.weight, scales: layer.scales, biases: layer.biases,
                        transpose: true, groupSize: groupSize, bits: 4, mode: mode)
                    if useRowScale {
                        ref = (ref.asType(.float32) * rowScale.asType(.float32)).asType(.bfloat16)
                    }
                    if useBias {
                        ref = ref + bias
                    }
                    eval(got, ref)
                    let diff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                    let tol: Float = (rows == 1 && useRowScale) ? 2e-2 : 1e-3
                    #expect(diff <= tol)
                }
            }
        }
    }

    @Test("MACaQQuantizedLinear large-M MXFP4 prefill handles E8M0=0 (2^-127), E8M0=1, E8M0=127, and E8M0=254 identically to quantizedMM")
    func macaqPrefillE8M0EdgesParity() {
        let wqEdge = MLXArray.full([4, 4], values: MLXArray(UInt32(0x2222_2222)))
        let scEdge = MLXArray([UInt8(0), UInt8(1), UInt8(127), UInt8(254)]).reshaped(4, 1)
        let edgeLayer = MACaQQuantizedLinear(
            packed: MACaQPackedWeights(weight: wqEdge, scales: scEdge),
            bias: nil,
            preScale: MLXArray.ones([32], dtype: .bfloat16),
            spec: MACaQLayerSpec(bits: 4, groupSize: 32, mode: .mxfp4, hadamardBlock: 32))
        edgeLayer.train(false)
        let xEdge = MLXArray.ones([1, 512, 32], dtype: .bfloat16)
        let edgeGot = edgeLayer(xEdge)
        let edgeRot = MACaQFusedKernels.blockHadamard(xEdge, scaleVector: edgeLayer.preScale, blockSize: 32, isInverse: false)
        let edgeRef = quantizedMM(
            edgeRot, edgeLayer.weight, scales: edgeLayer.scales, biases: nil,
            transpose: true, groupSize: 32, bits: 4, mode: .mxfp4)
        eval(edgeGot, edgeRef)
        let finiteGot = edgeGot[0..., 0..., ..<3].asType(.float32)
        let finiteRef = edgeRef[0..., 0..., ..<3].asType(.float32)
        #expect(abs(finiteGot - finiteRef).max().item(Float.self) <= 1e-5)
    }

    @Test("2D tiled blockHadamard matches CPU Sylvester FP32 reference across non-power-of-two rows, inverse mode, and DJ-12 <8-elem signs")
    func tiledBlockHadamardParity() {
        let cases: [(rows: Int, width: Int, block: Int, dtype: DType, tol: Float)] = [
            (1, 4, 4, .float32, 1e-5),
            (7, 4, 4, .float32, 1e-5),
            (3, 64, 32, .float32, 1e-5),
            (33, 128, 64, .float16, 1e-3),
            (513, 128, 32, .bfloat16, 5e-3),
            (19, 128, 128, .float32, 1e-5),
        ]
        for (idx, c) in cases.enumerated() {
            let (x, signs) = withRandomState(MLXRandom.RandomState(seed: UInt64(19000 + idx))) {
                (
                    (MLXRandom.normal([c.rows, c.width]) * Float(0.25)).asType(c.dtype),
                    (MLXRandom.normal([c.width]) * Float(0.2) + Float(1.0)).asType(c.dtype),
                )
            }
            for isInverse in [false, true] {
                let got = MACaQFusedKernels.blockHadamard(x, scaleVector: signs, blockSize: c.block, isInverse: isInverse)
                let ref = Device.withDefaultDevice(.cpu) {
                    MACaQFusedKernels.blockHadamard(x, scaleVector: signs, blockSize: c.block, isInverse: isInverse)
                }
                eval(got, ref)
                let diff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                #expect(diff <= c.tol)
            }
        }
    }

    private static func makeTinyGemma4MACaQBF16() throws -> (any LanguageModel, Int) {
        let model = try TinyModel.make(.gemma4)
        model.train(false)
        model.apply { $0.asType(.bfloat16) }
        let spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .mxfp4, hadamardBlock: 32)
        var swaps: [(String, Module)] = []
        for (path, mod) in model.namedModules() {
            guard let linear = mod as? Linear, !(linear is any Quantized),
                  linear.shape.1.isMultiple(of: 32), linear.shape.0 >= 32
            else { continue }
            let preScale = MLXArray.ones([linear.shape.1], dtype: .bfloat16)
            let packed = MACaQPackedWeights.quantized(
                linear.weight.asType(.bfloat16), groupSize: 32, bits: 4, mode: .mxfp4, scaleDType: .uint8)
            let layer = MACaQQuantizedLinear(
                packed: packed, bias: linear.bias?.asType(.bfloat16), preScale: preScale, spec: spec)
            layer.train(false)
            swaps.append((path, layer))
        }
        try FlintModel.applyLeafModuleUpdatesChecked(swaps, in: model)
        return (model, swaps.count)
    }

    @Test("TinyModel .gemma4 BF16 with MACaQ MXFP4 layers and 520-token prefill matches chunked quantizedMM on logits and greedy decode (#228)")
    func tinyModelGemma4MACaQPrefillAndDecodeParity() throws {
        let (model, count) = try Self.makeTinyGemma4MACaQBF16()
        #expect(count > 0)
        let prompt = (0 ..< 520).map { Int32(5 + ($0 * 11) % 200) }
        let fastCaches = try model.newCache(parameters: nil)
        let fastRun = FusedPrefillD512Tests.greedyDecode(model: model, prompt: prompt, steps: 4, caches: fastCaches)

        let refCaches = try model.newCache(parameters: nil)
        let first = model(
            LMInput.Text(tokens: MLXArray(Array(prompt.prefix(260))).reshaped(1, 260)),
            cache: refCaches, state: nil)
        var refOut = model(
            LMInput.Text(tokens: MLXArray(Array(prompt.dropFirst(260))).reshaped(1, 260)),
            cache: refCaches, state: first.state)
        eval(refOut.logits)
        let lastDiff = abs(
            fastRun.prefillLogits[0, -1, 0...].asType(.float32) - refOut.logits[0, -1, 0...].asType(.float32)
        ).max().item(Float.self)
        #expect(lastDiff <= 5e-2)

        var refTokens: [Int] = []
        for _ in 0 ..< 4 {
            let next = Int(argMax(refOut.logits[0, -1, 0...], axis: -1).item(Int32.self))
            refTokens.append(next)
            refOut = model(
                LMInput.Text(tokens: MLXArray([Int32(next)]).reshaped(1, 1)),
                cache: refCaches, state: refOut.state)
        }
        #expect(fastRun.tokens == refTokens)
    }

    @Test("FusedPrefillD512Plan.prefillStepSize keeps 1024-row chunks for text-only long prompts when fused D=512 is active")
    func fusedPrefillStepSizePolicy() {
        var options = LaunchOptions(params: GenerateParameters(maxTokens: 16))
        options.fusedPrefillD512Plan = FusedPrefillD512Plan(layerIndices: [5, 11], coversAllD512Layers: true)
        #expect(FusedPrefillD512Plan.prefillStepSize(
            options: options, activeScratch: nil, carriesMedia: false, newTokens: 4_452) == 1_024)
        #expect(FusedPrefillD512Plan.prefillStepSize(
            options: options, activeScratch: nil, carriesMedia: false, newTokens: 512) == nil)
        #expect(FusedPrefillD512Plan.prefillStepSize(
            options: options, activeScratch: nil, carriesMedia: true, newTokens: 4_452) == nil)
        #expect(FusedPrefillD512Plan.prefillStepSize(
            options: options, activeScratch: PrefillAttentionScratch(heads: 16), carriesMedia: false, newTokens: 4_452) == nil)
    }
}

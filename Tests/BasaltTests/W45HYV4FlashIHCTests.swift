import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltInference

private final class IHCKeyTreeHarness: Module {
    @ModuleInfo(key: "hc_attn_layer") var hcAttnLayer: HYV4FlashIHCLayer
    @ModuleInfo(key: "hc_mlp_layer") var hcMlpLayer: HYV4FlashIHCLayer
    @ModuleInfo(key: "hc_head") var hcHead: HYV4FlashIHCHead

    init(hiddenSize: Int, hcMult: Int = 4, hcMagnitude: Float = 2.0, hcEps: Float = 1e-6) {
        self._hcAttnLayer.wrappedValue = HYV4FlashIHCLayer(
            hiddenSize: hiddenSize,
            hcMult: hcMult,
            hcMagnitude: hcMagnitude,
            hcEps: hcEps
        )
        self._hcMlpLayer.wrappedValue = HYV4FlashIHCLayer(
            hiddenSize: hiddenSize,
            hcMult: hcMult,
            hcMagnitude: hcMagnitude,
            hcEps: hcEps
        )
        self._hcHead.wrappedValue = HYV4FlashIHCHead(
            hiddenSize: hiddenSize,
            hcMult: hcMult,
            hcMagnitude: hcMagnitude,
            hcEps: hcEps
        )
        super.init()
        train(false)
    }
}

private struct IHCStreamShape {
    let batch: Int
    let seqLen: Int
    let hcMult: Int
    let hiddenSize: Int

    var tokens: Int { batch * seqLen }
    var flatDim: Int { hcMult * hiddenSize }
}

private struct IHCPreCPUParams {
    let fn: [Float]
    let base: [Float]
    let scale: [Float]
    let hcMagnitude: Float
    let hcEps: Float
    let rmsNormEps: Float
}

private struct IHCHeadCPUParams {
    let fn: [Float]
    let base: [Float]
    let scale: Float
    let hcEps: Float
    let rmsNormEps: Float
}

private enum HYV4FlashIHCCPUReference {
    static func sigmoidCPU(_ x: Double) -> Double {
        if x >= 0 {
            let e = Foundation.exp(-x)
            return 1.0 / (1.0 + e)
        }
        let e = Foundation.exp(x)
        return e / (1.0 + e)
    }

    static func invRms(_ row: [Float], start: Int, count: Int, eps: Float) -> Double {
        var sqSum = 0.0
        for k in 0 ..< count {
            let v = Double(row[start + k])
            sqSum += v * v
        }
        return 1.0 / (sqSum / Double(count) + Double(eps)).squareRoot()
    }

    static func dot(_ a: [Float], aStart: Int, _ b: [Float], bStart: Int, count: Int) -> Double {
        var acc = 0.0
        for k in 0 ..< count {
            acc += Double(a[aStart + k]) * Double(b[bStart + k])
        }
        return acc
    }

    static func preGates(
        streams: [Float],
        shape: IHCStreamShape,
        params: IHCPreCPUParams
    ) -> (hPre: [Float], hPost: [Float]) {
        var hPre = [Float](repeating: 0, count: shape.tokens * shape.hcMult)
        var hPost = [Float](repeating: 0, count: shape.tokens * shape.hcMult)
        for t in 0 ..< shape.tokens {
            let rowStart = t * shape.flatDim
            let inv = invRms(streams, start: rowStart, count: shape.flatDim, eps: params.rmsNormEps)
            for lane in 0 ..< shape.hcMult {
                let preDot = dot(streams, aStart: rowStart, params.fn, bStart: lane * shape.flatDim, count: shape.flatDim)
                let postDot = dot(
                    streams,
                    aStart: rowStart,
                    params.fn,
                    bStart: (shape.hcMult + lane) * shape.flatDim,
                    count: shape.flatDim
                )
                let preVal = sigmoidCPU(preDot * inv * Double(params.scale[0]) + Double(params.base[lane])) + Double(params.hcEps)
                let postVal = Double(params.hcMagnitude)
                    * sigmoidCPU(postDot * inv * Double(params.scale[1]) + Double(params.base[shape.hcMult + lane]))
                    + Double(params.hcEps)
                hPre[t * shape.hcMult + lane] = Float(preVal)
                hPost[t * shape.hcMult + lane] = Float(postVal)
            }
        }
        return (hPre, hPost)
    }

    static func read(streams: [Float], hPre: [Float], shape: IHCStreamShape) -> [Float] {
        var out = [Float](repeating: 0, count: shape.tokens * shape.hiddenSize)
        for t in 0 ..< shape.tokens {
            for d in 0 ..< shape.hiddenSize {
                var acc = 0.0
                for lane in 0 ..< shape.hcMult {
                    acc += Double(hPre[t * shape.hcMult + lane])
                        * Double(streams[(t * shape.hcMult + lane) * shape.hiddenSize + d])
                }
                out[t * shape.hiddenSize + d] = Float(acc)
            }
        }
        return out
    }

    static func merge(
        streams: [Float],
        sublayerOutput: [Float],
        hPost: [Float],
        shape: IHCStreamShape
    ) -> [Float] {
        var out = [Float](repeating: 0, count: shape.tokens * shape.flatDim)
        for t in 0 ..< shape.tokens {
            for lane in 0 ..< shape.hcMult {
                let w = Double(hPost[t * shape.hcMult + lane])
                let dst = (t * shape.hcMult + lane) * shape.hiddenSize
                for d in 0 ..< shape.hiddenSize {
                    out[dst + d] = Float(Double(streams[dst + d]) + w * Double(sublayerOutput[t * shape.hiddenSize + d]))
                }
            }
        }
        return out
    }

    static func headCollapse(
        streams: [Float],
        shape: IHCStreamShape,
        params: IHCHeadCPUParams
    ) -> [Float] {
        var weights = [Float](repeating: 0, count: shape.tokens * shape.hcMult)
        for t in 0 ..< shape.tokens {
            let rowStart = t * shape.flatDim
            let inv = invRms(streams, start: rowStart, count: shape.flatDim, eps: params.rmsNormEps)
            for lane in 0 ..< shape.hcMult {
                let d = dot(streams, aStart: rowStart, params.fn, bStart: lane * shape.flatDim, count: shape.flatDim)
                weights[t * shape.hcMult + lane] = Float(
                    sigmoidCPU(d * inv * Double(params.scale) + Double(params.base[lane])) + Double(params.hcEps)
                )
            }
        }
        return read(streams: streams, hPre: weights, shape: shape)
    }
}

@Suite("W45HYV4FlashIHCTests", .serialized)
struct W45HYV4FlashIHCTests {
    @Test("Checkpoint parameter key tree matches live Hy4.1-flash layout with strict verify and zero ParameterInfo aliasing (DJ-17)")
    func checkpointKeyTreeStrictVerifyAndNoAliasing() throws {
        let hiddenSize = 16
        let hcMult = 4
        let harness = IHCKeyTreeHarness(hiddenSize: hiddenSize, hcMult: hcMult)
        eval(harness)

        let flatParams = harness.parameters().flattened()
        let expectedKeys: Set<String> = [
            "hc_attn_layer.hc_pre.hc_base", "hc_attn_layer.hc_pre.hc_fn", "hc_attn_layer.hc_pre.hc_scale",
            "hc_mlp_layer.hc_pre.hc_base", "hc_mlp_layer.hc_pre.hc_fn", "hc_mlp_layer.hc_pre.hc_scale",
            "hc_head.hc_head_base", "hc_head.hc_head_fn", "hc_head.hc_head_scale",
        ]
        #expect(flatParams.count == expectedKeys.count)
        #expect(Set(flatParams.map(\.0)) == expectedKeys)

        let shapes = Dictionary(flatParams.map { ($0.0, $0.1.shape) }, uniquingKeysWith: { _, latest in latest })
        #expect(shapes["hc_attn_layer.hc_pre.hc_base"] == [2 * hcMult])
        #expect(shapes["hc_attn_layer.hc_pre.hc_fn"] == [2 * hcMult, hcMult * hiddenSize])
        #expect(shapes["hc_attn_layer.hc_pre.hc_scale"] == [2])
        #expect(shapes["hc_mlp_layer.hc_pre.hc_base"] == [2 * hcMult])
        #expect(shapes["hc_mlp_layer.hc_pre.hc_fn"] == [2 * hcMult, hcMult * hiddenSize])
        #expect(shapes["hc_mlp_layer.hc_pre.hc_scale"] == [2])
        #expect(shapes["hc_head.hc_head_base"] == [hcMult])
        #expect(shapes["hc_head.hc_head_fn"] == [hcMult, hcMult * hiddenSize])
        #expect(shapes["hc_head.hc_head_scale"] == [1])

        let handles = flatParams.map { UInt(bitPattern: $0.1.ctx.ctx) }
        #expect(Set(handles).count == expectedKeys.count)

        let liveWeights: [String: MLXArray] = [
            "hc_attn_layer.hc_pre.hc_base": MLXArray([Float](repeating: -0.5, count: 2 * hcMult)),
            "hc_attn_layer.hc_pre.hc_fn": MLXArray.zeros([2 * hcMult, hcMult * hiddenSize], dtype: .float32),
            "hc_attn_layer.hc_pre.hc_scale": MLXArray([Float(1.5), Float(0.02)]),
            "hc_mlp_layer.hc_pre.hc_base": MLXArray([Float](repeating: -0.9, count: 2 * hcMult)),
            "hc_mlp_layer.hc_pre.hc_fn": MLXArray.zeros([2 * hcMult, hcMult * hiddenSize], dtype: .float32),
            "hc_mlp_layer.hc_pre.hc_scale": MLXArray([Float(0.04), Float(0.03)]),
            "hc_head.hc_head_base": MLXArray([Float](repeating: -1.1, count: hcMult)),
            "hc_head.hc_head_fn": MLXArray.zeros([hcMult, hcMult * hiddenSize], dtype: .float32),
            "hc_head.hc_head_scale": MLXArray([Float(0.15)]),
        ]
        try harness.update(parameters: ModuleParameters.unflattened(liveWeights), verify: [.all])
        eval(harness)

        let mlpScaleBefore = harness.hcMlpLayer.hcPre.hcScale.asArray(Float.self)
        let attnFnBefore = harness.hcAttnLayer.hcPre.hcFn.asArray(Float.self)
        harness.hcAttnLayer.hcPre.update(
            parameters: ModuleParameters.unflattened(["hc_scale": MLXArray([Float(9.0), Float(-4.0)])])
        )
        eval(harness)
        #expect(harness.hcMlpLayer.hcPre.hcScale.asArray(Float.self) == mlpScaleBefore)
        #expect(harness.hcAttnLayer.hcPre.hcFn.asArray(Float.self) == attnFnBefore)
    }

    @Test("Identity-limit parity when hc_scale == 0 yields exact constant linear combination without NaN or Inf")
    func identityLimitZeroScaleParity() {
        let (hiddenSize, hcMult, eps): (Int, Int, Float) = (8, 4, 1e-6)
        let layer = HYV4FlashIHCLayer(hiddenSize: hiddenSize, hcMult: hcMult, hcMagnitude: 2.0, hcEps: eps)
        let head = HYV4FlashIHCHead(hiddenSize: hiddenSize, hcMult: hcMult, hcMagnitude: 2.0, hcEps: eps)
        let (x, subOut, largeFn, streams) = withRandomState(MLXRandom.RandomState(seed: 4501)) {
            (
                MLXRandom.normal([2, 3, hiddenSize], dtype: .float32),
                MLXRandom.normal([2, 3, hiddenSize], dtype: .float32),
                MLXRandom.normal([2 * hcMult, hcMult * hiddenSize], dtype: .float32) * Float(25.0),
                MLXRandom.normal([2, 3, hcMult, hiddenSize], dtype: .float32),
            )
        }
        let expanded = HYV4FlashIHCLayer.expandStreams(x, hcMult: hcMult)
        let expectedIdentity = x * Float(1.0 + Float(hcMult) * eps)
        #expect(expanded.shape == [2, 3, hcMult, hiddenSize])
        #expect(MLX.abs(layer.read(expanded) - expectedIdentity).max().item(Float.self) < 1e-5)
        #expect(MLX.abs(head(expanded) - expectedIdentity).max().item(Float.self) < 1e-5)

        let expectedResidual = expanded + subOut.expandedDimensions(axis: -2) * Float(1.0 + eps)
        #expect(MLX.abs(layer.merge(expanded, sublayerOutput: subOut) - expectedResidual).max().item(Float.self) < 1e-5)
        let applied = layer.apply(expanded) { $0 * Float(0.5) }
        let manual = layer.merge(expanded, sublayerOutput: layer.read(expanded) * Float(0.5))
        #expect(MLX.abs(applied - manual).max().item(Float.self) < 1e-6)

        let customBase: [Float] = [-1.5, -0.5, 0.25, 1.25, -2.0, -0.25, 0.5, 1.75]
        layer.hcPre.update(parameters: ModuleParameters.unflattened([
            "hc_base": MLXArray(customBase),
            "hc_fn": largeFn,
            "hc_scale": MLXArray.zeros([2], dtype: .float32),
        ]))
        let (hPre, hPost) = layer.hcPre.computeGates(streams)
        let expPre = MLXArray(customBase[0 ..< hcMult].map { Float(HYV4FlashIHCCPUReference.sigmoidCPU(Double($0))) + eps }).reshaped(1, 1, hcMult)
        let expPost = MLXArray(customBase[hcMult ..< (2 * hcMult)].map { Float(2.0 * HYV4FlashIHCCPUReference.sigmoidCPU(Double($0))) + eps }).reshaped(1, 1, hcMult)
        #expect(MLX.abs(hPre - expPre).max().item(Float.self) < 1e-6)
        #expect(MLX.abs(hPost - expPost).max().item(Float.self) < 1e-6)

        let zeros = MLXArray.zeros([1, 2, hcMult, hiddenSize], dtype: .float32)
        #expect(layer.read(zeros).asArray(Float.self).allSatisfy { $0 == 0.0 })
        #expect(head(zeros).asArray(Float.self).allSatisfy { $0 == 0.0 })
    }
}

extension W45HYV4FlashIHCTests {
    @Test("Dynamic forward matches plain-Swift CPU reference on live Hy4.1-flash base and scale values (#228)")
    func dynamicForwardMatchesCPUReference() {
        let shape = IHCStreamShape(batch: 2, seqLen: 3, hcMult: 4, hiddenSize: 8)
        let (hcMagnitude, hcEps, rmsNormEps): (Float, Float, Float) = (2.0, 1e-6, 1e-5)
        let layer = HYV4FlashIHCLayer(hiddenSize: shape.hiddenSize, hcMult: shape.hcMult, hcMagnitude: hcMagnitude, hcEps: hcEps, rmsNormEps: rmsNormEps)
        let head = HYV4FlashIHCHead(hiddenSize: shape.hiddenSize, hcMult: shape.hcMult, hcMagnitude: hcMagnitude, hcEps: hcEps, rmsNormEps: rmsNormEps)

        let liveBase: [Float] = [-0.830934, -0.891997, -0.957821, -0.695421, -2.686269, -2.264427, -2.608903, -1.897749]
        let liveScale: [Float] = [1.520435, 0.01499]
        let liveHeadBase: [Float] = [-1.304603, -1.098158, -0.88209, -1.097829]
        let liveHeadScale: [Float] = [0.158429]
        let (streams, subOut, preFn, headFn) = withRandomState(MLXRandom.RandomState(seed: 4510)) {
            (
                MLXRandom.normal([shape.batch, shape.seqLen, shape.hcMult, shape.hiddenSize], dtype: .float32),
                MLXRandom.normal([shape.batch, shape.seqLen, shape.hiddenSize], dtype: .float32),
                MLXRandom.normal([2 * shape.hcMult, shape.flatDim], dtype: .float32) * Float(0.35),
                MLXRandom.normal([shape.hcMult, shape.flatDim], dtype: .float32) * Float(0.35),
            )
        }
        layer.hcPre.update(parameters: ModuleParameters.unflattened([
            "hc_base": MLXArray(liveBase), "hc_fn": preFn, "hc_scale": MLXArray(liveScale),
        ]))
        head.update(parameters: ModuleParameters.unflattened([
            "hc_head_base": MLXArray(liveHeadBase), "hc_head_fn": headFn, "hc_head_scale": MLXArray(liveHeadScale),
        ]))

        let (hPre, hPost) = layer.hcPre.computeGates(streams)
        let readOut = layer.read(streams)
        let mergedOut = layer.merge(streams, sublayerOutput: subOut)
        let appliedOut = layer.apply(streams) { _ in subOut }
        let headOut = head(mergedOut)

        let streamsCPU = streams.asArray(Float.self)
        let preParams = IHCPreCPUParams(
            fn: preFn.asArray(Float.self), base: liveBase, scale: liveScale,
            hcMagnitude: hcMagnitude, hcEps: hcEps, rmsNormEps: rmsNormEps
        )
        let cpuGates = HYV4FlashIHCCPUReference.preGates(streams: streamsCPU, shape: shape, params: preParams)
        let cpuRead = HYV4FlashIHCCPUReference.read(streams: streamsCPU, hPre: cpuGates.hPre, shape: shape)
        let cpuMerged = HYV4FlashIHCCPUReference.merge(
            streams: streamsCPU, sublayerOutput: subOut.asArray(Float.self), hPost: cpuGates.hPost, shape: shape
        )
        let headParams = IHCHeadCPUParams(
            fn: headFn.asArray(Float.self), base: liveHeadBase, scale: liveHeadScale[0],
            hcEps: hcEps, rmsNormEps: rmsNormEps
        )
        let cpuHead = HYV4FlashIHCCPUReference.headCollapse(streams: cpuMerged, shape: shape, params: headParams)

        #expect(MLX.abs(hPre - MLXArray(cpuGates.hPre).reshaped(shape.batch, shape.seqLen, shape.hcMult)).max().item(Float.self) < 1e-5)
        #expect(MLX.abs(hPost - MLXArray(cpuGates.hPost).reshaped(shape.batch, shape.seqLen, shape.hcMult)).max().item(Float.self) < 1e-5)
        #expect(MLX.abs(readOut - MLXArray(cpuRead).reshaped(shape.batch, shape.seqLen, shape.hiddenSize)).max().item(Float.self) < 1e-5)
        #expect(MLX.abs(mergedOut - MLXArray(cpuMerged).reshaped(shape.batch, shape.seqLen, shape.hcMult, shape.hiddenSize)).max().item(Float.self) < 1e-5)
        #expect(MLX.abs(appliedOut - mergedOut).max().item(Float.self) < 1e-6)
        #expect(MLX.abs(headOut - MLXArray(cpuHead).reshaped(shape.batch, shape.seqLen, shape.hiddenSize)).max().item(Float.self) < 1e-5)
    }

    @Test("Dynamic gates stay strictly bounded by hc_magnitude=2.0 under extreme 1e4 inputs across dtypes",
          arguments: [DType.float32, .bfloat16, .float16])
    func extremeInputsRespectMagnitudeBound(dtype: DType) {
        let (hiddenSize, hcMult, eps, magnitude): (Int, Int, Float, Float) = (8, 4, 1e-6, 2.0)
        let layer = HYV4FlashIHCLayer(hiddenSize: hiddenSize, hcMult: hcMult, hcMagnitude: magnitude, hcEps: eps)
        let head = HYV4FlashIHCHead(hiddenSize: hiddenSize, hcMult: hcMult, hcMagnitude: magnitude, hcEps: eps)
        let (rawStreams, rawSubOut, fnWeights, headFnWeights) = withRandomState(MLXRandom.RandomState(seed: 4520)) {
            (
                MLXRandom.normal([2, 3, hcMult, hiddenSize], dtype: .float32) * Float(1e4),
                MLXRandom.normal([2, 3, hiddenSize], dtype: .float32) * Float(1e2),
                MLXRandom.normal([2 * hcMult, hcMult * hiddenSize], dtype: .float32) * Float(50.0),
                MLXRandom.normal([hcMult, hcMult * hiddenSize], dtype: .float32) * Float(50.0),
            )
        }
        let streams = clip(rawStreams, min: Float(-1e4), max: Float(1e4)).asType(dtype)
        let subOut = rawSubOut.asType(dtype)
        layer.hcPre.update(parameters: ModuleParameters.unflattened([
            "hc_base": MLXArray([Float(40), -40, 40, -40, 40, -40, 40, -40]),
            "hc_fn": fnWeights,
            "hc_scale": MLXArray([Float(100.0), Float(100.0)]),
        ]))
        head.update(parameters: ModuleParameters.unflattened([
            "hc_head_base": MLXArray([Float(40), -40, 40, -40]),
            "hc_head_fn": headFnWeights,
            "hc_head_scale": MLXArray([Float(100.0)]),
        ]))

        let (hPre, hPost) = layer.hcPre.computeGates(streams)
        #expect(hPre.dtype == .float32 && hPost.dtype == .float32)
        #expect(hPre.asArray(Float.self).allSatisfy { $0.isFinite && $0 >= eps - 1e-7 && $0 <= 1.0 + eps + 1e-6 })
        #expect(hPost.asArray(Float.self).allSatisfy { $0.isFinite && $0 >= eps - 1e-7 && $0 <= magnitude + eps + 1e-6 })
        #expect(head.computeWeights(streams).asArray(Float.self).allSatisfy { $0.isFinite && $0 >= eps - 1e-7 && $0 <= 1.0 + eps + 1e-6 })

        let customLayer = HYV4FlashIHCLayer(hiddenSize: hiddenSize, hcMult: hcMult, hcMagnitude: 3.5, hcEps: eps)
        customLayer.hcPre.update(parameters: ModuleParameters.unflattened([
            "hc_base": MLXArray([Float](repeating: 40, count: 2 * hcMult)),
            "hc_fn": fnWeights,
            "hc_scale": MLXArray.zeros([2], dtype: .float32),
        ]))
        let (_, customPost) = customLayer.hcPre.computeGates(streams)
        #expect(customPost.asArray(Float.self).allSatisfy { $0 > 3.49 && $0 <= 3.5 + eps + 1e-6 })

        let readOut = layer.read(streams)
        let mergedOut = layer.merge(streams, sublayerOutput: subOut)
        let headOut = head(streams)
        #expect(readOut.dtype == dtype && mergedOut.dtype == dtype && headOut.dtype == dtype)
        #expect(readOut.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(mergedOut.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(headOut.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
    }
}

extension W45HYV4FlashIHCTests {
    @Test("hc_base, hc_fn, hc_scale, and hc_head_fn support live checkpoint and alternate 1D/2D/transposed layouts")
    func parameterLayoutFlexibility() {
        let (hiddenSize, hcMult) = (8, 4)
        let (streams, fnLive, headFnLive) = withRandomState(MLXRandom.RandomState(seed: 4530)) {
            (
                MLXRandom.normal([1, 2, hcMult, hiddenSize], dtype: .float32),
                MLXRandom.normal([2 * hcMult, hcMult * hiddenSize], dtype: .float32) * Float(0.2),
                MLXRandom.normal([hcMult, hcMult * hiddenSize], dtype: .float32) * Float(0.2),
            )
        }
        let preB: [Float] = [-1.2, -0.7, -0.3, 0.2]
        let postB: [Float] = [-2.1, -1.4, -0.6, 0.8]

        let reference = HYV4FlashIHCPre(hiddenSize: hiddenSize, hcMult: hcMult)
        reference.update(parameters: ModuleParameters.unflattened([
            "hc_base": MLXArray(preB + postB), "hc_fn": fnLive, "hc_scale": MLXArray([Float(0.75), Float(0.75)]),
        ]))
        let (refPre, refPost) = reference.computeGates(streams)

        let twoCol = HYV4FlashIHCPre(hiddenSize: hiddenSize, hcMult: hcMult)
        twoCol.update(parameters: ModuleParameters.unflattened([
            "hc_base": MLXArray((0 ..< hcMult).flatMap { [preB[$0], postB[$0]] }).reshaped(hcMult, 2),
            "hc_fn": fnLive.transposed(),
            "hc_scale": MLXArray([Float(0.75)]),
        ]))
        let (colPre, colPost) = twoCol.computeGates(streams)
        #expect(MLX.abs(colPre - refPre).max().item(Float.self) < 1e-6)
        #expect(MLX.abs(colPost - refPost).max().item(Float.self) < 1e-6)

        let twoRow = HYV4FlashIHCPre(hiddenSize: hiddenSize, hcMult: hcMult)
        twoRow.update(parameters: ModuleParameters.unflattened([
            "hc_base": MLXArray(preB + postB).reshaped(2, hcMult), "hc_fn": fnLive, "hc_scale": MLXArray([Float(0.75)]),
        ]))
        let (rowPre, rowPost) = twoRow.computeGates(streams)
        #expect(MLX.abs(rowPre - refPre).max().item(Float.self) < 1e-6)
        #expect(MLX.abs(rowPost - refPost).max().item(Float.self) < 1e-6)

        let sharedBase = HYV4FlashIHCPre(hiddenSize: hiddenSize, hcMult: hcMult)
        sharedBase.update(parameters: ModuleParameters.unflattened([
            "hc_base": MLXArray(preB),
            "hc_fn": MLXArray.zeros([2 * hcMult, hcMult * hiddenSize], dtype: .float32),
            "hc_scale": MLXArray.zeros([1], dtype: .float32),
        ]))
        let (sharedPre, sharedPost) = sharedBase.computeGates(streams)
        let expectedSharedPost = (sharedPre - sharedBase.hcEps) * sharedBase.hcMagnitude + sharedBase.hcEps
        #expect(MLX.abs(sharedPost - expectedSharedPost).max().item(Float.self) < 1e-6)

        let headLive = HYV4FlashIHCHead(hiddenSize: hiddenSize, hcMult: hcMult)
        let headTransposed = HYV4FlashIHCHead(hiddenSize: hiddenSize, hcMult: hcMult)
        headLive.update(parameters: ModuleParameters.unflattened([
            "hc_head_base": MLXArray(preB), "hc_head_fn": headFnLive, "hc_head_scale": MLXArray([Float(0.4)]),
        ]))
        headTransposed.update(parameters: ModuleParameters.unflattened([
            "hc_head_base": MLXArray(preB), "hc_head_fn": headFnLive.transposed(), "hc_head_scale": MLXArray([Float(0.4)]),
        ]))
        #expect(MLX.abs(headLive(streams) - headTransposed(streams)).max().item(Float.self) < 1e-6)
    }

    @Test("Dtype preservation across FP32, BF16, FP16 and empty-tensor guards (DJ-5)",
          arguments: [DType.float32, .bfloat16, .float16])
    func dtypePreservationAndEmptyTensorGuards(dtype: DType) {
        let (hiddenSize, hcMult) = (8, 4)
        let layer = HYV4FlashIHCLayer(hiddenSize: hiddenSize, hcMult: hcMult)
        let head = HYV4FlashIHCHead(hiddenSize: hiddenSize, hcMult: hcMult)
        let (xFP32, fnWeights, headFnWeights) = withRandomState(MLXRandom.RandomState(seed: 4540)) {
            (
                MLXRandom.normal([2, 3, hiddenSize], dtype: .float32) * Float(0.5),
                MLXRandom.normal([2 * hcMult, hcMult * hiddenSize], dtype: .float32) * Float(0.25),
                MLXRandom.normal([hcMult, hcMult * hiddenSize], dtype: .float32) * Float(0.25),
            )
        }
        layer.hcPre.update(parameters: ModuleParameters.unflattened([
            "hc_fn": fnWeights, "hc_scale": MLXArray([Float(0.3), Float(0.2)]),
        ]))
        head.update(parameters: ModuleParameters.unflattened([
            "hc_head_fn": headFnWeights, "hc_head_scale": MLXArray([Float(0.25)]),
        ]))

        let expanded = HYV4FlashIHCLayer.expandStreams(xFP32.asType(dtype), hcMult: hcMult)
        #expect(expanded.dtype == dtype && expanded.shape == [2, 3, hcMult, hiddenSize])

        let outApplied = layer.apply(expanded) { $0 * Float(0.75) }
        let outHead = head(outApplied)
        #expect(outApplied.dtype == dtype && outHead.dtype == dtype)

        let refApplied = layer.apply(HYV4FlashIHCLayer.expandStreams(xFP32, hcMult: hcMult)) { $0 * Float(0.75) }
        let refHead = head(refApplied)
        let tol: Float = dtype == .float32 ? 1e-5 : (dtype == .float16 ? 5e-3 : 3e-2)
        #expect(MLX.abs(outApplied.asType(.float32) - refApplied).max().item(Float.self) < tol)
        #expect(MLX.abs(outHead.asType(.float32) - refHead).max().item(Float.self) < tol)

        let emptyBatch = MLXArray.zeros([0, 3, hcMult, hiddenSize], dtype: dtype)
        let emptySeq = MLXArray.zeros([2, 0, hcMult, hiddenSize], dtype: dtype)
        #expect(layer.read(emptyBatch).shape == [0, 3, hiddenSize] && layer.read(emptyBatch).dtype == dtype)
        #expect(layer.merge(emptySeq, sublayerOutput: MLXArray.zeros([2, 0, hiddenSize], dtype: dtype)).shape == [2, 0, hcMult, hiddenSize])
        #expect(head(emptySeq).shape == [2, 0, hiddenSize] && head(emptySeq).dtype == dtype)
    }
}

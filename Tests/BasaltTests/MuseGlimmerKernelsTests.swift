import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltInference

private enum MuseGlimmerKernelTestData {
    static func deterministicTensor(_ shape: [Int], dtype: DType, seed: Int = 1, scale: Float = 0.25) -> MLXArray {
        let count = shape.reduce(1, *)
        let values = (0 ..< count).map { idx -> Float in
            let mixed = ((idx &* 37 &+ seed &* 131) % 97) - 48
            return Float(mixed) * scale / 48.0
        }
        return MLXArray(values, shape).asType(dtype)
    }

    static func tolerance(for dtype: DType) -> Float {
        switch dtype {
        case .float32: 1e-4
        case .float16: 1e-2
        case .bfloat16: 2e-2
        default: 1e-2
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        abs(lhs.asType(.float32) - rhs.asType(.float32)).max().item(Float.self)
    }

    static func allFinite(_ array: MLXArray) -> Bool {
        array.asType(.float32).asArray(Float.self).allSatisfy(\.isFinite)
    }

    static func eagerCenteredNorm(_ x: MLXArray, weight: MLXArray, eps: Float) throws -> MLXArray {
        let layer = MuseGlimmerCenteredRMSNorm(dimensions: x.dim(-1), eps: eps)
        try layer.update(parameters: ModuleParameters.unflattened(["weight": weight]), verify: [.all])
        layer.train(false)
        return layer(x)
    }

    static func wellSeparatedHeadWeights(vocab v: Int, dim d: Int, dtype: DType, seed: Int) -> MLXArray {
        var host = [Float](repeating: 0, count: v * d)
        for row in 0 ..< v {
            for col in 0 ..< d {
                let mixed = ((row &* 41 &+ col &* 17 &+ seed &* 29) % 41) - 20
                host[row * d + col] = Float(mixed) * 0.02
            }
        }
        let hiRow = min(v - 1, max(0, v / 3))
        let loRow = min(v - 1, (hiRow + 2) % v)
        host[hiRow * d] = 4.0
        if loRow != hiRow {
            host[loRow * d] = -4.0
        }
        return MLXArray(host, [v, d]).asType(dtype)
    }
}

@Suite("Muse Glimmer fused Metal centered norm and residual kernels (#1780)", .serialized)
struct MuseGlimmerNormAndResidualKernelsTests {
    @Test("centeredRMSNorm matches eager MuseGlimmerCenteredRMSNorm across odd dims, seq lengths, dtypes and eps")
    func centeredRMSNormParityMatrix() throws {
        let dims = [4, 16, 33, 64, 128]
        let seqLengths = [1, 2, 7, 16]
        let dtypes: [DType] = [.float32, .float16, .bfloat16]
        let epsilons: [Float] = [1e-5, 1e-8]

        for dtype in dtypes {
            let tol = MuseGlimmerKernelTestData.tolerance(for: dtype)
            for d in dims {
                let weight = MuseGlimmerKernelTestData.deterministicTensor([d], dtype: dtype, seed: d, scale: 0.5)
                for t in seqLengths {
                    let x = MuseGlimmerKernelTestData.deterministicTensor([2, t, d], dtype: dtype, seed: d + t, scale: 2.0)
                    for eps in epsilons {
                        let got = MuseGlimmerMetalKernels.centeredRMSNorm(x, weight: weight, eps: eps)
                        let ref = try MuseGlimmerKernelTestData.eagerCenteredNorm(x, weight: weight, eps: eps)
                        #expect(got.shape == x.shape)
                        #expect(got.dtype == dtype)
                        #expect(MuseGlimmerKernelTestData.maxAbsDiff(got, ref) <= tol)
                    }
                }
            }
        }
    }

    @Test("centeredRMSNorm handles FP16 +/-65504 extremes, zero rows and <8-element buffers without NaN or Inf")
    func centeredRMSNormExtremesAndSmallBuffers() {
        for d in [1, 3, 7, 33] {
            let extremeVals = (0 ..< (2 * d)).map { $0.isMultiple(of: 2) ? Float(65504.0) : Float(-65504.0) }
            let extremeX = MLXArray(extremeVals, [2, d]).asType(.float16)
            let weight = MLXArray.zeros([d], dtype: .float16)
            let gotExtreme = MuseGlimmerMetalKernels.centeredRMSNorm(extremeX, weight: weight, eps: 1e-8)
            #expect(MuseGlimmerKernelTestData.allFinite(gotExtreme))

            let zeroX = MLXArray.zeros([2, d], dtype: .float16)
            for eps in [Float(1e-5), Float(1e-8), Float(0.0)] {
                let gotZero = MuseGlimmerMetalKernels.centeredRMSNorm(zeroX, weight: weight, eps: eps)
                #expect(MuseGlimmerKernelTestData.allFinite(gotZero))
                #expect(abs(gotZero.asType(.float32)).max().item(Float.self) == 0.0)
            }
        }
    }

    @Test("residualAddPostNorm computes residual + postNorm(delta) and never postNorm(residual + delta)")
    func residualAddPostNormExactOrder() throws {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let tol = MuseGlimmerKernelTestData.tolerance(for: dtype)
            for d in [16, 33, 64, 128] {
                let residual = MuseGlimmerKernelTestData.deterministicTensor([2, 7, d], dtype: dtype, seed: 3, scale: 6.0)
                let delta = MuseGlimmerKernelTestData.deterministicTensor([2, 7, d], dtype: dtype, seed: 9, scale: 0.4)
                let postW = MuseGlimmerKernelTestData.deterministicTensor([d], dtype: dtype, seed: 17, scale: 0.3)
                let got = MuseGlimmerMetalKernels.residualAddPostNorm(
                    residual, sublayerOutput: delta, postWeight: postW, postEps: 1e-8
                )
                let ref = residual + (try MuseGlimmerKernelTestData.eagerCenteredNorm(delta, weight: postW, eps: 1e-8))
                let wrong = try MuseGlimmerKernelTestData.eagerCenteredNorm(residual + delta, weight: postW, eps: 1e-8)
                #expect(got.shape == residual.shape && got.dtype == dtype)
                #expect(MuseGlimmerKernelTestData.maxAbsDiff(got, ref) <= tol)
                #expect(MuseGlimmerKernelTestData.maxAbsDiff(got, wrong) > 0.5)
            }
        }
    }

    @Test("residualAddPostAndPreNorm fuses post-norm add and pre-norm with distinct eps values across multi-simdgroup widths")
    func residualAddPostAndPreNormDistinctEpsParity() throws {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let tol = MuseGlimmerKernelTestData.tolerance(for: dtype)
            for d in [16, 33, 64, 128, 256, 512, 4096] {
                for t in [1, 2, 7, 16] {
                    let residual = MuseGlimmerKernelTestData.deterministicTensor([2, t, d], dtype: dtype, seed: 5 + t, scale: 3.0)
                    let delta = MuseGlimmerKernelTestData.deterministicTensor([2, t, d], dtype: dtype, seed: 11 + d, scale: 1.5)
                    let postW = MuseGlimmerKernelTestData.deterministicTensor([d], dtype: dtype, seed: 13, scale: 0.4)
                    let preW = MuseGlimmerKernelTestData.deterministicTensor([d], dtype: dtype, seed: 29, scale: 0.4)
                    let fused = MuseGlimmerMetalKernels.residualAddPostAndPreNorm(
                        residual,
                        sublayerOutput: delta,
                        postWeight: postW,
                        postEps: 1e-8,
                        preWeight: preW,
                        preEps: 1e-5
                    )
                    let refAdded = residual + (try MuseGlimmerKernelTestData.eagerCenteredNorm(delta, weight: postW, eps: 1e-8))
                    let refNormed = try MuseGlimmerKernelTestData.eagerCenteredNorm(refAdded, weight: preW, eps: 1e-5)
                    #expect(MuseGlimmerKernelTestData.maxAbsDiff(fused.added, refAdded) <= tol)
                    #expect(MuseGlimmerKernelTestData.maxAbsDiff(fused.normed, refNormed) <= tol)
                }
            }
        }
    }

    @Test("Norm and residual kernels fall back cleanly on CPU device with telemetry tracking")
    func normAndResidualCPUFallback() {
        let residual = MuseGlimmerKernelTestData.deterministicTensor([2, 3, 33], dtype: .float32, seed: 4, scale: 2.0)
        let delta = MuseGlimmerKernelTestData.deterministicTensor([2, 3, 33], dtype: .float32, seed: 8, scale: 1.0)
        let postW = MuseGlimmerKernelTestData.deterministicTensor([33], dtype: .float32, seed: 12, scale: 0.2)
        let preW = MuseGlimmerKernelTestData.deterministicTensor([33], dtype: .float32, seed: 16, scale: 0.2)

        let gpuPair = MuseGlimmerMetalKernels.residualAddPostAndPreNorm(
            residual, sublayerOutput: delta, postWeight: postW, postEps: 1e-8, preWeight: preW, preEps: 1e-5
        )
        let (cpuResult, status) = MuseGlimmerKernelTelemetry.withScope {
            Device.withDefaultDevice(.cpu) {
                let cNorm = MuseGlimmerMetalKernels.centeredRMSNorm(delta, weight: preW, eps: 1e-5)
                let cAdd = MuseGlimmerMetalKernels.residualAddPostNorm(residual, sublayerOutput: delta, postWeight: postW, postEps: 1e-8)
                let cPair = MuseGlimmerMetalKernels.residualAddPostAndPreNorm(
                    residual, sublayerOutput: delta, postWeight: postW, postEps: 1e-8, preWeight: preW, preEps: 1e-5
                )
                eval(cNorm, cAdd, cPair.added, cPair.normed)
                return (cNorm, cAdd, cPair)
            }
        }
        #expect(status.totalMetalHits == 0)
        #expect(status.fallbackHits == 3)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(gpuPair.added, cpuResult.2.added) <= 1e-4)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(gpuPair.normed, cpuResult.2.normed) <= 1e-4)
    }
}

@Suite("Muse Glimmer fused Metal QK-Norm, scaling and split-half RoPE kernels (#1780)", .serialized)
struct MuseGlimmerQKNormRoPEKernelsTests {
    private static func stockQKNormRoPE(
        queries: MLXArray,
        keys: MLXArray,
        offset: Int,
        config: MuseGlimmerQKNormRoPEConfig
    ) -> (queries: MLXArray, keys: MLXArray) {
        let qNorm = MuseGlimmerScalelessRMSNorm(eps: config.eps)
        qNorm.train(false)
        var q = (qNorm(queries) * config.qkScaleFactor).transposed(0, 2, 1, 3)
        var k = qNorm(keys).transposed(0, 2, 1, 3)
        if config.ropeBase > 0 {
            let rope = RoPE(dimensions: queries.dim(3), traditional: false, base: config.ropeBase)
            q = rope(q, offset: offset)
            k = rope(k, offset: offset)
        }
        return (q, k)
    }

    @Test("qkNormScaleAndRoPE applies exact Q-only 3.87 scaling, unscaled K, and frozen [B,H,T,D] layout")
    func qOnlyScalingAndFrozenLayout() {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let tol = MuseGlimmerKernelTestData.tolerance(for: dtype)
            for d in [16, 64, 128] {
                for t in [1, 2, 7, 16] {
                    let q = MuseGlimmerKernelTestData.deterministicTensor([2, t, 8, d], dtype: dtype, seed: d + t, scale: 1.5)
                    let k = MuseGlimmerKernelTestData.deterministicTensor([2, t, 2, d], dtype: dtype, seed: d * 3 + t, scale: 1.5)
                    let pos = MLXArray([Int32(13)])
                    let cfg387 = MuseGlimmerQKNormRoPEConfig(eps: 1e-5, qkScaleFactor: 3.87, ropeBase: 10000.0)
                    let cfg100 = MuseGlimmerQKNormRoPEConfig(eps: 1e-5, qkScaleFactor: 1.0, ropeBase: 10000.0)

                    let out387 = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(queries: q, keys: k, positions: pos, config: cfg387)
                    let out100 = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(queries: q, keys: k, positions: pos, config: cfg100)
                    let stock = Self.stockQKNormRoPE(queries: q, keys: k, offset: 13, config: cfg387)

                    #expect(out387.queries.shape == [2, 8, t, d] && out387.keys.shape == [2, 2, t, d])
                    #expect(MuseGlimmerKernelTestData.maxAbsDiff(out387.keys, out100.keys) == 0.0)
                    #expect(MuseGlimmerKernelTestData.maxAbsDiff(out387.queries, stock.queries) <= tol * 4.0)
                    #expect(MuseGlimmerKernelTestData.maxAbsDiff(out387.keys, stock.keys) <= tol)
                }
            }
        }
    }

    @Test("Raw split-half NEOX RoPE dot probe (#9599) matches +0.84147098 at p=1 and -0.31305701 at p=2048")
    func rawSplitHalfRoPEDotProbe9599() {
        let d = 128
        var qHost = [Float](repeating: 0, count: d)
        var kHost = [Float](repeating: 0, count: d)
        qHost[0] = 1.0
        kHost[64] = 1.0
        let qIn = MLXArray(qHost, [1, 1, 1, d])
        let kIn = MLXArray(kHost, [1, 1, 1, d])
        let cfg = MuseGlimmerQKNormRoPEConfig(eps: 0.0, qkScaleFactor: 1.0, ropeBase: 10000.0)

        let (_, k0) = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(
            queries: qIn, keys: kIn, positions: MLXArray([Int32(0)]), config: cfg
        )
        let (q1, _) = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(
            queries: qIn, keys: kIn, positions: MLXArray([Int32(1)]), config: cfg
        )
        let (q2048, _) = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(
            queries: qIn, keys: kIn, positions: MLXArray([Int32(2048)]), config: cfg
        )

        let dot1 = (q1 * k0).sum().item(Float.self) / Float(d)
        let dot2048 = (q2048 * k0).sum().item(Float.self) / Float(d)
        #expect(abs(dot1 - 0.84147098) < 1e-5)
        #expect(abs(dot2048 - (-0.31305701)) < 1e-4)

        let cfgScaled = MuseGlimmerQKNormRoPEConfig(eps: 0.0, qkScaleFactor: 3.87, ropeBase: 10000.0)
        let (q1Scaled, k0Scaled) = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(
            queries: qIn, keys: kIn, positions: MLXArray([Int32(1)]), config: cfgScaled
        )
        let dot1Scaled = (q1Scaled * k0).sum().item(Float.self) / Float(d)
        #expect(abs(dot1Scaled - 0.84147098 * 3.87) < 1e-4)
        #expect(abs((k0Scaled * k0Scaled).sum().item(Float.self) - Float(d)) < 1e-4)
    }

    @Test("qkNormScaleAndRoPE supports NoPE ropeBase==0, odd D=33, <8-elem buffers, and +/-65504 extremes")
    func noPEOddDimSmallBufferAndExtremes() {
        let qOdd = MuseGlimmerKernelTestData.deterministicTensor([2, 7, 4, 33], dtype: .float32, seed: 5, scale: 1.0)
        let kOdd = MuseGlimmerKernelTestData.deterministicTensor([2, 7, 2, 33], dtype: .float32, seed: 6, scale: 1.0)
        let nopeCfg = MuseGlimmerQKNormRoPEConfig(eps: 1e-5, qkScaleFactor: 3.87, ropeBase: 0.0)
        let nopePosA = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(queries: qOdd, keys: kOdd, positions: MLXArray([Int32(0)]), config: nopeCfg)
        let nopePosB = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(queries: qOdd, keys: kOdd, positions: MLXArray([Int32(512)]), config: nopeCfg)
        let stockNoPE = Self.stockQKNormRoPE(queries: qOdd, keys: kOdd, offset: 0, config: nopeCfg)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(nopePosA.queries, nopePosB.queries) == 0.0)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(nopePosA.queries, stockNoPE.queries) < 1e-4)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(nopePosA.keys, stockNoPE.keys) < 1e-4)

        let qSmall = MuseGlimmerKernelTestData.deterministicTensor([1, 1, 2, 4], dtype: .float16, seed: 1, scale: 1.0)
        let kSmall = MuseGlimmerKernelTestData.deterministicTensor([1, 1, 1, 4], dtype: .float16, seed: 2, scale: 1.0)
        let smallOut = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(
            queries: qSmall, keys: kSmall, positions: MLXArray([Int32(3)]),
            config: MuseGlimmerQKNormRoPEConfig(eps: 1e-5, qkScaleFactor: 3.87, ropeBase: 10000.0)
        )
        #expect(smallOut.queries.shape == [1, 2, 1, 4] && smallOut.keys.shape == [1, 1, 1, 4])
        #expect(MuseGlimmerKernelTestData.allFinite(smallOut.queries) && MuseGlimmerKernelTestData.allFinite(smallOut.keys))

        let extQ = MLXArray([Float](repeating: 65504.0, count: 16), [1, 1, 1, 16]).asType(.float16)
        let zeroK = MLXArray.zeros([1, 1, 1, 16], dtype: .float16)
        let extOut = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(
            queries: extQ, keys: zeroK, positions: MLXArray([Int32(7)]),
            config: MuseGlimmerQKNormRoPEConfig(eps: 1e-5, qkScaleFactor: 3.87, ropeBase: 10000.0)
        )
        #expect(MuseGlimmerKernelTestData.allFinite(extOut.queries) && MuseGlimmerKernelTestData.allFinite(extOut.keys))
    }

    @Test("qkNormScaleAndRoPE handles [1], [B], [T], [B,T] positions, negative clamp to 0, and CPU fallback")
    func positionModesNegativeClampAndCPUFallback() {
        let q = MuseGlimmerKernelTestData.deterministicTensor([2, 4, 4, 32], dtype: .float32, seed: 11, scale: 1.0)
        let k = MuseGlimmerKernelTestData.deterministicTensor([2, 4, 2, 32], dtype: .float32, seed: 22, scale: 1.0)
        let cfg = MuseGlimmerQKNormRoPEConfig(eps: 1e-5, qkScaleFactor: 3.87, ropeBase: 10000.0)

        let batchStart = MLXArray([Int32(-2), Int32(5)])
        let explicit = MLXArray([Int32(-2), Int32(-1), Int32(0), Int32(1), Int32(5), Int32(6), Int32(7), Int32(8)], [2, 4])
        let clamped = MLXArray([Int32(0), Int32(0), Int32(0), Int32(1), Int32(5), Int32(6), Int32(7), Int32(8)], [2, 4])

        let outBatch = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(queries: q, keys: k, positions: batchStart, config: cfg)
        let outExplicit = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(queries: q, keys: k, positions: explicit, config: cfg)
        let outClamped = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(queries: q, keys: k, positions: clamped, config: cfg)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(outBatch.queries, outClamped.queries) < 1e-5)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(outExplicit.queries, outClamped.queries) < 1e-5)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(outBatch.keys, outClamped.keys) < 1e-5)

        let perTokenPos = MLXArray([Int32(-3), Int32(0), Int32(9), Int32(2048)])
        let perTokenExp = MLXArray([Int32(0), Int32(0), Int32(9), Int32(2048), Int32(0), Int32(0), Int32(9), Int32(2048)], [2, 4])
        let outT = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(queries: q, keys: k, positions: perTokenPos, config: cfg)
        let outTRef = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(queries: q, keys: k, positions: perTokenExp, config: cfg)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(outT.queries, outTRef.queries) < 1e-5)

        let (cpuOut, status) = MuseGlimmerKernelTelemetry.withScope {
            Device.withDefaultDevice(.cpu) {
                let res = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(queries: q, keys: k, positions: explicit, config: cfg)
                eval(res.queries, res.keys)
                return res
            }
        }
        #expect(status.qkNormRoPEHits == 0 && status.fallbackHits == 1)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(outExplicit.queries, cpuOut.queries) < 1e-4)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(outExplicit.keys, cpuOut.keys) < 1e-4)
    }
}

@Suite("Muse Glimmer fused Metal gate, softcap, bitplane argmax and telemetry (#1780)", .serialized)
struct MuseGlimmerGateSoftcapArgMaxTests {
    @Test("gatedOutput matches eager transpose + sigmoid multiply for 4D and 3D inputs across dtypes, extremes and CPU")
    func gatedOutput4DAnd3DParity() {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let tol = MuseGlimmerKernelTestData.tolerance(for: dtype)
            for d in [16, 33, 64, 128] {
                for t in [1, 7] {
                    let att4D = MuseGlimmerKernelTestData.deterministicTensor([2, 4, t, d], dtype: dtype, seed: d, scale: 2.0)
                    let att3D = att4D.transposed(0, 2, 1, 3).reshaped(2, t, 4 * d)
                    let gate = MuseGlimmerKernelTestData.deterministicTensor([2, t, 4 * d], dtype: dtype, seed: d + 19, scale: 4.0)
                    let ref = (att3D.asType(.float32) * sigmoid(gate.asType(.float32))).asType(dtype)

                    let out4D = MuseGlimmerMetalKernels.gatedOutput(att4D, gate: gate)
                    let out3D = MuseGlimmerMetalKernels.gatedOutput(att3D, gate: gate)
                    #expect(out4D.shape == [2, t, 4 * d] && out3D.shape == [2, t, 4 * d])
                    #expect(MuseGlimmerKernelTestData.maxAbsDiff(out4D, ref) <= tol)
                    #expect(MuseGlimmerKernelTestData.maxAbsDiff(out3D, ref) <= tol)
                }
            }
        }
        let extA = MLXArray([Float(65504.0), Float(-65504.0), Float(0.0)], [1, 1, 3]).asType(.float16)
        let extG = MLXArray([Float(-65504.0), Float(65504.0), Float(0.0)], [1, 1, 3]).asType(.float16)
        let extOut = MuseGlimmerMetalKernels.gatedOutput(extA, gate: extG)
        #expect(MuseGlimmerKernelTestData.allFinite(extOut))
        let (cpuGate, gateStatus) = MuseGlimmerKernelTelemetry.withScope {
            Device.withDefaultDevice(.cpu) {
                let res = MuseGlimmerMetalKernels.gatedOutput(extA, gate: extG)
                eval(res)
                return res
            }
        }
        #expect(gateStatus.gatedOutputHits == 0 && gateStatus.fallbackHits == 1)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(extOut, cpuGate) < 1e-2)
    }

    @Test("scaleAndSoftcapLogits fuses scaling and softcap across positive/zero caps, +/-65504 and CPU fallback")
    func scaleAndSoftcapParityAndExtremes() {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let tol = MuseGlimmerKernelTestData.tolerance(for: dtype)
            for cols in [7, 33, 128] {
                let logits = MuseGlimmerKernelTestData.deterministicTensor([2, 3, cols], dtype: dtype, seed: cols, scale: 20.0)
                let capped = MuseGlimmerMetalKernels.scaleAndSoftcapLogits(logits, multiplier: 0.75, softcap: 30.0)
                let refCapped = (tanh((logits.asType(.float32) * 0.75) / 30.0) * 30.0).asType(dtype)
                #expect(MuseGlimmerKernelTestData.maxAbsDiff(capped, refCapped) <= tol)

                let uncapped = MuseGlimmerMetalKernels.scaleAndSoftcapLogits(logits, multiplier: 0.5, softcap: 0.0)
                let refUncapped = (logits.asType(.float32) * 0.5).asType(dtype)
                #expect(MuseGlimmerKernelTestData.maxAbsDiff(uncapped, refUncapped) <= tol)
            }
        }
        let ext = MLXArray([Float(65504.0), Float(-65504.0), Float(0.0)], [1, 1, 3]).asType(.float16)
        let extOut = MuseGlimmerMetalKernels.scaleAndSoftcapLogits(ext, multiplier: 1.0, softcap: 30.0)
        #expect(MuseGlimmerKernelTestData.allFinite(extOut))
        let vals = extOut.asType(.float32).reshaped(-1).asArray(Float.self)
        #expect(abs(vals[0] - 30.0) < 0.1 && abs(vals[1] + 30.0) < 0.1 && vals[2] == 0.0)

        let (cpuOut, status) = MuseGlimmerKernelTelemetry.withScope {
            Device.withDefaultDevice(.cpu) {
                let res = MuseGlimmerMetalKernels.scaleAndSoftcapLogits(ext, multiplier: 1.0, softcap: 30.0)
                eval(res)
                return res
            }
        }
        #expect(status.softcapHits == 0 && status.fallbackHits == 1)
        #expect(MuseGlimmerKernelTestData.maxAbsDiff(extOut, cpuOut) < 1e-2)
    }

    @Test("greedyBitplaneArgMax matches full-logit argMax across shapes, dtypes, and ineligible fallbacks")
    func greedyBitplaneArgMaxParityAndEligibility() throws {
        for dtype in [DType.float32, .float16, .bfloat16] {
            for (d, v) in [(16, 7), (33, 33), (64, 129), (128, 513)] {
                let weight = MuseGlimmerKernelTestData.wellSeparatedHeadWeights(vocab: v, dim: d, dtype: dtype, seed: d + v)
                let head = Linear(weight: weight, bias: nil)
                head.train(false)
                var hHost = [Float](repeating: 0.1, count: 2 * d)
                hHost[0] = 2.0
                hHost[d] = -2.0
                let hidden = MLXArray(hHost, [2, 1, d]).asType(dtype)
                for (mult, cap) in [(Float(1.0), Float(30.0)), (Float(0.5), Float(0.0)), (Float(-1.0), Float(15.0))] {
                    let got = try #require(
                        MuseGlimmerMetalKernels.greedyBitplaneArgMax(hidden: hidden, head: head, multiplier: mult, softcap: cap)
                    )
                    let full = MuseGlimmerMetalKernels.scaleAndSoftcapLogits(head(hidden), multiplier: mult, softcap: cap)
                    let ref = argMax(full, axis: -1)
                    #expect(got.shape == [2, 1] && got.dtype == .uint32)
                    #expect(got.asArray(UInt32.self) == ref.asArray(UInt32.self))
                }
            }
        }

        let dense = Linear(weight: MuseGlimmerKernelTestData.deterministicTensor([64, 32], dtype: .float32), bias: nil)
        let biased = Linear(weight: dense.weight, bias: MLXArray.zeros([64], dtype: .float32))
        let quantized = try #require(dense.toQuantized(groupSize: 32, bits: 4, mode: .affine) as? Linear)
        let multiT = MuseGlimmerKernelTestData.deterministicTensor([1, 2, 32], dtype: .float32)
        let singleT = MuseGlimmerKernelTestData.deterministicTensor([1, 1, 32], dtype: .float32)
        #expect(MuseGlimmerMetalKernels.greedyBitplaneArgMax(hidden: multiT, head: dense, multiplier: 1.0, softcap: 30.0) == nil)
        #expect(MuseGlimmerMetalKernels.greedyBitplaneArgMax(hidden: singleT, head: biased, multiplier: 1.0, softcap: 30.0) == nil)
        #expect(MuseGlimmerMetalKernels.greedyBitplaneArgMax(hidden: singleT, head: quantized, multiplier: 1.0, softcap: 30.0) == nil)
        let (cpuNil, cpuStatus) = MuseGlimmerKernelTelemetry.withScope {
            Device.withDefaultDevice(.cpu) {
                MuseGlimmerMetalKernels.greedyBitplaneArgMax(hidden: singleT, head: dense, multiplier: 1.0, softcap: 30.0)
            }
        }
        #expect(cpuNil == nil && cpuStatus.bitplaneArgMaxHits == 0 && cpuStatus.fallbackHits == 1)
    }
}

extension MuseGlimmerGateSoftcapArgMaxTests {
    @Test("greedyBitplaneArgMax preserves lowest valid token ID on exact, softcap-saturated, and rounded BF16 ties")
    func greedyBitplaneArgMaxExactTieBreaking() throws {
        var satWeights = [Float](repeating: -10.0, count: 64 * 16)
        satWeights[7 * 16] = 1000.0
        satWeights[42 * 16] = 2000.0
        let satHead = Linear(weight: MLXArray(satWeights, [64, 16]), bias: nil)
        satHead.train(false)
        var hHost = [Float](repeating: 0.0, count: 16)
        hHost[0] = 1.0
        let hiddenF32 = MLXArray(hHost, [1, 1, 16])

        let satGot = try #require(
            MuseGlimmerMetalKernels.greedyBitplaneArgMax(hidden: hiddenF32, head: satHead, multiplier: 1.0, softcap: 30.0)
        )
        let satRef = argMax(MuseGlimmerMetalKernels.scaleAndSoftcapLogits(satHead(hiddenF32), multiplier: 1.0, softcap: 30.0), axis: -1)
        #expect(satGot.asArray(UInt32.self) == [7])
        #expect(satGot.asArray(UInt32.self) == satRef.asArray(UInt32.self))

        var bfWeights = [Float](repeating: 0.0, count: 32 * 16)
        bfWeights[4 * 16] = 16.0
        bfWeights[4 * 16 + 1] = 0.001
        bfWeights[11 * 16] = 16.0
        bfWeights[11 * 16 + 1] = 0.002
        let bfHead = Linear(weight: MLXArray(bfWeights, [32, 16]).asType(.bfloat16), bias: nil)
        bfHead.train(false)
        var hBF = [Float](repeating: 0.0, count: 16)
        hBF[0] = 1.0
        hBF[1] = 1.0
        let hiddenBF = MLXArray(hBF, [1, 1, 16]).asType(.bfloat16)
        let bfGot = try #require(
            MuseGlimmerMetalKernels.greedyBitplaneArgMax(hidden: hiddenBF, head: bfHead, multiplier: 1.0, softcap: 0.0)
        )
        let bfRef = argMax(MuseGlimmerMetalKernels.scaleAndSoftcapLogits(bfHead(hiddenBF), multiplier: 1.0, softcap: 0.0), axis: -1)
        #expect(bfGot.asArray(UInt32.self) == [4])
        #expect(bfGot.asArray(UInt32.self) == bfRef.asArray(UInt32.self))

        var negWeights = [Float](repeating: -100.0, count: 32 * 16)
        negWeights[3 * 16] = -50.0
        negWeights[9 * 16] = -50.0
        let negHead = Linear(weight: MLXArray(negWeights, [32, 16]), bias: nil)
        negHead.train(false)
        let negGot = try #require(
            MuseGlimmerMetalKernels.greedyBitplaneArgMax(hidden: hiddenF32, head: negHead, multiplier: 1.0, softcap: 0.0)
        )
        #expect(negGot.asArray(UInt32.self) == [3])

        let zeroMult = try #require(
            MuseGlimmerMetalKernels.greedyBitplaneArgMax(hidden: hiddenF32, head: satHead, multiplier: 0.0, softcap: 30.0)
        )
        #expect(zeroMult.asArray(UInt32.self) == [0])
    }

    @Test("MuseGlimmerKernelTelemetry isolates TaskLocal counters across warm replay with changing inputs")
    func taskLocalHitCountersAcrossWarmReplay() throws {
        let rounds = 3
        let head = Linear(weight: MuseGlimmerKernelTestData.deterministicTensor([64, 32], dtype: .bfloat16), bias: nil)
        head.train(false)
        let postW = MuseGlimmerKernelTestData.deterministicTensor([32], dtype: .bfloat16, seed: 1)
        let preW = MuseGlimmerKernelTestData.deterministicTensor([32], dtype: .bfloat16, seed: 2)
        let cfg = MuseGlimmerQKNormRoPEConfig(eps: 1e-5, qkScaleFactor: 3.87, ropeBase: 10000.0)

        let (_, statusA) = try MuseGlimmerKernelTelemetry.withScope {
            for step in 0 ..< rounds {
                let x = MuseGlimmerKernelTestData.deterministicTensor([1, 1, 32], dtype: .bfloat16, seed: 10 + step)
                let delta = MuseGlimmerKernelTestData.deterministicTensor([1, 1, 32], dtype: .bfloat16, seed: 20 + step)
                let q = MuseGlimmerKernelTestData.deterministicTensor([1, 1, 4, 16], dtype: .bfloat16, seed: 30 + step)
                let k = MuseGlimmerKernelTestData.deterministicTensor([1, 1, 2, 16], dtype: .bfloat16, seed: 40 + step)
                let att = MuseGlimmerKernelTestData.deterministicTensor([1, 4, 1, 8], dtype: .bfloat16, seed: 50 + step)
                let n = MuseGlimmerMetalKernels.centeredRMSNorm(x, weight: preW, eps: 1e-5)
                let r = MuseGlimmerMetalKernels.residualAddPostNorm(x, sublayerOutput: delta, postWeight: postW, postEps: 1e-8)
                let p = MuseGlimmerMetalKernels.residualAddPostAndPreNorm(
                    x, sublayerOutput: delta, postWeight: postW, postEps: 1e-8, preWeight: preW, preEps: 1e-5
                )
                let qk = MuseGlimmerMetalKernels.qkNormScaleAndRoPE(
                    queries: q, keys: k, positions: MLXArray([Int32(step)]), config: cfg
                )
                let g = MuseGlimmerMetalKernels.gatedOutput(att, gate: x)
                let s = MuseGlimmerMetalKernels.scaleAndSoftcapLogits(head(x), multiplier: 1.0, softcap: 30.0)
                let a = try #require(MuseGlimmerMetalKernels.greedyBitplaneArgMax(hidden: x, head: head, multiplier: 1.0, softcap: 30.0))
                eval(n, r, p.added, p.normed, qk.queries, qk.keys, g, s, a)
            }
        }
        #expect(statusA.centeredNormHits == rounds)
        #expect(statusA.residualPostNormHits == rounds)
        #expect(statusA.residualPostPreNormHits == rounds)
        #expect(statusA.qkNormRoPEHits == rounds)
        #expect(statusA.gatedOutputHits == rounds)
        #expect(statusA.softcapHits == rounds)
        #expect(statusA.bitplaneArgMaxHits == rounds)
        #expect(statusA.fallbackHits == 0)
        #expect(statusA.totalMetalHits == rounds * 7)

        let (_, statusB) = MuseGlimmerKernelTelemetry.withScope {
            MuseGlimmerKernelTelemetry.currentStatus()
        }
        #expect(statusB == MuseGlimmerKernelStatus())
    }
}

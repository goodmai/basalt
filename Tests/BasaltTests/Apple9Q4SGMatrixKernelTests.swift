import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private struct PackedAffineFixture {
    let weights: MLXArray
    let scales: MLXArray
    let biases: MLXArray
}

private struct FP64MatmulBuffers {
    let xVals: [Float]
    let wWords: [UInt32]
    let sVals: [Float]
    let bVals: [Float]
    let columns: Int
    let wordsPerRow: Int
    let groups: Int
}

private enum Apple9Q4TestHelpers {
    static func makeFixture(
        outputs: Int,
        columns: Int,
        dtype: DType,
        seed: UInt64,
        scale: Float = 0.08
    ) throws -> PackedAffineFixture {
        let dense = (MLXRandom.normal([outputs, columns], key: MLXRandom.key(seed)) * scale).asType(dtype)
        let (weights, scales, rawBiases) = MLX.quantized(dense, groupSize: 64, bits: 4, mode: .affine)
        let biases = try #require(rawBiases)
        eval(weights, scales, biases)
        return PackedAffineFixture(weights: weights, scales: scales, biases: biases)
    }

    static func fp64PackedMatmul(
        x: MLXArray,
        weights: MLXArray,
        scales: MLXArray,
        biases: MLXArray
    ) -> [Double] {
        let rows = x.dim(0)
        let columns = x.dim(1)
        let outputs = weights.dim(0)
        let xContig = contiguous(x.asType(.float32))
        let wContig = contiguous(weights)
        let sContig = contiguous(scales.asType(.float32))
        let bContig = contiguous(biases.asType(.float32))
        eval(xContig, wContig, sContig, bContig)
        let buffers = FP64MatmulBuffers(
            xVals: xContig.asArray(Float.self),
            wWords: wContig.asArray(UInt32.self),
            sVals: sContig.asArray(Float.self),
            bVals: bContig.asArray(Float.self),
            columns: columns,
            wordsPerRow: columns / 8,
            groups: columns / 64
        )
        var out = [Double](repeating: 0.0, count: rows * outputs)
        for m in 0 ..< rows {
            for n in 0 ..< outputs {
                out[m * outputs + n] = fp64DotRow(buffers, row: m, output: n)
            }
        }
        return out
    }

    private static func fp64DotRow(_ buffers: FP64MatmulBuffers, row: Int, output: Int) -> Double {
        let xBase = row * buffers.columns
        let wBase = output * buffers.wordsPerRow
        let sbBase = output * buffers.groups
        var acc = 0.0
        for g in 0 ..< buffers.groups {
            let scale = Double(buffers.sVals[sbBase + g])
            let bias = Double(buffers.bVals[sbBase + g])
            for wordIdx in 0 ..< 8 {
                let word = buffers.wWords[wBase + g * 8 + wordIdx]
                for nib in 0 ..< 8 {
                    let q = Double((word >> UInt32(nib * 4)) & 0xF)
                    let k = g * 64 + wordIdx * 8 + nib
                    acc += Double(buffers.xVals[xBase + k]) * (scale * q + bias)
                }
            }
        }
        return acc
    }

    static func checkStockParity(
        actual: MLXArray,
        reference: MLXArray,
        label: String,
        relLimit: Float,
        absLimit: Float
    ) {
        let act = actual.asType(.float32)
        let ref = reference.asType(.float32)
        eval(act, ref)
        #expect(act.shape == ref.shape, "\(label) shape mismatch")
        #expect(isFinite(act).all().item(Bool.self), "\(label) produced non-finite output")
        let diff = abs(act - ref)
        let maxAbs = diff.max().item(Float.self)
        let maxRef = abs(ref).max().item(Float.self)
        let rel = maxRef > 1e-6 ? maxAbs / maxRef : maxAbs
        #expect(maxAbs <= absLimit || rel <= relLimit, "\(label) maxAbs=\(maxAbs) rel=\(rel)")
    }

    static func checkFP64Parity(
        actual: MLXArray,
        fp64Reference: [Double],
        label: String,
        relLimit: Double,
        absLimit: Double
    ) {
        let act = contiguous(actual.asType(.float32))
        eval(act)
        #expect(isFinite(act).all().item(Bool.self), "\(label) produced non-finite output")
        let vals = act.asArray(Float.self)
        #expect(vals.count == fp64Reference.count, "\(label) element count mismatch")
        var maxAbs = 0.0
        var maxRef = 0.0
        for idx in vals.indices {
            maxAbs = max(maxAbs, abs(Double(vals[idx]) - fp64Reference[idx]))
            maxRef = max(maxRef, abs(fp64Reference[idx]))
        }
        let rel = maxRef > 1e-6 ? maxAbs / maxRef : maxAbs
        #expect(maxAbs <= absLimit || rel <= relLimit, "\(label) fp64 maxAbs=\(maxAbs) rel=\(rel)")
    }
}

@Suite("Apple9Q4SGMatrixKernel BF16 128+q affine Q4 decode parity, extreme inputs, and fallbacks (#1790, #228)", .serialized)
struct Apple9Q4SGMatrixKernelTests {
    @Test(
        "Matches stock MLX.quantizedMatmul and independent FP64 packed reference across M in [1,2,4,8], K in [64,128,256,512], and N in [16,33,64,128]",
        arguments: [DType.bfloat16, .float32]
    )
    func fullShapeMatrixParityAgainstStockAndFP64(dtype: DType) throws {
        let mValues = [1, 2, 4, 8]
        let kValues = [64, 128, 256, 512]
        let nValues = [16, 33, 64, 128]
        let relLimit: Float = dtype == .bfloat16 ? 2e-2 : 5e-4
        let absLimit: Float = dtype == .bfloat16 ? 5e-2 : 2e-3

        for k in kValues {
            for n in nValues {
                let seed = UInt64(k) &* 131 &+ UInt64(n) &* 17 &+ (dtype == .bfloat16 ? 1 : 2)
                let fixture = try Apple9Q4TestHelpers.makeFixture(outputs: n, columns: k, dtype: dtype, seed: seed)
                for m in mValues {
                    let x = MLXRandom.normal([m, k], key: MLXRandom.key(seed &+ UInt64(m) &* 997)).asType(dtype)
                    let stock = MLX.quantizedMM(
                        x, fixture.weights, scales: fixture.scales, biases: fixture.biases,
                        transpose: true, groupSize: 64, bits: 4, mode: .affine
                    )
                    let fp64Ref = Apple9Q4TestHelpers.fp64PackedMatmul(
                        x: x, weights: fixture.weights, scales: fixture.scales, biases: fixture.biases
                    )
                    let registry = NativeKernelStatusRegistry()
                    let (actual, tel) = Apple9Q4SGMatrixKernel.withTelemetryScope(registry: registry) {
                        Apple9Q4SGMatrixKernel.matmul(x, weights: fixture.weights, scales: fixture.scales, biases: fixture.biases)
                    }
                    #expect(actual.shape == [m, n] && actual.dtype == dtype)
                    let tag = "\(dtype) M=\(m) K=\(k) N=\(n)"
                    Apple9Q4TestHelpers.checkStockParity(actual: actual, reference: stock, label: tag, relLimit: relLimit, absLimit: absLimit)
                    Apple9Q4TestHelpers.checkFP64Parity(actual: actual, fp64Reference: fp64Ref, label: tag, relLimit: Double(relLimit), absLimit: Double(absLimit))
                    if Device.defaultDevice() == .gpu && Apple9Q4SGMatrixKernel.isApple9OrNewer() {
                        #expect(tel.fallbackHits == 0)
                        #expect(tel.bf16Hits == (dtype == .bfloat16 ? 1 : 0))
                        #expect(tel.fp32Hits == (dtype == .float32 ? 1 : 0))
                        let entry = try #require(registry.snapshot().kernels.first { $0.name == Apple9Q4SGMatrixKernel.kernelName })
                        #expect(entry.uses64BitOffsets && entry.hitCount == 1 && entry.fallbackCount == 0)
                    }
                }
            }
        }
    }

    @Test("Extreme BF16 magnitudes (> 70,000 exceeding FP16 max 65,504) stay finite and match stock and FP64 references")
    func extremeBF16MagnitudesAvoidFP16Overflow() throws {
        let k = 256
        let n = 33
        let fixture = try Apple9Q4TestHelpers.makeFixture(outputs: n, columns: k, dtype: .bfloat16, seed: 17901, scale: 0.04)
        for m in [1, 4, 8] {
            let base = MLXRandom.normal([m, k], key: MLXRandom.key(17910 &+ UInt64(m)))
            let signs = which(base .>= 0, MLXArray(Float(1.0)), MLXArray(Float(-1.0)))
            let x = (signs * Float(73_728.0) + base * Float(12_000.0)).asType(.bfloat16)
            eval(x)
            #expect(abs(x.asType(.float32)).max().item(Float.self) > 70_000.0)
            let stock = MLX.quantizedMM(
                x, fixture.weights, scales: fixture.scales, biases: fixture.biases,
                transpose: true, groupSize: 64, bits: 4, mode: .affine
            )
            let fp64Ref = Apple9Q4TestHelpers.fp64PackedMatmul(
                x: x, weights: fixture.weights, scales: fixture.scales, biases: fixture.biases
            )
            let (actual, tel) = Apple9Q4SGMatrixKernel.withTelemetryScope {
                Apple9Q4SGMatrixKernel.matmul(x, weights: fixture.weights, scales: fixture.scales, biases: fixture.biases)
            }
            #expect(actual.dtype == .bfloat16 && actual.shape == [m, n])
            #expect(isFinite(actual.asType(.float32)).all().item(Bool.self))
            #expect(abs(actual.asType(.float32)).max().item(Float.self) > 1_000.0)
            Apple9Q4TestHelpers.checkStockParity(actual: actual, reference: stock, label: "extreme BF16 M=\(m)", relLimit: 2e-2, absLimit: 1.0)
            Apple9Q4TestHelpers.checkFP64Parity(actual: actual, fp64Reference: fp64Ref, label: "extreme BF16 fp64 M=\(m)", relLimit: 2e-2, absLimit: 1.0)
            if Device.defaultDevice() == .gpu && Apple9Q4SGMatrixKernel.isApple9OrNewer() {
                #expect(tel.bf16Hits == 1 && tel.fallbackHits == 0)
            }
        }
    }

    @Test("Exact cancellation inputs, all-zero weights, pure-bias weights, and constant-scale DJ-12 small buffers (< 8 scales) stay exact")
    func cancellationZeroWeightsAndSmallBuffers() throws {
        let cancelRow = (0 ..< 128).map { $0.isMultiple(of: 2) ? Float(73_728.0) : Float(-73_728.0) }
        let xCancel = MLXArray(cancelRow + cancelRow).reshaped(2, 128).asType(.bfloat16)
        let constWords = MLXArray([UInt32](repeating: 0x7777_7777, count: 17 * 16)).reshaped(17, 16)
        let constScales = MLXArray([Float](repeating: 0.25, count: 17 * 2)).reshaped(17, 2).asType(.bfloat16)
        let constBiases = MLXArray([Float](repeating: -1.5, count: 17 * 2)).reshaped(17, 2).asType(.bfloat16)
        let (cancelOut, _) = Apple9Q4SGMatrixKernel.withTelemetryScope {
            Apple9Q4SGMatrixKernel.matmul(xCancel, weights: constWords, scales: constScales, biases: constBiases)
        }
        eval(cancelOut)
        #expect(isFinite(cancelOut.asType(.float32)).all().item(Bool.self))
        #expect(abs(cancelOut.asType(.float32)).max().item(Float.self) == 0.0)

        let zeroDense = MLXArray.zeros([33, 128], dtype: .bfloat16)
        let (zeroW, zeroS, rawZeroB) = MLX.quantized(zeroDense, groupSize: 64, bits: 4, mode: .affine)
        let zeroB = try #require(rawZeroB)
        let extremeX = MLXArray([Float](repeating: 81_920.0, count: 4 * 128)).reshaped(4, 128).asType(.bfloat16)
        let (zeroOut, _) = Apple9Q4SGMatrixKernel.withTelemetryScope {
            Apple9Q4SGMatrixKernel.matmul(extremeX, weights: zeroW, scales: zeroS, biases: zeroB)
        }
        eval(zeroOut)
        #expect(isFinite(zeroOut.asType(.float32)).all().item(Bool.self))
        #expect(abs(zeroOut.asType(.float32)).max().item(Float.self) == 0.0)

        let unitScaleZeroQ = MLXArray.ones([16, 2], dtype: .bfloat16)
        let zeroBias = MLXArray.zeros([16, 2], dtype: .bfloat16)
        let zeroWords16 = MLXArray.zeros([16, 16], dtype: .uint32)
        let exactPow2X = MLXArray((0 ..< 128).map { Float(($0 % 5) - 2) * 16.0 }).reshaped(1, 128).asType(.bfloat16)
        let (zeroQOut, _) = Apple9Q4SGMatrixKernel.withTelemetryScope {
            Apple9Q4SGMatrixKernel.matmul(exactPow2X, weights: zeroWords16, scales: unitScaleZeroQ, biases: zeroBias)
        }
        eval(zeroQOut)
        #expect(abs(zeroQOut.asType(.float32)).max().item(Float.self) == 0.0)

        let pureBiasScales = MLXArray.zeros([16, 2], dtype: .float32)
        let pureBiasVals = MLXArray([Float](repeating: -0.5, count: 16 * 2)).reshaped(16, 2)
        let (pureBiasOut, _) = Apple9Q4SGMatrixKernel.withTelemetryScope {
            Apple9Q4SGMatrixKernel.matmul(exactPow2X.asType(.float32), weights: zeroWords16, scales: pureBiasScales, biases: pureBiasVals)
        }
        let pureBiasRef = Apple9Q4TestHelpers.fp64PackedMatmul(x: exactPow2X.asType(.float32), weights: zeroWords16, scales: pureBiasScales, biases: pureBiasVals)
        Apple9Q4TestHelpers.checkFP64Parity(actual: pureBiasOut, fp64Reference: pureBiasRef, label: "pure bias", relLimit: 1e-5, absLimit: 1e-4)

        for oddN in [1, 3, 7] {
            let smallFix = try Apple9Q4TestHelpers.makeFixture(outputs: oddN, columns: 64, dtype: .bfloat16, seed: UInt64(oddN) &+ 880)
            let xT = MLXRandom.normal([64, 5], key: MLXRandom.key(UInt64(oddN) &+ 990)).transposed(1, 0).asType(.bfloat16)
            let stock = MLX.quantizedMM(xT, smallFix.weights, scales: smallFix.scales, biases: smallFix.biases, transpose: true, groupSize: 64, bits: 4, mode: .affine)
            let fp64Ref = Apple9Q4TestHelpers.fp64PackedMatmul(x: xT, weights: smallFix.weights, scales: smallFix.scales, biases: smallFix.biases)
            let (actual, _) = Apple9Q4SGMatrixKernel.withTelemetryScope {
                Apple9Q4SGMatrixKernel.matmul(xT, weights: smallFix.weights, scales: smallFix.scales, biases: smallFix.biases)
            }
            Apple9Q4TestHelpers.checkStockParity(actual: actual, reference: stock, label: "DJ-12 N=\(oddN)", relLimit: 2e-2, absLimit: 5e-2)
            Apple9Q4TestHelpers.checkFP64Parity(actual: actual, fp64Reference: fp64Ref, label: "DJ-12 fp64 N=\(oddN)", relLimit: 2e-2, absLimit: 5e-2)
        }
    }

    @Test("Mixed BF16/FP32 dtypes instantiate both mixed templates and match stock MLX.quantizedMatmul")
    func mixedBFloat16AndFloat32Parity() throws {
        let bf16Fix = try Apple9Q4TestHelpers.makeFixture(outputs: 33, columns: 128, dtype: .bfloat16, seed: 17950)
        let xF32 = MLXRandom.normal([3, 128], key: MLXRandom.key(17951))
        let stockF32xBF16 = MLX.quantizedMM(xF32, bf16Fix.weights, scales: bf16Fix.scales, biases: bf16Fix.biases, transpose: true, groupSize: 64, bits: 4, mode: .affine)
        let (actualF32xBF16, telA) = Apple9Q4SGMatrixKernel.withTelemetryScope {
            Apple9Q4SGMatrixKernel.matmul(xF32, weights: bf16Fix.weights, scales: bf16Fix.scales, biases: bf16Fix.biases)
        }
        #expect(actualF32xBF16.dtype == .float32)
        Apple9Q4TestHelpers.checkStockParity(actual: actualF32xBF16, reference: stockF32xBF16, label: "mixed f32xbf16", relLimit: 5e-4, absLimit: 2e-3)

        let f32Fix = try Apple9Q4TestHelpers.makeFixture(outputs: 33, columns: 128, dtype: .float32, seed: 17955)
        let xBF16 = xF32.asType(.bfloat16)
        let stockBF16xF32 = MLX.quantizedMM(xBF16, f32Fix.weights, scales: f32Fix.scales, biases: f32Fix.biases, transpose: true, groupSize: 64, bits: 4, mode: .affine)
        let (actualBF16xF32, telB) = Apple9Q4SGMatrixKernel.withTelemetryScope {
            Apple9Q4SGMatrixKernel.matmul(xBF16, weights: f32Fix.weights, scales: f32Fix.scales, biases: f32Fix.biases)
        }
        #expect(actualBF16xF32.dtype == .float32)
        Apple9Q4TestHelpers.checkStockParity(actual: actualBF16xF32, reference: stockBF16xF32, label: "mixed bf16xf32", relLimit: 2e-2, absLimit: 5e-2)
        if Device.defaultDevice() == .gpu && Apple9Q4SGMatrixKernel.isApple9OrNewer() {
            #expect(telA.fp32Hits == 1 && telA.fallbackHits == 0)
            #expect(telB.bf16Hits == 1 && telB.fallbackHits == 0)
        }
    }

    @Test("CPU/non-Apple9/unsupported fallbacks, empty batches, and TaskLocal scope isolation behave deterministically")
    func fallbacksAndTelemetryIsolation() async throws {
        let bf16Fix = try Apple9Q4TestHelpers.makeFixture(outputs: 33, columns: 128, dtype: .bfloat16, seed: 17960)
        let xF32 = MLXRandom.normal([3, 128], key: MLXRandom.key(17961))
        let xBF16 = xF32.asType(.bfloat16)
        let stockRef = MLX.quantizedMM(xBF16, bf16Fix.weights, scales: bf16Fix.scales, biases: bf16Fix.biases, transpose: true, groupSize: 64, bits: 4, mode: .affine)

        let cpuReg = NativeKernelStatusRegistry()
        let (cpuOut, cpuTel) = Apple9Q4SGMatrixKernel.withTelemetryScope(registry: cpuReg) {
            Device.withDefaultDevice(.cpu) {
                Apple9Q4SGMatrixKernel.matmul(xBF16, weights: bf16Fix.weights, scales: bf16Fix.scales, biases: bf16Fix.biases)
            }
        }
        #expect(cpuTel.fallbackHits == 1 && cpuTel.totalHits == 0 && cpuTel.lastFallbackReason == "cpu_device")
        #expect(cpuReg.snapshot().kernels.first { $0.name == Apple9Q4SGMatrixKernel.kernelName }?.fallbackCount == 1)
        Apple9Q4TestHelpers.checkStockParity(actual: cpuOut, reference: stockRef, label: "cpu fallback", relLimit: 2e-2, absLimit: 5e-2)

        let (noA9Out, noA9Tel) = Apple9Q4SGMatrixKernel.withTelemetryScope {
            Apple9Q4SGMatrixKernel.$forceApple9Override.withValue(false) {
                Apple9Q4SGMatrixKernel.matmul(xBF16, weights: bf16Fix.weights, scales: bf16Fix.scales, biases: bf16Fix.biases)
            }
        }
        #expect(noA9Tel.fallbackHits == 1 && noA9Tel.totalHits == 0)
        Apple9Q4TestHelpers.checkStockParity(actual: noA9Out, reference: stockRef, label: "non-apple9 fallback", relLimit: 2e-2, absLimit: 5e-2)

        let (_, fp16Tel) = Apple9Q4SGMatrixKernel.withTelemetryScope {
            Apple9Q4SGMatrixKernel.matmul(xF32.asType(.float16), weights: bf16Fix.weights, scales: bf16Fix.scales, biases: bf16Fix.biases)
        }
        #expect(fp16Tel.fallbackHits == 1 && fp16Tel.totalHits == 0)

        let (_, rows9Tel) = Apple9Q4SGMatrixKernel.withTelemetryScope {
            Apple9Q4SGMatrixKernel.matmul(MLXRandom.normal([9, 128], key: MLXRandom.key(17952)).asType(.bfloat16), weights: bf16Fix.weights, scales: bf16Fix.scales, biases: bf16Fix.biases)
        }
        #expect(rows9Tel.fallbackHits == 1 && rows9Tel.totalHits == 0)

        let (_, disabledTel) = Apple9Q4SGMatrixKernel.withTelemetryScope {
            Apple9Q4SGMatrixKernel.matmul(xBF16, weights: bf16Fix.weights, scales: bf16Fix.scales, biases: bf16Fix.biases, useMetal: false)
        }
        #expect(disabledTel.fallbackHits == 1 && disabledTel.lastFallbackReason == "metal_disabled")

        let (emptyOut, emptyTel) = Apple9Q4SGMatrixKernel.withTelemetryScope {
            Apple9Q4SGMatrixKernel.matmul(MLXArray.zeros([0, 128], dtype: .bfloat16), weights: bf16Fix.weights, scales: bf16Fix.scales, biases: bf16Fix.biases)
        }
        #expect(emptyOut.shape == [0, 33] && emptyTel.fallbackHits == 1)

        let (_, scopeA) = await Apple9Q4SGMatrixKernel.withTelemetryScope {
            await Task.yield()
            _ = Apple9Q4SGMatrixKernel.matmul(xBF16, weights: bf16Fix.weights, scales: bf16Fix.scales, biases: bf16Fix.biases)
        }
        let (_, scopeB) = await Apple9Q4SGMatrixKernel.withTelemetryScope {
            await Task.yield()
            return 1
        }
        #expect(scopeB == Apple9Q4SGMatrixTelemetry())
        if Device.defaultDevice() == .gpu && Apple9Q4SGMatrixKernel.isApple9OrNewer() {
            #expect(scopeA.bf16Hits == 1)
        }
    }
}

@Suite("Apple9Q4SGMatrixKernel end-to-end TinyModel and multi-layer affine Q4 parity (#1790, #228)", .serialized)
struct Apple9Q4SGMatrixEndToEndTests {
    @Test("Multi-layer affine Q4 linear stack with additive bias preserves exact parity against stock QuantizedLinear")
    func multiLayerBiasedAffineQ4Parity() throws {
        let dims = [(64, 128), (128, 192), (192, 33)]
        var stockLayers: [QuantizedLinear] = []
        var fastLayers: [Apple9Q4SGMatrixLinear] = []
        for (idx, (inDim, outDim)) in dims.enumerated() {
            let denseW = (MLXRandom.normal([outDim, inDim], key: MLXRandom.key(UInt64(18000 + idx))) * Float(0.08)).asType(.bfloat16)
            let additiveBias = (MLXRandom.normal([outDim], key: MLXRandom.key(UInt64(18100 + idx))) * Float(0.05)).asType(.bfloat16)
            let base = QuantizedLinear(weight: denseW, bias: additiveBias, groupSize: 64, bits: 4, mode: .affine)
            base.train(false)
            stockLayers.append(base)
            fastLayers.append(Apple9Q4SGMatrixLinear(replacing: base))
        }
        let x = MLXRandom.normal([1, 4, 64], key: MLXRandom.key(18200)).asType(.bfloat16)
        var refHidden = x
        for (idx, layer) in stockLayers.enumerated() {
            refHidden = layer(refHidden)
            if idx < stockLayers.count - 1 { refHidden = silu(refHidden) }
        }
        let registry = NativeKernelStatusRegistry()
        let (fastHidden, tel) = Apple9Q4SGMatrixKernel.withTelemetryScope(registry: registry) {
            var h = x
            for (idx, layer) in fastLayers.enumerated() {
                h = layer(h)
                if idx < fastLayers.count - 1 { h = silu(h) }
            }
            return h
        }
        Apple9Q4TestHelpers.checkStockParity(actual: fastHidden, reference: refHidden, label: "3-layer biased Q4 stack", relLimit: 2e-2, absLimit: 5e-2)
        if Device.defaultDevice() == .gpu && Apple9Q4SGMatrixKernel.isApple9OrNewer() {
            #expect(tel.bf16Hits == 3 && tel.fallbackHits == 0)
            let entry = try #require(registry.snapshot().kernels.first { $0.name == Apple9Q4SGMatrixKernel.kernelName })
            #expect(entry.hitCount == 3 && entry.uses64BitOffsets && entry.fallbackCount == 0)
        }
    }

    @Test("Non-eligible AffineQuantizedWeights (groupSize=32 or bits=8) fall back cleanly via Apple9Q4SGMatrixKernel.linear")
    func nonEligibleAffineConfigsFallBackToStock() throws {
        let dense = (MLXRandom.normal([24, 128], key: MLXRandom.key(18300)) * Float(0.08)).asType(.bfloat16)
        let x = MLXRandom.normal([2, 128], key: MLXRandom.key(18301)).asType(.bfloat16)
        for (gs, bits) in [(32, 4), (64, 8)] {
            let (w, s, rawB) = MLX.quantized(dense, groupSize: gs, bits: bits, mode: .affine)
            let b = try #require(rawB)
            let weights = AffineQuantizedWeights(weight: w, scales: s, biases: b, groupSize: gs, bits: bits)
            let stock = MLX.quantizedMM(x, w, scales: s, biases: b, transpose: true, groupSize: gs, bits: bits, mode: .affine)
            let (actual, tel) = Apple9Q4SGMatrixKernel.withTelemetryScope {
                Apple9Q4SGMatrixKernel.linear(x, weights: weights)
            }
            #expect(tel.fallbackHits == 1 && tel.totalHits == 0 && tel.lastFallbackReason == "ineligible_quant_config")
            Apple9Q4TestHelpers.checkStockParity(actual: actual, reference: stock, label: "fallback gs=\(gs) bits=\(bits)", relLimit: 2e-2, absLimit: 5e-2)
        }
    }

    @Test(
        "TinyModel.make(.qwen3) quantized to affine 4-bit group_size=64 matches stock logits and greedy tokens end-to-end (#228)",
        arguments: [DType.bfloat16, .float32]
    )
    func tinyModelQwen3EndToEndParity(dtype: DType) throws {
        let model = try #require(try TinyModel.make(.qwen3) as? Qwen3Model)
        model.update(parameters: model.parameters().mapValues { $0.dtype.isFloatingPoint ? $0.asType(dtype) : $0 })
        MLXNN.quantize(model: model, groupSize: 64, bits: 4, mode: .affine) { _, module in
            (module as? Linear)?.weight.dim(-1).isMultiple(of: 64) ?? false
        }
        model.train(false)
        eval(model)

        let prompt: [Int32] = [5, 19, 42, 77, 13, 64]
        let promptArr = MLXArray(prompt).reshaped(1, prompt.count)
        let refLogits = model(promptArr, cache: nil)
        let params = GenerateParameters(maxTokens: 8, temperature: 0)
        let refTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model, parameters: params))
        eval(refLogits)

        let installed = Apple9Q4SGMatrixKernel.install(in: model)
        #expect(installed >= 29)
        eval(model)

        let registry = NativeKernelStatusRegistry()
        let (result, tel) = try Apple9Q4SGMatrixKernel.withTelemetryScope(registry: registry) {
            let logits = model(promptArr, cache: nil)
            let tokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model, parameters: params))
            return (logits, tokens)
        }
        let relLimit: Float = dtype == .bfloat16 ? 2e-2 : 5e-4
        let absLimit: Float = dtype == .bfloat16 ? 5e-2 : 2e-3
        Apple9Q4TestHelpers.checkStockParity(actual: result.0, reference: refLogits, label: "TinyModel qwen3 \(dtype)", relLimit: relLimit, absLimit: absLimit)
        #expect(result.1 == refTokens)
        if Device.defaultDevice() == .gpu && Apple9Q4SGMatrixKernel.isApple9OrNewer() {
            #expect(tel.totalHits > 0 && tel.fallbackHits == 0)
            #expect(dtype == .bfloat16 ? tel.bf16Hits > 0 : tel.fp32Hits > 0)
            let entry = try #require(registry.snapshot().kernels.first { $0.name == Apple9Q4SGMatrixKernel.kernelName })
            #expect(entry.uses64BitOffsets && entry.hitCount == tel.totalHits && entry.fallbackCount == 0)
        }
    }
}

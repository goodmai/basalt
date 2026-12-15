import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum LAMQTestOracle {
    static func randomUInt32Words(count: Int, seed: UInt64) -> [UInt32] {
        var state = seed ^ 0x9E37_79B9_7F4A_7C15
        return (0 ..< count).map { _ in
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= (z >> 31)
            return UInt32(truncatingIfNeeded: z)
        }
    }

    static func relativeError(_ actual: MLXArray, _ reference: MLXArray) -> Float {
        let num = abs(actual.asType(.float32) - reference.asType(.float32)).max()
        let den = maximum(Float(1e-5), abs(reference.asType(.float32)).max())
        let ratio = num / den
        eval(ratio)
        return ratio.item(Float.self)
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func tolerance(for dtype: DType) -> Float {
        switch dtype {
        case .float32: 1e-4
        case .float16: 3e-3
        default: 1.5e-2
        }
    }

    static func swapLinears(
        in model: Module,
        transform: (String, Linear) throws -> Module
    ) throws {
        var replacements: [(String, Module)] = []
        for (path, module) in model.leafModules().flattened() {
            if let linear = module as? Linear, type(of: module) == Linear.self {
                replacements.append((path, try transform(path, linear)))
            }
        }
        model.update(modules: ModuleChildren.unflattened(replacements))
        model.invalidateCompiledTraces()
    }
}

@Suite("Sylvester x Paley Kronecker RHT factorization, CPU oracle, and round-trip orthogonality")
struct SylvesterPaleyRHTTests {
    @Test("Factorizes power-of-two and Paley non-power-of-two widths without zero padding",
          arguments: [2, 4, 8, 12, 20, 24, 28, 48, 64, 80, 192, 256, 384, 512, 640, 768, 1152, 1280, 2304, 2560, 3072, 5120])
    func factorizationCoversArbitraryWidths(dimension: Int) throws {
        let fact = try #require(SylvesterPaleyRHTCore.factorize(dimension))
        #expect(fact.dimension == dimension)
        #expect(fact.aDim * fact.bDim == dimension)
        if let q = fact.paleyPrime {
            #expect(SylvesterPaleyRHTCore.isPrime(q))
            #expect(!fact.isPowerOfTwo)
        } else {
            #expect(fact.isPowerOfTwo)
        }
        let signs = SylvesterPaleyRHTCore.generateSigns(dimension: dimension, seed: UInt64(dimension))
        let input = (0 ..< dimension).map { Float(($0 % 11) - 5) * 0.25 }
        let fwd = SylvesterPaleyRHTCore.cpuForward(input, rows: 1, factorization: fact, signs: signs)
        let inv = SylvesterPaleyRHTCore.cpuInverse(fwd, rows: 1, factorization: fact, signs: signs)
        let maxErr = zip(input, inv).map { abs($0 - $1) }.max() ?? 1
        #expect(maxErr < 1e-4)
    }

    @Test("MLX RHT forward/inverse matches CPU oracle and satisfies RHT(RHT^T(x)) == x",
          arguments: [256, 512, 640, 768, 1280, 2560, 3072, 5120])
    func mlxForwardInverseParityAndRoundtrip(dimension: Int) throws {
        let factors = try #require(SylvesterPaleyRHT.factors(dimension: dimension, seed: 1384))
        let x = withRandomState(MLXRandom.RandomState(seed: UInt64(dimension) + 7)) {
            MLXRandom.normal([3, dimension])
        }
        eval(x)
        let hostIn = x.asArray(Float.self)
        let signsHost = factors.signs.asArray(Float.self)
        let cpuFwd = SylvesterPaleyRHTCore.cpuForward(
            hostIn, rows: 3, factorization: factors.factorization, signs: signsHost)
        let mlxFwd = SylvesterPaleyRHT.forward(x, factors: factors)
        let mlxInv = SylvesterPaleyRHT.inverse(mlxFwd, factors: factors)
        let mlxRev = SylvesterPaleyRHT.forward(SylvesterPaleyRHT.inverse(x, factors: factors), factors: factors)
        eval(mlxFwd, mlxInv, mlxRev)

        let cpuDiff = zip(cpuFwd, mlxFwd.asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
        #expect(cpuDiff < 2e-3)
        #expect(LAMQTestOracle.relativeError(mlxInv, x) < 2e-3)
        #expect(LAMQTestOracle.relativeError(mlxRev, x) < 2e-3)

        let inNorm = sqrt((x * x).sum(axis: -1))
        let outNorm = sqrt((mlxFwd * mlxFwd).sum(axis: -1))
        #expect(LAMQTestOracle.relativeError(outNorm, inNorm) < 2e-3)
    }

    @Test("RHT handles float16, bfloat16, float64 CPU fallback, 1D/3D shapes, bias, and empty tensors")
    func dtypesAndEdgeShapes() throws {
        let factors = try #require(SylvesterPaleyRHT.factors(dimension: 640, seed: 42))
        for dtype in [DType.float16, .bfloat16, .float64] {
            let dev = dtype == .float64 ? Device.cpu : Device.defaultDevice()
            let (x, bias, expected) = Device.withDefaultDevice(dev) {
                let xArr = withRandomState(MLXRandom.RandomState(seed: 99)) {
                    MLXRandom.normal([2, 3, 640])
                }.asType(dtype)
                let bArr = MLXArray((0 ..< 640).map { Float($0 % 7) * 0.1 }).asType(dtype)
                return (xArr, bArr, xArr + bArr)
            }
            let y = SylvesterPaleyRHT.forward(x, factors: factors)
            let back = SylvesterPaleyRHT.inverse(y, factors: factors, bias: bias)
            let expectedDType: DType = dtype == .float64 ? .float32 : dtype
            #expect(y.shape == x.shape && back.shape == x.shape && back.dtype == expectedDType)
            let err = Device.withDefaultDevice(dev) {
                LAMQTestOracle.relativeError(back, expected)
            }
            #expect(err < (dtype == .bfloat16 ? 2e-2 : 5e-3))
        }
        let empty = MLXArray.zeros([0, 640], dtype: .float32)
        #expect(SylvesterPaleyRHT.forward(empty, factors: factors).shape == [0, 640])
    }
}

@Suite("TrellisSRAMMetalKernels 4KB/8KB SRAM LUT trellis and Lloyd-Max parity", .serialized)
struct TrellisSRAMMetalKernelsTests {
    @Test("4KB (ht1..ht3) and 8KB (rtr1..rtr4) SRAM decode, qmv, and batched matmul match FP32 reference across widths",
          arguments: LAMQFormat.trellisFormats, [256, 640])
    func trellisFormatsMatchFP32Reference(format: LAMQFormat, inFeatures: Int) throws {
        try assertTrellisFormatParity(format: format, inFeatures: inFeatures, dtypes: [.float32, .float16, .bfloat16])
    }

    @Test("4KB/8KB SRAM trellis parity across 512, 768, and 1280 widths",
          arguments: [LAMQFormat.ht2, .rtr4], [512, 768, 1280])
    func trellisAdditionalWidthsParity(format: LAMQFormat, inFeatures: Int) throws {
        try assertTrellisFormatParity(format: format, inFeatures: inFeatures, dtypes: [.float16])
    }

    private func assertTrellisFormatParity(format: LAMQFormat, inFeatures: Int, dtypes: [DType]) throws {
        let expectedBytes = format.hashMultiplier != 0 ? 4096 : 8192
        #expect(format.sramBytes == expectedBytes)
        if format.hashMultiplier != 0 {
            #expect(format.hashMultiplier == 0x9E37_79B1)
        }
        let outFeatures = 37
        let wpr = (inFeatures * format.bitsPerWeight) / 32
        let words = LAMQTestOracle.randomUInt32Words(
            count: outFeatures * wpr, seed: UInt64(inFeatures * 31 + format.bitsPerWeight * 7 + format.groupSize))
        let codes = MLXArray(words, [outFeatures, wpr])
        let scales = MLXArray((0 ..< outFeatures).map { Float(0.02 + 0.005 * Double($0 % 9)) }).asType(.float16)
        let lut = LAMQCodebook.defaultEMeansLUT(format: format, seed: 1384)
        eval(codes, scales, lut)

        let cpuW = TrellisSRAMMetalKernels.cpuDequantizeTrellis(
            codes: codes, scales: scales, lut: lut, format: format, inFeatures: inFeatures, dtype: .float32)
        let gpuW = TrellisSRAMMetalKernels.dequantizeTrellis(
            codes: codes, scales: scales, lut: lut, format: format, inFeatures: inFeatures, dtype: .float32)
        #expect(LAMQTestOracle.maxAbsDiff(gpuW, cpuW) < 1e-5)

        for dtype in dtypes {
            let tol = LAMQTestOracle.tolerance(for: dtype)
            for rows in [1, 4, 9, 37] {
                let x = withRandomState(MLXRandom.RandomState(seed: UInt64(rows * 13 + inFeatures))) {
                    MLXRandom.normal([rows, inFeatures])
                }.asType(dtype)
                let ref = matmul(x.asType(.float32), cpuW.T)
                let got = rows == 1
                    ? TrellisSRAMMetalKernels.trellisMatvec(x, codes: codes, scales: scales, lut: lut, format: format)
                    : TrellisSRAMMetalKernels.trellisMatmul(x, codes: codes, scales: scales, lut: lut, format: format)
                #expect(got.shape == [rows, outFeatures] && got.dtype == dtype)
                #expect(LAMQTestOracle.relativeError(got, ref) < tol)
            }
        }
    }

    @Test("Lloyd-Max lm4..lm8 packing, SRAM decode, qmv, and matmul match FP32 reference across widths",
          arguments: LAMQFormat.lloydMaxFormats, [256, 640])
    func lloydMaxFormatsMatchFP32Reference(format: LAMQFormat, inFeatures: Int) throws {
        try assertLloydMaxParity(format: format, inFeatures: inFeatures, dtypes: [.float32, .float16, .bfloat16])
    }

    @Test("Lloyd-Max SRAM parity across 512, 768, and 1280 widths",
          arguments: [LAMQFormat.lm6, .lm8], [512, 768, 1280])
    func lloydMaxAdditionalWidthsParity(format: LAMQFormat, inFeatures: Int) throws {
        try assertLloydMaxParity(format: format, inFeatures: inFeatures, dtypes: [.float16])
    }

    private func assertLloydMaxParity(format: LAMQFormat, inFeatures: Int, dtypes: [DType]) throws {
        let bits = format.bitsPerWeight
        let outFeatures = 29
        let levels = MLXArray(LAMQCodebook.defaultLloydMaxLevels(bits: bits))
        let rawIndices = MLXArray(
            (0 ..< (outFeatures * inFeatures)).map { UInt8(($0 * 17 + $0 / inFeatures) % (1 << bits)) },
            [outFeatures, inFeatures])
        let packed = TrellisSRAMMetalKernels.packLloydMaxCodes(rawIndices, bits: bits)
        let unpacked = TrellisSRAMMetalKernels.unpackLloydMaxCodes(packed, bits: bits, inFeatures: inFeatures)
        eval(rawIndices, packed, unpacked, levels)
        #expect(unpacked.asArray(UInt8.self) == rawIndices.asArray(UInt8.self))

        let scales = MLXArray((0 ..< outFeatures).map { Float(0.03 + 0.01 * Double($0 % 5)) }).asType(.float16)
        let cpuW = TrellisSRAMMetalKernels.cpuDequantizeLloydMax(
            codes: packed, scales: scales, levels: levels, bits: bits, inFeatures: inFeatures, dtype: .float32)
        let gpuW = TrellisSRAMMetalKernels.dequantizeLloydMax(
            codes: packed, scales: scales, levels: levels, bits: bits, inFeatures: inFeatures, dtype: .float32)
        #expect(LAMQTestOracle.maxAbsDiff(gpuW, cpuW) < 1e-5)

        for dtype in dtypes {
            let tol = LAMQTestOracle.tolerance(for: dtype)
            for rows in [1, 3, 8, 35] {
                let x = withRandomState(MLXRandom.RandomState(seed: UInt64(rows * 19 + inFeatures + bits))) {
                    MLXRandom.normal([rows, inFeatures])
                }.asType(dtype)
                let ref = matmul(x.asType(.float32), cpuW.T)
                let got = rows == 1
                    ? TrellisSRAMMetalKernels.lloydMaxMatvec(x, codes: packed, scales: scales, levels: levels, bits: bits)
                    : TrellisSRAMMetalKernels.lloydMaxMatmul(x, codes: packed, scales: scales, levels: levels, bits: bits)
                #expect(got.shape == [rows, outFeatures] && got.dtype == dtype)
                #expect(LAMQTestOracle.relativeError(got, ref) < tol)
            }
        }
    }

    @Test("Adversarial DJ-12 (<8-element scales), odd rows, non-contiguous slices, zero rows, and CPU fallback")
    func adversarialConstantBufferAndEdgeCases() throws {
        let inFeatures = 640
        for format in [LAMQFormat.ht2, .rtr3, .lm6] {
            let bits = format.bitsPerWeight
            for outFeatures in [1, 3, 7, 17, 65] {
                let scales = MLXArray((0 ..< outFeatures).map { Float(0.05 + 0.02 * Double($0)) }).asType(.float16)
                let xBase = withRandomState(MLXRandom.RandomState(seed: UInt64(outFeatures * 7))) {
                    MLXRandom.normal([2, inFeatures + 16])
                }.asType(.float16)
                let xSliced = xBase[0..., 0 ..< inFeatures]
                let xZero = MLXArray.zeros([1, inFeatures], dtype: .float16)

                if format.isTrellis {
                    let wpr = (inFeatures * bits) / 32
                    let codes = MLXArray(LAMQTestOracle.randomUInt32Words(count: outFeatures * wpr, seed: 55), [outFeatures, wpr])
                    let lut = LAMQCodebook.defaultEMeansLUT(format: format, seed: 55)
                    let gpuW = TrellisSRAMMetalKernels.dequantizeTrellis(
                        codes: codes, scales: scales, lut: lut, format: format, inFeatures: inFeatures, dtype: .float32)
                    let cpuW = Device.withDefaultDevice(.cpu) {
                        TrellisSRAMMetalKernels.dequantizeTrellis(
                            codes: codes, scales: scales, lut: lut, format: format, inFeatures: inFeatures, dtype: .float32)
                    }
                    #expect(LAMQTestOracle.maxAbsDiff(gpuW, cpuW) < 1e-5)
                    let ySliced = TrellisSRAMMetalKernels.trellisMatmul(
                        xSliced, codes: codes, scales: scales, lut: lut, format: format)
                    #expect(LAMQTestOracle.relativeError(ySliced, matmul(xSliced.asType(.float32), cpuW.T)) < 3e-3)
                    let yZero = TrellisSRAMMetalKernels.trellisMatvec(
                        xZero, codes: codes, scales: scales, lut: lut, format: format)
                    eval(yZero)
                    #expect(yZero.asArray(Float.self).allSatisfy { $0 == 0 && $0.isFinite })
                } else {
                    let levels = MLXArray(LAMQCodebook.defaultLloydMaxLevels(bits: bits))
                    let idx = MLXArray([UInt8](repeating: 3, count: outFeatures * inFeatures), [outFeatures, inFeatures])
                    let codes = TrellisSRAMMetalKernels.packLloydMaxCodes(idx, bits: bits)
                    let gpuW = TrellisSRAMMetalKernels.dequantizeLloydMax(
                        codes: codes, scales: scales, levels: levels, bits: bits, inFeatures: inFeatures, dtype: .float32)
                    let cpuW = Device.withDefaultDevice(.cpu) {
                        TrellisSRAMMetalKernels.dequantizeLloydMax(
                            codes: codes, scales: scales, levels: levels, bits: bits, inFeatures: inFeatures, dtype: .float32)
                    }
                    #expect(LAMQTestOracle.maxAbsDiff(gpuW, cpuW) < 1e-5)
                    let ySliced = TrellisSRAMMetalKernels.lloydMaxMatmul(
                        xSliced, codes: codes, scales: scales, levels: levels, bits: bits)
                    #expect(LAMQTestOracle.relativeError(ySliced, matmul(xSliced.asType(.float32), cpuW.T)) < 3e-3)
                }
            }
        }
    }
}

@Suite("LAMQTrellisLinear & #228 TinyModel Metal-vs-FP32 reference parity", .serialized)
struct LAMQTrellisLinearParityTests {
    @Test("LAMQTrellisLinear Metal matches FP32 dequantized reference across power-of-two and non-power-of-two widths",
          arguments: [LAMQFormat.ht1, .ht2, .ht3, .rtr1, .rtr4, .lm4, .lm6, .lm8], [256, 640])
    func linearParityAcrossWidthsAndFormats(format: LAMQFormat, width: Int) throws {
        try assertLinearParity(format: format, width: width)
    }

    @Test("LAMQTrellisLinear Metal matches FP32 reference on 512, 768, and 1280 widths",
          arguments: [LAMQFormat.ht2, .rtr4, .lm6], [512, 768, 1280])
    func linearParityWideWidths(format: LAMQFormat, width: Int) throws {
        try assertLinearParity(format: format, width: width)
    }

    private func assertLinearParity(format: LAMQFormat, width: Int) throws {
        let outFeatures = width == 256 ? 16 : 32
        let bias = MLXArray((0 ..< outFeatures).map { Float($0) * 0.01 - 0.15 })
        let outRot = (format == .ht2 || format == .rtr4)
        let layer: LAMQTrellisLinear
        if width == 256 {
            let weight = withRandomState(MLXRandom.RandomState(seed: UInt64(width + format.bitsPerWeight))) {
                MLXRandom.normal([outFeatures, width]) * Float(0.05)
            }
            layer = LAMQTrellisLinear.quantize(weight: weight, bias: bias, format: format, seed: 1384, outRot: outRot)
        } else {
            layer = try makePackedLinear(format: format, outFeatures: outFeatures, width: width, bias: bias, outRot: outRot)
        }
        let wFP32 = layer.decodedWeight(dtype: .float32)
        eval(wFP32)

        for batchRows in [1, 4, 16] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(batchRows * 29 + width))) {
                MLXRandom.normal([batchRows, width])
            }.asType(.float16)
            let metalY = layer(x)
            layer.useMetalKernel = false
            let fallbackY = layer(x)
            layer.useMetalKernel = true
            let fp32Ref = (matmul(x.asType(.float32), wFP32.T) + bias.asType(.float32))
            eval(metalY, fallbackY, fp32Ref)

            #expect(metalY.shape == [batchRows, outFeatures] && metalY.dtype == .float16)
            #expect(LAMQTestOracle.relativeError(metalY, fp32Ref) < 5e-3)
            #expect(LAMQTestOracle.relativeError(metalY, fallbackY) < 5e-3)
        }
    }

    private func makePackedLinear(
        format: LAMQFormat,
        outFeatures: Int,
        width: Int,
        bias: MLXArray?,
        outRot: Bool
    ) throws -> LAMQTrellisLinear {
        let inFact = try #require(SylvesterPaleyRHT.factors(dimension: width, seed: 1384))
        let outFact = outRot ? SylvesterPaleyRHT.factors(dimension: outFeatures, seed: 228) : nil
        if outRot {
            #expect(outFact != nil)
        }
        let bits = format.bitsPerWeight
        let scales = MLXArray((0 ..< outFeatures).map { Float(0.02 + 0.004 * Double($0 % 7)) }).asType(.float16)
        let lut: MLXArray
        let codes: MLXArray
        if format.isTrellis {
            let wpr = (width * bits) / 32
            codes = MLXArray(LAMQTestOracle.randomUInt32Words(count: outFeatures * wpr, seed: UInt64(width + bits)), [outFeatures, wpr])
            lut = LAMQCodebook.defaultEMeansLUT(format: format, seed: 1384)
        } else {
            let idx = MLXArray((0 ..< (outFeatures * width)).map { UInt8(($0 * 13 + $0 / width) % (1 << bits)) }, [outFeatures, width])
            codes = TrellisSRAMMetalKernels.packLloydMaxCodes(idx, bits: bits)
            lut = MLXArray(LAMQCodebook.defaultLloydMaxLevels(bits: bits))
        }
        let spec = LAMQTrellisLayerSpec(
            format: format, inFeatures: width, outFeatures: outFeatures,
            signsIn: inFact.signs, signsOut: outFact?.signs)
        return LAMQTrellisLinear(packed: LAMQTrellisPackedWeights(codes: codes, scales: scales, lut: lut, bias: bias), spec: spec)
    }

    @Test("LAMQTrellisLinear update(parameters:) refreshes cached RHT sign factors")
    func updateParametersRefreshesSigns() throws {
        let layer = LAMQTrellisLinear.quantize(
            weight: MLXRandom.normal([32, 256]), format: .rtr4, seed: 7, outRot: true)
        let newIn = MLXArray([Float](repeating: -1.0, count: 256))
        try layer.update(parameters: ModuleParameters.unflattened(["signs_in": newIn]), verify: .noUnusedKeys)
        eval(layer.inFactors.signs)
        #expect(LAMQTestOracle.maxAbsDiff(layer.inFactors.signs, newIn) == 0)
    }

    @Test("TinyModel(.qwen3Small) with LAMQTrellisLinear layers matches FP32 dequantized model logits and greedy tokens (#228)",
          arguments: [LAMQFormat.ht2, .ht3, .rtr2, .rtr4, .lm4, .lm6, .lm8])
    func tinyModelQwen3Parity(format: LAMQFormat) throws {
        let quantizedModel = try TinyModel.make(.qwen3Small)
        var capturedWeights: [String: (weight: MLXArray, bias: MLXArray?)] = [:]
        try LAMQTestOracle.swapLinears(in: quantizedModel) { path, linear in
            if path == "lm_head" { return linear }
            let layer: LAMQTrellisLinear
            if format == .rtr4 || format.isLloydMax {
                layer = LAMQTrellisLinear.quantize(linear, format: format, seed: 228, outRot: true)
            } else {
                layer = try makePackedLinear(
                    format: format,
                    outFeatures: linear.weight.dim(0),
                    width: linear.weight.dim(1),
                    bias: linear.bias,
                    outRot: true)
            }
            capturedWeights[path] = (layer.decodedWeight(dtype: .float32), layer.bias)
            return layer
        }
        quantizedModel.train(false)

        let refModel = try TinyModel.make(.qwen3Small)
        try LAMQTestOracle.swapLinears(in: refModel) { path, linear in
            guard let pair = capturedWeights[path] else { return linear }
            return Linear(weight: pair.weight, bias: pair.bias)
        }
        refModel.train(false)

        let prompt = MLXArray([Int32(3), 17, 42, 9])[.newAxis]
        let qPrefill = quantizedModel(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
        let rPrefill = refModel(LMInput.Text(tokens: prompt), cache: nil, state: nil).logits.asType(.float32)
        eval(qPrefill, rPrefill)
        #expect(LAMQTestOracle.maxAbsDiff(qPrefill, rPrefill) < 5e-2)
        #expect(argMax(qPrefill, axis: -1).asArray(Int32.self) == argMax(rPrefill, axis: -1).asArray(Int32.self))

        let decodeStep = MLXArray([Int32(19)])[.newAxis]
        let qDecode = quantizedModel(LMInput.Text(tokens: decodeStep), cache: nil, state: nil).logits.asType(.float32)
        let rDecode = refModel(LMInput.Text(tokens: decodeStep), cache: nil, state: nil).logits.asType(.float32)
        eval(qDecode, rDecode)
        #expect(LAMQTestOracle.maxAbsDiff(qDecode, rDecode) < 5e-2)
        #expect(argMax(qDecode, axis: -1).asArray(Int32.self) == argMax(rDecode, axis: -1).asArray(Int32.self))
    }
}

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class W58D5MockLoRA: Module, LoRALayer {
    var loraEnabled: Bool = true
    @ParameterInfo(key: "lora_a") var loraA: MLXArray
    @ParameterInfo(key: "lora_b") var loraB: MLXArray
    let base: Module

    init(wrapping base: Module, inDim: Int, outDim: Int, bScale: Float) {
        self.base = base
        self._loraA.wrappedValue = MLXRandom.normal([inDim, 4], dtype: .float32, key: MLXRandom.key(71)) * 0.05
        self._loraB.wrappedValue = MLXRandom.normal([4, outDim], dtype: .float32, key: MLXRandom.key(72)) * bScale
        super.init()
    }

    func fused() -> Module { base }
    func reverted() -> Module { base }
}

@Suite("W58 D5 MACaQ and Quantization Defect Regressions", .serialized)
struct W58D5MACaQQuantDefectTests {
    private static func makeFloat64(_ values: [Double], shape: [Int]) -> MLXArray {
        Device.withDefaultDevice(.cpu) {
            let arr = MLXArray(values, shape)
            eval(arr)
            return arr
        }
    }

    private static func makeTFQ6SwitchBuffers(
        experts: Int,
        dim: Int = 128,
        rateX2: Int = 6,
        seed: UInt64
    ) throws -> TFQ6SwitchBuffers {
        let weight = MLXRandom.normal([experts, dim, dim], key: MLXRandom.key(seed)) * 0.1
        var allW: [MLXArray] = []
        var allS: [MLXArray] = []
        for e in 0 ..< experts {
            let enc = try TFQ6EncoderMetal.encodeMatrix(
                weight[e].asType(.float16), rateX2: rateX2, equilibrate: false, polishSteps: 1, randomizeSigns: false)
            allW.append(enc.words)
            allS.append(enc.scales)
        }
        let params = TFQ6LayerParams(
            padded: .init(dim, dim), orig: .init(dim, dim), fixedRateX2: rateX2, flags: .none)
        return TFQ6SwitchBuffers(
            words: stacked(allW, axis: 0).reshaped(-1),
            scales: stacked(allS, axis: 0).reshaped(-1),
            rates: MLXArray([UInt8](repeating: UInt8(rateX2), count: experts * (dim / 128))),
            su: nil, sv: nil, params: params)
    }

    @Test("QATAdapterLinear broadcasts MACaQQuantizedLinear rowScale along output rows for non-square forward, VJP, and fused repack")
    func qatAdapterLinearMACaQRowScaleAxis() throws {
        let (outF, inF) = (32, 64)
        let wRot = MLXRandom.normal([outF, inF], dtype: .float32, key: MLXRandom.key(501)) * 0.1
        let packed = MACaQPackedWeights.quantized(wRot, groupSize: 32, bits: 4, mode: .affine, scaleDType: .float32)
        let preScale = MLXArray((0 ..< inF).map { Float(0.8 + 0.01 * Double($0)) }, [inF])
        let rowScale = MLXArray((0 ..< outF).map { Float(0.5 + 0.05 * Double($0)) }, [outF])
        let bias = MLXArray((0 ..< outF).map { Float(0.02 * Double($0)) }, [outF])
        let spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        let mac = MACaQQuantizedLinear(
            packed: packed, bias: bias, preScale: preScale, spec: spec, rowScale: rowScale, activationMode: .fp16)

        let grid = QATGridSpec(kind: .macaqAffine, bits: 4, groupSize: 32, hadamardBlock: 32)
        let mockZero = W58D5MockLoRA(wrapping: mac, inDim: inF, outDim: outF, bScale: 0)
        let qatZero = try #require(QATAdapterLinear(wrapping: mockZero, scale: 8.0, grid: grid))
        let x = MLXRandom.normal([2, inF], dtype: .float32, key: MLXRandom.key(502))

        let yQat = qatZero(x)
        let yBase = mac(x)
        let fusedMod = try #require(qatZero.fused() as? MACaQQuantizedLinear)
        let yFused = fusedMod(x)
        eval(yQat, yBase, yFused)

        #expect(yQat.shape == [2, outF])
        #expect(yFused.shape == [2, outF])
        #expect(fusedMod.rowScale != nil)
        #expect(abs(yQat - yBase).max().item(Float.self) < 0.25)
        #expect(abs(yFused - yBase).max().item(Float.self) < 0.15)

        let mockTrain = W58D5MockLoRA(wrapping: mac, inDim: inF, outDim: outF, bScale: 0.05)
        let qatTrain = try #require(QATAdapterLinear(wrapping: mockTrain, scale: 8.0, grid: grid))
        let (_, grads) = valueAndGrad(model: qatTrain) { mod, arr in
            [mean(mod(arr[0]) * mod(arr[0]))]
        }(qatTrain, [x])
        eval(grads)
        let gB = try #require(Dictionary(uniqueKeysWithValues: grads.flattened())["lora_b"]).asArray(Float.self)
        #expect(gB.allSatisfy { $0.isFinite })
    }

    @Test("StaticW4A8Linear preserves non-affine mode and globalScale, keeps uint8 scales in fallback, and validates float64/complex64 scales safely")
    func staticW4A8PreservesModeGlobalScaleAndFloat64Validation() throws {
        let (outF, inF) = (32, 64)
        let w = MLXRandom.normal([outF, inF], dtype: .bfloat16, key: MLXRandom.key(511)) * 0.25
        let bias = MLXArray((0 ..< outF).map { Float(0.05 * Double($0) - 0.5) }, [outF]).asType(.bfloat16)
        let (wq, scales, rawGS) = WeightConverter.quantizedNVFP4(w)
        let nvBase = QuantizedLinear(
            weight: wq, bias: bias, scales: scales, biases: nil,
            groupSize: 16, bits: 4, mode: .nvfp4, globalScale: rawGS.asType(.float32).reshaped([1]))
        let actScales = MLXArray([Float](repeating: 0.05, count: inF), [inF])
        let staticNV = StaticW4A8Linear(replacing: nvBase, actScales: actScales)
        #expect(staticNV.mode == .nvfp4)
        #expect(staticNV.globalScale != nil)

        let x = MLXRandom.normal([2, inF], dtype: .bfloat16, key: MLXRandom.key(512))
        let yNV = staticNV(x)
        let xHost = x.asType(.float32).asArray(Float.self)
        let qxRef = MLXArray(xHost.map { BasaltMetalSubstrate.cpuFP8E4M3QuantDequant($0, scale: 0.05) }, x.shape)
        let mmRef = MLX.quantizedMM(
            qxRef, wq, scales: scales, biases: nil, transpose: true, groupSize: 16, bits: 4, mode: .nvfp4)
        let yRef = ((mmRef.asType(.float32) * (rawGS.asType(.float32) / Float(448 * 6))).asType(mmRef.dtype) + bias.asType(mmRef.dtype))
            .asType(.bfloat16)
        eval(yNV, yRef)
        #expect(yNV.shape == [2, outF])
        #expect(abs(yNV.asType(.float32) - yRef.asType(.float32)).max().item(Float.self) < 1e-2)

        let mxBase = QuantizedLinear(Linear(weight: w, bias: bias), groupSize: 32, bits: 4, mode: .mxfp4)
        let staticMX = StaticW4A8Linear(replacing: mxBase, actScales: actScales)
        #expect(staticMX.mode == .mxfp4)
        let yMX = staticMX(x)
        eval(yMX)
        #expect(yMX.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })

        let f64Scales = Self.makeFloat64([Double](repeating: 0.05, count: inF), shape: [inF])
        let staticF64 = StaticW4A8Linear(replacing: nvBase, actScales: f64Scales)
        try staticF64.validateActScales()

        let c64Scales = MLXArray([Float](repeating: 0.05, count: inF), [inF]).asType(.complex64)
        let staticC64 = StaticW4A8Linear(replacing: nvBase, actScales: c64Scales)
        #expect(throws: BasaltError.self) { try staticC64.validateActScales() }
    }
}

extension W58D5MACaQQuantDefectTests {
    @Test("BlockFP8Linear, FP8MetalKernels, and UniversalSourceReader.dequantizeHFMXFP8 cast float64 scales on CPU stream and reject complex64")
    func fp8Float64ScaleDowncastOnGPUStream() throws {
        let (rows, cols) = (16, 32)
        let wU8 = MLXArray([UInt8](repeating: 0x38, count: rows * cols), [rows, cols])
        let scaleBlockF64 = Self.makeFloat64([0.5, 0.25], shape: [1, 2])
        let scaleBlockF32 = MLXArray([Float(0.5), 0.25], [1, 2])

        let layerF64 = try BlockFP8Linear(weight: wU8, weightScaleInv: scaleBlockF64, blockM: 16, blockN: 16)
        let layerF32 = try BlockFP8Linear(weight: wU8, weightScaleInv: scaleBlockF32, blockM: 16, blockN: 16)
        #expect(layerF64.weightScaleInv.dtype == .float32)
        let x = MLXRandom.normal([2, cols], dtype: .float32, key: MLXRandom.key(521))
        let y64 = layerF64(x)
        let y32 = layerF32(x)
        eval(y64, y32)
        #expect(abs(y64 - y32).max().item(Float.self) < 1e-4)

        let updatedF64 = Self.makeFloat64([0.75, 0.125], shape: [1, 2])
        try layerF64.update(parameters: ModuleParameters.unflattened([("weight_scale_inv", updatedF64)]), verify: .none)
        #expect(layerF64.weightScaleInv.dtype == .float32)

        let scaleC64 = MLXArray([Float(0.5), 0.25], [1, 2]).asType(.complex64)
        #expect(throws: BasaltError.self) {
            _ = try BlockFP8Linear(weight: wU8, weightScaleInv: scaleC64, blockM: 16, blockN: 16)
        }

        let deqMX64 = try UniversalSourceReader.dequantizeHFMXFP8(wU8, scaleInv: scaleBlockF64, blockSize: (16, 16), dtype: .float32)
        let deqMX32 = try UniversalSourceReader.dequantizeHFMXFP8(wU8, scaleInv: scaleBlockF32, blockSize: (16, 16), dtype: .float32)
        eval(deqMX64, deqMX32)
        #expect(abs(deqMX64 - deqMX32).max().item(Float.self) < 1e-6)

        if Device.defaultDevice() == .gpu {
            let chanF64 = Self.makeFloat64((0 ..< rows).map { 0.1 + 0.01 * Double($0) }, shape: [rows])
            let chanF32 = MLXArray((0 ..< rows).map { Float(0.1 + 0.01 * Double($0)) }, [rows])
            let d64 = try #require(FP8MetalKernels.dequantizeFP8(
                codes: wU8, scales: chanF64, granularity: .perChannel, format: .e4m3fn, outputDType: .float32))
            let d32 = try #require(FP8MetalKernels.dequantizeFP8(
                codes: wU8, scales: chanF32, granularity: .perChannel, format: .e4m3fn, outputDType: .float32))
            let g64 = try #require(FP8MetalKernels.gemvFP8(
                x: x, codes: wU8, scales: chanF64, granularity: .perChannel, format: .e4m3fn))
            let g32 = try #require(FP8MetalKernels.gemvFP8(
                x: x, codes: wU8, scales: chanF32, granularity: .perChannel, format: .e4m3fn))
            eval(d64, d32, g64, g32)
            #expect(abs(d64 - d32).max().item(Float.self) < 1e-5)
            #expect(abs(g64 - g32).max().item(Float.self) < 1e-4)
        }
    }

    @Test("MACaQRefiner vectorCodebookV2 honors config.groupSize 32 for MoE down_proj widths divisible by 32 but not 64")
    func macaqV2HonorsGroupSize32OnWidth32Layers() throws {
        let moe = try TinyModel.make(.qwen3Moe)
        var cfg = MACaQConfig()
        cfg.hadamardBlock = 32
        cfg.groupSize = 32
        cfg.pvPolishSteps = 1
        let cal: [[Int32]] = [[5, 19, 42, 7, 88, 13, 64, 21]]
        let (summary, manifest) = try MACaQRefiner.quantizeModel(
            moe, targetMode: .vectorCodebookV2(layout: .singleU8), calibrationTokenBatches: cal, config: cfg)

        #expect(summary.refinedLayers > 0)
        let downProjSpecs = manifest.filter { $0.key.hasSuffix(".down_proj") }
        #expect(!downProjSpecs.isEmpty)
        for (_, spec) in manifest {
            #expect(spec.groupSize == 32)
            #expect(spec.vqLayout == .singleU8)
        }
        moe.train(false)
        let logits = moe(MLXArray([Int32(5), 19, 42, 7])[.newAxis], cache: nil).asType(.float32)
        eval(logits)
        #expect(logits.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test("QATSteSwitchLinear zero-masks negative and out-of-bounds expert indices instead of wrapping bias")
    func qatSteSwitchLinearMasksOOBBiasSlots() throws {
        let w3d = MLXRandom.normal([2, 16, 32], dtype: .bfloat16, key: MLXRandom.key(531)) * 0.1
        let biasVals = [Float](repeating: 10.0, count: 16) + [Float](repeating: 20.0, count: 16)
        let bias = MLXArray(biasVals, [2, 16]).asType(.bfloat16)
        let sw = SwitchLinear(inputDims: 32, outputDims: 16, numExperts: 2, weight: w3d, bias: bias)
        let qSw = QuantizedSwitchLinear(sw, groupSize: 32, bits: 4, mode: .affine)
        let steSw = try #require(QATSteSwitchLinear(wrapping: qSw, maxExperts: 4))

        let xRow = MLXRandom.normal([1, 1, 1, 32], dtype: .bfloat16, key: MLXRandom.key(532))
        let x3 = concatenated([xRow, xRow, xRow], axis: 1)
        let out = steSw(x3, MLXArray([Int32(0), -1, 5], [1, 3]))
        let ref = steSw(xRow, MLXArray([Int32(0)], [1, 1]))
        eval(out, ref)

        let slot0 = out[0, 0, 0, 0...].asType(.float32)
        let slotNeg = out[0, 1, 0, 0...].asType(.float32)
        let slotHigh = out[0, 2, 0, 0...].asType(.float32)
        let ref0 = ref[0, 0, 0, 0...].asType(.float32)
        eval(slot0, slotNeg, slotHigh, ref0)
        #expect(abs(slot0 - ref0).max().item(Float.self) < 1e-4)
        #expect(abs(slotNeg).max().item(Float.self) == 0)
        #expect(abs(slotHigh).max().item(Float.self) == 0)
    }
}

extension W58D5MACaQQuantDefectTests {
    @Test("TFQ6 MoE kernels and LAMQRowTrellis05Bit GPU matvec zero out-of-bounds expert indices without OOB device reads")
    func tfq6AndRowTrellis05OOBExpertBoundsSafety() throws {
        if Device.defaultDevice() == .gpu {
            let gBuf = try Self.makeTFQ6SwitchBuffers(experts: 2, seed: 541)
            let uBuf = try Self.makeTFQ6SwitchBuffers(experts: 2, seed: 542)
            let dBuf = try Self.makeTFQ6SwitchBuffers(experts: 2, seed: 543)
            let x = MLXRandom.normal([1, 128], key: MLXRandom.key(544)).asType(.float16)

            let swOOB = TFQ6MetalKernels.switchLinear(x: x, expertInds: MLXArray([Int32(0), -1, 7], [1, 3]), buffers: gBuf)
            let swRef = TFQ6MetalKernels.switchLinear(x: x, expertInds: MLXArray([Int32(0)], [1, 1]), buffers: gBuf)
            eval(swOOB, swRef)
            #expect(abs(swOOB[0, 0].asType(.float32) - swRef[0, 0].asType(.float32)).max().item(Float.self) < 1e-4)
            #expect(abs(swOOB[0, 1].asType(.float32)).max().item(Float.self) == 0)
            #expect(abs(swOOB[0, 2].asType(.float32)).max().item(Float.self) == 0)

            let moeOOB = TFQ6MetalKernels.fusedMoE(
                x: x,
                expertInds: MLXArray([Int32(0), -1, 7], [1, 3]),
                routerWeights: MLXArray([Float(1.0), 1.0, 1.0], [1, 3]),
                gate: gBuf, up: uBuf, down: dBuf)
            let moeRef = TFQ6MetalKernels.fusedMoE(
                x: x,
                expertInds: MLXArray([Int32(0)], [1, 1]),
                routerWeights: MLXArray([Float(1.0)], [1, 1]),
                gate: gBuf, up: uBuf, down: dBuf)
            eval(moeOOB, moeRef)
            #expect(abs(moeOOB.asType(.float32) - moeRef.asType(.float32)).max().item(Float.self) < 1e-3)

            let lut = LAMQRowTrellis05Bit.defaultLUT(seed: 19)
            let wRtr = MLXRandom.normal([2, 8, 64], key: MLXRandom.key(545))
            let (codes, scales) = try LAMQRowTrellis05Bit.quantize(wRtr, lut: lut)
            let xRtr = MLXRandom.normal([1, 64], key: MLXRandom.key(546))
            let rtrOOB = try LAMQRowTrellis05Bit.matvec(
                xRotated: xRtr, codes: codes, scales: scales, lut: lut,
                expertIDs: MLXArray([UInt32(0), 99, LAMQRowTrellis05Bit.sentinelExpertID]),
                params: RTR05MatvecParams(outFeatures: 8, sharedInput: true))
            let rtrRef = try LAMQRowTrellis05Bit.matvec(
                xRotated: xRtr, codes: codes, scales: scales, lut: lut,
                expertIDs: MLXArray([UInt32(0)]),
                params: RTR05MatvecParams(outFeatures: 8, sharedInput: true))
            eval(rtrOOB, rtrRef)
            #expect(abs(rtrOOB[0] - rtrRef[0]).max().item(Float.self) < 1e-4)
            #expect(abs(rtrOOB[1]).max().item(Float.self) == 0)
            #expect(abs(rtrOOB[2]).max().item(Float.self) == 0)
        }
    }

    @Test("SourceLayout.directGlobalScaledLayers and StaticW4A8Calibrator resolve bidirectional language_model and model prefixes")
    func bidirectionalPrefixResolutionForGlobalScaledAndActScales() throws {
        let cfg: [String: Any] = [
            "raon_global_scaled_linears": ["language_model.model.layers.0.self_attn.q_proj"],
        ]
        let resolved = SourceLayout.directGlobalScaledLayers(in: cfg)
        #expect(resolved.contains("language_model.model.layers.0.self_attn.q_proj"))
        #expect(resolved.contains("model.layers.0.self_attn.q_proj"))
        #expect(resolved.contains("layers.0.self_attn.q_proj"))
        #expect(resolved.contains("language_model.layers.0.self_attn.q_proj"))
        #expect(resolved.contains("model.language_model.layers.0.self_attn.q_proj"))

        let dir = FileManager.default.temporaryDirectory.appending(component: "w58d5-w4a8-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let shardURL = dir.appending(component: "model.safetensors")
        try save(
            arrays: [
                "layers.0.proj.weight": MLXArray.zeros([8, 8], dtype: .bfloat16),
                "language_model.model.layers.1.proj.weight": MLXArray.zeros([8, 8], dtype: .bfloat16),
            ],
            metadata: ["format": "mlx"],
            url: shardURL)
        let written = try StaticW4A8Calibrator.writeActScaleTensors(
            [
                "model.layers.0.proj": MLXArray([Float(0.2)], [1]),
                "layers.1.proj": MLXArray([Float(0.3)], [1]),
            ],
            into: dir)
        #expect(written == 2)
        let reloaded = try loadArrays(url: shardURL)
        #expect(reloaded["layers.0.proj.act_scales"] != nil)
        #expect(reloaded["language_model.model.layers.1.proj.act_scales"] != nil)
    }
}

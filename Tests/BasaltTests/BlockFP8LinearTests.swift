import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum BlockFP8TestFixtures {
    struct QuantizedBlockResult {
        let codes: MLXArray
        let scaleInv: MLXArray
        let denseBF16: MLXArray
    }

    static func makeTempDirectory(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "basalt-blockfp8-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func deterministicCodes(rows: Int, cols: Int, seed: Int) -> MLXArray {
        let palette: [UInt8] = [
            0x00, 0x01, 0x07, 0x18, 0x24, 0x30, 0x38, 0x40,
            0x48, 0x54, 0x62, 0x80, 0x81, 0x98, 0xA4, 0xB8,
            0xC0, 0xD4, 0xE2, 0x3C, 0xBC, 0x4C, 0xCC, 0x2C,
        ]
        let count = rows * cols
        var bytes = [UInt8]()
        bytes.reserveCapacity(count)
        for idx in 0 ..< count {
            bytes.append(palette[(idx * 11 + seed * 17) % palette.count])
        }
        return MLXArray(bytes, [rows, cols])
    }

    static func deterministicScales(shape: [Int], dtype: DType, seed: Int) -> MLXArray {
        let count = max(1, shape.reduce(1, *))
        let vals = (0 ..< count).map { idx -> Float in
            let step = Float(((idx * 5 + seed * 3) % 9) + 1)
            return step * 0.03125
        }
        let arr = shape.isEmpty ? MLXArray(vals[0]) : MLXArray(vals, shape)
        return arr.asType(dtype)
    }

    static func deterministicInput(shape: [Int], dtype: DType, seed: UInt64) -> MLXArray {
        withRandomState(MLXRandom.RandomState(seed: seed)) {
            (MLXRandom.normal(shape) * Float(0.25)).asType(dtype)
        }
    }

    static func deterministicBias(rows: Int, dtype: DType, seed: Int) -> MLXArray {
        let vals = (0 ..< rows).map { idx -> Float in
            Float(((idx * 7 + seed) % 13) - 6) * 0.0625
        }
        return MLXArray(vals, [rows]).asType(dtype)
    }

    static func stockReference(
        x: MLXArray,
        weight: MLXArray,
        scaleInv: MLXArray,
        bias: MLXArray?,
        blockSize: HFWeightBlockSize?
    ) throws -> MLXArray {
        let deq = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(weight, scaleInv: scaleInv, blockSize: blockSize, dtype: x.dtype)
        var y = MLX.matmul(x, deq.T)
        if let bias { y = y + bias.asType(x.dtype) }
        return y
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) throws -> Float {
        guard lhs.shape == rhs.shape else {
            throw BasaltError.inferenceError("shape mismatch: \(lhs.shape) != \(rhs.shape)")
        }
        let l32 = lhs.asType(.float32)
        let r32 = rhs.asType(.float32)
        let nonFinite = (isNaN(l32) .|| isInf(l32) .|| isNaN(r32) .|| isInf(r32)).any()
        let diff = abs(l32 - r32).max()
        eval(nonFinite, diff)
        guard !nonFinite.item(Bool.self) else {
            throw BasaltError.inferenceError("non-finite value detected in maxAbsDiff")
        }
        return diff.item(Float.self)
    }

    static func quantizeBlock2D(
        _ dense: MLXArray,
        blockM: Int,
        blockN: Int,
        scaleDType: DType = .float32
    ) -> QuantizedBlockResult {
        let rows = dense.dim(0)
        let cols = dense.dim(1)
        let sr = (rows + blockM - 1) / blockM
        let sc = (cols + blockN - 1) / blockN
        let host = contiguous(dense.asType(.float32)).asArray(Float.self)
        var codes = [UInt8](repeating: 0, count: rows * cols)
        var scales = [Float](repeating: 1, count: sr * sc)
        var deqHost = [Float](repeating: 0, count: rows * cols)
        for br in 0 ..< sr {
            for bc in 0 ..< sc {
                let (r0, r1) = (br * blockM, min(rows, (br + 1) * blockM))
                let (c0, c1) = (bc * blockN, min(cols, (bc + 1) * blockN))
                var amax: Float = 0
                for r in r0 ..< r1 { for c in c0 ..< c1 { amax = max(amax, abs(host[r * cols + c])) } }
                let rawScale = amax > 0 ? (amax / 448.0) : 1.0
                scales[br * sc + bc] = rawScale
                for r in r0 ..< r1 {
                    for c in c0 ..< c1 {
                        let code = FP8PagedKVMetaKernels.floatToE4M3FN(host[r * cols + c] / rawScale)
                        codes[r * cols + c] = code
                        deqHost[r * cols + c] = FP8PagedKVMetaKernels.e4m3fnToFloat(code) * rawScale
                    }
                }
            }
        }
        let scaleArr = MLXArray(scales, [sr, sc]).asType(scaleDType)
        let dense = MLXArray(deqHost, [rows, cols])
        return QuantizedBlockResult(codes: MLXArray(codes, [rows, cols]), scaleInv: scaleArr, denseBF16: dense)
    }

    static func quantizePerChannel(_ dense: MLXArray, targetDType: DType = .bfloat16) -> QuantizedBlockResult {
        let rows = dense.dim(0)
        let cols = dense.dim(1)
        let host = contiguous(dense.asType(.float32)).asArray(Float.self)
        var codes = [UInt8](repeating: 0, count: rows * cols)
        var scales = [Float](repeating: 1, count: rows)
        var deqHost = [Float](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            var amax: Float = 0
            for c in 0 ..< cols { amax = max(amax, abs(host[r * cols + c])) }
            let sc = amax > 0 ? (amax / 448.0) : 1.0
            scales[r] = sc
            for c in 0 ..< cols {
                let code = FP8PagedKVMetaKernels.floatToE4M3FN(host[r * cols + c] / sc)
                codes[r * cols + c] = code
                deqHost[r * cols + c] = FP8PagedKVMetaKernels.e4m3fnToFloat(code) * sc
            }
        }
        return QuantizedBlockResult(
            codes: MLXArray(codes, [rows, cols]),
            scaleInv: MLXArray(scales, [rows]).asType(targetDType),
            denseBF16: MLXArray(deqHost, [rows, cols]).asType(targetDType)
        )
    }
}

extension BlockFP8TestFixtures {
    static func tinyQwen3Config(
        family: TinyModel.Family,
        torchDType: String,
        blockSize: [Int]?,
        ignoredModules: [String]
    ) throws -> Data {
        let baseData = Data(family.config.utf8)
        var json = try #require(try JSONSerialization.jsonObject(with: baseData) as? [String: Any])
        json["model_type"] = "qwen3"
        json["torch_dtype"] = torchDType
        var quant: [String: Any] = [
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "modules_to_not_convert": ignoredModules,
        ]
        if let blockSize { quant["weight_block_size"] = blockSize }
        json["quantization_config"] = quant
        return try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
    }

    static func saveTinyQwen3Checkpoint(
        to dir: URL,
        family: TinyModel.Family = .qwen3Small,
        targetDType: DType = .float32,
        blockSize: [Int]?,
        useWeightScaleKey: Bool = false
    ) throws -> (configData: Data, refWeights: [String: MLXArray], linearBF16Bytes: Int) {
        let dtypeName = targetDType == .float32 ? "float32" : "bfloat16"
        let configData = try tinyQwen3Config(family: family, torchDType: dtypeName, blockSize: blockSize, ignoredModules: ["lm_head"])
        try configData.write(to: dir.appending(component: "config.json"))
        let baseModel = try TinyModel.make(family)
        let params = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened())
        var checkpoint: [String: MLXArray] = [:]
        var refWeights: [String: MLXArray] = [:]
        var linearBF16Bytes = 0
        for key in params.keys.sorted() {
            guard let tensor = params[key] else { continue }
            let isEligibleLinear = key.hasSuffix(".weight") && tensor.ndim == 2 && !key.contains("embed_tokens") && !key.hasPrefix("lm_head")
            if isEligibleLinear {
                let stem = String(key.dropLast(".weight".count))
                let q: QuantizedBlockResult = if let bs = blockSize {
                    quantizeBlock2D(tensor, blockM: bs[0], blockN: bs[1], scaleDType: .float32)
                } else {
                    quantizePerChannel(tensor, targetDType: targetDType)
                }
                let scaleSuffix = useWeightScaleKey ? ".weight_scale" : ".weight_scale_inv"
                checkpoint[key] = q.codes
                checkpoint[stem + scaleSuffix] = q.scaleInv
                refWeights[key] = q.denseBF16.asType(targetDType)
                linearBF16Bytes += q.codes.size * 2
            } else {
                let cast = tensor.asType(targetDType)
                checkpoint[key] = cast
                refWeights[key] = cast
            }
        }
        try save(arrays: checkpoint, metadata: ["format": "pt"], url: dir.appending(component: "model.safetensors"))
        return (configData, refWeights, linearBF16Bytes)
    }
}

@Suite("Native BlockFP8Linear & Metal GEMV/Dequant Kernels (#1214)", .serialized)
struct BlockFP8LinearTests {
    @Test("2D block scales [128, 128] and [64, 64] match stock BF16 dequant+matmul across M=1,2,4,8 (GEMV) and M=17,64 (prefill)")
    func block2DParityAcrossDecodeAndPrefill() throws {
        let (_, status) = try BlockFP8MetalKernel.withIsolatedMetrics {
            let blockConfigs: [(Int, Int, Int, Int, DType)] = [
                (256, 256, 128, 128, .bfloat16),
                (192, 1024, 128, 128, .bfloat16),
                (128, 256, 64, 64, .float16),
                (192, 192, 64, 64, .bfloat16),
            ]
            for (idx, cfg) in blockConfigs.enumerated() {
                let (rows, cols, bm, bn, actDType) = cfg
                let sr = (rows + bm - 1) / bm
                let sc = (cols + bn - 1) / bn
                let w = BlockFP8TestFixtures.deterministicCodes(rows: rows, cols: cols, seed: idx + 1)
                let s = BlockFP8TestFixtures.deterministicScales(shape: [sr, sc], dtype: .float32, seed: idx + 3)
                let bias = idx.isMultiple(of: 2)
                    ? BlockFP8TestFixtures.deterministicBias(rows: rows, dtype: actDType, seed: idx + 5)
                    : nil
                let layer = try BlockFP8Linear(weight: w, weightScaleInv: s, bias: bias, blockM: bm, blockN: bn)
                #expect(layer.shape == (rows, cols))
                #expect(layer.layout.scaleMode == .block2D)
                #expect(layer.layout.isVec16Eligible)

                for m in [1, 2, 4, 8, 17, 64] {
                    let x = BlockFP8TestFixtures.deterministicInput(shape: [1, m, cols], dtype: actDType, seed: UInt64(idx * 100 + m))
                    let actual = layer(x)
                    let expected = try BlockFP8TestFixtures.stockReference(
                        x: x, weight: w, scaleInv: s, bias: bias, blockSize: HFWeightBlockSize(rows: bm, cols: bn)
                    )
                    eval(actual, expected)
                    #expect(actual.shape == [1, m, rows])
                    #expect(actual.dtype == actDType)
                    let diff = try BlockFP8TestFixtures.maxAbsDiff(actual, expected)
                    let scale = max(abs(expected.asType(.float32)).max().item(Float.self), 1.0)
                    let relTol: Float = actDType == .bfloat16 ? 2e-2 : 5e-3
                    #expect(diff <= scale * relTol, "shape=(\(rows),\(cols)) block=(\(bm),\(bn)) M=\(m) diff=\(diff) scale=\(scale)")
                }
            }
        }
        #expect(status.kernelsRegistered == ["basalt_block_fp8_gemv", "basalt_block_fp8_dequant"])
        if status.gpuAvailable {
            #expect(status.gemvDispatches == 16)
            #expect(status.dequantDispatches == 8)
            #expect(status.fallbackDispatches == 0)
        }
    }

    @Test("Per-channel and per-tensor scales match stock dequant+matmul with and without bias across float16, bfloat16, and float32")
    func perChannelAndPerTensorParity() throws {
        let (_, status) = try BlockFP8MetalKernel.withIsolatedMetrics {
            let dtypes: [DType] = [.bfloat16, .float16, .float32]
            for (idx, dtype) in dtypes.enumerated() {
                let (rows, cols) = (64, 256)
                let w = BlockFP8TestFixtures.deterministicCodes(rows: rows, cols: cols, seed: 30 + idx)
                let bias = BlockFP8TestFixtures.deterministicBias(rows: rows, dtype: dtype, seed: 40 + idx)

                let chScale1D = BlockFP8TestFixtures.deterministicScales(shape: [rows], dtype: dtype, seed: 50 + idx)
                let chLayer = try BlockFP8Linear(weight: w, weightScaleInv: chScale1D, bias: bias, blockM: 0, blockN: 0)
                #expect(chLayer.layout.scaleMode == .perChannel)

                let chScale2D = chScale1D.reshaped([rows, 1])
                let chLayer2D = try BlockFP8Linear(weight: w, weightScaleInv: chScale2D, bias: nil, blockM: 0, blockN: 0)
                #expect(chLayer2D.layout.scaleMode == .perChannel)

                let tensorScale = BlockFP8TestFixtures.deterministicScales(shape: [1], dtype: dtype, seed: 60 + idx)
                let tensorLayer = try BlockFP8Linear(weight: w, weightScaleInv: tensorScale, bias: bias, blockM: 0, blockN: 0)
                #expect(tensorLayer.layout.scaleMode == .perTensor)

                let scalarScale = BlockFP8TestFixtures.deterministicScales(shape: [], dtype: dtype, seed: 70 + idx)
                let scalarLayer = try BlockFP8Linear(weight: w, weightScaleInv: scalarScale, bias: nil, blockM: 0, blockN: 0)
                #expect(scalarLayer.layout.scaleMode == .perTensor)

                for m in [1, 4, 17] {
                    let x = BlockFP8TestFixtures.deterministicInput(shape: [m, cols], dtype: dtype, seed: UInt64(900 + idx * 20 + m))
                    let tol: Float = dtype == .float32 ? 1e-4 : 2e-2
                    let cases: [(BlockFP8Linear, MLXArray, MLXArray?)] = [
                        (chLayer, chScale1D, bias),
                        (chLayer2D, chScale2D, nil),
                        (tensorLayer, tensorScale, bias),
                        (scalarLayer, scalarScale, nil),
                    ]
                    for (layer, scale, b) in cases {
                        let got = layer(x)
                        let ref = try BlockFP8TestFixtures.stockReference(x: x, weight: w, scaleInv: scale, bias: b, blockSize: nil)
                        eval(got, ref)
                        let scaleMag = max(abs(ref.asType(.float32)).max().item(Float.self), 1.0)
                        let limit = dtype == .float32 ? tol : scaleMag * tol
                        #expect(try BlockFP8TestFixtures.maxAbsDiff(got, ref) <= limit)
                    }
                }
            }
        }
        if status.gpuAvailable {
            #expect(status.gemvDispatches > 0 && status.dequantDispatches > 0)
            #expect(status.fallbackDispatches == 0)
        }
    }

    @Test("Odd and non-tile shapes (N=1,7,13,65,129; K=13,33,65,129,256,1024) and <8-element buffers (DJ-12) match stock reference")
    func oddShapesAndSmallConstantBuffersParity() throws {
        let shapes: [(Int, Int, Int, Int)] = [
            (1, 7, 128, 128),
            (1, 13, 128, 128),
            (7, 13, 64, 64),
            (13, 33, 64, 64),
            (65, 65, 64, 64),
            (129, 129, 128, 128),
            (13, 256, 128, 128),
            (65, 1024, 128, 128),
            (7, 32, 3, 7),
        ]
        for (idx, spec) in shapes.enumerated() {
            let (rows, cols, bm, bn) = spec
            let sr = (rows + bm - 1) / bm
            let sc = (cols + bn - 1) / bn
            let w = BlockFP8TestFixtures.deterministicCodes(rows: rows, cols: cols, seed: 200 + idx)
            let s = BlockFP8TestFixtures.deterministicScales(shape: [sr, sc], dtype: .float32, seed: 250 + idx)
            let bias = BlockFP8TestFixtures.deterministicBias(rows: rows, dtype: .float32, seed: 280 + idx)
            let layer = try BlockFP8Linear(weight: w, weightScaleInv: s, bias: bias, blockM: bm, blockN: bn)
            for m in [1, 2, 8, 17] {
                let x = BlockFP8TestFixtures.deterministicInput(shape: [m, cols], dtype: .float32, seed: UInt64(300 + idx * 10 + m))
                let got = layer(x)
                let ref = try BlockFP8TestFixtures.stockReference(
                    x: x, weight: w, scaleInv: s, bias: bias, blockSize: HFWeightBlockSize(rows: bm, cols: bn)
                )
                eval(got, ref)
                #expect(got.shape == [m, rows])
                #expect(try BlockFP8TestFixtures.maxAbsDiff(got, ref) < 1e-4)
            }
        }
        let tiny1D = BlockFP8TestFixtures.deterministicInput(shape: [13], dtype: .float32, seed: 999)
        let wTiny = BlockFP8TestFixtures.deterministicCodes(rows: 7, cols: 13, seed: 888)
        let sTiny = BlockFP8TestFixtures.deterministicScales(shape: [7], dtype: .float32, seed: 777)
        let bTiny = BlockFP8TestFixtures.deterministicBias(rows: 7, dtype: .float32, seed: 666)
        let layerTiny = try BlockFP8Linear(weight: wTiny, weightScaleInv: sTiny, bias: bTiny, blockM: 0, blockN: 0)
        let out1D = layerTiny(tiny1D)
        let ref1D = try BlockFP8TestFixtures.stockReference(x: tiny1D, weight: wTiny, scaleInv: sTiny, bias: bTiny, blockSize: nil)
        eval(out1D, ref1D)
        #expect(out1D.shape == [7])
        #expect(try BlockFP8TestFixtures.maxAbsDiff(out1D, ref1D) < 1e-4)

        let scalarTiny = MLXArray([Float(0.25)], [1])
        let layerScalarTiny = try BlockFP8Linear(weight: wTiny, weightScaleInv: scalarTiny, bias: nil, blockM: 0, blockN: 0)
        let outScalar1D = layerScalarTiny(tiny1D)
        let refScalar1D = try BlockFP8TestFixtures.stockReference(x: tiny1D, weight: wTiny, scaleInv: scalarTiny, bias: nil, blockSize: nil)
        eval(outScalar1D, refScalar1D)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(outScalar1D, refScalar1D) < 1e-4)
    }
}

extension BlockFP8LinearTests {
    @Test("Special E4M3FN encodings (zeros, subnormals, max +-448, 0x7F/0xFF NaN) match FP8PagedKVMetaKernels and HFBlockFP8NativeLoader")
    func specialE4M3FNByteValuesParity() throws {
        let specials: [UInt8] = [
            0x00, 0x80, 0x01, 0x02, 0x07, 0x81, 0x87, 0x08,
            0x38, 0xB8, 0x7D, 0x7E, 0xFD, 0xFE, 0x40, 0xC0,
        ]
        let wFinite = MLXArray(specials, [1, 16])
        let sFinite = MLXArray([Float(0.5)], [1, 1])
        let layerFinite = try BlockFP8Linear(weight: wFinite, weightScaleInv: sFinite, bias: nil, blockM: 128, blockN: 128)
        let deqGPU = layerFinite.dequantizedWeight(dtype: .float32)
        let deqRef = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
            wFinite, scaleInv: sFinite, blockSize: HFWeightBlockSize(rows: 128, cols: 128), dtype: .float32
        )
        eval(deqGPU, deqRef)
        let expected = specials.map { FP8PagedKVMetaKernels.e4m3fnToFloat($0) * 0.5 }
        let gpuVals = deqGPU.flattened().asArray(Float.self)
        let refVals = deqRef.flattened().asArray(Float.self)
        try #require(gpuVals.count == specials.count)
        try #require(refVals.count == specials.count)
        for idx in 0 ..< specials.count {
            #expect(abs(gpuVals[idx] - expected[idx]) <= 1e-6)
            #expect(abs(gpuVals[idx] - refVals[idx]) <= 1e-6)
        }
        let onesX = MLXArray.ones([1, 16], dtype: .float32)
        let gemvOut = layerFinite(onesX)
        eval(gemvOut)
        let expectedSum = expected.reduce(Float(0), +)
        let gemvFirst = try #require(gemvOut.flattened().asArray(Float.self).first)
        #expect(abs(gemvFirst - expectedSum) <= 1e-3)

        var nanBytes = [UInt8](repeating: 0x38, count: 32)
        nanBytes[0] = 0x7F
        nanBytes[16] = 0xFF
        let wNan = MLXArray(nanBytes, [2, 16])
        let sNan = MLXArray([Float(1.0)], [1, 1])
        let layerNan = try BlockFP8Linear(weight: wNan, weightScaleInv: sNan, bias: nil, blockM: 128, blockN: 128)
        let nanDequant = layerNan.dequantizedWeight(dtype: .float32)
        let nanGemv = layerNan(MLXArray.ones([1, 16], dtype: .float32))
        let nanRef = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
            wNan, scaleInv: sNan, blockSize: HFWeightBlockSize(rows: 128, cols: 128), dtype: .float32
        )
        eval(nanDequant, nanGemv, nanRef)
        let deqArr = nanDequant.flattened().asArray(Float.self)
        let refArr = nanRef.flattened().asArray(Float.self)
        try #require(deqArr.count == 32 && refArr.count == 32)
        #expect(deqArr[0].isNaN && refArr[0].isNaN)
        #expect(deqArr[16].isNaN && refArr[16].isNaN)
        let gemvArr = nanGemv.flattened().asArray(Float.self)
        try #require(gemvArr.count == 2)
        #expect(gemvArr[0].isNaN && gemvArr[1].isNaN)
    }

    @Test("CPU fallback, training fallback, non-contiguous slices, empty batch, update(parameters:), and validation errors work cleanly")
    func fallbacksNonContiguousAndLifecycle() throws {
        let (rows, cols) = (32, 64)
        let w = BlockFP8TestFixtures.deterministicCodes(rows: rows, cols: cols, seed: 41)
        let s = BlockFP8TestFixtures.deterministicScales(shape: [1, 1], dtype: .float32, seed: 42)
        let bias = BlockFP8TestFixtures.deterministicBias(rows: rows, dtype: .float32, seed: 43)
        let layer = try BlockFP8Linear(weight: w, weightScaleInv: s, bias: bias, blockM: 128, blockN: 128)
        let x = BlockFP8TestFixtures.deterministicInput(shape: [4, cols], dtype: .float32, seed: 44)
        let gpuOut = layer(x)
        eval(gpuOut)

        let (cpuOut, cpuStatus) = BlockFP8MetalKernel.withIsolatedMetrics {
            Device.withDefaultDevice(.cpu) {
                let y = layer(x)
                eval(y)
                return y
            }
        }
        #expect(cpuStatus.fallbackDispatches == 1)
        #expect(cpuStatus.lastFallbackReason?.contains("CPU") == true)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(gpuOut, cpuOut) < 1e-4)

        let (trainOut, trainStatus) = BlockFP8MetalKernel.withIsolatedMetrics {
            layer.train(true)
            defer { layer.train(false) }
            let y = layer(x)
            eval(y)
            return y
        }
        #expect(trainStatus.fallbackDispatches == 1)
        #expect(trainStatus.lastFallbackReason?.contains("training") == true)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(gpuOut, trainOut) < 1e-4)

        layer.train(false)
        let nonContigX = BlockFP8TestFixtures.deterministicInput(shape: [cols, 4], dtype: .float32, seed: 45).T
        let nonContigGot = layer(nonContigX)
        let nonContigRef = try BlockFP8TestFixtures.stockReference(
            x: nonContigX, weight: w, scaleInv: s, bias: bias, blockSize: HFWeightBlockSize(rows: 128, cols: 128)
        )
        eval(nonContigGot, nonContigRef)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(nonContigGot, nonContigRef) < 1e-4)

        let emptyOut = layer(MLXArray.zeros([0, cols], dtype: .bfloat16))
        #expect(emptyOut.shape == [0, rows] && emptyOut.dtype == .bfloat16)

        try layer.unfreeze(strict: false)
        #expect(layer.trainableParameters().flattened().allSatisfy { $0.0 != "weight" && $0.0 != "weight_scale_inv" })

        let newScale = s * Float(2.0)
        try layer.update(
            parameters: ModuleParameters.unflattened(["weight": w, "weight_scale_inv": newScale, "bias": bias]),
            verify: [.all]
        )
        let updatedOut = layer(x)
        let expectedUpdated = try BlockFP8TestFixtures.stockReference(
            x: x, weight: w, scaleInv: newScale, bias: bias, blockSize: HFWeightBlockSize(rows: 128, cols: 128)
        )
        eval(updatedOut, expectedUpdated)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(updatedOut, expectedUpdated) < 1e-4)

        #expect(throws: BasaltError.self) {
            _ = try BlockFP8Linear(weight: MLXArray.zeros([4, 4], dtype: .bfloat16), weightScaleInv: s)
        }
        #expect(throws: BasaltError.self) {
            _ = try BlockFP8Linear(weight: w, weightScaleInv: MLXArray.zeros([1, 1], dtype: .uint8))
        }
        #expect(throws: BasaltError.self) {
            _ = try BlockFP8Linear(weight: w, weightScaleInv: MLXArray.ones([2, 2], dtype: .float32), blockM: 128, blockN: 128)
        }
    }
}

extension BlockFP8LinearTests {
    @Test("End-to-end TinyModel.make(.qwen3Small) HF Block-FP8 [128, 128] installs BlockFP8Linear at ~50% weight bytes with exact greedy parity (#228)")
    func endToEndTinyQwen3BlockFP8Parity() async throws {
        let dir = try BlockFP8TestFixtures.makeTempDirectory("qwen3-block128")
        defer { try? FileManager.default.removeItem(at: dir) }

        let built = try BlockFP8TestFixtures.saveTinyQwen3Checkpoint(to: dir, family: .qwen3Small, targetDType: .float32, blockSize: [128, 128])
        #expect(HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: dir))

        let container = try #require(try await HFBlockFP8NativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader()))

        let refModel = Qwen3Model(try JSONDecoder.json5().decode(Qwen3Configuration.self, from: built.configData))
        try refModel.update(parameters: ModuleParameters.unflattened(built.refWeights), verify: [.all])
        try refModel.prepare()
        eval(refModel)

        let prompt: [Int32] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
        let refRun = try BlockFP8TestFixtures.runPrefillAndDecode(model: refModel, prompt: prompt, decodeSteps: 4)

        let (actual, status) = try await BlockFP8MetalKernel.withIsolatedMetrics {
            try await container.perform { context -> (Int, Bool, Int, [Int], Float, Float) in
                let leaves = Dictionary(context.model.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
                let fp8Layers = leaves.values.compactMap { $0 as? BlockFP8Linear }
                let lmHeadIsPlain = (leaves["lm_head"] as? Linear).map { type(of: $0) == Linear.self } ?? false
                let fp8Bytes = fp8Layers.reduce(0) { $0 + $1.weight.nbytes + $1.weightScaleInv.nbytes }
                let run = try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: prompt, decodeSteps: 4)
                let prefillDiff = try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, refRun.prefillFlat)
                let decodeDiff = try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, refRun.decodeFlats)
                return (fp8Layers.count, lmHeadIsPlain, fp8Bytes, run.greedyTokens, prefillDiff, decodeDiff)
            }
        }

        #expect(actual.0 == 14)
        #expect(actual.1)
        #expect(Double(actual.2) < Double(built.linearBF16Bytes) * 0.55)
        #expect(actual.3 == refRun.greedyTokens)
        #expect(actual.4 < 1e-3)
        #expect(actual.5 < 1e-3)

        if status.gpuAvailable {
            #expect(status.dequantDispatches == 14)
            #expect(status.gemvDispatches == 56)
            #expect(status.fallbackDispatches == 0)
        }
    }

    @Test("End-to-end TinyModel.make(.qwen3) BF16 per-channel .weight_scale checkpoint installs BlockFP8Linear with exact greedy parity")
    func endToEndTinyQwen3PerChannelWeightScaleParity() async throws {
        let dir = try BlockFP8TestFixtures.makeTempDirectory("qwen3-perchannel")
        defer { try? FileManager.default.removeItem(at: dir) }

        let built = try BlockFP8TestFixtures.saveTinyQwen3Checkpoint(to: dir, family: .qwen3, targetDType: .bfloat16, blockSize: nil, useWeightScaleKey: true)
        #expect(HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: dir))

        let container = try #require(try await HFBlockFP8NativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader()))
        let refModel = Qwen3Model(try JSONDecoder.json5().decode(Qwen3Configuration.self, from: built.configData))
        try refModel.update(parameters: ModuleParameters.unflattened(built.refWeights), verify: [.all])
        try refModel.prepare()
        eval(refModel)

        let prompt: [Int32] = [2, 6, 10, 14]
        let refRun = try BlockFP8TestFixtures.runPrefillAndDecode(model: refModel, prompt: prompt, decodeSteps: 3)

        let actual = try await container.perform { context -> (Int, Bool, [Int], Float) in
            let fp8Layers = context.model.leafModules().flattened().compactMap { $0.1 as? BlockFP8Linear }
            let allPerChannel = fp8Layers.allSatisfy { $0.layout.scaleMode == .perChannel }
            let run = try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: prompt, decodeSteps: 3)
            let maxDiff = max(
                try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, refRun.prefillFlat),
                try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, refRun.decodeFlats)
            )
            return (fp8Layers.count, allPerChannel, run.greedyTokens, maxDiff)
        }

        #expect(actual.0 == 28)
        #expect(actual.1)
        #expect(actual.2 == refRun.greedyTokens)
        #expect(actual.3 < 5e-2)
    }
}

import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("MXFP6 E3M2 and E2M3 Codec, Converter Helper, Linear, and Metal GEMV", .serialized)
struct MXFP6CodecAndKernelTests {
    @Test("E3M2 decodes all 64 codes with exact symmetry, bias 3, and max 28")
    func e3m2All64Codes() {
        let lut = MXFP6FormatCore.e3m2Table
        #expect(lut.count == 64)
        #expect(lut[0] == 0.0)
        #expect(lut[1] == 0.0625)
        #expect(lut[2] == 0.125)
        #expect(lut[3] == 0.1875)
        #expect(lut[4] == 0.25)
        #expect(lut[12] == 1.0)
        #expect(lut[28] == 16.0)
        #expect(lut[31] == 28.0)
        #expect(lut[32] == 0.0)
        #expect(lut[63] == -28.0)
        for code in 0 ..< 64 {
            let v = MXFP6FormatCore.decodeCode(UInt8(code), format: .e3m2)
            #expect(v == lut[code])
            #expect(v.isFinite)
            if code > 0 && code < 32 {
                #expect(lut[code + 32] == -lut[code])
                #expect(lut[code] > lut[code - 1])
            }
            let reencoded = MXFP6FormatCore.encodeScalar(v, format: .e3m2)
            let expected: UInt8 = code == 32 ? 0 : UInt8(code)
            #expect(reencoded == expected)
        }
    }

    @Test("E2M3 decodes all 64 codes with exact symmetry, bias 1, and max 7.5")
    func e2m3All64Codes() {
        let lut = MXFP6FormatCore.e2m3Table
        #expect(lut.count == 64)
        #expect(lut[0] == 0.0)
        #expect(lut[1] == 0.125)
        #expect(lut[7] == 0.875)
        #expect(lut[8] == 1.0)
        #expect(lut[16] == 2.0)
        #expect(lut[24] == 4.0)
        #expect(lut[31] == 7.5)
        #expect(lut[32] == 0.0)
        #expect(lut[63] == -7.5)
        for code in 0 ..< 64 {
            let v = MXFP6FormatCore.decodeCode(UInt8(code), format: .e2m3)
            #expect(v == lut[code])
            #expect(v.isFinite)
            if code > 0 && code < 32 {
                #expect(lut[code + 32] == -lut[code])
                #expect(lut[code] > lut[code - 1])
            }
            let reencoded = MXFP6FormatCore.encodeScalar(v, format: .e2m3)
            let expected: UInt8 = code == 32 ? 0 : UInt8(code)
            #expect(reencoded == expected)
        }
    }

    @Test("Scalar encoder applies round-half-to-even and clamps out-of-range values", arguments: MXFP6Format.allCases)
    func scalarRoundingAndClamping(format: MXFP6Format) {
        let lut = MXFP6FormatCore.table(for: format)
        for idx in 0 ..< 31 {
            let mid = 0.5 * (lut[idx] + lut[idx + 1])
            let expectedEven = UInt8((idx & 1) == 0 ? idx : idx + 1)
            #expect(MXFP6FormatCore.encodeScalar(mid, format: format) == expectedEven)
            let negExpected: UInt8 = expectedEven == 0 ? 0 : (0x20 | expectedEven)
            #expect(MXFP6FormatCore.encodeScalar(-mid, format: format) == negExpected)
        }
        #expect(MXFP6FormatCore.encodeScalar(1000.0, format: format) == 31)
        #expect(MXFP6FormatCore.encodeScalar(-1000.0, format: format) == 63)
        #expect(MXFP6FormatCore.encodeScalar(-0.0, format: format) == 0)
        #expect(MXFP6FormatCore.encodeScalar(.nan, format: format) == 0)
    }

    @Test("4-element to 3-byte packing round-trips every 6-bit code exactly")
    func packUnpackRoundTrip() throws {
        let codes = (0 ..< 64).map(UInt8.init)
        let packed = try MXFP6FormatCore.packCodes(codes)
        #expect(packed.count == 48)
        let unpacked = try MXFP6FormatCore.unpackCodes(packed, elementCount: 64)
        #expect(unpacked == codes)
        #expect(throws: MXFP6Error.invalidCodeCount(actual: 3)) {
            _ = try MXFP6FormatCore.packCodes([0, 1, 2])
        }
        #expect(throws: MXFP6Error.invalidPackedSize(expected: 3, actual: 2)) {
            _ = try MXFP6FormatCore.unpackCodes([0, 0], elementCount: 4)
        }
    }

    @Test("E8M0 decode and encode handle edge exponents accurately")
    func e8m0EdgeExponents() {
        #expect(MXFP6FormatCore.decodeE8M0(0) == Float(bitPattern: 0x0040_0000))
        #expect(MXFP6FormatCore.decodeE8M0(1) == Float(bitPattern: 0x0080_0000))
        #expect(MXFP6FormatCore.decodeE8M0(127) == 1.0)
        #expect(MXFP6FormatCore.decodeE8M0(128) == 2.0)
        #expect(MXFP6FormatCore.decodeE8M0(254) == Float(bitPattern: 0x7F00_0000))
        #expect(MXFP6FormatCore.decodeE8M0(255).isNaN)
        #expect(MXFP6FormatCore.encodeE8M0(maxAbs: 0.0, format: .e3m2) == 0)
        #expect(MXFP6FormatCore.encodeE8M0(maxAbs: 28.0, format: .e3m2) == 127)
        #expect(MXFP6FormatCore.encodeE8M0(maxAbs: 32.0, format: .e3m2) == 128)
        #expect(MXFP6FormatCore.encodeE8M0(maxAbs: 7.5, format: .e2m3) == 127)
        #expect(MXFP6FormatCore.encodeE8M0(maxAbs: 8.0, format: .e2m3) == 128)
        #expect(MXFP6FormatCore.encodeE8M0(maxAbs: Float(bitPattern: 0x0000_0001), format: .e3m2) == 0)
        #expect(MXFP6FormatCore.encodeE8M0(maxAbs: .greatestFiniteMagnitude, format: .e3m2) == 250)
        #expect(MXFP6FormatCore.encodeE8M0(maxAbs: .greatestFiniteMagnitude, format: .e2m3) == 252)
        #expect(MXFP6FormatCore.encodeE8M0(maxAbs: .infinity, format: .e3m2) == 254)
        #expect(MXFP6FormatCore.encodeE8M0(maxAbs: .nan, format: .e3m2) == 255)
    }

    @Test("Shape validation rejects non-positive dims and cols not divisible by 32")
    func shapeValidation() {
        #expect(throws: MXFP6Error.invalidDimensions(rows: 0, cols: 32)) {
            try MXFP6FormatCore.validateMatrix(rows: 0, cols: 32)
        }
        #expect(throws: MXFP6Error.invalidDimensions(rows: 4, cols: 48)) {
            try MXFP6FormatCore.validateMatrix(rows: 4, cols: 48)
        }
        #expect(throws: MXFP6Error.invalidValueCount(expected: 64, actual: 32)) {
            _ = try MXFP6FormatCore.quantize(
                values: [Float](repeating: 0, count: 32), rows: 2, cols: 32, format: .e3m2
            )
        }
        #expect(throws: MXFP6Error.invalidScaleSize(expected: 2, actual: 1)) {
            _ = try MXFP6QuantizedMatrix(
                rows: 2, cols: 32, format: .e3m2, packed: [UInt8](repeating: 0, count: 48), scales: [127]
            )
        }
        let badPacked = MXFP6Buffers(
            packed: MLXArray.zeros([2, 10], dtype: .uint8),
            scales: MLXArray.zeros([2, 1], dtype: .uint8),
            rows: 2, cols: 32, format: .e3m2
        )
        #expect(!MXFP6MetalKernels.isValid(badPacked))
        let badDType = MXFP6Buffers(
            packed: MLXArray.zeros([2, 24], dtype: .float16),
            scales: MLXArray.zeros([2, 1], dtype: .uint8),
            rows: 2, cols: 32, format: .e3m2
        )
        #expect(!MXFP6MetalKernels.isValid(badDType))
        let badScale = MXFP6Buffers(
            packed: MLXArray.zeros([2, 24], dtype: .uint8),
            scales: MLXArray.zeros([1, 1], dtype: .uint8),
            rows: 2, cols: 32, format: .e3m2
        )
        #expect(!MXFP6MetalKernels.isValid(badScale))
    }
}

extension MXFP6CodecAndKernelTests {
    @Test(
        "Metal dequant and GEMV match CPU reference across formats and odd shapes",
        .enabled(if: Device.defaultDevice() == .gpu),
        arguments: MXFP6Format.allCases
    )
    func metalDequantAndGemvParity(format: MXFP6Format) throws {
        let shapes = [(1, 32), (3, 64), (7, 96), (17, 128), (33, 64)]
        for (idx, shape) in shapes.enumerated() {
            let (rows, cols) = shape
            let keys = MLXRandom.split(key: MLXRandom.key(UInt64((format == .e3m2 ? 1750 : 1751) + idx * 17)), into: 2)
            let wRaw = MLXRandom.normal([rows, cols], key: keys[0]) * 3.0
            let wVals = wRaw.asType(.float32).asArray(Float.self)
            let q = try MXFP6FormatCore.quantize(values: wVals, rows: rows, cols: cols, format: format)
            let refW = try MXFP6FormatCore.dequantize(q)
            let buffers = MXFP6Buffers(
                packed: MLXArray(q.packed, [rows, q.packedRowBytes]),
                scales: MLXArray(q.scales, [rows, q.scalesPerRow]),
                rows: rows,
                cols: cols,
                format: format
            )
            let gpuW = MXFP6MetalKernels.dequantize(buffers, outputDType: .float32).asArray(Float.self)
            var maxW: Float = 0
            for i in 0 ..< refW.count {
                let d = abs(gpuW[i] - refW[i])
                if d > maxW { maxW = d }
            }
            #expect(maxW == 0.0)
            let xArr = MLXRandom.normal([cols], key: keys[1])
            let xVals = xArr.asType(.float32).asArray(Float.self)
            let refY = try MXFP6FormatCore.cpuGEMVReference(input: xVals, matrix: q)
            let gpuY = MXFP6MetalKernels.matmul(xArr.asType(.float32), buffers: buffers).asArray(Float.self)
            var maxY: Float = 0
            for r in 0 ..< rows {
                let d = abs(gpuY[r] - refY[r])
                if d > maxY { maxY = d }
            }
            #expect(maxY < 1e-4)
        }
    }

    @Test(
        "Metal kernel handles E8M0 zero scale, E8M0 NaN scale, and FP16 extreme inputs safely",
        .enabled(if: Device.defaultDevice() == .gpu)
    )
    func metalE8M0EdgeScales() throws {
        let rows = 2
        let cols = 32
        var codes = [UInt8](repeating: 0, count: rows * cols)
        codes[0] = 31
        codes[cols] = 12
        let packed = try MXFP6FormatCore.packCodes(codes)
        let scales: [UInt8] = [0, 255]
        let buffers = MXFP6Buffers(
            packed: MLXArray(packed, [rows, 24]),
            scales: MLXArray(scales, [rows, 1]),
            rows: rows,
            cols: cols,
            format: .e3m2
        )
        let deq = MXFP6MetalKernels.dequantize(buffers, outputDType: .float32).asArray(Float.self)
        #expect(deq[0] == Float(28.0) * MXFP6FormatCore.decodeE8M0(0))
        #expect(deq[cols].isNaN)
        let x = MLXArray([Float](repeating: 1.0, count: cols), [1, cols])
        let y = MXFP6MetalKernels.matmul(x, buffers: buffers).asArray(Float.self)
        #expect(y[0] == Float(28.0) * MXFP6FormatCore.decodeE8M0(0))
        #expect(y[1].isNaN)
        let highCodes = try MXFP6FormatCore.packCodes([UInt8](repeating: 12, count: 64))
        let safeBuf = MXFP6Buffers(
            packed: MLXArray(highCodes, [2, 24]),
            scales: MLXArray([UInt8(127), UInt8(127)], [2, 1]),
            rows: 2,
            cols: 32,
            format: .e3m2
        )
        var extremeX = [Float16](repeating: 30000.0, count: 32)
        for i in 16 ..< 32 { extremeX[i] = -30000.0 }
        let outFP16 = MXFP6MetalKernels.matmul(MLXArray(extremeX, [1, 32]), buffers: safeBuf)
        let outVals = outFP16.asType(.float32).asArray(Float.self)
        #expect(abs(outVals[0]) < 1e-3)
        #expect(abs(outVals[1]) < 1e-3)
    }
}

extension MXFP6CodecAndKernelTests {
    @Test(
        "MXFP6Linear forward matches CPU reference across batch, BF16, and optional bias",
        .enabled(if: Device.defaultDevice() == .gpu),
        arguments: MXFP6Format.allCases
    )
    func mxfp6LinearForwardParity(format: MXFP6Format) throws {
        let keys = MLXRandom.split(key: MLXRandom.key(format == .e3m2 ? 9001 : 9002), into: 3)
        let weight = (MLXRandom.normal([19, 64], key: keys[0]) * 2.0).asType(.bfloat16)
        let bias = (MLXRandom.normal([19], key: keys[1]) * 0.25).asType(.bfloat16)
        let linear = try MXFP6Linear.fromWeight(weight, format: format, bias: bias)
        #expect(linear.groupSize == 32)
        #expect(linear.bits == 6)
        #expect(linear.packed.dtype == .uint8)
        #expect(linear.scales.dtype == .uint8)
        let x = MLXRandom.normal([2, 3, 64], key: keys[2]).asType(.bfloat16)
        let y = linear(x)
        #expect(y.shape == [2, 3, 19])
        #expect(y.dtype == .bfloat16)
        let refW = MXFP6MetalKernels.dequantize(linear.buffers, outputDType: .float32)
        let refY = matmul(x.asType(.float32), refW.transposed()) + bias.asType(.float32)
        let diff = abs(y.asType(.float32) - refY).max().item(Float.self)
        #expect(diff < 0.25)
    }

    @Test("UniversalModelConverter MXFP6 helper encodes eligible tensors and converts directory")
    func converterHelperAndDirectoryExport() async throws {
        #expect(UniversalModelConverter.isMXFP6EligibleWeight(
            key: "model.layers.0.self_attn.q_proj.weight", shape: [64, 64], dtypeString: "BF16"
        ))
        #expect(!UniversalModelConverter.isMXFP6EligibleWeight(
            key: "model.embed_tokens.weight", shape: [128, 64], dtypeString: "BF16"
        ))
        #expect(!UniversalModelConverter.isMXFP6EligibleWeight(
            key: "model.layers.0.self_attn.q_proj.weight", shape: [64, 48], dtypeString: "BF16"
        ))
        let w = MLXRandom.normal([16, 64], key: MLXRandom.key(42)).asType(.bfloat16)
        let encoded = try UniversalModelConverter.encodeMXFP6Tensor(
            baseKey: "model.layers.0.mlp.gate_proj", weight: w, format: .e2m3
        )
        let packed = try #require(encoded["model.layers.0.mlp.gate_proj.weight"])
        let scales = try #require(encoded["model.layers.0.mlp.gate_proj.scales"])
        #expect(packed.dtype == .uint8)
        #expect(packed.shape == [16, 48])
        #expect(scales.dtype == .uint8)
        #expect(scales.shape == [16, 2])
        let tmpRoot = FileManager.default.temporaryDirectory
            .appending(component: "mxfp6-test-\(UUID().uuidString)")
        let srcDir = tmpRoot.appending(component: "src")
        let outDir = tmpRoot.appending(component: "out")
        defer { try? FileManager.default.removeItem(at: tmpRoot) }
        try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
        let cfg: [String: Any] = ["model_type": "qwen2", "torch_dtype": "bfloat16"]
        try JSONSerialization.data(withJSONObject: cfg)
            .write(to: srcDir.appending(component: "config.json"))
        try save(arrays: ["model.layers.0.self_attn.q_proj.weight": w], url: srcDir.appending(component: "model.safetensors"))
        let req = ModelConversionRequest(source: srcDir.path, outputId: "mxfp6-out", target: .denseBF16)
        let result = try await UniversalModelConverter.convertMXFP6Directory(
            request: req, sourceURL: srcDir, outputURL: outDir, format: .e3m2, onProgress: { _ in }
        )
        #expect(result.shards == 1)
        #expect(result.bytesAfter > 0)
        let outCfgData = try Data(contentsOf: outDir.appending(component: "config.json"))
        let outCfg = try #require(JSONSerialization.jsonObject(with: outCfgData) as? [String: Any])
        let qCfg = try #require(outCfg["quantization"] as? [String: Any])
        #expect(qCfg["quant_method"] as? String == "mxfp6_e3m2")
        #expect(qCfg["bits"] as? Int == 6)
        #expect(qCfg["group_size"] as? Int == 32)
        #expect(qCfg["scale_dtype"] as? String == "e8m0")
    }
}

extension MXFP6CodecAndKernelTests {
    @Test(
        "Metal GEMV matches CPU reference across FP16, BF16, FP32, multi-token, odd rows, and non-128 cols",
        .enabled(if: Device.defaultDevice() == .gpu),
        arguments: MXFP6Format.allCases, [DType.float16, .bfloat16, .float32]
    )
    func metalGemvDTypeTokenAndShapeParity(format: MXFP6Format, dtype: DType) throws {
        let shapes = [(1, 32), (3, 64), (5, 96), (17, 160), (21, 256)]
        let tokenCounts = [1, 4]
        let tolerance: Float = dtype == .float32 ? 1e-4 : (dtype == .float16 ? 5e-3 : 1.5e-2)
        let baseSeed: UInt64 = (format == .e3m2 ? 3100 : 4100) + (dtype == .float16 ? 10 : (dtype == .bfloat16 ? 20 : 30))
        for (idx, shape) in shapes.enumerated() {
            let (rows, cols) = shape
            let keys = MLXRandom.split(key: MLXRandom.key(baseSeed + UInt64(idx * 37)), into: 3)
            let wVals = (MLXRandom.normal([rows, cols], key: keys[0]) * 1.5).asType(.float32).asArray(Float.self)
            let q = try MXFP6FormatCore.quantize(values: wVals, rows: rows, cols: cols, format: format)
            let refW = MLXArray(try MXFP6FormatCore.dequantize(q), [rows, cols])
            let buffers = MXFP6Buffers(
                packed: MLXArray(q.packed, [rows, q.packedRowBytes]),
                scales: MLXArray(q.scales, [rows, q.scalesPerRow]),
                rows: rows, cols: cols, format: format
            )
            for (tIdx, tokens) in tokenCounts.enumerated() {
                let x = MLXRandom.normal([tokens, cols], key: keys[1 + tIdx]).asType(dtype)
                let gpuY = MXFP6MetalKernels.matmul(x, buffers: buffers)
                #expect(gpuY.shape == [tokens, rows])
                #expect(gpuY.dtype == dtype)
                let refY = matmul(x.asType(.float32), refW.T)
                let maxDiff = abs(gpuY.asType(.float32) - refY).max().item(Float.self)
                let bound = max(Float(1.0), abs(refY).max().item(Float.self))
                #expect(maxDiff / bound < tolerance)
            }
        }
    }

    @Test(
        "Metal GEMV preserves E8M0 subnormal and NaN scales across formats, tail rows, and tail blocks",
        .enabled(if: Device.defaultDevice() == .gpu),
        arguments: MXFP6Format.allCases
    )
    func metalGemvE8M0EdgeScalesAcrossFormatsAndTailBlocks(format: MXFP6Format) throws {
        let rows = 5
        let cols = 160
        let blocks = cols / MXFP6Constants.blockSize
        var codes = [UInt8](repeating: 0, count: rows * cols)
        let oneCode: UInt8 = format == .e3m2 ? 12 : 8
        codes[0] = 31
        codes[1 * cols + 128] = oneCode
        codes[2 * cols + 0] = oneCode
        codes[2 * cols + 128] = oneCode
        codes[3 * cols + 0] = oneCode
        codes[4 * cols + 128] = 31
        let packed = try MXFP6FormatCore.packCodes(codes)
        var scales = [UInt8](repeating: 127, count: rows * blocks)
        scales[0 * blocks + 0] = 0
        scales[1 * blocks + 4] = 255
        scales[3 * blocks + 0] = 255
        scales[4 * blocks + 4] = 0
        let buffers = MXFP6Buffers(
            packed: MLXArray(packed, [rows, (cols / 4) * 3]),
            scales: MLXArray(scales, [rows, blocks]),
            rows: rows, cols: cols, format: format
        )
        let xVals = [Float](repeating: 1.0, count: cols) + [Float](repeating: -2.0, count: cols)
        let y = MXFP6MetalKernels.matmul(MLXArray(xVals, [2, cols]), buffers: buffers).asArray(Float.self)
        let expectedSub = format.maxMagnitude * MXFP6FormatCore.decodeE8M0(0)
        #expect(y[0] == expectedSub)
        #expect(y[1].isNaN)
        #expect(abs(y[2] - 2.0) < 1e-5)
        #expect(y[3].isNaN)
        #expect(y[4] == expectedSub)
        #expect(y[5] == -2.0 * expectedSub)
        #expect(y[6].isNaN)
        #expect(abs(y[7] + 4.0) < 1e-5)
        #expect(y[8].isNaN)
        #expect(y[9] == -2.0 * expectedSub)
    }

    @Test("NativeKernelStatusRegistry records basalt_mxfp6_gemv hits on GPU and fallback on CPU")
    func nativeKernelRegistryTelemetry() throws {
        #expect(MXFP6MetalKernels.registry === NativeKernelStatusRegistry.shared)
        let w = (MLXRandom.normal([5, 64], key: MLXRandom.key(1779)) * 1.25).asType(.float32)
        let linear = try MXFP6Linear.fromWeight(w, format: .e3m2)
        let xSingle = MLXRandom.normal([1, 64], key: MLXRandom.key(1780)).asType(.float32)
        let xBatch = MLXRandom.normal([3, 64], key: MLXRandom.key(1781)).asType(.float32)
        let gpuRegistry = NativeKernelStatusRegistry()
        let gpuOut = MXFP6MetalKernels.$registry.withValue(gpuRegistry) {
            let first = MXFP6MetalKernels.matmul(xSingle, buffers: linear.buffers)
            _ = MXFP6MetalKernels.matmul(xBatch, buffers: linear.buffers)
            _ = linear(xSingle)
            return first
        }
        if Device.defaultDevice() == .gpu {
            let snap = gpuRegistry.snapshot()
            let entry = try #require(snap.kernels.first { $0.name == MXFP6MetalKernels.gemvKernelName })
            #expect(entry.name == "basalt_mxfp6_gemv")
            #expect(entry.category == "mxfp6")
            #expect(entry.hitCount == 3)
            #expect(entry.fallbackCount == 0)
            #expect(entry.uses64BitOffsets)
            #expect(entry.state == .loaded)
            #expect(snap.customKernelHits == 3)
            #expect(snap.customKernelFallbacks == 0)
            #expect(!snap.silentFallbackDetected)
            #expect(snap.allCriticalKernelsNative)
        }
        let cpuRegistry = NativeKernelStatusRegistry()
        let cpuOut = Device.withDefaultDevice(.cpu) {
            MXFP6MetalKernels.$registry.withValue(cpuRegistry) {
                MXFP6MetalKernels.matmul(xSingle, buffers: linear.buffers)
            }
        }
        let cpuSnap = cpuRegistry.snapshot()
        let cpuEntry = try #require(cpuSnap.kernels.first { $0.name == MXFP6MetalKernels.gemvKernelName })
        #expect(cpuEntry.category == "mxfp6")
        #expect(cpuEntry.hitCount == 0)
        #expect(cpuEntry.fallbackCount == 1)
        #expect(cpuEntry.state == .fallback)
        #expect(cpuSnap.customKernelFallbacks == 1)
        #expect(abs(gpuOut - cpuOut).max().item(Float.self) < 1e-4)
    }
}

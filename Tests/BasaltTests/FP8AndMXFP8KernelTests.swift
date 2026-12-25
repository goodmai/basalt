import BasaltCore
import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltInference

@Suite("FP8 E4M3FN, E5M2, and E8M0 CPU Codec", .serialized)
struct FP8CodecCoreTests {
    @Test("All 256 E4M3FN byte values match reference and round-trip exactly")
    func e4m3fnAll256() {
        for raw in 0 ..< 256 {
            let byte = UInt8(raw)
            let decoded = FP8CodecCore.decodeE4M3FN(byte)
            let ref = HFExternalQuantImporter.e4m3Value(forByte: byte)
            if byte == 0x7F || byte == 0xFF {
                #expect(decoded.isNaN)
                #expect(ref.isNaN)
                #expect(FP8CodecCore.encodeE4M3FN(decoded) == (byte & 0x80) | 0x7F)
            } else {
                #expect(decoded.bitPattern == ref.bitPattern)
                #expect(FP8CodecCore.encodeE4M3FN(decoded) == byte)
                #expect(FP8CodecCore.decodeE4M3FNToFloat16(byte) == Float16(decoded))
            }
        }
        #expect(FP8CodecCore.decodeE4M3FN(0x7E) == 448.0)
        #expect(FP8CodecCore.decodeE4M3FN(0xFE) == -448.0)
        #expect(FP8CodecCore.encodeE4M3FN(Float.infinity) == 0x7E)
        #expect(FP8CodecCore.encodeE4M3FN(-Float.infinity) == 0xFE)
        #expect(FP8CodecCore.encodeE4M3FN(Float(1000.0)) == 0x7E)
        #expect(FP8CodecCore.encodeE4M3FN(Float16(1.5)) == FP8CodecCore.encodeE4M3FN(Float(1.5)))
        let subMidpoint: Float = 7.5 / 512.0
        #expect(FP8CodecCore.encodeE4M3FN(subMidpoint) == 0x08)
        #expect(FP8CodecCore.encodeE4M3FN(Float(6.5 / 512.0)) == 0x06)
        #expect(FP8CodecCore.encodeE4M3FN(Float(2.5)) == 0x42)
        #expect(FP8CodecCore.encodeE4M3FN(Float(2.75)) == 0x43)
    }

    @Test("All 256 E5M2 byte values satisfy IEEE semantics and round-trip exactly")
    func e5m2All256() {
        for raw in 0 ..< 256 {
            let byte = UInt8(raw)
            let decoded = FP8CodecCore.decodeE5M2(byte)
            let exp = (byte >> 2) & 0x1F
            let mant = byte & 0x03
            if exp == 31 && mant == 0 {
                #expect(decoded.isInfinite)
                #expect(decoded.sign == ((byte & 0x80) != 0 ? .minus : .plus))
                #expect(FP8CodecCore.encodeE5M2(decoded, saturate: false) == byte)
                #expect(FP8CodecCore.encodeE5M2(decoded, saturate: true) == (byte & 0x80) | 0x7B)
            } else if exp == 31 {
                #expect(decoded.isNaN)
                let reencoded = FP8CodecCore.encodeE5M2(decoded)
                #expect(((reencoded >> 2) & 0x1F) == 31 && (reencoded & 0x03) != 0)
            } else {
                #expect(FP8CodecCore.encodeE5M2(decoded, saturate: false) == byte)
                #expect(FP8CodecCore.decodeE5M2ToFloat16(byte) == Float16(decoded))
            }
        }
        #expect(FP8CodecCore.decodeE5M2(0x7B) == 57344.0)
        #expect(FP8CodecCore.decodeE5M2(0xFB) == -57344.0)
        #expect(FP8CodecCore.decodeE5M2(0x04) == scalbn(Float(1.0), -14))
        #expect(FP8CodecCore.decodeE5M2(0x01) == scalbn(Float(1.0), -16))
        #expect(FP8CodecCore.encodeE5M2(Float(61440.0), saturate: false) == 0x7C)
        #expect(FP8CodecCore.encodeE5M2(Float(61440.0), saturate: true) == 0x7B)
        #expect(FP8CodecCore.encodeE5M2(Float16(1.25)) == FP8CodecCore.encodeE5M2(Float(1.25)))
    }

    @Test("E8M0 edge exponents decode bit-exactly and encode without clipping")
    func e8m0Edges() {
        #expect(FP8CodecCore.decodeE8M0(0).bitPattern == scalbn(Float(1.0), -127).bitPattern)
        #expect(FP8CodecCore.decodeE8M0(1).bitPattern == scalbn(Float(1.0), -126).bitPattern)
        #expect(FP8CodecCore.decodeE8M0(127) == 1.0)
        #expect(FP8CodecCore.decodeE8M0(254) == scalbn(Float(1.0), 127))
        #expect(FP8CodecCore.decodeE8M0(255).isNaN)
        #expect(FP8CodecCore.encodeE8M0(maxAbs: 0, format: .e4m3fn) == 127)
        #expect(FP8CodecCore.encodeE8M0(maxAbs: 448.0, format: .e4m3fn) == 127)
        #expect(FP8CodecCore.encodeE8M0(maxAbs: 448.5, format: .e4m3fn) == 128)
        #expect(FP8CodecCore.encodeE8M0(maxAbs: 224.0, format: .e4m3fn) == 126)
        #expect(FP8CodecCore.encodeE8M0(maxAbs: 225.0, format: .e4m3fn) == 127)
        #expect(FP8CodecCore.encodeE8M0(maxAbs: 57344.0, format: .e5m2) == 127)
        #expect(FP8CodecCore.encodeE8M0(maxAbs: Float.infinity, format: .e4m3fn) == 254)
        #expect(FP8CodecCore.encodeE8M0(maxAbs: Float.nan, format: .e4m3fn) == 255)
        #expect(FP8CodecCore.encodeE8M0(maxAbs: Float.leastNonzeroMagnitude, format: .e4m3fn) == 0)
    }

    @Test("Quantization helpers enforce strict bounds checks with typed errors")
    func boundsErrors() {
        #expect(throws: FP8CodecError.invalidDimensions(rows: 0, cols: 4)) {
            _ = try FP8CodecCore.quantizePerTensor([], rows: 0, cols: 4, format: .e4m3fn)
        }
        #expect(throws: FP8CodecError.elementCountMismatch(expected: 8, actual: 3)) {
            _ = try FP8CodecCore.quantizePerChannel([1, 2, 3], rows: 2, cols: 4, format: .e5m2)
        }
        #expect(throws: FP8CodecError.invalidMXFP8Columns(cols: 30)) {
            _ = try FP8CodecCore.quantizeMXFP8([Float](repeating: 1, count: 30), rows: 1, cols: 30)
        }
        let badMatrix = FP8QuantizedMatrix(
            codes: [0, 0, 0, 0], scales: [1, 2], rows: 2, cols: 2, format: .e4m3fn, granularity: .perTensor
        )
        #expect(throws: FP8CodecError.scaleCountMismatch(expected: 1, actual: 2)) {
            _ = try FP8CodecCore.dequantize(badMatrix)
        }
        #expect(throws: FP8CodecError.inputLengthMismatch(expected: 2, actual: 5)) {
            let ok = FP8QuantizedMatrix(
                codes: [0, 0, 0, 0], scales: [1], rows: 2, cols: 2, format: .e4m3fn, granularity: .perTensor
            )
            _ = try FP8CodecCore.referenceGEMV(x: [1, 2, 3, 4, 5], matrix: ok)
        }
    }
}

@Suite("FP8 and MXFP8 Pure-ALU Metal Kernel Parity", .serialized)
struct FP8AndMXFP8KernelTests {
    private static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var best: Float = 0
        for i in 0 ..< a.count {
            let d = abs(a[i] - b[i])
            if d.isNaN { return .infinity }
            if d > best { best = d }
        }
        return best
    }

    @Test("Metal pure-ALU decode matches all 256 E4M3FN and E5M2 values bit-exactly")
    func metalDecodeAll256() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let status = FP8MetalKernels.nativeKernelStatus()
        #expect(status.gpuAvailable)
        #expect(status.kernelsRegistered.count == 4)
        let bytes = MLXArray((0 ..< 256).map(UInt8.init), [16, 16])
        let unitScale = MLXArray([Float(1.0)])
        for format in FP8Format.allCases {
            for dtype in [DType.float16, DType.bfloat16] {
                let typed = try #require(FP8MetalKernels.dequantizeFP8(
                    codes: bytes, scales: unitScale, granularity: .perTensor, format: format, outputDType: dtype
                ))
                eval(typed)
                #expect(typed.dtype == dtype && typed.shape == [16, 16])
            }
            let gpu = try #require(FP8MetalKernels.dequantizeFP8(
                codes: bytes, scales: unitScale, granularity: .perTensor, format: format, outputDType: .float32
            ))
            eval(gpu)
            let got = gpu.asArray(Float.self)
            for raw in 0 ..< 256 {
                let ref = FP8CodecCore.decode(UInt8(raw), format: format)
                if ref.isNaN {
                    #expect(got[raw].isNaN)
                } else {
                    #expect(got[raw].bitPattern == ref.bitPattern)
                }
            }
        }
    }

    @Test("Metal FP8 GEMV matches CPU reference across formats, granularities, and odd shapes",
          arguments: FP8Format.allCases, FP8ScaleGranularity.allCases)
    func metalFP8GemvParity(format: FP8Format, granularity: FP8ScaleGranularity) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let shapes: [(Int, Int)] = [(1, 1), (3, 7), (7, 17), (17, 33), (33, 65)]
        let key = MLXRandom.key(241748)
        for (idx, (rows, cols)) in shapes.enumerated() {
            let wk = MLXRandom.key(UInt64(100 + idx))
            let weights = MLXRandom.normal([rows, cols], dtype: .float32, key: wk).asArray(Float.self)
            let x = MLXRandom.normal([cols], dtype: .float32, key: key).asArray(Float.self)
            let q = switch granularity {
            case .perTensor:
                try FP8CodecCore.quantizePerTensor(weights, rows: rows, cols: cols, format: format)
            case .perChannel:
                try FP8CodecCore.quantizePerChannel(weights, rows: rows, cols: cols, format: format)
            }
            let ref = try FP8CodecCore.referenceGEMV(x: x, matrix: q)
            let gpu = try #require(FP8MetalKernels.gemvFP8(
                x: MLXArray(x),
                codes: MLXArray(q.codes, [rows, cols]),
                scales: MLXArray(q.scales),
                granularity: granularity,
                format: format
            ))
            eval(gpu)
            #expect(Self.maxAbsDiff(gpu.asArray(Float.self), ref) < 1e-4)
        }
    }

    @Test("Metal MXFP8 dequant and GEMV match CPU reference including E8M0 extremes and NaN")
    func metalMXFP8ParityAndEdges() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let shapes: [(Int, Int)] = [(1, 32), (3, 64), (7, 96), (19, 160)]
        for format in FP8Format.allCases {
            for (idx, (rows, cols)) in shapes.enumerated() {
                let w = MLXRandom.normal([rows, cols], dtype: .float32, key: MLXRandom.key(UInt64(300 + idx))).asArray(Float.self)
                let x = MLXRandom.normal([3, cols], dtype: .float32, key: MLXRandom.key(UInt64(400 + idx))).asArray(Float.self)
                let q = try FP8CodecCore.quantizeMXFP8(w, rows: rows, cols: cols, format: format)
                let codesArr = MLXArray(q.codes, [rows, cols])
                let scalesArr = MLXArray(q.e8m0Scales, [rows, q.blocksPerRow])
                let deqGPU = try #require(FP8MetalKernels.dequantizeMXFP8(codes: codesArr, e8m0Scales: scalesArr, format: format))
                eval(deqGPU)
                let deqRef = try FP8CodecCore.dequantizeMXFP8(q)
                #expect(Self.maxAbsDiff(deqGPU.asArray(Float.self), deqRef) == 0)
                let gemvGPU = try #require(FP8MetalKernels.gemvMXFP8(x: MLXArray(x, [3, cols]), codes: codesArr, e8m0Scales: scalesArr, format: format))
                eval(gemvGPU)
                let got = gemvGPU.asArray(Float.self)
                for b in 0 ..< 3 {
                    let xSlice = Array(x[b * cols ..< (b + 1) * cols])
                    let ref = try FP8CodecCore.referenceMXFP8GEMV(x: xSlice, matrix: q)
                    let gotSlice = Array(got[b * rows ..< (b + 1) * rows])
                    #expect(Self.maxAbsDiff(gotSlice, ref) < 1e-3)
                }
            }
        }
        let edgeCodes = MLXArray([UInt8](repeating: FP8CodecCore.encodeE4M3FN(Float(2.0)), count: 3 * 32), [3, 32])
        let edgeScales = MLXArray([UInt8(0), UInt8(127), UInt8(255)], [3, 1])
        let edgeX = MLXArray([Float](repeating: 1.0, count: 32))
        let edgeOut = try #require(FP8MetalKernels.gemvMXFP8(x: edgeX, codes: edgeCodes, e8m0Scales: edgeScales, format: .e4m3fn))
        eval(edgeOut)
        let values = edgeOut.asArray(Float.self)
        #expect(values[0] == scalbn(Float(64.0), -127))
        #expect(values[1] == 64.0)
        #expect(values[2].isNaN)
        #expect(FP8MetalKernels.dequantizeMXFP8(codes: edgeCodes, e8m0Scales: MLXArray([UInt8(127)], [1, 1])) == nil)
        #expect(FP8MetalKernels.gemvFP8(x: edgeX, codes: MLXArray([UInt8](repeating: 0, count: 4), [2, 2]), scales: MLXArray([Float(1)]), granularity: .perTensor, format: .e4m3fn) == nil)
    }

    @Test("Zero rows and FP16 activations produce finite matching outputs without NaN")
    func zeroRowAndFloat16() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let weights = [Float](repeating: 0, count: 4 * 32)
        let x = MLXRandom.normal([32], dtype: .float32, key: MLXRandom.key(991)).asArray(Float.self)
        let q = try FP8CodecCore.quantizeMXFP8(weights, rows: 4, cols: 32, format: .e4m3fn)
        let gpu = try #require(FP8MetalKernels.gemvMXFP8(
            x: MLXArray(x).asType(.float16),
            codes: MLXArray(q.codes, [4, 32]),
            e8m0Scales: MLXArray(q.e8m0Scales, [4, 1]),
            format: .e4m3fn
        ))
        eval(gpu)
        let out = gpu.asType(.float32).asArray(Float.self)
        #expect(out.allSatisfy { $0 == 0 && !$0.isNaN })
    }

    @Test("TinyModel weights round-trip through FP8 and MXFP8 export helpers and directory writer")
    func tinyModelExportRoundTrip() async throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        for mode in FP8ExportMode.allCases {
            let encoded = try UniversalModelConverter.encodeFP8WeightsInMemory(flat, mode: mode, granularity: .perChannel)
            #expect(encoded.quantizedCount > 0)
            let cfg = UniversalModelConverter.buildFP8QuantizationConfig(mode: mode, granularity: .perChannel)
            #expect(cfg["quant_method"] as? String == mode.quantMethodName)
            #expect(cfg["fmt"] as? String == mode.format.hfFormatName)
            if Device.defaultDevice() == .gpu {
                guard let sampleKey = flat.keys.sorted().first(where: { encoded.weights[$0]?.dtype == .uint8 }),
                      let orig = flat[sampleKey],
                      let codes = encoded.weights[sampleKey] else {
                    Issue.record("missing quantized tensor for \(mode.rawValue)")
                    return
                }
                let stem = String(sampleKey.dropLast(".weight".count))
                let deq: MLXArray? = if mode.isMXFP8, let scales = encoded.weights[stem + ".weight_scale_inv"] {
                    FP8MetalKernels.dequantizeMXFP8(codes: codes, e8m0Scales: scales, format: mode.format)
                } else if let scales = encoded.weights[stem + ".weight_scale"] {
                    FP8MetalKernels.dequantizeFP8(codes: codes, scales: scales, granularity: .perChannel, format: mode.format)
                } else {
                    nil
                }
                let resolved = try #require(deq)
                eval(resolved, orig)
                let origF32 = orig.asType(.float32)
                let origMax = abs(origF32).max().item(Float.self)
                let diff = abs(resolved - origF32).max().item(Float.self)
                #expect(diff.isFinite && diff <= max(Float(1e-3), Float(0.15) * origMax))
            }
        }
        let tempRoot = FileManager.default.temporaryDirectory.appending(path: "basalt-fp8-test-\(UUID().uuidString)")
        let srcDir = tempRoot.appending(component: "src")
        let outDir = tempRoot.appending(component: "out")
        defer { try? FileManager.default.removeItem(at: tempRoot) }
        try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
        try Data(TinyModel.Family.qwen3Small.config.utf8).write(to: srcDir.appending(component: "config.json"))
        try save(arrays: flat, metadata: ["format": "mlx"], url: srcDir.appending(component: "model.safetensors"))
        let req = FP8ExportRequest(mode: .mxfp8, sourceURL: srcDir, outputURL: outDir)
        let summary = try await UniversalModelConverter.convertFP8Directory(request: req)
        #expect(summary.shards >= 1 && summary.bytesAfter > 0)
        let cfgData = try Data(contentsOf: outDir.appending(component: "config.json"))
        let cfgJSON = try #require(try JSONSerialization.jsonObject(with: cfgData) as? [String: Any])
        let quant = try #require(cfgJSON["quantization_config"] as? [String: Any])
        #expect(quant["quant_method"] as? String == "mxfp8")
        #expect(quant["group_size"] as? Int == 32)
    }
}

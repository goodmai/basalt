import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum E5M2RefFixtures {
    struct BlockSpec: Sendable {
        let rows: Int
        let cols: Int
        let blockM: Int
        let blockN: Int
        let scaleCols: Int
        let scaleMode: BlockFP8ScaleMode
    }

    struct MatmulSpec: Sendable {
        let batch: Int
        let rows: Int
        let cols: Int
    }

    struct ParityCase {
        let shape: (rows: Int, cols: Int)
        let block: (m: Int, n: Int)
        let scaleShape: [Int]
        let mode: BlockFP8ScaleMode
        let dtype: DType
        let withBias: Bool
    }

    static func deterministicE5M2Bytes(rows: Int, cols: Int, seed: Int) -> [UInt8] {
        let palette: [UInt8] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x1C, 0x2C, 0x34,
            0x38, 0x3A, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x4C,
            0x80, 0x81, 0x82, 0x83, 0x84, 0x9C, 0xAC, 0xB4,
            0xB8, 0xBA, 0xBC, 0xBE, 0xC0, 0xC2, 0xC4, 0xCC,
        ]
        let count = rows * cols
        var out = [UInt8]()
        out.reserveCapacity(count)
        for idx in 0 ..< count {
            out.append(palette[(idx * 13 + seed * 19) % palette.count])
        }
        return out
    }

    static func cpuDequantize(codes: [UInt8], scales: [Float], spec: BlockSpec) -> [Float] {
        var out = [Float](repeating: 0, count: spec.rows * spec.cols)
        for r in 0 ..< spec.rows {
            for c in 0 ..< spec.cols {
                let s: Float = switch spec.scaleMode {
                case .perTensor: scales[0]
                case .perChannel: scales[r]
                case .block2D: scales[(r / spec.blockM) * spec.scaleCols + (c / spec.blockN)]
                }
                out[r * spec.cols + c] = FP8CodecCore.decodeE5M2(codes[r * spec.cols + c]) * s
            }
        }
        return out
    }

    static func cpuMatmul(x: [Float], weight: [Float], bias: [Float]?, spec: MatmulSpec) -> [Float] {
        var out = [Float](repeating: 0, count: spec.batch * spec.rows)
        for m in 0 ..< spec.batch {
            for r in 0 ..< spec.rows {
                var acc: Float = 0
                for c in 0 ..< spec.cols {
                    acc = fma(weight[r * spec.cols + c], x[m * spec.cols + c], acc)
                }
                if let bias { acc += bias[r] }
                out[m * spec.rows + r] = acc
            }
        }
        return out
    }

    static func quantizeBlock2DE5M2(
        _ dense: MLXArray,
        blockM: Int,
        blockN: Int
    ) -> (codes: MLXArray, scales: MLXArray, cpuDense: MLXArray) {
        let rows = dense.dim(0)
        let cols = dense.dim(1)
        let sr = (rows + blockM - 1) / blockM
        let sc = (cols + blockN - 1) / blockN
        let host = contiguous(dense.asType(.float32)).asArray(Float.self)
        var codes = [UInt8](repeating: 0, count: rows * cols)
        var scales = [Float](repeating: 1, count: sr * sc)
        var deq = [Float](repeating: 0, count: rows * cols)
        for br in 0 ..< sr {
            for bc in 0 ..< sc {
                let (r0, r1) = (br * blockM, min(rows, (br + 1) * blockM))
                let (c0, c1) = (bc * blockN, min(cols, (bc + 1) * blockN))
                var amax: Float = 0
                for r in r0 ..< r1 { for c in c0 ..< c1 { amax = max(amax, abs(host[r * cols + c])) } }
                let scale = amax > 0 ? (amax / FP8Format.e5m2.maxFinite) : 1.0
                scales[br * sc + bc] = scale
                for r in r0 ..< r1 {
                    for c in c0 ..< c1 {
                        let code = FP8CodecCore.encodeE5M2(host[r * cols + c] / scale, saturate: true)
                        codes[r * cols + c] = code
                        deq[r * cols + c] = FP8CodecCore.decodeE5M2(code) * scale
                    }
                }
            }
        }
        return (MLXArray(codes, [rows, cols]), MLXArray(scales, [sr, sc]), MLXArray(deq, [rows, cols]))
    }

    static func writeDenseTinyQwen3(to dir: URL, dtype: DType = .bfloat16) throws -> Data {
        let baseData = Data(TinyModel.Family.qwen3Small.config.utf8)
        var json = try #require(try JSONSerialization.jsonObject(with: baseData) as? [String: Any])
        json["model_type"] = "qwen3"
        json["torch_dtype"] = dtype == .float32 ? "float32" : "bfloat16"
        let configData = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
        try configData.write(to: dir.appending(component: "config.json"))
        let baseModel = try TinyModel.make(.qwen3Small)
        let flat = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened().map { ($0.0, $0.1.asType(dtype)) })
        try save(arrays: flat, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        return configData
    }

    static func cpuReferenceWeights(from convertedDir: URL, dtype: DType) throws -> [String: MLXArray] {
        let arrays = try loadArrays(url: convertedDir.appending(component: "model.safetensors"))
        var ref: [String: MLXArray] = [:]
        for key in arrays.keys.sorted() where !key.hasSuffix(".weight_scale") && !key.hasSuffix(".weight_scale_inv") {
            guard let tensor = arrays[key] else { continue }
            if key.hasSuffix(".weight"), tensor.dtype == .uint8 {
                let stem = String(key.dropLast(".weight".count))
                let scale = try #require(arrays[stem + ".weight_scale"] ?? arrays[stem + ".weight_scale_inv"])
                let codes = contiguous(tensor).asArray(UInt8.self)
                let scales = contiguous(scale.asType(.float32)).asArray(Float.self)
                let mode: BlockFP8ScaleMode = scale.size == 1 ? .perTensor : .perChannel
                let spec = BlockSpec(rows: tensor.dim(0), cols: tensor.dim(1), blockM: 0, blockN: 0, scaleCols: 1, scaleMode: mode)
                ref[key] = MLXArray(cpuDequantize(codes: codes, scales: scales, spec: spec), tensor.shape).asType(dtype)
            } else {
                ref[key] = tensor.asType(dtype)
            }
        }
        return ref
    }

    static func writeBlock2DE5M2Checkpoint(
        to dir: URL,
        blockSize: Int = 32
    ) throws -> (configData: Data, checkpoint: [String: MLXArray], refWeights: [String: MLXArray]) {
        let baseData = Data(TinyModel.Family.qwen3Small.config.utf8)
        var json = try #require(try JSONSerialization.jsonObject(with: baseData) as? [String: Any])
        json["model_type"] = "qwen3"
        json["torch_dtype"] = "float32"
        json["quantization_config"] = [
            "activation_scheme": "dynamic",
            "fmt": "float8_e5m2",
            "quant_method": "fp8",
            "weight_block_size": [blockSize, blockSize],
            "modules_to_not_convert": ["lm_head"],
        ] as [String: Any]
        let cfgData = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
        try cfgData.write(to: dir.appending(component: "config.json"))

        let baseModel = try TinyModel.make(.qwen3Small)
        let params = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened())
        var checkpoint: [String: MLXArray] = [:]
        var refWeights: [String: MLXArray] = [:]
        for key in params.keys.sorted() {
            guard let tensor = params[key] else { continue }
            if key.hasSuffix(".weight"), tensor.ndim == 2, !key.contains("embed_tokens"), !key.hasPrefix("lm_head") {
                let stem = String(key.dropLast(".weight".count))
                let q = quantizeBlock2DE5M2(tensor, blockM: blockSize, blockN: blockSize)
                checkpoint[key] = q.codes
                checkpoint[stem + ".weight_scale_inv"] = q.scales
                refWeights[key] = q.cpuDense
            } else {
                let cast = tensor.asType(.float32)
                checkpoint[key] = cast
                refWeights[key] = cast
            }
        }
        try save(arrays: checkpoint, metadata: ["format": "pt"], url: dir.appending(component: "model.safetensors"))
        return (cfgData, checkpoint, refWeights)
    }
}

@Suite("Native FP8 E5M2 BlockFP8Linear & HFBlockFP8NativeLoader Parity (#1779, #1748)", .serialized)
struct BlockFP8E5M2NativeLoaderTests {
    @Test("All 256 E5M2 bytes decode identically to FP8CodecCore.decodeE5M2 in VEC16 and scalar Metal kernels and CPU fallback")
    func all256E5M2BytesBitExactParity() throws {
        let allBytes = (0 ..< 256).map(UInt8.init)
        let scale = MLXArray([Float(1.0)], [1])
        let vecLayer = try BlockFP8Linear(
            weight: MLXArray(allBytes, [16, 16]), weightScaleInv: scale, bias: nil, blockM: 0, blockN: 0, format: .e5m2
        )
        #expect(vecLayer.format == .e5m2)
        #expect(vecLayer.layout.isVec16Eligible)

        var paddedBytes = [UInt8](repeating: 0, count: 16 * 17)
        for r in 0 ..< 16 {
            for c in 0 ..< 16 { paddedBytes[r * 17 + c] = allBytes[r * 16 + c] }
        }
        let scalarLayer = try BlockFP8Linear(
            weight: MLXArray(paddedBytes, [16, 17]), weightScaleInv: scale, bias: nil, blockM: 0, blockN: 0, format: .e5m2
        )
        #expect(!scalarLayer.layout.isVec16Eligible)

        let vecGPU = vecLayer.dequantizedWeight(dtype: .float32)
        let scalarGPU = scalarLayer.dequantizedWeight(dtype: .float32)
        let cpuOut = Device.withDefaultDevice(.cpu) { vecLayer.dequantizedWeight(dtype: .float32) }
        eval(vecGPU, scalarGPU, cpuOut)

        let vecVals = vecGPU.flattened().asArray(Float.self)
        let scalarVals = scalarGPU.flattened().asArray(Float.self)
        let cpuVals = cpuOut.flattened().asArray(Float.self)
        try #require(vecVals.count == 256 && scalarVals.count == 16 * 17 && cpuVals.count == 256)

        for raw in 0 ..< 256 {
            let ref = FP8CodecCore.decodeE5M2(UInt8(raw))
            let scalarVal = scalarVals[(raw / 16) * 17 + (raw % 16)]
            if ref.isNaN {
                #expect(vecVals[raw].isNaN && scalarVal.isNaN && cpuVals[raw].isNaN, "byte=\(raw)")
            } else {
                #expect(vecVals[raw].bitPattern == ref.bitPattern, "vec byte=\(raw)")
                #expect(scalarVal.bitPattern == ref.bitPattern, "scalar byte=\(raw)")
                #expect(cpuVals[raw].bitPattern == ref.bitPattern, "cpu byte=\(raw)")
            }
        }
        #expect(vecVals[0x3C] == 1.0 && vecVals[0x38] == 0.5 && vecVals[0x7B] == 57344.0 && vecVals[0xFB] == -57344.0)
        #expect(vecVals[0x01] == scalbn(Float(1.0), -16) && vecVals[0x83] == -Float(3.0) * scalbn(Float(1.0), -16))

        let e4Layer = try BlockFP8Linear(
            weight: MLXArray([UInt8](repeating: 0x3C, count: 16), [1, 16]),
            weightScaleInv: scale, bias: nil, blockM: 0, blockN: 0, format: .e4m3fn
        )
        let e5Layer = try BlockFP8Linear(
            weight: MLXArray([UInt8](repeating: 0x3C, count: 16), [1, 16]),
            weightScaleInv: scale, bias: nil, blockM: 0, blockN: 0, format: .e5m2
        )
        let ones = MLXArray.ones([1, 16], dtype: .float32)
        let e4Out = e4Layer(ones)
        let e5Out = e5Layer(ones)
        eval(e4Out, e5Out)
        let e4Val = try #require(e4Out.flattened().asArray(Float.self).first)
        let e5Val = try #require(e5Out.flattened().asArray(Float.self).first)
        #expect(abs(e4Val - 24.0) < 1e-4)
        #expect(abs(e5Val - 16.0) < 1e-4)
    }

    @Test("E5M2 dequant and matmul match CPU FP8CodecCore across tensor, channel, and block2D for M=1, M=4, and M=17 with subnormals and negatives")
    func e5m2MatmulParityAcrossGranularitiesAndBatchSizes() throws {
        let cases: [E5M2RefFixtures.ParityCase] = [
            E5M2RefFixtures.ParityCase(shape: (32, 64), block: (0, 0), scaleShape: [1], mode: .perTensor, dtype: .float32, withBias: true),
            E5M2RefFixtures.ParityCase(shape: (32, 64), block: (0, 0), scaleShape: [32, 1], mode: .perChannel, dtype: .float32, withBias: true),
            E5M2RefFixtures.ParityCase(shape: (32, 64), block: (0, 0), scaleShape: [32, 1], mode: .perChannel, dtype: .bfloat16, withBias: true),
            E5M2RefFixtures.ParityCase(shape: (48, 64), block: (32, 32), scaleShape: [2, 2], mode: .block2D, dtype: .float16, withBias: false),
            E5M2RefFixtures.ParityCase(shape: (7, 13), block: (0, 0), scaleShape: [1], mode: .perTensor, dtype: .float32, withBias: true),
            E5M2RefFixtures.ParityCase(shape: (13, 33), block: (8, 16), scaleShape: [2, 3], mode: .block2D, dtype: .float32, withBias: false),
        ]
        let (_, status) = try BlockFP8MetalKernel.withIsolatedMetrics {
            for (idx, c) in cases.enumerated() {
                let (rows, cols) = c.shape
                let (bm, bn) = c.block
                let bytes = E5M2RefFixtures.deterministicE5M2Bytes(rows: rows, cols: cols, seed: idx + 1)
                let w = MLXArray(bytes, [rows, cols])
                let s = BlockFP8TestFixtures.deterministicScales(shape: c.scaleShape, dtype: .float32, seed: idx + 5)
                let b = c.withBias ? BlockFP8TestFixtures.deterministicBias(rows: rows, dtype: c.dtype, seed: idx + 9) : nil
                let layer = try BlockFP8Linear(weight: w, weightScaleInv: s, bias: b, blockM: bm, blockN: bn, format: .e5m2)
                #expect(layer.layout.scaleMode == c.mode && layer.format == .e5m2)

                let scaleCols = c.mode == .block2D ? c.scaleShape[1] : 1
                let bSpec = E5M2RefFixtures.BlockSpec(
                    rows: rows, cols: cols, blockM: bm, blockN: bn, scaleCols: scaleCols, scaleMode: c.mode
                )
                let cpuW = E5M2RefFixtures.cpuDequantize(codes: bytes, scales: s.flattened().asArray(Float.self), spec: bSpec)
                let typedRefW = MLXArray(cpuW, [rows, cols]).asType(c.dtype)
                let cpuB = b.map { $0.asType(.float32).flattened().asArray(Float.self) }

                for m in [1, 4, 17] {
                    let x = BlockFP8TestFixtures.deterministicInput(shape: [m, cols], dtype: c.dtype, seed: UInt64(idx * 31 + m))
                    let got = layer(x)
                    if c.dtype == .float32 {
                        eval(got)
                        let xHost = contiguous(x).asArray(Float.self)
                        let ref = E5M2RefFixtures.cpuMatmul(
                            x: xHost, weight: cpuW, bias: cpuB, spec: E5M2RefFixtures.MatmulSpec(batch: m, rows: rows, cols: cols)
                        )
                        let diff = try BlockFP8TestFixtures.maxAbsDiff(got.flattened().asArray(Float.self), ref)
                        #expect(diff < 1e-3, "case=\(idx) M=\(m) diff=\(diff)")
                    } else {
                        var ref = MLX.matmul(x, typedRefW.T)
                        if let b { ref = ref + b }
                        eval(got, ref)
                        let diff = try BlockFP8TestFixtures.maxAbsDiff(got, ref)
                        let scaleMag = max(abs(ref.asType(.float32)).max().item(Float.self), 1.0)
                        let tol: Float = c.dtype == .float16 ? 5e-3 : 2e-2
                        #expect(diff <= scaleMag * tol, "case=\(idx) M=\(m) diff=\(diff) mag=\(scaleMag)")
                    }
                }
            }
        }
        if status.gpuAvailable {
            #expect(status.gemvDispatches == 12 && status.dequantDispatches == 6 && status.fallbackDispatches == 0)
        }
    }

    @Test("E5M2 BlockFP8Linear preserves format across CPU fallback, training mode, SpectralLoRAMath, and update(parameters:)")
    func e5m2PreservesFormatAcrossFallbacksAndUpdate() throws {
        let bytes = E5M2RefFixtures.deterministicE5M2Bytes(rows: 16, cols: 32, seed: 77)
        let w = MLXArray(bytes, [16, 32])
        let s = BlockFP8TestFixtures.deterministicScales(shape: [1], dtype: .float32, seed: 78)
        let layer = try BlockFP8Linear(weight: w, weightScaleInv: s, bias: nil, blockM: 0, blockN: 0, format: .e5m2)
        let x = BlockFP8TestFixtures.deterministicInput(shape: [2, 32], dtype: .float32, seed: 79)

        let gpuOut = layer(x)
        let cpuOut = Device.withDefaultDevice(.cpu) { layer(x) }
        layer.train(true)
        let trainOut = layer(x)
        layer.train(false)
        let spectralDense = SpectralLoRAMath.baseDenseWeight(of: layer)
        eval(gpuOut, cpuOut, trainOut, spectralDense)

        #expect(try BlockFP8TestFixtures.maxAbsDiff(gpuOut, cpuOut) < 1e-4)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(gpuOut, trainOut) < 1e-4)
        let spec = E5M2RefFixtures.BlockSpec(rows: 16, cols: 32, blockM: 0, blockN: 0, scaleCols: 1, scaleMode: .perTensor)
        let cpuRefW = E5M2RefFixtures.cpuDequantize(codes: bytes, scales: s.flattened().asArray(Float.self), spec: spec)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(spectralDense.flattened().asArray(Float.self), cpuRefW) < 1e-5)

        let scaledUp = s * Float(2.0)
        try layer.update(parameters: ModuleParameters.unflattened(["weight": w, "weight_scale_inv": scaledUp]), verify: [.all])
        #expect(layer.format == .e5m2)
        let afterUpdate = layer(x)
        eval(afterUpdate)
        #expect(try BlockFP8TestFixtures.maxAbsDiff(afterUpdate, gpuOut * Float(2.0)) < 1e-3)
    }
}

extension BlockFP8E5M2NativeLoaderTests {
    @Test("End-to-end UniversalModelConverter fp8:e5m2 tensor and channel checkpoints load via HFBlockFP8NativeLoader with zero unhandled keys (#228, #1779)")
    func converterE5M2RoundtripLoadsNativelyOnTinyQwen3() async throws {
        #expect(HFBlockFP8NativeLoader.resolveFP8Format("e5m2") == .e5m2)
        #expect(HFBlockFP8NativeLoader.resolveFP8Format("float8_e5m2") == .e5m2)
        #expect(HFBlockFP8NativeLoader.resolveFP8Format("E5M2") == .e5m2)
        #expect(HFBlockFP8NativeLoader.resolveFP8Format("e4m3") == .e4m3fn)
        #expect(HFBlockFP8NativeLoader.resolveFP8Format("float8_e4m3fn") == .e4m3fn)
        #expect(HFBlockFP8NativeLoader.resolveFP8Format("e4m3fnuz") == nil)

        let root = try BlockFP8TestFixtures.makeTempDirectory("e5m2-convert-e2e")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDir = root.appending(component: "dense-src")
        try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
        _ = try E5M2RefFixtures.writeDenseTinyQwen3(to: srcDir, dtype: .bfloat16)

        let prompt: [Int32] = [3, 7, 11, 15, 19, 23]
        for gran in [FP8ScaleGranularity.perTensor, .perChannel] {
            let outDir = root.appending(component: "e5m2-\(gran.rawValue)")
            let req = FP8ExportRequest(mode: .fp8E5M2, granularity: gran, sourceURL: srcDir, outputURL: outDir)
            _ = try await UniversalModelConverter.convertFP8Directory(request: req)
            #expect(HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: outDir))

            let container = try #require(
                try await HFBlockFP8NativeLoader.loadContainer(from: outDir, tokenizerLoader: ByteTokenizerLoader())
            )
            let cfgData = try Data(contentsOf: outDir.appending(component: "config.json"))
            let refWeights = try E5M2RefFixtures.cpuReferenceWeights(from: outDir, dtype: .bfloat16)
            let refModel = Qwen3Model(try JSONDecoder.json5().decode(Qwen3Configuration.self, from: cfgData))
            try refModel.update(parameters: ModuleParameters.unflattened(refWeights), verify: [.all])
            try refModel.prepare()
            eval(refModel)
            let refRun = try BlockFP8TestFixtures.runPrefillAndDecode(model: refModel, prompt: prompt, decodeSteps: 3)

            let expectedMode: BlockFP8ScaleMode = gran == .perTensor ? .perTensor : .perChannel
            let (actual, status) = try await BlockFP8MetalKernel.withIsolatedMetrics {
                try await container.perform { ctx -> (Int, Bool, Bool, [Int], Float) in
                    let fp8Layers = ctx.model.leafModules().flattened().compactMap { $0.1 as? BlockFP8Linear }
                    let allE5M2 = fp8Layers.allSatisfy { $0.format == .e5m2 }
                    let allMode = fp8Layers.allSatisfy { $0.layout.scaleMode == expectedMode }
                    let run = try BlockFP8TestFixtures.runPrefillAndDecode(model: ctx.model, prompt: prompt, decodeSteps: 3)
                    let maxDiff = max(
                        try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, refRun.prefillFlat),
                        try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, refRun.decodeFlats)
                    )
                    return (fp8Layers.count, allE5M2, allMode, run.greedyTokens, maxDiff)
                }
            }
            #expect(actual.0 == 14 && actual.1 && actual.2)
            #expect(actual.3 == refRun.greedyTokens)
            #expect(actual.4 < 5e-2)
            if status.gpuAvailable {
                #expect(status.gemvDispatches > 0 && status.fallbackDispatches == 0)
            }
        }
    }

    @Test("End-to-end HF float8_e5m2 2D block checkpoint with weight_scale_inv and dequantizeWeights fallback match CPU E5M2 reference (#228)")
    func externalFloat8E5M2BlockCheckpointAndDequantWeightsParity() async throws {
        let dir = try BlockFP8TestFixtures.makeTempDirectory("float8-e5m2-block32")
        defer { try? FileManager.default.removeItem(at: dir) }

        let built = try E5M2RefFixtures.writeBlock2DE5M2Checkpoint(to: dir, blockSize: 32)
        #expect(HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: dir))

        let deqCheck = try HFBlockFP8NativeLoader.dequantizeWeights(
            built.checkpoint,
            config: HFStandaloneFP8Config(fmt: "float8_e5m2", weightBlockSize: HFWeightBlockSize(rows: 32, cols: 32), ignoredModules: ["lm_head"]),
            dtype: .float32
        )
        let sampleKey = "model.layers.0.mlp.down_proj.weight"
        #expect(try BlockFP8TestFixtures.maxAbsDiff(try #require(deqCheck[sampleKey]), try #require(built.refWeights[sampleKey])) < 1e-5)

        let container = try #require(
            try await HFBlockFP8NativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
        )
        let refModel = Qwen3Model(try JSONDecoder.json5().decode(Qwen3Configuration.self, from: built.configData))
        try refModel.update(parameters: ModuleParameters.unflattened(built.refWeights), verify: [.all])
        try refModel.prepare()
        eval(refModel)

        let prompt: [Int32] = [2, 6, 10, 14, 18, 22, 26, 30, 34, 38]
        let refRun = try BlockFP8TestFixtures.runPrefillAndDecode(model: refModel, prompt: prompt, decodeSteps: 4)
        let (actual, status) = try await BlockFP8MetalKernel.withIsolatedMetrics {
            try await container.perform { ctx -> (Int, Bool, Bool, [Int], Float) in
                let fp8Layers = ctx.model.leafModules().flattened().compactMap { $0.1 as? BlockFP8Linear }
                let allE5M2 = fp8Layers.allSatisfy { $0.format == .e5m2 }
                let allBlock = fp8Layers.allSatisfy { $0.layout.scaleMode == .block2D }
                let run = try BlockFP8TestFixtures.runPrefillAndDecode(model: ctx.model, prompt: prompt, decodeSteps: 4)
                let maxDiff = max(
                    try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, refRun.prefillFlat),
                    try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, refRun.decodeFlats)
                )
                return (fp8Layers.count, allE5M2, allBlock, run.greedyTokens, maxDiff)
            }
        }
        #expect(actual.0 == 14 && actual.1 && actual.2)
        #expect(actual.3 == refRun.greedyTokens)
        #expect(actual.4 < 1e-3)
        if status.gpuAvailable {
            #expect(status.dequantDispatches == 14 && status.gemvDispatches == 56 && status.fallbackDispatches == 0)
        }
    }
}

import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@Suite("Wave 24+25 public converter roundtrips and TinyModel Metal parity (#228, #1748, #1750, #1759, #1760)")
struct Wave2425TinyModelParityTests {
    @Test("H1: standalone fp8 fmt=e5m2 directory roundtrip decodes 0x3C as 1.0 (not E4M3 1.5)")
    func standaloneFP8E5M2DirectoryRoundtrip() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-h1-e5m2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        let dst = root.appending(component: "dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"fp8","fmt":"e5m2","activation_scheme":"dynamic"}}"#.utf8)
            .write(to: src.appending(component: "config.json"))
        let w = MLXArray([UInt8]([0x3C, 0x40, 0xBC, 0xC0]), [2, 2])
        let s = MLXArray([Float(1.0)], [1])
        try save(arrays: ["model.layers.0.proj.weight": w, "model.layers.0.proj.weight_scale_inv": s], url: src.appending(component: "model.safetensors"))
        let detected = try UniversalSourceReader.detect(at: src)
        #expect(detected.format == "hf:fp8:e5m2")
        let summary = try HFExternalQuantImporter.exportCanonicalDense(from: src, to: dst, dtype: .float32)
        #expect(summary.outputTensors == 1)
        let dense = try #require(try loadArrays(url: dst.appending(component: "model.safetensors"))["model.layers.0.proj.weight"])
        eval(dense)
        #expect(dense.asArray(Float.self) == [1.0, 2.0, -1.0, -2.0])
    }

    @Test("H2: explicit fp8_e4m3, fp8_e5m2, fp8:e4m3, fp8:e5m2, mxfp6:e3m2, and mxfp6:e2m3 round-trip with value parity")
    func explicitFP8AndMXFP6CanonicalRoundtrips() async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-h2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let baseSrc = root.appending(component: "base")
        try FileManager.default.createDirectory(at: baseSrc, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","torch_dtype":"bfloat16"}"#.utf8)
            .write(to: baseSrc.appending(component: "config.json"))
        let w = (MLXRandom.normal([8, 64], key: MLXRandom.key(2425)) * Float(0.25)).asType(.bfloat16)
        try save(arrays: ["model.layers.0.self_attn.q_proj.weight": w], url: baseSrc.appending(component: "model.safetensors"))
        try Self.verifyExplicitFP8Fixtures(at: root)
        for mode in [FP8ExportMode.fp8E4M3, .fp8E5M2] {
            let (qDir, dDir) = (root.appending(component: "q-\(mode.rawValue)"), root.appending(component: "d-\(mode.rawValue)"))
            _ = try await UniversalModelConverter.convertFP8Directory(
                request: FP8ExportRequest(mode: mode, granularity: .perChannel, sourceURL: baseSrc, outputURL: qDir)
            )
            let det = try UniversalSourceReader.detect(at: qDir)
            #expect(det.format == (mode == .fp8E5M2 ? "hf:fp8:e5m2" : "hf:fp8"))
            let out = try await UniversalSourceReader.exportCanonicalDense(from: qDir, to: dDir, dtype: .float32)
            #expect(out.outputTensors == 1)
            let loaded = try #require(try loadArrays(url: dDir.appending(component: "model.safetensors"))["model.layers.0.self_attn.q_proj.weight"])
            eval(loaded)
            let err = Self.relError(loaded, w)
            #expect(loaded.shape == [8, 64] && loaded.dtype == .float32 && err.isFinite && err < 0.15)
        }
        for fmt in [MXFP6Format.e3m2, .e2m3] {
            let (qDir, dDir) = (root.appending(component: "q-\(fmt.rawValue)"), root.appending(component: "d-\(fmt.rawValue)"))
            _ = try await UniversalModelConverter.convertMXFP6Directory(
                request: ModelConversionRequest(source: baseSrc.path, outputId: fmt.rawValue, target: .mxfp6(format: fmt)),
                sourceURL: baseSrc, outputURL: qDir, format: fmt, onProgress: { _ in }
            )
            #expect(try UniversalSourceReader.detect(at: qDir).format == fmt.specName)
            let out = try await UniversalSourceReader.exportCanonicalDense(from: qDir, to: dDir, dtype: .float32)
            #expect(out.outputTensors == 1)
            let loaded = try #require(try loadArrays(url: dDir.appending(component: "model.safetensors"))["model.layers.0.self_attn.q_proj.weight"])
            eval(loaded)
            let err = Self.relError(loaded, w)
            #expect(loaded.shape == [8, 64] && loaded.dtype == .float32 && err.isFinite && err < 0.25)
        }
    }

    private static func verifyExplicitFP8Fixtures(at root: URL) throws {
        let codes: [UInt8] = [0x38, 0x3C, 0x40, 0xC0]
        let scales: [Float] = [0.5, 2.0]
        for (method, expectedLabel, fmt) in [("fp8_e4m3", "fp8:e4m3", FP8Format.e4m3fn), ("fp8_e5m2", "fp8:e5m2", FP8Format.e5m2)] {
            let (src, dst) = (root.appending(component: "exp-\(method)"), root.appending(component: "exp-out-\(method)"))
            try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
            try Data("{\"model_type\":\"qwen2\",\"quantization_config\":{\"quant_method\":\"\(method)\"}}".utf8)
                .write(to: src.appending(component: "config.json"))
            try save(arrays: [
                "model.layers.0.proj.weight": MLXArray(codes, [2, 2]),
                "model.layers.0.proj.weight_scale": MLXArray(scales, [2, 1]),
            ], url: src.appending(component: "model.safetensors"))
            #expect(try UniversalSourceReader.detect(at: src).format == expectedLabel)
            _ = try UniversalSourceReader.exportWave25CanonicalDense(format: expectedLabel, from: src, to: dst, dtype: .float32)
            let loaded = try #require(try loadArrays(url: dst.appending(component: "model.safetensors"))["model.layers.0.proj.weight"])
            eval(loaded)
            let expected = codes.enumerated().map { FP8CodecCore.decode($0.element, format: fmt) * scales[$0.offset / 2] }
            #expect(loaded.asArray(Float.self) == expected)
        }
    }

    @Test("H1+H3: FP8 block_size overflow guards, MXFP8 split shards, and missing scale rejection")
    func fp8OverflowGuardsAndMXFP8SplitShards() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-h1h3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        for badBlock in ["[\(Int.max),2]", "[0,2]", "[true,2]", "[1.9,2]", "[2.000000000000000001,2]"] {
            let src = root.appending(component: "bad-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
            try Data("{\"model_type\":\"qwen2\",\"quantization_config\":{\"quant_method\":\"fp8_e5m2\",\"weight_block_size\":\(badBlock)}}".utf8)
                .write(to: src.appending(component: "config.json"))
            try save(arrays: ["w.weight": MLXArray([UInt8]([0x3C, 0x40, 0xBC, 0xC0]), [2, 2]), "w.weight_scale": MLXArray([Float(1.0), 1.0], [2, 1])], url: src.appending(component: "model.safetensors"))
            #expect(throws: BasaltError.self) {
                _ = try UniversalSourceReader.exportWave25CanonicalDense(format: "fp8:e5m2", from: src, to: root.appending(component: "out-\(UUID().uuidString)"), dtype: .float32)
            }
            if badBlock != "[\(Int.max),2]" {
                #expect(throws: BasaltError.self) {
                    let rawCfg = Data("{\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":\(badBlock)}}".utf8)
                    _ = try HFExternalQuantParser.parse(configData: rawCfg)
                }
            }
        }
        let bigSrc = root.appending(component: "big-block")
        let bigDst = root.appending(component: "big-out")
        try FileManager.default.createDirectory(at: bigSrc, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"fp8_e5m2","weight_block_size":[2,10000000]}}"#.utf8)
            .write(to: bigSrc.appending(component: "config.json"))
        try save(arrays: ["w.weight": MLXArray([UInt8]([0x3C, 0x40, 0xBC, 0xC0, 0x3C, 0x40, 0xBC, 0xC0]), [4, 2]), "w.weight_scale": MLXArray([Float(1.0), 2.0], [2, 1])], url: bigSrc.appending(component: "model.safetensors"))
        _ = try UniversalSourceReader.exportWave25CanonicalDense(format: "fp8:e5m2", from: bigSrc, to: bigDst, dtype: .float32)
        let bigLoaded = try #require(try loadArrays(url: bigDst.appending(component: "model.safetensors"))["w.weight"])
        eval(bigLoaded)
        #expect(bigLoaded.asArray(Float.self) == [1.0, 2.0, -1.0, -2.0, 2.0, 4.0, -2.0, -4.0])
        for (badScale, blk) in [(MLXArray([Float(1.0), 2.0], [2]), HFWeightBlockSize(rows: 2, cols: 1)), (MLXArray([Float(1.0)], [1]), HFWeightBlockSize(rows: 1, cols: 1))] {
            #expect(throws: BasaltError.self) {
                _ = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(MLXArray([UInt8]([0x3C, 0x3C, 0x3C, 0x3C]), [2, 2]), scaleInv: badScale, blockSize: blk, fmt: "e5m2", dtype: .float32)
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.dequantizeHFMXFP8(MLXArray([UInt8]([0x38, 0x38, 0x38, 0x38]), [2, 2]), scaleInv: MLXArray([Float(1.0), 1.0], [2, 1]), blockSize: (Int.max, 2), dtype: .float32)
        }
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.dequantizeHFMXFP8(MLXArray([UInt8]([0x38, 0x38, 0x38, 0x38]), [2, 2]), scaleInv: MLXArray([Float(1.0)], [1, 1]), blockSize: (0, 2), dtype: .float32)
        }
        try Self.verifyMXFP8SplitShards(at: root)
    }

    private static func verifyMXFP8SplitShards(at root: URL) throws {
        let splitSrc = root.appending(component: "mx-split")
        let splitDst = root.appending(component: "mx-split-out")
        try FileManager.default.createDirectory(at: splitSrc, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"mxfp8","weight_block_size":[1,2]}}"#.utf8)
            .write(to: splitSrc.appending(component: "config.json"))
        try save(arrays: ["l0.weight": MLXArray([UInt8]([0x38, 0x40]), [1, 2])], url: splitSrc.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: ["l0.weight_scale_inv": MLXArray([Float(2.0)], [1, 1])], url: splitSrc.appending(component: "model-00002-of-00002.safetensors"))
        _ = try UniversalSourceReader.exportHFMXFP8Shards(from: splitSrc, to: splitDst, blockSize: (1, 2), dtype: .float32)
        let mxLoaded = try #require(try loadArrays(url: splitDst.appending(component: "model.safetensors"))["l0.weight"])
        eval(mxLoaded)
        #expect(mxLoaded.asArray(Float.self) == [2.0, 4.0])
        let missSrc = root.appending(component: "mx-miss")
        try FileManager.default.createDirectory(at: missSrc, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"mxfp8","weight_block_size":[1,2]}}"#.utf8)
            .write(to: missSrc.appending(component: "config.json"))
        try save(arrays: [
            "l0.weight": MLXArray([UInt8]([0x38, 0x40]), [1, 2]),
            "l0.weight_scale_inv": MLXArray([Float(1.0)], [1, 1]),
            "l1.weight": MLXArray([UInt8]([0x38, 0x40]), [1, 2]),
        ], url: missSrc.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.exportHFMXFP8Shards(from: missSrc, to: root.appending(component: "mx-miss-out"), blockSize: (1, 2), dtype: .float32)
        }
    }

    static func relError(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = a.asType(.float32) - b.asType(.float32)
        let denom = sqrt(sum(b.asType(.float32) * b.asType(.float32)).item(Float.self)) + 1e-6
        return sqrt(sum(diff * diff).item(Float.self)) / denom
    }
}

extension Wave2425TinyModelParityTests {
    private final class FP8LinearSpy: Linear {
        let codes: MLXArray
        let scales: MLXArray
        let isMXFP8: Bool
        let onDispatch: () -> Void

        init(codes: MLXArray, scales: MLXArray, isMXFP8: Bool, bias: MLXArray?, onDispatch: @escaping () -> Void) {
            self.codes = codes
            self.scales = scales
            self.isMXFP8 = isMXFP8
            self.onDispatch = onDispatch
            super.init(weight: MLXArray.zeros([1, 1], dtype: .float32), bias: bias)
        }

        override func callAsFunction(_ x: MLXArray) -> MLXArray {
            onDispatch()
            let raw = isMXFP8
                ? FP8MetalKernels.gemvMXFP8(x: x, codes: codes, e8m0Scales: scales, format: .e4m3fn)
                : FP8MetalKernels.gemvFP8(x: x, codes: codes, scales: scales, granularity: .perChannel, format: .e4m3fn)
            guard let raw else { preconditionFailure("FP8 Metal kernel returned nil on GPU") }
            return bias.map { raw + $0.asType(raw.dtype) } ?? raw
        }
    }

    private final class MXFP6LinearSpy: Linear {
        let inner: MXFP6Linear
        let onDispatch: () -> Void

        init(inner: MXFP6Linear, onDispatch: @escaping () -> Void) {
            self.inner = inner
            self.onDispatch = onDispatch
            super.init(weight: MLXArray.zeros([1, 1], dtype: .float32), bias: nil)
        }

        override func callAsFunction(_ x: MLXArray) -> MLXArray {
            onDispatch()
            return inner(x)
        }
    }

    private static func findLinear(_ model: Module, path: String) throws -> Linear {
        for (name, mod) in model.namedModules() where name == path {
            if let lin = mod as? Linear { return lin }
        }
        throw BasaltError.modelConfigurationInvalid(path: path, reason: "missing Linear module at \(path)")
    }

    @Test("H8 (#228): TinyModel qwen3Small FP8 and MXFP8 Metal GEMV dispatch matches stock logits and token IDs")
    func tinyModelFP8AndMXFP8Parity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let tokens = MLXArray([1, 5, 9, 13] as [Int32], [1, 4])
        let targetPath = "model.layers.0.mlp.down_proj"
        for isMX in [false, true] {
            let refModel = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
            let qModel = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
            var dispatches = 0
            let refProj = try Self.findLinear(refModel, path: targetPath)
            let host = contiguous(refProj.weight.asType(.float32)).asArray(Float.self)
            let (rows, cols) = (refProj.weight.dim(0), refProj.weight.dim(1))
            let (codes, scales, deq): (MLXArray, MLXArray, MLXArray)
            if isMX {
                let q = try FP8CodecCore.quantizeMXFP8(host, rows: rows, cols: cols, format: .e4m3fn)
                codes = MLXArray(q.codes, [rows, cols])
                scales = MLXArray(q.e8m0Scales, [rows, q.blocksPerRow])
                deq = try #require(FP8MetalKernels.dequantizeMXFP8(codes: codes, e8m0Scales: scales, format: .e4m3fn))
            } else {
                let q = try FP8CodecCore.quantizePerChannel(host, rows: rows, cols: cols, format: .e4m3fn)
                codes = MLXArray(q.codes, [rows, cols])
                scales = MLXArray(q.scales, [rows, 1])
                deq = try #require(FP8MetalKernels.dequantizeFP8(codes: codes, scales: scales, granularity: .perChannel, format: .e4m3fn))
            }
            refModel.update(modules: .unflattened([(targetPath, Linear(weight: deq.asType(refProj.weight.dtype), bias: refProj.bias))]))
            qModel.update(modules: .unflattened([(targetPath, FP8LinearSpy(codes: codes, scales: scales, isMXFP8: isMX, bias: refProj.bias) { dispatches += 1 })]))
            let refOut = refModel(tokens, cache: nil)
            let qOut = qModel(tokens, cache: nil)
            eval(refOut, qOut)
            #expect(dispatches > 0)
            #expect(argMax(qOut, axis: -1).asArray(Int32.self) == argMax(refOut, axis: -1).asArray(Int32.self))
            let err = Self.relError(qOut, refOut)
            #expect(err.isFinite && err < 2e-2, "FP8/MXFP8 relErr=\(err)")
        }
    }

    @Test("H8 (#228): TinyModel qwen3Small MXFP6Linear GPU dispatch matches stock logits and token IDs")
    func tinyModelMXFP6Parity() throws {
        guard MXFP6MetalKernels.isGPUActive else { return }
        let tokens = MLXArray([1, 5, 9, 13] as [Int32], [1, 4])
        let targetPath = "model.layers.0.mlp.down_proj"
        let refModel = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
        let qModel = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
        var dispatches = 0
        let refProj = try Self.findLinear(refModel, path: targetPath)
        let mxfp6 = try MXFP6Linear.fromWeight(refProj.weight, format: .e3m2, bias: refProj.bias)
        let deq = MXFP6MetalKernels.dequantize(mxfp6.buffers, outputDType: refProj.weight.dtype)
        refModel.update(modules: .unflattened([(targetPath, Linear(weight: deq, bias: refProj.bias))]))
        qModel.update(modules: .unflattened([(targetPath, MXFP6LinearSpy(inner: mxfp6) { dispatches += 1 })]))
        let refOut = refModel(tokens, cache: nil)
        let qOut = qModel(tokens, cache: nil)
        eval(refOut, qOut)
        #expect(dispatches > 0)
        #expect(argMax(qOut, axis: -1).asArray(Int32.self) == argMax(refOut, axis: -1).asArray(Int32.self))
        let err = Self.relError(qOut, refOut)
        #expect(err.isFinite && err < 2e-2, "MXFP6 relErr=\(err)")
    }
}

extension Wave2425TinyModelParityTests {
    private final class GGUFSwitchLinearSpy: SwitchLinear {
        let packedWeights: MLXArray
        let ggmlType: GGMLType
        let onDispatch: () -> Void

        init(inputDims: Int, outputDims: Int, numExperts: Int, packedWeights: MLXArray, type: GGMLType, onDispatch: @escaping () -> Void) {
            self.packedWeights = packedWeights
            self.ggmlType = type
            self.onDispatch = onDispatch
            super.init(inputDims: inputDims, outputDims: outputDims, numExperts: numExperts, weight: MLXArray.zeros([1, 1, 1], dtype: .float32))
        }

        override func callAsFunction(_ x: MLXArray, _ indices: MLXArray, sortedIndices: Bool = false) -> MLXArray {
            onDispatch()
            guard let y = GGUFMoEMetalKernels.switchLinear(x: x, expertInds: indices, weights: packedWeights, type: ggmlType) else {
                preconditionFailure("GGUFMoEMetalKernels.switchLinear returned nil on GPU")
            }
            return (x.ndim == indices.ndim + 2 && x.dim(-2) == 1) ? expandedDimensions(y, axis: -2) : y
        }
    }

    private final class Wave2425RouterProbe: ForwardProbe {
        var topKByLayer = [Int: [Int32]]()
        var gatesByLayer = [Int: [Float]]()
        func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { hidden }
        func attentionWeights(layer: Int, _ weights: MLXArray) {}
        func wantsAttention(layer: Int) -> Bool { false }
        func headMask(layer: Int) -> MLXArray? { nil }
        func routerLogits(layer: Int, _ logits: MLXArray) {}
        func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
            eval(indices, gates)
            topKByLayer[layer] = indices.asType(.int32).asArray(Int32.self)
            gatesByLayer[layer] = gates.asType(.float32).asArray(Float.self)
        }
        func expertMask(layer: Int) -> MLXArray? { nil }
    }

    @Test("H8 (#228): TinyModel qwen4Exp256 GGUF MoE SwitchLinear GPU dispatch matches stock routerTopK, gates, token IDs, and logits")
    func tinyModelGGUFMoEParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let gModel = try #require(TinyModel.make(.qwen4Exp256) as? Qwen4ExpModel)
        let rModel = try #require(TinyModel.make(.qwen4Exp256) as? Qwen4ExpModel)
        let gBlock = try #require(gModel.model.layers[0].mlp as? Qwen4ExpSparseMoeBlock)
        let rBlock = try #require(rModel.model.layers[0].mlp as? Qwen4ExpSparseMoeBlock)
        var dispatches = 0
        guard case .value(let stockGate as SwitchLinear) = gBlock.switchMLP.children()["gate_proj"],
              case .value(let rawWeight)? = stockGate.parameters()["weight"] else {
            throw BasaltError.modelConfigurationInvalid(path: "switch_mlp.gate_proj", reason: "missing weight")
        }
        let (experts, outF, inF) = (rawWeight.dim(0), rawWeight.dim(1), rawWeight.dim(2))
        let rowBytes = (inF / GGMLType.q4K.block.elements) * GGMLType.q4K.block.bytes
        let host = contiguous(rawWeight.asType(.float32)).asArray(Float.self)
        let packedData = try GGUFKQuantEncoderCore.encode(host, as: .q4K)
        let packedBytes = [UInt8](packedData)
        let packedArr = MLXArray(packedBytes, [experts, outF, rowBytes])
        let decoded = MLXArray(GGUFDequant.floats(packedBytes.span.bytes, type: .q4K, count: experts * outF * inF), [experts, outF, inF]).asType(rawWeight.dtype)
        gBlock.switchMLP.update(modules: .unflattened([
            ("gate_proj", GGUFSwitchLinearSpy(inputDims: inF, outputDims: outF, numExperts: experts, packedWeights: packedArr, type: .q4K) { dispatches += 1 }),
        ]))
        rBlock.switchMLP.update(modules: .unflattened([
            ("gate_proj", SwitchLinear(inputDims: inF, outputDims: outF, numExperts: experts, weight: decoded)),
        ]))
        let tokens = MLXArray([1, 5, 13, 27] as [Int32], [1, 4])
        let gProbe = Wave2425RouterProbe()
        let rProbe = Wave2425RouterProbe()
        let gLogits = gModel.forwardWithProbe(tokens, cache: nil, probe: gProbe)
        let rLogits = rModel.forwardWithProbe(tokens, cache: nil, probe: rProbe)
        eval(gLogits, rLogits)
        #expect(dispatches > 0)
        #expect(!gProbe.topKByLayer.isEmpty && gProbe.topKByLayer == rProbe.topKByLayer)
        for (layer, gGates) in gProbe.gatesByLayer {
            let rGates = try #require(rProbe.gatesByLayer[layer])
            let maxGateDiff = zip(gGates, rGates).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            #expect(gGates.count == rGates.count && maxGateDiff.isFinite && maxGateDiff < 2e-2, "layer \(layer) gateDiff=\(maxGateDiff)")
        }
        #expect(argMax(gLogits, axis: -1).asArray(Int32.self) == argMax(rLogits, axis: -1).asArray(Int32.self))
        let err = Self.relError(gLogits, rLogits)
        #expect(err.isFinite && err < 2e-2, "GGUF MoE relErr=\(err)")
    }

    @Test("H8 (#228): TinyModel qwen3Small FP8 paged KV SDPA matches CPU reference with confirmed Metal dispatch")
    func tinyModelFP8PagedKVParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try #require(TinyModel.make(.qwen3Small) as? Qwen3Model)
        let tokens = MLXArray([1, 4, 8, 12] as [Int32], [1, 4])
        let embedMod = try #require(model.namedModules().first(where: { $0.0 == "model.embed_tokens" })?.1 as? Embedding)
        let qProj = try Self.findLinear(model, path: "model.layers.0.self_attn.q_proj")
        let kProj = try Self.findLinear(model, path: "model.layers.0.self_attn.k_proj")
        let oProj = try Self.findLinear(model, path: "model.layers.0.self_attn.o_proj")
        let embed = embedMod(tokens).asType(.float32)
        let headDim = oProj.weight.dim(1) / max(1, qProj.weight.dim(0) / max(1, oProj.weight.dim(1)))
        let qRaw = qProj(embed)
        let numHeads = max(1, qRaw.dim(2) / max(1, headDim))
        let numKVHeads = max(1, kProj(embed).dim(2) / max(1, headDim))
        let qLast = qRaw[0..., 3 ..< 4, 0...].reshaped([1, numHeads, headDim])
        let kvRaw = MLXRandom.normal([1, 4, numKVHeads, headDim], key: MLXRandom.key(888))
        let kBytes = MLXArray(kvRaw.asArray(Float.self).map { FP8PagedKVMetaKernels.encodeFP8($0, format: .e4m3fn) }, [1, 4, numKVHeads, headDim])
        let plane = FP8KVPlane(pool: kBytes, scales: MLXArray.ones([1, 4, numKVHeads], dtype: .float32))
        let cache = FP8PagedKVCacheView(
            keys: plane,
            values: plane,
            blockTables: MLXArray([0] as [Int32], [1, 1]),
            seqLens: MLXArray([4] as [Int32], [1]),
            format: .e4m3fn
        )
        #expect(FP8PagedKVMetaKernels.supportsMetalKernel(q: qLast, cache: cache))
        let scale = 1.0 / sqrt(Float(headDim))
        let gpuOut = try #require(FP8PagedKVMetaKernels.pagedDecodeSDPA(q: qLast, cache: cache, scale: scale))
        let refOut = FP8PagedKVMetaKernels.cpuReferencePagedSDPA(q: qLast, cache: cache, scale: scale)
        eval(gpuOut, refOut)
        let err = Self.relError(gpuOut, refOut)
        #expect(err.isFinite && err < 1e-3, "FP8 paged KV relErr=\(err)")
        let head = model.namedModules().first(where: { $0.0 == "lm_head" })?.1 as? Linear
        let projG = oProj(gpuOut.reshaped([1, 1, numHeads * headDim])).asType(embed.dtype)
        let projR = oProj(refOut.reshaped([1, 1, numHeads * headDim])).asType(embed.dtype)
        let gpuLogits = head?(projG) ?? embedMod.asLinear(projG)
        let refLogits = head?(projR) ?? embedMod.asLinear(projR)
        let gpuTok = argMax(gpuLogits, axis: -1)
        let refTok = argMax(refLogits, axis: -1)
        eval(gpuTok, refTok)
        #expect(gpuTok.asArray(Int32.self) == refTok.asArray(Int32.self))
    }
}

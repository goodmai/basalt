import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("FP6-LLM TC-FPx & EETQ INT8 codecs, parsers, and canonical importers (#1757)")
struct FP6LLMAndEETQTests {
    @Test("FP6_E3M2 decodes and round-trips all 64 codes with exact subnormals, signed zero, and max 28.0")
    func fp6E3M2Exhaustive64Codes() {
        let fmt = FP6Format.e3m2
        #expect(fmt.bias == 3 && fmt.expBits == 3 && fmt.mantBits == 2)
        #expect(fmt.decode(0x00) == 0.0 && fmt.decode(0x00).sign == .plus)
        #expect(fmt.decode(0x20) == 0.0 && fmt.decode(0x20).sign == .minus)
        #expect(fmt.decode(0x01) == 0.0625)
        #expect(fmt.decode(0x03) == 0.1875)
        #expect(fmt.decode(0x04) == 0.25)
        #expect(fmt.decode(0x0C) == 1.0)
        #expect(fmt.decode(0x1F) == 28.0)
        #expect(fmt.decode(0x3F) == -28.0)
        var prev: Float = -1.0
        for code in UInt8(0) ..< 32 {
            let val = fmt.decode(code)
            #expect(val.isFinite && val > prev)
            #expect(fmt.decode(code | 0x20) == -val)
            #expect(fmt.encode(val) == code)
            #expect(fmt.encode(-val) == (code | 0x20))
            prev = val
        }
        #expect(fmt.encode(.nan) == 0x00)
        #expect(fmt.encode(.infinity) == 0x1F)
        #expect(fmt.encode(-.infinity) == 0x3F)
        #expect(fmt.encode(0.03125) == 0x00)
        #expect(fmt.encode(0.09375) == 0x02)
    }

    @Test("FP6_E2M3 decodes and round-trips all 64 codes with exact subnormals, signed zero, and max 7.5")
    func fp6E2M3Exhaustive64Codes() {
        let fmt = FP6Format.e2m3
        #expect(fmt.bias == 1 && fmt.expBits == 2 && fmt.mantBits == 3)
        #expect(fmt.decode(0x00) == 0.0 && fmt.decode(0x00).sign == .plus)
        #expect(fmt.decode(0x20) == 0.0 && fmt.decode(0x20).sign == .minus)
        #expect(fmt.decode(0x01) == 0.125)
        #expect(fmt.decode(0x07) == 0.875)
        #expect(fmt.decode(0x08) == 1.0)
        #expect(fmt.decode(0x1F) == 7.5)
        #expect(fmt.decode(0x3F) == -7.5)
        var prev: Float = -1.0
        for code in UInt8(0) ..< 32 {
            let val = fmt.decode(code)
            #expect(val.isFinite && val > prev)
            #expect(fmt.decode(code | 0x20) == -val)
            #expect(fmt.encode(val) == code)
            #expect(fmt.encode(-val) == (code | 0x20))
            prev = val
        }
        #expect(fmt.encode(.nan) == 0x00)
        #expect(fmt.encode(100.0) == 0x1F)
        #expect(fmt.encode(-100.0) == 0x3F)
        #expect(fmt.encode(0.0625) == 0x00)
        #expect(fmt.encode(0.1875) == 0x02)
    }

    @Test("FP6 4-element-to-3-byte packing and TC-FPx split bit-planes round-trip all 64 codes")
    func fp6PackingAndSplitPlanesRoundTrip() throws {
        let allCodes = Array(UInt8(0) ..< 64)
        let packed = try FP6LLMCodec.packCodes(allCodes)
        #expect(packed.count == 48)
        #expect(try FP6LLMCodec.unpackCodes(packed) == allCodes)

        let threePlane = try FP6LLMCodec.splitThreePlane(codes: allCodes)
        #expect(threePlane.high.count == 8 && threePlane.mid.count == 8 && threePlane.low.count == 32)
        #expect(try FP6LLMCodec.decodeThreePlane(high: threePlane.high, mid: threePlane.mid, low: threePlane.low, elementCount: 64) == allCodes)

        let twoPlane = try FP6LLMCodec.splitTwoPlane(codes: allCodes)
        #expect(twoPlane.high.count == 16 && twoPlane.low.count == 32)
        #expect(try FP6LLMCodec.decodeTwoPlane(high: twoPlane.high, low: twoPlane.low, elementCount: 64) == allCodes)
    }

    @Test("FP6 per-row FP16 and FP32 dequantization matches reference and rejects malformed inputs")
    func fp6ScalesAndValidation() throws {
        let codes: [UInt8] = [0x0C, 0x10, 0x2C, 0x1F, 0x04, 0x24, 0x00, 0x3F]
        let scalesFP32: [Float] = [2.0, 0.5]
        let outFP32 = try FP6LLMCodec.dequantizePerRow(codes: codes, scales: scalesFP32, rows: 2, cols: 4, format: .e3m2)
        let expected: [Float] = [2.0, 4.0, -2.0, 56.0, 0.125, -0.125, 0.0, -14.0]
        #expect(outFP32 == expected)

        let scalesFP16 = scalesFP32.map { Float16($0).bitPattern }
        let outFP16 = try FP6LLMCodec.dequantizePerRowFP16(codes: codes, scalesFP16Bits: scalesFP16, rows: 2, cols: 4, format: .e3m2)
        #expect(outFP16 == expected)

        #expect(throws: BasaltError.self) { _ = try FP6LLMCodec.packCodes([0, 1, 2]) }
        #expect(throws: BasaltError.self) { _ = try FP6LLMCodec.packCodes([0, 1, 2, 64]) }
        #expect(throws: BasaltError.self) { _ = try FP6LLMCodec.unpackCodes([0x01, 0x02]) }
        #expect(throws: BasaltError.self) { _ = try FP6LLMCodec.splitThreePlane(codes: [0, 1, 2, 3]) }
        #expect(throws: BasaltError.self) { _ = try FP6LLMCodec.decodeThreePlane(high: [0], mid: [0], low: [0], elementCount: 8) }
        #expect(throws: BasaltError.self) { _ = try FP6LLMCodec.splitTwoPlane(codes: [0, 1]) }
        #expect(throws: BasaltError.self) { _ = try FP6LLMCodec.decodeTwoPlane(high: [0], low: [0], elementCount: 4) }
        #expect(throws: BasaltError.self) {
            _ = try FP6LLMCodec.dequantizePerRow(codes: codes, scales: [1.0], rows: 2, cols: 4, format: .e3m2)
        }
        #expect(throws: BasaltError.self) {
            _ = try FP6LLMCodec.dequantizePerRow(codes: codes, scales: [Float.infinity, 1.0], rows: 2, cols: 4, format: .e3m2)
        }
        #expect(throws: BasaltError.self) {
            _ = try FP6LLMCodec.dequantizePerRow(codes: [], scales: [], rows: Int.max, cols: 2, format: .e3m2)
        }
        #expect(throws: BasaltError.self) {
            _ = try FP6LLMCodec.dequantizePerRow(codes: [0x1F, 0x1F, 0x1F, 0x1F], scales: [Float.greatestFiniteMagnitude], rows: 1, cols: 4, format: .e3m2)
        }
    }
}

extension FP6LLMAndEETQTests {
    @Test("EETQ signed INT8 and offset-128 UINT8 codecs match expected values and reject bad inputs")
    func eetqCodecsAndValidation() throws {
        let signed: [Int8] = [-128, -1, 0, 127, -64, 64, 1, 2]
        let unsigned = signed.map { UInt8(Int($0) + 128) }
        let scales: [Float] = [0.25, 0.5]
        let expected: [Float] = [-32.0, -0.25, 0.0, 31.75, -32.0, 32.0, 0.5, 1.0]

        let outSigned = try EETQCodec.dequantizeSignedInt8(weights: signed, scales: scales, rows: 2, cols: 4)
        let outUnsigned = try EETQCodec.dequantizeOffset128UInt8(weights: unsigned, scales: scales, rows: 2, cols: 4)
        #expect(outSigned == expected)
        #expect(outUnsigned == expected)

        let mlxSigned = try HFExternalQuantImporter.dequantizeEETQ(
            weight: MLXArray(signed, [2, 4]), weightScales: MLXArray(scales, [2]), dtype: .float32
        ).asArray(Float.self)
        let mlxUnsigned = try HFExternalQuantImporter.dequantizeEETQ(
            weight: MLXArray(unsigned, [2, 4]), weightScales: MLXArray(scales, [2, 1]), dtype: .float32
        ).asArray(Float.self)
        #expect(mlxSigned == expected && mlxUnsigned == expected)

        #expect(throws: BasaltError.self) {
            _ = try EETQCodec.dequantizeSignedInt8(weights: signed, scales: [1.0], rows: 2, cols: 4)
        }
        #expect(throws: BasaltError.self) {
            _ = try EETQCodec.dequantizeOffset128UInt8(weights: unsigned, scales: [Float.nan, 1.0], rows: 2, cols: 4)
        }
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeEETQ(
                weight: MLXArray(signed, [2, 4]), weightScales: MLXArray(scales, [1, 2]), dtype: .float32
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeEETQ(
                weight: MLXArray([Float](repeating: 1.0, count: 8), [2, 4]), weightScales: MLXArray(scales, [2]), dtype: .float32
            )
        }
    }

    @Test("FP6LLMParser and EETQParser parse nested configs, ignore lists, and reject invalid settings")
    func parsersCoverage() throws {
        let fp6JSON = #"{"text_config":{"quantization_config":{"quant_method":"fp6_llm","fmt":"fp6_e2m3","bits":6,"packing_layout":"split1_1_4","modules_to_not_convert":["lm_head"]}}}"#
        let fp6Cfg = try #require(try FP6LLMParser.parse(configData: Data(fp6JSON.utf8)))
        #expect(fp6Cfg.format == .e2m3 && fp6Cfg.layout == .split1_1_4 && fp6Cfg.detectedFormatLabel == "hf:fp6_llm:e2m3")
        #expect(fp6Cfg.isIgnored("lm_head") && !fp6Cfg.isIgnored("model.layers.0.mlp.up_proj"))

        let eetqJSON = #"{"quantization_config":{"quant_method":"eetq","bits":8,"modules_to_not_convert":["embed_tokens"]}}"#
        let eetqCfg = try #require(try EETQParser.parse(configData: Data(eetqJSON.utf8)))
        #expect(eetqCfg.bits == 8 && eetqCfg.detectedFormatLabel == "hf:eetq:8" && eetqCfg.effectiveBPW == 8.0)
        #expect(eetqCfg.isIgnored("embed_tokens") && !eetqCfg.isIgnored("lm_head"))

        #expect(try FP6LLMParser.parse(configData: Data(#"{"quantization_config":{"quant_method":"fp8"}}"#.utf8)) == nil)
        #expect(try EETQParser.parse(configData: Data(#"{"quantization_config":{"quant_method":"fp8"}}"#.utf8)) == nil)
        #expect(throws: BasaltError.self) {
            _ = try FP6LLMParser.parse(configData: Data(#"{"quantization_config":{"quant_method":"fp6_llm","bits":4}}"#.utf8))
        }
        #expect(throws: BasaltError.self) {
            _ = try FP6LLMParser.parse(configData: Data(#"{"quantization_config":{"quant_method":"fp6_llm","fmt":"e4m3"}}"#.utf8))
        }
        #expect(throws: BasaltError.self) {
            _ = try EETQParser.parse(configData: Data(#"{"quantization_config":{"quant_method":"eetq","bits":4}}"#.utf8))
        }
    }

    @Test("Canonical FP6-LLM packed 4->3 export round-trips FP16 scales and ignores excluded modules")
    func canonicalFP6PackedExportRoundTrip() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-fp6-packed-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let (src, dst) = (root.appending(component: "src"), root.appending(component: "dst"))
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)

        let cfgObj: [String: Any] = [
            "model_type": "qwen3",
            "quantization_config": [
                "quant_method": "fp6_llm", "fmt": "e3m2", "bits": 6, "modules_to_not_convert": ["lm_head"],
            ],
        ]
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: src.appending(component: "config.json"))

        let (rows, cols) = (4, 8)
        let raw = MLXRandom.normal([rows, cols], key: MLXRandom.key(175701)).asArray(Float.self)
        let codes = raw.map { FP6Format.e3m2.encode($0) }
        let packed = try FP6LLMCodec.packCodes(codes)
        let scalesFP16: [UInt16] = [0.25, 0.5, 1.0, 2.0].map { Float16($0).bitPattern }
        let expected = try FP6LLMCodec.dequantizePerRowFP16(
            codes: codes, scalesFP16Bits: scalesFP16, rows: rows, cols: cols, format: .e3m2
        )
        let scaleArr = MLXArray(scalesFP16, [rows]).view(dtype: .float16)
        try save(
            arrays: [
                "model.layers.0.mlp.down_proj.weight": MLXArray(packed, [rows, 6]),
                "model.layers.0.mlp.down_proj.weight_scales": scaleArr,
                "lm_head.weight": MLXArray([Float](repeating: 0.5, count: 8), [2, 4]).asType(.float16),
            ],
            url: src.appending(component: "model.safetensors")
        )

        let summary = try HFExternalQuantImporter.exportFP6LLMDense(from: src, to: dst, dtype: .float32)
        #expect(summary.outputTensors == 2 && summary.shards == 1)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        #expect(out["model.layers.0.mlp.down_proj.weight_scales"] == nil)
        let dense = try #require(out["model.layers.0.mlp.down_proj.weight"])
        #expect(dense.shape == [rows, cols] && dense.dtype == .float32)
        #expect(dense.asArray(Float.self) == expected)
        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: dst.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil)
    }
}

extension FP6LLMAndEETQTests {
    @Test("Canonical FP6-LLM split bit-plane exports round-trip both 1b+1b+4b and 2b+4b layouts")
    func canonicalFP6SplitPlanesExportRoundTrip() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-fp6-split-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let (rows, cols) = (4, 8)
        let codes = (0 ..< rows * cols).map { UInt8(($0 * 7 + 3) & 0x3F) }
        let scales: [Float] = [0.5, 1.0, 1.5, 2.0]
        let expected = try FP6LLMCodec.dequantizePerRow(codes: codes, scales: scales, rows: rows, cols: cols, format: .e2m3)

        for layout in [FP6PackingLayout.split1_1_4, .split2_4] {
            let (src, dst) = (root.appending(component: "\(layout.rawValue)-src"), root.appending(component: "\(layout.rawValue)-dst"))
            try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
            let cfgObj: [String: Any] = [
                "model_type": "qwen3",
                "quantization_config": ["quant_method": "tc-fpx", "fmt": "e2m3", "packing_layout": layout.rawValue],
            ]
            try JSONSerialization.data(withJSONObject: cfgObj).write(to: src.appending(component: "config.json"))
            var tensors: [String: MLXArray] = [
                "model.layers.0.self_attn.q_proj.scales": MLXArray(scales, [rows]),
            ]
            if layout == .split1_1_4 {
                let p = try FP6LLMCodec.splitThreePlane(codes: codes)
                tensors["model.layers.0.self_attn.q_proj.weight_high"] = MLXArray(p.high, [rows, 1])
                tensors["model.layers.0.self_attn.q_proj.weight_mid"] = MLXArray(p.mid, [rows, 1])
                tensors["model.layers.0.self_attn.q_proj.weight_low"] = MLXArray(p.low, [rows, 4])
            } else {
                let p = try FP6LLMCodec.splitTwoPlane(codes: codes)
                tensors["model.layers.0.self_attn.q_proj.weight_high"] = MLXArray(p.high, [rows, 2])
                tensors["model.layers.0.self_attn.q_proj.weight_low"] = MLXArray(p.low, [rows, 4])
            }
            try save(arrays: tensors, url: src.appending(component: "model.safetensors"))

            let summary = try HFExternalQuantImporter.exportFP6LLMDense(from: src, to: dst, dtype: .float32)
            #expect(summary.outputTensors == 1 && summary.shards == 1)
            let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
            #expect(out["model.layers.0.self_attn.q_proj.weight_low"] == nil)
            let dense = try #require(out["model.layers.0.self_attn.q_proj.weight"])
            #expect(dense.shape == [rows, cols] && dense.asArray(Float.self) == expected)
        }
    }

    @Test("Canonical EETQ INT8 export round-trips signed and offset-128 weights and strips companions")
    func canonicalEETQExportRoundTrip() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-eetq-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let (src, dst) = (root.appending(component: "src"), root.appending(component: "dst"))
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)

        let cfgObj: [String: Any] = [
            "model_type": "qwen3",
            "quantization_config": ["quant_method": "eetq", "bits": 8, "modules_to_not_convert": ["lm_head"]],
        ]
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: src.appending(component: "config.json"))

        let (rows, cols) = (4, 8)
        let raw = MLXRandom.uniform(low: -128.0, high: 127.0, [rows, cols], key: MLXRandom.key(175702)).asArray(Float.self)
        let signed = raw.map { Int8(max(-128, min(127, Int($0.rounded())))) }
        let unsigned = signed.map { UInt8(Int($0) + 128) }
        let scales: [Float] = [0.0625, 0.125, 0.25, 0.5]
        let expected = try EETQCodec.dequantizeSignedInt8(weights: signed, scales: scales, rows: rows, cols: cols)

        try save(
            arrays: [
                "model.layers.0.self_attn.q_proj.weight": MLXArray(signed, [rows, cols]),
                "model.layers.0.self_attn.q_proj.weight_scales": MLXArray(scales, [rows]),
                "model.layers.0.self_attn.k_proj.weight": MLXArray(unsigned, [rows, cols]),
                "model.layers.0.self_attn.k_proj.weight_scales": MLXArray(scales, [rows, 1]),
                "lm_head.weight": MLXArray([Float](repeating: 0.25, count: 8), [2, 4]).asType(.bfloat16),
            ],
            url: src.appending(component: "model.safetensors")
        )

        let summary = try HFExternalQuantImporter.exportEETQDense(from: src, to: dst, dtype: .float32)
        #expect(summary.outputTensors == 3 && summary.shards == 1)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        #expect(out["model.layers.0.self_attn.q_proj.weight_scales"] == nil)
        #expect(out["model.layers.0.self_attn.k_proj.weight_scales"] == nil)
        #expect(try #require(out["model.layers.0.self_attn.q_proj.weight"]).asArray(Float.self) == expected)
        #expect(try #require(out["model.layers.0.self_attn.k_proj.weight"]).asArray(Float.self) == expected)
        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: dst.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil)
    }

    @Test("H3+M4: missing scales/orphan planes throw, split shards pass, and preflight streams hf:fp6_llm and hf:eetq")
    func missingScaleOrphanSplitAndPreflight() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-fp6-h3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let fp6Miss = root.appending(component: "fp6-miss")
        try FileManager.default.createDirectory(at: fp6Miss, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3","quantization_config":{"quant_method":"fp6_llm","bits":6,"format":"e3m2"}}"#.utf8).write(to: fp6Miss.appending(component: "config.json"))
        try save(arrays: ["l0.weight": MLXArray([UInt8](repeating: 0, count: 6), [2, 3])], url: fp6Miss.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) { _ = try HFExternalQuantImporter.exportFP6LLMDense(from: fp6Miss, to: root.appending(component: "fp6-miss-out"), dtype: .float32) }

        let fp6Orphan = root.appending(component: "fp6-orphan")
        try FileManager.default.createDirectory(at: fp6Orphan, withIntermediateDirectories: true)
        let splitCfg = Data("{\"model_type\":\"qwen3\",\"quantization_config\":{\"quant_method\":\"fp6_llm\",\"bits\":6,\"format\":\"e3m2\",\"packing_layout\":\"\(FP6PackingLayout.split2_4.rawValue)\"}}".utf8)
        #expect(try FP6LLMParser.parse(configData: splitCfg) != nil)
        try splitCfg.write(to: fp6Orphan.appending(component: "config.json"))
        try save(arrays: ["l0.weight_high": MLXArray([UInt8](repeating: 0, count: 4), [2, 2])], url: fp6Orphan.appending(component: "model.safetensors"))
        let orphanErr = #expect(throws: BasaltError.self) { _ = try HFExternalQuantImporter.exportFP6LLMDense(from: fp6Orphan, to: root.appending(component: "fp6-orphan-out"), dtype: .float32) }
        #expect(orphanErr?.localizedDescription.contains("orphan FP6 split plane") == true)

        let fp6BadMid = root.appending(component: "fp6-bad-mid")
        try FileManager.default.createDirectory(at: fp6BadMid, withIntermediateDirectories: true)
        try splitCfg.write(to: fp6BadMid.appending(component: "config.json"))
        try save(arrays: ["l0.weight_high": MLXArray([UInt8](repeating: 0, count: 4), [2, 2]), "l0.weight_mid": MLXArray([UInt8](repeating: 0, count: 2), [2, 1]), "l0.weight_low": MLXArray([UInt8](repeating: 0, count: 8), [2, 4]), "l0.scales": MLXArray([Float(1.0), 1.0], [2])], url: fp6BadMid.appending(component: "model.safetensors"))
        let midErr = #expect(throws: BasaltError.self) { _ = try HFExternalQuantImporter.exportFP6LLMDense(from: fp6BadMid, to: root.appending(component: "fp6-bad-mid-out"), dtype: .float32) }
        #expect(midErr?.localizedDescription.contains("unexpected split plane") == true)

        let fp6BadPacked = root.appending(component: "fp6-bad-packed")
        try FileManager.default.createDirectory(at: fp6BadPacked, withIntermediateDirectories: true)
        try splitCfg.write(to: fp6BadPacked.appending(component: "config.json"))
        try save(arrays: ["l0.weight": MLXArray([UInt8](repeating: 0, count: 12), [2, 6]), "l0.scales": MLXArray([Float(1.0), 1.0], [2])], url: fp6BadPacked.appending(component: "model.safetensors"))
        let packedErr = #expect(throws: BasaltError.self) { _ = try HFExternalQuantImporter.exportFP6LLMDense(from: fp6BadPacked, to: root.appending(component: "fp6-bad-packed-out"), dtype: .float32) }
        #expect(packedErr?.localizedDescription.contains("unexpected packed uint8 tensor") == true)

        let fp6SplitOk = root.appending(component: "fp6-split-ok")
        let fp6SplitDst = root.appending(component: "fp6-split-ok-out")
        try FileManager.default.createDirectory(at: fp6SplitOk, withIntermediateDirectories: true)
        try splitCfg.write(to: fp6SplitOk.appending(component: "config.json"))
        try save(arrays: ["l0.weight_high": MLXArray([UInt8](repeating: 0, count: 4), [2, 2]), "l0.weight_low": MLXArray([UInt8](repeating: 0, count: 8), [2, 4])], url: fp6SplitOk.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: ["l0.scales": MLXArray([Float(1.0), 1.0], [2])], url: fp6SplitOk.appending(component: "model-00002-of-00002.safetensors"))
        #expect(try HFExternalQuantImporter.exportFP6LLMDense(from: fp6SplitOk, to: fp6SplitDst, dtype: .float32).outputTensors == 1)

        for denseFirst in [true, false] {
            let dup = root.appending(component: "fp6-dup-\(denseFirst)")
            try FileManager.default.createDirectory(at: dup, withIntermediateDirectories: true)
            try splitCfg.write(to: dup.appending(component: "config.json"))
            let dense: [String: MLXArray] = ["l0.weight": MLXArray([Float](repeating: 0, count: 16), [2, 8]), "l0.scales": MLXArray([Float(1.0), 1.0], [2])]
            let split: [String: MLXArray] = ["l0.weight_high": MLXArray([UInt8](repeating: 0, count: 4), [2, 2]), "l0.weight_low": MLXArray([UInt8](repeating: 0, count: 8), [2, 4])]
            try save(arrays: denseFirst ? dense : split, url: dup.appending(component: "model-00001-of-00002.safetensors"))
            try save(arrays: denseFirst ? split : dense, url: dup.appending(component: "model-00002-of-00002.safetensors"))
            let dupErr = #expect(throws: BasaltError.self) { _ = try HFExternalQuantImporter.exportFP6LLMDense(from: dup, to: root.appending(component: "fp6-dup-out-\(denseFirst)"), dtype: .float32) }
            #expect(dupErr?.localizedDescription.contains("duplicate output tensor") == true)
        }
    }

    @Test("H3+M4: EETQ missing scale throws, split shard passes, and preflight streams hf:fp6_llm and hf:eetq")
    func eetqMissingScaleSplitAndPreflight() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-eetq-h3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let eetqMiss = root.appending(component: "eetq-miss")
        try FileManager.default.createDirectory(at: eetqMiss, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3","quantization_config":{"quant_method":"eetq","bits":8}}"#.utf8).write(to: eetqMiss.appending(component: "config.json"))
        try save(arrays: ["l0.weight": MLXArray([Int8](repeating: 1, count: 4), [2, 2])], url: eetqMiss.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) { _ = try HFExternalQuantImporter.exportEETQDense(from: eetqMiss, to: root.appending(component: "eetq-miss-out"), dtype: .float32) }

        let eetqSplit = root.appending(component: "eetq-split")
        try FileManager.default.createDirectory(at: eetqSplit, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3","quantization_config":{"quant_method":"eetq","bits":8}}"#.utf8).write(to: eetqSplit.appending(component: "config.json"))
        try save(arrays: ["l0.weight": MLXArray([Int8]([2, -4]), [1, 2])], url: eetqSplit.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: ["l0.weight_scales": MLXArray([Float(0.5)], [1])], url: eetqSplit.appending(component: "model-00002-of-00002.safetensors"))
        let splitDst = root.appending(component: "eetq-split-out")
        _ = try HFExternalQuantImporter.exportEETQDense(from: eetqSplit, to: splitDst, dtype: .float32)
        let loaded = try #require(try loadArrays(url: splitDst.appending(component: "model.safetensors"))["l0.weight"])
        #expect(loaded.asArray(Float.self) == [1.0, -2.0])

        for fmt in ["hf:fp6_llm:e3m2", "hf:eetq:int8"] {
            let det = DetectedSourceCheckpoint(format: fmt, effectiveBPW: 6.0, totalBytes: 60_000_000_000, requiresCanonicalDecode: true)
            #expect(!UniversalModelConverter.isResidentConversion(detected: det, target: .denseBF16))
            #expect(UniversalModelConverter.stagingProblem(workingBytes: 120_000_000_000, freeDiskBytes: 200_000_000_000, totalRAMBytes: 8_000_000_000, residentConversion: false) == nil)
        }
    }
}

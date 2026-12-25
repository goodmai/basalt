import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("Wave 26 EXL2/EXL3, TorchAO, SmoothQuant W8A8 and fbgemm_fp8 detection, preflight, and end-to-end export (#1753)")
struct Wave26EXLTorchAOWiringTests {
    static func makeTempDir(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeConfig(_ json: String, to dir: URL, tokenizer: Bool = false) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(json.utf8).write(to: dir.appending(component: "config.json"))
        if tokenizer {
            try Data(#"{"version":"1.0"}"#.utf8).write(to: dir.appending(component: "tokenizer.json"))
        }
    }

    static func makeEXL2Fixture(at dir: URL, configJSON: String, includeQScaleMax: Bool = true, splitShards: Bool = false) throws -> MLXArray {
        try writeConfig(configJSON, to: dir, tokenizer: true)
        let (rowsPerGroup, inFeatures, outFeatures) = (32, 64, 8)
        let groupVals0: [[UInt32]] = (0 ..< rowsPerGroup).map { r in (0 ..< outFeatures).map { c in UInt32((r * 3 + c) & 0x0F) } }
        let groupVals1: [[UInt32]] = (0 ..< rowsPerGroup).map { r in (0 ..< outFeatures).map { c in UInt32((r * 5 + c + 2) & 0x0F) } }
        let w0 = EXLTorchAOSmoothQuantTests.packEXL2Group(values: groupVals0, bits: 4, outFeatures: outFeatures)
        let w1 = EXLTorchAOSmoothQuantTests.packEXL2Group(values: groupVals1, bits: 4, outFeatures: outFeatures)
        let qW = MLXArray(w0 + w1, [(w0.count + w1.count) / outFeatures, outFeatures])
        let qG = MLXArray([UInt16(4), 0, 4, 4], [4])
        let qS = MLXArray([Float](repeating: 0.25, count: 2 * outFeatures), [2, outFeatures])
        let qSM = MLXArray([Float(1.0), 0.5], [2])
        let expected = try HFExternalQuantImporter.dequantizeEXL2(
            qWeight: qW, qGroups: qG, qScale: qS, qScaleMax: qSM, dtype: .float32
        )
        eval(expected)
        let embed = MLXArray([Float](repeating: 0.5, count: 16), [4, 4])
        if splitShards {
            let shard1 = "model-00001-of-00002.safetensors"
            let shard2 = "model-00002-of-00002.safetensors"
            try save(arrays: [
                "model.embed_tokens.weight": embed,
                "model.layers.0.self_attn.q_proj.q_weight": qW,
            ], url: dir.appending(component: shard1))
            var second: [String: MLXArray] = [
                "model.layers.0.self_attn.q_proj.q_groups": qG,
                "model.layers.0.self_attn.q_proj.q_scale": qS,
            ]
            if includeQScaleMax { second["model.layers.0.self_attn.q_proj.q_scale_max"] = qSM }
            try save(arrays: second, url: dir.appending(component: shard2))
            var weightMap = [
                "model.embed_tokens.weight": shard1,
                "model.layers.0.self_attn.q_proj.q_weight": shard1,
                "model.layers.0.self_attn.q_proj.q_groups": shard2,
                "model.layers.0.self_attn.q_proj.q_scale": shard2,
            ]
            if includeQScaleMax { weightMap["model.layers.0.self_attn.q_proj.q_scale_max"] = shard2 }
            try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
                .write(to: dir.appending(component: "model.safetensors.index.json"))
        } else {
            var tensors: [String: MLXArray] = [
                "model.embed_tokens.weight": embed,
                "model.layers.0.self_attn.q_proj.q_weight": qW,
                "model.layers.0.self_attn.q_proj.q_groups": qG,
                "model.layers.0.self_attn.q_proj.q_scale": qS,
            ]
            if includeQScaleMax { tensors["model.layers.0.self_attn.q_proj.q_scale_max"] = qSM }
            try save(arrays: tensors, url: dir.appending(component: "model.safetensors"))
        }
        #expect(expected.shape == [outFeatures, inFeatures])
        return expected
    }

    static func relError(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = a.asType(.float32) - b.asType(.float32)
        let ref = b.asType(.float32)
        let denom = sqrt(sum(ref * ref).item(Float.self)) + 1e-6
        return sqrt(sum(diff * diff).item(Float.self)) / denom
    }

    static func verifyStrippedOutput(_ outDir: URL, hasTokenizer: Bool = true) throws {
        let data = try Data(contentsOf: outDir.appending(component: "config.json"))
        let json = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(json["quantization_config"] == nil && json["quantization"] == nil)
        if let textCfg = json["text_config"] as? [String: Any] {
            #expect(textCfg["quantization_config"] == nil && textCfg["quantization"] == nil)
        }
        if hasTokenizer {
            #expect(FileManager.default.fileExists(atPath: outDir.appending(component: "tokenizer.json").path))
        }
    }

    static func assertStreamingPreflight(_ detected: DetectedSourceCheckpoint) {
        #expect(detected.requiresCanonicalDecode)
        let denseReadiness = UniversalModelConverter.assessConversionReadiness(detected: detected, target: .denseBF16)
        #expect(denseReadiness.mode == .streamingCanonicalDecode)
        #expect(!UniversalModelConverter.isResidentConversion(detected: detected, target: .denseBF16))
        let affineReadiness = UniversalModelConverter.assessConversionReadiness(detected: detected, target: .affine(bits: 4, groupSize: 64))
        #expect(affineReadiness.mode == .streamingCanonicalDecode)
        #expect(!UniversalModelConverter.isResidentConversion(detected: detected, target: .affine(bits: 4, groupSize: 64)))
    }

    static func convertAndCheck(src: URL, root: URL, tag: String, expected: MLXArray) async throws {
        let denseDir = root.appending(component: "\(tag)-dense")
        let affineDir = root.appending(component: "\(tag)-affine")
        let key = "model.layers.0.self_attn.q_proj.weight"
        let denseReq = ModelConversionRequest(source: src.path, outputId: "local/\(tag)-dense", target: .denseBF16, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: denseReq, sourceURL: src, outputURL: denseDir) { _ in }
        try verifyStrippedOutput(denseDir)
        let denseArrays = try loadArrays(url: denseDir.appending(component: "model.safetensors"))
        #expect(!denseArrays.keys.contains { $0.hasSuffix(".act_scales") || $0.hasSuffix(".weight_scale") || $0.hasSuffix(".q_scale") })
        let denseW = try #require(denseArrays[key])
        eval(denseW)
        #expect(denseW.dtype == .bfloat16 && denseW.shape == expected.shape)
        #expect(relError(denseW, expected) < 0.02)

        let affineReq = ModelConversionRequest(source: src.path, outputId: "local/\(tag)-affine", target: .affine(bits: 4, groupSize: 64), stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: affineReq, sourceURL: src, outputURL: affineDir) { _ in }
        let affineArrays = try loadArrays(url: affineDir.appending(component: "model.safetensors"))
        let packed = try #require(affineArrays[key])
        let scales = try #require(affineArrays["model.layers.0.self_attn.q_proj.scales"])
        let biases = affineArrays["model.layers.0.self_attn.q_proj.biases"]
        let recovered = dequantized(packed, scales: scales, biases: biases, groupSize: 64, bits: 4, mode: .affine, dtype: .float32)
        eval(recovered)
        #expect(recovered.shape == expected.shape)
        #expect(relError(recovered, expected) < 0.25)
    }
}

extension Wave26EXLTorchAOWiringTests {
    @Test("UniversalSourceReader.detect and preflight stream all 5 families without misclassifying existing formats")
    func detectAndPreflightAllFamilies() throws {
        let root = try Self.makeTempDir(prefix: "w26-detect")
        defer { try? FileManager.default.removeItem(at: root) }

        let configCases: [(String, String, String)] = [
            ("exl2", #"{"model_type":"qwen2","quantization_config":{"quant_method":"exl2","bits":4.25}}"#, "exl2:4.25"),
            ("exl3", #"{"model_type":"qwen2","quantization_config":{"quant_method":"exl3","bits":3.0}}"#, "exl3:3.0"),
            ("tao-i4", #"{"model_type":"qwen2","quantization_config":{"quant_method":"torchao","quant_type":"int4_weight_only","group_size":64}}"#, "torchao:int4_weight_only"),
            ("tao-i8", #"{"model_type":"qwen2","quantization_config":{"quant_method":"torchao","quant_type":"int8_weight_only"}}"#, "torchao:int8_weight_only"),
            ("tao-i8d", #"{"model_type":"qwen2","quantization_config":{"quant_method":"torchao","quant_type":"int8_dynamic_activation_int8_weight"}}"#, "torchao:int8_dynamic_activation_int8_weight"),
            ("tao-fp8", #"{"model_type":"qwen2","quantization_config":{"quant_method":"torchao","quant_type":"float8_weight_only"}}"#, "torchao:float8_weight_only"),
            ("sq", #"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":8,"per_channel":true}}"#, "smoothquant:w8a8"),
            ("fb", #"{"model_type":"qwen2","quantization_config":{"quant_method":"fbgemm_fp8","fmt":"e4m3"}}"#, "fbgemm_fp8:e4m3"),
            ("vlm-fb", #"{"model_type":"qwen2_vl","text_config":{"quantization_config":{"quant_method":"fbgemm_fp8","fmt":"e4m3"}}}"#, "fbgemm_fp8:e4m3"),
            ("mxfp8", #"{"model_type":"qwen2","quantization_config":{"quant_method":"mxfp8"}}"#, "hf:mxfp8"),
            ("bnb", #"{"model_type":"qwen2","quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true,"bnb_4bit_quant_type":"nf4"}}"#, "hf:bnb:nf4"),
            ("gptq", #"{"model_type":"qwen2","quantization_config":{"quant_method":"gptq","bits":4,"group_size":128}}"#, "hf:gptq:4:128"),
            ("fp6", #"{"model_type":"qwen2","quantization_config":{"quant_method":"fp6_llm","format":"e3m2"}}"#, "hf:fp6_llm:e3m2"),
        ]
        for (name, cfg, expectedFormat) in configCases {
            let dir = root.appending(component: name)
            try Self.writeConfig(cfg, to: dir)
            let det = try UniversalSourceReader.detect(at: dir)
            #expect(det.format == expectedFormat)
            Self.assertStreamingPreflight(det)
        }

        let sqWithAct = root.appending(component: "sq-with-act")
        try Self.writeConfig(#"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":8,"per_channel":true}}"#, to: sqWithAct)
        try save(arrays: [
            "model.layers.0.self_attn.q_proj.weight": MLXArray([Int8](repeating: 2, count: 64), [8, 8]),
            "model.layers.0.self_attn.q_proj.weight_scale": MLXArray([Float](repeating: 0.5, count: 8), [8, 1]),
            "model.layers.0.self_attn.q_proj.act_scales": MLXArray([Float](repeating: 1.0, count: 8), [8]),
        ], url: sqWithAct.appending(component: "model.safetensors"))
        let sqDet = try UniversalSourceReader.detect(at: sqWithAct)
        #expect(sqDet.format == "smoothquant:w8a8")
        Self.assertStreamingPreflight(sqDet)
    }

    @Test("UniversalSourceReader.detect infers EXL2, EXL3, and SmoothQuant from tensor headers when quantization_config is absent")
    func detectFromTensorHeadersWithoutConfig() throws {
        let root = try Self.makeTempDir(prefix: "w26-detect-headers")
        defer { try? FileManager.default.removeItem(at: root) }

        let exl2NoCfg = root.appending(component: "exl2-nocfg")
        _ = try Self.makeEXL2Fixture(at: exl2NoCfg, configJSON: #"{"model_type":"qwen2"}"#)
        #expect(try UniversalSourceReader.detect(at: exl2NoCfg).format == "exl2:4.0")

        let exl3NoCfg = root.appending(component: "exl3-nocfg")
        try Self.writeConfig(#"{"model_type":"qwen2"}"#, to: exl3NoCfg)
        try save(arrays: [
            "model.layers.0.self_attn.q_proj.trellis": MLXArray([UInt16](repeating: 1, count: 16), [4, 4]),
            "model.layers.0.self_attn.q_proj.suh": MLXArray([Float](repeating: 1.0, count: 4), [4]),
        ], url: exl3NoCfg.appending(component: "model.safetensors"))
        #expect(try UniversalSourceReader.detect(at: exl3NoCfg).format == "exl3:4.0")

        let sqNoCfg = root.appending(component: "sq-nocfg")
        try Self.writeConfig(#"{"model_type":"qwen2"}"#, to: sqNoCfg)
        try save(arrays: [
            "model.layers.0.self_attn.q_proj.weight": MLXArray([Int8](repeating: 3, count: 64), [8, 8]),
            "model.layers.0.self_attn.q_proj.weight_scale": MLXArray([Float](repeating: 0.5, count: 8), [8, 1]),
            "model.layers.0.self_attn.q_proj.act_scales": MLXArray([Float](repeating: 1.0, count: 8), [8]),
        ], url: sqNoCfg.appending(component: "model.safetensors"))
        let sqNoCfgDet = try UniversalSourceReader.detect(at: sqNoCfg)
        #expect(sqNoCfgDet.format == "smoothquant:w8a8")
        Self.assertStreamingPreflight(sqNoCfgDet)
    }

    @Test("End-to-end UniversalModelConverter converts cross-shard EXL2 and TorchAO int4/int8 to BF16 and affine:4:64")
    func endToEndConvertEXL2AndTorchAOInt() async throws {
        let root = try Self.makeTempDir(prefix: "w26-e2e-int")
        defer { try? FileManager.default.removeItem(at: root) }

        let exl2Src = root.appending(component: "exl2-split")
        let exl2Exp = try Self.makeEXL2Fixture(at: exl2Src, configJSON: #"{"model_type":"qwen2"}"#, splitShards: true)
        try await Self.convertAndCheck(src: exl2Src, root: root, tag: "exl2", expected: exl2Exp)

        let (rows, cols) = (8, 64)
        let embed = MLXArray([Float](repeating: 0.25, count: 16), [4, 4])
        let packed4 = MLXArray((0 ..< rows * (cols / 2)).map { UInt8(($0 * 17 + 0x23) & 0xFF) }, [rows, cols / 2])
        let s4 = MLXArray((0 ..< rows).map { Float(0.05) * Float(($0 % 4) + 1) }, [rows, 1])
        let exp4 = try HFExternalQuantImporter.dequantizeTorchAOInt4(packed: packed4, scales: s4, groupSize: 64, dtype: .float32)
        eval(exp4)
        let tao4Src = root.appending(component: "tao4-src")
        try Self.writeConfig(#"{"model_type":"qwen2","quantization_config":{"quant_method":"torchao","quant_type":"int4_weight_only","group_size":64,"modules_to_not_convert":["model.embed_tokens"]}}"#, to: tao4Src, tokenizer: true)
        try save(arrays: [
            "model.embed_tokens.weight": embed,
            "model.layers.0.self_attn.q_proj.weight": packed4,
            "model.layers.0.self_attn.q_proj.weight_scale": s4,
        ], url: tao4Src.appending(component: "model.safetensors"))
        try await Self.convertAndCheck(src: tao4Src, root: root, tag: "tao4", expected: exp4)

        let int8W = MLXArray((0 ..< rows * cols).map { Int8((($0 * 7) % 100) - 50) }, [rows, cols])
        let int8S = MLXArray((0 ..< rows).map { Float(0.02) * Float($0 + 1) }, [rows, 1])
        let expI8 = try HFExternalQuantImporter.dequantizeTorchAOInt8(weight: int8W, scales: int8S, dtype: .float32)
        eval(expI8)
        for (tag, variant) in [("tao8", "int8_weight_only"), ("tao8d", "int8_dynamic_activation_int8_weight")] {
            let src = root.appending(component: "\(tag)-src")
            try Self.writeConfig("{\"model_type\":\"qwen2\",\"quantization_config\":{\"quant_method\":\"torchao\",\"quant_type\":\"\(variant)\"}}", to: src, tokenizer: true)
            try save(arrays: [
                "model.embed_tokens.weight": embed,
                "model.layers.0.self_attn.q_proj.weight": int8W,
                "model.layers.0.self_attn.q_proj.weight_scale": int8S,
            ], url: src.appending(component: "model.safetensors"))
            try await Self.convertAndCheck(src: src, root: root, tag: tag, expected: expI8)
        }
    }

    @Test("End-to-end UniversalModelConverter converts SmoothQuant W8A8, TorchAO FP8, and nested fbgemm_fp8 to BF16 and affine:4:64")
    func endToEndConvertSmoothQuantAndFP8() async throws {
        let root = try Self.makeTempDir(prefix: "w26-e2e-fp8")
        defer { try? FileManager.default.removeItem(at: root) }

        let (rows, cols) = (8, 64)
        let embed = MLXArray([Float](repeating: 0.25, count: 16), [4, 4])
        let int8W = MLXArray((0 ..< rows * cols).map { Int8((($0 * 7) % 100) - 50) }, [rows, cols])
        let int8S = MLXArray((0 ..< rows).map { Float(0.02) * Float($0 + 1) }, [rows, 1])
        let expI8 = try HFExternalQuantImporter.dequantizeTorchAOInt8(weight: int8W, scales: int8S, dtype: .float32)
        eval(expI8)

        let sqSrc = root.appending(component: "sq-src")
        try Self.writeConfig(#"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":8,"per_channel":true,"modules_to_not_convert":["model.embed_tokens"]}}"#, to: sqSrc, tokenizer: true)
        try save(arrays: [
            "model.embed_tokens.weight": embed,
            "model.layers.0.self_attn.q_proj.weight": int8W,
            "model.layers.0.self_attn.q_proj.weight_scale": int8S,
            "model.layers.0.self_attn.q_proj.act_scales": MLXArray([Float](repeating: 1.0, count: cols), [cols]),
        ], url: sqSrc.appending(component: "model.safetensors"))
        try await Self.convertAndCheck(src: sqSrc, root: root, tag: "sq", expected: expI8)

        let fp8Bytes = MLXArray((0 ..< rows * cols).map { _ in UInt8(0x38) }, [rows, cols])
        let fp8S = MLXArray((0 ..< rows).map { Float(0.25) * Float($0 + 1) }, [rows, 1])
        let expFP8 = try HFExternalQuantImporter.dequantizeFBGEMMFP8(weight: fp8Bytes, weightScale: fp8S, dtype: .float32)
        eval(expFP8)
        let taoFP8Src = root.appending(component: "taofp8-src")
        try Self.writeConfig(#"{"model_type":"qwen2","quantization_config":{"quant_method":"torchao","quant_type":"float8_weight_only"}}"#, to: taoFP8Src, tokenizer: true)
        try save(arrays: [
            "model.embed_tokens.weight": embed,
            "model.layers.0.self_attn.q_proj.weight": fp8Bytes,
            "model.layers.0.self_attn.q_proj.weight_scale": fp8S,
        ], url: taoFP8Src.appending(component: "model.safetensors"))
        try await Self.convertAndCheck(src: taoFP8Src, root: root, tag: "taofp8", expected: expFP8)

        let fbSrc = root.appending(component: "fb-src")
        try Self.writeConfig(#"{"model_type":"qwen2_vl","text_config":{"quantization_config":{"quant_method":"fbgemm_fp8","fmt":"e4m3","modules_to_not_convert":["model.embed_tokens"]}}}"#, to: fbSrc, tokenizer: true)
        try save(arrays: [
            "model.embed_tokens.weight": embed,
            "model.layers.0.self_attn.q_proj.weight": fp8Bytes,
            "model.layers.0.self_attn.q_proj.weight_scale_inv": fp8S,
        ], url: fbSrc.appending(component: "model.safetensors"))
        try await Self.convertAndCheck(src: fbSrc, root: root, tag: "fb", expected: expFP8)
    }
}

extension Wave26EXLTorchAOWiringTests {
    @Test("Negative cases reject missing companions, EXL3 missing suh/svh, ignored packed q_weight, and duplicate keys in both orderings")
    func negativeAndDuplicateKeyRejection() throws {
        let root = try Self.makeTempDir(prefix: "w26-neg")
        defer { try? FileManager.default.removeItem(at: root) }

        let exl2MissMax = root.appending(component: "exl2-miss-max")
        _ = try Self.makeEXL2Fixture(at: exl2MissMax, configJSON: #"{"model_type":"qwen2","quantization_config":{"quant_method":"exl2","bits":4.0}}"#, includeQScaleMax: false)
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: exl2MissMax, to: root.appending(component: "exl2-miss-max-out"), dtype: .float32)
        }

        let exl2IgnoredQ = root.appending(component: "exl2-ignored-q")
        _ = try Self.makeEXL2Fixture(at: exl2IgnoredQ, configJSON: #"{"model_type":"qwen2","quantization_config":{"quant_method":"exl2","bits":4.0,"modules_to_not_convert":["model.layers.0.self_attn.q_proj"]}}"#)
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: exl2IgnoredQ, to: root.appending(component: "exl2-ignored-q-out"), dtype: .float32)
        }

        let exl3MissSVH = root.appending(component: "exl3-miss-svh")
        try Self.writeConfig(#"{"model_type":"qwen2","quantization_config":{"quant_method":"exl3","bits":3.0}}"#, to: exl3MissSVH)
        try save(arrays: [
            "model.layers.0.q_proj.trellis": MLXArray([UInt16](repeating: 1, count: 16), [4, 4]),
            "model.layers.0.q_proj.suh": MLXArray([Float](repeating: 1.0, count: 4), [4]),
        ], url: exl3MissSVH.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: exl3MissSVH, to: root.appending(component: "exl3-miss-svh-out"), dtype: .float32)
        }

        let dupSameKey = root.appending(component: "dup-same")
        try Self.writeConfig(#"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":8,"per_channel":true}}"#, to: dupSameKey)
        try save(arrays: [
            "model.layers.0.q_proj.weight": MLXArray([Int8](repeating: 1, count: 4), [2, 2]),
            "model.layers.0.q_proj.weight_scale": MLXArray([Float(1.0), 1.0], [2, 1]),
        ], url: dupSameKey.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: [
            "model.layers.0.q_proj.weight": MLXArray([Int8](repeating: 2, count: 4), [2, 2]),
        ], url: dupSameKey.appending(component: "model-00002-of-00002.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: dupSameKey, to: root.appending(component: "dup-same-out"), dtype: .float32)
        }

        for reversed in [false, true] {
            let dupDir = root.appending(component: reversed ? "dup-exl2-rev" : "dup-exl2-fwd")
            _ = try Self.makeEXL2Fixture(at: dupDir, configJSON: #"{"model_type":"qwen2","quantization_config":{"quant_method":"exl2","bits":4.0}}"#)
            let shard1Name = reversed ? "model-00002-of-00002.safetensors" : "model-00001-of-00002.safetensors"
            let shard2Name = reversed ? "model-00001-of-00002.safetensors" : "model-00002-of-00002.safetensors"
            let base = try loadArrays(url: dupDir.appending(component: "model.safetensors"))
            try FileManager.default.removeItem(at: dupDir.appending(component: "model.safetensors"))
            try save(arrays: base, url: dupDir.appending(component: shard1Name))
            try save(arrays: [
                "model.layers.0.self_attn.q_proj.weight": MLXArray([Float](repeating: 0.0, count: 8 * 64), [8, 64]),
            ], url: dupDir.appending(component: shard2Name))
            #expect(throws: BasaltError.self) {
                _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: dupDir, to: root.appending(component: "dup-exl2-out-\(reversed)"), dtype: .float32)
            }
        }
    }

    @Test("Missing scale throws for TorchAO int4 and fbgemm_fp8 while wrong scale shape throws for SmoothQuant")
    func missingScaleAndShapeMismatchRejection() throws {
        let root = try Self.makeTempDir(prefix: "w26-shapes")
        defer { try? FileManager.default.removeItem(at: root) }

        let taoMiss = root.appending(component: "tao-miss")
        try Self.writeConfig(#"{"model_type":"qwen2","quantization_config":{"quant_method":"torchao","quant_type":"int4_weight_only","group_size":64}}"#, to: taoMiss)
        try save(arrays: ["model.layers.0.q_proj.weight": MLXArray([UInt8](repeating: 0x33, count: 64), [2, 32])], url: taoMiss.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: taoMiss, to: root.appending(component: "tao-miss-out"), dtype: .float32)
        }

        let fbMiss = root.appending(component: "fb-miss")
        try Self.writeConfig(#"{"model_type":"qwen2","quantization_config":{"quant_method":"fbgemm_fp8","fmt":"e4m3"}}"#, to: fbMiss)
        try save(arrays: ["model.layers.0.q_proj.weight": MLXArray([UInt8](repeating: 0x38, count: 4), [2, 2])], url: fbMiss.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: fbMiss, to: root.appending(component: "fb-miss-out"), dtype: .float32)
        }

        let sqBad = root.appending(component: "sq-bad")
        try Self.writeConfig(#"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":8,"per_channel":true}}"#, to: sqBad)
        try save(arrays: [
            "model.layers.0.q_proj.weight": MLXArray([Int8](repeating: 1, count: 4), [2, 2]),
            "model.layers.0.q_proj.weight_scale": MLXArray([Float(1.0)], [1]),
        ], url: sqBad.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: sqBad, to: root.appending(component: "sq-bad-out"), dtype: .float32)
        }
    }

    @Test("EXL2 validates q_perm inversion and consistency, ShardCompanions rejects duplicate companions, and strict JSON rejects bad NSNumbers")
    func exl2PermDuplicateCompanionAndStrictJSON() throws {
        let root = try Self.makeTempDir(prefix: "w26-r2-exl")
        defer { try? FileManager.default.removeItem(at: root) }

        let permDir = root.appending(component: "exl2-qperm")
        _ = try Self.makeEXL2Fixture(at: permDir, configJSON: #"{"model_type":"qwen2"}"#)
        let base = try loadArrays(url: permDir.appending(component: "model.safetensors"))
        let perm = (0 ..< 64).reversed().map(Int32.init)
        let inv = perm
        var withPerm = base
        withPerm["model.layers.0.self_attn.q_proj.q_perm"] = MLXArray(perm, [64])
        try save(arrays: withPerm, url: permDir.appending(component: "model.safetensors"))
        let outPerm = root.appending(component: "exl2-qperm-out")
        _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: permDir, to: outPerm, dtype: .float32)
        let expected = try HFExternalQuantImporter.dequantizeEXL2(
            qWeight: base["model.layers.0.self_attn.q_proj.q_weight"]!,
            qGroups: base["model.layers.0.self_attn.q_proj.q_groups"]!,
            qScale: base["model.layers.0.self_attn.q_proj.q_scale"]!,
            qScaleMax: base["model.layers.0.self_attn.q_proj.q_scale_max"]!,
            qInvPerm: MLXArray(inv, [64]),
            dtype: .float32
        )
        let got = try loadArrays(url: outPerm.appending(component: "model.safetensors"))["model.layers.0.self_attn.q_proj.weight"]!
        eval(expected, got)
        #expect(Self.relError(got, expected) < 1e-5)

        var badInv = perm
        badInv[0] = 0
        badInv[63] = 63
        withPerm["model.layers.0.self_attn.q_proj.q_invperm"] = MLXArray(badInv, [64])
        try save(arrays: withPerm, url: permDir.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: permDir, to: root.appending(component: "exl2-badinv-out"), dtype: .float32)
        }

        let dupComp = root.appending(component: "dup-comp")
        try Self.writeConfig(#"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":8,"per_channel":true}}"#, to: dupComp)
        try save(arrays: ["model.layers.0.q_proj.weight": MLXArray([Int8](repeating: 1, count: 4), [2, 2]), "model.layers.0.q_proj.weight_scale": MLXArray([Float(1), 1], [2, 1])], url: dupComp.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: ["model.layers.0.q_proj.weight_scale": MLXArray([Float(2), 2], [2, 1])], url: dupComp.appending(component: "model-00002-of-00002.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: dupComp, to: root.appending(component: "dup-comp-out"), dtype: .float32)
        }

        for badJSON in [
            #"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":8.9}}"#,
            #"{"model_type":"qwen2","quantization_config":{"quant_method":"torchao","quant_type":"int4_weight_only","group_size":true}}"#,
            #"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":8,"per_channel":2}}"#,
        ] {
            #expect(throws: BasaltError.self) {
                _ = try ExtendedExternalQuantDetector.detect(configData: Data(badJSON.utf8), tensorNames: [])
            }
        }

        let badPermFloat = root.appending(component: "exl2-float-perm")
        _ = try Self.makeEXL2Fixture(at: badPermFloat, configJSON: #"{"model_type":"qwen2"}"#)
        var floatPermMap = try loadArrays(url: badPermFloat.appending(component: "model.safetensors"))
        var floatPerm = (0 ..< 64).map { Float($0) }
        floatPerm[0] = 0.5
        floatPerm[1] = 1.5
        floatPermMap["model.layers.0.self_attn.q_proj.q_perm"] = MLXArray(floatPerm, [64])
        try save(arrays: floatPermMap, url: badPermFloat.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: badPermFloat, to: root.appending(component: "exl2-float-perm-out"), dtype: .float32)
        }

        let badPermOverflow = root.appending(component: "exl2-overflow-perm")
        _ = try Self.makeEXL2Fixture(at: badPermOverflow, configJSON: #"{"model_type":"qwen2"}"#)
        var overflowPermMap = try loadArrays(url: badPermOverflow.appending(component: "model.safetensors"))
        var overflowPerm = (0 ..< 64).map { Int64($0) }
        overflowPerm[0] = 4_294_967_296
        overflowPermMap["model.layers.0.self_attn.q_proj.q_perm"] = MLXArray(overflowPerm, [64])
        try save(arrays: overflowPermMap, url: badPermOverflow.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: badPermOverflow, to: root.appending(component: "exl2-overflow-perm-out"), dtype: .float32)
        }
    }
}

import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("AMD Quark FP8, MXFP4, MXFP6, INT4/UINT4, and INT8/UINT8 detection and canonical importer (#1754)")
struct AMDQuarkQuantTests {
    @Test("AMDQuarkParser returns nil for non-Quark configs and detects all supported dtypes", arguments: [
        ("fp8_e4m3", AMDQuarkDType.fp8E4M3, AMDQuarkQScheme.perTensor),
        ("fp8_e5m2", AMDQuarkDType.fp8E5M2, AMDQuarkQScheme.perChannel),
        ("mxfp4", AMDQuarkDType.mxfp4, AMDQuarkQScheme.perGroup),
        ("mxfp6_e3m2", AMDQuarkDType.mxfp6E3M2, AMDQuarkQScheme.perGroup),
        ("mxfp6_e2m3", AMDQuarkDType.mxfp6E2M3, AMDQuarkQScheme.perGroup),
        ("int4", AMDQuarkDType.int4, AMDQuarkQScheme.perGroup),
        ("uint4", AMDQuarkDType.uint4, AMDQuarkQScheme.perGroup),
        ("int8", AMDQuarkDType.int8, AMDQuarkQScheme.perChannel),
        ("uint8", AMDQuarkDType.uint8, AMDQuarkQScheme.perTensor),
    ])
    func parserDetectsAllQuarkDTypes(rawDType: String, expected: AMDQuarkDType, scheme: AMDQuarkQScheme) throws {
        let nonQuark = #"{"quantization_config":{"quant_method":"fp8","fmt":"e4m3"}}"#
        #expect(try AMDQuarkParser.parse(configData: Data(nonQuark.utf8)) == nil)

        let groupField = scheme == .perGroup ? #","group_size":32"# : ""
        let json = """
        {"quantization_config":{"quant_method":"quark","global_quant_config":{"weight":{"dtype":"\(rawDType)","qscheme":"\(scheme.rawValue)"\(groupField)}},"exclude":["lm_head","*.gate"]}}
        """
        let cfg = try #require(try AMDQuarkParser.parse(configData: Data(json.utf8)))
        #expect(cfg.globalWeight?.dtype == expected)
        #expect(cfg.globalWeight?.qscheme == scheme)
        #expect(cfg.detectedFormatLabel == "hf:quark:\(rawDType)")
        #expect(cfg.isExcluded("lm_head"))
        #expect(cfg.isExcluded("model.layers.0.mlp.gate"))
        #expect(cfg.spec(for: "model.layers.0.self_attn.q_proj")?.dtype == expected)
        #expect(cfg.spec(for: "lm_head") == nil)
    }

    @Test("AMDQuarkParser resolves layer_quant_config overrides and e8m0 alias dtypes")
    func parserLayerOverridesAndMXAliases() throws {
        let json = """
        {
          "quantization_config": {
            "quant_method": "quark",
            "global_quant_config": { "weight": { "dtype": "fp4", "scale_format": "e8m0" } },
            "layer_quant_config": {
              "model.layers.0.self_attn.q_proj": { "weight": { "dtype": "fp6_e3m2", "scale_format": "e8m0", "group_size": 32 } },
              "*.down_proj": { "weight": { "dtype": "fp6_e2m3", "scale_format": "e8m0" } }
            },
            "exclude": ["model.layers.0.mlp.down_proj"]
          }
        }
        """
        let cfg = try #require(try AMDQuarkParser.parse(configData: Data(json.utf8)))
        #expect(cfg.detectedFormatLabel == "hf:quark:mixed")
        #expect(cfg.spec(for: "model.layers.1.mlp.up_proj")?.dtype == .mxfp4)
        #expect(cfg.spec(for: "model.layers.1.mlp.up_proj")?.groupSize == 32)
        #expect(cfg.spec(for: "model.layers.0.self_attn.q_proj")?.dtype == .mxfp6E3M2)
        #expect(cfg.spec(for: "model.layers.2.mlp.down_proj")?.dtype == .mxfp6E2M3)
        #expect(cfg.spec(for: "model.layers.0.mlp.down_proj") == nil)
    }

    @Test("AMDQuarkMicro matches OCP E8M0, E4M3, E5M2, FP4 E2M1, and FP6 E3M2/E2M3 bit encodings")
    func microFormatReferenceValues() throws {
        #expect(AMDQuarkMicro.e8m0Value(forByte: 0x00) == scalbn(1.0, -127))
        #expect(AMDQuarkMicro.e8m0Value(forByte: 0x7F) == 1.0)
        #expect(AMDQuarkMicro.e8m0Value(forByte: 0x80) == 2.0)
        #expect(AMDQuarkMicro.e8m0Value(forByte: 0xFE) == scalbn(1.0, 127))
        #expect(AMDQuarkMicro.e8m0Value(forByte: 0xFF).isNaN)

        #expect(AMDQuarkMicro.e4m3Value(forByte: 0x38) == 1.0)
        #expect(AMDQuarkMicro.e4m3Value(forByte: 0x7E) == 448.0)
        #expect(AMDQuarkMicro.e4m3Value(forByte: 0x7F).isNaN)

        #expect(AMDQuarkMicro.e5m2Value(forByte: 0x00) == 0.0)
        #expect(AMDQuarkMicro.e5m2Value(forByte: 0x01) == Float(1.0 / 65536.0))
        #expect(AMDQuarkMicro.e5m2Value(forByte: 0x3C) == 1.0)
        #expect(AMDQuarkMicro.e5m2Value(forByte: 0x7B) == 57344.0)
        #expect(AMDQuarkMicro.e5m2Value(forByte: 0x7C) == .infinity)
        #expect(AMDQuarkMicro.e5m2Value(forByte: 0xFC) == -.infinity)
        #expect(AMDQuarkMicro.e5m2Value(forByte: 0x7D).isNaN)

        #expect(AMDQuarkMicro.fp4E2M1Value(forNibble: 0x00) == 0.0)
        #expect(AMDQuarkMicro.fp4E2M1Value(forNibble: 0x01) == 0.5)
        #expect(AMDQuarkMicro.fp4E2M1Value(forNibble: 0x07) == 6.0)
        #expect(AMDQuarkMicro.fp4E2M1Value(forNibble: 0x0F) == -6.0)

        #expect(AMDQuarkMicro.fp6E3M2Value(forCode: 0x00) == 0.0)
        #expect(AMDQuarkMicro.fp6E3M2Value(forCode: 0x01) == 0.0625)
        #expect(AMDQuarkMicro.fp6E3M2Value(forCode: 0x1F) == 28.0)
        #expect(AMDQuarkMicro.fp6E3M2Value(forCode: 0x3F) == -28.0)

        #expect(AMDQuarkMicro.fp6E2M3Value(forCode: 0x00) == 0.0)
        #expect(AMDQuarkMicro.fp6E2M3Value(forCode: 0x01) == 0.125)
        #expect(AMDQuarkMicro.fp6E2M3Value(forCode: 0x1F) == 7.5)
        #expect(AMDQuarkMicro.fp6E2M3Value(forCode: 0x3F) == -7.5)

        let codes: [UInt8] = [0, 17, 35, 63, 12, 24, 48, 5]
        let packed = try AMDQuarkMicro.packMXFP6Codes(codes)
        #expect(packed.count == 6)
        #expect(try AMDQuarkMicro.unpackMXFP6Bytes(packed, elementCount: codes.count) == codes)
    }

    @Test("AMDQuarkParser and geometry validator reject malformed configs and shapes")
    func malformedConfigAndShapeRejection() {
        let badConfigs = [
            #"{"quantization_config":{"quant_method":"quark"}}"#,
            #"{"quantization_config":{"quant_method":"quark","global_quant_config":{"weight":{"dtype":"fp99"}}}}"#,
            #"{"quantization_config":{"quant_method":"quark","global_quant_config":{"weight":{"dtype":"fp8_e4m3","qscheme":"per_tensor_bad"}}}}"#,
            #"{"quantization_config":{"quant_method":"quark","global_quant_config":{"weight":{"dtype":"int4","qscheme":"per_group"}}}}"#,
            #"{"quantization_config":{"quant_method":"quark","global_quant_config":{"weight":{"dtype":"int4","qscheme":"per_group","group_size":true}}}}"#,
            #"{"quantization_config":{"quant_method":"quark","global_quant_config":{"weight":{"dtype":"int8","qscheme":"per_channel","ch_axis":3}}}}"#,
            #"{"quantization_config":{"quant_method":"quark","global_quant_config":{"weight":{"dtype":"int8"}},"exclude":[123]}}"#,
        ]
        for json in badConfigs {
            #expect(throws: BasaltError.self) {
                _ = try AMDQuarkParser.parse(configData: Data(json.utf8))
            }
        }

        let groupSpec = AMDQuarkTensorSpec(dtype: .mxfp4, qscheme: .perGroup, groupSize: 32, isE8M0Scale: true)
        #expect(throws: BasaltError.self) {
            _ = try groupSpec.validateGeometry(logicalShape: [4, 48], scaleShape: [4, 1])
        }
        #expect(throws: BasaltError.self) {
            _ = try groupSpec.validateGeometry(logicalShape: [4, 64], scaleShape: [4, 3])
        }
        #expect(throws: BasaltError.self) {
            _ = try groupSpec.validateGeometry(logicalShape: [4, 64], scaleShape: [4, 2], zeroPointShape: [4, 3])
        }
    }
}

extension AMDQuarkQuantTests {
    @Test("FP8 E4M3 and E5M2 decode matches reference for per-tensor and per-channel axes")
    func fp8PerTensorAndPerChannelParity() throws {
        let keys = MLXRandom.split(key: MLXRandom.key(175401), into: 2)
        let raw = MLXRandom.randInt(low: 0, high: 256, [4, 6], key: keys[0]).asType(.uint8)
        let rawBytes = raw.asArray(UInt8.self)

        let e4m3Spec = AMDQuarkTensorSpec(dtype: .fp8E4M3, qscheme: .perTensor)
        let e4m3Out = try HFExternalQuantImporter.dequantizeAMDQuarkWeight(
            weight: raw, scale: MLXArray(Float(0.25)), spec: e4m3Spec, dtype: .float32
        ).asArray(Float.self)
        for idx in 0 ..< rawBytes.count {
            let expected = AMDQuarkMicro.e4m3Value(forByte: rawBytes[idx]) * 0.25
            if expected.isNaN {
                #expect(e4m3Out[idx].isNaN)
            } else {
                #expect(abs(e4m3Out[idx] - expected) <= 1e-6)
            }
        }

        let safeRaw = MLXRandom.randInt(low: 0, high: 0x78, [4, 6], key: keys[1]).asType(.uint8)
        let safeBytes = safeRaw.asArray(UInt8.self)
        let rowScales: [Float] = [0.25, 0.5, 1.0, 2.0]
        let e5m2RowSpec = AMDQuarkTensorSpec(dtype: .fp8E5M2, qscheme: .perChannel, chAxis: 0)
        let e5m2RowOut = try HFExternalQuantImporter.dequantizeAMDQuarkWeight(
            weight: safeRaw, scale: MLXArray(rowScales, [4, 1]), spec: e5m2RowSpec, dtype: .float32
        ).asArray(Float.self)
        for r in 0 ..< 4 {
            for c in 0 ..< 6 {
                let expected = AMDQuarkMicro.e5m2Value(forByte: safeBytes[r * 6 + c]) * rowScales[r]
                #expect(abs(e5m2RowOut[r * 6 + c] - expected) <= 1e-6)
            }
        }

        let colScales: [Float] = [0.5, 1.0, 1.5, 2.0, 0.25, 4.0]
        let e5m2ColSpec = AMDQuarkTensorSpec(dtype: .fp8E5M2, qscheme: .perChannel, chAxis: 1)
        let e5m2ColOut = try HFExternalQuantImporter.dequantizeAMDQuarkWeight(
            weight: safeRaw, scale: MLXArray(colScales, [1, 6]), spec: e5m2ColSpec, dtype: .float32
        ).asArray(Float.self)
        for r in 0 ..< 4 {
            for c in 0 ..< 6 {
                let expected = AMDQuarkMicro.e5m2Value(forByte: safeBytes[r * 6 + c]) * colScales[c]
                #expect(abs(e5m2ColOut[r * 6 + c] - expected) <= 1e-6)
            }
        }
    }

    @Test("MXFP4 and MXFP6 E3M2/E2M3 decode with E8M0 per-group scales matches CPU reference")
    func mxfp4AndMXFP6Parity() throws {
        let (rows, cols, groupSize) = (2, 64, 32)
        let groups = cols / groupSize
        let expBytes: [UInt8] = [125, 127, 128, 126]
        let e8m0Scale = MLXArray(expBytes, [rows, groups])

        let keys = MLXRandom.split(key: MLXRandom.key(175402), into: 2)
        let fp4Packed = MLXRandom.randInt(low: 0, high: 256, [rows, cols / 2], key: keys[0]).asType(.uint8)
        let fp4Bytes = fp4Packed.asArray(UInt8.self)
        let fp4Spec = AMDQuarkTensorSpec(dtype: .mxfp4, qscheme: .perGroup, groupSize: groupSize, isE8M0Scale: true)
        let fp4Out = try HFExternalQuantImporter.dequantizeAMDQuarkWeight(
            weight: fp4Packed, scale: e8m0Scale, spec: fp4Spec, dtype: .float32
        ).asArray(Float.self)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                let byte = fp4Bytes[r * (cols / 2) + (c / 2)]
                let nibble = (c & 1) == 0 ? (byte & 0x0F) : ((byte >> 4) & 0x0F)
                let expected = AMDQuarkMicro.fp4E2M1Value(forNibble: nibble) * AMDQuarkMicro.e8m0Value(forByte: expBytes[r * groups + c / groupSize])
                #expect(abs(fp4Out[r * cols + c] - expected) <= 1e-6)
            }
        }

        let codes = MLXRandom.randInt(low: 0, high: 64, [rows, cols], key: keys[1]).asArray(Int32.self).map(UInt8.init)
        let packed6 = try AMDQuarkMicro.packMXFP6Codes(codes)
        let packed6Arr = MLXArray(packed6, [rows, (cols * 3) / 4])
        for (dtype, valueFn) in [
            (AMDQuarkDType.mxfp6E3M2, AMDQuarkMicro.fp6E3M2Value(forCode:)),
            (AMDQuarkDType.mxfp6E2M3, AMDQuarkMicro.fp6E2M3Value(forCode:)),
        ] {
            let spec = AMDQuarkTensorSpec(dtype: dtype, qscheme: .perGroup, groupSize: groupSize, isE8M0Scale: true)
            let out = try HFExternalQuantImporter.dequantizeAMDQuarkWeight(
                weight: packed6Arr, scale: e8m0Scale, spec: spec, dtype: .float32
            ).asArray(Float.self)
            for r in 0 ..< rows {
                for c in 0 ..< cols {
                    let expected = valueFn(codes[r * cols + c]) * AMDQuarkMicro.e8m0Value(forByte: expBytes[r * groups + c / groupSize])
                    #expect(abs(out[r * cols + c] - expected) <= 1e-6)
                }
            }
        }

        let badPacked6 = MLXArray([UInt8](repeating: 0, count: 10), [2, 5])
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeAMDQuarkWeight(
                weight: badPacked6,
                scale: MLXArray([Float](repeating: 1.0, count: 2), [2, 1]),
                spec: AMDQuarkTensorSpec(dtype: .mxfp6E3M2, qscheme: .perGroup, groupSize: 8),
                dtype: .float32
            )
        }
    }

    @Test("INT4/UINT4 (uint8 and uint32 packed) and INT8/UINT8 decode with zero-points matches reference")
    func integerQuantDequantParity() throws {
        let int4Bytes: [UInt8] = [0x90, 0xFA, 0x71, 0x82]
        let int4Spec = AMDQuarkTensorSpec(dtype: .int4, qscheme: .perGroup, groupSize: 4, symmetric: true)
        let int4Out = try HFExternalQuantImporter.dequantizeAMDQuarkWeight(
            weight: MLXArray(int4Bytes, [1, 4]),
            scale: MLXArray([Float(0.5), 1.0], [1, 2]),
            spec: int4Spec,
            dtype: .float32
        ).asArray(Float.self)
        #expect(int4Out == [0.0, -3.5, -3.0, -0.5, 1.0, 7.0, 2.0, -8.0])

        let u32Word: UInt32 = 0x7654_3210
        let uint4Spec = AMDQuarkTensorSpec(dtype: .uint4, qscheme: .perGroup, groupSize: 8, symmetric: false)
        let uint4Out = try HFExternalQuantImporter.dequantizeAMDQuarkWeight(
            weight: MLXArray([u32Word], [1, 1]),
            scale: MLXArray([Float(0.25)], [1, 1]),
            zeroPoint: MLXArray([Float(3.0)], [1, 1]),
            spec: uint4Spec,
            dtype: .float32
        ).asArray(Float.self)
        #expect(uint4Out == (0 ..< 8).map { (Float($0) - 3.0) * 0.25 })

        let int8Vals: [Int8] = [-128, -1, 0, 127]
        let int8Out = try HFExternalQuantImporter.dequantizeAMDQuarkWeight(
            weight: MLXArray(int8Vals, [2, 2]).view(dtype: .uint8),
            scale: MLXArray([Float(0.5), 0.25], [2, 1]),
            spec: AMDQuarkTensorSpec(dtype: .int8, qscheme: .perChannel, chAxis: 0),
            dtype: .float32
        ).asArray(Float.self)
        #expect(int8Out == [-64.0, -0.5, 0.0, 31.75])

        let uint8Out = try HFExternalQuantImporter.dequantizeAMDQuarkWeight(
            weight: MLXArray([UInt8]([10, 20, 30, 40]), [2, 2]),
            scale: MLXArray([Float(0.5)], [1]),
            zeroPoint: MLXArray([Float(10.0)], [1]),
            spec: AMDQuarkTensorSpec(dtype: .uint8, qscheme: .perTensor, symmetric: false),
            dtype: .float32
        ).asArray(Float.self)
        #expect(uint8Out == [0.0, 5.0, 10.0, 15.0])
    }
}

extension AMDQuarkQuantTests {
    @Test("Canonical Quark directory export decodes across shards, honors layer overrides and excludes, and strips companions")
    func canonicalDirectoryExportRoundTrip() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-quark-\(UUID().uuidString)")
        let src = root.appending(component: "src")
        let dst = root.appending(component: "dst")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)

        let cfgObj: [String: Any] = [
            "model_type": "qwen3",
            "quantization_config": [
                "quant_method": "quark",
                "global_quant_config": [
                    "weight": ["dtype": "fp8_e4m3", "qscheme": "per_tensor"],
                ],
                "layer_quant_config": [
                    "model.layers.0.mlp.down_proj": [
                        "weight": ["dtype": "uint8", "qscheme": "per_channel", "ch_axis": 0, "symmetric": false],
                    ],
                ],
                "exclude": ["lm_head"],
            ],
        ]
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: src.appending(component: "config.json"))

        try save(
            arrays: [
                "model.layers.0.self_attn.q_proj.weight": MLXArray([UInt8]([0x38, 0x40, 0x44, 0x48]), [2, 2]),
                "model.layers.0.mlp.down_proj.weight": MLXArray([UInt8]([10, 14, 20, 28]), [2, 2]),
                "model.layers.0.mlp.down_proj.weight_zero_point": MLXArray([Float(10), 20], [2, 1]),
                "lm_head.weight": MLXArray([Float]([1, 2, 3, 4]), [2, 2]).asType(.float16),
            ],
            url: src.appending(component: "model-00001-of-00002.safetensors")
        )
        try save(
            arrays: [
                "model.layers.0.self_attn.q_proj.weight_scale": MLXArray(Float(2.0)),
                "model.layers.0.mlp.down_proj.weight_scale": MLXArray([Float(0.5), 0.25], [2, 1]),
            ],
            url: src.appending(component: "model-00002-of-00002.safetensors")
        )

        let summary = try HFExternalQuantImporter.exportAMDQuarkCanonicalDense(from: src, to: dst, dtype: .bfloat16)
        #expect(summary.outputTensors == 3 && summary.shards == 1)

        let exported = try loadArrays(url: dst.appending(component: "model.safetensors"))
        #expect(exported.count == 3)
        let qProj = try #require(exported["model.layers.0.self_attn.q_proj.weight"])
        #expect(qProj.dtype == .bfloat16 && qProj.asType(.float32).asArray(Float.self) == [2.0, 4.0, 6.0, 8.0])
        let downProj = try #require(exported["model.layers.0.mlp.down_proj.weight"])
        #expect(downProj.asType(.float32).asArray(Float.self) == [0.0, 2.0, 0.0, 2.0])
        #expect(exported["lm_head.weight"]?.asType(.float32).asArray(Float.self) == [1.0, 2.0, 3.0, 4.0])

        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: dst.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil && (outCfg["model_type"] as? String) == "qwen3")
    }

    @Test("Canonical Quark directory export rejects quantized weights missing their scale tensor")
    func canonicalDirectoryExportRejectsMissingScale() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-quark-miss-\(UUID().uuidString)")
        let src = root.appending(component: "src")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        let cfgObj: [String: Any] = [
            "model_type": "qwen3",
            "quantization_config": [
                "quant_method": "quark",
                "global_quant_config": [
                    "weight": ["dtype": "fp8_e4m3", "qscheme": "per_tensor"],
                ],
            ],
        ]
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: src.appending(component: "config.json"))
        try save(
            arrays: ["model.layers.0.self_attn.q_proj.weight": MLXArray([UInt8]([0x38, 0x40]), [1, 2])],
            url: src.appending(component: "model.safetensors")
        )
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportAMDQuarkCanonicalDense(from: src, to: root.appending(component: "out"))
        }
    }
}

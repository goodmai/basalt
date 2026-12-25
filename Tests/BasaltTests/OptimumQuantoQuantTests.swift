import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("Optimum-Quanto detector, value core, and canonical importer (#1755)")
struct OptimumQuantoQuantTests {
    @Test("Config parser accepts int4, int8, float8 variants, axis, group_size, and modules_to_not_convert")
    func configParserAcceptsValidQuantoConfigs() throws {
        let cases: [(String, OptimumQuantoWeightType, String)] = [
            ("int4", .qint4, "hf:quanto:int4"),
            ("qint4", .qint4, "hf:quanto:int4"),
            ("int8", .qint8, "hf:quanto:int8"),
            ("qint8", .qint8, "hf:quanto:int8"),
            ("float8", .qfloat8E4M3FN, "hf:quanto:float8"),
            ("float8_e4m3fn", .qfloat8E4M3FN, "hf:quanto:float8"),
            ("qfloat8_e5m2", .qfloat8E5M2, "hf:quanto:float8_e5m2"),
        ]
        for (raw, expected, label) in cases {
            let obj: [String: Any] = [
                "quantization_config": [
                    "quant_method": "quanto",
                    "weights": raw,
                    "activations": "none",
                    "modules_to_not_convert": ["lm_head", "model.norm*"],
                ],
            ]
            let data = try JSONSerialization.data(withJSONObject: obj)
            let maybeParsed = try OptimumQuantoFormatParser.parse(configData: data)
            let parsed = try #require(maybeParsed)
            #expect(parsed.weights == expected)
            #expect(parsed.detectedFormatLabel == label)
            #expect(parsed.axis == 0)
            #expect(parsed.groupSize == nil)
            #expect(parsed.isIgnored("lm_head"))
            #expect(parsed.isIgnored("model.norm.weight"))
            #expect(!parsed.isIgnored("model.layers.0.self_attn.q_proj"))
        }

        let groupedData = try JSONSerialization.data(withJSONObject: [
            "text_config": [
                "quantization_config": [
                    "quant_method": "quanto",
                    "weights": "int4",
                    "axis": 1,
                    "group_size": 64,
                ],
            ],
        ])
        let maybeGrouped = try OptimumQuantoFormatParser.parse(configData: groupedData)
        let grouped = try #require(maybeGrouped)
        #expect(grouped.axis == 1)
        #expect(grouped.groupSize == 64)
        #expect(grouped.detectedFormatLabel == "hf:quanto:int4:g64")
        #expect(abs(grouped.effectiveBPW - 4.5) < 1e-6)
    }

    @Test("Config parser returns nil for non-quanto and rejects invalid quanto configs")
    func configParserRejectsMalformedConfigs() throws {
        let nonQuanto = try JSONSerialization.data(withJSONObject: [
            "quantization_config": ["quant_method": "awq", "bits": 4],
        ])
        #expect(try OptimumQuantoFormatParser.parse(configData: nonQuanto) == nil)

        let badWeights = try JSONSerialization.data(withJSONObject: [
            "quantization_config": ["quant_method": "quanto", "weights": "int3"],
        ])
        #expect(throws: BasaltError.self) {
            _ = try OptimumQuantoFormatParser.parse(configData: badWeights)
        }

        let badAxis = try JSONSerialization.data(withJSONObject: [
            "quantization_config": ["quant_method": "quanto", "weights": "int8", "axis": -1],
        ])
        #expect(throws: BasaltError.self) {
            _ = try OptimumQuantoFormatParser.parse(configData: badAxis)
        }

        let badGroup = try JSONSerialization.data(withJSONObject: [
            "quantization_config": ["quant_method": "quanto", "weights": "int4", "group_size": 0],
        ])
        #expect(throws: BasaltError.self) {
            _ = try OptimumQuantoFormatParser.parse(configData: badGroup)
        }
    }

    @Test("qint4 nibble unpack handles even/odd indices, odd expectedCount, and packAxis")
    func qint4UnpackExactnessAndBounds() throws {
        let packed: [UInt8] = [0x3A, 0xF0, 0x52]
        let unpacked = try OptimumQuantoFormatCore.unpackQInt4(packed: packed)
        #expect(unpacked == [10, 3, 0, 15, 2, 5])

        let trimmed = try OptimumQuantoFormatCore.unpackQInt4(packed: packed, expectedCount: 5)
        #expect(trimmed == [10, 3, 0, 15, 2])

        let axisPacked: [UInt8] = [0x21, 0x43]
        let axisUnpacked = try OptimumQuantoFormatCore.unpackQInt4(
            packed: axisPacked,
            logicalShape: [2, 2],
            packAxis: 0
        )
        #expect(axisUnpacked == [1, 3, 2, 4])

        #expect(throws: BasaltError.self) {
            _ = try OptimumQuantoFormatCore.unpackQInt4(packed: packed, expectedCount: 4)
        }
        #expect(throws: BasaltError.self) {
            _ = try OptimumQuantoFormatCore.elementCount(of: [Int.max, 2])
        }
    }

    @Test("qint4 and qint8 value-core dequant match exact formulas across scale/shift broadcasts")
    func qint4AndQInt8DequantExactness() throws {
        let q4Packed: [UInt8] = [0xA2, 0x8F, 0x10, 0x97]
        let q4Cfg = OptimumQuantoConfig(weights: .qint4, axis: 0, groupSize: 2)
        let q4Scale = OptimumQuantoFloatParam(values: [0.5, 2.0, 1.0, 0.25], shape: [2, 2])
        let q4Shift = OptimumQuantoFloatParam(values: [1.0, 8.0], shape: [2])
        let q4Out = try OptimumQuantoFormatCore.dequantizeQInt4(
            packed: q4Packed,
            shape: [2, 4],
            scale: q4Scale,
            shift: q4Shift,
            config: q4Cfg
        )
        let q4Expected: [Float] = [
            0.5, 4.5, 28.0, 14.0,
            -8.0, -7.0, -0.25, 0.25,
        ]
        #expect(q4Out == q4Expected)

        let q4Sym = try OptimumQuantoFormatCore.dequantizeQInt4(
            packed: [0x90],
            shape: [1, 2],
            scale: OptimumQuantoFloatParam(values: [0.5], shape: [1])
        )
        #expect(q4Sym == [-4.0, 0.5])

        let q8Signed: [Int8] = [-10, 0, 12, -2]
        let q8Sym = try OptimumQuantoFormatCore.dequantizeQInt8(
            signedData: q8Signed,
            shape: [2, 2],
            scale: OptimumQuantoFloatParam(values: [0.25, 0.5], shape: [1, 2]),
            config: OptimumQuantoConfig(weights: .qint8, axis: 1)
        )
        #expect(q8Sym == [-2.5, 0.0, 3.0, -1.0])

        let q8Asym = try OptimumQuantoFormatCore.dequantizeQInt8(
            unsignedData: [100, 130, 10, 20],
            shape: [2, 2],
            scale: OptimumQuantoFloatParam(values: [0.5, 2.0], shape: [2, 1]),
            shift: OptimumQuantoFloatParam(values: [100.0, 15.0], shape: [2, 1]),
            config: OptimumQuantoConfig(weights: .qint8, axis: 0)
        )
        #expect(q8Asym == [0.0, 15.0, -10.0, 10.0])
    }
}

extension OptimumQuantoQuantTests {
    @Test("qfloat8 E4M3FN and E5M2 decoders match IEEE/OCP bit patterns and reject overflow")
    func qfloat8DecodeExactnessAndOverflow() throws {
        #expect(OptimumQuantoFormatCore.decodeE4M3FN(0x00) == 0.0)
        #expect(OptimumQuantoFormatCore.decodeE4M3FN(0x01) == Float(1.0 / 512.0))
        #expect(OptimumQuantoFormatCore.decodeE4M3FN(0x38) == 1.0)
        #expect(OptimumQuantoFormatCore.decodeE4M3FN(0xBE) == -1.75)
        #expect(OptimumQuantoFormatCore.decodeE4M3FN(0x7E) == 448.0)
        #expect(OptimumQuantoFormatCore.decodeE4M3FN(0x7F).isNaN)
        #expect(OptimumQuantoFormatCore.decodeE4M3FN(0xFF).isNaN)

        #expect(OptimumQuantoFormatCore.decodeE5M2(0x00) == 0.0)
        #expect(OptimumQuantoFormatCore.decodeE5M2(0x3C) == 1.0)
        #expect(OptimumQuantoFormatCore.decodeE5M2(0x40) == 2.0)
        #expect(OptimumQuantoFormatCore.decodeE5M2(0xBC) == -1.0)
        #expect(OptimumQuantoFormatCore.decodeE5M2(0x7C) == Float.infinity)
        #expect(OptimumQuantoFormatCore.decodeE5M2(0xFC) == -Float.infinity)
        #expect(OptimumQuantoFormatCore.decodeE5M2(0x7D).isNaN)

        let e5m2Cfg = OptimumQuantoConfig(weights: .qfloat8E5M2)
        let e5m2Out = try OptimumQuantoFormatCore.dequantizeQFloat8(
            bytes: [0x3C, 0x40],
            shape: [1, 2],
            scale: OptimumQuantoFloatParam(values: [0.5], shape: []),
            shift: OptimumQuantoFloatParam(values: [0.5], shape: []),
            config: e5m2Cfg
        )
        #expect(e5m2Out == [0.25, 0.75])

        #expect(throws: BasaltError.self) {
            _ = try OptimumQuantoFormatCore.dequantizeQFloat8(
                bytes: [0x7E],
                shape: [1],
                scale: OptimumQuantoFloatParam(values: [Float.greatestFiniteMagnitude], shape: [1]),
                config: OptimumQuantoConfig(weights: .qfloat8E4M3FN)
            )
        }
    }

    @Test("Malformed broadcast shapes, non-finite scales, and wrong dtypes are rejected")
    func malformedShapesAndDtypesRejected() throws {
        #expect(throws: BasaltError.self) {
            _ = try OptimumQuantoFormatCore.resolveBroadcastPlan(weightShape: [8, 16], paramShape: [8, 3])
        }
        #expect(throws: BasaltError.self) {
            _ = try OptimumQuantoFormatCore.resolveBroadcastPlan(weightShape: [8, 16], paramShape: [7, 1])
        }
        #expect(throws: BasaltError.self) {
            _ = try OptimumQuantoFormatCore.dequantizeQInt8(
                signedData: [1, 2, 3, 4],
                shape: [2, 2],
                scale: OptimumQuantoFloatParam(values: [Float.nan], shape: [1])
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeQuantoTensor(
                data: MLXArray([Float(1), Float(2)]),
                scale: MLXArray([Float(1)]),
                config: OptimumQuantoConfig(weights: .qint8)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeQuantoTensor(
                data: MLXArray([UInt8(1), UInt8(2)]),
                scale: MLXArray([Float(1)]),
                config: OptimumQuantoConfig(weights: .qint8)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeQuantoTensor(
                data: MLXArray([Int8(1), Int8(2)]),
                scale: MLXArray([Float(1)]),
                config: OptimumQuantoConfig(weights: .qfloat8E4M3FN)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeQuantoTensor(
                data: MLXArray([Int8(1), Int8(2)]),
                scale: MLXArray([Float(1)]),
                config: OptimumQuantoConfig(weights: .qint4)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.dequantizeQuantoTensor(
                data: MLXArray([UInt8(0x7E)]),
                scale: MLXArray([Float.greatestFiniteMagnitude]),
                config: OptimumQuantoConfig(weights: .qfloat8E4M3FN)
            )
        }
    }

    @Test("Canonical directory export round-trips qint4 nested, qint8 cross-shard, qfloat8 E5M2, and weight.weight fallback")
    func canonicalDirectoryExportRoundTrip() throws {
        try verifyQInt4DirectoryExport()
        try verifyQInt8CrossShardExport()
        try verifyQFloat8E5M2Export()
    }
}

extension OptimumQuantoQuantTests {
    private func verifyQInt4DirectoryExport() throws {
        let root = makeScratchDir("qint4")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        let out = root.appending(component: "out")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try writeConfig(["quant_method": "quanto", "weights": "int4", "axis": 0, "group_size": 4, "modules_to_not_convert": ["lm_head"]], to: src)

        let rawBytes = MLXRandom.randInt(0 ..< 256, [4, 4], key: MLXRandom.key(175501)).asType(.uint8)
        let scales = (MLX.abs(MLXRandom.normal([4, 2], dtype: .float32, key: MLXRandom.key(175502))) + Float(0.05)).asType(.float32)
        let shifts = MLXRandom.normal([4, 2], dtype: .float32, key: MLXRandom.key(175503)).asType(.float32)
        let fallback = MLXRandom.normal([4, 8], dtype: .float32, key: MLXRandom.key(175504))
        let lmHead = MLXRandom.normal([4, 8], dtype: .float32, key: MLXRandom.key(175505))
        eval(rawBytes, scales, shifts, fallback, lmHead)

        let stem = "model.layers.0.self_attn.q_proj"
        try save(arrays: [
            "\(stem).weight._data._data": rawBytes,
            "\(stem).weight._scale": scales,
            "\(stem).weight._shift": shifts,
            "model.layers.0.self_attn.k_proj.weight.weight": fallback,
            "lm_head.weight": lmHead,
        ], url: src.appending(component: "model.safetensors"))

        let summary = try HFExternalQuantImporter.exportQuantoCanonicalDense(from: src, to: out, dtype: .float32)
        #expect(summary.outputTensors == 3)
        let exported = try loadArrays(url: out.appending(component: "model.safetensors"))
        let actual = try #require(exported["\(stem).weight"])
        #expect(actual.shape == [4, 8])
        #expect(exported["model.layers.0.self_attn.k_proj.weight"]?.shape == [4, 8])
        #expect(exported["lm_head.weight"]?.shape == [4, 8])
        #expect(exported["\(stem).weight._data._data"] == nil && exported["\(stem).weight._scale"] == nil)

        let expected = try OptimumQuantoFormatCore.dequantizeQInt4(
            packed: rawBytes.asArray(UInt8.self),
            shape: [4, 8],
            scale: OptimumQuantoFloatParam(values: scales.asArray(Float.self), shape: [4, 2]),
            shift: OptimumQuantoFloatParam(values: shifts.asArray(Float.self), shape: [4, 2]),
            config: OptimumQuantoConfig(weights: .qint4, axis: 0, groupSize: 4)
        )
        assertClose(actual.asArray(Float.self), expected, tol: 1e-5)
        let outCfg = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: out.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil)
    }

    private func verifyQInt8CrossShardExport() throws {
        let root = makeScratchDir("qint8")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        let out = root.appending(component: "out")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try writeConfig(["quant_method": "quanto", "weights": "int8", "axis": 0], to: src)

        let data = MLXRandom.randInt(-120 ..< 120, [3, 6], key: MLXRandom.key(175511)).asType(.int8)
        let scales = (MLX.abs(MLXRandom.normal([3, 1], dtype: .float32, key: MLXRandom.key(175512))) + Float(0.01)).asType(.float32)
        eval(data, scales)

        let stem = "model.layers.0.mlp.down_proj"
        try save(arrays: ["\(stem).weight._data": data], url: src.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: ["\(stem).weight._scale": scales], url: src.appending(component: "model-00002-of-00002.safetensors"))

        let summary = try HFExternalQuantImporter.exportQuantoCanonicalDense(from: src, to: out, dtype: .float32)
        #expect(summary.outputTensors == 1)
        let exported = try loadArrays(url: out.appending(component: "model.safetensors"))
        let actual = try #require(exported["\(stem).weight"])
        let expected = try OptimumQuantoFormatCore.dequantizeQInt8(
            signedData: data.asArray(Int8.self),
            shape: [3, 6],
            scale: OptimumQuantoFloatParam(values: scales.asArray(Float.self), shape: [3, 1])
        )
        assertClose(actual.asArray(Float.self), expected, tol: 1e-5)
    }

    private func verifyQFloat8E5M2Export() throws {
        let root = makeScratchDir("qfloat8")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        let out = root.appending(component: "out")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try writeConfig(["quant_method": "quanto", "weights": "float8_e5m2"], to: src)

        let bytes: [UInt8] = [0x3C, 0x40, 0xBC, 0x38, 0x00, 0x44]
        let data = MLXArray(bytes, [2, 3])
        let scales = MLXArray([Float(0.5), Float(2.0)], [2, 1])
        let stem = "model.layers.0.self_attn.v_proj"
        try save(arrays: [
            "\(stem).weight._data": data,
            "\(stem).weight._scale": scales,
        ], url: src.appending(component: "model.safetensors"))

        let summary = try HFExternalQuantImporter.exportQuantoCanonicalDense(from: src, to: out, dtype: .float32)
        #expect(summary.outputTensors == 1)
        let exported = try loadArrays(url: out.appending(component: "model.safetensors"))
        let actual = try #require(exported["\(stem).weight"])
        let expected = try OptimumQuantoFormatCore.dequantizeQFloat8(
            bytes: bytes,
            shape: [2, 3],
            scale: OptimumQuantoFloatParam(values: [0.5, 2.0], shape: [2, 1]),
            config: OptimumQuantoConfig(weights: .qfloat8E5M2)
        )
        assertClose(actual.asArray(Float.self), expected, tol: 1e-5)

        let badSrc = root.appending(component: "bad")
        try FileManager.default.createDirectory(at: badSrc, withIntermediateDirectories: true)
        try writeConfig(["quant_method": "quanto", "weights": "int8"], to: badSrc)
        try save(arrays: ["\(stem).weight._data": MLXArray([Int8(1), Int8(2)], [1, 2])], url: badSrc.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportQuantoCanonicalDense(from: badSrc, to: root.appending(component: "bad-out"), dtype: .float32)
        }
    }

    private func makeScratchDir(_ tag: String) -> URL {
        FileManager.default.temporaryDirectory.appending(component: "basalt-1755-quanto-\(tag)-\(UUID().uuidString)")
    }

    private func writeConfig(_ quant: [String: Any], to directory: URL) throws {
        let obj: [String: Any] = ["model_type": "qwen2", "quantization_config": quant]
        try JSONSerialization.data(withJSONObject: obj).write(to: directory.appending(component: "config.json"))
    }

    private func assertClose(_ actual: [Float], _ expected: [Float], tol: Float) {
        #expect(actual.count == expected.count)
        for index in 0 ..< min(actual.count, expected.count) {
            #expect(abs(actual[index] - expected[index]) <= tol)
        }
    }
}

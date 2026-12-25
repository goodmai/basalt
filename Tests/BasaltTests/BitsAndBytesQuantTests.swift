import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("bitsandbytes NF4, FP4, double-quant nested absmax, LLM.int8 SCB & canonical export (#1746)")
struct BitsAndBytesQuantTests {
    static func packNibbles(_ codes: [UInt8]) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity((codes.count + 1) / 2)
        var index = 0
        while index < codes.count {
            let high = (codes[index] & 0x0F) << 4
            let low = index + 1 < codes.count ? (codes[index + 1] & 0x0F) : 0
            out.append(high | low)
            index += 2
        }
        return out
    }

    static func jsonBytes(_ object: [String: Any]) throws -> MLXArray {
        let data = try JSONSerialization.data(withJSONObject: object)
        return MLXArray(Array(data), [data.count])
    }

    @Test("BitsAndBytesParser detects NF4, FP4, double-quant, LLM.int8, nested text_config, and rejects conflicts")
    func configDetectionAndValidation() throws {
        let nf4JSON = #"{"quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true,"bnb_4bit_quant_type":"nf4","bnb_4bit_use_double_quant":true,"llm_int8_skip_modules":["lm_head"]}}"#
        let nf4 = try #require(try BitsAndBytesParser.parse(configData: Data(nf4JSON.utf8)))
        #expect(nf4.mode == .fourBit && nf4.quantType == .nf4 && nf4.useDoubleQuant)
        #expect(nf4.detectedFormatLabel == "hf:bnb:nf4:dq")
        #expect(nf4.isIgnored("lm_head") && nf4.isIgnored("model.lm_head") && !nf4.isIgnored("model.layers.0.mlp.up_proj"))
        #expect(abs(nf4.effectiveBPW - (4.0 + 8.0 / 64.0 + 32.0 / (64.0 * 256.0))) < 1e-9)

        let fp4JSON = #"{"text_config":{"quantization_config":{"quant_method":"bitsandbytes","bnb_4bit_quant_type":"fp4","bnb_4bit_use_double_quant":false,"blocksize":128}}}"#
        let fp4 = try #require(try BitsAndBytesParser.parse(configData: Data(fp4JSON.utf8)))
        #expect(fp4.quantType == .fp4 && !fp4.useDoubleQuant && fp4.blockSize == 128)
        #expect(fp4.detectedFormatLabel == "hf:bnb:fp4")

        let int8JSON = #"{"quantization_config":{"quant_method":"bitsandbytes","load_in_8bit":true,"llm_int8_threshold":5.5}}"#
        let int8 = try #require(try BitsAndBytesParser.parse(configData: Data(int8JSON.utf8)))
        #expect(int8.mode == .int8 && int8.llmInt8Threshold == 5.5 && int8.detectedFormatLabel == "hf:bnb:int8")

        let otherJSON = #"{"quantization_config":{"quant_method":"awq","bits":4}}"#
        #expect(try BitsAndBytesParser.parse(configData: Data(otherJSON.utf8)) == nil)

        let conflictJSON = #"{"quantization_config":{"quant_method":"bitsandbytes","load_in_4bit":true,"load_in_8bit":true}}"#
        #expect(throws: BasaltError.self) {
            _ = try BitsAndBytesParser.parse(configData: Data(conflictJSON.utf8))
        }

        let badTypeJSON = #"{"quantization_config":{"quant_method":"bitsandbytes","bnb_4bit_quant_type":"int3"}}"#
        #expect(throws: BasaltError.self) {
            _ = try BitsAndBytesParser.parse(configData: Data(badTypeJSON.utf8))
        }
    }

    @Test("NF4 and FP4 16-entry LUTs and high-low nibble unpacker match official bitsandbytes definitions")
    func lutExactnessAndNibbleUnpack() throws {
        #expect(BitsAndBytesQuantType.nf4LUT.count == 16)
        #expect(BitsAndBytesQuantType.nf4LUT == NF4Metal.codebook)

        let expectedFP4: [Float] = [
            0.0, 0.005208333333333333, 0.6666666666666666, 1.0,
            0.3333333333333333, 0.5, 0.16666666666666666, 0.25,
            -0.0, -0.005208333333333333, -0.6666666666666666, -1.0,
            -0.3333333333333333, -0.5, -0.16666666666666666, -0.25,
        ]
        #expect(BitsAndBytesQuantType.fp4LUT == expectedFP4)

        let codes: [UInt8] = Array(0 ..< 16)
        let unpackedEven = try BitsAndBytesDecoder.unpackNibbles(Self.packNibbles(codes), elementCount: 16)
        #expect(unpackedEven == codes)

        let oddCodes: [UInt8] = [15, 0, 7, 12, 3]
        let unpackedOdd = try BitsAndBytesDecoder.unpackNibbles(Self.packNibbles(oddCodes), elementCount: 5)
        #expect(unpackedOdd == oddCodes)

        let fp4Dense = try BitsAndBytesDecoder.dequantize4Bit(
            packed: Self.packNibbles(codes),
            absmax: [2.0],
            shape: [4, 4],
            blockSize: 16,
            quantType: .fp4
        )
        for index in 0 ..< 16 {
            #expect(abs(fp4Dense[index] - expectedFP4[index] * 2.0) <= 1e-7)
        }
    }

    @Test("Double-quant nested absmax and nested_offset round-trip across blocksizes 64 and 256")
    func doubleQuantNestedAbsmaxRoundTrip() throws {
        let map = (0 ..< 256).map { Float($0) / 127.5 - 1.0 }
        let offset: Float = 0.35
        let quantized: [UInt8] = (0 ..< 300).map { UInt8(($0 * 17 + 13) % 256) }
        let nestedAbsmax: [Float] = [0.25, 0.5]
        let payload = BitsAndBytesNestedAbsmax(
            quantized: quantized,
            nestedAbsmax: nestedAbsmax,
            nestedOffset: offset,
            nestedBlockSize: 256,
            nestedQuantMap: map
        )
        let decoded = try BitsAndBytesDecoder.decodeDoubleQuantAbsmax(payload)
        #expect(decoded.count == 300)
        for index in 0 ..< 300 {
            let expected = map[Int(quantized[index])] * nestedAbsmax[index / 256] + offset
            #expect(abs(decoded[index] - expected) <= 1e-6)
        }

        let defaultMap = BitsAndBytesDecoder.defaultDynamicInt8Map
        let firstEntry = try #require(defaultMap.first)
        let lastEntry = try #require(defaultMap.last)
        #expect(defaultMap.count == 256 && firstEntry < 0 && lastEntry == 1.0)
        let defaultDecoded = try BitsAndBytesDecoder.decodeDoubleQuantAbsmax(
            BitsAndBytesNestedAbsmax(quantized: [0, 127, 255], nestedAbsmax: [2.0], nestedOffset: 0.1, nestedBlockSize: 64)
        )
        #expect(abs(defaultDecoded[1] - 0.1) <= 1e-6 && abs(defaultDecoded[2] - 2.1) <= 1e-6)
    }

    @Test("LLM.int8 SCB row-scale dequantizer handles -128 edge case and matches reference")
    func int8SCBDequantization() throws {
        let key = MLXRandom.key(42)
        let randomFloats = MLXRandom.uniform(-127.0 ..< 127.0, [4, 8], key: key).asType(.int8)
        var raw = randomFloats.asArray(Int8.self)
        raw[0] = -128
        raw[9] = 127
        let scb: [Float] = [0.5, 1.25, 2.0, 0.125]
        let out = try HFExternalQuantImporter.dequantizeBitsAndBytesInt8(
            weight: MLXArray(raw, [4, 8]),
            scb: MLXArray(scb, [4]),
            dtype: .float32
        ).asArray(Float.self)
        for row in 0 ..< 4 {
            for col in 0 ..< 8 {
                let idx = row * 8 + col
                let expected = Float(raw[idx]) * (scb[row] / 127.0)
                #expect(abs(out[idx] - expected) <= 1e-6)
            }
        }
    }
}

extension BitsAndBytesQuantTests {
    @Test("Decoder rejects truncated, oversized, overflowing, malformed, and non-finite payloads")
    func malformedPayloadRejection() throws {
        #expect(throws: BasaltError.self) {
            _ = try BitsAndBytesDecoder.unpackNibbles([0x12], elementCount: 4)
        }
        #expect(throws: BasaltError.self) {
            _ = try BitsAndBytesDecoder.unpackNibbles([0x12, 0x34, 0x56], elementCount: 4)
        }
        #expect(throws: BasaltError.self) {
            _ = try BitsAndBytesDecoder.checkedElementCount(shape: [Int.max, 2])
        }
        #expect(throws: BasaltError.self) {
            _ = try BitsAndBytesDecoder.dequantize4Bit(
                packed: [0x12, 0x34], absmax: [Float.nan], shape: [2, 2], blockSize: 4, quantType: .nf4
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try BitsAndBytesDecoder.dequantize4Bit(
                packed: [0x12, 0x34], absmax: [1.0, 2.0], shape: [2, 2], blockSize: 4, quantType: .nf4
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try BitsAndBytesDecoder.dequantize4Bit(
                packed: [0x12, 0x34], absmax: [1.0], shape: [2, 2], blockSize: 4, quantType: .nf4, quantMap: [0.0, 1.0]
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try BitsAndBytesDecoder.dequantizeInt8SCB(
                weight: [1, 2, 3, 4], scb: [1.0, Float.infinity], outFeatures: 2, inFeatures: 2
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try BitsAndBytesQuantState.parse(bytes: [0x80, 0x04, 0x95, 0x01])
        }
        #expect(throws: BasaltError.self) {
            _ = try BitsAndBytesDecoder.decodeDoubleQuantAbsmax(
                BitsAndBytesNestedAbsmax(quantized: [1, 2], nestedAbsmax: [1.0], nestedOffset: 0.0, nestedBlockSize: 64, nestedQuantMap: [0.0])
            )
        }
        let maxAbs = try BitsAndBytesDecoder.decodeDoubleQuantAbsmax(
            BitsAndBytesNestedAbsmax(quantized: [0, 1], nestedAbsmax: [1.0], nestedOffset: 0.0, nestedBlockSize: Int.max)
        )
        #expect(maxAbs.count == 2)
        let max4Bit = try BitsAndBytesDecoder.dequantize4Bit(
            packed: [0x12], absmax: [1.0], shape: [1, 2], blockSize: Int.max, quantType: .nf4
        )
        #expect(max4Bit.count == 2)
    }

    @Test("Canonical export round-trips NF4 double-quant with JSON quant_state and preserves non-quantized tensors")
    func canonicalExportNF4DoubleQuant() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-1746-nf4-\(UUID().uuidString)")
        let src = root.appending(component: "src")
        let dst = root.appending(component: "dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let cfg: [String: Any] = [
            "model_type": "qwen3",
            "quantization_config": [
                "quant_method": "bitsandbytes",
                "load_in_4bit": true,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": true,
                "llm_int8_skip_modules": ["embed_tokens"],
            ],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: src.appending(component: "config.json"))

        let key = MLXRandom.key(1746)
        let codes = MLXRandom.randInt(low: 0, high: 16, [128], key: key).asArray(Int32.self).map(UInt8.init)
        let packed = Self.packNibbles(codes)
        let nestedMap = (0 ..< 256).map { Float($0) / 127.5 - 1.0 }
        let qAbsmax: [UInt8] = [140, 200]
        let nestedAbsmax: [Float] = [0.5]
        let nestedOffset: Float = 0.25
        let stateBytes = try Self.jsonBytes([
            "quant_type": "nf4",
            "shape": [2, 64],
            "blocksize": 64,
            "nested_blocksize": 256,
            "nested_offset": nestedOffset,
            "dtype": "float32",
        ])
        let normWeight: [Float] = [1.0, 2.0, 3.0, 4.0]
        try save(
            arrays: [
                "model.layers.0.mlp.up_proj.weight": MLXArray(packed, [64, 1]),
                "model.layers.0.mlp.up_proj.weight.absmax": MLXArray(qAbsmax, [2]),
                "model.layers.0.mlp.up_proj.weight.nested_absmax": MLXArray(nestedAbsmax, [1]),
                "model.layers.0.mlp.up_proj.weight.nested_quant_map": MLXArray(nestedMap, [256]),
                "model.layers.0.mlp.up_proj.weight.quant_state.bitsandbytes__nf4": stateBytes,
                "model.layers.0.input_layernorm.weight": MLXArray(normWeight, [4]).asType(.bfloat16),
            ],
            url: src.appending(component: "model.safetensors")
        )

        let summary = try HFExternalQuantImporter.exportBitsAndBytesCanonicalDense(from: src, to: dst, dtype: .float32)
        #expect(summary.outputTensors == 2 && summary.shards == 1)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let dense = try #require(out["model.layers.0.mlp.up_proj.weight"])
        #expect(dense.shape == [2, 64] && out["model.layers.0.input_layernorm.weight"]?.shape == [4])
        #expect(out["model.layers.0.mlp.up_proj.weight.absmax"] == nil)
        #expect(out["model.layers.0.mlp.up_proj.weight.nested_absmax"] == nil)
        #expect(out["model.layers.0.mlp.up_proj.weight.quant_state.bitsandbytes__nf4"] == nil)

        let actual = dense.asArray(Float.self)
        for index in 0 ..< 128 {
            let absmax = nestedMap[Int(qAbsmax[index / 64])] * nestedAbsmax[0] + nestedOffset
            let expected = BitsAndBytesQuantType.nf4LUT[Int(codes[index])] * absmax
            #expect(abs(actual[index] - expected) <= 1e-6)
        }
        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: dst.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil)
    }

    @Test("Canonical export handles cross-shard LLM.int8 SCB and rejects duplicate output keys")
    func canonicalExportCrossShardInt8AndDuplicateKey() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-1746-i8-\(UUID().uuidString)")
        let src = root.appending(component: "src")
        let dst = root.appending(component: "dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let cfg: [String: Any] = [
            "model_type": "llama",
            "quantization_config": ["quant_method": "bitsandbytes", "load_in_8bit": true],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: src.appending(component: "config.json"))
        let int8Data: [Int8] = [-128, 0, 64, 127, -64, 32, -1, 1]
        let scb: [Float] = [1.0, 2.0]
        try save(
            arrays: ["model.layers.0.self_attn.v_proj.weight": MLXArray(int8Data, [2, 4])],
            url: src.appending(component: "model-00001-of-00002.safetensors")
        )
        try save(
            arrays: ["model.layers.0.self_attn.v_proj.SCB": MLXArray(scb, [2])],
            url: src.appending(component: "model-00002-of-00002.safetensors")
        )
        let summary = try HFExternalQuantImporter.exportBitsAndBytesCanonicalDense(from: src, to: dst, dtype: .float32)
        #expect(summary.outputTensors == 1)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let dense = try #require(out["model.layers.0.self_attn.v_proj.weight"]).asArray(Float.self)
        #expect(abs(dense[0] - (-128.0 / 127.0)) <= 1e-6 && abs(dense[4] - (-128.0 / 127.0)) <= 1e-6)
        #expect(out["model.layers.0.self_attn.v_proj.SCB"] == nil)

        try save(
            arrays: ["model.layers.0.self_attn.v_proj.weight": MLXArray(int8Data, [2, 4])],
            url: src.appending(component: "model-00002-of-00002.safetensors")
        )
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportBitsAndBytesCanonicalDense(from: src, to: root.appending(component: "dup"), dtype: .float32)
        }
    }
}

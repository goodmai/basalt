import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum GGUFGlimmerTestHelpers {
    static let targetTypes: [GGMLType] = [.q8_0, .q4K, .q6K, .q4_0, .iq4XS]

    static func makeIQ4XSEdgeBlock(subscales: [Int], nibbleBase: Int, scale: Float16 = 0.015625) -> [UInt8] {
        precondition(subscales.count == 8)
        var block = [UInt8](repeating: 0, count: 136)
        block[0] = UInt8(scale.bitPattern & 0xff)
        block[1] = UInt8(scale.bitPattern >> 8)
        var high: UInt16 = 0
        for ib in 0 ..< 8 {
            let ls = UInt16(subscales[ib] + 32)
            precondition(ls < 64)
            let lo4 = UInt8(ls & 0xf)
            let hi2 = (ls >> 4) & 3
            if ib % 2 == 0 {
                block[4 + ib / 2] |= lo4
            } else {
                block[4 + ib / 2] |= lo4 << 4
            }
            high |= hi2 << UInt16(2 * ib)
            for j in 0 ..< 16 {
                let loNib = UInt8((nibbleBase + ib + j) & 15)
                let hiNib = UInt8((nibbleBase + ib + 15 - j) & 15)
                block[8 + ib * 16 + j] = loNib | (hiNib << 4)
            }
        }
        block[2] = UInt8(high & 0xff)
        block[3] = UInt8(high >> 8)
        return block
    }

    static func scalarMatmul(x: MLXArray, bytes: [UInt8], type: GGMLType, outputs: Int, columns: Int) -> MLXArray {
        let weights = GGUFKernelTests.dense(bytes, type, rows: outputs, columns: columns)
        return MLX.matmul(x.asType(.float32), weights.T)
    }

    static func checkParity(
        actual: MLXArray,
        reference: MLXArray,
        label: String,
        relLimit: Float,
        absLimit: Float
    ) {
        let act = actual.asType(.float32)
        let ref = reference.asType(.float32)
        eval(act, ref)
        #expect(isFinite(act).all().item(Bool.self), "\(label) produced non-finite output")
        let diff = abs(act - ref)
        let maxAbs = diff.max().item(Float.self)
        let maxRef = abs(ref).max().item(Float.self)
        let rel = maxRef > 1e-6 ? maxAbs / maxRef : maxAbs
        #expect(maxAbs <= absLimit || rel <= relLimit, "\(label) maxAbs=\(maxAbs) rel=\(rel)")
    }

    static func writeGGUF(tensors: [GGUFImportTests.Tensor], architecture: String, to url: URL) throws {
        var data = Data()
        func put<T: FixedWidthInteger>(_ value: T) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        func putStr(_ text: String) { put(UInt64(text.utf8.count)); data.append(contentsOf: Array(text.utf8)) }
        put(GGUFFile.magic)
        put(UInt32(3))
        put(UInt64(tensors.count))
        put(UInt64(2))
        putStr("general.alignment")
        put(UInt32(4))
        put(UInt32(32))
        putStr("general.architecture")
        put(UInt32(8))
        putStr(architecture)
        var offset = 0
        for tensor in tensors {
            putStr(tensor.name)
            put(UInt32(tensor.dims.count))
            for dim in tensor.dims { put(UInt64(dim)) }
            put(tensor.type.rawValue)
            put(UInt64(offset))
            offset += (tensor.bytes.count + 31) / 32 * 32
        }
        data.append(contentsOf: [UInt8](repeating: 0, count: (32 - data.count % 32) % 32))
        for tensor in tensors {
            data.append(contentsOf: tensor.bytes)
            data.append(contentsOf: [UInt8](repeating: 0, count: (32 - tensor.bytes.count % 32) % 32))
        }
        try data.write(to: url)
    }

    static func loadSafetensors(in directory: URL) throws -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for url in try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) where url.pathExtension == "safetensors" {
            weights.merge(try loadArrays(url: url)) { $1 }
        }
        return weights
    }
}

@Suite("GGUF Glimmer fast Metal kernels: Q8_0 decode, T=2..16 verify, IQ4_XS exact LUT, and Apple9 prefill parity (#1780, #228)", .serialized)
struct GGUFGlimmerFastKernelsTests {
    @Test("Exhaustive IQ4_XS all 16 nibbles and all 64 signed 6-bit subscales (-32..+31) match scalar GGUFDequant oracle across decode, verify, and prefill")
    func iq4XSExhaustiveNibblesAndSignedSubscales() throws {
        var allBytes: [UInt8] = []
        for group in 0 ..< 8 {
            let scales = (0 ..< 8).map { (group * 8 + $0) - 32 }
            allBytes.append(contentsOf: GGUFGlimmerTestHelpers.makeIQ4XSEdgeBlock(subscales: scales, nibbleBase: group * 2))
        }
        let extremeBlock = GGUFGlimmerTestHelpers.makeIQ4XSEdgeBlock(
            subscales: [-32, -31, -16, -1, 0, 1, 16, 31],
            nibbleBase: 0,
            scale: 0.03125
        )
        allBytes.append(contentsOf: extremeBlock)
        let outputs = 9
        let columns = 256
        let packed = MLXArray(allBytes, [outputs, 136])
        let layer = GGUFLinear(type: .iq4XS, outputs: outputs, inputs: columns)
        try layer.update(parameters: .unflattened(["weight": packed]), verify: .all)

        let decodedRow8 = GGUFDequant.floats(extremeBlock.span.bytes, type: .iq4XS, count: 256)
        #expect(abs(decodedRow8[0] - (0.03125 * -32.0 * -127.0)) < 1e-4)
        #expect(abs(decodedRow8[4 * 32]) == 0)
        #expect(abs(decodedRow8[7 * 32] - (0.03125 * 31.0 * Float(ggmlValuesIQ4NL[7]))) < 1e-4)

        for rows in [1, 2, 8, 9, 16, 33] {
            let x = MLXRandom.normal([rows, columns], key: MLXRandom.key(UInt64(rows) &+ 101))
            let reference = GGUFGlimmerTestHelpers.scalarMatmul(x: x, bytes: allBytes, type: .iq4XS, outputs: outputs, columns: columns)
            let (actual, telemetry) = GGUFGlimmerFastKernels.withTelemetryScope { layer(x) }
            #expect(actual.shape == [rows, outputs])
            GGUFGlimmerTestHelpers.checkParity(actual: actual, reference: reference, label: "iq4XS M=\(rows)", relLimit: 1e-5, absLimit: 1e-3)
            if Device.defaultDevice() == .gpu {
                if rows <= 16 {
                    #expect(telemetry.iq4XSHits == 1)
                } else if GGUFGlimmerFastKernels.isApple9OrNewer() {
                    #expect(telemetry.apple9PrefillHits == 1)
                }
            }
        }
    }

    @Test("All 5 Glimmer GGUF formats match scalar GGUFDequant across M=1,2,8,9,16 verify and M=33,64 prefill with TaskLocal hit counters", arguments: GGUFGlimmerTestHelpers.targetTypes, [DType.float32, .bfloat16, .float16])
    func verifyAndPrefillParityAcrossFormatsAndDTypes(type: GGMLType, dtype: DType) throws {
        let outputs = 33
        let columns = 512
        let blocksPerRow = columns / type.block.elements
        let bytes = GGUFKernelTests.blocks(type, count: outputs * blocksPerRow, seed: UInt64(type.rawValue) &* 19 &+ 7, scale: 0.004)
        let packed = GGUFKernelTests.packed(bytes, rows: outputs)
        let layer = GGUFLinear(type: type, outputs: outputs, inputs: columns)
        try layer.update(parameters: .unflattened(["weight": packed]), verify: .all)

        for rows in [1, 2, 8, 9, 16, 33, 64] {
            let x = MLXRandom.normal([1, rows, columns], key: MLXRandom.key(UInt64(rows) &* 31 &+ UInt64(type.rawValue))).asType(dtype)
            let reference = GGUFGlimmerTestHelpers.scalarMatmul(
                x: x.reshaped(rows, columns), bytes: bytes, type: type, outputs: outputs, columns: columns
            ).reshaped(1, rows, outputs)
            let registry = NativeKernelStatusRegistry()
            let (actual, telemetry) = GGUFGlimmerFastKernels.withTelemetryScope(registry: registry) { layer(x) }
            #expect(actual.shape == [1, rows, outputs] && actual.dtype == dtype)
            let relLimit: Float = dtype == .float32 ? 1e-5 : (rows > 16 ? 2e-2 : 1e-2)
            let absLimit: Float = dtype == .float32 ? 1e-3 : 5e-2
            GGUFGlimmerTestHelpers.checkParity(actual: actual, reference: reference, label: "\(type.name) \(dtype) M=\(rows)", relLimit: relLimit, absLimit: absLimit)
            if Device.defaultDevice() == .gpu {
                Self.expectTelemetryHit(telemetry, type: type, rows: rows)
                if rows <= 16 || GGUFGlimmerFastKernels.isApple9OrNewer() {
                    let paired = rows == 1 && type == .q4K && GGUFGlimmerFastKernels.supportsPairedDecode
                    let verifying = rows == 2 && type == .q4K && GGUFGlimmerFastKernels.supportsPairedDecode
                    let name = if paired { "gguf_glimmer_q4k_paired_decode" }
                    else if verifying { "gguf_glimmer_q4k_paired_verify" }
                    else { "gguf_glimmer_\(type.rawValue)" }
                    let kernels = registry.snapshot().kernels
                    try #require(kernels.count == 1)
                    let entry = try #require(kernels.first { $0.name == name })
                    #expect(telemetry.q4KPairedDecodeHits == (paired ? 1 : 0))
                    #expect(telemetry.q4KPairedVerifyHits == (verifying ? 1 : 0))
                    #expect(entry.category == "gguf" && entry.uses64BitOffsets)
                    #expect(entry.hitCount == 1)
                }
            }
        }
    }

    private static func expectTelemetryHit(_ telemetry: GGUFGlimmerTelemetry, type: GGMLType, rows: Int) {
        if rows <= 16 {
            switch type {
            case .q8_0:
                #expect(telemetry.q8_0DecodeHits == (rows == 1 ? 1 : 0))
                #expect(telemetry.q8_0VerifyHits == (rows == 1 ? 0 : 1))
            case .q4K: #expect(telemetry.q4KVerifyHits == 1)
            case .q6K: #expect(telemetry.q6KVerifyHits == 1)
            case .q4_0: #expect(telemetry.q4_0VerifyHits == 1)
            case .iq4XS: #expect(telemetry.iq4XSHits == 1)
            default: break
            }
        } else if GGUFGlimmerFastKernels.isApple9OrNewer() {
            #expect(telemetry.apple9PrefillHits == 1)
        }
    }

    @Test("Adversarial odd shapes (N=1,3,7,17,33,65,129), non-contiguous inputs, zero rows, and extreme magnitudes stay finite and accurate")
    func adversarialOddShapesAndEdgeCases() throws {
        for outputs in [1, 3, 7, 17, 65, 129] {
            let columns = 96
            let bytes = GGUFKernelTests.blocks(.q8_0, count: outputs * (columns / 32), seed: UInt64(outputs) &+ 55, scale: 0.005)
            let packed = GGUFKernelTests.packed(bytes, rows: outputs)
            let xT = MLXRandom.normal([columns, 17], key: MLXRandom.key(UInt64(outputs))).transposed(1, 0)
            let x1 = xT[0 ..< 1]
            let x16 = xT[0 ..< 16]
            for x in [x1, x16, xT] {
                let actual = GGUFGlimmerFastKernels.linear(x, packed: packed, type: .q8_0)
                let ref = GGUFGlimmerTestHelpers.scalarMatmul(x: x, bytes: bytes, type: .q8_0, outputs: outputs, columns: columns)
                GGUFGlimmerTestHelpers.checkParity(actual: actual, reference: ref, label: "odd N=\(outputs) M=\(x.dim(0))", relLimit: 1e-5, absLimit: 1e-3)
            }
        }
        let zeroBytes = [UInt8](repeating: 0, count: 7 * 144)
        let zeroPacked = MLXArray(zeroBytes, [7, 144])
        let extremeX = (MLXRandom.normal([18, 256], key: MLXRandom.key(909)) * Float(3000)).asType(.bfloat16)
        let zeroOut = GGUFGlimmerFastKernels.linear(extremeX, packed: zeroPacked, type: .q4K)
        #expect(isFinite(zeroOut.asType(.float32)).all().item(Bool.self))
        #expect(abs(zeroOut.asType(.float32)).max().item(Float.self) == 0)
        let emptyOut = GGUFGlimmerFastKernels.linear(MLXArray.zeros([0, 256], dtype: .bfloat16), packed: zeroPacked, type: .q4K)
        #expect(emptyOut.shape == [0, 7])
    }

    @Test("CPU fallback, non-Apple9 prefill fallback, TaskLocal scope isolation, and IQ3 delegation behave deterministically")
    func fallbacksIsolationAndIQ3Delegation() async throws {
        let bytes = GGUFKernelTests.blocks(.q8_0, count: 16 * 8, seed: 303, scale: 0.005)
        let packed = GGUFKernelTests.packed(bytes, rows: 16)
        let layer = GGUFLinear(type: .q8_0, outputs: 16, inputs: 256)
        try layer.update(parameters: .unflattened(["weight": packed]), verify: .all)
        let x33 = MLXRandom.normal([33, 256], key: MLXRandom.key(304)).asType(.bfloat16)
        let ref = GGUFGlimmerTestHelpers.scalarMatmul(x: x33, bytes: bytes, type: .q8_0, outputs: 16, columns: 256)

        let (cpuOut, cpuTel) = GGUFGlimmerFastKernels.withTelemetryScope {
            Device.withDefaultDevice(.cpu) { layer(x33) }
        }
        #expect(cpuTel.fallbackHits >= 1 && cpuTel.apple9PrefillHits == 0)
        GGUFGlimmerTestHelpers.checkParity(actual: cpuOut, reference: ref, label: "cpu fallback", relLimit: 1e-2, absLimit: 5e-2)

        let (noApple9Out, noApple9Tel) = GGUFGlimmerFastKernels.withTelemetryScope {
            GGUFGlimmerFastKernels.$forceApple9Override.withValue(false) { layer(x33) }
        }
        #expect(noApple9Tel.apple9PrefillHits == 0 && noApple9Tel.fallbackHits >= 1)
        GGUFGlimmerTestHelpers.checkParity(actual: noApple9Out, reference: ref, label: "non-apple9 fallback", relLimit: 1e-2, absLimit: 5e-2)

        let iq3Bytes = GGUFKernelTests.blocks(.iq3S, count: 8, seed: 404, scale: 0.01)
        let iq3Layer = GGUFLinear(type: .iq3S, outputs: 8, inputs: 256)
        try iq3Layer.update(parameters: .unflattened(["weight": GGUFKernelTests.packed(iq3Bytes, rows: 8)]), verify: .all)
        let x1 = MLXRandom.normal([1, 256], key: MLXRandom.key(405))
        let (iq3Out, iq3Tel) = GGUFGlimmerFastKernels.withTelemetryScope { iq3Layer(x1) }
        #expect(iq3Tel == GGUFGlimmerTelemetry())
        let iq3Ref = GGUFGlimmerTestHelpers.scalarMatmul(x: x1, bytes: iq3Bytes, type: .iq3S, outputs: 8, columns: 256)
        GGUFGlimmerTestHelpers.checkParity(actual: iq3Out, reference: iq3Ref, label: "iq3S passthrough", relLimit: 1e-4, absLimit: 1e-3)

        let (_, isolatedA) = await GGUFGlimmerFastKernels.withTelemetryScope {
            await Task.yield()
            _ = layer(x1)
        }
        let (_, isolatedB) = await GGUFGlimmerFastKernels.withTelemetryScope {
            await Task.yield()
            return 42
        }
        #expect(isolatedB == GGUFGlimmerTelemetry())
        if Device.defaultDevice() == .gpu {
            #expect(isolatedA.q8_0DecodeHits == 1)
        }
    }
}

extension GGUFGlimmerFastKernelsTests {
    @Test("Apple9 prefill preserves GGUF weights and BF16 inputs outside the half range",
          arguments: GGUFGlimmerTestHelpers.targetTypes, [DType.float32, .bfloat16, .float16])
    func apple9PreservesFullRange(type: GGMLType, dtype: DType) throws {
        guard Device.defaultDevice() == .gpu, GGUFGlimmerFastKernels.isApple9OrNewer() else { return }
        let rows = 33
        let outputs = 35
        let columns = type.block.elements
        for wideInput in [false, true] where !wideInput || dtype != .float16 {
            let bytes = GGUFKernelTests.blocks(
                type, count: outputs, seed: 1790, scale: wideInput ? 1.0 / 4_096 : 16_384
            )
            let packed = GGUFKernelTests.packed(bytes, rows: outputs)
            let weights = GGUFKernelTests.dense(bytes, type, rows: outputs, columns: columns)
            if !wideInput {
                try #require(abs(weights).max().item(Float.self) > 65_504)
            }
            var values = [Float](repeating: 0, count: rows * columns)
            for row in 0 ..< rows {
                values[row * columns + row % columns] = wideInput ? 119_808 : 1.0 / 2_048
            }
            let x = MLXArray(values, [rows, columns]).asType(dtype)
            let expected = MLX.matmul(x.asType(.float32), weights.T).asType(dtype)
            let (y, hits) = GGUFGlimmerFastKernels.withTelemetryScope(registry: NativeKernelStatusRegistry()) {
                GGUFGlimmerFastKernels.linear(x, packed: packed, type: type)
            }
            try #require(hits.apple9PrefillHits == 1 && hits.fallbackHits == 0)
            try #require(y.shape == expected.shape && y.dtype == dtype)
            #expect(isFinite(y).all().item(Bool.self))
            #expect(abs(y - expected).max().item(Float.self) == 0)
        }
    }
}

extension GGUFGlimmerTestHelpers {
    static func make256ConfigJSON() -> String {
        """
        {
          "model_type": "muse_glimmer",
          "image_token_id": 126,
          "video_token_id": 125,
          "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 128,
            "sliding_window": 32,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0.0],
            "tie_word_embeddings": false
          },
          "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 16
          }
        }
        """
    }

    static func makeDeterministicSeedModel(config: MuseGlimmerTextConfiguration) -> MuseGlimmerTextModel {
        let model = MuseGlimmerTextModel(config)
        var nextSeed: UInt64 = 1780
        var initMap: [String: MLXArray] = [:]
        for (key, arr) in model.parameters().flattened().sorted(by: { $0.0 < $1.0 }) {
            nextSeed &+= 1
            if key == "model.norm.weight" {
                initMap[key] = MLXArray.ones(arr.shape, dtype: .float32)
            } else if key.hasSuffix("_layernorm.weight") {
                initMap[key] = MLXRandom.normal(arr.shape, key: MLXRandom.key(nextSeed)) * Float(0.05)
            } else {
                initMap[key] = MLXRandom.normal(arr.shape, key: MLXRandom.key(nextSeed)) * Float(0.08)
            }
        }
        model.update(parameters: .unflattened(initMap))
        eval(model)
        return model
    }

    static func encode2DWeight(
        refMap: [String: MLXArray],
        key: String,
        ggufName: String,
        type: GGMLType,
        interleaveHeads: Int?,
        denseRef: inout [String: MLXArray]
    ) throws -> GGUFImportTests.Tensor {
        let raw = try #require(refMap[key]).asType(.float32)
        let rows = raw.dim(0)
        let cols = raw.dim(1)
        let encoded = [UInt8](try GGUFKQuantEncoderCore.encode(contiguous(raw).asArray(Float.self), as: type))
        denseRef[key] = GGUFKernelTests.dense(encoded, type, rows: rows, columns: cols).asType(.bfloat16)
        let rowBytes = (cols / type.block.elements) * type.block.bytes
        var packed = MLXArray(encoded, [rows, rowBytes])
        if let heads = interleaveHeads {
            packed = GGUFGlimmerRowPermutation.forwardInterleavedQKRows(packed, heads: heads, headDim: rows / heads)
        }
        eval(packed)
        return GGUFImportTests.Tensor(name: ggufName, type: type, dims: [cols, rows], bytes: packed.asArray(UInt8.self))
    }

    static func buildQuantizedMuseGGUF(
        reference: MuseGlimmerTextModel,
        qNormVal: Float = 3.87,
        kNormVal: Float = 1.0
    ) throws -> (tensors: [GGUFImportTests.Tensor], denseRefWeights: [String: MLXArray]) {
        let refMap = Dictionary(uniqueKeysWithValues: reference.parameters().flattened())
        var tensors: [GGUFImportTests.Tensor] = []
        var denseRef: [String: MLXArray] = [:]
        tensors.append(try encode2DWeight(refMap: refMap, key: "model.embed_tokens.weight", ggufName: "token_embd.weight", type: .q8_0, interleaveHeads: nil, denseRef: &denseRef))
        tensors.append(try encode2DWeight(refMap: refMap, key: "lm_head.weight", ggufName: "output.weight", type: .q8_0, interleaveHeads: nil, denseRef: &denseRef))
        let outNorm = try #require(refMap["model.norm.weight"]).asType(.float32)
        denseRef["model.norm.weight"] = outNorm.asType(.bfloat16)
        tensors.append(GGUFImportTests.Tensor(name: "output_norm.weight", type: .f32, dims: [outNorm.dim(0)], bytes: GGUFImportTests.floats(outNorm.asArray(Float.self))))

        let normPairs = [
            ("attn_norm.weight", "input_layernorm.weight"),
            ("post_attention_norm.weight", "post_attention_layernorm.weight"),
            ("ffn_norm.weight", "pre_feedforward_layernorm.weight"),
            ("post_ffw_norm.weight", "post_feedforward_layernorm.weight"),
        ]
        let projSpecs: [(String, String, GGMLType, Int?)] = [
            ("self_attn.q_proj.weight", "attn_q.weight", .q8_0, reference.configuration.attentionHeads),
            ("self_attn.k_proj.weight", "attn_k.weight", .q8_0, reference.configuration.kvHeads),
            ("self_attn.v_proj.weight", "attn_v.weight", .q8_0, nil),
            ("self_attn.o_proj.weight", "attn_output.weight", .q8_0, nil),
            ("self_attn.gate_proj.weight", "attn_gate.weight", .q8_0, nil),
            ("mlp.gate_proj.weight", "ffn_gate.weight", .q4K, nil),
            ("mlp.up_proj.weight", "ffn_up.weight", .q4K, nil),
            ("mlp.down_proj.weight", "ffn_down.weight", .q4K, nil),
        ]
        let dim = reference.configuration.headDimensions
        for layer in 0 ..< reference.configuration.hiddenLayers {
            for (gguf, suffix) in normPairs {
                let key = "model.layers.\(layer).\(suffix)"
                let w = try #require(refMap[key]).asType(.float32)
                denseRef[key] = w.asType(.bfloat16)
                tensors.append(GGUFImportTests.Tensor(name: "blk.\(layer).\(gguf)", type: .f32, dims: [w.dim(0)], bytes: GGUFImportTests.floats(w.asArray(Float.self).map { $0 + 1.0 })))
            }
            for (suffix, gguf, type, heads) in projSpecs {
                tensors.append(try encode2DWeight(refMap: refMap, key: "model.layers.\(layer).\(suffix)", ggufName: "blk.\(layer).\(gguf)", type: type, interleaveHeads: heads, denseRef: &denseRef))
            }
            tensors.append(GGUFImportTests.Tensor(name: "blk.\(layer).attn_q_norm.weight", type: .f32, dims: [dim], bytes: GGUFImportTests.floats([Float](repeating: qNormVal, count: dim))))
            tensors.append(GGUFImportTests.Tensor(name: "blk.\(layer).attn_k_norm.weight", type: .f32, dims: [dim], bytes: GGUFImportTests.floats([Float](repeating: kNormVal, count: dim))))
        }
        return (tensors, denseRef)
    }
}

@Suite("GGUF Glimmer end-to-end import, native Q8_0/Q4_K preservation, norm validation, and reload parity (#1780, #228)", .serialized)
struct GGUFGlimmerImportParityTests {
    @Test("GGUFImporter preserves Q8_0/Q4_K packed bytes, inverse-permutes Q/K once, reloads via LLMTypeRegistry, and matches dense greedy decode with kernel telemetry hits")
    func endToEndNativeGGUFImportAndReloadParity() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "gguf-glimmer-e2e-\(UUID().uuidString)")
        let template = folder.appending(path: "template")
        try FileManager.default.createDirectory(at: template, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }

        let configData = Data(GGUFGlimmerTestHelpers.make256ConfigJSON().utf8)
        try configData.write(to: template.appending(path: "config.json"))
        let textConfig = try MuseGlimmerTextConfiguration.decodeFlexible(from: configData)
        let seedModel = GGUFGlimmerTestHelpers.makeDeterministicSeedModel(config: textConfig)
        let (tensors, denseRefWeights) = try GGUFGlimmerTestHelpers.buildQuantizedMuseGGUF(reference: seedModel)
        let ggufURL = folder.appending(path: "muse-q4km.gguf")
        try GGUFGlimmerTestHelpers.writeGGUF(tensors: tensors, architecture: "muse_glimmer", to: ggufURL)

        let layout = try #require(try GGUFImporter.layout(template: template) as? GGUFMuseGlimmerLayout)
        #expect(layout.attentionHeads == 4 && layout.kvHeads == 2 && layout.headDim == 16)
        let outDir = folder.appending(path: "imported")
        let summary = try GGUFImporter(file: try GGUFFile(url: ggufURL), layout: layout, grid: .native).run(output: outDir, template: template)
        #expect(summary.types["q8_0"] == 12 && summary.types["q4K"] == 6 && summary.bits.isEmpty && summary.skipped.count == 4)

        let outConfigData = try Data(contentsOf: outDir.appending(path: "config.json"))
        let outJSON = try #require(JSONSerialization.jsonObject(with: outConfigData) as? [String: Any])
        #expect(outJSON["quantization"] == nil && outJSON["vision_config"] == nil && outJSON["model_type"] as? String == MuseGlimmerTextModel.modelType)
        let entries = try #require(GGUFNativeLoader.entries(in: outDir))
        #expect(entries["model.embed_tokens"]?.type == "q8_0" && entries["lm_head"]?.type == "q8_0" && entries["model.layers.0.mlp.gate_proj"]?.type == "q4K")

        await MLXInferenceEngine.registerAliases()
        let loaded = try #require(try await LLMTypeRegistry.shared.createModel(configuration: outConfigData, modelType: MuseGlimmerTextModel.modelType) as? MuseGlimmerTextModel)
        try GGUFNativeLoader.install(entries, in: loaded)
        try loaded.update(parameters: .unflattened(try GGUFGlimmerTestHelpers.loadSafetensors(in: outDir)), verify: [.noUnusedKeys, .shapeMismatch])
        eval(loaded)
        #expect(loaded.model.embedTokens is GGUFEmbedding && loaded.lmHead is GGUFLinear)

        let denseRef = MuseGlimmerTextModel(textConfig)
        try denseRef.update(parameters: .unflattened(denseRefWeights), verify: [.all])
        eval(denseRef)

        let prompt: [Int32] = [3, 17, 42, 65, 91, 11, 28, 53]
        let input = MLXArray(prompt).reshaped(1, prompt.count)
        let (loadedLogits, tel) = GGUFGlimmerFastKernels.withTelemetryScope { loaded(input, cache: nil) }
        GGUFGlimmerTestHelpers.checkParity(actual: loadedLogits, reference: denseRef(input, cache: nil), label: "muse reload logits", relLimit: 2e-2, absLimit: 5e-2)
        if Device.defaultDevice() == .gpu {
            #expect(tel.q8_0VerifyHits > 0 && tel.q4KVerifyHits > 0)
        }
        let params = GenerateParameters(maxTokens: 10, temperature: 0)
        let refTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: denseRef, parameters: params))
        let loadedTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: loaded, parameters: params))
        #expect(loadedTokens == refTokens)
    }

    @Test("TinyModel.make(.museGlimmerText) with native Q8_0 GGUFLinear/GGUFEmbedding matches dense greedy decode (#228)")
    func tinyModelMuseGlimmerQ8Parity() throws {
        let model = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        var entries: [String: GGUFNativeLoader.Entry] = [:]
        var packed: [(String, MLXArray)] = []
        var dense: [(String, MLXArray)] = []
        for (path, module) in model.leafModules().flattened().sorted(by: { $0.0 < $1.0 }) where module is Linear || module is Embedding {
            let weight = (module as? Linear)?.weight ?? (module as! Embedding).weight
            let (rows, cols) = (weight.dim(0), weight.dim(1))
            guard cols.isMultiple(of: 32) else { continue }
            let encoded = [UInt8](try GGUFKQuantEncoderCore.encode(contiguous(weight.asType(.float32)).asArray(Float.self), as: .q8_0))
            entries[path] = GGUFNativeLoader.Entry(type: GGMLType.q8_0.name, dtype: "\(weight.dtype)")
            packed.append((path + ".weight", GGUFKernelTests.packed(encoded, rows: rows)))
            dense.append((path + ".weight", GGUFKernelTests.dense(encoded, .q8_0, rows: rows, columns: cols).asType(weight.dtype)))
        }
        #expect(entries.count >= 20)
        model.update(parameters: .unflattened(dense))
        eval(model)
        let prompt: [Int32] = [5, 19, 33, 71, 14, 42]
        let params = GenerateParameters(maxTokens: 10, temperature: 0)
        let expectedTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model, parameters: params))
        let refLogits = model(MLXArray(prompt).reshaped(1, prompt.count), cache: nil)
        try GGUFNativeLoader.install(entries, in: model)
        try model.update(parameters: .unflattened(packed), verify: [.noUnusedKeys, .shapeMismatch])
        eval(model)
        let (actualLogits, tel) = GGUFGlimmerFastKernels.withTelemetryScope { model(MLXArray(prompt).reshaped(1, prompt.count), cache: nil) }
        GGUFGlimmerTestHelpers.checkParity(actual: actualLogits, reference: refLogits, label: "tiny muse q8", relLimit: 1e-2, absLimit: 5e-2)
        if Device.defaultDevice() == .gpu {
            #expect(tel.q8_0VerifyHits > 0)
        }
        let actualTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model, parameters: params))
        #expect(actualTokens == expectedTokens)
    }

    @Test("GGUFImporter fails closed on inconsistent attn_q_norm or attn_k_norm before creating output directory")
    func failClosedOnInconsistentSynthesizedNorms() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "gguf-glimmer-fail-\(UUID().uuidString)")
        let template = folder.appending(path: "template")
        try FileManager.default.createDirectory(at: template, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }

        let configData = Data(GGUFGlimmerTestHelpers.make256ConfigJSON().utf8)
        try configData.write(to: template.appending(path: "config.json"))
        let textConfig = try MuseGlimmerTextConfiguration.decodeFlexible(from: configData)
        let seedModel = MuseGlimmerTextModel(textConfig)
        let layout = try #require(try GGUFImporter.layout(template: template) as? GGUFMuseGlimmerLayout)

        let badCases: [(String, Float, Float)] = [
            ("wrong-q-norm", 1.0, 1.0),
            ("wrong-k-norm", 3.87, 3.87),
            ("nan-q-norm", Float.nan, 1.0),
        ]
        for (tag, qVal, kVal) in badCases {
            let (badTensors, _) = try GGUFGlimmerTestHelpers.buildQuantizedMuseGGUF(reference: seedModel, qNormVal: qVal, kNormVal: kVal)
            let url = folder.appending(path: "\(tag).gguf")
            try GGUFGlimmerTestHelpers.writeGGUF(tensors: badTensors, architecture: "muse_glimmer", to: url)
            let outDir = folder.appending(path: "out-\(tag)")
            #expect(throws: BasaltError.self) {
                _ = try GGUFImporter(file: try GGUFFile(url: url), layout: layout, grid: .native).run(output: outDir, template: template)
            }
            #expect(!FileManager.default.fileExists(atPath: outDir.path))
        }
    }

    @Test("GGUFImporter preserves full 52-layer layer_types, layer_rope_theta, and Muse Glimmer scalar metadata")
    func preservesFull52LayerMuseGlimmerMetadata() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "gguf-glimmer-52-\(UUID().uuidString)")
        let full52Template = folder.appending(path: "template-52")
        try FileManager.default.createDirectory(at: full52Template, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }

        let layers52Types = (0 ..< 52).map { ($0 + 1) % 4 == 0 ? "full_attention" : "sliding_attention" }
        let layers52Theta = (0 ..< 52).map { ($0 + 1) % 4 == 0 ? 0.0 : 500_000.0 }
        let full52Obj: [String: Any] = [
            "model_type": "muse_glimmer",
            "text_config": [
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 202_048,
                "sliding_window": 2048,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "layer_types": layers52Types,
                "layer_rope_theta": layers52Theta,
                "tie_word_embeddings": false,
            ] as [String: Any],
            "vision_config": ["model_type": "muse_glimmer_vision", "hidden_size": 1536] as [String: Any],
        ]
        try JSONSerialization.data(withJSONObject: full52Obj).write(to: full52Template.appending(path: "config.json"))
        let layout52 = try #require(try GGUFImporter.layout(template: full52Template) as? GGUFMuseGlimmerLayout)
        let minGGUF = folder.appending(path: "min52.gguf")
        let outNorm = GGUFImportTests.Tensor(name: "output_norm.weight", type: .f32, dims: [64], bytes: GGUFImportTests.floats([Float](repeating: 1.0, count: 64)))
        try GGUFGlimmerTestHelpers.writeGGUF(tensors: [outNorm], architecture: "muse_glimmer", to: minGGUF)
        let out52 = folder.appending(path: "out-52")
        _ = try GGUFImporter(file: try GGUFFile(url: minGGUF), layout: layout52, grid: .native).run(output: out52, template: full52Template)
        let decoded52 = try MuseGlimmerTextConfiguration.decodeFlexible(from: Data(contentsOf: out52.appending(path: "config.json")))
        #expect(decoded52.layerTypes == layers52Types && decoded52.layerRopeTheta == layers52Theta.map(Float.init))
        #expect(abs(decoded52.qkScaleFactor - 3.87) < 1e-5 && abs(decoded52.finalLogitSoftcapping - 20.0) < 1e-5)
        #expect(abs(decoded52.rmsNormEps - 1e-5) < 1e-8 && abs(decoded52.postNormEps - 1e-8) < 1e-11)
        #expect(abs(decoded52.outputMultiplier - 0.19611613513818404) < 1e-6)
    }
}

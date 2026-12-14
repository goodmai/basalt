import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("HF standalone FP8, int4+zp (AWQ/GPTQ/compressed-tensors/AutoRound), GGUF legacy/ternary & generic layouts (#670 Gaps 4-6)")
struct HFQuantAndGGUFGaps670Tests {
    static func makeFP16Bytes(_ value: Float) -> (UInt8, UInt8) {
        let bits = Float16(value).bitPattern
        return (UInt8(bits & 0xFF), UInt8(bits >> 8))
    }

    static func packNibbles(_ values: [UInt8], order: HFInt4PackOrder) -> [UInt32] {
        stride(from: 0, to: values.count, by: 8).map { start in
            HFInt4PackOrder.packWord(Array(values[start ..< start + 8]), order: order)
        }
    }

    static func transpose2D(_ matrix: [[Float]], rows: Int, cols: Int) -> [Float] {
        var out = [Float]()
        out.reserveCapacity(rows * cols)
        for col in 0 ..< cols {
            for row in 0 ..< rows {
                out.append(matrix[row][col])
            }
        }
        return out
    }

    @Test("HFExternalQuantParser parses standalone HF fp8, awq, gptq, compressed-tensors, and autoround configs")
    func parserCoverageAndGeometry() throws {
        let fp8JSON = #"{"quantization_config":{"quant_method":"fp8","fmt":"e4m3","activation_scheme":"dynamic","weight_block_size":[128,128],"modules_to_not_convert":["lm_head","mlp.gate"]}}"#
        let fp8Parsed = try #require(try HFExternalQuantParser.parse(configData: Data(fp8JSON.utf8)))
        guard case .standaloneFP8(let fp8Cfg) = fp8Parsed else {
            Issue.record("Expected standaloneFP8")
            return
        }
        #expect(fp8Cfg.fmt == "e4m3" && fp8Cfg.weightBlockSize == HFWeightBlockSize(rows: 128, cols: 128))
        #expect(fp8Cfg.defaultGranularity == .block(rows: 128, cols: 128))
        #expect(fp8Cfg.isIgnored("lm_head") && fp8Cfg.isIgnored("model.layers.0.mlp.gate") && !fp8Cfg.isIgnored("model.layers.0.mlp.up_proj"))

        let awqJSON = #"{"quantization_config":{"quant_method":"awq","bits":4,"group_size":128,"zero_point":true,"version":"gemm"}}"#
        guard case .packedInt4(let awqCfg) = try #require(try HFExternalQuantParser.parse(configData: Data(awqJSON.utf8))) else {
            Issue.record("Expected awq")
            return
        }
        #expect(awqCfg.method == .awq && awqCfg.packOrder == .awqOrder && awqCfg.packingAxis == .outputColumns && awqCfg.zeroPointOffset == 0)
        let awqGeo = try awqCfg.geometry(outFeatures: 256, inFeatures: 512)
        #expect(awqGeo.qweightShape == [512, 32] && awqGeo.qzerosShape == [4, 32] && awqGeo.scalesShape == [4, 256])

        let gptqJSON = #"{"quantization_config":{"quant_method":"gptq","bits":4,"group_size":64,"sym":false,"desc_act":true}}"#
        guard case .packedInt4(let gptqCfg) = try #require(try HFExternalQuantParser.parse(configData: Data(gptqJSON.utf8))) else {
            Issue.record("Expected gptq")
            return
        }
        #expect(gptqCfg.method == .gptq && gptqCfg.activationOrder && gptqCfg.packOrder == .sequential && gptqCfg.packingAxis == .inputRows && gptqCfg.zeroPointOffset == 1)
        let gptqGeo = try gptqCfg.geometry(outFeatures: 128, inFeatures: 256)
        #expect(gptqGeo.qweightShape == [32, 128] && gptqGeo.qzerosShape == [4, 16] && gptqGeo.scalesShape == [4, 128])

        let ctJSON = #"{"quantization_config":{"quant_method":"compressed-tensors","format":"pack-quantized","ignore":["lm_head"],"config_groups":{"group_0":{"weights":{"num_bits":4,"symmetric":false,"strategy":"group","group_size":32}}}}}"#
        guard case .packedInt4(let ctCfg) = try #require(try HFExternalQuantParser.parse(configData: Data(ctJSON.utf8))) else {
            Issue.record("Expected compressed-tensors")
            return
        }
        #expect(ctCfg.method == .compressedTensors && !ctCfg.symmetric && ctCfg.packingAxis == .compressedRowPacked && ctCfg.zeroPointOffset == 0)
        let ctGeo = try ctCfg.geometry(outFeatures: 64, inFeatures: 128)
        #expect(ctGeo.qweightShape == [64, 16] && ctGeo.scalesShape == [64, 4] && ctGeo.qzerosShape == [64, 4])

        let arJSON = #"{"quantization_config":{"quant_method":"autoround","bits":4,"group_size":128,"sym":true,"packing_format":"auto_round:awq"}}"#
        guard case .packedInt4(let arCfg) = try #require(try HFExternalQuantParser.parse(configData: Data(arJSON.utf8))) else {
            Issue.record("Expected autoround")
            return
        }
        #expect(arCfg.method == .autoRound && arCfg.packOrder == .awqOrder && arCfg.packingAxis == .outputColumns && arCfg.zeroPointOffset == 0)
    }

    @Test("Standalone HF FP8 E4M3 LUT handles subnormals, max finite 448, NaN/Inf guard, and block/channel/tensor scales")
    func standaloneFP8E4M3Dequantization() throws {
        #expect(HFExternalQuantImporter.e4m3Value(forByte: 0x00) == 0.0)
        #expect(HFExternalQuantImporter.e4m3Value(forByte: 0x80) == -0.0)
        #expect(HFExternalQuantImporter.e4m3Value(forByte: 0x01) == Float(1.0 / 512.0))
        #expect(HFExternalQuantImporter.e4m3Value(forByte: 0x07) == Float(7.0 / 512.0))
        #expect(HFExternalQuantImporter.e4m3Value(forByte: 0x81) == Float(-1.0 / 512.0))
        #expect(HFExternalQuantImporter.e4m3Value(forByte: 0x38) == 1.0)
        #expect(HFExternalQuantImporter.e4m3Value(forByte: 0x78) == 256.0)
        #expect(HFExternalQuantImporter.e4m3Value(forByte: 0x7E) == 448.0)
        #expect(HFExternalQuantImporter.e4m3Value(forByte: 0xFE) == -448.0)
        #expect(HFExternalQuantImporter.e4m3Value(forByte: 0x7F).isNaN && HFExternalQuantImporter.e4m3Value(forByte: 0xFF).isNaN)

        let rawWeight = MLXArray([UInt8]([0x01, 0x38, 0x7E, 0x7F]), [2, 2])
        let unguarded = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
            rawWeight, scaleInv: MLXArray(Float(2.0)), sanitizeNonFinite: false, dtype: .float32
        ).asArray(Float.self)
        #expect(unguarded[0] == Float(2.0 / 512.0) && unguarded[1] == 2.0 && unguarded[2] == 896.0 && unguarded[3].isNaN)

        let guarded = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
            rawWeight, scaleInv: MLXArray(Float(2.0)), sanitizeNonFinite: true, dtype: .float32
        ).asArray(Float.self)
        #expect(guarded[2] == 896.0 && guarded[3] == 0.0)

        let channelOut = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
            MLXArray([UInt8]([0x38, 0x40, 0x81, 0x78]), [2, 2]),
            scaleInv: MLXArray([Float(0.5), 4.0], [2, 1]),
            dtype: .float32
        ).asArray(Float.self)
        #expect(channelOut == [0.5, 1.0, Float(-4.0 / 512.0), 1024.0])

        let (rows, cols) = (5, 6)
        let gridBytes: [UInt8] = (0 ..< rows * cols).map { UInt8(0x20 + ($0 % 24)) }
        let blockScales: [Float] = [0.25, 0.5, 1.25, 2.0]
        let blockOut = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
            MLXArray(gridBytes, [rows, cols]),
            scaleInv: MLXArray(blockScales, [2, 2]),
            blockSize: HFWeightBlockSize(rows: 4, cols: 4),
            dtype: .float32
        ).asArray(Float.self)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                let expected = HFExternalQuantImporter.e4m3Value(forByte: gridBytes[r * cols + c]) * blockScales[(r / 4) * 2 + (c / 4)]
                #expect(abs(blockOut[r * cols + c] - expected) <= 1e-6)
            }
        }
    }
}

extension HFQuantAndGGUFGaps670Tests {
    @Test("Packed uint32 int4+zp dequantization matches reference for AWQ, GPTQ (including g_idx), and AutoRound")
    func awqGptqAutoRoundRoundTrip() throws {
        let sample: [UInt8] = [1, 9, 2, 10, 3, 11, 4, 12]
        #expect(HFInt4PackOrder.unpackWord(HFInt4PackOrder.packWord(sample, order: .sequential), order: .sequential) == sample)
        #expect(HFInt4PackOrder.unpackWord(HFInt4PackOrder.packWord(sample, order: .awqOrder), order: .awqOrder) == sample)

        let (k, n, groupSize) = (16, 8, 8)
        let groups = k / groupSize
        let qTable: [[UInt8]] = (0 ..< k).map { r in (0 ..< n).map { c in UInt8((r * 5 + c * 3 + 1) & 0x0F) } }
        let zpTable: [[UInt8]] = [[2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2]]
        let scaleTable: [[Float]] = [
            [0.25, 0.5, 0.75, 1.0, 0.125, 0.375, 0.625, 0.875],
            [0.5, 0.25, 1.0, 0.75, 0.875, 0.625, 0.375, 0.125],
        ]

        let awqWords = qTable.flatMap { Self.packNibbles($0, order: .awqOrder) }
        let awqZWords = zpTable.flatMap { Self.packNibbles($0, order: .awqOrder) }
        let awqOut = try HFExternalQuantImporter.dequantizePackedInt4ZeroPoint(
            qweight: MLXArray(awqWords, [k, n / 8]),
            scales: MLXArray(scaleTable.flatMap { $0 }, [groups, n]),
            qzeros: MLXArray(awqZWords, [groups, n / 8]),
            config: HFPackedInt4Config(method: .awq, bits: 4, groupSize: groupSize),
            dtype: .float32
        ).asArray(Float.self)
        let expectedAWQ = (0 ..< k).map { r in
            (0 ..< n).map { c in (Float(qTable[r][c]) - Float(zpTable[r / groupSize][c])) * scaleTable[r / groupSize][c] }
        }
        #expect(awqOut == Self.transpose2D(expectedAWQ, rows: k, cols: n))

        let gIdxValues: [Int32] = (0 ..< k).map { Int32(($0 % 2 == 0) ? 1 : 0) }
        let gptqWords: [UInt32] = stride(from: 0, to: k, by: 8).flatMap { rb in
            (0 ..< n).map { c in HFInt4PackOrder.packWord((0 ..< 8).map { qTable[rb + $0][c] }, order: .sequential) }
        }
        let gptqZWords = zpTable.flatMap { Self.packNibbles($0.map { $0 - 1 }, order: .sequential) }
        let gptqOut = try HFExternalQuantImporter.dequantizePackedInt4ZeroPoint(
            qweight: MLXArray(gptqWords, [k / 8, n]),
            scales: MLXArray(scaleTable.flatMap { $0 }, [groups, n]),
            qzeros: MLXArray(gptqZWords, [groups, n / 8]),
            gIdx: MLXArray(gIdxValues, [k]),
            config: HFPackedInt4Config(method: .gptq, bits: 4, groupSize: groupSize, symmetric: false, activationOrder: true),
            dtype: .float32
        ).asArray(Float.self)
        let expectedGPTQ = (0 ..< k).map { r in
            let g = Int(gIdxValues[r])
            return (0 ..< n).map { c in (Float(qTable[r][c]) - Float(zpTable[g][c])) * scaleTable[g][c] }
        }
        #expect(gptqOut == Self.transpose2D(expectedGPTQ, rows: k, cols: n))

        let arOut = try HFExternalQuantImporter.dequantizePackedInt4ZeroPoint(
            qweight: MLXArray(awqWords, [k, n / 8]),
            scales: MLXArray(scaleTable.flatMap { $0 }, [groups, n]),
            qzeros: MLXArray(awqZWords, [groups, n / 8]),
            config: HFPackedInt4Config(
                method: .autoRound,
                bits: 4,
                groupSize: groupSize,
                symmetric: false,
                layout: HFInt4LayoutDescriptor.resolve(method: .autoRound, packingFormat: "auto_round:awq")
            ),
            dtype: .float32
        ).asArray(Float.self)
        #expect(arOut == awqOut)
    }

    @Test("Packed uint32 int4+zp dequantization matches reference for compressed-tensors unpacked and packed zero-points")
    func compressedTensorsRoundTrip() throws {
        let (n, k, groupSize) = (8, 16, 8)
        let groups = k / groupSize
        let ctWeights: [[UInt8]] = (0 ..< n).map { r in (0 ..< k).map { c in UInt8((r * 7 + c * 3) & 0x0F) } }
        let ctPacked = ctWeights.flatMap { Self.packNibbles($0, order: .sequential) }
        let ctScales: [[Float]] = (0 ..< n).map { r in [0.25 * Float(r + 1), 0.5 * Float(r + 1)] }
        let ctZP: [[UInt8]] = (0 ..< n).map { r in [UInt8(4 + (r % 5)), UInt8(9 - (r % 4))] }
        let ctZPRowPacked: [UInt32] = (0 ..< groups).map { g in
            HFInt4PackOrder.packWord((0 ..< n).map { ctZP[$0][g] }, order: .sequential)
        }
        let ctCfg = HFPackedInt4Config(method: .compressedTensors, bits: 4, groupSize: groupSize, symmetric: false)
        let ctUnpackedOut = try HFExternalQuantImporter.dequantizePackedInt4ZeroPoint(
            qweight: MLXArray(ctPacked, [n, k / 8]),
            scales: MLXArray(ctScales.flatMap { $0 }, [n, groups]),
            qzeros: MLXArray(ctZP.flatMap { $0 }.map(Int32.init), [n, groups]),
            config: ctCfg,
            dtype: .float32
        ).asArray(Float.self)
        let ctRowPackedOut = try HFExternalQuantImporter.dequantizePackedInt4ZeroPoint(
            qweight: MLXArray(ctPacked, [n, k / 8]),
            scales: MLXArray(ctScales.flatMap { $0 }, [n, groups]),
            qzeros: MLXArray(ctZPRowPacked, [n / 8, groups]),
            config: ctCfg,
            dtype: .float32
        ).asArray(Float.self)
        let expected = (0 ..< n).flatMap { r in
            (0 ..< k).map { c in (Float(ctWeights[r][c]) - Float(ctZP[r][c / groupSize])) * ctScales[r][c / groupSize] }
        }
        #expect(ctUnpackedOut == expected && ctRowPackedOut == expected)
    }

    @Test("UniversalSourceReader detects standalone HF fp8 / int4 checkpoints and exports canonical dense shards")
    func sourceReaderDetectionAndDenseExport() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-670-ext-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let (awqSrc, awqDst) = (root.appending(component: "awq-src"), root.appending(component: "awq-dst"))
        try FileManager.default.createDirectory(at: awqSrc, withIntermediateDirectories: true)
        let awqCfgObj: [String: Any] = [
            "model_type": "qwen3",
            "quantization_config": ["quant_method": "awq", "bits": 4, "group_size": 8, "zero_point": true, "version": "gemm"],
        ]
        try JSONSerialization.data(withJSONObject: awqCfgObj).write(to: awqSrc.appending(component: "config.json"))
        let qwWords = Self.packNibbles((0 ..< 64).map { UInt8(($0 * 3 + 2) & 0x0F) }, order: .awqOrder)
        let qzWords = Self.packNibbles((0 ..< 8).map { UInt8(6 + ($0 % 3)) }, order: .awqOrder)
        let sVals = (0 ..< 8).map { Float($0 + 1) * 0.25 }
        try save(
            arrays: [
                "model.layers.0.self_attn.q_proj.qweight": MLXArray(qwWords, [8, 1]).view(dtype: .int32),
                "model.layers.0.self_attn.q_proj.qzeros": MLXArray(qzWords, [1, 1]).view(dtype: .int32),
                "model.layers.0.self_attn.q_proj.scales": MLXArray(sVals, [1, 8]).asType(.bfloat16),
                "lm_head.weight": MLXArray([Float](repeating: 0.5, count: 16), [2, 8]).asType(.bfloat16),
            ],
            url: awqSrc.appending(component: "model.safetensors")
        )
        let detectedAWQ = try UniversalSourceReader.detect(at: awqSrc)
        #expect(detectedAWQ.format == "hf:awq:4:8" && detectedAWQ.requiresCanonicalDecode)

        let summary = try UniversalSourceReader.exportExternalHFQuantDense(from: awqSrc, to: awqDst, dtype: .bfloat16)
        #expect(summary.outputTensors == 2 && summary.shards == 1)
        let exported = try loadArrays(url: awqDst.appending(component: "model.safetensors"))
        let denseQ = try #require(exported["model.layers.0.self_attn.q_proj.weight"])
        #expect(denseQ.shape == [8, 8] && denseQ.dtype == .bfloat16 && exported["model.layers.0.self_attn.q_proj.qweight"] == nil)
        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: awqDst.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil)

        let fp8Src = root.appending(component: "fp8-src")
        try FileManager.default.createDirectory(at: fp8Src, withIntermediateDirectories: true)
        let fp8CfgObj: [String: Any] = ["model_type": "llama", "quantization_config": ["quant_method": "fp8", "fmt": "e4m3"]]
        try JSONSerialization.data(withJSONObject: fp8CfgObj).write(to: fp8Src.appending(component: "config.json"))
        try save(
            arrays: [
                "model.layers.0.mlp.down_proj.weight": MLXArray([UInt8]([0x38, 0x40, 0x81, 0x3C]), [2, 2]),
                "model.layers.0.mlp.down_proj.weight_scale": MLXArray([Float(1.0), 2.0], [2, 1]),
            ],
            url: fp8Src.appending(component: "model.safetensors")
        )
        let detectedFP8 = try UniversalSourceReader.detect(at: fp8Src)
        #expect(detectedFP8.format == "hf:fp8" && detectedFP8.requiresCanonicalDecode)
    }
}

extension HFQuantAndGGUFGaps670Tests {
    @Test("GGUF legacy Q4_1, Q5_0, and Q5_1 decoders match exact llama.cpp bit layouts")
    func ggufLegacyQ41Q50Q51Dequantizers() {
        var q4_1Block = [UInt8](repeating: 0, count: 20)
        (q4_1Block[0], q4_1Block[1]) = Self.makeFP16Bytes(0.5)
        (q4_1Block[2], q4_1Block[3]) = Self.makeFP16Bytes(-1.25)
        for j in 0 ..< 16 { q4_1Block[4 + j] = UInt8(j & 0x0F) | (UInt8((15 - j) & 0x0F) << 4) }
        let q4_1Decoded = GGUFDequant.q4_1Floats(q4_1Block.span.bytes, count: 32)
        for j in 0 ..< 16 {
            #expect(q4_1Decoded[j] == 0.5 * Float(j) - 1.25 && q4_1Decoded[j + 16] == 0.5 * Float(15 - j) - 1.25)
        }

        let qhPattern: UInt32 = 0xA55A_3C0F
        var q5_0Block = [UInt8](repeating: 0, count: 22)
        (q5_0Block[0], q5_0Block[1]) = Self.makeFP16Bytes(0.25)
        for b in 0 ..< 4 { q5_0Block[2 + b] = UInt8((qhPattern >> (8 * b)) & 0xFF) }
        for j in 0 ..< 16 { q5_0Block[6 + j] = UInt8((j & 0x0F) | (((j * 3) & 0x0F) << 4)) }
        let q5_0Decoded = GGUFDequant.q5_0Floats(q5_0Block.span.bytes, count: 32)
        for j in 0 ..< 16 {
            let xh0 = Int(((qhPattern >> j) & 1) << 4)
            let xh1 = Int(((qhPattern >> (j + 16)) & 1) << 4)
            #expect(q5_0Decoded[j] == 0.25 * Float((j | xh0) - 16))
            #expect(q5_0Decoded[j + 16] == 0.25 * Float((((j * 3) & 0x0F) | xh1) - 16))
        }

        var q5_1Block = [UInt8](repeating: 0, count: 24)
        (q5_1Block[0], q5_1Block[1]) = Self.makeFP16Bytes(0.125)
        (q5_1Block[2], q5_1Block[3]) = Self.makeFP16Bytes(0.75)
        for b in 0 ..< 4 { q5_1Block[4 + b] = q5_0Block[2 + b] }
        for j in 0 ..< 16 { q5_1Block[8 + j] = q5_0Block[6 + j] }
        let q5_1Decoded = GGUFDequant.q5_1Floats(q5_1Block.span.bytes, count: 32)
        for j in 0 ..< 16 {
            let xh0 = Int(((qhPattern >> j) & 1) << 4)
            let xh1 = Int(((qhPattern >> (j + 16)) & 1) << 4)
            #expect(q5_1Decoded[j] == 0.125 * Float(j | xh0) + 0.75)
            #expect(q5_1Decoded[j + 16] == 0.125 * Float(((j * 3) & 0x0F) | xh1) + 0.75)
        }
    }

    @Test("GGUF ternary TQ1_0 and TQ2_0 decoders match exact llama.cpp base-3 and 2-bit bit layouts")
    func ggufTernaryTQ10TQ20Dequantizers() {
        let trits: [Int] = (0 ..< 256).map { (($0 * 7 + 1) % 3) - 1 }
        var tq1Block = [UInt8](repeating: 0, count: 54)
        let pow3 = [1, 3, 9, 27, 81]
        for m in 0 ..< 32 {
            var acc = 0
            for n in 0 ..< 5 { acc += (trits[n * 32 + m] + 1) * pow3[4 - n] }
            tq1Block[m] = UInt8((acc * 256 + 242) / 243)
        }
        for m in 0 ..< 16 {
            var acc = 0
            for n in 0 ..< 5 { acc += (trits[160 + n * 16 + m] + 1) * pow3[4 - n] }
            tq1Block[32 + m] = UInt8((acc * 256 + 242) / 243)
        }
        for m in 0 ..< 4 {
            var acc = 0
            for n in 0 ..< 4 { acc += (trits[240 + n * 4 + m] + 1) * pow3[3 - n] }
            tq1Block[48 + m] = UInt8((acc * 256 + 80) / 81)
        }
        (tq1Block[52], tq1Block[53]) = Self.makeFP16Bytes(0.75)
        let tq1Decoded = GGUFDequant.tq1_0Floats(tq1Block.span.bytes, count: 256)
        for idx in 0 ..< 256 { #expect(tq1Decoded[idx] == Float(trits[idx]) * 0.75) }

        var tq2Block = [UInt8](repeating: 0, count: 66)
        for chunk in 0 ..< 2 {
            for m in 0 ..< 32 {
                var byteVal = 0
                for l in 0 ..< 4 { byteVal |= (trits[chunk * 128 + l * 32 + m] + 1) << (l * 2) }
                tq2Block[chunk * 32 + m] = UInt8(byteVal)
            }
        }
        (tq2Block[64], tq2Block[65]) = Self.makeFP16Bytes(-0.5)
        let tq2Decoded = GGUFDequant.tq2_0Floats(tq2Block.span.bytes, count: 256)
        for idx in 0 ..< 256 { #expect(tq2Decoded[idx] == Float(trits[idx]) * -0.5) }
    }

    @Test("Generic GGUF architecture layouts map llama, qwen2, qwen3, gemma4, and qwen3vl accurately")
    func genericGGUFArchitectureLayouts() {
        func t(_ name: String, dims: [Int] = [64, 64], type: GGMLType = .q4_0) -> GGUFTensor {
            GGUFTensor(name: name, type: type, dims: dims, offset: 0)
        }
        #expect(GGUFGenericArchitecture.resolve(architecture: nil, metadata: ["general.architecture": .string("llama3")]) == .llama)
        #expect(GGUFGenericArchitecture.resolve(architecture: "qwen2_moe") == .qwen2)
        #expect(GGUFGenericArchitecture.resolve(architecture: "qwen3") == .qwen3)
        #expect(GGUFGenericArchitecture.resolve(architecture: "gemma4_text") == .gemma4)
        #expect(GGUFGenericArchitecture.resolve(architecture: "qwen3_vl") == .qwen3vl)

        let llama = GGUFGenericArchitectureLayouts.layout(for: .llama)
        #expect(llama.plan(t("token_embd.weight"))?.target == "model.embed_tokens.weight")
        #expect(llama.plan(t("output_norm.weight", dims: [64], type: .f32))?.bits == nil)
        #expect(llama.plan(t("output.weight"))?.target == "lm_head.weight")
        #expect(llama.plan(t("blk.2.attn_q.weight"))?.target == "model.layers.2.self_attn.q_proj.weight")

        let qwen2 = GGUFGenericArchitectureLayouts.layout(for: .qwen2)
        #expect(qwen2.plan(t("blk.0.attn_k.bias", dims: [64], type: .f32))?.target == "model.layers.0.self_attn.k_proj.bias")
        #expect(qwen2.plan(t("blk.0.ffn_gate_shexp.weight"))?.target == "model.layers.0.mlp.shared_expert.gate_proj.weight")

        let qwen3 = GGUFGenericArchitectureLayouts.layout(for: .qwen3)
        #expect(qwen3.plan(t("blk.1.attn_q_norm.weight", dims: [64], type: .f32))?.target == "model.layers.1.self_attn.q_norm.weight")
        #expect(qwen3.plan(t("blk.1.attn_q_norm.weight", dims: [64], type: .f32))?.bits == nil)
        #expect(qwen3.plan(t("blk.1.ffn_up_exps.weight", dims: [64, 64, 4]))?.target == "model.layers.1.mlp.switch_mlp.up_proj.weight")

        let gemma4 = GGUFGenericArchitectureLayouts.layout(for: .gemma4)
        #expect(gemma4.plan(t("per_layer_token_embd.weight"))?.target == "model.embed_tokens_per_layer.weight")
        #expect(gemma4.plan(t("blk.0.ffn_norm.weight", dims: [64], type: .f32))?.target == "model.layers.0.pre_feedforward_layernorm.weight")
        #expect(gemma4.plan(t("blk.0.ffn_gate_inp.weight"))?.target == "model.layers.0.router.proj.weight")
        #expect(gemma4.plan(t("blk.0.ffn_gate_exps.weight", dims: [64, 64, 8]))?.target == "model.layers.0.experts.switch_glu.gate_proj.weight")
        #expect(gemma4.plan(t("blk.0.layer_scalar", dims: [1], type: .f32))?.target == "model.layers.0.layer_scalar")

        let qwen3vl = GGUFGenericArchitectureLayouts.layout(for: .qwen3vl)
        #expect(qwen3vl.plan(t("token_embd.weight"))?.target == "language_model.model.embed_tokens.weight")
        #expect(qwen3vl.plan(t("output.weight"))?.target == "language_model.lm_head.weight")
        #expect(qwen3vl.plan(t("blk.3.attn_q_norm.weight", dims: [64], type: .f32))?.target == "language_model.model.layers.3.self_attn.q_norm.weight")
        #expect(qwen3vl.plan(t("v.blk.0.attn_qkv.weight"))?.target == "vision_tower.blocks.0.attn.qkv.weight")
        #expect(qwen3vl.plan(t("mm.0.weight"))?.target == "vision_tower.merger.linear_fc1.weight")
    }

    @Test("UniversalSourceReader routes on-disk HF AWQ and GPTQ checkpoints through exportExternalHFQuantDense and streams canonically")
    func onDiskAWQAndGPTQCanonicalRouting() async throws {
        try await verifyOnDiskInt4Directory(method: "awq", proj: "k_proj", sym: false)
        try await verifyOnDiskInt4Directory(method: "gptq", proj: "v_proj", sym: true)
    }

    private func verifyOnDiskInt4Directory(method: String, proj: String, sym: Bool) async throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-670-route-\(method)-\(UUID().uuidString)")
        let src = root.appending(component: "src")
        let out = root.appending(component: "out")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let qCfg: [String: Any] = method == "awq"
            ? ["quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": true, "version": "gemm"]
            : ["quant_method": "gptq", "bits": 4, "group_size": 128, "sym": sym, "desc_act": false]
        let cfgObj: [String: Any] = ["model_type": "qwen2", "quantization_config": qCfg]
        try JSONSerialization.data(withJSONObject: cfgObj).write(to: src.appending(component: "config.json"))

        let stem = "model.layers.0.self_attn.\(proj)"
        var tensors: [String: MLXArray] = [
            "\(stem).scales": MLXArray([Float](repeating: 0.25, count: 8)).reshaped([1, 8]).asType(.float16),
            "\(stem).qzeros": MLXArray([UInt32](repeating: 0x7777_7777, count: 1)).reshaped([1, 1]).view(dtype: .int32),
            "\(stem).bias": MLXArray([Float](repeating: 0.125, count: 8)).asType(.float16),
        ]
        if method == "awq" {
            tensors["\(stem).qweight"] = MLXArray([UInt32](repeating: 0x8888_8888, count: 128)).reshaped([128, 1]).view(dtype: .int32)
        } else {
            tensors["\(stem).qweight"] = MLXArray([UInt32](repeating: 0x8888_8888, count: 128)).reshaped([16, 8]).view(dtype: .int32)
            tensors["\(stem).g_idx"] = MLXArray([Int32](repeating: 0, count: 128))
        }
        try save(arrays: tensors, url: src.appending(component: "model.safetensors"))

        let detected = try UniversalSourceReader.detect(at: src)
        #expect(detected.format == "hf:\(method):4:128")
        #expect(!UniversalModelConverter.isResidentConversion(detected: detected, target: .affine(bits: 4, groupSize: 64)))

        let summary = try await UniversalSourceReader.exportCanonicalDense(from: src, to: out, dtype: .bfloat16)
        #expect(summary.outputTensors == 2)
        let exported = try loadArrays(url: out.appending(component: "model.safetensors"))
        #expect(exported["\(stem).weight"]?.shape == [8, 128])
        #expect(exported["\(stem).bias"]?.shape == [8])
        #expect(exported["\(stem).qweight"] == nil && exported["\(stem).qzeros"] == nil && exported["\(stem).scales"] == nil && exported["\(stem).g_idx"] == nil)
        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: out.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil && (outCfg["model_type"] as? String) == "qwen2")
    }
}

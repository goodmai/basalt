import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("HF multi-bit (2/3/4/8-bit) GPTQ, AWQ, compressed-tensors, AutoRound & INT8 W8A8/W8A16 (#1747)")
struct HFMultiBitQuantTests {
    static func packVector(_ values: [UInt8], bits: Int, order: HFInt4PackOrder) throws -> [UInt32] {
        let blockVals = HFMultiBitUnpackCore.blockValues(for: bits)
        var words: [UInt32] = []
        for start in stride(from: 0, to: values.count, by: blockVals) {
            words.append(contentsOf: try HFMultiBitUnpackCore.packBlock(
                Array(values[start ..< start + blockVals]), bits: bits, order: order
            ))
        }
        return words
    }

    static func transpose2D(_ matrix: [[Float]], rows: Int, cols: Int) -> [Float] {
        var out: [Float] = []
        out.reserveCapacity(rows * cols)
        for col in 0 ..< cols {
            for row in 0 ..< rows { out.append(matrix[row][col]) }
        }
        return out
    }

    @Test("Bit-block pack and unpack round-trips exactly for 2/3/4/8-bit sequential and AWQ orders", arguments: [2, 3, 4, 8])
    func bitBlockRoundTrip(bits: Int) throws {
        let count = HFMultiBitUnpackCore.blockValues(for: bits)
        let mask = UInt8((1 << bits) - 1)
        let values = (0 ..< count).map { UInt8(($0 * 5 + 3) & Int(mask)) }
        for order in HFInt4PackOrder.allCases {
            let packed = try HFMultiBitUnpackCore.packBlock(values, bits: bits, order: order)
            #expect(packed.count == HFMultiBitUnpackCore.blockWords(for: bits))
            let unpacked = try HFMultiBitUnpackCore.unpackBlock(packed, bits: bits, order: order)
            #expect(unpacked == values)
        }
    }

    @Test("3-bit spanning words pack lanes 10 and 21 across uint32 word boundaries accurately")
    func threeBitSpanningWordLayout() throws {
        var values = [UInt8](repeating: 0, count: 32)
        values[10] = 0b101
        values[21] = 0b110
        values[0] = 0b011
        values[31] = 0b111
        let words = try HFMultiBitUnpackCore.packBlock(values, bits: 3, order: .sequential)
        #expect(words.count == 3)
        #expect((words[0] >> 30) & 0b11 == 0b01)
        #expect(words[1] & 0b1 == 0b1)
        #expect((words[1] >> 31) & 0b1 == 0b0)
        #expect(words[2] & 0b11 == 0b11)
        #expect(try HFMultiBitUnpackCore.unpackBlock(words, bits: 3, order: .sequential) == values)
    }

    @Test("AWQ dequantization matches CPU reference for 2-bit, 3-bit, and 8-bit", arguments: [2, 3, 8])
    func awqMultiBitRoundTrip(bits: Int) throws {
        let (k, n, groupSize) = (16, 32, 8)
        let groups = k / groupSize
        let mask = Int(HFMultiBitUnpackCore.valueMask(for: bits))
        let qTable = (0 ..< k).map { r in (0 ..< n).map { c in UInt8((r * 7 + c * 3 + 1) & mask) } }
        let zpTable = (0 ..< groups).map { g in (0 ..< n).map { c in UInt8((g * 3 + c + 1) & mask) } }
        let scaleTable = (0 ..< groups).map { g in (0 ..< n).map { c in Float((g + 1) * (c % 4 + 1)) * 0.125 } }

        let qWords = try qTable.flatMap { try Self.packVector($0, bits: bits, order: .awqOrder) }
        let zWords = try zpTable.flatMap { try Self.packVector($0, bits: bits, order: .awqOrder) }
        let packedCols = try HFMultiBitUnpackCore.packedLength(logicalLength: n, bits: bits)
        let cfg = HFMultiBitConfig(method: .awq, bits: bits, groupSize: groupSize)
        let out = try HFExternalQuantImporter.dequantizePackedMultiBit(
            qweight: MLXArray(qWords, [k, packedCols]),
            scales: MLXArray(scaleTable.flatMap { $0 }, [groups, n]),
            qzeros: MLXArray(zWords, [groups, packedCols]),
            config: cfg,
            dtype: .float32
        ).asArray(Float.self)
        let expected = (0 ..< k).map { r in
            (0 ..< n).map { c in (Float(qTable[r][c]) - Float(zpTable[r / groupSize][c])) * scaleTable[r / groupSize][c] }
        }
        #expect(out == Self.transpose2D(expected, rows: k, cols: n))
    }

    @Test("GPTQ dequantization with g_idx desc-act matches CPU reference for 2-bit, 3-bit, and 8-bit", arguments: [2, 3, 8])
    func gptqMultiBitDescActRoundTrip(bits: Int) throws {
        let (k, n, groupSize) = (32, 32, 16)
        let groups = k / groupSize
        let mask = Int(HFMultiBitUnpackCore.valueMask(for: bits))
        let qTable = (0 ..< k).map { r in (0 ..< n).map { c in UInt8((r * 5 + c * 7 + 2) & mask) } }
        let zpRaw = (0 ..< groups).map { g in (0 ..< n).map { c in UInt8((g + c) & max(0, mask - 1)) } }
        let scaleTable = (0 ..< groups).map { g in (0 ..< n).map { c in Float(c % 5 + 1) * (g == 0 ? 0.25 : 0.5) } }
        let gIdxValues = (0 ..< k).map { Int32(($0 % 3 == 0) ? 1 : 0) }
        let blockVals = HFMultiBitUnpackCore.blockValues(for: bits)

        var qWords: [UInt32] = []
        for rowBlock in stride(from: 0, to: k, by: blockVals) {
            let blockWords = HFMultiBitUnpackCore.blockWords(for: bits)
            var colsWords = [[UInt32]]()
            for c in 0 ..< n {
                let colVals = (0 ..< blockVals).map { qTable[rowBlock + $0][c] }
                colsWords.append(try HFMultiBitUnpackCore.packBlock(colVals, bits: bits, order: .sequential))
            }
            for w in 0 ..< blockWords {
                for c in 0 ..< n { qWords.append(colsWords[c][w]) }
            }
        }
        let zWords = try zpRaw.flatMap { try Self.packVector($0, bits: bits, order: .sequential) }
        let packedRows = try HFMultiBitUnpackCore.packedLength(logicalLength: k, bits: bits)
        let packedCols = try HFMultiBitUnpackCore.packedLength(logicalLength: n, bits: bits)
        let cfg = HFMultiBitConfig(method: .gptq, bits: bits, groupSize: groupSize, symmetric: false, activationOrder: true)
        let out = try HFExternalQuantImporter.dequantizePackedMultiBit(
            qweight: MLXArray(qWords, [packedRows, n]),
            scales: MLXArray(scaleTable.flatMap { $0 }, [groups, n]),
            qzeros: MLXArray(zWords, [groups, packedCols]),
            gIdx: MLXArray(gIdxValues, [k]),
            config: cfg,
            dtype: .float32
        ).asArray(Float.self)
        let expected = (0 ..< k).map { r in
            let g = Int(gIdxValues[r])
            return (0 ..< n).map { c in (Float(qTable[r][c]) - Float(zpRaw[g][c] + 1)) * scaleTable[g][c] }
        }
        #expect(out == Self.transpose2D(expected, rows: k, cols: n))
    }

    @Test("Inverse column order stably reorders g_idx desc-act indices into monotonic group order")
    func inverseColumnOrderGrouping() throws {
        let gIdx: [Int32] = [1, 0, 2, 1, 0, 2]
        let perm = try HFMultiBitUnpackCore.inverseColumnOrder(gIdx: gIdx, numGroups: 3)
        #expect(perm == [1, 4, 0, 3, 2, 5])
        let reordered = perm.map { gIdx[$0] }
        #expect(reordered == [0, 0, 1, 1, 2, 2])
    }
}

extension HFMultiBitQuantTests {
    @Test("Signed zero-point two's-complement extension works for compressed-tensors 2/3/8-bit")
    func signedZeroPointCompressedTensors() throws {
        let (n, k, groupSize) = (4, 32, 16)
        let groups = k / groupSize
        let bits = 3
        let rawWeights = (0 ..< n).map { r in (0 ..< k).map { c in UInt8((r + c) & 0x7) } }
        let packed = try rawWeights.flatMap { try Self.packVector($0, bits: bits, order: .sequential) }
        let zpRaw: [[UInt8]] = [[0, 4], [7, 3], [5, 1], [6, 2]]
        let scales: [[Float]] = (0 ..< n).map { r in [0.25 * Float(r + 1), 0.5] }
        let cfg = HFMultiBitConfig(method: .compressedTensors, bits: bits, groupSize: groupSize, symmetric: false)
            .withZeroPointSigned(true)
        let out = try HFExternalQuantImporter.dequantizePackedMultiBit(
            qweight: MLXArray(packed, [n, 3]),
            scales: MLXArray(scales.flatMap { $0 }, [n, groups]),
            qzeros: MLXArray(zpRaw.flatMap { $0 }.map(Int32.init), [n, groups]),
            config: cfg,
            dtype: .float32
        ).asArray(Float.self)
        let expected = (0 ..< n).flatMap { r in
            (0 ..< k).map { c in
                let g = c / groupSize
                let zp = Float(HFMultiBitUnpackCore.signExtend(zpRaw[r][g], bits: bits))
                return (Float(rawWeights[r][c]) - zp) * scales[r][g]
            }
        }
        #expect(out == expected)
    }

    @Test("INT8 W8A8/W8A16 per-channel and per-tensor weight_scale match CPU reference")
    func int8PerChannelAndPerTensor() throws {
        let key = MLXRandom.key(1747)
        let raw = MLXRandom.randInt(low: -127, high: 127, [8, 16], key: key).asType(.int8)
        let weights = raw.asArray(Int8.self)

        let channelScales: [Float] = (0 ..< 8).map { Float($0 + 1) * 0.0625 }
        let channelOut = try HFExternalQuantImporter.dequantizeInt8Weight(
            weight: raw,
            weightScale: MLXArray(channelScales, [8, 1]),
            dtype: .float32
        ).asArray(Float.self)
        let channelRef = try HFMultiBitUnpackCore.dequantizeInt8Reference(
            weights: weights, scale: channelScales, rows: 8, cols: 16
        )
        #expect(channelOut == channelRef)

        let tensorScale: Float = 0.125
        let zpPerChannel: [Float] = (0 ..< 8).map { Float($0 - 3) }
        let tensorOut = try HFExternalQuantImporter.dequantizeInt8Weight(
            weight: raw,
            weightScale: MLXArray(tensorScale),
            weightZeroPoint: MLXArray(zpPerChannel, [8]),
            dtype: .float32
        ).asArray(Float.self)
        let tensorRef = try HFMultiBitUnpackCore.dequantizeInt8Reference(
            weights: weights, scale: [tensorScale], rows: 8, cols: 16, zeroPoint: zpPerChannel
        )
        #expect(tensorOut == tensorRef)
    }

    @Test("Malformed bit widths, non-divisible shapes, out-of-bounds g_idx, and non-finite scales are rejected")
    func malformedInputRejection() throws {
        #expect(throws: BasaltError.self) {
            try HFMultiBitUnpackCore.validateBits(5)
        }
        #expect(throws: BasaltError.self) {
            try HFMultiBitConfigParser.parse(quantizationConfig: ["quant_method": "gptq", "bits": 6])
        }
        #expect(throws: BasaltError.self) {
            try HFMultiBitUnpackCore.packedLength(logicalLength: 24, bits: 3)
        }
        #expect(throws: BasaltError.self) {
            try HFMultiBitUnpackCore.checkedProduct(Int.max, 2)
        }
        #expect(throws: BasaltError.self) {
            try HFMultiBitUnpackCore.validateGroupIndices([0, 2], inFeatures: 2, numGroups: 2)
        }
        #expect(throws: BasaltError.self) {
            try HFMultiBitUnpackCore.dequantizeInt8Reference(
                weights: [1, 2, 3, 4], scale: [Float.nan], rows: 2, cols: 2
            )
        }
        #expect(throws: BasaltError.self) {
            try HFExternalQuantImporter.dequantizeInt8Weight(
                weight: MLXArray([Int8](repeating: 1, count: 4), [2, 2]),
                weightScale: MLXArray([Float.infinity, 1.0], [2, 1]),
                dtype: .float32
            )
        }
        let cfg3 = HFMultiBitConfig(method: .gptq, bits: 3, groupSize: 32)
        #expect(throws: BasaltError.self) {
            try HFExternalQuantImporter.dequantizePackedMultiBit(
                qweight: MLXArray([UInt32](repeating: 0, count: 3 * 32), [3, 32]),
                scales: MLXArray([Float](repeating: 1.0, count: 32), [1, 32]),
                gIdx: MLXArray([Int32](repeating: 1, count: 32), [32]),
                config: cfg3,
                dtype: .float32
            )
        }
        #expect(throws: BasaltError.self) {
            try HFExternalQuantImporter.dequantizePackedMultiBit(
                qweight: MLXArray([UInt32](repeating: 0, count: 8), [2, 2, 2]),
                scales: MLXArray([Float](repeating: 1.0, count: 4), [2, 2]),
                config: cfg3,
                dtype: .float32
            )
        }
    }
}

extension HFMultiBitQuantTests {
    @Test("Config parser supports 2/3/4/8-bit GPTQ, AWQ, compressed-tensors, and AutoRound metadata")
    func multiBitConfigParserCoverage() throws {
        let gptq3 = try #require(try HFMultiBitConfigParser.parse(
            configData: Data(#"{"quantization_config":{"quant_method":"gptq","bits":3,"group_size":128,"sym":false,"desc_act":true}}"#.utf8)
        ))
        #expect(gptq3.method == .gptq && gptq3.bits == 3 && gptq3.activationOrder)
        let geo3 = try gptq3.geometry(outFeatures: 64, inFeatures: 128)
        #expect(geo3.qweightShape == [12, 64] && geo3.qzerosShape == [1, 6])

        let awq2 = try #require(try HFMultiBitConfigParser.parse(
            configData: Data(#"{"quantization_config":{"quant_method":"awq","bits":2,"group_size":64,"zero_point":true,"version":"gemm"}}"#.utf8)
        ))
        #expect(awq2.method == .awq && awq2.bits == 2 && awq2.packOrder == .awqOrder)
        let geo2 = try awq2.geometry(outFeatures: 64, inFeatures: 128)
        #expect(geo2.qweightShape == [128, 4] && geo2.qzerosShape == [2, 4])

        let ct8 = try #require(try HFMultiBitConfigParser.parse(
            configData: Data(#"{"quantization_config":{"quant_method":"compressed-tensors","format":"int-quantized","config_groups":{"g":{"weights":{"num_bits":8,"symmetric":true,"strategy":"channel"}}}}}"#.utf8)
        ))
        #expect(ct8.method == .compressedTensors && ct8.bits == 8 && ct8.groupSize == -1 && ct8.symmetric)

        let ar3 = try #require(try HFMultiBitConfigParser.parse(
            configData: Data(#"{"quantization_config":{"quant_method":"autoround","bits":3,"group_size":64,"sym":false,"packing_format":"auto_round:awq"}}"#.utf8)
        ))
        #expect(ar3.method == .autoRound && ar3.bits == 3 && ar3.packingAxis == .outputColumns)
    }

    @Test("Mixed Hy4.1-Flash groups cannot be decoded as one integer format", TrainingScratch())
    func mixedFlashGroups() throws {
        let dir = try TrainingScratch.make()
        let fp8: [String: Any] = ["type": "float", "num_bits": 8, "strategy": "block", "block_structure": [128, 128]]
        let int4: [String: Any] = ["type": "int", "num_bits": 4, "strategy": "group", "group_size": 128]
        let groups = ["draft_fp8_block_dfly": ["weights": fp8], "linear_fp8": ["weights": fp8], "moe_int4": ["weights": int4]]
        var quant: [String: Any] = ["quant_method": "compressed-tensors", "config_groups": groups, "format": "mixed-precision"]
        let json: [String: Any] = ["model_type": "hy_v4_flash", "quantization_config": quant]
        let data = try JSONSerialization.data(withJSONObject: json)
        try data.write(to: dir.appending(component: "config.json"))
        #expect(throws: BasaltError.self) { try HFExternalQuantParser.parse(configData: data) }
        #expect(throws: BasaltError.self) { try HFMultiBitConfigParser.parse(configData: data) }
        #expect(throws: BasaltError.self) { try UniversalSourceReader.detect(at: dir) }
        quant["format"] = nil
        #expect(throws: BasaltError.self) { try HFExternalQuantParser.parse(quantizationConfig: quant) }
        quant["config_groups"] = ["a": ["weights": int4], "b": ["weights": fp8]]
        #expect(throws: BasaltError.self) { try HFExternalQuantParser.parse(quantizationConfig: quant) }
        quant["config_groups"] = ["a": ["weights": int4], "b": ["weights": int4]]
        let homogeneous = try HFExternalQuantParser.parse(quantizationConfig: quant)
        #expect(homogeneous?.detectedFormatLabel == "hf:compressed-tensors:4:128")
    }

    @Test("Both integer parsers reject float-only, nested and incompatible compressed weight layouts")
    func incompatibleCompressedWeights() throws {
        let integer: [String: Any] = ["type": "int", "num_bits": 4, "strategy": "group", "group_size": 128]
        let float: [String: Any] = ["type": "float", "num_bits": 8]
        let a: [String: Any] = ["weights": integer]
        var invalid: [[String: Any]] = [
            ["a": ["weights": float]],
            ["a": ["weights": integer, "nested": ["weights": float]]],
            ["a": ["weights": integer, "config_groups": ["nested": ["weights": float]]]],
            ["a": a, "b": ["weights": integer, "format": "float-quantized"]],
        ]
        let changes: [String: Any] = [
            "num_bits": 8, "strategy": "channel", "group_size": 64, "symmetric": false,
            "block_structure": [128, 128], "zero_point_signed": true,
        ]
        for (key, value) in changes {
            var other = integer
            other[key] = value
            invalid.append(["a": a, "b": ["weights": other]])
        }
        for groups in invalid {
            let quant: [String: Any] = ["quant_method": "compressed-tensors", "config_groups": groups]
            #expect(throws: BasaltError.self) { try HFMultiBitConfigParser.parse(quantizationConfig: quant) }
            #expect(throws: BasaltError.self) { try HFExternalQuantParser.parse(quantizationConfig: quant) }
        }
        let config: [String: Any] = ["quant_method": "compressed-tensors", "config_groups": ["a": a, "b": a]]
        #expect(try HFExternalQuantParser.parse(quantizationConfig: config)?.detectedFormatLabel == "hf:compressed-tensors:4:128")
        var gptq = config
        gptq["format"] = "gptq"
        #expect(try HFMultiBitConfigParser.parse(quantizationConfig: gptq)?.layout.packingAxis == .inputRows)
    }

    @Test("Canonical directory export converts INT8 W8A8 compressed-tensors shards cleanly")
    func canonicalInt8DirectoryExport() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-1747-mb-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let (ctSrc, ctDst) = (root.appending(component: "ct-src"), root.appending(component: "ct-dst"))
        try FileManager.default.createDirectory(at: ctSrc, withIntermediateDirectories: true)
        let ctCfg: [String: Any] = [
            "model_type": "qwen3",
            "quantization_config": [
                "quant_method": "compressed-tensors",
                "format": "int-quantized",
                "config_groups": ["group_0": ["weights": ["num_bits": 8, "symmetric": true, "strategy": "channel"]]],
            ],
        ]
        try JSONSerialization.data(withJSONObject: ctCfg).write(to: ctSrc.appending(component: "config.json"))
        let key = MLXRandom.key(42)
        let wInt8 = MLXRandom.randInt(low: -100, high: 100, [8, 16], key: key).asType(.int8)
        let wScale = MLXArray((0 ..< 8).map { Float($0 + 1) * 0.125 }, [8, 1]).asType(.float32)
        try save(
            arrays: [
                "model.layers.0.mlp.up_proj.weight": wInt8,
                "model.layers.0.mlp.up_proj.weight_scale": wScale,
                "model.layers.0.mlp.up_proj.input_scale": MLXArray(Float(0.25)),
                "lm_head.weight": MLXArray([Float](repeating: 0.5, count: 16), [2, 8]).asType(.bfloat16),
            ],
            url: ctSrc.appending(component: "model.safetensors")
        )
        let summary = try HFExternalQuantImporter.exportCanonicalMultiBitDense(from: ctSrc, to: ctDst, dtype: .bfloat16)
        #expect(summary.outputTensors == 2 && summary.shards == 1)
        let exported = try loadArrays(url: ctDst.appending(component: "model.safetensors"))
        let denseW = try #require(exported["model.layers.0.mlp.up_proj.weight"])
        #expect(denseW.shape == [8, 16] && denseW.dtype == .bfloat16)
        #expect(exported["model.layers.0.mlp.up_proj.weight_scale"] == nil)
        #expect(exported["model.layers.0.mlp.up_proj.input_scale"] == nil)
        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: ctDst.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil)
    }
}

extension HFMultiBitQuantTests {
    @Test("Canonical directory export converts 3-bit GPTQ checkpoint with g_idx into dense BF16 shards")
    func canonicalGptq3BitDirectoryExport() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-1747-g3-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let (src, dst) = (root.appending(component: "src"), root.appending(component: "dst"))
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "qwen3",
            "quantization_config": ["quant_method": "gptq", "bits": 3, "group_size": 32, "sym": false, "desc_act": true],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: src.appending(component: "config.json"))
        let stem = "model.layers.0.self_attn.q_proj"
        let (k, n) = (32, 32)
        let qWords = [UInt32](repeating: 0x4924_9249, count: 3 * n)
        let zWords = [UInt32](repeating: 0x2492_4924, count: 3)
        let scales = MLXArray([Float](repeating: 0.25, count: n), [1, n]).asType(.float16)
        try save(
            arrays: [
                "\(stem).qweight": MLXArray(qWords, [3, n]).view(dtype: .int32),
                "\(stem).qzeros": MLXArray(zWords, [1, 3]).view(dtype: .int32),
                "\(stem).scales": scales,
                "\(stem).g_idx": MLXArray([Int32](repeating: 0, count: k), [k]),
            ],
            url: src.appending(component: "model.safetensors")
        )
        let summary = try HFExternalQuantImporter.exportCanonicalMultiBitDense(from: src, to: dst, dtype: .bfloat16)
        #expect(summary.outputTensors == 1 && summary.shards == 1)
        let exported = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let denseQ = try #require(exported["\(stem).weight"])
        #expect(denseQ.shape == [n, k] && denseQ.dtype == .bfloat16)
        #expect(exported["\(stem).qweight"] == nil && exported["\(stem).g_idx"] == nil)
        let outCfg = try #require(try JSONSerialization.jsonObject(with: Data(contentsOf: dst.appending(component: "config.json"))) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil)
    }

    @Test("AutoRound 2-bit AWQ layout dequantizes identically to AWQ 2-bit")
    func autoRoundTwoBitAWQParity() throws {
        let (k, n, groupSize) = (16, 16, 8)
        let groups = k / groupSize
        let qVals = (0 ..< k).map { r in (0 ..< n).map { c in UInt8((r + c * 2) & 0x3) } }
        let zVals = (0 ..< groups).map { g in (0 ..< n).map { c in UInt8((g + c) & 0x3) } }
        let scales = (0 ..< groups).map { g in (0 ..< n).map { _ in Float(g + 1) * 0.5 } }
        let qWords = try qVals.flatMap { try Self.packVector($0, bits: 2, order: .awqOrder) }
        let zWords = try zVals.flatMap { try Self.packVector($0, bits: 2, order: .awqOrder) }
        let awqCfg = HFMultiBitConfig(method: .awq, bits: 2, groupSize: groupSize)
        let arCfg = HFMultiBitConfig(
            method: .autoRound, bits: 2, groupSize: groupSize, symmetric: false,
            layout: HFInt4LayoutDescriptor.resolve(method: .autoRound, packingFormat: "auto_round:awq")
        )
        let awqOut = try HFExternalQuantImporter.dequantizePackedMultiBit(
            qweight: MLXArray(qWords, [k, 1]), scales: MLXArray(scales.flatMap { $0 }, [groups, n]),
            qzeros: MLXArray(zWords, [groups, 1]), config: awqCfg, dtype: .float32
        ).asArray(Float.self)
        let arOut = try HFExternalQuantImporter.dequantizePackedMultiBit(
            qweight: MLXArray(qWords, [k, 1]), scales: MLXArray(scales.flatMap { $0 }, [groups, n]),
            qzeros: MLXArray(zWords, [groups, 1]), config: arCfg, dtype: .float32
        ).asArray(Float.self)
        #expect(awqOut == arOut)
    }
}

extension HFMultiBitQuantTests {
    @Test("Compressed integer metadata cannot truncate, wrap, coerce or silently default invalid fields")
    func malformedCompressedScalars() throws {
        let valid: [String: Any] = ["type": "int", "num_bits": 4]
        let changes: [[String: Any]] = [
            ["num_bits": 4.5], ["num_bits": "4"], ["num_bits": true], ["num_bits": NSNull()],
            ["group_size": 128.25], ["group_size": false], ["symmetric": 1],
            ["zero_point_signed": 0], ["strategy": 1],
        ]
        for change in changes {
            let other = valid.merging(change) { _, value in value }
            let groups = ["a": ["weights": valid], "b": ["weights": other]]
            try Self.rejectCompressed(["config_groups": groups])
        }
        try Self.rejectCompressed(["bits": 8.5])
        try Self.rejectCompressed(["group_size": UInt64.max])
        try Self.rejectCompressed(["signed_zp": 1])
        try Self.rejectCompressed(["format": 7])
        try Self.rejectCompressed(["config_groups": ["a": ["weights": valid, "format": 7]]])
    }

    private static func rejectCompressed(_ fields: [String: Any]) throws {
        var config = fields
        config["quant_method"] = "compressed-tensors"
        let data = try JSONSerialization.data(withJSONObject: ["quantization_config": config])
        #expect(throws: BasaltError.self) { try HFMultiBitConfigParser.parse(configData: data) }
        #expect(throws: BasaltError.self) { try HFExternalQuantParser.parse(configData: data) }
    }

    @Test("Absent compressed fields use defaults and per-channel null group size stays valid")
    func compressedLayoutDefaults() throws {
        var config: [String: Any] = ["quant_method": "compressed-tensors"]
        #expect(try HFMultiBitConfigParser.parse(quantizationConfig: config)?.detectedFormatLabel == "hf:compressed-tensors:4:128")
        #expect(try HFExternalQuantParser.parse(quantizationConfig: config)?.detectedFormatLabel == "hf:compressed-tensors:4:128")
        let channel: [String: Any] = ["num_bits": 8.0, "strategy": "channel", "group_size": NSNull()]
        let omitted: [String: Any] = ["num_bits": 8, "strategy": "CHANNEL"]
        config["config_groups"] = ["a": ["weights": channel], "b": ["weights": NSNull()], "c": ["weights": omitted]]
        let mb = try #require(try HFMultiBitConfigParser.parse(quantizationConfig: config))
        #expect(mb.bits == 8 && mb.groupSize == -1 && mb.symmetric)
        #expect(try HFExternalQuantParser.parse(quantizationConfig: config) == .multiBit(mb))
    }
}

extension HFMultiBitQuantTests {
    @Test("Compressed INT4 export preserves the declared sign of zero points", TrainingScratch(), arguments: [false, true])
    func compressedZeroPointSign(_ signed: Bool) throws {
        let src = try TrainingScratch.make()
        let dst = try TrainingScratch.make()
        let weights: [String: Any] = [
            "type": "int", "num_bits": 4, "group_size": 8, "symmetric": false, "zero_point_signed": signed,
        ]
        let quant: [String: Any] = ["quant_method": "compressed-tensors", "config_groups": ["g": ["weights": weights]]]
        let config: [String: Any] = ["model_type": "qwen3", "quantization_config": quant]
        try JSONSerialization.data(withJSONObject: config).write(to: src.appending(component: "config.json"))
        let stem = "model.layers.0.mlp.up_proj"
        try save(
            arrays: [
                "\(stem).weight_packed": MLXArray([UInt32(0x7654_3210)], [1, 1]),
                "\(stem).weight_scale": MLXArray(Float(0.5)),
                "\(stem).weight_zero_point": MLXArray(Int32(15)),
            ],
            url: src.appending(component: "model.safetensors")
        )
        _ = try HFExternalQuantImporter.exportCanonicalDense(from: src, to: dst, dtype: .float32)
        let arrays = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let weight = try #require(arrays["\(stem).weight"])
        #expect(weight.shape == [1, 8])
        let zero = signed ? -1 : 15
        #expect(weight.asArray(Float.self) == (0 ..< 8).map { Float($0 - zero) * 0.5 })
    }
}

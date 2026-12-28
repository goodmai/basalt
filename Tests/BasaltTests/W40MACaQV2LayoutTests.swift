import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Wave 40 MACaQ-VQ v2 layouts, UInt64 checked packing ABI, manifest schema & consumer safety (#1798)", .serialized)
struct W40MACaQV2LayoutTests {
    private typealias Tensor = ModelInspector.Tensor
    private typealias JSONDict = [String: Any]

    private func tempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "w40-vq-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        return dir
    }

    private func writeConfig(macaq: JSONDict, in dir: URL) throws {
        let root: JSONDict = ["model_type": "qwen3", MACaQNativeLoader.configKey: macaq]
        try JSONSerialization.data(withJSONObject: root).write(to: dir.appending(component: "config.json"))
    }

    private func baseLayer(
        codebookSize: Int = 256,
        bits: Int = 4,
        groupSize: Int = 64,
        extras: JSONDict = [:]
    ) -> JSONDict {
        var obj: JSONDict = [
            "bits": bits,
            "group_size": groupSize,
            "mode": "affine",
            "hadamard_block": 64,
            "codebook_size": codebookSize,
        ]
        for (k, v) in extras { obj[k] = v }
        return obj
    }

    private func detMatrix(rows: Int, cols: Int, scale: Float = 0.4) -> MLXArray {
        let vals = (0 ..< rows * cols).map { i in sin(Float(i * 17 + 3) * 0.029) * scale }
        return MLXArray(vals, [rows, cols])
    }

    private func detCodebook(entries: Int, dim: Int, offset: Float = 0.0) -> MLXArray {
        let vals = (0 ..< entries * dim).map { i in cos(Float(i * 13 + 7) * 0.041) * 1.15 + offset }
        return MLXArray(vals, [entries, dim])
    }

    @Test("All 6 MACaQVQLayout cases report exact metadata, parseAlias, physicalWordsPerRow, physicalIndexBPW, and UInt64 checkedCodeBytes for K=64 and K=128")
    func layoutMathAndOverflow() throws {
        let expected: [(MACaQVQLayout, String, Int, Int, Int, Int, Int, Int, Double, Int, Double)] = [
            (.singleU16, "u16", 4, 1, 0, 16, 16, 8, 4.0, 16, 4.0),
            (.singleU8, "u8", 4, 1, 0, 8, 8, 4, 2.0, 8, 2.0),
            (.residual2x8, "r2", 4, 2, 0, 16, 16, 8, 4.0, 16, 4.0),
            (.dim2U8, "d2", 2, 1, 0, 8, 8, 8, 4.0, 16, 4.0),
            (.sign4U8, "s8", 4, 1, 4, 8, 12, 6, 3.0, 12, 3.0),
            (.sign4U9, "s9", 4, 1, 4, 9, 13, 7, 3.5, 13, 3.25),
        ]
        #expect(MACaQVQLayout.allCases.count == 6)
        for row in expected {
            let layout = row.0
            #expect(MACaQVQLayout.parseAlias(layout.rawValue) == layout)
            #expect(MACaQVQLayout.parseAlias(row.1) == layout)
            #expect(MACaQVQLayout.parseAlias("  \(row.1.uppercased()) ") == layout)
            #expect(layout.vectorDim == row.2)
            #expect(layout.numCodebooks == row.3)
            #expect(layout.signBits == row.4)
            #expect(layout.isSigned == (row.4 > 0))
            #expect(layout.magnitudeBits == row.5)
            #expect(layout.bitsPerCodeWord == row.6)
            #expect(try layout.physicalWordsPerRow(columns: 64) == row.7)
            #expect(abs(try layout.physicalIndexBPW(columns: 64) - row.8) < 1e-12)
            #expect(try layout.physicalWordsPerRow(columns: 128) == row.9)
            #expect(abs(try layout.physicalIndexBPW(columns: 128) - row.10) < 1e-12)
            #expect(try layout.checkedCodeBytes(leadingShape: [32], columns: 64) == UInt64(32 * row.7 * 4))
            #expect(try layout.checkedCodeBytes(leadingShape: [4, 32], columns: 128) == UInt64(4 * 32 * row.9 * 4))
        }
        #expect(try MACaQVQLayout.sign4U9.physicalWordsPerRow(columns: 64) == 7)
        #expect(abs(try MACaQVQLayout.sign4U9.physicalIndexBPW(columns: 64) - 3.5) < 1e-12)
        #expect(MACaQVQLayout.parseAlias("rvq_2x8") == nil)
        #expect(MACaQVQLayout.parseAlias("sign4") == nil)
        #expect(throws: BasaltError.self) { _ = try MACaQVQLayout.singleU8.physicalWordsPerRow(columns: 0) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQLayout.singleU8.physicalWordsPerRow(columns: 62) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQLayout.dim2U8.physicalWordsPerRow(columns: 63) }
        #expect(throws: BasaltError.self) { _ = try MACaQVQLayout.singleU16.checkedCodeBytes(leadingShape: [0], columns: 64) }
        #expect(throws: BasaltError.self) {
            _ = try MACaQVQLayout.singleU16.checkedCodeBytes(leadingShape: [Int(Int32.max), Int(Int32.max)], columns: 64)
        }
    }

    @Test("single_u16, single_u8, residual_2x8, and dim2_u8 pack/unpack LSB-first exactly, enforce zero tail bits, and preserve v1 single_u16 parity")
    func packUnpackRoundtripsAndTailValidation() throws {
        let u8Indices = MLXArray([UInt8(0x12), 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0], [1, 8])
        let u8Packed = try VectorCodebookV2Codec.pack(u8Indices, layout: .singleU8, columns: 32)
        eval(u8Packed)
        #expect(u8Packed.dtype == .uint32 && u8Packed.shape == [1, 2])
        #expect(u8Packed.asArray(UInt32.self) == [0x7856_3412, 0xF0DE_BC9A])
        let u8Unpacked = try VectorCodebookV2Codec.unpack(u8Packed, layout: .singleU8, columns: 32)
        #expect(u8Unpacked.dtype == .uint8 && u8Unpacked.asArray(UInt8.self) == u8Indices.asArray(UInt8.self))

        let d2Packed = try VectorCodebookV2Codec.pack(u8Indices, layout: .dim2U8, columns: 16)
        eval(d2Packed)
        #expect(d2Packed.asArray(UInt32.self) == [0x7856_3412, 0xF0DE_BC9A])
        #expect(try VectorCodebookV2Codec.unpack(d2Packed, layout: .dim2U8, columns: 16).asArray(UInt8.self) == u8Indices.asArray(UInt8.self))

        let c0: [UInt16] = [0x11, 0x22, 0x33, 0x44]
        let c1: [UInt16] = [0xAA, 0xBB, 0xCC, 0xDD]
        let r2Words = MLXArray(zip(c0, c1).map { $0 | ($1 << 8) }, [1, 4])
        let r2Packed = try VectorCodebookV2Codec.pack(r2Words, layout: .residual2x8, columns: 16)
        eval(r2Packed)
        #expect(r2Packed.asArray(UInt32.self) == [0xBB22_AA11, 0xDD44_CC33])
        let r2Unpacked = try VectorCodebookV2Codec.unpack(r2Packed, layout: .residual2x8, columns: 16)
        #expect(r2Unpacked.asArray(UInt16.self) == r2Words.asArray(UInt16.self))

        let v1Ref = VectorCodebookMetal.packCodes(r2Words)
        let v2U16 = try VectorCodebookV2Codec.pack(r2Words, layout: .singleU16, columns: 16)
        eval(v1Ref, v2U16)
        #expect(v2U16.asArray(UInt32.self) == v1Ref.asArray(UInt32.self))

        let tailIdx = MLXArray([UInt8(0x01), 0x02, 0x03], [1, 3])
        let tailPacked = try VectorCodebookV2Codec.pack(tailIdx, layout: .singleU8, columns: 12)
        eval(tailPacked)
        #expect(tailPacked.asArray(UInt32.self) == [0x0003_0201])
        #expect(try VectorCodebookV2Codec.unpack(tailPacked, layout: .singleU8, columns: 12).asArray(UInt8.self) == [0x01, 0x02, 0x03])
        let dirtyTail = MLXArray([UInt32(0x0103_0201)], [1, 1])
        #expect(throws: BasaltError.self) { _ = try VectorCodebookV2Codec.unpack(dirtyTail, layout: .singleU8, columns: 12) }
        #expect(throws: BasaltError.self) { _ = try VectorCodebookV2Codec.pack(MLXArray([UInt16(256), 0, 0, 0], [1, 4]), layout: .singleU8, columns: 16) }
        #expect(throws: BasaltError.self) { _ = try VectorCodebookV2Codec.unpack(r2Words, layout: .singleU16, columns: 16) }
    }

    @Test("residual_2x8 sums cb[0, c0] + cb[1, c1] BEFORE multiplying by group scale, and rejects missing 2nd residual table")
    func residualSumBeforeScaleAndMissingTableRejection() throws {
        var cb0 = [Float](repeating: 0, count: 256 * 4)
        var cb1 = [Float](repeating: 0, count: 256 * 4)
        for lane in 0 ..< 4 {
            cb0[3 * 4 + lane] = Float(lane + 1)
            cb1[7 * 4 + lane] = Float((lane + 1) * 10)
        }
        let codebook = stacked([MLXArray(cb0, [256, 4]), MLXArray(cb1, [256, 4])], axis: 0)
        let code16 = UInt16(3) | (UInt16(7) << 8)
        let indices = MLXArray([UInt16](repeating: code16, count: 16), [1, 16])
        let packed = try VectorCodebookV2Codec.pack(indices, layout: .residual2x8, columns: 64)
        let scales = MLXArray([Float(2.5)], [1, 1])
        let weights = VectorCodebookV2Weights(
            codes: packed, scales: scales, codebook: codebook,
            groupSize: 64, columns: 64, layout: .residual2x8)
        let deq = try VectorCodebookV2Codec.dequantize(weights, dtype: .float32)
        eval(deq)
        let vals = deq.asArray(Float.self)
        #expect(vals.count == 64)
        for v in 0 ..< 16 {
            for lane in 0 ..< 4 {
                let expected = (Float(lane + 1) + Float((lane + 1) * 10)) * 2.5
                #expect(abs(vals[v * 4 + lane] - expected) < 1e-5)
            }
        }

        for badShape in [[256, 4], [1, 256, 4]] {
            let badCB = MLXArray.zeros(badShape, dtype: .float32)
            let badW = VectorCodebookV2Weights(
                codes: packed, scales: scales, codebook: badCB,
                groupSize: 64, columns: 64, layout: .residual2x8)
            #expect(throws: BasaltError.self) { _ = try VectorCodebookV2Codec.dequantize(badW, dtype: .float32) }
            #expect(throws: BasaltError.self) {
                _ = try VectorCodebookV2Codec.quantize(MLXArray.zeros([1, 64], dtype: .float32), codebook: badCB, groupSize: 64, layout: .residual2x8)
            }
        }
        let moeBadCB = MLXArray.zeros([2, 1, 256, 4], dtype: .float32)
        let moeBadW = VectorCodebookV2Weights(
            codes: stacked([packed, packed], axis: 0), scales: stacked([scales, scales], axis: 0),
            codebook: moeBadCB, groupSize: 64, columns: 64, layout: .residual2x8)
        #expect(throws: BasaltError.self) { _ = try VectorCodebookV2Codec.dequantize(moeBadW, dtype: .float32) }
    }
}

extension W40MACaQV2LayoutTests {
    @Test("Quantize and dequantize roundtrip cleanly across single_u16, single_u8, residual_2x8, dim2_u8, sign4_u8, and sign4_u9 for dense 2D and MoE 3D")
    func quantizeDequantizeDenseAndMoE() throws {
        for cols in [64, 128] {
            let wDense = detMatrix(rows: 8, cols: cols)
            let wMoE = stacked([detMatrix(rows: 4, cols: cols, scale: 0.35), detMatrix(rows: 4, cols: cols, scale: 0.45)], axis: 0)
            let specs: [(MACaQVQLayout, MLXArray, MLXArray)] = [
                (.singleU16, detCodebook(entries: 64, dim: 4), stacked([detCodebook(entries: 64, dim: 4), detCodebook(entries: 64, dim: 4, offset: 0.1)], axis: 0)),
                (.singleU8, detCodebook(entries: 256, dim: 4), stacked([detCodebook(entries: 256, dim: 4), detCodebook(entries: 256, dim: 4, offset: 0.1)], axis: 0)),
                (.dim2U8, detCodebook(entries: 256, dim: 2), stacked([detCodebook(entries: 256, dim: 2), detCodebook(entries: 256, dim: 2, offset: 0.1)], axis: 0)),
                (.residual2x8,
                 stacked([detCodebook(entries: 256, dim: 4), detCodebook(entries: 256, dim: 4, offset: 0.05) * 0.25], axis: 0),
                 stacked([
                     stacked([detCodebook(entries: 256, dim: 4), detCodebook(entries: 256, dim: 4, offset: 0.05) * 0.25], axis: 0),
                     stacked([detCodebook(entries: 256, dim: 4, offset: 0.1), detCodebook(entries: 256, dim: 4, offset: -0.05) * 0.25], axis: 0),
                 ], axis: 0)),
                (.sign4U8, abs(detCodebook(entries: 256, dim: 4)), stacked([abs(detCodebook(entries: 256, dim: 4)), abs(detCodebook(entries: 256, dim: 4, offset: 0.1))], axis: 0)),
                (.sign4U9, abs(detCodebook(entries: 512, dim: 4)), stacked([abs(detCodebook(entries: 512, dim: 4)), abs(detCodebook(entries: 512, dim: 4, offset: 0.1))], axis: 0)),
            ]
            for (layout, sharedCB, perExpertCB) in specs {
                let expectedWords = try layout.physicalWordsPerRow(columns: cols)
                let qDense = try VectorCodebookV2Codec.quantize(wDense, codebook: sharedCB, groupSize: 64, layout: layout)
                #expect(qDense.codes.shape == [8, expectedWords] && qDense.scales.shape == [8, cols / 64])
                let deqDense = try VectorCodebookV2Codec.dequantize(qDense, dtype: .float32)
                eval(deqDense)
                #expect(deqDense.shape == [8, cols] && deqDense.asArray(Float.self).allSatisfy { $0.isFinite })
                let unpacked = try VectorCodebookV2Codec.unpack(qDense.codes, layout: layout, columns: cols)
                let repacked = try VectorCodebookV2Codec.pack(unpacked, layout: layout, columns: cols)
                eval(repacked, qDense.codes)
                #expect(repacked.asArray(UInt32.self) == qDense.codes.asArray(UInt32.self))

                for cb in [sharedCB, perExpertCB] {
                    let qMoE = try VectorCodebookV2Codec.quantize(wMoE, codebook: cb, groupSize: 64, layout: layout)
                    let deqMoE = try VectorCodebookV2Codec.dequantize(qMoE, dtype: .float32)
                    eval(deqMoE)
                    #expect(qMoE.codes.shape == [2, 4, expectedWords] && deqMoE.shape == [2, 4, cols])
                }
            }
        }
    }

    @Test("Manifest precedence inherits top-level vq_layout, fails closed on conflict, enforces vq_sign_bits==4 iff signed, and rejects unknown VQ tags")
    func manifestPrecedenceAndRejections() throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let inherited: JSONDict = [
            "version": 1, "alpha": 0.75, "vq_layout": "sign4_u9", "vq_sign_bits": 4,
            "modules": ["layer": baseLayer(codebookSize: 512)],
        ]
        try writeConfig(macaq: inherited, in: dir)
        let loaded = try #require(try MACaQNativeLoader.manifest(in: dir))
        #expect(loaded.vqLayout == .sign4U9)
        #expect(loaded.modules["layer"]?.resolvedVQLayout == .sign4U9)
        #expect(loaded.modules["layer"]?.vqSignBits == 4)
        #expect(try UniversalSourceReader.detect(at: dir).format == "macaq-vq:sign4_u9:64")

        let agreeing: JSONDict = [
            "version": 1, "alpha": 0.75, "vq_layout": "residual_2x8", "num_codebooks": 2,
            "modules": ["layer": baseLayer(codebookSize: 256, extras: ["vq_layout": "residual_2x8", "num_codebooks": 2])],
        ]
        try writeConfig(macaq: agreeing, in: dir)
        #expect(try MACaQNativeLoader.manifest(in: dir)?.modules["layer"]?.resolvedVQLayout == .residual2x8)

        let untagged: JSONDict = ["version": 1, "alpha": 0.75, "modules": ["layer": baseLayer(codebookSize: 256)]]
        try writeConfig(macaq: untagged, in: dir)
        #expect(try MACaQNativeLoader.manifest(in: dir)?.modules["layer"]?.resolvedVQLayout == .singleU16)

        let badManifests: [JSONDict] = [
            ["version": 1, "alpha": 0.75, "vq_layout": "single_u8",
             "modules": ["layer": baseLayer(extras: ["vq_layout": "residual_2x8"])]],
            ["version": 1, "alpha": 0.75, "vq_layout": "sign4_u8",
             "modules": ["layer": baseLayer(codebookSize: 256)]],
            ["version": 1, "alpha": 0.75, "vq_layout": "sign4_u8", "vq_sign_bits": 2,
             "modules": ["layer": baseLayer(codebookSize: 256)]],
            ["version": 1, "alpha": 0.75, "vq_layout": "single_u8", "vq_sign_bits": 4,
             "modules": ["layer": baseLayer(codebookSize: 256)]],
            ["version": 1, "alpha": 0.75,
             "modules": ["layer": baseLayer(extras: ["vq_layout": "dim2_u8", "vq_sign_bits": 4])]],
            ["version": 1, "alpha": 0.75,
             "modules": ["layer": baseLayer(extras: ["vq_layout": "dim2_u8", "vector_dim": 4])]],
            ["version": 1, "alpha": 0.75,
             "modules": ["layer": baseLayer(extras: ["vq_layout": "residual_2x8", "num_codebooks": 1])]],
            ["version": 1, "alpha": 0.75, "vq_extra": true,
             "modules": ["layer": baseLayer()]],
            ["version": 1, "alpha": 0.75,
             "modules": ["layer": baseLayer(extras: ["codebook_tables": 2])]],
            ["version": 1, "alpha": 0.75, "vq_layout": "sign4_u9", "vq_sign_bits": 4,
             "modules": ["layer": baseLayer(codebookSize: 256)]],
        ]
        for bad in badManifests {
            try writeConfig(macaq: bad, in: dir)
            #expect(throws: BasaltError.self) { _ = try MACaQNativeLoader.manifest(in: dir) }
            #expect(throws: BasaltError.self) { _ = try UniversalSourceReader.detect(at: dir) }
        }
    }

    @Test("MACaQV1Codebook.Storage validates UInt64 code bytes, scales-derived K, residual 2-table shape, and sign4_u9 K=64 (7 words)")
    func storageVerificationAcrossV2Layouts() throws {
        var r2Spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        r2Spec.codebookSize = 256
        r2Spec.vqLayout = .residual2x8
        r2Spec.numCodebooks = 2
        let r2Tensors: [String: Tensor] = [
            "layer.weight": Tensor(dtype: "U32", shape: [32, 8], end: 1024),
            "layer.scales": Tensor(dtype: "BF16", shape: [32, 1], end: 64),
            "layer.codebook": Tensor(dtype: "BF16", shape: [2, 256, 4], end: 4096),
            "layer.pre_scale": Tensor(dtype: "F16", shape: [64], end: 128),
        ]
        let r2BPW = try MACaQV1Codebook.bitsPerWeight(["layer": r2Spec], tensors: r2Tensors)
        #expect(abs(r2BPW - (5312.0 * 8.0 / 2048.0)) < 1e-12)

        var missingSecond = r2Tensors
        missingSecond["layer.codebook"] = Tensor(dtype: "BF16", shape: [256, 4], end: 2048)
        #expect(throws: BasaltError.self) { _ = try MACaQV1Codebook.bitsPerWeight(["layer": r2Spec], tensors: missingSecond) }
        missingSecond["layer.codebook"] = Tensor(dtype: "BF16", shape: [1, 256, 4], end: 2048)
        #expect(throws: BasaltError.self) { _ = try MACaQV1Codebook.bitsPerWeight(["layer": r2Spec], tensors: missingSecond) }

        var s9Spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        s9Spec.codebookSize = 512
        s9Spec.vqLayout = .sign4U9
        s9Spec.vqSignBits = 4
        let s9Tensors: [String: Tensor] = [
            "layer.weight": Tensor(dtype: "U32", shape: [32, 7], end: 896),
            "layer.scales": Tensor(dtype: "BF16", shape: [32, 1], end: 64),
            "layer.codebook": Tensor(dtype: "BF16", shape: [512, 4], end: 4096),
            "layer.pre_scale": Tensor(dtype: "F16", shape: [64], end: 128),
        ]
        let s9BPW = try MACaQV1Codebook.bitsPerWeight(["layer": s9Spec], tensors: s9Tensors)
        #expect(abs(s9BPW - (5184.0 * 8.0 / 2048.0)) < 1e-12)

        var wrongWords = s9Tensors
        wrongWords["layer.weight"] = Tensor(dtype: "U32", shape: [32, 8], end: 1024)
        #expect(throws: BasaltError.self) { _ = try MACaQV1Codebook.bitsPerWeight(["layer": s9Spec], tensors: wrongWords) }
    }
}

extension W40MACaQV2LayoutTests {
    @Test("MACaQQuantizedLinear, MACaQSwitchLinear, and UniversalSourceReader decode v2 VQ layouts strictly through V2 codec, never v1")
    func consumerLayersAndUniversalDecodeV2() throws {
        let cols = 64
        let rows = 16
        let w = detMatrix(rows: rows, cols: cols)
        let pre = MLXArray.ones([cols], dtype: .float32)

        let r2CB = stacked([detCodebook(entries: 256, dim: 4), detCodebook(entries: 256, dim: 4, offset: 0.05) * 0.25], axis: 0)
        let r2Q = try VectorCodebookV2Codec.quantize(w, codebook: r2CB, groupSize: 64, layout: .residual2x8)
        let r2Expected = MACaQMath.rotateBlocks(try VectorCodebookV2Codec.dequantize(r2Q, dtype: .float32), blockSize: 64)
        var r2Spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        r2Spec.codebookSize = 256
        r2Spec.vqLayout = .residual2x8
        r2Spec.numCodebooks = 2
        let linR2 = MACaQQuantizedLinear(
            packed: MACaQPackedWeights(weight: r2Q.codes, scales: r2Q.scales, codebook: r2Q.codebook),
            bias: nil, preScale: pre, spec: r2Spec)
        #expect(linR2.vqLayout == .residual2x8 && linR2.shape == (rows, cols))
        let gotR2 = linR2.unrotatedDenseWeight()
        eval(gotR2, r2Expected)
        #expect(abs(gotR2 - r2Expected).max().item(Float.self) < 1e-4)

        let u8CB = detCodebook(entries: 256, dim: 4)
        let u8Q = try VectorCodebookV2Codec.quantize(w, codebook: u8CB, groupSize: 64, layout: .singleU8)
        var u8Spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        u8Spec.codebookSize = 256
        u8Spec.vqLayout = .singleU8
        let linU8 = MACaQQuantizedLinear(
            packed: MACaQPackedWeights(weight: u8Q.codes, scales: u8Q.scales, codebook: u8Q.codebook),
            bias: nil, preScale: pre, spec: u8Spec)
        #expect(linU8.vqLayout == .singleU8 && linU8.shape == (rows, cols))
        let u8Expected = MACaQMath.rotateBlocks(try VectorCodebookV2Codec.dequantize(u8Q, dtype: .float32), blockSize: 64)
        let gotU8 = linU8.unrotatedDenseWeight()
        eval(gotU8, u8Expected)
        #expect(abs(gotU8 - u8Expected).max().item(Float.self) < 1e-4)

        let swR2 = MACaQSwitchLinear(
            geometry: MACaQSwitchGeometry(experts: 2, outputs: rows, inputs: cols),
            packed: MACaQPackedWeights(
                weight: stacked([r2Q.codes, r2Q.codes], axis: 0),
                scales: stacked([r2Q.scales, r2Q.scales], axis: 0),
                codebook: r2Q.codebook),
            bias: nil, preScale: pre, spec: r2Spec)
        let decoded = try #require(try UniversalSourceReader.decodeMACaQSwitchChecked(swR2, prefix: "sw.", dtype: .float32))
        let swW = try #require(decoded["sw.weight"])
        eval(swW)
        #expect(swW.shape == [2, rows, cols])
        #expect(abs(swW[0] - r2Expected).max().item(Float.self) < 1e-4)

        let badSw = MACaQSwitchLinear(
            geometry: MACaQSwitchGeometry(experts: 2, outputs: rows, inputs: cols),
            packed: MACaQPackedWeights(
                weight: stacked([r2Q.codes, r2Q.codes], axis: 0),
                scales: stacked([r2Q.scales, r2Q.scales], axis: 0),
                codebook: detCodebook(entries: 256, dim: 4)),
            bias: nil, preScale: pre, spec: r2Spec)
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.decodeMACaQSwitchChecked(badSw, prefix: "sw.", dtype: .float32)
        }
    }

    private func expectConfigInvalid(_ body: () throws -> Void) {
        do {
            try body()
            Issue.record("Expected BasaltError.modelConfigurationInvalid")
        } catch BasaltError.modelConfigurationInvalid {
            return
        } catch {
            Issue.record("Expected BasaltError.modelConfigurationInvalid, got \(error)")
        }
    }

    @Test("ExternalMACaQLoader explicitly fails closed on VQ metadata and codebook tensors")
    func externalLoaderRejectsV2() throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let badExternalConfig: JSONDict = [
            "model_type": "qwen3",
            "macaq": [
                "format": HermitdaveMACaQManifest.formatIdentifier,
                "format_version": 1,
                "block": 32,
                "vq_layout": "single_u8",
                "modules": ["layers.0.mlp.down_proj": ["block": 32, "has_t": false, "rotate": true]],
            ],
        ]
        try JSONSerialization.data(withJSONObject: badExternalConfig).write(to: dir.appending(component: "config.json"))
        expectConfigInvalid { _ = try ExternalMACaQLoader.detectFormat(in: dir) }
        try FileManager.default.removeItem(at: dir.appending(component: "config.json"))

        let badDiffusersManifest: JSONDict = [
            "format": HuaweiDiffusersMACaQManifest.formatIdentifier,
            "format_version": 1,
            "transformer_class": HuaweiDiffusersTransformerClass.zImage.rawValue,
            "config_sha256": String(repeating: "a", count: 64),
            "vq_layout": "residual_2x8",
            "layers": ["blk.0": ["in_features": 32, "out_features": 16, "bias": false, "svd_rank": 0]],
        ]
        try JSONSerialization.data(withJSONObject: badDiffusersManifest)
            .write(to: dir.appending(component: HuaweiDiffusersMACaQManifest.manifestFileName))
        expectConfigInvalid { _ = try ExternalMACaQLoader.detectFormat(in: dir) }

        let hermManifest = HermitdaveMACaQManifest(modules: ["layers.0.proj": .init(block: 32, hasT: false, rotate: true)])
        let hermTensors: [String: MLXArray] = [
            "layers.0.proj.weight": MLXArray.zeros([16, 4], dtype: .uint32),
            "layers.0.proj.scales": MLXArray.zeros([16, 1], dtype: .uint8),
            "layers.0.proj.codebook": MLXArray.zeros([256, 4], dtype: .bfloat16),
        ]
        expectConfigInvalid { _ = try ExternalMACaQLoader.remapHermitdaveTensors(hermTensors, manifest: hermManifest) }
        expectConfigInvalid {
            _ = try ExternalMACaQLoader.makeHermitdaveLinear(
                modulePath: "layers.0.proj", spec: .init(block: 32, hasT: false, rotate: true), tensors: hermTensors)
        }
        let diffSpec = HuaweiDiffusersLayerSpec(inFeatures: 32, outFeatures: 16, bias: false, svdRank: 0, blockSize: 32)
        let diffTensors: [String: MLXArray] = [
            "blk.0.W_packed": MLXArray.zeros([16, 16], dtype: .uint8),
            "blk.0.W_scales": MLXArray.zeros([16, 1], dtype: .uint8),
            "blk.0.pre_scale": MLXArray.ones([32], dtype: .bfloat16),
            "blk.0.B_inv_T": MLXArray.eye(32, dtype: .float32),
            "blk.0.codebook": MLXArray.zeros([2, 256, 4], dtype: .bfloat16),
        ]
        expectConfigInvalid {
            _ = try ExternalMACaQLoader.makeDiffusersLinear(layerPath: "blk.0", spec: diffSpec, tensors: diffTensors)
        }
    }
}

extension W40MACaQV2LayoutTests {
    @Test("MACaQStreamedSwitchLinear and ExpertPlan explicitly fail closed on v2 VQ layouts instead of routing through v1")
    func streamedSwitchRejectsV2() throws {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        try MACaQStreamedSwitchLinear.validateStreamedLayout(.singleU16, path: "moe.gate")
        for v2Layout in MACaQVQLayout.allCases where v2Layout != .singleU16 {
            expectConfigInvalid {
                try MACaQStreamedSwitchLinear.validateStreamedLayout(v2Layout, path: "moe.gate")
            }
        }

        let moe = try TinyModel.make(.qwen3Moe)
        let switchPath = try #require(moe.namedModules().first(where: { $0.1 is SwitchLinear })?.0)
        var v2Spec = MACaQLayerSpec(bits: 4, groupSize: 32, mode: .affine, hadamardBlock: 32)
        v2Spec.codebookSize = 256
        v2Spec.vqLayout = .residual2x8
        v2Spec.numCodebooks = 2
        try MACaQNativeLoader.install([switchPath: v2Spec], in: moe)
        let installed = try #require(moe.namedModules().first(where: { $0.0 == switchPath })?.1 as? MACaQSwitchLinear)
        #expect(installed.vqLayout == .residual2x8 && installed.codebook?.shape == [2, 256, 4])

        let shardURL = dir.appending(component: "moe.safetensors")
        try save(arrays: Dictionary(uniqueKeysWithValues: moe.parameters().flattened()), url: shardURL)
        let shard = try SafetensorsShard(url: shardURL)
        expectConfigInvalid { _ = try ExpertPlan(model: moe, shards: [shard], quantization: nil) }
    }
}

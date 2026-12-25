import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("BitNet b1.58 HF safetensors and HQQ importer plus data-free Lp solver (#1751)")
struct BitNetAndHQQQuantTests {
    @Test("BitNet b1.58 2-bit ternary pack, unpack, and dequantize match microsoft/bitnet-b1.58-2B-4T lane layout")
    func bitNetTernaryRoundTripAndScales() throws {
        let rows = 8
        let cols = 5
        var ternary = [Int8]()
        ternary.reserveCapacity(rows * cols)
        for idx in 0 ..< (rows * cols) {
            ternary.append(Int8((idx * 7 + 1) % 3) - 1)
        }
        let packed = try BitNetPackingCore.pack(ternary: ternary, rows: rows, cols: cols)
        #expect(packed.count == 2 * cols)
        let unpacked = try BitNetPackingCore.unpack(packed: packed, packedRows: 2, cols: cols)
        #expect(unpacked == ternary)

        let scalarDeq = try BitNetPackingCore.dequantize(packed: packed, packedRows: 2, cols: cols, weightScale: [0.5])
        #expect(scalarDeq == ternary.map { Float($0) * 0.5 })

        let rowScales: [Float] = (0 ..< rows).map { Float($0 + 1) * 0.25 }
        let rowDeq = try BitNetPackingCore.dequantize(packed: packed, packedRows: 2, cols: cols, weightScale: rowScales)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                #expect(rowDeq[r * cols + c] == Float(ternary[r * cols + c]) * rowScales[r])
            }
        }

        let colScales: [Float] = (0 ..< cols).map { Float($0 + 2) * 0.125 }
        let colDeq = try BitNetPackingCore.dequantize(packed: packed, packedRows: 2, cols: cols, weightScale: colScales)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                #expect(colDeq[r * cols + c] == Float(ternary[r * cols + c]) * colScales[c])
            }
        }
    }

    @Test("BitNet b1.58 rejects reserved code 3 and invalid shapes or weight scales")
    func bitNetRejectsInvalidCodeAndShapes() {
        #expect(throws: BasaltError.self) {
            try BitNetPackingCore.unpack(packed: [0b11_01_00_10], packedRows: 1, cols: 1)
        }
        #expect(throws: BasaltError.self) {
            try BitNetPackingCore.unpack(packed: [0, 1], packedRows: 1, cols: 1)
        }
        #expect(throws: BasaltError.self) {
            try BitNetPackingCore.pack(ternary: [1, 0, -1], rows: 3, cols: 1)
        }
        #expect(throws: BasaltError.self) {
            try BitNetPackingCore.pack(ternary: [2, 0, 0, 0], rows: 4, cols: 1)
        }
        #expect(throws: BasaltError.self) {
            try BitNetPackingCore.dequantize(packed: [0b01_01_01_01], packedRows: 1, cols: 1, weightScale: [1.0, 2.0])
        }
    }

    @Test("HQQ BitPack round-trips 1, 2, 3, 4, and 8-bit packed codes and rejects out-of-range values", arguments: [1, 2, 3, 4, 8])
    func hqqBitPackRoundTrip(bits: Int) throws {
        let count = 37
        let modulus = 1 << bits
        let codes: [UInt8] = (0 ..< count).map { UInt8(($0 * 5 + 3) % modulus) }
        if bits == 3 {
            let packed = try HQQBitPackCore.pack3BitUInt32(codes: codes)
            #expect(packed.count == 4)
            let unpacked = try HQQBitPackCore.unpack3BitUInt32(packed: packed, count: count)
            #expect(unpacked == codes)
            #expect(throws: BasaltError.self) {
                try HQQBitPackCore.pack3BitUInt32(codes: [8])
            }
        } else {
            let packed = try HQQBitPackCore.packUInt8(codes: codes, bits: bits)
            let unpacked = try HQQBitPackCore.unpackUInt8(packed: packed, bits: bits, count: count)
            #expect(unpacked == codes)
            if bits < 8 {
                let overflow = UInt8(modulus)
                #expect(throws: BasaltError.self) {
                    try HQQBitPackCore.packUInt8(codes: [overflow], bits: bits)
                }
            }
        }
    }

    @Test("HQQ dequantize supports axis 0 and axis 1 with inverse and multiplicative scales")
    func hqqDequantizeAxesAndScaleModes() throws {
        let codes: [UInt8] = [0, 1, 2, 3, 4, 5, 6, 7]
        let cfgAxis1 = HFHQQConfig(bits: 3, groupSize: 4, axis: 1, inverseScale: true)
        let out1 = try HQQBitPackCore.dequantize(
            codes: codes, scale: [2.0, 4.0], zero: [1.0, 5.0], config: cfgAxis1, rows: 2, cols: 4
        )
        let expected1: [Float] = [
            -0.5, 0.0, 0.5, 1.0,
            -0.25, 0.0, 0.25, 0.5,
        ]
        #expect(out1 == expected1)

        let cfgAxis0 = HFHQQConfig(bits: 3, groupSize: 2, axis: 0, inverseScale: false)
        let out0 = try HQQBitPackCore.dequantize(
            codes: codes, scale: [0.5, 1.0, 2.0, 0.25], zero: [0.0, 1.0, 2.0, 3.0], config: cfgAxis0, rows: 2, cols: 4
        )
        let expected0: [Float] = [
            0.0, 0.0, 0.0, 0.0,
            2.0, 4.0, 8.0, 1.0,
        ]
        #expect(out0 == expected0)
    }

    @Test("HQQ data-free Lp proximal solver strictly lowers error versus naive min-max RTN on heavy-tailed outlier matrix", arguments: [2, 3, 4])
    func hqqProximalSolverBeatsNaiveRTN(bits: Int) throws {
        let key = MLXRandom.key(1751)
        let base = MLXRandom.normal([60], key: key) * Float(0.05)
        eval(base)
        let weights = base.asArray(Float.self) + [4.0, -4.0, 3.5, -3.5]

        let rtn = try HQQProximalSolver.quantizeRTN(weights: weights, bits: bits, lpNorm: 0.7)
        let opt = try HQQProximalSolver.optimizeGroup(
            weights: weights,
            options: HQQProximalOptions(bits: bits, lpNorm: 0.7, beta: 1.0, kappa: 1.01, iterations: 20)
        )
        let optRepeat = try HQQProximalSolver.optimizeGroup(
            weights: weights,
            options: HQQProximalOptions(bits: bits, lpNorm: 0.7, beta: 1.0, kappa: 1.01, iterations: 20)
        )
        #expect(opt == optRepeat)
        #expect(opt.lpError < rtn.lpError)
        #expect(opt.scale.isFinite && opt.scale > 0 && opt.zero.isFinite)
    }
}

extension BitNetAndHQQQuantTests {
    @Test("Canonical safetensors export decodes BitNet b1.58 and HQQ checkpoints into dense MLX shards")
    func canonicalSafetensorsExportRoundTrips() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "basalt-1751-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        try verifyBitNetExport(root: root)
        try verifyHQQExport(root: root, bits: 4)
        try verifyHQQExport(root: root, bits: 3)
    }

    private func verifyBitNetExport(root: URL) throws {
        let src = root.appending(component: "bitnet-src")
        let dst = root.appending(component: "bitnet-dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "bitnet",
            "quantization_config": ["quant_method": "bitnet", "linear_class": "autobitlinear"],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: src.appending(component: "config.json"))
        let ternary: [Int8] = [-1, 0, 1, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1, 1, 0, -1]
        let packed = try BitNetPackingCore.pack(ternary: ternary, rows: 4, cols: 4)
        try save(
            arrays: [
                "model.layers.0.self_attn.q_proj.weight": MLXArray(packed, [1, 4]),
                "model.layers.0.self_attn.q_proj.weight_scale": MLXArray(Float(0.25)),
                "lm_head.weight": MLXArray([Float](repeating: 0.5, count: 8), [2, 4]).asType(.bfloat16),
            ],
            url: src.appending(component: "model.safetensors")
        )
        let summary = try HFExternalQuantImporter.exportBitNetCanonicalDense(from: src, to: dst, dtype: .float32)
        #expect(summary.outputTensors == 2 && summary.shards == 1)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let q = try #require(out["model.layers.0.self_attn.q_proj.weight"])
        #expect(q.shape == [4, 4] && q.asArray(Float.self) == ternary.map { Float($0) * 0.25 })
        #expect(out["model.layers.0.self_attn.q_proj.weight_scale"] == nil)
    }

    private func verifyHQQExport(root: URL, bits: Int) throws {
        let src = root.appending(component: "hqq-\(bits)-src")
        let dst = root.appending(component: "hqq-\(bits)-dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "qwen3",
            "quantization_config": [
                "quant_method": "hqq",
                "quant_config": ["weight_quant_params": ["nbits": bits, "group_size": 8, "axis": 1, "inverse_scale": true]],
            ],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: src.appending(component: "config.json"))
        let (rows, cols) = (8, 8)
        let w = MLXRandom.normal([rows, cols], key: MLXRandom.key(UInt64(1751 + bits))) * Float(0.25)
        eval(w)
        let flat = w.asArray(Float.self)
        var (codes, scales, zeros) = ([UInt8](), [Float](), [Float]())
        for g in 0 ..< (flat.count / 8) {
            let group = try HQQProximalSolver.optimizeGroup(weights: Array(flat[(g * 8) ..< ((g + 1) * 8)]), options: HQQProximalOptions(bits: bits))
            codes.append(contentsOf: group.codes)
            scales.append(group.scale)
            zeros.append(group.zero)
        }
        let wq: MLXArray = bits == 3 ? MLXArray(try HQQBitPackCore.pack3BitUInt32(codes: codes)) : MLXArray(try HQQBitPackCore.packUInt8(codes: codes, bits: bits))
        try save(
            arrays: [
                "model.layers.0.mlp.up_proj.W_q": wq,
                "model.layers.0.mlp.up_proj.scale": MLXArray(scales, [scales.count, 1]),
                "model.layers.0.mlp.up_proj.zero": MLXArray(zeros, [zeros.count, 1]),
                "model.layers.0.mlp.up_proj.shape": MLXArray([Int32(rows), Int32(cols)]),
            ],
            url: src.appending(component: "model.safetensors")
        )
        let summary = try HFExternalQuantImporter.exportHQQCanonicalDense(from: src, to: dst, dtype: .float32)
        #expect(summary.outputTensors == 1 && summary.shards == 1)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let dense = try #require(out["model.layers.0.mlp.up_proj.weight"])
        let expected = try HQQBitPackCore.dequantize(codes: codes, scale: scales, zero: zeros, config: HFHQQConfig(bits: bits, groupSize: 8, axis: 1, inverseScale: true), rows: rows, cols: cols)
        #expect(dense.shape == [rows, cols] && dense.asArray(Float.self) == expected && out["model.layers.0.mlp.up_proj.W_q"] == nil)
    }

    @Test("HFBitNetConfig and HFHQQConfig parsers accept official HF quantization_config payloads and reject invalid parameters")
    func configParsersValidatePayloads() throws {
        let bitNetJSON = Data(#"{"quantization_config":{"quant_method":"bitnet","linear_class":"autobitlinear","modules_to_not_convert":["lm_head"]}}"#.utf8)
        let bn = try #require(try HFBitNetConfig.parse(configData: bitNetJSON))
        #expect(bn.detectedFormatLabel == "hf:bitnet" && bn.isIgnored("lm_head") && !bn.isIgnored("model.layers.0.self_attn.q_proj"))

        let hqqJSON = Data(#"{"quantization_config":{"quant_method":"hqq","quant_config":{"weight_quant_params":{"nbits":3,"group_size":64,"axis":1}}}}"#.utf8)
        let hqq = try #require(try HFHQQConfig.parse(configData: hqqJSON))
        #expect(hqq.bits == 3 && hqq.groupSize == 64 && hqq.axis == 1 && hqq.inverseScale && hqq.detectedFormatLabel == "hf:hqq:3:64")

        let badHQQ = Data(#"{"quantization_config":{"quant_method":"hqq","nbits":5}}"#.utf8)
        #expect(throws: BasaltError.self) {
            try HFHQQConfig.parse(configData: badHQQ)
        }
    }
}

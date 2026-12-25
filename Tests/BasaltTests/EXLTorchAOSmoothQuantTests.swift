import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("EXL2/EXL3, TorchAO, SmoothQuant W8A8 & fbgemm_fp8 decoders and canonical importers (#1753)")
struct EXLTorchAOSmoothQuantTests {
    static func packEXL2Group(values: [[UInt32]], bits: Int, outFeatures: Int) -> [UInt32] {
        let rows = values.count
        let packedRows = (rows * bits) / 32
        var words = [UInt32](repeating: 0, count: packedRows * outFeatures)
        let mask = UInt32((1 << bits) - 1)
        for col in 0 ..< outFeatures {
            for r in 0 ..< rows {
                let bitOffset = r * bits
                let wordIdx = bitOffset >> 5
                let shift = bitOffset & 31
                let q = values[r][col] & mask
                words[wordIdx * outFeatures + col] |= q << shift
                if shift + bits > 32 {
                    words[(wordIdx + 1) * outFeatures + col] |= q >> (32 - shift)
                }
            }
        }
        return words
    }

    static func packNibbles(_ nibbles: [UInt8]) -> [UInt32] {
        stride(from: 0, to: nibbles.count, by: 8).map { start in
            var word: UInt32 = 0
            for lane in 0 ..< 8 {
                word |= UInt32(nibbles[start + lane] & 0x0F) << (lane * 4)
            }
            return word
        }
    }

    static func makeTempDir(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @Test("Detector identifies EXL2, EXL3, TorchAO variants, SmoothQuant W8A8, and fbgemm_fp8 from config and tensor names")
    func detectorCoverage() throws {
        let exl2JSON = #"{"quantization_config":{"quant_method":"exl2","bits":4.25,"head_bits":6}}"#
        guard case .exl2(let exl2) = try #require(try ExtendedExternalQuantDetector.detect(configData: Data(exl2JSON.utf8))) else {
            Issue.record("Expected EXL2 detection")
            return
        }
        #expect(exl2.bits == 4.25 && exl2.headBits == 6)

        let exl3JSON = #"{"quantization_config":{"quant_method":"exl3","bits":3.0,"codebook":"mcg","hadamard_block_size":64}}"#
        guard case .exl3(let exl3) = try #require(try ExtendedExternalQuantDetector.detect(configData: Data(exl3JSON.utf8))) else {
            Issue.record("Expected EXL3 detection")
            return
        }
        #expect(exl3.bits == 3.0 && exl3.codebook == "mcg" && exl3.hadamardBlockSize == 64)

        let exl2ByNames = try #require(try ExtendedExternalQuantDetector.detect(
            configData: Data("{}".utf8),
            tensorNames: ["model.layers.0.q_proj.q_weight", "model.layers.0.q_proj.q_groups", "model.layers.0.q_proj.q_scale"]
        ))
        #expect(exl2ByNames.detectedFormatLabel.hasPrefix("exl2:"))

        let exl3ByNames = try #require(try ExtendedExternalQuantDetector.detect(
            configData: Data("{}".utf8),
            tensorNames: ["model.layers.0.q_proj.trellis", "model.layers.0.q_proj.suh", "model.layers.0.q_proj.svh"]
        ))
        #expect(exl3ByNames.detectedFormatLabel.hasPrefix("exl3:"))

        let torchAOVariants: [(String, TorchAOQuantVariant)] = [
            ("int4_weight_only", .int4WeightOnly),
            ("int8_weight_only", .int8WeightOnly),
            ("int8_dynamic_activation_int8_weight", .int8DynamicActivationInt8Weight),
            ("float8_weight_only", .float8WeightOnly),
        ]
        for (raw, expected) in torchAOVariants {
            let json = "{\"quantization_config\":{\"quant_method\":\"torchao\",\"quant_type\":\"\(raw)\",\"group_size\":64}}"
            guard case .torchAO(let cfg) = try #require(try ExtendedExternalQuantDetector.detect(configData: Data(json.utf8))) else {
                Issue.record("Expected TorchAO detection for \(raw)")
                return
            }
            #expect(cfg.variant == expected && cfg.groupSize == 64)
        }

        let sqJSON = #"{"quantization_config":{"quant_method":"smoothquant","bits":8,"per_channel":true,"alpha":0.5}}"#
        guard case .smoothQuant(let sq) = try #require(try ExtendedExternalQuantDetector.detect(configData: Data(sqJSON.utf8))) else {
            Issue.record("Expected SmoothQuant detection")
            return
        }
        #expect(sq.bits == 8 && sq.perChannel && sq.alpha == 0.5)

        let fbJSON = #"{"quantization_config":{"quant_method":"fbgemm_fp8","fmt":"e4m3","activation_scale_ub":1200.0}}"#
        guard case .fbgemmFP8(let fb) = try #require(try ExtendedExternalQuantDetector.detect(configData: Data(fbJSON.utf8))) else {
            Issue.record("Expected fbgemm_fp8 detection")
            return
        }
        #expect(fb.fmt == "e4m3" && fb.activationScaleUbound == 1200.0)

        let unknown = try ExtendedExternalQuantDetector.detect(configData: Data(#"{"model_type":"qwen2"}"#.utf8))
        #expect(unknown == nil)
    }

    @Test("EXL2 decodes mixed 2/3/4/5/6/8-bit variable-bpw groups with quadratic nibble scales and q_invperm")
    func exl2MixedBitAndInvPerm() throws {
        let bitList = [2, 3, 4, 5, 6, 8]
        let groupRows = 32
        let inFeatures = bitList.count * groupRows
        let outFeatures = 8
        var allQ: [[UInt32]] = []
        var qWeight: [UInt32] = []
        var qGroups: [Int32] = []
        var qScaleWords: [UInt32] = []
        var qScaleMax: [Float] = []
        var expectedPermuted = [Float](repeating: 0, count: inFeatures * outFeatures)
        var packedRowOffset = 0
        for (g, bits) in bitList.enumerated() {
            let rowStart = g * groupRows
            qGroups.append(Int32(bits))
            qGroups.append(Int32(packedRowOffset))
            packedRowOffset += (groupRows * bits) / 32
            let modulus = 1 << bits
            let groupVals: [[UInt32]] = (0 ..< groupRows).map { lr in
                (0 ..< outFeatures).map { col in UInt32((g * 17 + lr * 7 + col * 3 + 1) % modulus) }
            }
            allQ.append(contentsOf: groupVals)
            qWeight.append(contentsOf: Self.packEXL2Group(values: groupVals, bits: bits, outFeatures: outFeatures))
            let nibbles: [UInt8] = (0 ..< outFeatures).map { UInt8((g * 2 + $0) & 0x0F) }
            qScaleWords.append(contentsOf: Self.packNibbles(nibbles))
            let sMax = Float(0.25) * Float(g + 1)
            qScaleMax.append(sMax)
            let zero = Float(1 << (bits - 1))
            for lr in 0 ..< groupRows {
                for col in 0 ..< outFeatures {
                    let qNorm = Float(Int(nibbles[col]) + 1) / 16.0
                    let scale = qNorm * qNorm * sMax
                    expectedPermuted[(rowStart + lr) * outFeatures + col] = (Float(groupVals[lr][col]) - zero) * scale
                }
            }
        }
        let invPerm: [Int32] = (0 ..< inFeatures).map { Int32((($0 * 7) + 5) % inFeatures) }
        let decoded = try HFExternalQuantImporter.dequantizeEXL2(
            qWeight: MLXArray(qWeight, [qWeight.count / outFeatures, outFeatures]),
            qGroups: MLXArray(qGroups.map(UInt16.init), [qGroups.count]),
            qScale: MLXArray(qScaleWords, [bitList.count, outFeatures / 8]),
            qScaleMax: MLXArray(qScaleMax, [bitList.count]),
            qInvPerm: MLXArray(invPerm, [inFeatures]),
            dtype: .float32
        )
        eval(decoded)
        #expect(decoded.shape == [outFeatures, inFeatures])
        let actual = decoded.asArray(Float.self)
        for origRow in 0 ..< inFeatures {
            let srcRow = Int(invPerm[origRow])
            for col in 0 ..< outFeatures {
                let expected = expectedPermuted[srcRow * outFeatures + col]
                #expect(abs(actual[col * inFeatures + origRow] - expected) <= 1e-5)
            }
        }
    }
}

extension EXLTorchAOSmoothQuantTests {
    @Test("EXL3 sign-flip + 2D-FWHT inverse transform reconstructs deterministic matrices within Float32 tolerance")
    func exl3HadamardRoundTrip() throws {
        let (rows, cols, blockSize) = (16, 32, 16)
        let weights = MLXRandom.normal([rows, cols], dtype: .float32, key: MLXRandom.key(1753))
        eval(weights)
        let wFlat = weights.asArray(Float.self)
        let suh: [Float] = (0 ..< cols).map { ($0 % 3 == 0) ? -1.0 : 1.0 }
        let svh: [Float] = (0 ..< rows).map { ($0 % 2 == 0) ? 1.0 : -1.0 }
        let rotated = try EXL3HadamardCore.forward2D(wFlat, rows: rows, cols: cols, suh: suh, svh: svh, blockSize: blockSize)
        let reconstructed = try HFExternalQuantImporter.dequantizeEXL3Transform(
            MLXArray(rotated, [rows, cols]),
            suh: MLXArray(suh, [cols]),
            svh: MLXArray(svh, [rows]),
            blockSize: blockSize,
            dtype: .float32
        )
        eval(reconstructed)
        let rFlat = reconstructed.asArray(Float.self)
        for i in 0 ..< wFlat.count {
            #expect(abs(rFlat[i] - wFlat[i]) <= 1e-4)
        }
    }

    @Test("TorchAO int4/int8/fp8, SmoothQuant W8A8, and fbgemm_fp8 decoders match analytical references")
    func torchAOSmoothQuantAndFBGEMMDecode() throws {
        let (rows, cols) = (2, 4)
        let packedBytes: [UInt8] = [0xA2, 0x3F, 0x71, 0xC8]
        let int4Scales: [Float] = [0.5, 0.25, 1.0, 0.5]
        let int4ZP: [Float] = [8.0, 7.0, 8.0, 6.0]
        let int4Out = try HFExternalQuantImporter.dequantizeTorchAOInt4(
            packed: MLXArray(packedBytes, [rows, cols / 2]),
            scales: MLXArray(int4Scales, [rows, 2]),
            zeroPoints: MLXArray(int4ZP, [rows, 2]),
            groupSize: 2,
            dtype: .float32
        )
        eval(int4Out)
        let expectedInt4: [Float] = [-3.0, 1.0, 2.0, -1.0, -7.0, -1.0, 1.0, 3.0]
        #expect(int4Out.asArray(Float.self) == expectedInt4)

        let int8W: [Int8] = [-10, 0, 5, 12, -3, 7, 2, -8]
        let int8Out = try HFExternalQuantImporter.dequantizeTorchAOInt8(
            weight: MLXArray(int8W, [rows, cols]),
            scales: MLXArray([Float(0.5), 2.0], [rows]),
            dtype: .float32
        )
        eval(int8Out)
        #expect(int8Out.asArray(Float.self) == [-5.0, 0.0, 2.5, 6.0, -6.0, 14.0, 4.0, -16.0])

        let sqOut = try HFExternalQuantImporter.dequantizeSmoothQuantInt8(
            weight: MLXArray(int8W, [rows, cols]),
            scales: MLXArray([Float(0.25)], [1]),
            perChannel: false,
            dtype: .float32
        )
        eval(sqOut)
        #expect(sqOut.asArray(Float.self) == int8W.map { Float($0) * 0.25 })

        let fp8Bytes: [UInt8] = [0x01, 0x38, 0x7E, 0x7F]
        let fp8Out = try HFExternalQuantImporter.dequantizeTorchAOFloat8(
            weight: MLXArray(fp8Bytes, [2, 2]),
            scales: MLXArray([Float(2.0), 1.0], [2]),
            sanitizeNonFinite: true,
            dtype: .float32
        )
        eval(fp8Out)
        #expect(fp8Out.asArray(Float.self) == [Float(2.0 / 512.0), 2.0, 448.0, 0.0])

        let fbOut = try HFExternalQuantImporter.dequantizeFBGEMMFP8(
            weight: MLXArray(fp8Bytes, [2, 2]),
            weightScale: MLXArray([Float(0.5), 2.0], [2, 1]),
            sanitizeNonFinite: true,
            dtype: .float32
        )
        eval(fbOut)
        #expect(fbOut.asArray(Float.self) == [Float(0.5 / 512.0), 0.5, 896.0, 0.0])
    }

    @Test("Malformed inputs across EXL2, EXL3, TorchAO, SmoothQuant, and fbgemm_fp8 are rejected with BasaltError")
    func malformedInputRejection() throws {
        #expect(throws: BasaltError.self) {
            try EXL2DecoderCore.parseGroupSpecs(qGroups: [7, 0], packedRows: 4)
        }
        let upstream = try EXL2DecoderCore.parseGroupSpecs(qGroups: [4, 0, 4, 16], packedRows: 32)
        #expect(upstream.inFeatures == 256)
        #expect(upstream.groups == [EXL2GroupSpec(bits: 4, rowStart: 0, rowCount: 128), EXL2GroupSpec(bits: 4, rowStart: 128, rowCount: 128)])
        #expect(throws: BasaltError.self) {
            try EXL2DecoderCore.parseGroupSpecs(qGroups: [4, 0, 4, 20], packedRows: 16)
        }
        #expect(throws: BasaltError.self) {
            try EXL2DecoderCore.validateInvPerm([0, 0, 2, 3], inFeatures: 4)
        }
        #expect(throws: BasaltError.self) {
            try EXL3HadamardCore.inverse2D([Float](repeating: 0, count: 12 * 12), rows: 12, cols: 12, suh: [Float](repeating: 1, count: 12), svh: [Float](repeating: 1, count: 12), blockSize: 6)
        }
        #expect(throws: BasaltError.self) {
            try EXL3HadamardCore.inverse2D([Float](repeating: 0, count: 4), rows: 2, cols: 2, suh: [0, 1], svh: [1, 1], blockSize: 2)
        }
        #expect(throws: BasaltError.self) {
            try TorchAODecoderCore.decodeInt4WeightOnly(packed: [0, 1], scales: [1.0], zeroPoints: nil, rows: 1, cols: 3, groupSize: 3)
        }
        #expect(throws: BasaltError.self) {
            try SmoothQuantFBGEMMCore.dequantizeInt8W8A8(weights: [1, 2, 3, 4], scales: [1.0], rows: 2, cols: 2, perChannel: true)
        }
        #expect(throws: BasaltError.self) {
            try SmoothQuantFBGEMMCore.dequantizeFBGEMMFP8(bytes: [0x38, 0x38, 0x38, 0x38], weightScale: [1.0, 2.0, 3.0], rows: 2, cols: 2)
        }
        #expect(throws: BasaltError.self) {
            try ExtendedExternalQuantDetector.detect(configData: Data(#"{"quantization_config":{"quant_method":"smoothquant","bits":4}}"#.utf8))
        }
    }
}

extension EXLTorchAOSmoothQuantTests {
    @Test("Canonical safetensors export round-trips EXL2, TorchAO, SmoothQuant, and fbgemm_fp8 and rejects EXL3 trellis export")
    func canonicalExportRoundTrips() throws {
        let root = try Self.makeTempDir(prefix: "w24-exl-torchao")
        defer { try? FileManager.default.removeItem(at: root) }

        let exl2Src = root.appending(component: "exl2-src")
        let exl2Out = root.appending(component: "exl2-out")
        try FileManager.default.createDirectory(at: exl2Src, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"exl2","bits":4.0}}"#.utf8)
            .write(to: exl2Src.appending(component: "config.json"))
        let vals: [[UInt32]] = (0 ..< 8).map { r in (0 ..< 8).map { c in UInt32((r + c) & 0x0F) } }
        let qW = MLXArray(Self.packEXL2Group(values: vals, bits: 4, outFeatures: 8), [1, 8])
        let qG = MLXArray([UInt16(4), 0], [2])
        let qS = MLXArray([Float](repeating: 0.5, count: 8), [1, 8])
        let qSM = MLXArray([Float(1.0)], [1])
        let expectedEXL2 = try HFExternalQuantImporter.dequantizeEXL2(
            qWeight: qW, qGroups: qG, qScale: qS, qScaleMax: qSM, dtype: .float32
        )
        eval(expectedEXL2)
        try save(arrays: [
            "model.layers.0.proj.q_weight": qW,
            "model.layers.0.proj.q_groups": qG,
            "model.layers.0.proj.q_scale": qS,
            "model.layers.0.proj.q_scale_max": qSM,
        ], url: exl2Src.appending(component: "model.safetensors"))
        let exl2Summary = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: exl2Src, to: exl2Out, dtype: .float32)
        #expect(exl2Summary.outputTensors == 1)
        let exl2Loaded = try #require(try loadArrays(url: exl2Out.appending(component: "model.safetensors"))["model.layers.0.proj.weight"])
        eval(exl2Loaded)
        #expect(exl2Loaded.shape == [8, 8])
        #expect(exl2Loaded.asArray(Float.self) == expectedEXL2.asArray(Float.self))

        let fbSrc = root.appending(component: "fb-src")
        let fbOut = root.appending(component: "fb-out")
        try FileManager.default.createDirectory(at: fbSrc, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"fbgemm_fp8","fmt":"e4m3"}}"#.utf8)
            .write(to: fbSrc.appending(component: "config.json"))
        let fbW = MLXArray([UInt8]([0x38, 0x40, 0x48, 0x50]), [2, 2])
        let fbScale = MLXArray([Float(0.5), 2.0], [2, 1])
        try save(arrays: [
            "model.layers.0.proj.weight": fbW,
            "model.layers.0.proj.weight_scale": fbScale,
        ], url: fbSrc.appending(component: "model.safetensors"))
        let fbSummary = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: fbSrc, to: fbOut, dtype: .float32)
        #expect(fbSummary.outputTensors == 1)
        let fbLoaded = try #require(try loadArrays(url: fbOut.appending(component: "model.safetensors"))["model.layers.0.proj.weight"])
        eval(fbLoaded)
        #expect(fbLoaded.asArray(Float.self) == [0.5, 1.0, 8.0, 16.0])

        let exl3Src = root.appending(component: "exl3-src")
        let exl3Out = root.appending(component: "exl3-out")
        try FileManager.default.createDirectory(at: exl3Src, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"exl3","bits":3.0}}"#.utf8)
            .write(to: exl3Src.appending(component: "config.json"))
        #expect(throws: BasaltError.self) {
            try HFExternalQuantImporter.exportExtendedCanonicalDense(from: exl3Src, to: exl3Out, dtype: .float32)
        }
    }

    @Test("Canonical safetensors export round-trips TorchAO int4/int8 and SmoothQuant W8A8")
    func canonicalExportTorchAOAndSmoothQuant() throws {
        let root = try Self.makeTempDir(prefix: "w24-tao-sq")
        defer { try? FileManager.default.removeItem(at: root) }

        let taoSrc = root.appending(component: "tao-src")
        let taoOut = root.appending(component: "tao-out")
        try FileManager.default.createDirectory(at: taoSrc, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"torchao","quant_type":"int4_weight_only","group_size":2}}"#.utf8)
            .write(to: taoSrc.appending(component: "config.json"))
        try save(arrays: [
            "model.layers.0.proj.weight": MLXArray([UInt8]([0xA2, 0x3F]), [1, 2]),
            "model.layers.0.proj.weight_scale": MLXArray([Float(0.5), 0.25], [1, 2]),
            "model.layers.0.proj.weight_zero_point": MLXArray([Float(8.0), 7.0], [1, 2]),
        ], url: taoSrc.appending(component: "model.safetensors"))
        let taoSummary = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: taoSrc, to: taoOut, dtype: .float32)
        #expect(taoSummary.outputTensors == 1)
        let taoLoaded = try #require(try loadArrays(url: taoOut.appending(component: "model.safetensors"))["model.layers.0.proj.weight"])
        eval(taoLoaded)
        #expect(taoLoaded.asArray(Float.self) == [-3.0, 1.0, 2.0, -1.0])

        let sqSrc = root.appending(component: "sq-src")
        let sqOut = root.appending(component: "sq-out")
        try FileManager.default.createDirectory(at: sqSrc, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":8,"per_channel":true}}"#.utf8)
            .write(to: sqSrc.appending(component: "config.json"))
        try save(arrays: [
            "model.layers.0.proj.weight": MLXArray([Int8]([-4, 2, 6, -8]), [2, 2]),
            "model.layers.0.proj.weight_scale": MLXArray([Float(0.5), 2.0], [2, 1]),
        ], url: sqSrc.appending(component: "model.safetensors"))
        let sqSummary = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: sqSrc, to: sqOut, dtype: .float32)
        #expect(sqSummary.outputTensors == 1)
        let sqLoaded = try #require(try loadArrays(url: sqOut.appending(component: "model.safetensors"))["model.layers.0.proj.weight"])
        eval(sqLoaded)
        #expect(sqLoaded.asArray(Float.self) == [-2.0, 1.0, 12.0, -16.0])
    }

    @Test("Missing scale throws for quantized TorchAO/SmoothQuant weights and preserves ignored dense tensors")
    func missingScaleThrowsAndIgnoredPreserved() throws {
        let root = try Self.makeTempDir(prefix: "w24-exl-missing")
        defer { try? FileManager.default.removeItem(at: root) }
        let badSrc = root.appending(component: "bad")
        try FileManager.default.createDirectory(at: badSrc, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":8,"per_channel":true,"modules_to_not_convert":["model.embed_tokens"]}}"#.utf8)
            .write(to: badSrc.appending(component: "config.json"))
        try save(arrays: [
            "model.layers.0.proj.weight": MLXArray([Int8]([1, 2, 3, 4]), [2, 2]),
        ], url: badSrc.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: badSrc, to: root.appending(component: "bad-out"), dtype: .float32)
        }
        let splitSrc = root.appending(component: "split")
        let splitOut = root.appending(component: "split-out")
        try FileManager.default.createDirectory(at: splitSrc, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":8,"per_channel":true,"modules_to_not_convert":["model.embed_tokens"]}}"#.utf8)
            .write(to: splitSrc.appending(component: "config.json"))
        try save(arrays: [
            "model.embed_tokens.weight": MLXArray([Float](repeating: 1.0, count: 4), [2, 2]),
            "model.layers.0.proj.weight": MLXArray([Int8]([-4, 2, 6, -8]), [2, 2]),
        ], url: splitSrc.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: [
            "model.layers.0.proj.weight_scale": MLXArray([Float(0.5), 2.0], [2, 1]),
        ], url: splitSrc.appending(component: "model-00002-of-00002.safetensors"))
        let summary = try HFExternalQuantImporter.exportExtendedCanonicalDense(from: splitSrc, to: splitOut, dtype: .float32)
        #expect(summary.outputTensors == 2)
    }

    @Test("M1: UniversalSourceReader.detect propagates invalid recognized smoothquant config instead of falling back to affine")
    func detectPropagatesRecognizedConfigErrors() throws {
        let root = try Self.makeTempDir(prefix: "w24-m1-detect")
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(#"{"model_type":"qwen2","quantization_config":{"quant_method":"smoothquant","bits":4}}"#.utf8)
            .write(to: root.appending(component: "config.json"))
        #expect(throws: BasaltError.self) {
            _ = try UniversalSourceReader.detect(at: root)
        }
    }
}

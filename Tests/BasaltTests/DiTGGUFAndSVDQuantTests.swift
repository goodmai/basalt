@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import Testing

@Suite("ComfyUI-GGUF DiT and Nunchaku/SVDQuant W4A4+LoRA detectors and importers (#1758)")
struct DiTGGUFAndSVDQuantTests {
    @Test("ComfyUI DiT GGUF classifies FLUX, Wan, LTX, and Qwen-Image from tensor names")
    func classifiesAllFourFamiliesFromTensorNames() {
        #expect(ComfyUIDiTGGUF.classifyFamily(tensorNames: [
            "double_blocks.0.img_attn.qkv.weight",
            "single_blocks.0.linear1.weight",
            "guidance_in.in_layer.weight",
        ]) == .flux)

        #expect(ComfyUIDiTGGUF.classifyFamily(tensorNames: [
            "patch_embedding.weight",
            "blocks.0.self_attn.norm_q.weight",
            "blocks.0.cross_attn.k_img.weight",
        ]) == .wan)

        #expect(ComfyUIDiTGGUF.classifyFamily(tensorNames: [
            "transformer_blocks.0.scale_shift_table",
            "adaln_single.emb.timestep_embedder.linear_1.weight",
            "caption_projection.linear_1.weight",
        ]) == .ltx)

        #expect(ComfyUIDiTGGUF.classifyFamily(tensorNames: [
            "transformer_blocks.0.img_mod.1.weight",
            "transformer_blocks.0.txt_mod.1.weight",
            "transformer_blocks.0.attn.add_q_proj.weight",
        ]) == .qwenImage)

        #expect(ComfyUIDiTGGUF.classifyFamily(tensorNames: [
            "model.layers.0.self_attn.q_proj.weight",
            "token_embd.weight",
        ]) == nil)
    }

    @Test("ComfyUI DiT GGUF architecture metadata overrides ambiguous tensor names")
    func classifiesFromArchitectureMetadata() {
        #expect(ComfyUIDiTGGUF.classifyFamily(tensorNames: [], metadata: ["general.architecture": .string("flux")]) == .flux)
        #expect(ComfyUIDiTGGUF.classifyFamily(tensorNames: [], metadata: ["general.architecture": .string("wan2.1")]) == .wan)
        #expect(ComfyUIDiTGGUF.classifyFamily(tensorNames: [], metadata: ["general.architecture": .string("ltxv")]) == .ltx)
        #expect(ComfyUIDiTGGUF.classifyFamily(tensorNames: [], metadata: ["general.architecture": .string("qwen_image")]) == .qwenImage)
    }

    @Test("ComfyUI DiT GGUF detects, validates, and exports synthetic GGUF to canonical dense safetensors")
    func ggufDetectValidateAndExportRoundTrip() throws {
        let dir = try makeTempDir(prefix: "dit-gguf")
        defer { try? FileManager.default.removeItem(at: dir) }
        let ggufURL = dir.appending(component: "flux-tiny.gguf")
        let outDir = dir.appending(component: "canonical-out")
        let weights: [Float] = [1.0, -2.0, 3.5, -0.5, 2.0, 4.0, -1.25, 0.75]
        try writeSyntheticGGUF(
            to: ggufURL,
            architecture: "flux",
            tensors: [
                (name: "double_blocks.0.img_attn.qkv.weight", dims: [4, 2], f32Values: weights),
                (name: "single_blocks.0.linear1.weight", dims: [4, 2], f32Values: weights),
                (name: "guidance_in.in_layer.bias", dims: [4], f32Values: [0.1, 0.2, 0.3, 0.4]),
            ]
        )

        let detected = try #require(try UniversalSourceReader.detectComfyUIDiTGGUF(at: ggufURL))
        #expect(detected.format == "comfyui-gguf:flux")
        #expect(detected.requiresCanonicalDecode)
        #expect(abs(detected.effectiveBPW - 32.0) < 0.01)

        let info = try UniversalSourceReader.inspectComfyUIDiTGGUF(at: ggufURL)
        #expect(info.family == .flux)
        #expect(info.tensorCount == 3)
        #expect(info.hasSupportedTypes)

        let summary = try UniversalSourceReader.exportComfyUIDiTGGUFDense(from: ggufURL, to: outDir, dtype: .float32)
        #expect(summary.outputTensors == 3)
        #expect(summary.shards == 1)

        let loaded = try loadArrays(url: outDir.appending(component: "model.safetensors"))
        let exported = try #require(loaded["double_blocks.0.img_attn.qkv.weight"])
        #expect(exported.shape == [2, 4])
        #expect(maxAbsDiff(exported.asArray(Float.self), weights) < 1e-6)
        let bias = try #require(loaded["guidance_in.in_layer.bias"])
        #expect(bias.shape == [4])
    }

    @Test("ComfyUI DiT GGUF rejects non-DiT and unsupported GGML tensor types")
    func ggufValidationRejectsInvalidFiles() throws {
        let nonDiT = GGUFHeaderInfo(
            version: 3,
            metadata: ["general.architecture": .string("qwen3")],
            alignment: 32,
            dataStartOffset: 64,
            tensors: [GGUFRawTensorInfo(name: "blk.0.attn_q.weight", rawType: GGMLType.f16.rawValue, dims: [4, 4], relativeOffset: 0, byteOffset: 64)]
        )
        #expect(throws: BasaltError.self) {
            try ComfyUIDiTGGUF.validate(header: nonDiT, fileSize: 128)
        }

        let unsupported = GGUFHeaderInfo(
            version: 3,
            metadata: ["general.architecture": .string("flux")],
            alignment: 32,
            dataStartOffset: 64,
            tensors: [GGUFRawTensorInfo(name: "double_blocks.0.qkv.weight", rawType: 999, dims: [4, 4], relativeOffset: 0, byteOffset: 64)]
        )
        #expect(throws: BasaltError.self) {
            try ComfyUIDiTGGUF.validate(header: unsupported, fileSize: 128)
        }
    }
}

extension DiTGGUFAndSVDQuantTests {
    @Test("SVDQuant config parser handles svdquant/nunchaku and rejects invalid rank, group_size, or booleans")
    func svdQuantConfigParsingAndRejection() throws {
        let okJSON: [String: Any] = [
            "quantization_config": [
                "quant_method": "nunchaku",
                "weight_format": "w4a4_fp4",
                "rank": 32,
                "group_size": 16,
                "bits": 4,
            ],
        ]
        let cfg = try #require(try SVDQuantCore.parseConfig(jsonObject: okJSON))
        #expect(cfg.method == "nunchaku")
        #expect(cfg.weightFormat == .w4a4FP4)
        #expect(cfg.rank == 32)
        #expect(cfg.groupSize == 16)
        #expect(cfg.detectedFormatLabel == "nunchaku:w4a4_fp4:r32")

        let detected = try #require(UniversalSourceReader.detectSVDQuantCheckpoint(okJSON, bytes: 4096))
        #expect(detected.format == "nunchaku:w4a4_fp4:r32")
        #expect(detected.requiresCanonicalDecode)

        let badRank: [String: Any] = ["quantization_config": ["quant_method": "svdquant", "rank": 0]]
        #expect(throws: BasaltError.self) { try SVDQuantCore.parseConfig(jsonObject: badRank) }

        let boolRank: [String: Any] = ["quantization_config": ["quant_method": "svdquant", "rank": true]]
        #expect(throws: BasaltError.self) { try SVDQuantCore.parseConfig(jsonObject: boolRank) }

        let oddGroup: [String: Any] = ["quantization_config": ["quant_method": "svdquant", "group_size": 15]]
        #expect(throws: BasaltError.self) { try SVDQuantCore.parseConfig(jsonObject: oddGroup) }

        let badBits: [String: Any] = ["quantization_config": ["quant_method": "svdquant", "bits": 8]]
        #expect(throws: BasaltError.self) { try SVDQuantCore.parseConfig(jsonObject: badBits) }
    }

    @Test("SVDQuant INT4 W4A4 + rank-32 LoRA fold matches dense reference exactly")
    func svdQuantInt4Rank32FoldExactness() throws {
        let outFeatures = 4
        let inFeatures = 64
        let rank = 32
        let groupSize = 32
        let config = SVDQuantConfig(method: "svdquant", weightFormat: .w4a4Int4, rank: rank, groupSize: groupSize)
        var signedVals: [Int8] = []
        signedVals.reserveCapacity(outFeatures * inFeatures)
        for i in 0 ..< outFeatures * inFeatures {
            signedVals.append(Int8((i % 15) - 7))
        }
        let packed = try SVDQuantCore.packInt4Nibbles(signedVals, signed: true)
        let scales = (0 ..< outFeatures * (inFeatures / groupSize)).map { Float($0 + 1) * 0.125 }
        let down = MLXRandom.normal([rank, inFeatures], dtype: .float32, key: MLXRandom.key(175801)).asArray(Float.self)
        let up = MLXRandom.normal([outFeatures, rank], dtype: .float32, key: MLXRandom.key(175802)).asArray(Float.self)
        let lora = SVDQuantLoRABranch(down: down, up: up, rank: rank, scale: 0.5)

        let folded = try SVDQuantCore.dequantizeAndFold(
            qweight: packed,
            scales: scales,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            config: config,
            lora: lora
        )
        let expected = referenceFold(
            unpacked: signedVals.map(Float.init),
            scales: scales,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            groupSize: groupSize,
            lora: lora
        )
        #expect(folded.count == outFeatures * inFeatures)
        #expect(maxAbsDiff(folded, expected) < 1e-5)
    }

    @Test("SVDQuant FP4 E2M1 W4A4 + rank-32 LoRA fold matches dense reference exactly")
    func svdQuantFP4Rank32FoldExactness() throws {
        let outFeatures = 3
        let inFeatures = 32
        let rank = 32
        let groupSize = 16
        let config = SVDQuantConfig(method: "nunchaku", weightFormat: .w4a4FP4, rank: rank, groupSize: groupSize)
        var packed: [UInt8] = []
        packed.reserveCapacity(outFeatures * inFeatures / 2)
        for i in 0 ..< (outFeatures * inFeatures / 2) {
            let lo = UInt8(i % 16)
            let hi = UInt8((i * 3 + 5) % 16)
            packed.append(lo | (hi << 4))
        }
        let unpacked = SVDQuantCore.unpackFP4E2M1Nibbles(packed: packed)
        let scales = (0 ..< outFeatures * (inFeatures / groupSize)).map { Float($0 + 2) * 0.25 }
        let down = MLXRandom.normal([rank, inFeatures], dtype: .float32, key: MLXRandom.key(175803)).asArray(Float.self)
        let up = MLXRandom.normal([outFeatures, rank], dtype: .float32, key: MLXRandom.key(175804)).asArray(Float.self)
        let lora = SVDQuantLoRABranch(down: down, up: up, rank: rank, scale: 1.0)

        let folded = try SVDQuantCore.dequantizeAndFold(
            qweight: packed,
            scales: scales,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            config: config,
            lora: lora
        )
        let expected = referenceFold(
            unpacked: unpacked,
            scales: scales,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            groupSize: groupSize,
            lora: lora
        )
        #expect(maxAbsDiff(folded, expected) < 1e-5)
    }

    @Test("SVDQuant rejects malformed rank, missing factor, and mismatched shapes")
    func svdQuantRejectsMalformedRankAndShapes() {
        let cfg = SVDQuantConfig(method: "svdquant", weightFormat: .w4a4Int4, rank: 32, groupSize: 16)
        let wrongRank = SVDQuantLayerLayout(outFeatures: 4, inFeatures: 32, packedByteCount: 64, scaleCount: 8, loraDownShape: [16, 32], loraUpShape: [4, 16])
        #expect(throws: BasaltError.self) { try SVDQuantCore.validateLayout(wrongRank, config: cfg) }

        let halfLoRA = SVDQuantLayerLayout(outFeatures: 4, inFeatures: 32, packedByteCount: 64, scaleCount: 8, loraDownShape: [32, 32], loraUpShape: nil)
        #expect(throws: BasaltError.self) { try SVDQuantCore.validateLayout(halfLoRA, config: cfg) }

        let badPacked = SVDQuantLayerLayout(outFeatures: 4, inFeatures: 32, packedByteCount: 63, scaleCount: 8)
        #expect(throws: BasaltError.self) { try SVDQuantCore.validateLayout(badPacked, config: cfg) }

        let badScale = SVDQuantLayerLayout(outFeatures: 4, inFeatures: 32, packedByteCount: 64, scaleCount: 4)
        #expect(throws: BasaltError.self) { try SVDQuantCore.validateLayout(badScale, config: cfg) }
    }
}

extension DiTGGUFAndSVDQuantTests {
    @Test("SVDQuant canonical directory export folds cross-shard LoRA companions into clean dense safetensors")
    func svdQuantDirectoryExportRoundTrip() throws {
        let dir = try makeTempDir(prefix: "svdquant-export")
        defer { try? FileManager.default.removeItem(at: dir) }
        let src = dir.appending(component: "src")
        let out = dir.appending(component: "out")
        let fixture = try writeSyntheticSVDQuantDir(at: src)
        let summary = try UniversalSourceReader.exportSVDQuantCanonicalDense(from: src, to: out, dtype: .float32)
        #expect(summary.outputTensors == 2)
        #expect(summary.shards == 1)

        let loaded = try loadArrays(url: out.appending(component: "model.safetensors"))
        #expect(loaded["block0.proj.qweight"] == nil)
        #expect(loaded["block0.proj.proj_down"] == nil)
        let exported = try #require(loaded["block0.proj.weight"])
        #expect(exported.shape == [4, 32])
        let expected = try SVDQuantCore.dequantizeAndFold(
            qweight: fixture.packed,
            scales: fixture.scales,
            outFeatures: 4,
            inFeatures: 32,
            config: SVDQuantConfig(method: "svdquant", weightFormat: .w4a4FP4, rank: 32, groupSize: 16),
            lora: SVDQuantLoRABranch(down: fixture.down, up: fixture.up, rank: 32, scale: 1.0)
        )
        #expect(maxAbsDiff(exported.asArray(Float.self), expected) < 1e-5)

        let outCfgData = try Data(contentsOf: out.appending(component: "config.json"))
        let outCfg = try #require(JSONSerialization.jsonObject(with: outCfgData) as? [String: Any])
        #expect(outCfg["quantization_config"] == nil)
    }

    private func writeSyntheticSVDQuantDir(
        at src: URL
    ) throws -> (packed: [UInt8], scales: [Float], down: [Float], up: [Float]) {
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        let (outFeatures, inFeatures, rank, groupSize) = (4, 32, 32, 16)
        let configObj: [String: Any] = [
            "model_type": "flux",
            "quantization_config": [
                "quant_method": "svdquant",
                "weight_format": "w4a4_fp4",
                "rank": rank,
                "group_size": groupSize,
            ],
        ]
        try JSONSerialization.data(withJSONObject: configObj).write(to: src.appending(component: "config.json"))
        var packed: [UInt8] = []
        for i in 0 ..< (outFeatures * inFeatures / 2) {
            packed.append(UInt8(i % 16) | (UInt8((i + 7) % 16) << 4))
        }
        let scales = (0 ..< outFeatures * (inFeatures / groupSize)).map { Float($0 + 1) * 0.5 }
        let down = MLXRandom.normal([rank, inFeatures], dtype: .float32, key: MLXRandom.key(175805))
        let up = MLXRandom.normal([outFeatures, rank], dtype: .float32, key: MLXRandom.key(175806))
        try save(
            arrays: [
                "block0.proj.qweight": MLXArray(packed, [outFeatures, inFeatures / 2]),
                "block0.proj.wscales": MLXArray(scales, [outFeatures, inFeatures / groupSize]),
                "block0.norm.weight": MLXArray([1.0, 2.0, 3.0, 4.0] as [Float], [4]),
            ],
            url: src.appending(component: "model-00001-of-00002.safetensors")
        )
        try save(
            arrays: [
                "block0.proj.proj_down": down,
                "block0.proj.proj_up": up,
            ],
            url: src.appending(component: "model-00002-of-00002.safetensors")
        )
        return (packed, scales, down.asArray(Float.self), up.asArray(Float.self))
    }

    private func makeTempDir(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func referenceFold(
        unpacked: [Float],
        scales: [Float],
        outFeatures: Int,
        inFeatures: Int,
        groupSize: Int,
        lora: SVDQuantLoRABranch
    ) -> [Float] {
        let groups = inFeatures / groupSize
        var out = [Float](repeating: 0, count: outFeatures * inFeatures)
        for row in 0 ..< outFeatures {
            for col in 0 ..< inFeatures {
                var value = unpacked[row * inFeatures + col] * scales[row * groups + col / groupSize]
                for k in 0 ..< lora.rank {
                    value += lora.scale * lora.up[row * lora.rank + k] * lora.down[k * inFeatures + col]
                }
                out[row * inFeatures + col] = value
            }
        }
        return out
    }

    private func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        var best: Float = 0
        for (a, b) in zip(lhs, rhs) {
            best = max(best, abs(a - b))
        }
        return best
    }

    private func writeSyntheticGGUF(
        to url: URL,
        architecture: String,
        tensors: [(name: String, dims: [Int], f32Values: [Float])]
    ) throws {
        var header = Data()
        func appendLE<T: FixedWidthInteger>(_ v: T) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { header.append(contentsOf: $0) }
        }
        func appendString(_ s: String) {
            let utf8 = Array(s.utf8)
            appendLE(UInt64(utf8.count))
            header.append(contentsOf: utf8)
        }
        appendLE(GGUFFile.magic)
        appendLE(UInt32(3))
        appendLE(UInt64(tensors.count))
        appendLE(UInt64(1))
        appendString("general.architecture")
        appendLE(UInt32(8))
        appendString(architecture)

        var payload = Data()
        for tensor in tensors {
            appendString(tensor.name)
            appendLE(UInt32(tensor.dims.count))
            for dim in tensor.dims { appendLE(UInt64(dim)) }
            appendLE(GGMLType.f32.rawValue)
            appendLE(UInt64(payload.count))
            for value in tensor.f32Values {
                var le = value.bitPattern.littleEndian
                withUnsafeBytes(of: &le) { payload.append(contentsOf: $0) }
            }
        }
        let align = 32
        let padded = ((header.count + align - 1) / align) * align
        header.append(Data(repeating: 0, count: padded - header.count))
        header.append(payload)
        try header.write(to: url)
    }
}

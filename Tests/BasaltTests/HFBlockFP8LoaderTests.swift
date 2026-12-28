import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum HFBlockFP8TestHelper {
    struct BlockSpec {
        let rows: Int
        let cols: Int
        let scaleCols: Int
        let blockRows: Int
        let blockCols: Int
    }

    static func makeTempDirectory(_ name: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "basalt-fp8-\(name)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func cpuDecodeE4M3(_ byte: UInt8) -> Float {
        let sign: Float = (byte & 0x80) != 0 ? -1.0 : 1.0
        let exp = Int((byte >> 3) & 0x0F)
        let mant = Int(byte & 0x07)
        if exp == 15 && mant == 7 { return .nan }
        if exp == 0 { return sign * (Float(mant) / 512.0) }
        return sign * scalbn(1.0 + Float(mant) / 8.0, exp - 7)
    }

    static func cpuBlockDequantize(bytes: [UInt8], scales: [Float], spec: BlockSpec) -> [Float] {
        var out = [Float](repeating: 0, count: spec.rows * spec.cols)
        for r in 0 ..< spec.rows {
            for c in 0 ..< spec.cols {
                let scale = scales[(r / spec.blockRows) * spec.scaleCols + (c / spec.blockCols)]
                out[r * spec.cols + c] = cpuDecodeE4M3(bytes[r * spec.cols + c]) * scale
            }
        }
        return out
    }

    static func deterministicFP8Bytes(count: Int, seed: Int) -> [UInt8] {
        let palette: [UInt8] = [
            0x01, 0x07, 0x18, 0x24, 0x30, 0x38, 0x40, 0x48,
            0x81, 0x98, 0xA4, 0xB0, 0xB8, 0xC0, 0xC8, 0x50,
        ]
        return (0 ..< count).map { palette[($0 * 7 + seed * 13) % palette.count] }
    }

    static func writeCheckpoint(
        in root: URL,
        name: String,
        config: [String: Any],
        arrays: [String: MLXArray]
    ) throws -> URL {
        let dir = root.appending(component: name)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let data = try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
        try data.write(to: dir.appending(component: "config.json"))
        try save(arrays: arrays, url: dir.appending(component: "model.safetensors"))
        return dir
    }

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        zip(lhs, rhs).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
    }

    static func tinyQwen3FP8Config(blockSize: [Int] = [32, 32]) throws -> [String: Any] {
        let baseData = Data(TinyModel.Family.qwen3Small.config.utf8)
        var json = try #require(try JSONSerialization.jsonObject(with: baseData) as? [String: Any])
        json["model_type"] = "qwen3"
        json["torch_dtype"] = "bfloat16"
        json["tie_word_embeddings"] = true
        json["quantization_config"] = [
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": blockSize,
        ]
        return json
    }

    static func buildSyntheticQwen3FP8Weights(
        blockSize: Int = 32
    ) throws -> (configData: Data, shard0: [String: MLXArray], shard1: [String: MLXArray], cpuRef: [String: MLXArray]) {
        let cfgData = try JSONSerialization.data(withJSONObject: try tinyQwen3FP8Config(blockSize: [blockSize, blockSize]), options: [.sortedKeys])
        let baseModel = try withRandomState(MLXRandom.RandomState(seed: 42)) {
            Qwen3Model(try JSONDecoder.json5().decode(Qwen3Configuration.self, from: cfgData))
        }
        try baseModel.prepare()
        eval(baseModel)
        let params = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened())
        var shard0: [String: MLXArray] = [:]
        var shard1: [String: MLXArray] = [:]
        var cpuRef: [String: MLXArray] = [:]
        for (index, key) in params.keys.sorted().enumerated() {
            guard let param = params[key] else { continue }
            if key.hasSuffix(".weight") && param.ndim == 2 && !key.contains("embed_tokens") {
                let (rows, cols) = (param.dim(0), param.dim(1))
                let (sr, sc) = ((rows + blockSize - 1) / blockSize, (cols + blockSize - 1) / blockSize)
                let fp8Bytes = deterministicFP8Bytes(count: rows * cols, seed: index + 1)
                let scaleBF16 = MLXArray((0 ..< sr * sc).map { Float(0.015625 * Double(($0 % 5) + 1)) }, [sr, sc]).asType(.bfloat16)
                eval(scaleBF16)
                let stem = String(key.dropLast(".weight".count))
                shard0[key] = MLXArray(fp8Bytes, [rows, cols])
                shard1[stem + ".weight_scale_inv"] = scaleBF16
                let spec = BlockSpec(rows: rows, cols: cols, scaleCols: sc, blockRows: blockSize, blockCols: blockSize)
                let deqFloats = cpuBlockDequantize(bytes: fp8Bytes, scales: scaleBF16.asType(.float32).asArray(Float.self), spec: spec)
                let refTensor = MLXArray(deqFloats, [rows, cols]).asType(.bfloat16)
                eval(refTensor)
                cpuRef[key] = refTensor
            } else {
                let bf16 = param.asType(.bfloat16)
                eval(bf16)
                shard1[key] = bf16
                cpuRef[key] = bf16
            }
        }
        return (cfgData, shard0, shard1, cpuRef)
    }
}

@Suite("HF block-quantized FP8 weight_scale_inv native loader (#1600)", .serialized)
struct HFBlockFP8LoaderTests {
    @Test("isBlockFP8Checkpoint detects standalone FP8 weight_scale_inv while rejecting BF16, MLX 4-bit, and unsupported formats")
    func detectionAcrossCheckpointFormats() throws {
        let root = try HFBlockFP8TestHelper.makeTempDirectory("detect")
        defer { try? FileManager.default.removeItem(at: root) }

        let fp8Arrays: [String: MLXArray] = [
            "model.layers.0.self_attn.q_proj.weight": MLXArray([UInt8](repeating: 0x38, count: 16), [4, 4]),
            "model.layers.0.self_attn.q_proj.weight_scale_inv": MLXArray([Float(1.0)], [1, 1]).asType(.bfloat16),
        ]
        let fp8Dir = try HFBlockFP8TestHelper.writeCheckpoint(
            in: root,
            name: "fp8",
            config: [
                "model_type": "qwen3",
                "torch_dtype": "bfloat16",
                "quantization_config": ["activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128]],
            ],
            arrays: fp8Arrays
        )
        #expect(HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: fp8Dir))

        let bf16Dir = try HFBlockFP8TestHelper.writeCheckpoint(
            in: root,
            name: "bf16",
            config: ["model_type": "qwen3", "torch_dtype": "bfloat16"],
            arrays: ["model.layers.0.self_attn.q_proj.weight": MLXArray.ones([4, 4], dtype: .bfloat16)]
        )
        #expect(!HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: bf16Dir))

        let mlx4Dir = try HFBlockFP8TestHelper.writeCheckpoint(
            in: root,
            name: "mlx4",
            config: [
                "model_type": "qwen3",
                "quantization": ["bits": 4, "group_size": 64],
                "quantization_config": ["quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]],
            ],
            arrays: fp8Arrays
        )
        #expect(!HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: mlx4Dir))

        let e5m2Dir = try HFBlockFP8TestHelper.writeCheckpoint(
            in: root,
            name: "e5m2",
            config: ["model_type": "qwen3", "quantization_config": ["quant_method": "fp8", "fmt": "e5m2", "weight_block_size": [128, 128]]],
            arrays: fp8Arrays
        )
        #expect(HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: e5m2Dir))

        let badFmtDir = try HFBlockFP8TestHelper.writeCheckpoint(
            in: root,
            name: "badfmt",
            config: ["model_type": "qwen3", "quantization_config": ["quant_method": "fp8", "fmt": "e4m3fnuz", "weight_block_size": [128, 128]]],
            arrays: fp8Arrays
        )
        #expect(!HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: badFmtDir))

        #expect(HFBlockFP8NativeLoader.resolveTargetDType(from: ["torch_dtype": "float16"]) == .float16)
        #expect(HFBlockFP8NativeLoader.resolveTargetDType(from: ["torch_dtype": "float32"]) == .float32)
        #expect(HFBlockFP8NativeLoader.resolveTargetDType(from: ["torch_dtype": "bfloat16"]) == .bfloat16)
        #expect(HFBlockFP8NativeLoader.resolveTargetDType(from: [:]) == .bfloat16)
    }

    @Test("isBlockFP8Checkpoint accepts HuggingFace Hub snapshot symlinks into sibling blobs directory")
    func detectionWithHubSnapshotSymlinks() throws {
        let root = try HFBlockFP8TestHelper.makeTempDirectory("hub")
        defer { try? FileManager.default.removeItem(at: root) }
        let repo = root.appending(component: "models--Qwen--Qwen3-0.6B-FP8")
        let blobs = repo.appending(component: "blobs")
        let snap = repo.appending(path: "snapshots/rev1")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)

        let cfgData = try JSONSerialization.data(withJSONObject: [
            "model_type": "qwen3",
            "torch_dtype": "bfloat16",
            "quantization_config": ["quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]],
        ], options: [.sortedKeys])
        try cfgData.write(to: blobs.appending(component: "cfg-blob"))
        let stagedBlob = blobs.appending(component: "weight-blob.safetensors")
        let finalBlob = blobs.appending(component: "weight-blob")
        try save(
            arrays: [
                "model.layers.0.self_attn.q_proj.weight": MLXArray([UInt8](repeating: 0x38, count: 16), [4, 4]),
                "model.layers.0.self_attn.q_proj.weight_scale_inv": MLXArray([Float(0.5)], [1, 1]).asType(.bfloat16),
            ],
            url: stagedBlob
        )
        try FileManager.default.moveItem(at: stagedBlob, to: finalBlob)
        try FileManager.default.createSymbolicLink(atPath: snap.appending(component: "config.json").path, withDestinationPath: "../../blobs/cfg-blob")
        try FileManager.default.createSymbolicLink(atPath: snap.appending(component: "model.safetensors").path, withDestinationPath: "../../blobs/weight-blob")
        #expect(HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: snap))
    }

    @Test("dequantizeWeights matches CPU IEEE FP8 E4M3 reference on aligned and padded blocks, respects ignoredModules, and strips companions")
    func dequantizeWeightsParityAndCompanionHandling() throws {
        let config = HFStandaloneFP8Config(
            fmt: "e4m3",
            activationScheme: "dynamic",
            weightBlockSize: HFWeightBlockSize(rows: 128, cols: 128),
            ignoredModules: ["lm_head"]
        )
        let alignedBytes = HFBlockFP8TestHelper.deterministicFP8Bytes(count: 256 * 256, seed: 3)
        let alignedScales: [Float] = [0.25, 0.5, 1.25, 2.0]
        let paddedBytes = HFBlockFP8TestHelper.deterministicFP8Bytes(count: 192 * 160, seed: 9)
        let paddedScales: [Float] = [0.125, 0.75, 1.5, 0.375]
        let raw: [String: MLXArray] = [
            "model.layers.0.self_attn.q_proj.weight": MLXArray(alignedBytes, [256, 256]),
            "model.layers.0.self_attn.q_proj.weight_scale_inv": MLXArray(alignedScales, [2, 2]),
            "model.layers.0.self_attn.q_proj.input_scale": MLXArray(Float(1.0)),
            "model.layers.0.self_attn.q_proj.activation_scale": MLXArray(Float(1.0)),
            "model.layers.0.mlp.up_proj.weight": MLXArray(paddedBytes, [192, 160]),
            "model.layers.0.input_layernorm.weight": MLXArray([Float](repeating: 1.5, count: 16), [16]).asType(.bfloat16),
            "lm_head.weight": MLXArray([UInt8](repeating: 0x38, count: 16), [4, 4]),
            "lm_head.weight_scale_inv": MLXArray([Float(2.0)], [1, 1]),
        ]
        let external: [String: MLXArray] = ["model.layers.0.mlp.up_proj.weight_scale_inv": MLXArray(paddedScales, [2, 2])]
        let result = try HFBlockFP8NativeLoader.dequantizeWeights(raw, config: config, dtype: .float32) { external[$0] }

        #expect(result["model.layers.0.self_attn.q_proj.weight_scale_inv"] == nil)
        #expect(result["model.layers.0.self_attn.q_proj.input_scale"] == nil)
        #expect(result["model.layers.0.self_attn.q_proj.activation_scale"] == nil)
        #expect(result["lm_head.weight_scale_inv"] == nil)

        let qOut = try #require(result["model.layers.0.self_attn.q_proj.weight"])
        let qSpec = HFBlockFP8TestHelper.BlockSpec(rows: 256, cols: 256, scaleCols: 2, blockRows: 128, blockCols: 128)
        let qRef = HFBlockFP8TestHelper.cpuBlockDequantize(bytes: alignedBytes, scales: alignedScales, spec: qSpec)
        #expect(qOut.shape == [256, 256] && qOut.dtype == .float32)
        #expect(HFBlockFP8TestHelper.maxAbsDiff(qOut.asArray(Float.self), qRef) <= 1e-6)

        let upOut = try #require(result["model.layers.0.mlp.up_proj.weight"])
        let upSpec = HFBlockFP8TestHelper.BlockSpec(rows: 192, cols: 160, scaleCols: 2, blockRows: 128, blockCols: 128)
        let upRef = HFBlockFP8TestHelper.cpuBlockDequantize(bytes: paddedBytes, scales: paddedScales, spec: upSpec)
        #expect(upOut.shape == [192, 160] && upOut.dtype == .float32)
        #expect(HFBlockFP8TestHelper.maxAbsDiff(upOut.asArray(Float.self), upRef) <= 1e-6)

        let ignoredOut = try #require(result["lm_head.weight"])
        #expect(ignoredOut.dtype == .uint8 && ignoredOut.asArray(UInt8.self) == [UInt8](repeating: 0x38, count: 16))
        #expect(try #require(result["model.layers.0.input_layernorm.weight"]).dtype == .bfloat16)

        #expect(throws: BasaltError.self) {
            _ = try HFBlockFP8NativeLoader.dequantizeWeights(
                ["model.layers.0.self_attn.v_proj.weight": MLXArray([UInt8](repeating: 0x38, count: 16), [4, 4])],
                config: config,
                dtype: .float32
            )
        }
    }

    @Test("End-to-end Tiny Qwen3 FP8 sharded checkpoint loads via HFBlockFP8NativeLoader and matches CPU-dequantized BF16 reference logits")
    func endToEndTinyQwen3FP8LoadParity() async throws {
        let dir = try HFBlockFP8TestHelper.makeTempDirectory("qwen3-e2e")
        defer { try? FileManager.default.removeItem(at: dir) }

        let built = try HFBlockFP8TestHelper.buildSyntheticQwen3FP8Weights(blockSize: 32)
        try built.configData.write(to: dir.appending(component: "config.json"))
        try save(arrays: built.shard0, metadata: ["format": "pt"], url: dir.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: built.shard1, metadata: ["format": "pt"], url: dir.appending(component: "model-00002-of-00002.safetensors"))

        #expect(HFBlockFP8NativeLoader.isBlockFP8Checkpoint(at: dir))
        let container = try #require(
            try await HFBlockFP8NativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
        )

        let refModel = Qwen3Model(try JSONDecoder.json5().decode(Qwen3Configuration.self, from: built.configData))
        try refModel.update(parameters: ModuleParameters.unflattened(built.cpuRef), verify: [.all])
        try refModel.prepare()
        eval(refModel)

        let prompt: [Int32] = [5, 9, 13, 17, 21, 25]
        let refInput = MLXArray(prompt).reshaped(1, -1)
        let refLogits = refModel(refInput, cache: try refModel.newCache(parameters: nil)).asType(.float32)
        eval(refLogits)
        let refFlat = refLogits.flattened().asArray(Float.self)
        let refNext = argMax(refLogits[0, -1], axis: -1).item(Int.self)

        let actual = try await container.perform { context -> ([Float], Int) in
            let input = MLXArray(prompt).reshaped(1, -1)
            let logits = context.model(input, cache: try context.model.newCache(parameters: nil)).asType(.float32)
            eval(logits)
            let nextToken = argMax(logits[0, -1], axis: -1).item(Int.self)
            return (logits.flattened().asArray(Float.self), nextToken)
        }

        #expect(actual.1 == refNext)
        #expect(HFBlockFP8TestHelper.maxAbsDiff(actual.0, refFlat) <= 1e-4)
    }
}

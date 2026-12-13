import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

@Suite("External MACaQ compatibility CPU manifest, remap, repack, and fail-closed tests (#1347)")
struct ExternalMACaQCompat1347CPUTests {
    private static let sampleSHA256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

    private static let hermitdaveConfigJSON = """
        {
          "model_type": "qwen3",
          "macaq": {
            "format": "macaq-hadamard-mxfp4-w4a16",
            "format_version": 1,
            "block": 32,
            "alpha": 1.0,
            "flips": 256,
            "modules": {
              "language_model.model.layers.0.mlp.gate_proj": { "block": 32, "has_t": true, "rotate": true },
              "language_model.model.layers.0.mlp.down_proj": { "block": 32, "has_t": false, "rotate": false }
            }
          }
        }
        """

    private static let huaweiDiffusersJSON = """
        {
          "format": "macaq-diffusers-v1",
          "format_version": 1,
          "transformer_class": "ZImageTransformer2DModel",
          "config_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
          "block_size": 32,
          "layers": {
            "transformer_blocks.0.attn.to_q": {
              "in_features": 64,
              "out_features": 48,
              "bias": true,
              "svd_rank": 4
            },
            "transformer_blocks.0.ff.net.2": {
              "in_features": 128,
              "out_features": 64,
              "bias": false,
              "svd_rank": 0
            }
          }
        }
        """

    @Test("Parses hermitdave/macaq-mlx config.json[macaq] and recognizes standard weight-only MXFP4 without Hadamard")
    func parsesHermitdaveAndStandardMLXMXFP4() throws {
        let format = try ExternalMACaQManifestParser.detectFormat(
            configData: Data(Self.hermitdaveConfigJSON.utf8),
            macaqJSONData: nil)
        guard case .hermitdaveHadamardMXFP4(let manifest) = format else {
            Issue.record("expected hermitdaveHadamardMXFP4")
            return
        }
        #expect(format.requiresOnlineHadamard)
        #expect(manifest.format == HermitdaveMACaQManifest.formatIdentifier)
        #expect(manifest.formatVersion == 1)
        #expect(manifest.block == 32)
        #expect(manifest.alpha == 1.0)
        #expect(manifest.flips == 256)
        let gate = try #require(manifest.modules["language_model.model.layers.0.mlp.gate_proj"])
        #expect(gate.hasT && gate.rotate && gate.effectiveHadamardBlock == 32)
        let down = try #require(manifest.modules["language_model.model.layers.0.mlp.down_proj"])
        #expect(!down.hasT && !down.rotate && down.effectiveHadamardBlock == 1)

        let plainMXFP4 = """
            {"model_type": "lfm3", "quantization": {"mode": "mxfp4", "group_size": 32, "bits": 4}}
            """
        let stdFormat = try ExternalMACaQManifestParser.detectFormat(
            configData: Data(plainMXFP4.utf8), macaqJSONData: nil)
        #expect(stdFormat == .standardMLXMXFP4(StandardMLXMXFP4Config(bits: 4, groupSize: 32, mode: "mxfp4")))
        #expect(!stdFormat.requiresOnlineHadamard)

        let affineJSON = """
            {"model_type": "qwen3", "quantization": {"mode": "affine", "group_size": 64, "bits": 4}}
            """
        let affineFormat = try ExternalMACaQManifestParser.detectFormat(
            configData: Data(affineJSON.utf8), macaqJSONData: nil)
        #expect(affineFormat == .none)
    }

    @Test("Parses huawei-csl/MACaQ macaq-diffusers-v1 across all four diffusers transformer classes and directories")
    func parsesHuaweiDiffusersAllClassesAndDirectory() throws {
        for cls in HuaweiDiffusersTransformerClass.allCases {
            let json = Self.huaweiDiffusersJSON.replacingOccurrences(of: "ZImageTransformer2DModel", with: cls.rawValue)
            let manifest = try ExternalMACaQManifestParser.parseHuaweiDiffusers(data: Data(json.utf8))
            #expect(manifest.transformerClass == cls)
            #expect(manifest.formatVersion == 1)
            #expect(manifest.configSHA256 == Self.sampleSHA256)
            #expect(manifest.layers.count == 2)
        }
        let dir = FileManager.default.temporaryDirectory.appending(component: "macaq-dir-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(Self.huaweiDiffusersJSON.utf8).write(to: dir.appending(component: "macaq.json"))
        let detected = try ExternalMACaQManifestParser.detectFormat(in: dir)
        guard case .huaweiDiffusers(let loaded) = detected else {
            Issue.record("expected huaweiDiffusers from directory")
            return
        }
        #expect(!detected.requiresOnlineHadamard)
        #expect(loaded.layers["transformer_blocks.0.attn.to_q"]?.svdRank == 4)
    }

    @Test("Remaps hermitdave .t keys to .pre_scale with prefix matching and rejects collisions or missing tensors")
    func remapsHermitdaveKeysAndValidatesShapes() throws {
        let manifest = try #require(
            try ExternalMACaQManifestParser.parseHermitdaveConfig(data: Data(Self.hermitdaveConfigJSON.utf8)))
        let tensors: [String: ExternalMACaQTensorShape] = [
            "model.layers.0.mlp.gate_proj.weight": ExternalMACaQTensorShape(shape: [128, 8], dtype: "U32"),
            "model.layers.0.mlp.gate_proj.scales": ExternalMACaQTensorShape(shape: [128, 2], dtype: "U8"),
            "model.layers.0.mlp.gate_proj.t": ExternalMACaQTensorShape(shape: [64], dtype: "BF16"),
            "language_model.model.layers.0.mlp.down_proj.weight": ExternalMACaQTensorShape(shape: [64, 16], dtype: "U32"),
            "language_model.model.layers.0.mlp.down_proj.scales": ExternalMACaQTensorShape(shape: [64, 4], dtype: "U8"),
            "unrelated.tensor.t": ExternalMACaQTensorShape(shape: [4], dtype: "BF16"),
        ]
        try ExternalMACaQKeyRemapper.validateHermitdaveTensors(tensors, manifest: manifest)
        let mapping = try ExternalMACaQKeyRemapper.remapHermitdaveKeys(Array(tensors.keys), manifest: manifest)
        #expect(mapping["model.layers.0.mlp.gate_proj.t"] == "model.layers.0.mlp.gate_proj.pre_scale")
        #expect(mapping["unrelated.tensor.t"] == "unrelated.tensor.t")

        var colliding = tensors
        colliding["model.layers.0.mlp.gate_proj.pre_scale"] = ExternalMACaQTensorShape(shape: [64], dtype: "BF16")
        #expect(throws: BasaltError.self) {
            try ExternalMACaQKeyRemapper.remapHermitdaveKeys(Array(colliding.keys), manifest: manifest)
        }
        var missingT = tensors
        missingT.removeValue(forKey: "model.layers.0.mlp.gate_proj.t")
        #expect(throws: BasaltError.self) {
            try ExternalMACaQKeyRemapper.validateHermitdaveTensors(missingT, manifest: manifest)
        }
        var unexpectedT = tensors
        unexpectedT["language_model.model.layers.0.mlp.down_proj.t"] = ExternalMACaQTensorShape(shape: [128], dtype: "BF16")
        #expect(throws: BasaltError.self) {
            try ExternalMACaQKeyRemapper.validateHermitdaveTensors(unexpectedT, manifest: manifest)
        }
    }

    @Test("Repacks U8 low-then-high nibbles to little-endian U32 matching MLX MXFP4 nibble order and fails closed on bad geometry")
    func repacksU8NibblesToLittleEndianU32() throws {
        let bytes: [UInt8] = [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]
        let words = try ExternalMACaQNibbleRepack.repackUInt8ToUInt32LittleEndian(bytes, rows: 1, byteCols: 8)
        #expect(words == [0x7654_3210, 0xFEDC_BA98])
        for n in 0 ..< 8 {
            #expect((words[0] >> UInt32(n * 4)) & 0xF == UInt32(n))
            #expect((words[1] >> UInt32(n * 4)) & 0xF == UInt32(n + 8))
        }
        let roundTrip = try ExternalMACaQNibbleRepack.unpackUInt32ToUInt8LittleEndian(words, rows: 1, wordCols: 2)
        #expect(roundTrip == bytes)

        #expect(throws: BasaltError.self) {
            try ExternalMACaQNibbleRepack.repackUInt8ToUInt32LittleEndian(bytes, rows: 1, byteCols: 6)
        }
        #expect(throws: BasaltError.self) {
            try ExternalMACaQNibbleRepack.repackUInt8ToUInt32LittleEndian(bytes, rows: 2, byteCols: 8)
        }
    }

    @Test("Fails closed on malformed hermitdave and diffusers manifests, unsupported versions, bad block divisibility, and missing tensors")
    func failsClosedOnMalformedManifestsAndTensors() throws {
        let badConfigs = [
            "[]",
            #"{"macaq": null}"#,
            Self.hermitdaveConfigJSON.replacingOccurrences(of: #""format_version": 1"#, with: #""format_version": 2"#),
            Self.hermitdaveConfigJSON.replacingOccurrences(of: "macaq-hadamard-mxfp4-w4a16", with: "unknown-format"),
            Self.hermitdaveConfigJSON.replacingOccurrences(of: #""block": 32"#, with: #""block": 48"#),
            Self.hermitdaveConfigJSON.replacingOccurrences(of: #""flips": 256"#, with: #""flips": -1"#),
            #"{"quantization": {"mode": "mxfp4", "group_size": 64, "bits": 4}}"#,
        ]
        for raw in badConfigs {
            #expect(throws: BasaltError.self) {
                try ExternalMACaQManifestParser.detectFormat(configData: Data(raw.utf8), macaqJSONData: nil)
            }
        }
        #expect(throws: BasaltError.self) {
            try ExternalMACaQManifestParser.detectFormat(
                configData: Data(Self.hermitdaveConfigJSON.utf8),
                macaqJSONData: Data(Self.huaweiDiffusersJSON.utf8))
        }

        let badDiffusers = [
            Self.huaweiDiffusersJSON.replacingOccurrences(of: #""format_version": 1"#, with: #""format_version": 2"#),
            Self.huaweiDiffusersJSON.replacingOccurrences(of: #""format_version": 1"#, with: #""format_version": null"#),
            Self.huaweiDiffusersJSON.replacingOccurrences(of: "ZImageTransformer2DModel", with: "UnknownDiTModel"),
            Self.huaweiDiffusersJSON.replacingOccurrences(of: Self.sampleSHA256, with: "not-a-sha256"),
            Self.huaweiDiffusersJSON.replacingOccurrences(of: #""in_features": 64"#, with: #""in_features": 48"#),
            Self.huaweiDiffusersJSON.replacingOccurrences(of: #""block_size": 32"#, with: #""block_size": 64"#).replacingOccurrences(of: #""in_features": 64"#, with: #""in_features": 96"#),
        ]
        for raw in badDiffusers {
            #expect(throws: BasaltError.self) {
                try ExternalMACaQManifestParser.parseHuaweiDiffusers(data: Data(raw.utf8))
            }
        }

        let validDiffusers = try ExternalMACaQManifestParser.parseHuaweiDiffusers(data: Data(Self.huaweiDiffusersJSON.utf8))
        let incomplete: [String: ExternalMACaQTensorShape] = [
            "transformer_blocks.0.attn.to_q.W_packed": ExternalMACaQTensorShape(shape: [48, 32], dtype: "U8"),
            "transformer_blocks.0.attn.to_q.W_scales": ExternalMACaQTensorShape(shape: [48, 2], dtype: "U8"),
            "transformer_blocks.0.attn.to_q.pre_scale": ExternalMACaQTensorShape(shape: [64], dtype: "BF16"),
            "transformer_blocks.0.attn.to_q.B_inv_T": ExternalMACaQTensorShape(shape: [32, 32], dtype: "BF16"),
            "transformer_blocks.0.attn.to_q.bias": ExternalMACaQTensorShape(shape: [48], dtype: "BF16"),
        ]
        #expect(throws: BasaltError.self) {
            try ExternalMACaQKeyRemapper.validateHuaweiDiffusersTensors(incomplete, manifest: validDiffusers)
        }
    }
}

@Suite("External MACaQ compatibility MLX numerical parity and TinyModel loader tests (#1347, #228)", .serialized)
struct ExternalMACaQCompat1347MLXTests {
    @Test("hermitdave/macaq-mlx MACaQQuantizedLinear matches reference dequant_mxfp4(W') @ ((x * t) @ H_32)^T for decode and prefill")
    func hermitdaveForwardMatchesReference() throws {
        let inDim = 64
        let outDim = 48
        let block = 32
        let wDense = MLXRandom.normal([outDim, inDim], key: MLXRandom.key(1347)).asType(.bfloat16)
        let q = MLX.quantized(wDense, groupSize: 32, bits: 4, mode: .mxfp4)
        let tVec = (MLXRandom.uniform(low: 0.4, high: 1.8, [inDim], key: MLXRandom.key(1348))).asType(.bfloat16)
        let bias = MLXRandom.normal([outDim], key: MLXRandom.key(1349)).asType(.bfloat16)
        eval(q.wq, q.scales, tVec, bias)

        let modulePath = "language_model.model.layers.0.mlp.gate_proj"
        let manifest = HermitdaveMACaQManifest(
            block: block, alpha: 1.0, flips: 256,
            modules: [modulePath: HermitdaveMACaQModuleSpec(block: block, hasT: true, rotate: true)])
        let rawTensors: [String: MLXArray] = [
            "model.layers.0.mlp.gate_proj.weight": q.wq,
            "model.layers.0.mlp.gate_proj.scales": q.scales,
            "model.layers.0.mlp.gate_proj.t": tVec,
            "model.layers.0.mlp.gate_proj.bias": bias,
        ]
        let remapped = try ExternalMACaQLoader.remapHermitdaveTensors(rawTensors, manifest: manifest)
        #expect(remapped["model.layers.0.mlp.gate_proj.pre_scale"] != nil)
        #expect(remapped["model.layers.0.mlp.gate_proj.t"] == nil)

        let layer = try ExternalMACaQLoader.makeHermitdaveLinear(
            modulePath: modulePath,
            spec: try #require(manifest.modules[modulePath]),
            tensors: remapped)
        layer.train(false)

        let h32 = Self.denseHadamardMatrix(size: block)
        let wDeq = dequantized(q.wq, scales: q.scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4).asType(.float32)

        for rows in [1, 12] {
            let xFP32 = MLXRandom.normal([rows, inDim], key: MLXRandom.key(UInt64(1350 + rows))).asType(.float32)
            let actualFP32 = layer(xFP32)
            let scaledFP32 = xFP32 * tVec.asType(.float32)
            let rotatedFP32 = matmul(scaledFP32.reshaped(rows, inDim / block, block), h32).reshaped(rows, inDim)
            let expectedFP32 = matmul(rotatedFP32, wDeq.T) + bias.asType(.float32)
            eval(actualFP32, expectedFP32)
            #expect(Self.maxAbsDiff(actualFP32, expectedFP32) < 1e-3)

            let xBF16 = xFP32.asType(.bfloat16)
            let actualBF16 = layer(xBF16)
            let scaledBF16 = xBF16.asType(.float32) * tVec.asType(.float32)
            let rotBF16 = matmul(scaledBF16.reshaped(rows, inDim / block, block), h32).reshaped(rows, inDim).asType(.bfloat16)
            let expectedBF16 = (matmul(rotBF16.asType(.float32), wDeq.T) + bias.asType(.float32)).asType(.bfloat16)
            eval(actualBF16, expectedBF16)
            let relScale = max(Float(1.0), abs(expectedBF16.asType(.float32)).max().item(Float.self))
            #expect(Self.maxAbsDiff(actualBF16, expectedBF16) / relScale < 2e-2)
        }
    }

    @Test("hermitdave/macaq-mlx synthesizes ones pre_scale when has_t=false and matches Hadamard MXFP4 reference")
    func hermitdaveNoTSynthesizesOnesAndMatchesReference() throws {
        let (inDim, outDim, block) = (64, 48, 32)
        let q = MLX.quantized(
            MLXRandom.normal([outDim, inDim], key: MLXRandom.key(1359)).asType(.bfloat16),
            groupSize: 32, bits: 4, mode: .mxfp4)
        eval(q.wq, q.scales)
        let h32 = Self.denseHadamardMatrix(size: block)
        let wDeq = dequantized(q.wq, scales: q.scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4).asType(.float32)
        let modulePath = "language_model.model.layers.0.mlp.gate_proj"
        let noTSpec = HermitdaveMACaQModuleSpec(block: block, hasT: false, rotate: true)
        let noTTensors: [String: MLXArray] = [
            "model.layers.0.mlp.gate_proj.weight": q.wq,
            "model.layers.0.mlp.gate_proj.scales": q.scales,
        ]
        let noTLayer = try ExternalMACaQLoader.makeHermitdaveLinear(
            modulePath: modulePath, spec: noTSpec, tensors: noTTensors)
        noTLayer.train(false)
        let xNoT = MLXRandom.normal([2, inDim], key: MLXRandom.key(1360)).asType(.float32)
        let outNoT = noTLayer(xNoT)
        let refNoT = matmul(matmul(xNoT.reshaped(2, inDim / block, block), h32).reshaped(2, inDim), wDeq.T)
        eval(outNoT, refNoT)
        #expect(Self.maxAbsDiff(outNoT, refNoT) < 1e-3)
    }

    @Test("huawei-csl/MACaQ MACaQDiffusersLinear repacks U8->U32 and matches dense reference with B_inv_T, SVD residual, and bias")
    func huaweiDiffusersDirectoryLoadAndForwardParity() throws {
        let (inDim, outDim, block, rank) = (64, 48, 32, 4)
        let fix = try Self.writeDiffusersFixture(inDim: inDim, outDim: outDim, block: block, rank: rank)
        defer { try? FileManager.default.removeItem(at: fix.dir) }

        let repackedGPU = try ExternalMACaQLoader.repackPackedBytesToUInt32(
            fix.wPackedU8, outFeatures: outDim, inFeatures: inDim)
        eval(repackedGPU)
        #expect(repackedGPU.asArray(UInt32.self) == fix.u32Host)

        let loaded = try ExternalMACaQLoader.loadDiffusersLayers(from: fix.dir)
        #expect(loaded.manifest.transformerClass == .flux2)
        let modA = try #require(loaded.layers["transformer_blocks.0.attn.to_q"])
        let modB = try #require(loaded.layers["transformer_blocks.0.attn.to_out"])
        modA.train(false)
        modB.train(false)

        let wDeq = dequantized(fix.wq, scales: fix.scales, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4).asType(.float32)
        let x = MLXRandom.normal([2, 5, inDim], key: MLXRandom.key(2352)).asType(.float32)
        let actualA = modA(x)
        let xRot = matmul((x * fix.preScale.asType(.float32)).reshaped(2, 5, inDim / block, block), fix.bInvT.asType(.float32)).reshaped(2, 5, inDim)
        let yQ = matmul(xRot, wDeq.T)
        let ySVD = matmul(matmul(x, fix.svdDown.asType(.float32).T), fix.svdUp.asType(.float32).T)
        let expectedA = yQ + ySVD + fix.bias.asType(.float32)
        let denseCheckA = matmul(x, modA.unrotatedDenseWeight().T) + fix.bias.asType(.float32)
        eval(actualA, expectedA, denseCheckA)
        #expect(Self.maxAbsDiff(actualA, expectedA) < 1e-3)
        #expect(Self.maxAbsDiff(actualA, denseCheckA) < 1e-3)

        let actualB = modB(x)
        eval(actualB, yQ)
        #expect(Self.maxAbsDiff(actualB, yQ) < 1e-3)

        let emptyOut = modA(MLXArray.zeros([0, inDim], dtype: .float32))
        eval(emptyOut)
        #expect(emptyOut.shape == [0, outDim])
    }

    @Test("ExternalMACaQLoader installs hermitdave and diffusers MACaQ layers onto TinyModel(.qwen3) and rejects mismatches")
    func installsExternalLayersOnTinyModel() throws {
        let model = try TinyModel.make(.qwen3)
        let hermitManifest = HermitdaveMACaQManifest(
            block: 32, alpha: 1.0, flips: 64,
            modules: ["language_model.model.layers.0.mlp.gate_proj": HermitdaveMACaQModuleSpec(block: 32, hasT: true, rotate: true)])
        try ExternalMACaQLoader.installHermitdave(hermitManifest, in: model)
        let afterHermit = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        let installedGate = afterHermit["model.layers.0.mlp.gate_proj"] as? MACaQQuantizedLinear
        #expect(installedGate != nil)
        #expect(installedGate?.mode == .mxfp4 && installedGate?.hadamardBlock == 32)

        let upSpec = HuaweiDiffusersLayerSpec(inFeatures: 64, outFeatures: 128, bias: false, svdRank: 0, blockSize: 32)
        let wUp = MLX.quantized(MLXRandom.normal([128, 64], key: MLXRandom.key(3347)).asType(.bfloat16), groupSize: 32, bits: 4, mode: .mxfp4)
        let diffLayer = try MACaQDiffusersLinear.make(
            spec: upSpec,
            weights: MACaQDiffusersLayerWeights(
                packed: MACaQPackedWeights(weight: wUp.wq, scales: wUp.scales),
                preScale: MLXArray.ones([64], dtype: .bfloat16),
                bInvT: Self.householderOrthogonalMatrix(size: 32).asType(.bfloat16)))
        try ExternalMACaQLoader.installDiffusers(["language_model.model.layers.0.mlp.up_proj": diffLayer], in: model)
        let afterDiff = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        #expect(afterDiff["model.layers.0.mlp.up_proj"] is MACaQDiffusersLinear)

        #expect(throws: BasaltError.self) {
            try ExternalMACaQLoader.installDiffusers(["model.layers.0.mlp.down_proj": diffLayer], in: model)
        }
    }
}

private extension ExternalMACaQCompat1347MLXTests {
    static let sampleSHA256 = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"

    struct DiffusersFixture {
        let dir: URL
        let wq: MLXArray
        let scales: MLXArray
        let preScale: MLXArray
        let bInvT: MLXArray
        let svdDown: MLXArray
        let svdUp: MLXArray
        let bias: MLXArray
        let wPackedU8: MLXArray
        let u32Host: [UInt32]
    }

    static func denseHadamardMatrix(size: Int) -> MLXArray {
        var rows = [[Float]](repeating: [Float](repeating: 0, count: size), count: size)
        let scale = 1.0 / Float(size).squareRoot()
        for r in 0 ..< size {
            for c in 0 ..< size {
                let bits = (r & c).nonzeroBitCount
                rows[r][c] = (bits.isMultiple(of: 2) ? 1.0 : -1.0) * scale
            }
        }
        return MLXArray(rows.flatMap { $0 }, [size, size])
    }

    static func householderOrthogonalMatrix(size: Int) -> MLXArray {
        let v = (0 ..< size).map { idx -> Float in
            let angle = Float(idx + 1) * 0.37
            return Foundation.sin(angle) + 0.25 * Foundation.cos(angle * 1.7)
        }
        let normSq = v.reduce(Float(0)) { $0 + $1 * $1 }
        var flat = [Float](repeating: 0, count: size * size)
        for r in 0 ..< size {
            for c in 0 ..< size {
                let eyeVal: Float = r == c ? 1.0 : 0.0
                flat[r * size + c] = eyeVal - 2.0 * v[r] * v[c] / normSq
            }
        }
        return MLXArray(flat, [size, size])
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func writeDiffusersFixture(
        inDim: Int, outDim: Int, block: Int, rank: Int
    ) throws -> DiffusersFixture {
        let wDense = MLXRandom.normal([outDim, inDim], key: MLXRandom.key(2347)).asType(.bfloat16)
        let q = MLX.quantized(wDense, groupSize: 32, bits: 4, mode: .mxfp4)
        eval(q.wq, q.scales)
        let u32Host = q.wq.asArray(UInt32.self)
        let u8Host = try ExternalMACaQNibbleRepack.unpackUInt32ToUInt8LittleEndian(
            u32Host, rows: outDim, wordCols: inDim / 8)
        let wPackedU8 = MLXArray(u8Host, [outDim, inDim / 2])
        let preScale = MLXRandom.uniform(low: 0.5, high: 1.5, [inDim], key: MLXRandom.key(2348)).asType(.bfloat16)
        let bInvT = householderOrthogonalMatrix(size: block).asType(.bfloat16)
        let svdDown = (MLXRandom.normal([rank, inDim], key: MLXRandom.key(2349)) * Float(0.2)).asType(.bfloat16)
        let svdUp = (MLXRandom.normal([outDim, rank], key: MLXRandom.key(2350)) * Float(0.2)).asType(.bfloat16)
        let bias = MLXRandom.normal([outDim], key: MLXRandom.key(2351)).asType(.bfloat16)
        eval(preScale, bInvT, svdDown, svdUp, bias)
        let dir = FileManager.default.temporaryDirectory.appending(component: "macaq-diff-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let manifest = HuaweiDiffusersMACaQManifest(
            transformerClass: .flux2,
            configSHA256: sampleSHA256,
            blockSize: block,
            layers: [
                "transformer_blocks.0.attn.to_q": HuaweiDiffusersLayerSpec(inFeatures: inDim, outFeatures: outDim, bias: true, svdRank: rank, blockSize: block),
                "transformer_blocks.0.attn.to_out": HuaweiDiffusersLayerSpec(inFeatures: inDim, outFeatures: outDim, bias: false, svdRank: 0, blockSize: block),
            ])
        try JSONEncoder().encode(manifest).write(to: dir.appending(component: "macaq.json"))
        let saved: [String: MLXArray] = [
            "transformer_blocks.0.attn.to_q.W_packed": wPackedU8,
            "transformer_blocks.0.attn.to_q.W_scales": q.scales,
            "transformer_blocks.0.attn.to_q.pre_scale": preScale,
            "transformer_blocks.0.attn.to_q.B_inv_T": bInvT,
            "transformer_blocks.0.attn.to_q.svd_down": svdDown,
            "transformer_blocks.0.attn.to_q.svd_up": svdUp,
            "transformer_blocks.0.attn.to_q.bias": bias,
            "transformer_blocks.0.attn.to_out.W_packed": wPackedU8,
            "transformer_blocks.0.attn.to_out.W_scales": q.scales,
            "transformer_blocks.0.attn.to_out.pre_scale": preScale,
            "transformer_blocks.0.attn.to_out.B_inv_T": bInvT,
        ]
        try MLX.save(arrays: saved, url: dir.appending(component: "model.safetensors"))
        return DiffusersFixture(
            dir: dir, wq: q.wq, scales: q.scales, preScale: preScale,
            bInvT: bInvT, svdDown: svdDown, svdUp: svdUp, bias: bias,
            wPackedU8: wPackedU8, u32Host: u32Host)
    }
}

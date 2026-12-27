import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

enum GlimmerDFlashFixtures {
    static func realSeudonymConfigData() throws -> Data {
        let json: [String: Any] = [
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 6656,
            "intermediate_size": 19_968,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
            "rope_parameters": ["rope_theta": 500_000.0, "rope_type": "default"],
            "vocab_size": 202_048,
            "is_causal": false,
            "num_target_layers": 52,
            "sliding_window": 2048,
            "use_sliding_window": true,
            "layer_types": Array(repeating: "sliding_attention", count: 5),
            "dflash_config": [
                "block_size": 16,
                "mask_token_id": 201_818,
                "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
            ],
            "quantization_config": ["group_size": 64, "bits": 4, "mode": "affine"],
        ]
        return try JSONSerialization.data(withJSONObject: json)
    }

    static func q4Bytes(rows: Int, cols: Int, seed: UInt32) -> Data {
        let blocksPerRow = cols / 32
        var bytes = [UInt8]()
        bytes.reserveCapacity(rows * blocksPerRow * 18)
        let scaleBits = Float16(0.25).bitPattern.littleEndian
        let loByte = UInt8(truncatingIfNeeded: scaleBits)
        let hiByte = UInt8(truncatingIfNeeded: scaleBits >> 8)
        for r in 0 ..< rows {
            for b in 0 ..< blocksPerRow {
                bytes.append(loByte)
                bytes.append(hiByte)
                for j in 0 ..< 16 {
                    let lo = UInt8((UInt32(r) * 7 + UInt32(b) * 3 + UInt32(j) + seed) % 15)
                    let hi = UInt8((UInt32(r) * 11 + UInt32(b) * 5 + UInt32(j) * 2 + seed + 3) % 15)
                    bytes.append(lo | (hi << 4))
                }
            }
        }
        return Data(bytes)
    }

    static func q8Bytes(rows: Int, cols: Int, seed: UInt32) -> Data {
        let blocksPerRow = cols / 32
        var bytes = [UInt8]()
        bytes.reserveCapacity(rows * blocksPerRow * 34)
        let scaleBits = Float16(0.0625).bitPattern.littleEndian
        let loByte = UInt8(truncatingIfNeeded: scaleBits)
        let hiByte = UInt8(truncatingIfNeeded: scaleBits >> 8)
        for r in 0 ..< rows {
            for b in 0 ..< blocksPerRow {
                bytes.append(loByte)
                bytes.append(hiByte)
                for j in 0 ..< 32 {
                    let signed = Int8(Int((UInt32(r) * 5 + UInt32(b) * 3 + UInt32(j) + seed) % 19) - 9)
                    bytes.append(UInt8(bitPattern: signed))
                }
            }
        }
        return Data(bytes)
    }

    static func f32Bytes(_ values: [Float]) -> Data {
        var out = Data(capacity: values.count * 4)
        for v in values {
            var bits = v.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { out.append(contentsOf: $0) }
        }
        return out
    }

    static func tinyGGUFMetadata(targetLayers: [Int] = [1, 3], arch: String = "dflash") -> [(key: String, value: GGUFValue)] {
        [
            ("general.architecture", .string(arch)),
            ("dflash.block_count", .uint(1)),
            ("dflash.embedding_length", .uint(64)),
            ("dflash.feed_forward_length", .uint(128)),
            ("dflash.attention.head_count", .uint(4)),
            ("dflash.attention.head_count_kv", .uint(2)),
            ("dflash.attention.key_length", .uint(32)),
            ("dflash.attention.value_length", .uint(32)),
            ("dflash.attention.causal", .bool(false)),
            ("dflash.rope.freq_base", .float(500_000.0)),
            ("dflash.attention.layer_norm_rms_epsilon", .float(1e-5)),
            ("dflash.block_size", .uint(16)),
            ("dflash.conv_kernel_size", .uint(2)),
            ("dflash.conv_group_size", .uint(16)),
            ("dflash.selector_rank", .uint(32)),
            ("dflash.selector_top_k", .uint(8)),
            ("dflash.target_layers", .array(targetLayers.map { .int(Int64($0)) })),
            ("dflash.attention.sliding_window", .uint(64)),
            ("dflash.attention.sliding_window_pattern", .array([.bool(true)])),
            ("tokenizer.ggml.mask_token_id", .uint(1)),
        ]
    }

    static func writeTinyGGUFDraft(
        to url: URL, targetLayers: [Int] = [1, 3], arch: String = "dflash"
    ) throws -> (qBytes: Data, kBytes: Data) {
        let qRaw = q4Bytes(rows: 128, cols: 64, seed: 17)
        let kRaw = q4Bytes(rows: 64, cols: 64, seed: 41)
        let ones64 = f32Bytes(Array(repeating: Float(1.0), count: 64))
        let ones32 = f32Bytes(Array(repeating: Float(1.0), count: 32))
        let convBase = f32Bytes((0 ..< 256).map { $0 < 64 || ($0 >= 128 && $0 < 192) ? Float(1.0) : Float(0.0) })
        let convProj = f32Bytes((0 ..< (16 * 64)).map { Float(($0 % 9) - 4) * 0.01 })
        let selHidden = f32Bytes((0 ..< (32 * 64)).map { Float(($0 % 11) - 5) * 0.01 })
        let tensors: [GGUFWriterTensor] = [
            GGUFWriterTensor(name: "fc.weight", type: .q4_0, dims: [128, 64], payload: q4Bytes(rows: 64, cols: 128, seed: 3)),
            GGUFWriterTensor(name: "enc.output_norm.weight", type: .f32, dims: [64], payload: ones64),
            GGUFWriterTensor(name: "output_norm.weight", type: .f32, dims: [64], payload: ones64),
            GGUFWriterTensor(name: "selector_hidden.weight", type: .f32, dims: [64, 32], payload: selHidden),
            GGUFWriterTensor(name: "selector_predecessor.weight", type: .q4_0, dims: [32, 256], payload: q4Bytes(rows: 256, cols: 32, seed: 53)),
            GGUFWriterTensor(name: "selector_successor.weight", type: .q4_0, dims: [32, 256], payload: q4Bytes(rows: 256, cols: 32, seed: 67)),
            GGUFWriterTensor(name: "blk.0.attn_norm.weight", type: .f32, dims: [64], payload: ones64),
            GGUFWriterTensor(name: "blk.0.ffn_norm.weight", type: .f32, dims: [64], payload: ones64),
            GGUFWriterTensor(name: "blk.0.attn_q.weight", type: .q4_0, dims: [64, 128], payload: qRaw),
            GGUFWriterTensor(name: "blk.0.attn_k.weight", type: .q4_0, dims: [64, 64], payload: kRaw),
            GGUFWriterTensor(name: "blk.0.attn_v.weight", type: .q4_0, dims: [64, 64], payload: q4Bytes(rows: 64, cols: 64, seed: 79)),
            GGUFWriterTensor(name: "blk.0.attn_output.weight", type: .q4_0, dims: [128, 64], payload: q4Bytes(rows: 64, cols: 128, seed: 83)),
            GGUFWriterTensor(name: "blk.0.attn_q_norm.weight", type: .f32, dims: [32], payload: ones32),
            GGUFWriterTensor(name: "blk.0.attn_k_norm.weight", type: .f32, dims: [32], payload: ones32),
            GGUFWriterTensor(name: "blk.0.ffn_gate.weight", type: .q4_0, dims: [64, 128], payload: q4Bytes(rows: 128, cols: 64, seed: 89)),
            GGUFWriterTensor(name: "blk.0.ffn_up.weight", type: .q4_0, dims: [64, 128], payload: q4Bytes(rows: 128, cols: 64, seed: 97)),
            GGUFWriterTensor(name: "blk.0.ffn_down.weight", type: .q8_0, dims: [128, 64], payload: q8Bytes(rows: 64, cols: 128, seed: 101)),
            GGUFWriterTensor(name: "blk.0.attn_conv_base", type: .f32, dims: [64, 2, 2], payload: convBase),
            GGUFWriterTensor(name: "blk.0.attn_conv_proj.weight", type: .f32, dims: [64, 16], payload: convProj),
            GGUFWriterTensor(name: "blk.0.ffn_conv_base", type: .f32, dims: [64, 2, 2], payload: convBase),
            GGUFWriterTensor(name: "blk.0.ffn_conv_proj.weight", type: .f32, dims: [64, 16], payload: convProj),
        ]
        let encoded = try GGUFWriterCore.encode(metadata: tinyGGUFMetadata(targetLayers: targetLayers, arch: arch), tensors: tensors)
        try encoded.write(to: url)
        return (qRaw, kRaw)
    }
}

extension GlimmerDFlashFixtures {
    static func writeTinyMLXDraft(to dir: URL, weightSuffixCodebooks: Bool = true) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var cfg = DFlash2Config(hiddenSize: 64, numHiddenLayers: 1, numAttentionHeads: 4, blockSize: 16, maskTokenId: 1, targetLayerIds: [0, 2])
        cfg.targetHiddenSize = 64
        cfg.numKeyValueHeads = 2
        cfg.intermediateSize = 128
        cfg.headDimOverride = 32
        cfg.useDynamicConv = true
        cfg.convGroupSize = 16
        cfg.useCandidateSelector = true
        cfg.selectorRank = 32
        cfg.selectorTopK = 8
        cfg.selectorVocabSize = 256
        cfg.attentionWindow = 64
        cfg.ringSize = 80
        cfg.layerTypes = ["sliding_attention"]
        let draft = withRandomState(MLXRandom.RandomState(seed: 1780)) { DFlash2DraftModel(cfg) }
        let quantizePaths: Set<String> = [
            "fc", "layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.0.self_attn.v_proj",
            "layers.0.self_attn.o_proj", "layers.0.mlp.gate_proj", "layers.0.mlp.up_proj", "layers.0.mlp.down_proj",
        ]
        var arrays: [String: MLXArray] = [:]
        for (key, value) in draft.parameters().flattened() {
            if key.hasSuffix(".weight"), quantizePaths.contains(String(key.dropLast(".weight".count))) {
                let base = String(key.dropLast(".weight".count))
                let (wq, s, b) = MLX.quantized(value.asType(.bfloat16), groupSize: 32, bits: 4, mode: .affine)
                arrays["\(base).weight"] = wq
                arrays["\(base).scales"] = s.asType(.bfloat16)
                if let b { arrays["\(base).biases"] = b.asType(.bfloat16) }
            } else if weightSuffixCodebooks && (key == "candidate_selector.predecessor_codebook" || key == "candidate_selector.successor_codebook") {
                arrays["\(key).weight"] = value.asType(.bfloat16)
            } else {
                arrays[key] = value.asType(.bfloat16)
            }
        }
        try save(arrays: arrays, url: dir.appending(component: "model.safetensors"))
        try JSONSerialization.data(withJSONObject: tinyMLXDraftConfigJSON()).write(to: dir.appending(component: "config.json"))
    }

    private static func tinyMLXDraftConfigJSON() -> [String: Any] {
        [
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-5,
            "rope_parameters": ["rope_theta": 500_000.0, "rope_type": "default"],
            "vocab_size": 256,
            "is_causal": false,
            "num_target_layers": 4,
            "sliding_window": 64,
            "use_sliding_window": true,
            "layer_types": ["sliding_attention"],
            "dflash_config": [
                "block_size": 16,
                "mask_token_id": 1,
                "target_layer_ids": [0, 2],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 32,
                "selector_top_k": 8,
            ],
            "quantization_config": ["group_size": 32, "bits": 4, "mode": "affine"],
        ]
    }

    static func referenceLayerOutputs(_ glimmer: MuseGlimmerTextModel, tokens: MLXArray) -> [MLXArray] {
        var h = glimmer.model.embedNorm(glimmer.model.embedTokens(tokens))
        let seqLen = h.dim(1)
        let fullMask = makeAttentionMask(n: seqLen, cache: nil, windowSize: nil)
        let slidingMask = makeAttentionMask(n: seqLen, cache: nil, windowSize: glimmer.configuration.slidingWindow)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity(glimmer.model.layers.count)
        for layer in glimmer.model.layers {
            h = layer(h, mask: layer.isSliding ? slidingMask : fullMask, cache: nil)
            outputs.append(h)
        }
        return outputs
    }

    static func plainTokens(_ model: any LanguageModel, prompt: [Int32], parameters: GenerateParameters) throws -> [Int] {
        var iter = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model, parameters: parameters)
        var out: [Int] = []
        while let tok = iter.next() { out.append(tok) }
        return out
    }

    static func makeContext(for model: any LanguageModel) -> ModelContext {
        ModelContext(
            configuration: ModelConfiguration(id: "tiny-muse-glimmer"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        )
    }
}

private final class GlimmerScriptedDrafter: Module, MTPDrafterModel {
    enum Mode { case exact, partialFirst, allWrong }

    let continuation: [Int]
    let promptLength: Int
    let mode: Mode
    let maximumBlockSize: Int? = 4
    let requiresSharedTargetKV = false
    let requiresPromptPrefill = false
    let requiresGreedySampling = false

    init(continuation: [Int], promptLength: Int, mode: Mode) {
        (self.continuation, self.promptLength, self.mode) = (continuation, promptLength, mode)
        super.init()
    }

    func draftBlock(target _: any LanguageModel, input: MTPDraftInput, sampler _: any LogitSampler) -> MLXArray {
        let count = max(1, input.blockSize - 1)
        let start = input.queryOffset - promptLength + 1
        var ids: [Int32] = []
        ids.reserveCapacity(count)
        for offset in 0 ..< count {
            let idx = start + offset
            let truth = continuation.indices.contains(idx) ? continuation[idx] : 0
            let wrong = (truth + 17) % 256
            let chosen = switch mode {
            case .exact: truth
            case .partialFirst: offset == 0 ? truth : wrong
            case .allWrong: wrong
            }
            ids.append(Int32(chosen))
        }
        return MLXArray(ids).reshaped(1, count).asType(input.lastToken.dtype)
    }
}

@Suite("Muse Glimmer 1.5 DFlash-2 GGUF/MLX loader, attachment, capabilities and speculative parity (#1780)", .serialized)
struct MuseGlimmerDFlash2Tests {
    @Test("Real pseudonym DFlash2DraftModel config parses explicit head_dim=128 (never H/heads) and rejects generic qwen3")
    func parsesRealSeudonymConfigAndRejectsGenericQwen3() throws {
        let targetGeo = DFlash2TargetGeometry(hiddenSize: 6656, numLayers: 52, vocabSize: 202_048)
        let cfg = try DFlash2GlimmerLoader.parseMLXConfig(data: try GlimmerDFlashFixtures.realSeudonymConfigData(), targetGeometry: targetGeo)
        #expect(cfg.hiddenSize == 6656)
        #expect(cfg.targetHiddenSize == 6656)
        #expect(cfg.intermediateSize == 19_968)
        #expect(cfg.numHiddenLayers == 5)
        #expect(cfg.numAttentionHeads == 32)
        #expect(cfg.numKeyValueHeads == 8)
        #expect(cfg.headDimOverride == 128)
        #expect(cfg.toLayerConfig().headDim == 128)
        #expect(cfg.toLayerConfig().headDim != cfg.hiddenSize / cfg.numAttentionHeads)
        #expect(cfg.blockSize == 16)
        #expect(cfg.maskTokenId == 201_818)
        #expect(cfg.targetLayerIds == [1, 13, 25, 37, 49])
        #expect(cfg.causalWithinBlock == false)
        #expect(cfg.useDynamicConv == true && cfg.convGroupSize == 16)
        #expect(cfg.useCandidateSelector == true && cfg.selectorRank == 256 && cfg.selectorTopK == 16 && cfg.selectorVocabSize == 202_048)
        #expect(cfg.attentionWindow == 2048 && cfg.ringSize == 2064)
        #expect(cfg.layerTypes == Array(repeating: "sliding_attention", count: 5))
        #expect(cfg.ropeTheta == 500_000.0 && cfg.rmsNormEps == 1e-5)

        let genericQwen3 = Data(#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":6656,"num_hidden_layers":5,"num_attention_heads":32,"intermediate_size":19968}"#.utf8)
        #expect(!DFlash2GlimmerLoader.isDFlash2DraftJSON(["architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"]))
        #expect(throws: BasaltError.self) {
            _ = try DFlash2GlimmerLoader.parseMLXConfig(data: genericQwen3, targetGeometry: targetGeo)
        }
    }

    @Test("GGUF tap normalization shifts [2,14,26,38,50] once to [1,13,25,37,49] and keeps draft Q/K NEOX unpermuted with SmallM strictly on eligible 4-bit affine")
    func ggufTapNormalizationNEOXAndSmallMEligibility() throws {
        let normalized = try DFlash2TapNormalization.normalizeGGUFTaps([2, 14, 26, 38, 50], targetLayerCount: 52)
        #expect(normalized == [1, 13, 25, 37, 49])

        let dir = FileManager.default.temporaryDirectory.appending(path: "glimmer-gguf-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let ggufURL = dir.appending(component: "dflash-muse-glimmer-q4_0.gguf")
        let (qBytes, kBytes) = try GlimmerDFlashFixtures.writeTinyGGUFDraft(to: ggufURL)

        let glimmer = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let loaded = try DFlash2GlimmerLoader.loadFromGGUF(url: ggufURL, rootDir: dir, target: glimmer, useSmallM: true)
        #expect(glimmer.dflashTargetLayerIds == [0, 2])
        #expect(glimmer.dflashTapStyle == .blockInput)
        #expect((DFlashAuxTargetModel.wrapIfNeeded(glimmer, drafter: loaded.drafter) as? MuseGlimmerTextModel) === glimmer)

        let adapter = try #require(DFlashAuxTargetModel.extractAdapter(from: loaded.drafter))
        let draft = adapter.draftModel
        #expect(draft.config.headDimOverride == 32 && draft.config.blockSize == 16 && draft.planCache.ndraftCap >= 16)
        #expect(draft.candidateSelector?.q4CodebookEnabled == true)

        let leaves = Dictionary(uniqueKeysWithValues: draft.leafModules().flattened())
        for eligible in ["fc", "layers.0.self_attn.q_proj", "layers.0.self_attn.k_proj", "layers.0.self_attn.v_proj", "layers.0.self_attn.o_proj", "layers.0.mlp.gate_proj", "layers.0.mlp.up_proj"] {
            #expect(leaves[eligible] is SmallMQuantizedLinear, "expected SmallMQuantizedLinear at \(eligible)")
        }
        let downProj = try #require(leaves["layers.0.mlp.down_proj"] as? QuantizedLinear)
        #expect(downProj.bits == 8 && !(downProj is SmallMQuantizedLinear))
        for densePath in ["layers.0.attention_conv.kernel_projection", "layers.0.mlp_conv.kernel_projection", "candidate_selector.hidden_projection"] {
            #expect(type(of: try #require(leaves[densePath])) == Linear.self)
        }

        let qLayer = try #require(leaves["layers.0.self_attn.q_proj"] as? QuantizedLinear)
        let kLayer = try #require(leaves["layers.0.self_attn.k_proj"] as? QuantizedLinear)
        let deqQ = MLX.dequantized(qLayer.weight, scales: qLayer.scales, biases: qLayer.biases, groupSize: qLayer.groupSize, bits: qLayer.bits, mode: .affine).asType(.float32)
        let deqK = MLX.dequantized(kLayer.weight, scales: kLayer.scales, biases: kLayer.biases, groupSize: kLayer.groupSize, bits: kLayer.bits, mode: .affine).asType(.float32)
        eval(deqQ, deqK)
        let gotQ = deqQ.asArray(Float.self), refQ = GGUFDequant.q4_0Floats(qBytes.bytes, count: 128 * 64)
        let gotK = deqK.asArray(Float.self), refK = GGUFDequant.q4_0Floats(kBytes.bytes, count: 64 * 64)
        try #require(gotQ.count == 128 * 64 && refQ.count == 128 * 64 && gotK.count == 64 * 64 && refK.count == 64 * 64)
        #expect((zip(gotQ, refQ).map { abs($0 - $1) }.max() ?? 1) < 1e-3)
        #expect((zip(gotK, refK).map { abs($0 - $1) }.max() ?? 1) < 1e-3)
        var permDiff: Float = 0
        for row in 0 ..< 32 {
            let interleavedRow = (row / 2) + (row % 2) * 16
            permDiff = max(permDiff, abs(gotQ[row * 64] - refQ[interleavedRow * 64]))
        }
        #expect(permDiff > 0.05)
    }

    @Test("MLX DFlash2DraftModel directory and contained HF Hub blobs load .weight codebooks and attach via engine")
    func mlxDirectoryAndContainedHubSnapshotLoad() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "glimmer-hub-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let rawDir = root.appending(path: "raw")
        try GlimmerDFlashFixtures.writeTinyMLXDraft(to: rawDir, weightSuffixCodebooks: true)

        let repoRoot = root.appending(path: "models--seudonym--tiny-glimmer-dflash2")
        let blobs = repoRoot.appending(path: "blobs")
        let snap = repoRoot.appending(path: "snapshots/dc2988fd")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: rawDir.appending(component: "config.json"), to: blobs.appending(component: "cfgblob"))
        try FileManager.default.copyItem(at: rawDir.appending(component: "model.safetensors"), to: blobs.appending(component: "wtblob"))
        try FileManager.default.createSymbolicLink(atPath: snap.appending(component: "config.json").path, withDestinationPath: "../../blobs/cfgblob")
        try FileManager.default.createSymbolicLink(atPath: snap.appending(component: "model.safetensors").path, withDestinationPath: "../../blobs/wtblob")

        let glimmer = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let loaded = try DFlash2GlimmerLoader.loadExplicitDrafter(
            path: "seudonym/tiny-glimmer-dflash2", target: glimmer, useSmallM: true, cacheRoot: root
        )
        #expect(glimmer.dflashTargetLayerIds == [0, 2])
        #expect(glimmer.dflashTapStyle == .output)
        let adapter = try #require(DFlashAuxTargetModel.extractAdapter(from: loaded.drafter))
        let firstLayer = try #require(adapter.draftModel.layers.first)
        #expect(firstLayer.attention.wq is SmallMQuantizedLinear)
        let attnConv = try #require(firstLayer.attentionConv)
        #expect(type(of: attnConv.kernelProjection) == Linear.self)

        let target2 = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        var spec = EngineConfiguration.standard
        spec.mtp = true
        spec.dflashPackPath = rawDir.path
        spec.smallMKernel = true
        let attached = MLXInferenceEngine.attachMTPDrafter(
            context: GlimmerDFlashFixtures.makeContext(for: target2),
            directory: rawDir,
            modelPath: "muse-glimmer-tiny",
            plan: .plain,
            spec: spec,
            logger: BasaltLogger(module: "MuseGlimmerDFlash2Tests")
        )
        #expect(attached != nil && target2.dflashTargetLayerIds == [0, 2])
    }
}

extension MuseGlimmerDFlash2Tests {
    @Test("Fail-closed rejection on missing, conflicting, malformed, out-of-range taps, duplicate keys, and symlink escapes (DJ-16/DJ-24)")
    func failClosedRejectionMatrix() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "glimmer-bad-\(UUID().uuidString)")
        let outside = FileManager.default.temporaryDirectory.appending(path: "glimmer-out-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outside)
        }

        let target = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let logger = BasaltLogger(module: "MuseGlimmerDFlash2Tests")
        for badExplicit in ["", "   ", "/nonexistent/glimmer-dflash.gguf", "seudonym/does-not-exist"] {
            var spec = EngineConfiguration.standard
            spec.mtp = true
            spec.dflashPackPath = badExplicit
            #expect(MLXInferenceEngine.attachMTPDrafter(context: GlimmerDFlashFixtures.makeContext(for: target), directory: dir, modelPath: "tiny", plan: .plain, spec: spec, logger: logger) == nil)
            #expect(throws: BasaltError.self) { _ = try DFlash2GlimmerLoader.loadExplicitDrafter(path: badExplicit, target: target, cacheRoot: dir) }
        }
        var conflict = EngineConfiguration.standard
        (conflict.mtp, conflict.dflashPackPath, conflict.mtpModel) = (true, "/tmp/a.gguf", "/tmp/b.gguf")
        #expect(MLXInferenceEngine.attachMTPDrafter(context: GlimmerDFlashFixtures.makeContext(for: target), directory: dir, modelPath: "tiny", plan: .plain, spec: conflict, logger: logger) == nil)
        #expect(target.dflashTargetLayerIds == nil)

        for badHF in [[], [-1], [4], [1, 1]] {
            #expect(throws: BasaltError.self) { _ = try DFlash2TapNormalization.validateHFTaps(badHF, targetLayerCount: 4) }
        }
        for badGGUF in [[], [0], [5], [2, 2]] {
            #expect(throws: BasaltError.self) { _ = try DFlash2TapNormalization.normalizeGGUFTaps(badGGUF, targetLayerCount: 4) }
        }
        #expect(throws: BasaltError.self) { _ = try DFlash2TapNormalization.validateHFTaps([52], targetLayerCount: 52) }
        #expect(throws: BasaltError.self) { _ = try DFlash2TapNormalization.normalizeGGUFTaps([53], targetLayerCount: 52) }

        let badGGUF = dir.appending(component: "dflash-bad-arch.gguf")
        _ = try GlimmerDFlashFixtures.writeTinyGGUFDraft(to: badGGUF, arch: "qwen3")
        #expect(throws: BasaltError.self) { _ = try DFlash2GlimmerLoader.loadFromGGUF(url: badGGUF, rootDir: dir, target: target) }

        let oobGGUF = dir.appending(component: "dflash-oob-tap.gguf")
        _ = try GlimmerDFlashFixtures.writeTinyGGUFDraft(to: oobGGUF, targetLayers: [1, 5])
        #expect(throws: BasaltError.self) { _ = try DFlash2GlimmerLoader.loadFromGGUF(url: oobGGUF, rootDir: dir, target: target) }

        let outsideGGUF = outside.appending(component: "dflash-outside.gguf")
        _ = try GlimmerDFlashFixtures.writeTinyGGUFDraft(to: outsideGGUF)
        let escapeLink = dir.appending(component: "dflash-escape.gguf")
        try FileManager.default.createSymbolicLink(atPath: escapeLink.path, withDestinationPath: outsideGGUF.path)
        #expect(throws: BasaltError.self) { _ = try DFlash2GlimmerLoader.loadFromGGUF(url: escapeLink, rootDir: dir, target: target) }

        let dupDir = dir.appending(path: "dup-codebook")
        try GlimmerDFlashFixtures.writeTinyMLXDraft(to: dupDir, weightSuffixCodebooks: true)
        var arrays = try loadArrays(url: dupDir.appending(component: "model.safetensors"))
        let predCodebook: MLXArray = try #require(arrays["candidate_selector.predecessor_codebook.weight"])
        arrays["candidate_selector.predecessor_codebook"] = predCodebook
        try save(arrays: arrays, url: dupDir.appending(component: "model.safetensors"))
        #expect(throws: BasaltError.self) { _ = try DFlash2GlimmerLoader.loadFromMLXDirectory(dupDir, rootDir: dupDir, target: target) }
    }

    @Test("ModelCapabilities enables .mtp on muse_glimmer_text while keeping all existing features and gating muse_glimmer VLM")
    func modelCapabilitiesGlimmerTextVsVLM() throws {
        let textCaps = try #require(ModelCapabilities.families["muse_glimmer_text"])
        let expected: Set<ModelCapabilities.Feature> = [
            .mtp, .batchedDecode, .kvQuantization, .kvZones, .kvHeadSplit,
            .quest, .speculativeLookup, .promptCacheReuse, .grammarJumpForward,
        ]
        #expect(textCaps.verified == expected)
        #expect(!textCaps.allows(.cacheBlend))

        for vlmKey in ["muse_glimmer", "muse-glimmer"] {
            let vlmCaps = try #require(ModelCapabilities.of(modelType: vlmKey))
            #expect(!vlmCaps.allows(.mtp))
            #expect(!vlmCaps.allows(.cacheBlend))
            #expect(vlmCaps.allows(.batchedDecode) && vlmCaps.allows(.kvQuantization) && vlmCaps.allows(.speculativeLookup))
        }
        let vlm = try #require(try TinyModel.make(.museGlimmer) as? MuseGlimmerVLM)
        #expect(!textCaps.resolving(for: vlm).allows(.mtp))
    }
}

extension MuseGlimmerDFlash2Tests {
    @Test("MuseGlimmerTextModel real tap values match manual layer outputs (output & blockInput) and preserve LMOutput.state")
    func realTapValuesAndAuxWrapperStatePreservation() throws {
        let glimmer = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let prompt = MLXArray([Int32(3), 17, 42, 88, 19]).reshaped(1, 5)
        let refs = GlimmerDFlashFixtures.referenceLayerOutputs(glimmer, tokens: prompt)
        try #require(refs.count >= 3)
        let expectedFused = concatenated([refs[0], refs[2]], axis: -1).asType(.float32)

        for style in [DFlashTapStyle.output, DFlashTapStyle.blockInput] {
            glimmer.dflashTargetLayerIds = [0, 2]
            glimmer.dflashTapStyle = style
            var state = LMOutput.State()
            state[mtpEmitFlagKey] = true
            let out = glimmer(LMInput.Text(tokens: prompt), cache: try glimmer.newCache(parameters: nil), state: state)
            let got = try #require(out.state?[mtpLastHiddenStatesKey]).asType(.float32)
            eval(expectedFused, got)
            #expect(got.shape == [1, 5, 128])
            #expect(abs(got).max().item(Float.self) > 1e-3)
            #expect(abs(got - expectedFused).max().item(Float.self) < 1e-4)
        }

        var auxCfg = DFlash2Config(hiddenSize: 64, numHiddenLayers: 1, numAttentionHeads: 4, blockSize: 4, maskTokenId: 1, targetLayerIds: [0, 2])
        auxCfg.targetHiddenSize = 64
        let wrapped = DFlashAuxTargetModel(inner: glimmer, config: auxCfg)
        var wrappedState = LMOutput.State()
        wrappedState[mtpEmitFlagKey] = true
        let wrappedOut = wrapped(LMInput.Text(tokens: prompt), cache: try wrapped.newCache(parameters: nil), state: wrappedState)
        let preMerged = try #require(wrappedOut.state?[mtpLastHiddenStatesKey]).asType(.float32)
        eval(preMerged, expectedFused)
        #expect(wrappedOut.state?[mtpEmitFlagKey] == true)
        #expect(abs(preMerged - expectedFused).max().item(Float.self) < 1e-4)

        glimmer.dflashTargetLayerIds = nil
        let probeOut = wrapped(LMInput.Text(tokens: prompt), cache: try wrapped.newCache(parameters: nil), state: wrappedState)
        let probed = try #require(probeOut.state?[mtpLastHiddenStatesKey]).asType(.float32)
        eval(probed, expectedFused)
        #expect(abs(probed - expectedFused).max().item(Float.self) < 1e-4)
    }

    @Test("End-to-end speculative rounds on TinyModel museGlimmerText match greedy, temp=0.7, accepted/partial/full rollback, and EOS (#228)")
    func endToEndSpeculativeRoundsRollbackEOSAndTemperature() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "glimmer-e2e-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let ggufURL = dir.appending(component: "dflash-tiny-q4_0.gguf")
        _ = try GlimmerDFlashFixtures.writeTinyGGUFDraft(to: ggufURL)
        let mlxDir = dir.appending(path: "mlx-draft")
        try GlimmerDFlashFixtures.writeTinyMLXDraft(to: mlxDir)

        let prompt: [Int32] = [3, 17, 42, 88, 19, 7]
        let greedyParams = GenerateParameters(maxTokens: 16, temperature: 0)
        let baseModel = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let greedyRef = try GlimmerDFlashFixtures.plainTokens(baseModel, prompt: prompt, parameters: greedyParams)
        try #require(greedyRef.count == 16)

        for isGGUF in [true, false] {
            let target = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
            let loaded = isGGUF
                ? try DFlash2GlimmerLoader.loadFromGGUF(url: ggufURL, rootDir: dir, target: target, useSmallM: true)
                : try DFlash2GlimmerLoader.loadFromMLXDirectory(mlxDir, rootDir: mlxDir, target: target, useSmallM: true)
            let runModel = DFlashAuxTargetModel.wrapIfNeeded(target, drafter: loaded.drafter)
            var iter = try MTPSpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray(prompt)), mainModel: runModel, drafter: loaded.drafter, parameters: greedyParams, blockSize: 16
            )
            var out: [Int] = []
            while let tok = iter.next() { out.append(tok) }
            #expect(out == greedyRef)
            #expect(iter.passthroughReason == nil && iter.proposedCount > 0)
        }

        try await verifyScriptedRollbackAndEOS(prompt: prompt, greedyRef: greedyRef)
        try verifyTemperature07Parity(prompt: prompt, ggufURL: ggufURL, rootDir: dir)
    }
}

private extension MuseGlimmerDFlash2Tests {
    func verifyScriptedRollbackAndEOS(prompt: [Int32], greedyRef: [Int]) async throws {
        let greedyParams = GenerateParameters(maxTokens: 12, temperature: 0)
        let ref12 = Array(greedyRef.prefix(12))
        for mode in [GlimmerScriptedDrafter.Mode.exact, .partialFirst, .allWrong] {
            let target = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
            target.dflashTargetLayerIds = [0, 2]
            let drafter = GlimmerScriptedDrafter(continuation: greedyRef, promptLength: prompt.count, mode: mode)
            var iter = try MTPSpeculativeTokenIterator(
                input: LMInput(tokens: MLXArray(prompt)), mainModel: target, drafter: drafter, parameters: greedyParams, blockSize: 4
            )
            var out: [Int] = []
            while let tok = iter.next() { out.append(tok) }
            #expect(out == ref12 && iter.passthroughReason == nil && iter.proposedCount > 0)
            switch mode {
            case .exact: #expect(iter.acceptedCount == iter.proposedCount)
            case .partialFirst: #expect(iter.acceptedCount > 0 && iter.acceptedCount < iter.proposedCount)
            case .allWrong: #expect(iter.acceptedCount == 0)
            }
        }

        let eosIdx = try #require(greedyRef.indices.dropFirst().first { idx in
            idx % 4 != 0 && !greedyRef[..<idx].contains(greedyRef[idx])
        })
        let eosToken = greedyRef[eosIdx]
        let eosTarget = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        eosTarget.dflashTargetLayerIds = [0, 2]
        let eosCache = try eosTarget.newCache(parameters: nil)
        let eosIter = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            mainModel: eosTarget,
            drafter: GlimmerScriptedDrafter(continuation: greedyRef, promptLength: prompt.count, mode: .exact),
            mainCache: eosCache,
            parameters: greedyParams,
            blockSize: 4
        )
        let (stream, task) = generateTask(
            promptTokenCount: prompt.count,
            modelConfiguration: ModelConfiguration(id: "glimmer-eos", eosTokenIds: [eosToken]),
            tokenizer: ByteTokenizer(),
            iterator: eosIter
        )
        var completion: GenerateCompletionInfo?
        for await event in stream {
            if case .info(let info) = event { completion = info }
        }
        await task.value
        #expect(completion?.stopReason == .stop)
        #expect(eosCache.allSatisfy { $0.offset == prompt.count + eosIdx + 1 })
        let refCache = try eosTarget.newCache(parameters: nil)
        let prefixTokens = prompt + greedyRef[...eosIdx].map(Int32.init)
        eval(eosTarget(MLXArray(prefixTokens).reshaped(1, prefixTokens.count), cache: refCache))
        let probe = MLXArray([Int32(greedyRef[min(eosIdx + 1, greedyRef.count - 1)])]).reshaped(1, 1)
        let eosNext = eosTarget(probe, cache: eosCache).asType(.float32)
        let refNext = eosTarget(probe, cache: refCache).asType(.float32)
        eval(eosNext, refNext)
        #expect(abs(eosNext - refNext).max().item(Float.self) < 1e-4)
    }

    func verifyTemperature07Parity(prompt: [Int32], ggufURL: URL, rootDir: URL) throws {
        let params42 = GenerateParameters(maxTokens: 16, temperature: 0.7, topP: 0.9, seed: 42)
        let params99 = GenerateParameters(maxTokens: 16, temperature: 0.7, topP: 0.9, seed: 99)
        let plainModel = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let plain42 = try GlimmerDFlashFixtures.plainTokens(plainModel, prompt: prompt, parameters: params42)
        let plain99 = try GlimmerDFlashFixtures.plainTokens(plainModel, prompt: prompt, parameters: params99)
        #expect(plain42 != plain99)

        let specTarget = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        let loaded = try DFlash2GlimmerLoader.loadFromGGUF(url: ggufURL, rootDir: rootDir, target: specTarget, useSmallM: false)
        var iter = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(prompt)), mainModel: specTarget, drafter: loaded.drafter, parameters: params42, blockSize: 4
        )
        var spec42: [Int] = []
        while let tok = iter.next() { spec42.append(tok) }
        #expect(spec42 == plain42)
        #expect(iter.passthroughReason == nil && iter.proposedCount > 0)
    }
}

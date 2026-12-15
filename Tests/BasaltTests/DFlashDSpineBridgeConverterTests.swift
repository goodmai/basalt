import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum BridgeFixture {
    static let hidden = 64
    static let heads = 4
    static let kvHeads = 2
    static let headDim = 16
    static let intermediate = 128
    static let codeSize = 32
    static let rank = 16
    static let vocab = 96
    static let layers = 3
    static let taps = [1, 4, 7]
    static let maskToken = 95
    static let eps: Float = 1e-6
    static let theta: Float = 10_000_000.0

    static func tensor(_ shape: [Int], seedOffset: Int, scale: Float = 0.2, dtype: DType = .bfloat16) -> MLXArray {
        let count = shape.reduce(1, *)
        let values: [Float] = (0 ..< count).map { idx in
            let phase = Float((idx + seedOffset * 19) % 97) - 48.0
            return (sinf(phase * 0.13) * 0.75 + cosf(Float(idx) * 0.07) * 0.25) * scale
        }
        return MLXArray(values).reshaped(shape).asType(dtype)
    }

    static func onesPerturbed(_ count: Int, seedOffset: Int, dtype: DType = .bfloat16) -> MLXArray {
        let values: [Float] = (0 ..< count).map { idx in
            1.0 + 0.1 * sinf(Float(idx + seedOffset * 13) * 0.17)
        }
        return MLXArray(values).asType(dtype)
    }

    static func tencentConfig() -> [String: TopologyConfigValue] {
        [
            "architectures": .array([.string("DFlashDraftModel")]),
            "attention_bias": .bool(false),
            "block_size": .int(16),
            "draft_vocab_size": .int(vocab),
            "vocab_size": .int(vocab),
            "code_bridge_second_pass": .object([
                "first_exact": .int(layers - 1),
                "head_topk": .int(16),
                "mode": .string("serial_table"),
            ]),
            "dflash_config": .object([
                "draft_block_causal": .bool(true),
                "mask_token_id": .int(maskToken),
                "selected_prefix_code_bridge": .object([
                    "code_size": .int(codeSize),
                    "eps": .double(1e-6),
                    "kappa": .int(10),
                    "rank": .int(rank),
                ]),
                "selected_prefix_decode_mode": .string("serial"),
                "selected_prefix_feature_layers": .array((1 ... layers).map { .int($0) }),
                "selected_prefix_feature_write_mode": .string("independent"),
                "selected_prefix_feature_writes": .bool(true),
                "selected_prefix_last_write_refine": .object([
                    "head_topk": .int(16),
                    "kind": .string("exact_sender"),
                    "version": .int(1),
                    "weight": .int(1),
                ]),
                "selected_prefix_terminal": .bool(false),
                "target_layer_ids": .array(taps.map { .int($0) }),
            ]),
            "head_dim": .int(headDim),
            "hidden_act": .string("silu"),
            "hidden_size": .int(hidden),
            "intermediate_size": .int(intermediate),
            "is_causal": .bool(true),
            "layer_types": .array(Array(repeating: .string("sliding_attention"), count: layers)),
            "num_attention_heads": .int(heads),
            "num_hidden_layers": .int(layers),
            "num_key_value_heads": .int(kvHeads),
            "rms_norm_eps": .double(1e-6),
            "rope_theta": .int(10_000_000),
            "rope_scaling": .null,
            "sliding_window": .int(8192),
            "tie_word_embeddings": .bool(false),
        ]
    }

    static func tencentWeights(numLayers: Int = layers, dtype: DType = .bfloat16, modelPrefix: Bool = false) -> [String: MLXArray] {
        var weights: [String: MLXArray] = [
            "fc.weight": tensor([hidden, taps.count * hidden], seedOffset: 1, dtype: dtype),
            "hidden_norm.weight": onesPerturbed(hidden, seedOffset: 2, dtype: dtype),
            "norm.weight": onesPerturbed(hidden, seedOffset: 3, dtype: dtype),
            "draft_block_causal_version": MLXArray(Int64(1)),
            "last_write_refine_version": MLXArray(Int64(1)),
        ]
        for layer in 0 ..< numLayers {
            let p = "layers.\(layer)."
            let base = 10 + layer * 12
            weights[p + "input_layernorm.weight"] = onesPerturbed(hidden, seedOffset: base + 1, dtype: dtype)
            weights[p + "post_attention_layernorm.weight"] = onesPerturbed(hidden, seedOffset: base + 2, dtype: dtype)
            weights[p + "self_attn.q_norm.weight"] = onesPerturbed(headDim, seedOffset: base + 3, dtype: dtype)
            weights[p + "self_attn.k_norm.weight"] = onesPerturbed(headDim, seedOffset: base + 4, dtype: dtype)
            weights[p + "self_attn.q_proj.weight"] = tensor([heads * headDim, hidden], seedOffset: base + 5, dtype: dtype)
            weights[p + "self_attn.k_proj.weight"] = tensor([kvHeads * headDim, hidden], seedOffset: base + 6, dtype: dtype)
            weights[p + "self_attn.v_proj.weight"] = tensor([kvHeads * headDim, hidden], seedOffset: base + 7, dtype: dtype)
            weights[p + "self_attn.o_proj.weight"] = tensor([hidden, heads * headDim], seedOffset: base + 8, dtype: dtype)
            weights[p + "mlp.gate_proj.weight"] = tensor([intermediate, hidden], seedOffset: base + 9, dtype: dtype)
            weights[p + "mlp.up_proj.weight"] = tensor([intermediate, hidden], seedOffset: base + 10, dtype: dtype)
            weights[p + "mlp.down_proj.weight"] = tensor([hidden, intermediate], seedOffset: base + 11, dtype: dtype)
        }
        let b = "selected_prefix_bridge."
        weights[b + "codebook"] = tensor([vocab, codeSize], seedOffset: 80, scale: 1.0 / sqrtf(Float(codeSize)), dtype: dtype)
        weights[b + "read_weight"] = tensor([codeSize, hidden], seedOffset: 81, dtype: dtype)
        weights[b + "early_read_weights"] = tensor([numLayers - 1, codeSize, hidden], seedOffset: 82, dtype: dtype)
        weights[b + "feature_write_weights"] = tensor([numLayers, hidden, rank], seedOffset: 83, dtype: dtype)
        weights[b + "gate.weight"] = tensor([rank, codeSize], seedOffset: 84, dtype: dtype)
        weights[b + "gate.bias"] = tensor([rank], seedOffset: 85, dtype: dtype)
        weights[b + "predecessor_gate.weight"] = tensor([rank, codeSize], seedOffset: 86, dtype: dtype)
        weights[b + "prev.weight"] = tensor([rank, codeSize], seedOffset: 87, dtype: dtype)
        weights[b + "out.weight"] = MLXArray.zeros([codeSize, rank], dtype: dtype)
        weights[b + "independent_write_version"] = MLXArray(Int64(1))
        weights[b + "terminal_disabled_version"] = MLXArray(Int64(1))
        if modelPrefix {
            return Dictionary(uniqueKeysWithValues: weights.map { ("model.\($0.key)", $0.value) })
        }
        return weights
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func assertWeightsEqual(_ actual: [String: MLXArray], _ expected: [String: MLXArray]) {
        #expect(Set(actual.keys) == Set(expected.keys))
        for key in expected.keys.sorted() {
            guard let got = actual[key], let want = expected[key] else { continue }
            #expect(got.shape == want.shape)
            #expect(got.dtype == want.dtype)
            if want.size > 0 {
                #expect(maxAbsDiff(got, want) == 0)
            }
        }
    }
}

private enum BridgeForwardReference {
    static func runDFlashForward(
        weights: [String: MLXArray],
        taps: [MLXArray],
        table: MLXArray,
        anchor: Int,
        blockSize: Int
    ) -> MLXArray {
        runForward(weights: weights, taps: taps, table: table, anchor: anchor, blockSize: blockSize, isDSpine: false)
    }

    static func runDSpineForward(
        weights: [String: MLXArray],
        taps: [MLXArray],
        table: MLXArray,
        anchor: Int,
        blockSize: Int
    ) -> MLXArray {
        runForward(weights: weights, taps: taps, table: table, anchor: anchor, blockSize: blockSize, isDSpine: true)
    }

    private static func runForward(
        weights: [String: MLXArray],
        taps: [MLXArray],
        table: MLXArray,
        anchor: Int,
        blockSize: Int,
        isDSpine: Bool
    ) -> MLXArray {
        let contextLen = taps[0].dim(0)
        let concatTaps = concatenated(taps, axis: -1)
        let context = MLXFast.rmsNorm(
            matmul(concatTaps, weights["fc.weight"]!.transposed()),
            weight: weights["hidden_norm.weight"]!,
            eps: BridgeFixture.eps
        )
        let blockIds = [anchor] + Array(repeating: BridgeFixture.maskToken, count: blockSize - 1)
        var hidden = table[MLXArray(blockIds.map(Int32.init))]
        let codes = isDSpine ? weights["transfer_codes"]! : weights["selected_prefix_bridge.codebook"]!
        let anchorCode = sqrtf(Float(BridgeFixture.codeSize)) * codes[anchor].reshaped(1, BridgeFixture.codeSize)
        for layer in 0 ..< BridgeFixture.layers {
            hidden = layerBlock(hidden, context: context, contextLen: contextLen, weights: weights, layer: layer)
            hidden = bridgeInjection(hidden, weights: weights, anchorCode: anchorCode, layer: layer, isDSpine: isDSpine)
        }
        return MLXFast.rmsNorm(hidden, weight: weights["norm.weight"]!, eps: BridgeFixture.eps)[1...]
    }

    private static func layerBlock(
        _ hidden: MLXArray, context: MLXArray, contextLen: Int, weights: [String: MLXArray], layer: Int
    ) -> MLXArray {
        let p = "layers.\(layer)."
        let size = hidden.dim(0)
        let hn = MLXFast.rmsNorm(hidden, weight: weights[p + "input_layernorm.weight"]!, eps: BridgeFixture.eps)
        let joint = concatenated([context, hn], axis: 0)
        let q = MLXFast.RoPE(
            MLXFast.rmsNorm(matmul(hn, weights[p + "self_attn.q_proj.weight"]!.transposed()).reshaped(1, size, BridgeFixture.heads, BridgeFixture.headDim),
                            weight: weights[p + "self_attn.q_norm.weight"]!, eps: BridgeFixture.eps).transposed(0, 2, 1, 3),
            dimensions: BridgeFixture.headDim, traditional: false, base: BridgeFixture.theta, scale: 1.0, offset: contextLen
        )
        let k = MLXFast.RoPE(
            MLXFast.rmsNorm(matmul(joint, weights[p + "self_attn.k_proj.weight"]!.transposed()).reshaped(1, contextLen + size, BridgeFixture.kvHeads, BridgeFixture.headDim),
                            weight: weights[p + "self_attn.k_norm.weight"]!, eps: BridgeFixture.eps).transposed(0, 2, 1, 3),
            dimensions: BridgeFixture.headDim, traditional: false, base: BridgeFixture.theta, scale: 1.0, offset: 0
        )
        let v = matmul(joint, weights[p + "self_attn.v_proj.weight"]!.transposed())
            .reshaped(1, contextLen + size, BridgeFixture.kvHeads, BridgeFixture.headDim)
            .transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: 1.0 / sqrtf(Float(BridgeFixture.headDim)), mask: .causal
        ).transposed(0, 2, 1, 3).reshaped(size, BridgeFixture.hidden)
        let afterAttn = hidden + matmul(attended, weights[p + "self_attn.o_proj.weight"]!.transposed())
        let postNorm = MLXFast.rmsNorm(afterAttn, weight: weights[p + "post_attention_layernorm.weight"]!, eps: BridgeFixture.eps)
        let gate = MLXNN.silu(matmul(postNorm, weights[p + "mlp.gate_proj.weight"]!.transposed()))
        let up = matmul(postNorm, weights[p + "mlp.up_proj.weight"]!.transposed())
        return afterAttn + matmul(gate * up, weights[p + "mlp.down_proj.weight"]!.transposed())
    }

    private static func bridgeInjection(
        _ hidden: MLXArray, weights: [String: MLXArray], anchorCode: MLXArray, layer: Int, isDSpine: Bool
    ) -> MLXArray {
        let readoutW = isDSpine
            ? weights["injection.readouts.\(layer).weight"]!
            : (layer < BridgeFixture.layers - 1
               ? weights["selected_prefix_bridge.early_read_weights"]![layer]
               : weights["selected_prefix_bridge.read_weight"]!)
        let writeW = isDSpine
            ? weights["injection.writes.\(layer).weight"]!
            : weights["selected_prefix_bridge.feature_write_weights"]![layer]
        let meanSq = mean(hidden * hidden, axis: -1, keepDims: true)
        let invRms = isDSpine ? rsqrt(maximum(meanSq, MLXArray(Float(1e-24)))) : rsqrt(meanSq + MLXArray(BridgeFixture.eps))
        let rawRead = matmul(hidden * invRms, readoutW.transposed())
        let feature = sqrtf(Float(BridgeFixture.codeSize)) * rawRead / maximum(sqrt(sum(rawRead * rawRead, axis: -1, keepDims: true)), MLXArray(Float(1e-12)))

        let size = hidden.dim(0)
        let receiver = feature[1...]
        let predecessor = size > 2 ? concatenated([anchorCode, feature[1 ..< (size - 1)]], axis: 0) : anchorCode
        let recGateW = isDSpine ? weights["injection.receiver_gate.weight"]! : weights["selected_prefix_bridge.gate.weight"]!
        let predGateW = isDSpine ? weights["injection.predecessor_gate.weight"]! : weights["selected_prefix_bridge.predecessor_gate.weight"]!
        let bias = isDSpine ? weights["injection.bias"]! : weights["selected_prefix_bridge.gate.bias"]!
        let msgW = isDSpine ? weights["injection.message.weight"]! : weights["selected_prefix_bridge.prev.weight"]!

        let gate = MLX.sigmoid(matmul(receiver, recGateW.transposed()) + matmul(predecessor, predGateW.transposed()) + bias)
        let delta = matmul(gate * matmul(predecessor, msgW.transposed()), writeW.transposed())
        let tail = hidden[1...]
        let scale = sqrt(sum(tail * tail, axis: -1, keepDims: true)) / sqrtf(Float(BridgeFixture.hidden))
        return concatenated([hidden[0 ..< 1], tail + scale * delta], axis: 0)
    }
}

@Suite("DFlash <-> DSpine bidirectional bridge converter and hidden-feature extractor (#1403)", .serialized)
struct DFlashDSpineBridgeConverterTests {
    @Test("Forward and reverse config and weight conversion round-trip with exact equality including 1-layer edge case")
    func configAndWeightRoundTripExactEquality() throws {
        let originalConfig = BridgeFixture.tencentConfig()
        let dspineConfig = try DFlashDSpineBridgeConverter.dflashConfigToDSpine(originalConfig)
        #expect(dspineConfig["architectures"] == .array([.string("DSpineDraftModel")]))
        #expect(dspineConfig["is_causal"] == .bool(true))
        #expect(dspineConfig["dspine_config"] == .object(["transfer_rank": .int(32), "message_size": .int(16), "top_k": .int(16)]))

        let roundTrippedConfig = try DFlashDSpineBridgeConverter.dspineConfigToDFlash(dspineConfig)
        #expect(roundTrippedConfig == originalConfig)

        let originalWeights = BridgeFixture.tencentWeights()
        let prefixedWeights = BridgeFixture.tencentWeights(modelPrefix: true)
        let dspineWeights = try DFlashDSpineBridgeConverter.dflashWeightsToDSpine(prefixedWeights, numLayers: BridgeFixture.layers)
        #expect(dspineWeights["transfer_codes"] != nil)
        #expect(dspineWeights["injection.readouts.2.weight"] != nil)
        #expect(dspineWeights["selected_prefix_bridge.out.weight"] == nil)
        #expect(dspineWeights["draft_block_causal_version"] == nil)

        let roundTrippedWeights = try DFlashDSpineBridgeConverter.dspineWeightsToDFlash(dspineWeights, numLayers: BridgeFixture.layers)
        BridgeFixture.assertWeightsEqual(roundTrippedWeights, originalWeights)

        let oneLayerOriginal = BridgeFixture.tencentWeights(numLayers: 1)
        let oneLayerDSpine = try DFlashDSpineBridgeConverter.dflashWeightsToDSpine(oneLayerOriginal, numLayers: 1)
        let oneLayerBack = try DFlashDSpineBridgeConverter.dspineWeightsToDFlash(oneLayerDSpine, numLayers: 1)
        BridgeFixture.assertWeightsEqual(oneLayerBack, oneLayerOriginal)
    }

    @Test("Invalid dflash_config invariants are refused",
          arguments: [
            ("selected_prefix_terminal", TopologyConfigValue.bool(true)),
            ("selected_prefix_decode_mode", TopologyConfigValue.string("parallel")),
            ("selected_prefix_feature_writes", TopologyConfigValue.bool(false)),
            ("selected_prefix_feature_write_mode", TopologyConfigValue.string("coupled")),
            ("draft_block_causal", TopologyConfigValue.bool(false)),
            ("selected_prefix_feature_layers", TopologyConfigValue.array([.int(1), .int(3)])),
          ])
    func invalidDFlashInvariantsRefused(key: String, badValue: TopologyConfigValue) throws {
        var cfg = BridgeFixture.tencentConfig()
        var dflash = try #require(cfg["dflash_config"]?.objectValue)
        dflash[key] = badValue
        cfg["dflash_config"] = .object(dflash)
        #expect(throws: DFlashDSpineBridgeError.self) {
            _ = try DFlashDSpineBridgeConverter.dflashConfigToDSpine(cfg)
        }
    }

    @Test("Unsupported version flags and non-zero or NaN terminal projections are refused",
          arguments: [
            "draft_block_causal_version",
            "last_write_refine_version",
            "selected_prefix_bridge.independent_write_version",
            "selected_prefix_bridge.terminal_disabled_version",
          ])
    func invalidFlagsAndTerminalProjectionRefused(flagKey: String) throws {
        var badFlagWeights = BridgeFixture.tencentWeights()
        badFlagWeights[flagKey] = MLXArray(Int64(2))
        #expect(throws: DFlashDSpineBridgeError.unsupportedVersionFlag(name: flagKey, value: "2")) {
            _ = try DFlashDSpineBridgeConverter.dflashWeightsToDSpine(badFlagWeights, numLayers: BridgeFixture.layers)
        }

        var floatFlagWeights = BridgeFixture.tencentWeights()
        floatFlagWeights[flagKey] = MLXArray(Float(1.5))
        #expect(throws: DFlashDSpineBridgeError.unsupportedVersionFlag(name: flagKey, value: "1.5")) {
            _ = try DFlashDSpineBridgeConverter.dflashWeightsToDSpine(floatFlagWeights, numLayers: BridgeFixture.layers)
        }

        var nonZeroOut = BridgeFixture.tencentWeights()
        nonZeroOut["selected_prefix_bridge.out.weight"] = MLXArray.ones([BridgeFixture.codeSize, BridgeFixture.rank], dtype: .bfloat16)
        #expect(throws: DFlashDSpineBridgeError.nonZeroTerminalProjection) {
            _ = try DFlashDSpineBridgeConverter.dflashWeightsToDSpine(nonZeroOut, numLayers: BridgeFixture.layers)
        }

        var nanOut = BridgeFixture.tencentWeights()
        nanOut["selected_prefix_bridge.out.weight"] = MLXArray.full([BridgeFixture.codeSize, BridgeFixture.rank], values: MLXArray(Float.nan))
        #expect(throws: DFlashDSpineBridgeError.nonZeroTerminalProjection) {
            _ = try DFlashDSpineBridgeConverter.dflashWeightsToDSpine(nanOut, numLayers: BridgeFixture.layers)
        }
    }

    @Test("Converted DSpine forward pass matches DFlash bridge within 1e-5 RMS norm denom tolerance and detects swapped gates")
    func forwardPassOutputParityWithinRmsNormDenomTolerance() throws {
        let dflashWeights = BridgeFixture.tencentWeights(dtype: .float32)
        let dspineWeights = try DFlashDSpineBridgeConverter.dflashWeightsToDSpine(dflashWeights, numLayers: BridgeFixture.layers)
        let taps = BridgeFixture.taps.enumerated().map { idx, _ in
            BridgeFixture.tensor([12, BridgeFixture.hidden], seedOffset: 100 + idx, scale: 0.7, dtype: .float32)
        }
        let table = BridgeFixture.tensor([BridgeFixture.vocab, BridgeFixture.hidden], seedOffset: 200, scale: 0.5, dtype: .float32)

        let want = BridgeForwardReference.runDFlashForward(weights: dflashWeights, taps: taps, table: table, anchor: 10, blockSize: 8)
        let got = BridgeForwardReference.runDSpineForward(weights: dspineWeights, taps: taps, table: table, anchor: 10, blockSize: 8)
        let diff = BridgeFixture.maxAbsDiff(want, got)
        #expect(diff <= 1e-5)

        var swapped = dspineWeights
        swapped["injection.receiver_gate.weight"] = dspineWeights["injection.predecessor_gate.weight"]!
        swapped["injection.predecessor_gate.weight"] = dspineWeights["injection.receiver_gate.weight"]!
        let broken = BridgeForwardReference.runDSpineForward(weights: swapped, taps: taps, table: table, anchor: 10, blockSize: 8)
        #expect(BridgeFixture.maxAbsDiff(want, broken) > 1e-2)
    }

    @Test("Directory conversion round-trips safetensors and config.json cleanly and rejects escaping symlinks")
    func directoryConversionAndSymlinkContainment() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "dspine-bridge-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let srcDir = root.appending(component: "dflash")
        let midDir = root.appending(component: "dspine")
        let backDir = root.appending(component: "roundtrip")
        try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)

        let config = BridgeFixture.tencentConfig()
        let weights = BridgeFixture.tencentWeights()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(config).write(to: srcDir.appending(component: "config.json"))
        eval(Array(weights.values))
        try MLX.save(arrays: weights, url: srcDir.appending(component: "model.safetensors"))

        let forwardSummary = try DFlashDSpineBridgeConverter.convertDirectory(from: srcDir, to: midDir, direction: .dflashToDSpine)
        #expect(forwardSummary.direction == .dflashToDSpine)
        #expect(forwardSummary.tensorCount > 0)

        let reverseSummary = try DFlashDSpineBridgeConverter.convertDirectory(from: midDir, to: backDir, direction: .dspineToDFlash)
        #expect(reverseSummary.direction == .dspineToDFlash)

        let backConfigData = try Data(contentsOf: backDir.appending(component: "config.json"))
        let backConfig = try JSONDecoder().decode([String: TopologyConfigValue].self, from: backConfigData)
        #expect(backConfig == config)
        let backWeights = try MLX.loadArrays(url: backDir.appending(component: "model.safetensors"))
        BridgeFixture.assertWeightsEqual(backWeights, weights)

        let evilSymlink = srcDir.appending(component: "evil.safetensors")
        try FileManager.default.createSymbolicLink(atPath: evilSymlink.path, withDestinationPath: "/etc/hosts")
        let caught = #expect(throws: DFlashDSpineBridgeError.self) {
            _ = try DFlashDSpineBridgeConverter.convertDirectory(from: srcDir, to: midDir, direction: .dflashToDSpine)
        }
        guard case .pathTraversalRejected(let rejectedPath) = caught else {
            Issue.record("Expected pathTraversalRejected, got \(String(describing: caught))")
            return
        }
        #expect(rejectedPath.hasSuffix("/dflash/evil.safetensors"))
    }

    @Test("HiddenFeatureExtractor extracts TinyModel(.qwen3Small) states, enforces masks/owner/finiteness, and rejects path traversal")
    func hiddenFeatureExtractorOnTinyQwen3Small() throws {
        let model = try TinyModel.make(.qwen3Small)
        let root = FileManager.default.temporaryDirectory.appending(component: "hidden-features-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let outDir = root.appending(component: "features")

        let sampleA = HiddenFeatureSample(id: "sample_a", inputIds: [5, 19, 42, 77, 103, 12, 88], promptLen: 3)
        let sampleB = HiddenFeatureSample(id: "sample_b", inputIds: [11, 22, 33, 44, 55, 66], promptLen: 2)
        let shortSample = HiddenFeatureSample(id: "short_one", inputIds: [1, 2, 3, 4], promptLen: 3)

        let single = try HiddenFeatureExtractor.extractSampleRecord(
            sample: sampleA, model: model, hiddenSize: 64, targetLayerIds: [0, 1]
        )
        #expect(single.inputIds.shape == [7])
        #expect(single.inputIds.dtype == .int64)
        #expect(single.lossMask.shape == [7])
        #expect(single.lossMask.dtype == .int64)
        #expect(single.lossMask.asArray(Int64.self) == [0, 0, 0, 1, 1, 1, 1])
        #expect(single.hiddenStates.shape == [7, 128])
        #expect(single.hiddenStates.dtype == .bfloat16)
        #expect(single.targetLastHiddenStates.shape == [7, 64])
        #expect(single.targetLastHiddenStates.dtype == .bfloat16)

        let cfg = HiddenFeatureExtractionConfig(hiddenSize: 64, targetLayerIds: [0, 1], maxLength: 64, ownerRoot: "/dataset/run-1", skipExisting: true)
        let summary = try HiddenFeatureExtractor.extractBatch(samples: [sampleA, sampleB, shortSample], model: model, config: cfg, outputDirectory: outDir)
        #expect(summary == HiddenFeatureBatchSummary(totalCount: 2, leftOutCount: 1, writtenCount: 2, tokenCount: 13))

        let ownerData = try Data(contentsOf: outDir.appending(component: "owner.json"))
        let owner = try JSONDecoder().decode(HiddenFeatureOwnerMetadata.self, from: ownerData)
        #expect(owner == HiddenFeatureOwnerMetadata(root: "/dataset/run-1"))

        let savedA = try MLX.loadArrays(url: outDir.appending(component: "sample_a.safetensors"))
        #expect(Set(savedA.keys) == ["input_ids", "loss_mask", "hidden_states", "target_last_hidden_states"])
        #expect(savedA["loss_mask"]?.asArray(Int64.self) == [0, 0, 0, 1, 1, 1, 1])
        let dirContents = try FileManager.default.contentsOfDirectory(atPath: outDir.path)
        #expect(!dirContents.contains { $0.contains(".part") })

        let rerun = try HiddenFeatureExtractor.extractBatch(samples: [sampleA, sampleB, shortSample], model: model, config: cfg, outputDirectory: outDir)
        #expect(rerun.writtenCount == 0)
        #expect(rerun.tokenCount == 0)

        let wrongOwner = HiddenFeatureExtractionConfig(hiddenSize: 64, targetLayerIds: [0, 1], maxLength: 64, ownerRoot: "/dataset/other", skipExisting: true)
        #expect(throws: DFlashDSpineBridgeError.ownerMismatch(directory: outDir.path, existingRoot: "/dataset/run-1", requestedRoot: "/dataset/other")) {
            _ = try HiddenFeatureExtractor.extractBatch(samples: [sampleA], model: model, config: wrongOwner, outputDirectory: outDir)
        }

        let nanStates = MLXArray.full([7, 128], values: MLXArray(Float.nan))
        #expect(throws: DFlashDSpineBridgeError.nonFiniteFeatureStates(sampleId: "sample_a")) {
            _ = try HiddenFeatureExtractor.extractSampleRecord(sample: sampleA, hiddenStates: nanStates, targetLastHiddenStates: single.targetLastHiddenStates)
        }

        for badId in ["../escape", "sub/dir", ".hidden", ""] {
            let badSample = HiddenFeatureSample(id: badId, inputIds: [1, 2, 3, 4], promptLen: 1)
            #expect(throws: DFlashDSpineBridgeError.pathTraversalRejected(badId)) {
                _ = try HiddenFeatureExtractor.extractSampleRecord(sample: badSample, model: model, hiddenSize: 64, targetLayerIds: [0, 1])
            }
        }
    }
}

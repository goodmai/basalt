import BasaltCore
@testable import BasaltInference
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private struct W49RaggedLayerSpec {
    let layerIndex: Int
    let widths: [Int]
    let bucketExperts: [Int]
    let numExperts: Int
    let hiddenSize: Int
    let denseIntermediate: Int
    let dtype: DType
    let seed: Int
}

private struct W49PackedLayerArtifacts {
    let bucketTensors: [String: MLXArray]
    let unfoldedGate: MLXArray
    let unfoldedUp: MLXArray
    let unfoldedDown: MLXArray
    let manifestRemap: [[Int]]
    let activeMaskShapes: [[Int]]
}

enum W49CaleFixture {
    static func makeTempDir(tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "w49-cale-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func deterministicMatrix(rows: Int, cols: Int, scale: Float, seed: Int, dtype: DType) -> MLXArray {
        let values: [Float] = (0 ..< (rows * cols)).map { idx in
            let mixed = ((idx &* 29 &+ seed &* 83 &+ (idx / 5) &* 17) % 37) - 18
            return (Float(mixed) / 18.0) * scale
        }
        return MLXArray(values, [rows, cols]).asType(dtype)
    }

    static func tinyConfigJSON(numHiddenLayers: Int, layerTypes: [String], pleEnabled: Bool) -> String {
        let typesJSON = layerTypes.map { "\"\($0)\"" }.joined(separator: ", ")
        let pleFields = pleEnabled
            ? """
              "ple_layer_ids": [2], "ple_embed_dim": 256, "ngram_vocab_size_base": 17,
              "make_ngram_vocab_size_divisible_by": 16, "ngram_size": 3, "heads_per_ngram": 2,
              "split_ngram_parts": 2, "ple_conv_kernel_size": 4, "seed": 1234,
              """
            : ""
        return """
        {
          "model_type": "qwen4_moe_text", "vocab_size": 64, "eos_token_id": 63, "hidden_size": 64,
          "num_hidden_layers": \(numHiddenLayers), "intermediate_size": 64,
          "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
          "rms_norm_eps": 1e-6, "tie_word_embeddings": false, "output_gate_type": "sigmoid",
          "layer_types": [\(typesJSON)],
          "linear_num_key_heads": 2, "linear_num_value_heads": 4,
          "linear_key_head_dim": 32, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
          "hc_count": 4, "hc_lowrank": 64,
          "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32,
          "indexer_budget": 8, "indexer_compress_ratio": 2,
          "num_experts": 6, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
          "shared_expert_intermediate_size": 16, "norm_topk_prob": true, "decoder_sparse_step": 1,
          \(pleFields)
          "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
           "mrope_section": [1, 1, 2], "mrope_interleaved": true}
        }
        """
    }

    static func seedCompactModel(_ model: Qwen4ExpModel, dtype: DType, scale: Float, seed: Int) {
        var updates: [(String, MLXArray)] = []
        let flat = model.parameters().flattened().sorted { $0.0 < $1.0 }
        for (idx, item) in flat.enumerated() {
            let (key, current) = item
            let shape = current.shape
            let count = max(1, shape.reduce(1, *))
            let values: [Float] = (0 ..< count).map { i in
                let raw = ((i &* 19 &+ idx &* 43 &+ seed &* 11) % 31) - 15
                return (Float(raw) / 15.0) * scale
            }
            let targetDT: DType = (key.hasSuffix(".A_log") || key.hasSuffix(".dt_bias")) ? .float32 : dtype
            updates.append((key, MLXArray(values, shape).asType(targetDT)))
        }
        model.update(parameters: ModuleParameters.unflattened(updates))
        eval(model.parameters())
    }

    static func backboneDictionary(from model: Qwen4ExpModel) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() where !key.contains(".mlp.switch_mlp.") {
            out[key] = contiguous(value)
        }
        return out
    }

    static func layerKey(_ idx: Int) -> String { idx < 10 ? "L0\(idx)" : "L\(idx)" }
}

private extension W49CaleFixture {
    static func buildDenseRaggedLayer(
        _ spec: W49RaggedLayerSpec,
        useSentinel: Bool,
        useUnsignedRemap: Bool,
        keyPrefix: String = ""
    ) -> W49PackedLayerArtifacts {
        let lKey = "\(keyPrefix)\(layerKey(spec.layerIndex))"
        var tensors: [String: MLXArray] = [:], manifestRemap: [[Int]] = [], activeShapes: [[Int]] = []
        var gateRows = Array(repeating: MLXArray.zeros([spec.denseIntermediate, spec.hiddenSize], dtype: spec.dtype), count: spec.numExperts)
        var upRows = Array(repeating: MLXArray.zeros([spec.denseIntermediate, spec.hiddenSize], dtype: spec.dtype), count: spec.numExperts)
        var downRows = Array(repeating: MLXArray.zeros([spec.hiddenSize, spec.denseIntermediate], dtype: spec.dtype), count: spec.numExperts)
        var donorCursor = 0
        for (bIdx, width) in spec.widths.enumerated() {
            let built = makeDenseBucketSlice(
                spec: spec, bucketIdx: bIdx, width: width, donorCursor: &donorCursor,
                useSentinel: useSentinel, useUnsignedRemap: useUnsignedRemap
            )
            for (donor, g, u, d) in built.unfolded { gateRows[donor] = g; upRows[donor] = u; downRows[donor] = d }
            let bp = "\(lKey).b\(bIdx)."
            tensors["\(bp)gu.weight"] = built.gu; tensors["\(bp)dn.weight"] = built.dn
            tensors["\(bp)active"] = built.active; tensors["\(bp)remap"] = built.remap
            manifestRemap.append(built.manifestRemap); activeShapes.append(built.activeShape)
        }
        return W49PackedLayerArtifacts(
            bucketTensors: tensors,
            unfoldedGate: contiguous(stacked(gateRows, axis: 0)),
            unfoldedUp: contiguous(stacked(upRows, axis: 0)),
            unfoldedDown: contiguous(stacked(downRows, axis: 0)),
            manifestRemap: manifestRemap,
            activeMaskShapes: activeShapes
        )
    }

    static func makeDenseBucketSlice(
        spec: W49RaggedLayerSpec,
        bucketIdx: Int,
        width: Int,
        donorCursor: inout Int,
        useSentinel: Bool,
        useUnsignedRemap: Bool
    ) -> (gu: MLXArray, dn: MLXArray, active: MLXArray, remap: MLXArray, manifestRemap: [Int], activeShape: [Int], unfolded: [(Int, MLXArray, MLXArray, MLXArray)]) {
        let eLive = spec.bucketExperts[bucketIdx], rows = useSentinel ? eLive + 1 : eLive
        var activeFlat: [Bool] = [], guList: [MLXArray] = [], dnList: [MLXArray] = []
        var remapSigned = [Int](repeating: -1, count: spec.numExperts)
        var remapRaw = [Int32](repeating: useSentinel ? Int32(eLive) : -1, count: spec.numExperts)
        var unfolded: [(Int, MLXArray, MLXArray, MLXArray)] = []
        for slot in 0 ..< eLive {
            let donor = donorCursor; donorCursor += 1
            remapSigned[donor] = slot; remapRaw[donor] = Int32(slot)
            let mask: [Bool] = (0 ..< width).map { ($0 + slot + bucketIdx) % 4 != 3 }
            activeFlat.append(contentsOf: mask)
            let gateW = deterministicMatrix(rows: width, cols: spec.hiddenSize, scale: 0.05, seed: spec.seed + bucketIdx * 100 + slot * 10, dtype: spec.dtype)
            let upW = deterministicMatrix(rows: width, cols: spec.hiddenSize, scale: 0.05, seed: spec.seed + bucketIdx * 100 + slot * 10 + 1, dtype: spec.dtype)
            let dnW = deterministicMatrix(rows: spec.hiddenSize, cols: width, scale: 0.05, seed: spec.seed + bucketIdx * 100 + slot * 10 + 2, dtype: spec.dtype)
            guList.append(concatenated([gateW, upW], axis: 0)); dnList.append(dnW)
            let mCol = MLXArray(mask, [width, 1]), mRow = MLXArray(mask, [1, width]), zero = MLXArray(Float(0), dtype: spec.dtype)
            let pad = spec.denseIntermediate - width
            let gPad = pad > 0 ? concatenated([MLX.where(mCol, gateW, zero), MLXArray.zeros([pad, spec.hiddenSize], dtype: spec.dtype)], axis: 0) : MLX.where(mCol, gateW, zero)
            let uPad = pad > 0 ? concatenated([MLX.where(mCol, upW, zero), MLXArray.zeros([pad, spec.hiddenSize], dtype: spec.dtype)], axis: 0) : MLX.where(mCol, upW, zero)
            let dPad = pad > 0 ? concatenated([MLX.where(mRow, dnW, zero), MLXArray.zeros([spec.hiddenSize, pad], dtype: spec.dtype)], axis: 1) : MLX.where(mRow, dnW, zero)
            unfolded.append((donor, gPad, uPad, dPad))
        }
        if useSentinel {
            activeFlat.append(contentsOf: [Bool](repeating: false, count: width))
            guList.append(MLXArray.zeros([2 * width, spec.hiddenSize], dtype: spec.dtype))
            dnList.append(MLXArray.zeros([spec.hiddenSize, width], dtype: spec.dtype))
        }
        let remapArr = useUnsignedRemap ? MLXArray(remapRaw.map { UInt32($0) }) : MLXArray(remapRaw)
        return (contiguous(stacked(guList, axis: 0)), contiguous(stacked(dnList, axis: 0)), MLXArray(activeFlat, [rows, width]), remapArr, remapSigned, [rows, width], unfolded)
    }
}

private extension W49CaleFixture {
    static func writeV2RangePLEStore(in dir: URL, shardRows: [Int], rowWidth: Int, groupSize: Int) throws -> MLXArray {
        let totalRows = shardRows.reduce(0, +)
        let dense = deterministicMatrix(rows: totalRows, cols: rowWidth, scale: 0.25, seed: 1816, dtype: .bfloat16)
        let (wq, scales, biasesOpt) = MLX.quantized(dense, groupSize: groupSize, bits: 4, mode: .affine)
        let biases = try #require(biasesOpt)
        let reference = MLX.dequantized(wq, scales: scales, biases: biases, groupSize: groupSize, bits: 4, mode: .affine)
        eval(wq, scales, biases, reference)
        var shardEntries: [String] = [], cursor = 0
        for (idx, count) in shardRows.enumerated() {
            let name = String(format: "ple-%05d-of-%05d.safetensors", idx + 1, shardRows.count)
            let url = dir.appending(component: name)
            let wSlice = contiguous(wq[cursor ..< (cursor + count), 0...])
            let sSlice = contiguous(scales[cursor ..< (cursor + count), 0...])
            let bSlice = contiguous(biases[cursor ..< (cursor + count), 0...])
            eval(wSlice, sSlice, bSlice)
            try MLX.save(arrays: ["weight": wSlice, "scales": sSlice, "biases": bSlice], url: url)
            let parsed = try SafetensorsShard(url: url)
            let wOff = try #require(parsed.span(of: "weight")).offset
            let sOff = try #require(parsed.span(of: "scales")).offset
            let bOff = try #require(parsed.span(of: "biases")).offset
            shardEntries.append("""
            {"row_start": \(cursor), "row_count": \(count),
             "weight": {"file": "\(name)", "offset": \(wOff), "dtype": "U32", "shape": [\(count), \((rowWidth * 4) / 32)]},
             "scales": {"file": "\(name)", "offset": \(sOff), "dtype": "BF16", "shape": [\(count), \(rowWidth / groupSize)]},
             "biases": {"file": "\(name)", "offset": \(bOff), "dtype": "BF16", "shape": [\(count), \(rowWidth / groupSize)]}}
            """)
            cursor += count
        }
        let pleJSON = """
        {"version": 2, "source_root": ".", "layout": "safetensors_ranges", "row_width": \(rowWidth), "row_count": \(totalRows),
         "quantization": {"mode": "affine", "bits": 4, "group_size": \(groupSize)}, "shards": [\(shardEntries.joined(separator: ", "))]}
        """
        try Data(pleJSON.utf8).write(to: dir.appending(component: "ple-store.json"))
        return reference
    }

    static func writeDescriptorPLEStore(in dir: URL, totalRows: Int, headDim: Int, groupSize: Int) throws -> MLXArray {
        let dense = deterministicMatrix(rows: totalRows, cols: headDim, scale: 0.25, seed: 1817, dtype: .bfloat16)
        let (wq, scales, biasesOpt) = MLX.quantized(dense, groupSize: groupSize, bits: 4, mode: .affine)
        let biases = try #require(biasesOpt)
        let ref = MLX.dequantized(wq, scales: scales, biases: biases, groupSize: groupSize, bits: 4, mode: .affine)
        eval(wq, scales, biases, ref)
        try MLX.save(arrays: ["weight": wq, "scales": scales, "biases": biases], url: dir.appending(component: "ple-00001.safetensors"))
        let desc = CalePLEStoreDescriptor(
            shards: ["ple-00001.safetensors"], rowCount: totalRows, packedWidth: (headDim * 4) / 32, groupSize: groupSize,
            format: .packedU32BF16, metadata: CalePLEStoreMetadata(tablePrefix: nil, layerID: 1, shardRowCounts: [totalRows])
        )
        try JSONEncoder().encode(desc).write(to: dir.appending(component: "ple-store.json"))
        return ref
    }

    static func makeQuantizedLayerPack(layerIdx: Int, model: Qwen4ExpModel) throws -> (tensors: [String: MLXArray], meta: String) {
        let hidden = model.configuration.base.hiddenSize, numExperts = model.configuration.numExperts
        let lKey = layerKey(layerIdx), w0 = 32, e0 = numExperts / 2
        let guDense = deterministicMatrix(rows: e0 * 2 * w0, cols: hidden, scale: 0.1, seed: 500 + layerIdx, dtype: .bfloat16).reshaped(e0, 2 * w0, hidden)
        let dnDense = deterministicMatrix(rows: e0 * hidden, cols: w0, scale: 0.1, seed: 700 + layerIdx, dtype: .bfloat16).reshaped(e0, hidden, w0)
        let (guW0, guS0, guB0Opt) = MLX.quantized(guDense, groupSize: 32, bits: 4, mode: .affine)
        let (dnW0, dnS0, dnB0Opt) = MLX.quantized(dnDense, groupSize: 32, bits: 4, mode: .affine)
        let guB0 = try #require(guB0Opt), dnB0 = try #require(dnB0Opt)
        let guW = concatenated([guW0, MLXArray.zeros([1, 2 * w0, (hidden * 4) / 32], dtype: .uint32)], axis: 0)
        let guS = concatenated([guS0, MLXArray.zeros([1, 2 * w0, hidden / 32], dtype: guS0.dtype)], axis: 0)
        let guB = concatenated([guB0, MLXArray.zeros([1, 2 * w0, hidden / 32], dtype: guB0.dtype)], axis: 0)
        let dnW = concatenated([dnW0, MLXArray.zeros([1, hidden, (w0 * 4) / 32], dtype: .uint32)], axis: 0)
        let dnS = concatenated([dnS0, MLXArray.zeros([1, hidden, w0 / 32], dtype: dnS0.dtype)], axis: 0)
        let dnB = concatenated([dnB0, MLXArray.zeros([1, hidden, w0 / 32], dtype: dnB0.dtype)], axis: 0)
        let active = concatenated([MLXArray.ones([e0, w0], dtype: .bool), MLXArray.zeros([1, w0], dtype: .bool)], axis: 0)
        let remapVals: [UInt32] = (0 ..< numExperts).map { $0 < e0 ? UInt32($0) : UInt32(e0) }
        let pack: [String: MLXArray] = [
            "\(lKey).b0.gu.weight": contiguous(guW), "\(lKey).b0.gu.scales": contiguous(guS), "\(lKey).b0.gu.biases": contiguous(guB),
            "\(lKey).b0.dn.weight": contiguous(dnW), "\(lKey).b0.dn.scales": contiguous(dnS), "\(lKey).b0.dn.biases": contiguous(dnB),
            "\(lKey).b0.active": contiguous(active), "\(lKey).b0.remap": MLXArray(remapVals),
            "\(lKey).live_r_mask": MLXArray((0 ..< numExperts).map { $0 < e0 }),
            "\(lKey).dW_sh": MLXArray.zeros([model.configuration.sharedExpertIntermediateSize, hidden], dtype: .float32),
        ]
        let meta = """
        "\(lKey)": {"n_buckets": 1, "gu_fmt": "affine:4:32", "dn_fmt": "affine:4:32",
         "bucket_widths": [\(w0)], "bucket_experts": [\(e0)], "active_mask_shapes": [[\(e0 + 1), \(w0)]]}
        """
        return (pack, meta)
    }

    static func writeQuantizedCartridgeCheckpoint(in dir: URL, from model: Qwen4ExpModel, pleMode: String) throws -> MLXArray? {
        try JSONEncoder().encode(model.configuration).write(to: dir.appending(component: "config.json"))
        try MLX.save(arrays: backboneDictionary(from: model), url: dir.appending(component: "backbone.safetensors"))
        var shard1: [String: MLXArray] = [:], shard2: [String: MLXArray] = [:], layerJSONs: [String] = []
        for layerIdx in 0 ..< model.model.layers.count {
            let (pack, meta) = try makeQuantizedLayerPack(layerIdx: layerIdx, model: model)
            if layerIdx < 2 { for (k, v) in pack { shard1[k] = v } } else { for (k, v) in pack { shard2[k] = v } }
            layerJSONs.append(meta)
        }
        try MLX.save(arrays: shard1, url: dir.appending(component: "packed_moe-00001-of-00002.safetensors"))
        try MLX.save(arrays: shard2, url: dir.appending(component: "packed_moe-00002-of-00002.safetensors"))
        let metaJSON = """
        {"format": "cale_cartridge_mlx_v1", "alias": "tiny_q4_cartridge",
         "num_hidden_layers": \(model.model.layers.count), "hidden_size": \(model.configuration.base.hiddenSize),
         "num_experts": \(model.configuration.numExperts),
         "moe_shards": ["packed_moe-00001-of-00002.safetensors", "packed_moe-00002-of-00002.safetensors"],
         "layers": {\(layerJSONs.joined(separator: ", "))}}
        """
        try Data(metaJSON.utf8).write(to: dir.appending(component: "core_meta.json"))
        guard let engram = model.model.layers[1].ple as? Qwen4MoePLEBlock else { return nil }
        let totalRows = engram.pleEmbedding.headVocabSizes.reduce(0, +)
        if pleMode == "v2" {
            let half = totalRows / 2
            return try writeV2RangePLEStore(in: dir, shardRows: [half, totalRows - half], rowWidth: engram.pleEmbedding.headDim, groupSize: 32)
        }
        return try writeDescriptorPLEStore(in: dir, totalRows: totalRows, headDim: engram.pleEmbedding.headDim, groupSize: 32)
    }
}

extension W49CaleFixture {
    static func writeSyntheticBF16RCMv2Checkpoint(in dir: URL, refModel: Qwen4ExpModel, omitting: String? = nil) throws {
        var allTensors = backboneDictionary(from: refModel), layerMetas: [String] = [], denseUpdates: [(String, MLXArray)] = []
        for compactIdx in 0 ..< 3 {
            let spec = W49RaggedLayerSpec(
                layerIndex: compactIdx, widths: [8, 16], bucketExperts: [2, 2],
                numExperts: 6, hiddenSize: 64, denseIntermediate: 16, dtype: .bfloat16, seed: 2000 + compactIdx * 300
            )
            let packed = buildDenseRaggedLayer(spec, useSentinel: false, useUnsignedRemap: false, keyPrefix: "core_ops.")
            for (k, v) in packed.bucketTensors { allTensors[k] = v }
            denseUpdates.append(("model.layers.\(compactIdx).mlp.switch_mlp.gate_proj.weight", packed.unfoldedGate))
            denseUpdates.append(("model.layers.\(compactIdx).mlp.switch_mlp.up_proj.weight", packed.unfoldedUp))
            denseUpdates.append(("model.layers.\(compactIdx).mlp.switch_mlp.down_proj.weight", packed.unfoldedDown))
            let remapJSON = String(decoding: try JSONEncoder().encode(packed.manifestRemap), as: UTF8.self)
            layerMetas.append("""
            "\(layerKey(compactIdx))": {"n_buckets": 2, "gu_fmt": "bf16", "dn_fmt": "bf16",
             "bucket_widths": [8, 16], "bucket_experts": [2, 2], "remap": \(remapJSON)}
            """)
        }
        refModel.update(parameters: ModuleParameters.unflattened(denseUpdates))
        eval(refModel.parameters())
        let shardName = "tiny_3l_rcm_bf16.safetensors"
        if let omitting {
            _ = try #require(allTensors[omitting])
            allTensors[omitting] = nil
        }
        try MLX.save(arrays: allTensors, url: dir.appending(component: shardName))
        let compactCfgJSON = tinyConfigJSON(
            numHiddenLayers: 3, layerTypes: ["linear_attention", "linear_attention", "indexed_attention"], pleEnabled: false
        )
        let injectedText = String(compactCfgJSON.trimmingCharacters(in: .whitespacesAndNewlines).dropLast()) + #", "kept_orig_layers": [0, 2, 3]}"#
        let manifestJSON = """
        {"format": "cale_cold_standalone_rcm_bf16_v2", "file": "\(shardName)", "ple_enabled": false,
         "quantization": "none_pure_bf16", "text_config": \(injectedText), "layers": {\(layerMetas.joined(separator: ", "))}}
        """
        try Data(manifestJSON.utf8).write(to: dir.appending(component: "tiny_3l_rcm_bf16.manifest.json"))
    }
}

@Suite("W49 CaleNativeLoader & Qwen4ExpModel integration for cale_cartridge_mlx_v1 and rcm_bf16_v2 (#1816, #228)", .serialized)
struct W49CaleNativeLoaderTests {
    @Test("isCaleCheckpointDirectory recognizes both live Cale schemas and rejects non-Cale, symlinked, and FIFO roots")
    func detectsCaleDirectoriesAndRejectsNonCaleOrUnsafePaths() throws {
        let missing = FileManager.default.temporaryDirectory.appending(component: "missing-cale-\(UUID().uuidString)")
        #expect(!CaleNativeLoader.isCaleCheckpointDirectory(missing))

        let plainDir = try W49CaleFixture.makeTempDir(tag: "plain")
        defer { try? FileManager.default.removeItem(at: plainDir) }
        try Data(#"{"model_type":"qwen4_moe_text"}"#.utf8).write(to: plainDir.appending(component: "config.json"))
        #expect(!CaleNativeLoader.isCaleCheckpointDirectory(plainDir))

        let cartridgeDir = try W49CaleFixture.makeTempDir(tag: "detect-cartridge")
        defer { try? FileManager.default.removeItem(at: cartridgeDir) }
        try Data(#"{"format":"cale_cartridge_mlx_v1"}"#.utf8).write(to: cartridgeDir.appending(component: "cartridge_meta.json"))
        #expect(CaleNativeLoader.isCaleCheckpointDirectory(cartridgeDir))

        let standaloneDir = try W49CaleFixture.makeTempDir(tag: "detect-standalone")
        defer { try? FileManager.default.removeItem(at: standaloneDir) }
        try Data(#"{"format":"cale_standalone_mlx_v1"}"#.utf8).write(to: standaloneDir.appending(component: "core_meta.json"))
        #expect(CaleNativeLoader.isCaleCheckpointDirectory(standaloneDir))

        let rcmDir = try W49CaleFixture.makeTempDir(tag: "detect-rcm")
        defer { try? FileManager.default.removeItem(at: rcmDir) }
        try Data(#"{"format":"cale_cold_standalone_rcm_bf16_v2"}"#.utf8).write(to: rcmDir.appending(component: "core_3b.manifest.json"))
        #expect(CaleNativeLoader.isCaleCheckpointDirectory(rcmDir))

        let symlinkRoot = FileManager.default.temporaryDirectory.appending(component: "w49-link-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: symlinkRoot) }
        try FileManager.default.createSymbolicLink(at: symlinkRoot, withDestinationURL: cartridgeDir)
        #expect(!CaleNativeLoader.isCaleCheckpointDirectory(symlinkRoot))

        let fifoDir = try W49CaleFixture.makeTempDir(tag: "detect-fifo")
        defer { try? FileManager.default.removeItem(at: fifoDir) }
        #expect(Darwin.mkfifo(fifoDir.appending(component: "core_meta.json").path, 0o600) == 0)
        #expect(!CaleNativeLoader.isCaleCheckpointDirectory(fifoDir))
    }

    @Test("Loads cale_cartridge_mlx_v1 quantized multi-shard MoE with v2 safetensors_ranges PLE and descriptor PLE onto TinyModel(.qwen4Moe)")
    func loadsCartridgeV1WithV2AndDescriptorPLEStores() throws {
        for pleMode in ["v2", "descriptor"] {
            let dir = try W49CaleFixture.makeTempDir(tag: "cartridge-\(pleMode)")
            defer { try? FileManager.default.removeItem(at: dir) }
            let model = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
            let pleRef = try #require(try W49CaleFixture.writeQuantizedCartridgeCheckpoint(in: dir, from: model, pleMode: pleMode))
            #expect(CaleNativeLoader.isCaleCheckpointDirectory(dir))
            let layout = try CaleNativeLoader.inspectLayout(at: dir)
            #expect(layout.format == .cartridgeMLXv1 && layout.backboneURL != nil && layout.weightFileURLs.count == 2)
            #expect(layout.pleEnabled && layout.hasConfigJSON && layout.schedule.survivingLayerCount == 4)
            let pleAtLayer1 = try layout.schedule.hasPLE(atCompactLayer: 1)
            #expect(pleAtLayer1)

            let payload = try CaleNativeLoader.loadBucketedLayers(from: dir, layout: layout)
            defer { payload.close() }
            #expect(payload.bucketedLayers.count == 4 && payload.liveExpertMasks.count == 4 && payload.sharedExpertDownDeltas.count == 4)
            #expect(!payload.backboneWeights.isEmpty)
            let pleStore = try #require(payload.pleRowStore)
            let sampleRows = [0, 3, pleStore.index.totalRows - 1]
            let fetched = try pleStore.lookup(sampleRows)
            let expected = pleRef.take(MLXArray(sampleRows.map(Int32.init)), axis: 0)
            eval(fetched, expected)
            #expect(abs(fetched.asType(.float32) - expected.asType(.float32)).max().item(Float.self) == 0)

            let summary = try model.applyCalePayload(payload)
            #expect(summary.attachedLayerIndices == [0, 1, 2, 3] && summary.pleAttachedLayerIndices == [1])
            #expect(summary.pleDetachedLayerIndices.isEmpty && summary.invalidatedCompiledTraces)
            #expect(model.attachedCaleLayerIndices == [0, 1, 2, 3] && model.model.hasAttachedNGramRowStore)

            let logits = model(MLXArray([Int32(1), 5, 9, 13]).reshaped(1, 4), cache: try model.newCache(parameters: nil))
            eval(logits)
            #expect(logits.shape == [1, 4, model.vocabularySize] && isFinite(logits.asType(.float32)).all().item(Bool.self))
        }
    }

    @Test("Inspects 36-layer dropped-schedule cale_cold_standalone_rcm_bf16_v2 with indexed_attention and PLE=OFF and refuses ple-store.json")
    func inspects36LayerRCMBF16v2AndForbidsPLE() throws {
        let dir = try W49CaleFixture.makeTempDir(tag: "rcm-36l")
        defer { try? FileManager.default.removeItem(at: dir) }
        let shardName = "core_36l_bf16.safetensors", shardURL = dir.appending(component: shardName)
        try MLX.save(arrays: ["model.embed_tokens.weight": MLXArray.zeros([8, 8], dtype: .bfloat16)], url: shardURL)
        let attrs = try FileManager.default.attributesOfItem(atPath: shardURL.path)
        let fileSize = try #require(attrs[.size] as? NSNumber).uint64Value
        let kept = (0 ..< 40).filter { ![3, 16, 24, 30].contains($0) }
        let types = (0 ..< 36).map { ($0 == 6 || $0 == 10 || $0 == 35) ? "indexed_attention" : "linear_attention" }
        let manifestJSON = """
        {"format": "cale_cold_standalone_rcm_bf16_v2", "file": "\(shardName)", "ple_enabled": false,
         "quantization": "none_pure_bf16", "expected_file_bytes": \(fileSize),
         "text_config": {"num_hidden_layers": 36, "hidden_size": 2048, "num_experts": 256,
          "layer_types": [\(types.map { "\"\($0)\"" }.joined(separator: ", "))],
          "kept_orig_layers": [\(kept.map(String.init).joined(separator: ", "))]}}
        """
        try Data(manifestJSON.utf8).write(to: dir.appending(component: "core_36l_bf16.manifest.json"))
        let layout = try CaleNativeLoader.inspectLayout(at: dir)
        #expect(layout.format == .coldStandaloneRCMBF16v2 && !layout.pleEnabled && layout.schedule.isPLEStandaloneOff)
        #expect(layout.schedule.donorLayerCount == 40 && layout.schedule.survivingLayerCount == 36)
        #expect(layout.schedule.dropLayers == [3, 16, 24, 30] && layout.schedule.indexedAttentionCompactIndices == [6, 10, 35])
        let payload = try CaleNativeLoader.loadBucketedLayers(from: dir, layout: layout)
        defer { payload.close() }
        #expect(payload.pleRowStore == nil && payload.bucketedLayers.isEmpty && payload.backboneWeights["model.embed_tokens.weight"] != nil)

        try Data(#"{"version":2}"#.utf8).write(to: dir.appending(component: "ple-store.json"))
        #expect(throws: BasaltError.self) { _ = try CaleNativeLoader.inspectLayout(at: dir) }
    }
}

extension W49CaleNativeLoaderTests {
    @Test("FP32 cale_cartridge_mlx_v1 achieves exact routing indices and forward logit parity (< 1e-4) against unfolded dense reference (#228)")
    func fp32CartridgeForwardLogitAndRoutingParity() throws {
        let dir = try W49CaleFixture.makeTempDir(tag: "parity-fp32")
        defer { try? FileManager.default.removeItem(at: dir) }
        let cfgJSON = W49CaleFixture.tinyConfigJSON(numHiddenLayers: 2, layerTypes: ["linear_attention", "indexed_attention"], pleEnabled: false)
        let cfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(cfgJSON.utf8)).validated()
        let refModel = Qwen4ExpModel(cfg)
        W49CaleFixture.seedCompactModel(refModel, dtype: .float32, scale: 0.04, seed: 4901)

        var moeTensors: [String: MLXArray] = [:], layerMetas: [String] = [], denseUpdates: [(String, MLXArray)] = []
        for layerIdx in 0 ..< 2 {
            let spec = W49RaggedLayerSpec(
                layerIndex: layerIdx, widths: [8, 16], bucketExperts: [2, 2],
                numExperts: 6, hiddenSize: 64, denseIntermediate: 16, dtype: .float32, seed: 1000 + layerIdx * 500
            )
            let packed = W49CaleFixture.buildDenseRaggedLayer(spec, useSentinel: true, useUnsignedRemap: false)
            for (k, v) in packed.bucketTensors { moeTensors[k] = v }
            denseUpdates.append(("model.layers.\(layerIdx).mlp.switch_mlp.gate_proj.weight", packed.unfoldedGate))
            denseUpdates.append(("model.layers.\(layerIdx).mlp.switch_mlp.up_proj.weight", packed.unfoldedUp))
            denseUpdates.append(("model.layers.\(layerIdx).mlp.switch_mlp.down_proj.weight", packed.unfoldedDown))
            let remapJSON = String(decoding: try JSONEncoder().encode(packed.manifestRemap), as: UTF8.self)
            let shapesJSON = String(decoding: try JSONEncoder().encode(packed.activeMaskShapes), as: UTF8.self)
            layerMetas.append("""
            "\(W49CaleFixture.layerKey(layerIdx))": {"n_buckets": 2, "gu_fmt": "fp32", "dn_fmt": "fp32",
             "bucket_widths": [8, 16], "bucket_experts": [2, 2], "remap": \(remapJSON), "active_mask_shapes": \(shapesJSON)}
            """)
        }
        refModel.update(parameters: ModuleParameters.unflattened(denseUpdates))
        eval(refModel.parameters())

        try Data(cfgJSON.utf8).write(to: dir.appending(component: "config.json"))
        try MLX.save(arrays: W49CaleFixture.backboneDictionary(from: refModel), url: dir.appending(component: "backbone.safetensors"))
        try MLX.save(arrays: moeTensors, url: dir.appending(component: "packed_moe-00001-of-00001.safetensors"))
        let meta = """
        {"format": "cale_cartridge_mlx_v1", "alias": "parity_fp32", "num_hidden_layers": 2, "hidden_size": 64, "num_experts": 6,
         "moe_shards": ["packed_moe-00001-of-00001.safetensors"], "layers": {\(layerMetas.joined(separator: ", "))}}
        """
        try Data(meta.utf8).write(to: dir.appending(component: "core_meta.json"))

        let (caleModel, payload, summary) = try Qwen4ExpModel.loadCale(from: dir)
        defer { payload.close() }
        #expect(summary.attachedLayerIndices == [0, 1] && summary.invalidatedCompiledTraces)
        try assertFullModelAndRoutingParity(reference: refModel, candidate: caleModel, dtype: .float32, tolerance: 1e-4)
    }

    @Test("BF16 cale_cold_standalone_rcm_bf16_v2 with 3-of-4 dropped schedule and PLE=OFF achieves exact routing and logit parity (< 4e-3) (#228)")
    func bf16RCMv2DroppedScheduleForwardLogitAndRoutingParity() throws {
        let dir = try W49CaleFixture.makeTempDir(tag: "parity-bf16-rcm")
        defer { try? FileManager.default.removeItem(at: dir) }
        let donorJSON = W49CaleFixture.tinyConfigJSON(
            numHiddenLayers: 4, layerTypes: ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"], pleEnabled: true
        )
        let donorCfg = try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(donorJSON.utf8)).validated()
        let schedule = try CaleQwen4LayerSchedule.resolve(configuration: donorCfg, dropLayers: [1], pleEnabled: false)
        let compactCfg = try schedule.applying(to: donorCfg)
        #expect(compactCfg.base.numHiddenLayers == 3 && compactCfg.pleMode == .none)

        let refModel = Qwen4ExpModel(compactCfg)
        W49CaleFixture.seedCompactModel(refModel, dtype: .bfloat16, scale: 0.03, seed: 4902)
        try W49CaleFixture.writeSyntheticBF16RCMv2Checkpoint(in: dir, refModel: refModel)

        let (caleModel, payload, summary) = try Qwen4ExpModel.loadCale(from: dir)
        defer { payload.close() }
        #expect(summary.format == .coldStandaloneRCMBF16v2 && summary.attachedLayerIndices == [0, 1, 2])
        #expect(payload.pleRowStore == nil && !caleModel.model.hasAttachedNGramRowStore)
        let compactLayer0 = try #require(payload.bucketedLayers[0])
        #expect(throws: BasaltError.self) {
            try caleModel.attachCaleBucketedLayer(compactLayer0, forDonorLayer: 1, schedule: payload.layout.schedule)
        }
        try assertFullModelAndRoutingParity(reference: refModel, candidate: caleModel, dtype: .bfloat16, tolerance: 4e-3)
    }

    private func assertFullModelAndRoutingParity(
        reference: Qwen4ExpModel, candidate: Qwen4ExpModel, dtype: DType, tolerance: Float
    ) throws {
        let probeX = W49CaleFixture.deterministicMatrix(rows: 6, cols: 64, scale: 0.2, seed: 88, dtype: dtype).reshaped(1, 6, 64)
        for idx in 0 ..< reference.model.layers.count {
            let refMoE = try #require(reference.model.layers[idx].mlp as? Qwen4ExpSparseMoeBlock)
            let caleMoE = try #require(candidate.model.layers[idx].mlp as? CaleQwen4SparseMoeBlock)
            let rawLogits = refMoE.gate(probeX)
            let refIndices: MLXArray = if FusedMoERouterKernel.supports(rawLogits, k: refMoE.topK) {
                FusedMoERouterKernel.route(rawLogits, k: refMoE.topK, normTopkProb: refMoE.normTopkProb, softmaxBeforeTopK: true, weightDType: .float32).indices
            } else {
                LatentMoEReduction.routeSoftmax(logits: rawLogits, topK: refMoE.topK, normTopkProb: refMoE.normTopkProb).indices
            }
            let caleIndices = caleMoE.route(probeX).indices
            eval(refIndices, caleIndices)
            #expect(caleIndices.asArray(Int32.self) == refIndices.asArray(Int32.self))
        }
        let refCache = try reference.newCache(parameters: nil), caleCache = try candidate.newCache(parameters: nil)
        for tokens in [MLXArray([Int32(1), 5, 11, 23, 37, 42]).reshaped(1, 6), MLXArray([Int32(7)]).reshaped(1, 1)] {
            let refLogits = reference(tokens, cache: refCache).asType(.float32)
            let caleLogits = candidate(tokens, cache: caleCache).asType(.float32)
            eval(refLogits, caleLogits)
            #expect(isFinite(refLogits).all().item(Bool.self) && isFinite(caleLogits).all().item(Bool.self))
            #expect(abs(refLogits).max().item(Float.self) > 1e-4)
            let maxDiff = abs(caleLogits - refLogits).max().item(Float.self)
            #expect(maxDiff < tolerance, "maxAbsDiff=\(maxDiff) >= \(tolerance)")
            if dtype == .float32 {
                let refArgMax = argMax(refLogits, axis: -1).asType(.int32), caleArgMax = argMax(caleLogits, axis: -1).asType(.int32)
                eval(refArgMax, caleArgMax)
                #expect(caleArgMax.asArray(Int32.self) == refArgMax.asArray(Int32.self))
            }
        }
    }
}

extension W49CaleNativeLoaderTests {
    @Test("Enforces DJ-16 symlink, traversal, dangling symlink, and FIFO refusal across manifests, shards, backbone, and PLE files")
    func enforcesDJ16ContainmentAndSymlinkRefusal() throws {
        let root = try W49CaleFixture.makeTempDir(tag: "dj16-root")
        let outside = try W49CaleFixture.makeTempDir(tag: "dj16-outside")
        defer { try? FileManager.default.removeItem(at: root); try? FileManager.default.removeItem(at: outside) }
        let extShard = outside.appending(component: "ext.safetensors")
        try MLX.save(arrays: ["L00.b0.remap": MLXArray([Int32(0)])], url: extShard)
        try FileManager.default.createSymbolicLink(at: root.appending(component: "linked.safetensors"), withDestinationURL: extShard)
        let linkedMeta = """
        {"format":"cale_cartridge_mlx_v1","moe_shards":["linked.safetensors"],
         "layers":{"L00":{"n_buckets":1,"gu_fmt":"bf16","dn_fmt":"bf16","bucket_widths":[8],"bucket_experts":[1]}}}
        """
        try Data(linkedMeta.utf8).write(to: root.appending(component: "core_meta.json"))
        #expect(throws: BasaltError.self) { _ = try CaleNativeLoader.inspectLayout(at: root) }

        try Data(linkedMeta.replacingOccurrences(of: "linked.safetensors", with: "../dj16-outside/ext.safetensors").utf8)
            .write(to: root.appending(component: "core_meta.json"))
        #expect(throws: BasaltError.self) { _ = try CaleNativeLoader.inspectLayout(at: root) }

        try FileManager.default.removeItem(at: root.appending(component: "linked.safetensors"))
        try MLX.save(arrays: ["L00.b0.remap": MLXArray([Int32(0)])], url: root.appending(component: "packed.safetensors"))
        let validMeta = linkedMeta.replacingOccurrences(of: "linked.safetensors", with: "packed.safetensors")
        try Data(validMeta.utf8).write(to: root.appending(component: "core_meta.json"))
        let baseline = try CaleNativeLoader.inspectLayout(at: root)
        #expect(baseline.weightFileURLs.count == 1)

        try FileManager.default.createSymbolicLink(at: root.appending(component: "backbone.safetensors"), withDestinationURL: extShard)
        #expect(throws: BasaltError.self) { _ = try CaleNativeLoader.inspectLayout(at: root) }
        try FileManager.default.removeItem(at: root.appending(component: "backbone.safetensors"))

        try FileManager.default.createSymbolicLink(atPath: root.appending(component: "ple-store.json").path, withDestinationPath: "/nonexistent/ple.json")
        #expect(throws: BasaltError.self) { _ = try CaleNativeLoader.inspectLayout(at: root) }
        try FileManager.default.removeItem(at: root.appending(component: "ple-store.json"))

        try Data(validMeta.replacingOccurrences(of: "packed.safetensors", with: "pipe.safetensors").utf8)
            .write(to: root.appending(component: "core_meta.json"))
        #expect(Darwin.mkfifo(root.appending(component: "pipe.safetensors").path, 0o600) == 0)
        #expect(throws: BasaltError.self) { _ = try CaleNativeLoader.inspectLayout(at: root) }
    }

    @Test("Fails closed on missing remap/active, non-false sentinel active row, float remap dtype, colliding remap, and atomic rollback on model mismatch")
    func failsClosedOnCorruptBucketTensorsAndPreservesAtomicityOnModelMismatch() throws {
        let spec = W49RaggedLayerSpec(
            layerIndex: 0, widths: [8], bucketExperts: [2],
            numExperts: 4, hiddenSize: 64, denseIntermediate: 16, dtype: .float32, seed: 303
        )
        let good = W49CaleFixture.buildDenseRaggedLayer(spec, useSentinel: true, useUnsignedRemap: false)
        let meta = """
        {"format":"cale_cartridge_mlx_v1","num_hidden_layers":1,"hidden_size":64,"num_experts":4,
         "moe_shards":["packed.safetensors"],
         "layers":{"L00":{"n_buckets":1,"gu_fmt":"fp32","dn_fmt":"fp32","bucket_widths":[8],"bucket_experts":[2]}}}
        """
        var missingRemap = good.bucketTensors; missingRemap.removeValue(forKey: "L00.b0.remap")
        try assertCorruptLoadFails(tensors: missingRemap, meta: meta, tag: "missing-remap")

        var floatRemap = good.bucketTensors; floatRemap["L00.b0.remap"] = MLXArray([Float(0), 1, -1, -1])
        try assertCorruptLoadFails(tensors: floatRemap, meta: meta, tag: "float-remap")

        var dupSlot = good.bucketTensors; dupSlot["L00.b0.remap"] = MLXArray([Int32(0), 0, -1, -1])
        try assertCorruptLoadFails(tensors: dupSlot, meta: meta, tag: "dup-slot")

        var badSentinel = good.bucketTensors; badSentinel["L00.b0.active"] = MLXArray.ones([3, 8], dtype: .bool)
        try assertCorruptLoadFails(tensors: badSentinel, meta: meta, tag: "bad-sentinel")

        let cfgJSON = W49CaleFixture.tinyConfigJSON(numHiddenLayers: 2, layerTypes: ["linear_attention", "indexed_attention"], pleEnabled: false)
        let model = Qwen4ExpModel(try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: Data(cfgJSON.utf8)).validated())
        let validBucket = BucketedRaggedSwitchGLU(
            buckets: [], expertBucketIndex: MLXArray([Int32](repeating: -1, count: 6)),
            expertRemap: MLXArray([Int32](repeating: -1, count: 6)), hiddenSize: 64
        )
        let wrongHidden = BucketedRaggedSwitchGLU(
            buckets: [], expertBucketIndex: MLXArray([Int32](repeating: -1, count: 6)),
            expertRemap: MLXArray([Int32](repeating: -1, count: 6)), hiddenSize: 32
        )
        let fakeManifest = CaleCheckpointManifest(
            format: .cartridgeMLXv1, weightFiles: ["packed.safetensors"],
            topology: CaleModelTopology(numHiddenLayers: 2, numExperts: 6, hiddenSize: 64)
        )
        let fakeLayout = CaleLoadedLayout(
            manifest: fakeManifest,
            files: CaleCheckpointFiles(manifestURL: URL(fileURLWithPath: "/tmp/core_meta.json"), weightFileURLs: []),
            schedule: try CaleQwen4LayerSchedule.resolve(donorLayerCount: 2, fullAttentionInterval: 2, dropLayers: [])
        )
        let badPayload = CaleLoadedPayload(layout: fakeLayout, bucketedLayers: [0: validBucket, 1: wrongHidden])
        #expect(throws: BasaltError.self) { _ = try model.applyCalePayload(badPayload) }
        #expect(model.attachedCaleLayerIndices.isEmpty)
    }

    private func assertCorruptLoadFails(tensors: [String: MLXArray], meta: String, tag: String) throws {
        let dir = try W49CaleFixture.makeTempDir(tag: tag)
        defer { try? FileManager.default.removeItem(at: dir) }
        try MLX.save(arrays: tensors, url: dir.appending(component: "packed.safetensors"))
        try Data(meta.utf8).write(to: dir.appending(component: "core_meta.json"))
        let layout = try CaleNativeLoader.inspectLayout(at: dir)
        #expect(throws: BasaltError.self) { _ = try CaleNativeLoader.loadBucketedLayers(from: dir, layout: layout) }
    }
}

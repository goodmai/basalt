import BasaltCore
import Foundation
import MLX

package struct CompatBF16ReceiptEntry: Codable, Sendable, Equatable {
    package let sourceName: String
    package let targetName: String
    package let sourceType: String
    package let targetDType: String
    package let shape: [Int]
    package let shardIndex: Int

    enum CodingKeys: String, CodingKey {
        case sourceName = "source_name"
        case targetName = "target_name"
        case sourceType = "source_type"
        case targetDType = "target_dtype"
        case shape
        case shardIndex = "shard_index"
    }
}

package struct CompatBF16Receipt: Codable, Sendable, Equatable {
    package let sourceShards: [String]
    package let inPlaceShards: [String]
    package let convertedCount: Int
    package let convertedBytes: Int64
    package let skippedInPlaceCount: Int
    package let trunkLayers: Int?
    package let entries: [CompatBF16ReceiptEntry]

    enum CodingKeys: String, CodingKey {
        case sourceShards = "source_shards"
        case inPlaceShards = "in_place_shards"
        case convertedCount = "converted_count"
        case convertedBytes = "converted_bytes"
        case skippedInPlaceCount = "skipped_in_place_count"
        case trunkLayers = "trunk_layers"
        case entries
    }
}

package enum GGUFCompatBF16Policy {
    private static let excludedTokens = [
        "_exps.", "per_layer_token_embd", "token_embd.", "output.weight",
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    ]

    private static let includedTokens = [
        "hc_", "hyper_connection", "input_mix_weight", "block_inject_weight",
        "ple_", "ple.", "indexer", "ssm_", "linear_attn",
        "q_norm", "k_norm", "attn_norm", "ffn_norm", "post_attention_norm",
        "attn_qkv_gate", "attn_gate", "ffn_gate_inp",
    ]

    package static func shouldConvertToBF16(
        sourceName: String,
        targetName: String,
        rawType: UInt32
    ) -> Bool {
        if rawType == GGMLType.bf16.rawValue { return false }
        for excluded in excludedTokens where sourceName.contains(excluded) || targetName.contains(excluded) {
            return false
        }
        return includedTokens.contains { sourceName.contains($0) || targetName.contains($0) }
    }

    package static func blockIndex(of name: String) -> Int? {
        let parts = name.split(separator: ".", maxSplits: 2)
        guard parts.count == 3, parts[0] == "blk", let idx = Int(parts[1]) else { return nil }
        return idx
    }
}

package enum GGUFCompatBF16Exporter {
    package static let receiptFilename = "compat-bf16.json"

    private struct ExportAccumulator {
        var entries: [CompatBF16ReceiptEntry] = []
        var convertedBytes: Int64 = 0
        var skippedInPlace = 0
        var inPlaceShardSet: Set<String> = []
    }

    package static func export(
        from shardURL: URL,
        outputDirectory: URL,
        layout: any GGUFTensorLayout,
        trunkLayers: Int? = nil
    ) throws(BasaltError) -> CompatBF16Receipt {
        let shards = try GGUFShardResolver.resolveSplitShardsChecked(from: shardURL)
        do {
            try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        } catch {
            throw .inferenceError("compat-bf16: failed creating output directory: \(error.localizedDescription)")
        }
        var writer = ShardWriter(directory: outputDirectory, maxBytes: 4 << 30, metadata: ["format": "mlx", "compat_bf16": "true"])
        var acc = ExportAccumulator()
        for (shardIdx, url) in shards.enumerated() {
            try processShard(url: url, shardIdx: shardIdx, layout: layout, trunkLayers: trunkLayers, writer: &writer, acc: &acc)
        }
        do {
            _ = try writer.finish()
        } catch {
            throw .inferenceError("compat-bf16: failed finalizing safetensors: \(error.localizedDescription)")
        }
        let receipt = CompatBF16Receipt(
            sourceShards: shards.map(\.path),
            inPlaceShards: acc.inPlaceShardSet.sorted(),
            convertedCount: acc.entries.count,
            convertedBytes: acc.convertedBytes,
            skippedInPlaceCount: acc.skippedInPlace,
            trunkLayers: trunkLayers,
            entries: acc.entries
        )
        try writeReceipt(receipt, to: outputDirectory.appending(component: receiptFilename))
        return receipt
    }

    private static func processShard(
        url: URL,
        shardIdx: Int,
        layout: any GGUFTensorLayout,
        trunkLayers: Int?,
        writer: inout ShardWriter,
        acc: inout ExportAccumulator
    ) throws(BasaltError) {
        let (header, _) = try GGUFHeaderInfo.read(from: url)
        let mapped = try mapData(url: url)
        for raw in header.tensors {
            if let trunkLayers, let blk = GGUFCompatBF16Policy.blockIndex(of: raw.name), blk >= trunkLayers {
                continue
            }
            let probe = GGUFTensor(name: raw.name, type: raw.ggmlType ?? .f32, dims: raw.dims, offset: 0)
            let targetName = layout.plan(probe)?.target ?? raw.name
            guard GGUFCompatBF16Policy.shouldConvertToBF16(
                sourceName: raw.name,
                targetName: targetName,
                rawType: raw.rawType
            ) else {
                acc.skippedInPlace += 1
                acc.inPlaceShardSet.insert(url.path)
                continue
            }
            let array = try decodeToBF16(raw: raw, mapped: mapped, path: url.path)
            acc.convertedBytes += Int64(array.nbytes)
            do {
                try writer.add([targetName: array])
            } catch {
                throw .inferenceError("compat-bf16: failed writing \(targetName): \(error.localizedDescription)")
            }
            acc.entries.append(CompatBF16ReceiptEntry(
                sourceName: raw.name,
                targetName: targetName,
                sourceType: raw.ggmlType?.name ?? GGUFLegacyOrTernaryType(rawValue: raw.rawType)?.name ?? "raw_\(raw.rawType)",
                targetDType: "bfloat16",
                shape: array.shape,
                shardIndex: shardIdx
            ))
        }
    }

    private static func writeReceipt(_ receipt: CompatBF16Receipt, to url: URL) throws(BasaltError) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        do {
            let json = try encoder.encode(receipt)
            try json.write(to: url)
        } catch {
            throw .inferenceError("compat-bf16: failed writing \(receiptFilename): \(error.localizedDescription)")
        }
    }

    private static func mapData(url: URL) throws(BasaltError) -> Data {
        do {
            return try Data(contentsOf: url, options: .alwaysMapped)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: "cannot map GGUF shard: \(error.localizedDescription)")
        }
    }

    private static func decodeToBF16(raw: GGUFRawTensorInfo, mapped: Data, path: String) throws(BasaltError) -> MLXArray {
        let count = raw.dims.reduce(1, *)
        let shape = raw.dims.count == 1 ? [count] : Array(raw.dims.reversed())
        let floats: [Float]
        if let ggml = raw.ggmlType {
            let (be, bb) = ggml.block
            let bytes = (count / be) * bb
            let start = Int(raw.byteOffset)
            guard start >= 0, start + bytes <= mapped.count else {
                throw .modelConfigurationInvalid(path: path, reason: "tensor \(raw.name) exceeds shard bounds")
            }
            floats = GGUFDequant.floats(mapped.bytes.extracting(start ..< start + bytes), type: ggml, count: count)
        } else if let legacy = GGUFLegacyOrTernaryType(rawValue: raw.rawType) {
            let (be, bb) = legacy.block
            let bytes = (count / be) * bb
            let start = Int(raw.byteOffset)
            guard start >= 0, start + bytes <= mapped.count else {
                throw .modelConfigurationInvalid(path: path, reason: "tensor \(raw.name) exceeds shard bounds")
            }
            floats = GGUFDequant.floats(mapped.bytes.extracting(start ..< start + bytes), legacyOrTernary: legacy, count: count)
        } else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported GGUF raw type \(raw.rawType) for \(raw.name)")
        }
        return MLXArray(floats, shape).asType(.bfloat16)
    }
}

extension GGUFImporter {
    package func runCompatBF16(
        output: URL,
        trunkLayers: Int? = nil
    ) throws(BasaltError) -> CompatBF16Receipt {
        try GGUFCompatBF16Exporter.export(
            from: file.url,
            outputDirectory: output,
            layout: layout,
            trunkLayers: trunkLayers
        )
    }
}

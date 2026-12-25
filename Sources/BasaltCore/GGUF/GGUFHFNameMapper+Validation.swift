import Foundation

extension GGUFHFNameMapper {
    public static func tokenizerMetadata(sourceURL: URL, embeddingRows: Int? = nil) throws(BasaltError) -> [(key: String, value: GGUFValue)] {
        let tokURL = sourceURL.appending(component: "tokenizer.json")
        guard let data = try? Data(contentsOf: tokURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let model = json["model"] as? [String: Any] else {
            throw .modelConfigurationInvalid(path: tokURL.path, reason: "GGUF export requires readable tokenizer.json")
        }
        let modelType = (model["type"] as? String) ?? ""
        guard modelType == "BPE" else {
            throw .modelConfigurationInvalid(path: tokURL.path, reason: "GGUF export supports only BPE tokenizers, got '\(modelType)'")
        }
        let merges = try parseBPEMerges(model["merges"], path: tokURL.path)
        var (tokens, tokenTypes) = try parseBPETokens(model: model, root: json, path: tokURL.path)
        if let embeddingRows {
            try padTokenizer(&tokens, types: &tokenTypes, to: embeddingRows, path: tokURL.path)
        }
        var meta: [(key: String, value: GGUFValue)] = [
            ("tokenizer.ggml.model", .string("gpt2")),
            ("tokenizer.ggml.pre", .string("qwen2")),
            ("tokenizer.ggml.tokens", .array(tokens.map { .string($0) })),
            ("tokenizer.ggml.token_type", .array(tokenTypes.map { .int($0) })),
            ("tokenizer.ggml.merges", .array(merges.map { .string($0) })),
        ]
        if embeddingRows != nil {
            meta.append(contentsOf: try optionalSpecialTokenIDs(
                configURL: sourceURL.appending(component: "config.json"),
                vocabCount: tokens.count
            ))
        }
        return meta
    }

    private static func padTokenizer(
        _ tokens: inout [String],
        types: inout [Int64],
        to targetRows: Int,
        path: String
    ) throws(BasaltError) {
        guard targetRows >= tokens.count else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "GGUF tokenizer count \(tokens.count) exceeds token_embd.weight rows \(targetRows)"
            )
        }
        var existing = Set(tokens)
        while tokens.count < targetRows {
            var candidate = "<|unused_\(tokens.count)|>"
            var suffix = 0
            while existing.contains(candidate) {
                suffix += 1
                candidate = "<|unused_\(tokens.count)_\(suffix)|>"
            }
            existing.insert(candidate)
            tokens.append(candidate)
            types.append(5)
        }
    }
}

extension GGUFHFNameMapper {
    private static func parseBPEMerges(_ raw: Any?, path: String) throws(BasaltError) -> [String] {
        guard let list = raw as? [Any], !list.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF BPE export requires non-empty model.merges")
        }
        var out: [String] = []
        out.reserveCapacity(list.count)
        for item in list {
            if let text = item as? String {
                let parts = text.split(separator: " ", omittingEmptySubsequences: false)
                guard parts.count == 2, !parts[0].isEmpty, !parts[1].isEmpty else {
                    throw .modelConfigurationInvalid(path: path, reason: "GGUF BPE string merge must contain exactly two non-empty tokens")
                }
                out.append(text)
            } else if let pair = item as? [String], pair.count == 2, !pair[0].isEmpty, !pair[1].isEmpty, !pair[0].contains(" "), !pair[1].contains(" ") {
                out.append("\(pair[0]) \(pair[1])")
            } else {
                throw .modelConfigurationInvalid(path: path, reason: "GGUF BPE model.merges contains invalid entry")
            }
        }
        return out
    }

    private static func parseBPETokens(
        model: [String: Any],
        root: [String: Any],
        path: String
    ) throws(BasaltError) -> ([String], [Int64]) {
        guard let vocab = model["vocab"] as? [String: Any], !vocab.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF BPE export requires non-empty model.vocab")
        }
        var byID: [Int: (token: String, kind: Int64)] = [:]
        var seenText: Set<String> = []
        for (token, rawID) in vocab {
            guard let id = try parseStrictNonNegativeInt(rawID), byID[id] == nil else {
                throw .modelConfigurationInvalid(path: path, reason: "GGUF BPE vocab has invalid or duplicate id for '\(token)'")
            }
            guard seenText.insert(token).inserted else {
                throw .modelConfigurationInvalid(path: path, reason: "GGUF BPE vocab contains duplicate token text '\(token)'")
            }
            byID[id] = (token, 1)
        }
        if let added = root["added_tokens"] as? [[String: Any]] {
            try mergeAddedTokens(added, into: &byID, seenText: &seenText, path: path)
        } else if root["added_tokens"] != nil {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF tokenizer.json added_tokens must be an array of objects")
        }
        var tokens: [String] = []
        var kinds: [Int64] = []
        tokens.reserveCapacity(byID.count)
        kinds.reserveCapacity(byID.count)
        for id in 0 ..< byID.count {
            guard let entry = byID[id] else {
                throw .modelConfigurationInvalid(path: path, reason: "GGUF BPE vocab IDs must be contiguous 0..<\(byID.count), missing \(id)")
            }
            tokens.append(entry.token)
            kinds.append(entry.kind)
        }
        return (tokens, kinds)
    }

    private static func mergeAddedTokens(
        _ added: [[String: Any]],
        into byID: inout [Int: (token: String, kind: Int64)],
        seenText: inout Set<String>,
        path: String
    ) throws(BasaltError) {
        for item in added {
            guard let id = try parseStrictNonNegativeInt(item["id"]),
                  let content = item["content"] as? String else {
                throw .modelConfigurationInvalid(path: path, reason: "GGUF added_tokens entry requires integer id and string content")
            }
            let special: Bool
            if let rawSpecial = item["special"] {
                guard let flag = parseStrictBool(rawSpecial) else {
                    throw .modelConfigurationInvalid(path: path, reason: "GGUF added_tokens 'special' must be boolean")
                }
                special = flag
            } else {
                special = false
            }
            let kind: Int64 = special ? 3 : 4
            if let existing = byID[id] {
                guard existing.token == content else {
                    throw .modelConfigurationInvalid(path: path, reason: "GGUF added_tokens id \(id) conflicts with vocab token '\(existing.token)'")
                }
            } else {
                guard seenText.insert(content).inserted else {
                    throw .modelConfigurationInvalid(path: path, reason: "GGUF added_tokens contains duplicate token text '\(content)'")
                }
            }
            byID[id] = (content, kind)
        }
    }

    private static func optionalSpecialTokenIDs(configURL: URL, vocabCount: Int) throws(BasaltError) -> [(key: String, value: GGUFValue)] {
        guard let data = try? Data(contentsOf: configURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            return []
        }
        let mapping: [(String, String)] = [
            ("bos_token_id", "tokenizer.ggml.bos_token_id"),
            ("eos_token_id", "tokenizer.ggml.eos_token_id"),
            ("pad_token_id", "tokenizer.ggml.padding_token_id"),
        ]
        var out: [(key: String, value: GGUFValue)] = []
        for (src, dst) in mapping {
            guard let raw = json[src], !(raw is NSNull) else { continue }
            let id = try parseSpecialTokenID(raw, key: src, vocabCount: vocabCount, path: configURL.path)
            out.append((dst, .uint(UInt64(id))))
        }
        return out
    }

    private static func parseSpecialTokenID(_ raw: Any, key: String, vocabCount: Int, path: String) throws(BasaltError) -> Int {
        if key == "eos_token_id", let list = raw as? [Any] {
            guard !list.isEmpty else {
                throw .modelConfigurationInvalid(path: path, reason: "GGUF config 'eos_token_id' array cannot be empty")
            }
            var unique: Set<Int> = []
            for item in list {
                guard let id = try parseStrictNonNegativeInt(item), id < vocabCount else {
                    throw .modelConfigurationInvalid(path: path, reason: "GGUF config 'eos_token_id' element must be integer in 0..<\(vocabCount)")
                }
                unique.insert(id)
            }
            guard unique.count == 1, let single = unique.first else {
                throw .modelConfigurationInvalid(path: path, reason: "GGUF config 'eos_token_id' has multiple distinct stop tokens \(unique.sorted())")
            }
            return single
        }
        guard let id = try parseStrictNonNegativeInt(raw), id < vocabCount else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF config '\(key)' must be integer in 0..<\(vocabCount)")
        }
        return id
    }
}

extension GGUFHFNameMapper {
    public static func validateCompleteModel(
        arch: GGUFExportArchitecture,
        emitted: [String: [Int]],
        configURL: URL
    ) throws(BasaltError) {
        let cfg = try loadExportShapeSpec(configURL: configURL, ggufArch: arch.ggufArch)
        try requireDims("token_embd.weight", expected: nil, in: emitted, path: configURL.path) { dims in
            dims.count == 2 && dims[0] == cfg.hidden && (cfg.vocabSize == nil || dims[1] == cfg.vocabSize)
        }
        try requireDims("output_norm.weight", expected: [cfg.hidden], in: emitted, path: configURL.path)
        let vocabCount = cfg.vocabSize ?? emitted["token_embd.weight"]?[1]
        if let outDims = emitted["output.weight"] {
            guard outDims.count == 2, outDims[0] == cfg.hidden, vocabCount == nil || outDims[1] == vocabCount else {
                throw .modelConfigurationInvalid(
                    path: configURL.path,
                    reason: "GGUF tensor 'output.weight' dims \(outDims) do not match expected [\(cfg.hidden), \(vocabCount.map(String.init) ?? "vocab")]"
                )
            }
        } else if !cfg.tiedEmbeddings {
            throw .modelConfigurationInvalid(
                path: configURL.path,
                reason: "GGUF export missing required 'output.weight' (tie_word_embeddings is false)"
            )
        }
        try rejectOutOfRangeLayers(emitted: emitted, layerCount: cfg.layers, path: configURL.path)
        for layer in 0 ..< cfg.layers {
            try validateLayerTensors(layer: layer, cfg: cfg, emitted: emitted, path: configURL.path)
        }
    }

    private struct ExportShapeSpec {
        let ggufArch: String
        let hidden: Int
        let intermediate: Int
        let layers: Int
        let heads: Int
        let kvHeads: Int
        let headDim: Int
        let vocabSize: Int?
        let tiedEmbeddings: Bool
    }

    private static func loadExportShapeSpec(configURL: URL, ggufArch: String) throws(BasaltError) -> ExportShapeSpec {
        guard let data = try? Data(contentsOf: configURL),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "missing or unreadable config.json for GGUF validation")
        }
        let hidden = try parseStrictPositiveInt(json["hidden_size"], key: "hidden_size", path: configURL.path)
        let intermediate = try parseStrictPositiveInt(json["intermediate_size"], key: "intermediate_size", path: configURL.path)
        let layers = try parseStrictPositiveInt(json["num_hidden_layers"], key: "num_hidden_layers", path: configURL.path)
        let heads = try parseStrictPositiveInt(json["num_attention_heads"], key: "num_attention_heads", path: configURL.path)
        let kvRaw = json["num_key_value_heads"] ?? json["num_attention_heads"]
        let kvHeads = try parseStrictPositiveInt(kvRaw, key: "num_key_value_heads", path: configURL.path)
        guard heads.isMultiple(of: kvHeads) else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "num_attention_heads \(heads) must be divisible by num_key_value_heads \(kvHeads)")
        }
        let headDim: Int
        if let rawHD = json["head_dim"] {
            headDim = try parseStrictPositiveInt(rawHD, key: "head_dim", path: configURL.path)
        } else {
            guard hidden.isMultiple(of: heads) else {
                throw .modelConfigurationInvalid(path: configURL.path, reason: "hidden_size \(hidden) is not divisible by num_attention_heads \(heads)")
            }
            headDim = hidden / heads
        }
        let (qWidth, qOv) = heads.multipliedReportingOverflow(by: headDim)
        let (kvWidth, kvOv) = kvHeads.multipliedReportingOverflow(by: headDim)
        guard !qOv, !kvOv, qWidth > 0, kvWidth > 0 else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "GGUF attention projection width overflows Int")
        }
        if ggufArch == "qwen2", qWidth != hidden {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "qwen2 q_proj width \(qWidth) must equal hidden_size \(hidden)")
        }
        var vocabSize: Int? = nil
        if let rawVocab = json["vocab_size"], !(rawVocab is NSNull) {
            guard let v = try parseStrictNonNegativeInt(rawVocab), v > 0 else {
                throw .modelConfigurationInvalid(path: configURL.path, reason: "vocab_size must be a positive integer")
            }
            vocabSize = v
        }
        let tied: Bool
        if let rawTied = json["tie_word_embeddings"] {
            guard let flag = parseStrictBool(rawTied) else {
                throw .modelConfigurationInvalid(path: configURL.path, reason: "tie_word_embeddings must be boolean")
            }
            tied = flag
        } else {
            tied = false
        }
        return ExportShapeSpec(
            ggufArch: ggufArch, hidden: hidden, intermediate: intermediate, layers: layers,
            heads: heads, kvHeads: kvHeads, headDim: headDim, vocabSize: vocabSize, tiedEmbeddings: tied
        )
    }
}

extension GGUFHFNameMapper {
    private static func validateLayerTensors(
        layer: Int,
        cfg: ExportShapeSpec,
        emitted: [String: [Int]],
        path: String
    ) throws(BasaltError) {
        let p = "blk.\(layer)."
        let qWidth = cfg.heads * cfg.headDim
        let kvWidth = cfg.kvHeads * cfg.headDim
        try requireDims("\(p)attn_norm.weight", expected: [cfg.hidden], in: emitted, path: path)
        try requireDims("\(p)ffn_norm.weight", expected: [cfg.hidden], in: emitted, path: path)
        try requireDims("\(p)attn_q.weight", expected: [cfg.hidden, qWidth], in: emitted, path: path)
        try requireDims("\(p)attn_k.weight", expected: [cfg.hidden, kvWidth], in: emitted, path: path)
        try requireDims("\(p)attn_v.weight", expected: [cfg.hidden, kvWidth], in: emitted, path: path)
        try requireDims("\(p)attn_output.weight", expected: [qWidth, cfg.hidden], in: emitted, path: path)
        try requireDims("\(p)ffn_gate.weight", expected: [cfg.hidden, cfg.intermediate], in: emitted, path: path)
        try requireDims("\(p)ffn_up.weight", expected: [cfg.hidden, cfg.intermediate], in: emitted, path: path)
        try requireDims("\(p)ffn_down.weight", expected: [cfg.intermediate, cfg.hidden], in: emitted, path: path)
        try validateOptionalBias("\(p)attn_q.bias", width: qWidth, in: emitted, path: path)
        try validateOptionalBias("\(p)attn_k.bias", width: kvWidth, in: emitted, path: path)
        try validateOptionalBias("\(p)attn_v.bias", width: kvWidth, in: emitted, path: path)
        try validateOptionalBias("\(p)attn_output.bias", width: cfg.hidden, in: emitted, path: path)
        try validateOptionalBias("\(p)ffn_gate.bias", width: cfg.intermediate, in: emitted, path: path)
        try validateOptionalBias("\(p)ffn_up.bias", width: cfg.intermediate, in: emitted, path: path)
        try validateOptionalBias("\(p)ffn_down.bias", width: cfg.hidden, in: emitted, path: path)
        if cfg.ggufArch == "qwen3" {
            try requireDims("\(p)attn_q_norm.weight", expected: [cfg.headDim], in: emitted, path: path)
            try requireDims("\(p)attn_k_norm.weight", expected: [cfg.headDim], in: emitted, path: path)
        }
    }

    private static func validateOptionalBias(_ name: String, width: Int, in emitted: [String: [Int]], path: String) throws(BasaltError) {
        guard let dims = emitted[name] else { return }
        if dims != [width] {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF bias '\(name)' dims \(dims) != expected [\(width)]")
        }
    }

    private static func rejectOutOfRangeLayers(emitted: [String: [Int]], layerCount: Int, path: String) throws(BasaltError) {
        for name in emitted.keys where name.hasPrefix("blk.") {
            let rest = name.dropFirst(4)
            guard let dot = rest.firstIndex(of: "."), let idx = Int(rest[..<dot]), idx >= 0, idx < layerCount else {
                throw .modelConfigurationInvalid(path: path, reason: "GGUF export emitted layer tensor '\(name)' outside 0..<\(layerCount)")
            }
        }
    }

    private static func requireDims(
        _ name: String,
        expected: [Int]?,
        in emitted: [String: [Int]],
        path: String,
        predicate: (([Int]) -> Bool)? = nil
    ) throws(BasaltError) {
        guard let dims = emitted[name] else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF export missing required tensor '\(name)'")
        }
        if let expected, dims != expected {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF tensor '\(name)' dims \(dims) != expected \(expected)")
        }
        if let predicate, !predicate(dims) {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF tensor '\(name)' has invalid dims \(dims)")
        }
    }
}

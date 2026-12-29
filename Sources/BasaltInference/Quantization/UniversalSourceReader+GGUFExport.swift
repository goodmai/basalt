import BasaltCore
import Darwin
import Foundation
import MLX

enum GGUFDenseExporter {
    struct PreparedExport {
        let resolved: GGUFSourceResolver.ResolvedSource
        let files: [GGUFFile]
        let totalBytes: Int64
        let config: [String: Any]
        let layout: any GGUFTensorLayout
        let prefix: String
    }

    struct DecodeContext {
        let file: GGUFFile
        let layout: any GGUFTensorLayout
        let prefix: String
        let dtype: DType
    }

    private struct ExtraTensorPayload {
        let name: String
        let dims: [Int]
        let offset: Int
        let floats: [Float]
    }

    static func validateOutputDoesNotOverlap(source: URL, output: URL) throws(BasaltError) {
        let srcStd = source.standardizedFileURL.resolvingSymlinksInPath().path
        let outStd = output.standardizedFileURL.resolvingSymlinksInPath().path
        guard outStd != srcStd, !outStd.hasPrefix(srcStd + "/"), !srcStd.hasPrefix(outStd + "/") else {
            throw .invalidRequestStructure(details: "convert: output directory overlaps GGUF source")
        }
    }

    static func prepare(from source: URL, dtype: DType) throws -> PreparedExport {
        guard let resolved = try GGUFSourceResolver.resolve(at: source) else {
            throw BasaltError.modelNotFound(identifier: source.path)
        }
        let (files, totalBytes) = try openValidatedFiles(for: resolved)
        let metadata = GGUFConfigSynthesizer.mergeMetadata(from: files)
        let config = try loadOrSynthesizeConfig(resolved: resolved, files: files, metadata: metadata, dtype: dtype)
        let (layout, prefix) = resolveLayout(resolved: resolved, config: config, metadata: metadata)
        return PreparedExport(
            resolved: resolved, files: files, totalBytes: totalBytes,
            config: config, layout: layout, prefix: prefix
        )
    }

    private static func openValidatedFiles(
        for resolved: GGUFSourceResolver.ResolvedSource
    ) throws(BasaltError) -> (files: [GGUFFile], totalBytes: Int64) {
        var files: [GGUFFile] = []
        files.reserveCapacity(resolved.shardURLs.count)
        var totalBytes: Int64 = 0
        for index in resolved.shardURLs.indices {
            let resolvedPath = resolved.resolvedShardPaths[index]
            let (_, fileSize) = try GGUFHeaderValidator.readValidatedHeader(
                resolvedPath: resolvedPath, displayPath: resolved.shardURLs[index].path
            )
            let (nextTotal, overflow) = totalBytes.addingReportingOverflow(fileSize)
            guard !overflow else {
                throw .weightsCorrupted(path: resolved.displayURL.path, reason: "GGUF total byte size overflows")
            }
            totalBytes = nextTotal
            files.append(try GGUFFile(url: URL(fileURLWithPath: resolvedPath)))
        }
        return (files, totalBytes)
    }

    private static func loadOrSynthesizeConfig(
        resolved: GGUFSourceResolver.ResolvedSource,
        files: [GGUFFile],
        metadata: [String: GGUFValue],
        dtype: DType
    ) throws -> [String: Any] {
        let cfgURL = resolved.sidecarDirectory.appending(component: "config.json")
        guard PosixIO.lstat(path: cfgURL.path) != nil else {
            return GGUFConfigSynthesizer.synthesize(metadata: metadata, files: files, dtype: dtype)
        }
        let raw = try HubPathContainment.readContainedFile(cfgURL, under: resolved.sidecarDirectory)
        guard var json = (try JSONSerialization.jsonObject(with: raw)) as? [String: Any] else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "invalid companion config.json")
        }
        for key in UniversalSourceReader.customConfigKeys { json[key] = nil }
        if var textCfg = json["text_config"] as? [String: Any] {
            for key in UniversalSourceReader.customConfigKeys { textCfg[key] = nil }
            json["text_config"] = textCfg
        }
        json["torch_dtype"] = dtype == .float16 ? "float16" : "bfloat16"
        return json
    }

    private static func resolveLayout(
        resolved: GGUFSourceResolver.ResolvedSource,
        config: [String: Any],
        metadata: [String: GGUFValue]
    ) -> (layout: any GGUFTensorLayout, prefix: String) {
        let hasConfigFile = PosixIO.lstat(path: resolved.sidecarDirectory.appending(component: "config.json").path) != nil
        let explicitPrefix = config["text_config"] != nil ? "language_model.model." : nil
        if hasConfigFile, let specialized = try? GGUFImporter.layout(template: resolved.sidecarDirectory) {
            return (specialized, explicitPrefix ?? "model.")
        }
        let text = config["text_config"] as? [String: Any] ?? config
        let modelType = (text["model_type"] as? String) ?? (config["model_type"] as? String)
        if let generic = GGUFGenericArchitectureLayouts.layout(
            architecture: modelType, metadata: metadata, prefix: explicitPrefix
        ) {
            let arch = GGUFGenericArchitecture.resolve(architecture: modelType, metadata: metadata)
            return (generic, explicitPrefix ?? arch?.defaultPrefix ?? "model.")
        }
        let fallbackPrefix = explicitPrefix ?? "model."
        return (GGUFQwen3Layout(prefix: fallbackPrefix), fallbackPrefix)
    }

    static func decodeFile(_ ctx: DecodeContext, emit: (String, MLXArray) throws -> Void) throws {
        let importer = GGUFImporter(file: ctx.file, layout: ctx.layout, grid: .native)
        let macaqBlock = GGUFImporter.macaqHadamardBlock(in: ctx.file)
        var dummySummary = GGUFImporter.Summary()
        for tensor in ctx.file.tensors {
            if tensor.name.hasSuffix(".pre_scale"),
               ctx.file.tensor(String(tensor.name.dropLast(".pre_scale".count)) + ".weight") != nil {
                continue
            }
            if ctx.layout is GGUFMuseGlimmerLayout, tensor.name.lowercased().hasPrefix("dflash") { continue }
            if importer.isConsumedQwen3NextCompanion(tensor.name) { continue }
            let plan = ctx.layout.plan(tensor) ?? GGUFConfigSynthesizer.fallbackPlan(for: tensor, prefix: ctx.prefix)
            if let split = try importer.importQwen3NextSplit(tensor, plan: plan, macaqBlock: macaqBlock, summary: &dummySummary) {
                for (key, value) in split.arrays {
                    try emit(key, value.dtype.isFloatingPoint ? value.asType(ctx.dtype) : value)
                }
                continue
            }
            let preTensor = tensor.name.hasSuffix(".weight")
                ? ctx.file.tensor(String(tensor.name.dropLast(".weight".count)) + ".pre_scale")
                : nil
            let converted = importer.convert(tensor, plan, bits: nil, dense: ctx.dtype, preScale: preTensor, macaqBlock: macaqBlock)
            for (key, value) in converted { try emit(key, value) }
        }
        for tensor in ctx.file.gyroTrellisTensors {
            let payload = ExtraTensorPayload(
                name: tensor.name, dims: tensor.dims, offset: tensor.offset, floats: ctx.file.gyroFloats(tensor)
            )
            try emitExtraPayload(payload, importer: importer, ctx: ctx, emit: emit)
        }
        for tensor in ctx.file.ikLlamaTensors {
            let payload = ExtraTensorPayload(
                name: tensor.name, dims: tensor.dims, offset: tensor.offset, floats: try ctx.file.ikLlamaFloats(tensor)
            )
            try emitExtraPayload(payload, importer: importer, ctx: ctx, emit: emit)
        }
    }

    private static func emitExtraPayload(
        _ payload: ExtraTensorPayload,
        importer: GGUFImporter,
        ctx: DecodeContext,
        emit: (String, MLXArray) throws -> Void
    ) throws {
        let proxy = GGUFTensor(name: payload.name, type: .f32, dims: payload.dims, offset: payload.offset)
        let plan = ctx.layout.plan(proxy) ?? GGUFConfigSynthesizer.fallbackPlan(for: proxy, prefix: ctx.prefix)
        let shape = payload.dims.count == 1 ? [proxy.count] : Array(payload.dims.reversed())
        let rows = proxy.count / max(1, proxy.rowLength)
        let array = importer.applyTransform(MLXArray(payload.floats, shape), plan: plan, tensor: proxy, rows: rows)
        try emit(plan.target, array.asType(ctx.dtype))
    }
}

extension GGUFDenseExporter {
    private static let singleFileSidecars = [
        "tokenizer.json", "tokenizer_config.json", "generation_config.json",
        "special_tokens_map.json", "added_tokens.json", "chat_template.json",
        "chat_template.jinja", "merges.txt", "vocab.json",
        "preprocessor_config.json", "tokenizer.model", "sentencepiece.bpe.model",
    ]

    static func copySidecarsSafely(resolved: GGUFSourceResolver.ResolvedSource, to output: URL) throws {
        let dir = resolved.sidecarDirectory
        let names: [String] = if resolved.isSingleFile {
            singleFileSidecars
        } else {
            (try FileManager.default.contentsOfDirectory(atPath: dir.path))
                .filter { !$0.hasPrefix(".") && HubPathContainment.isSafePathComponent($0) }
                .sorted()
        }
        for name in names {
            if !resolved.isSingleFile, isSkippedSidecar(name.lowercased()) { continue }
            let src = dir.appending(component: name)
            guard let info = PosixIO.lstat(path: src.path) else { continue }
            if (info.st_mode & S_IFMT) == S_IFDIR { continue }
            if (info.st_mode & S_IFMT) == S_IFLNK, PosixIO.isDirectory(path: src.path) { continue }
            let data = try HubPathContainment.readContainedFile(src, under: dir, maxBytes: 128 << 20)
            try data.write(to: output.appending(component: name))
        }
    }

    private static func isSkippedSidecar(_ lower: String) -> Bool {
        let skipSuffixes = [".safetensors", ".safetensors.index.json", ".gguf", ".bslt", ".strata", ".tffp6"]
        return lower == "config.json"
            || lower == GaugeRoPECodecStore.fileName
            || lower == Tucker3DGaugeConfig.codecFileName
            || LAMQUniversalConverter.isManifestFile(lower)
            || skipSuffixes.contains(where: { lower.hasSuffix($0) })
    }
}

private enum GGUFConfigSynthesizer {
    private static let extraBlockNames: [String: String] = [
        "ffn_gate.bias": "mlp.gate_proj.bias",
        "ffn_up.bias": "mlp.up_proj.bias",
        "ffn_down.bias": "mlp.down_proj.bias",
        "attn_norm.bias": "input_layernorm.bias",
        "ffn_norm.bias": "post_attention_layernorm.bias",
        "post_attention_norm.bias": "post_attention_layernorm.bias",
    ]

    private static let modelTypeAliases: [String: String] = [
        "qwen2": "qwen2", "qwen2_moe": "qwen2", "qwen2moe": "qwen2",
        "qwen3": "qwen3", "qwen3_moe": "qwen3", "qwen3moe": "qwen3",
        "llama": "llama", "llama3": "llama",
        "mistral": "mistral", "mixtral": "mixtral",
        "gemma4": "gemma4", "gemma4_text": "gemma4", "gemma4_moe": "gemma4",
        "gemma4_unified": "gemma4", "gemma4_unified_text": "gemma4",
        "qwen3vl": "qwen3_vl", "qwen3_vl": "qwen3_vl",
        "qwen3vl_moe": "qwen3_vl", "qwen3_vl_moe": "qwen3_vl",
    ]

    private static let architectureClasses: [String: String] = [
        "qwen2": "Qwen2ForCausalLM", "qwen2_moe": "Qwen2MoeForCausalLM",
        "qwen3": "Qwen3ForCausalLM", "qwen3_moe": "Qwen3MoeForCausalLM",
        "llama": "LlamaForCausalLM", "mistral": "MistralForCausalLM",
        "mixtral": "MixtralForCausalLM", "gemma4": "Gemma4ForCausalLM",
    ]

    static func mergeMetadata(from files: [GGUFFile]) -> [String: GGUFValue] {
        var merged: [String: GGUFValue] = [:]
        for file in files {
            for (key, value) in file.metadata where merged[key] == nil { merged[key] = value }
        }
        return merged
    }

    static func fallbackPlan(for tensor: GGUFTensor, prefix: String) -> GGUFTensorPlan {
        let headPrefix = prefix.hasSuffix("model.") ? String(prefix.dropLast("model.".count)) : prefix
        if tensor.name == "output_norm.bias" {
            return GGUFTensorPlan(source: tensor.name, target: prefix + "norm.bias", transform: .none, bits: nil)
        }
        if tensor.name == "output.bias" {
            return GGUFTensorPlan(source: tensor.name, target: headPrefix + "lm_head.bias", transform: .none, bits: nil)
        }
        let parts = tensor.name.split(separator: ".", maxSplits: 2)
        if parts.count == 3, parts[0] == "blk", let block = Int(parts[1]), block >= 0,
           let suffix = extraBlockNames[String(parts[2])] {
            return GGUFTensorPlan(source: tensor.name, target: "\(prefix)layers.\(block).\(suffix)", transform: .none, bits: nil)
        }
        return GGUFTensorPlan(source: tensor.name, target: tensor.name, transform: .none, bits: nil)
    }

    static func synthesize(metadata: [String: GGUFValue], files: [GGUFFile], dtype: DType) -> [String: Any] {
        let rawArch: String = if case .string(let s)? = metadata["general.architecture"] { s } else { "" }
        let archKey = rawArch.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let expertCount = intValue(metadata["\(archKey).expert_count"])
        let modelType = resolvedModelType(archKey: archKey, expertCount: expertCount)
        var config: [String: Any] = [
            "model_type": modelType,
            "torch_dtype": dtype == .float16 ? "float16" : "bfloat16",
        ]
        if let archClass = architectureClasses[modelType] { config["architectures"] = [archClass] }
        populateGeometry(&config, archKey: archKey, metadata: metadata, files: files)
        populateOptionalFields(&config, archKey: archKey, metadata: metadata, expertCount: expertCount)
        return config
    }

    private static func resolvedModelType(archKey: String, expertCount: Int?) -> String {
        let baseType = modelTypeAliases[archKey] ?? (archKey.isEmpty ? "llama" : archKey)
        if (baseType == "qwen2" || baseType == "qwen3"), (expertCount ?? 0) > 0 {
            return "\(baseType)_moe"
        }
        return baseType
    }

    private static func populateOptionalFields(
        _ config: inout [String: Any],
        archKey: String,
        metadata: [String: GGUFValue],
        expertCount: Int?
    ) {
        if let bos = intValue(metadata["tokenizer.ggml.bos_token_id"]) { config["bos_token_id"] = bos }
        if let eos = intValue(metadata["tokenizer.ggml.eos_token_id"]) { config["eos_token_id"] = eos }
        if let expertCount, expertCount > 0 { config["num_experts"] = expertCount }
        if let used = intValue(metadata["\(archKey).expert_used_count"]), used > 0 { config["num_experts_per_tok"] = used }
    }

    private static func populateGeometry(
        _ config: inout [String: Any],
        archKey: String,
        metadata: [String: GGUFValue],
        files: [GGUFFile]
    ) {
        let stats = collectTensorStats(from: files)
        let hidden = intValue(metadata["\(archKey).embedding_length"]) ?? stats.hiddenSize
        let layers = intValue(metadata["\(archKey).block_count"]) ?? stats.inferredLayers
        let intermediate = intValue(metadata["\(archKey).feed_forward_length"]) ?? stats.intermediateSize
        let heads = intValue(metadata["\(archKey).attention.head_count"])
        let kvHeads = intValue(metadata["\(archKey).attention.head_count_kv"]) ?? heads
        let vocab = intValue(metadata["\(archKey).vocab_size"]) ?? tokenArrayCount(metadata) ?? stats.vocabSize
        if let hidden { config["hidden_size"] = hidden }
        if let layers { config["num_hidden_layers"] = layers }
        if let intermediate { config["intermediate_size"] = intermediate }
        if let heads { config["num_attention_heads"] = heads }
        if let kvHeads { config["num_key_value_heads"] = kvHeads }
        if let headDim = inferredHeadDim(archKey: archKey, metadata: metadata, hidden: hidden, heads: heads) {
            config["head_dim"] = headDim
        }
        if let vocab { config["vocab_size"] = vocab }
        config["max_position_embeddings"] = intValue(metadata["\(archKey).context_length"]) ?? 4096
        config["rms_norm_eps"] = doubleValue(metadata["\(archKey).attention.layer_norm_rms_epsilon"]) ?? 1e-6
        if let theta = doubleValue(metadata["\(archKey).rope.freq_base"]) { config["rope_theta"] = theta }
        config["tie_word_embeddings"] = !stats.hasOutputHead
    }

    private static func inferredHeadDim(
        archKey: String,
        metadata: [String: GGUFValue],
        hidden: Int?,
        heads: Int?
    ) -> Int? {
        if let explicit = intValue(metadata["\(archKey).attention.key_length"]) { return explicit }
        if let hidden, let heads, heads > 0, hidden.isMultiple(of: heads) { return hidden / heads }
        return nil
    }

    private struct TensorStats {
        var hiddenSize: Int?
        var vocabSize: Int?
        var intermediateSize: Int?
        var inferredLayers: Int?
        var hasOutputHead = false
    }

    private static func collectTensorStats(from files: [GGUFFile]) -> TensorStats {
        var stats = TensorStats()
        var maxBlock = -1
        for file in files {
            for tensor in file.tensors {
                if tensor.name == "token_embd.weight", tensor.dims.count >= 2 {
                    stats.hiddenSize = stats.hiddenSize ?? tensor.dims[0]
                    stats.vocabSize = stats.vocabSize ?? tensor.dims[1]
                } else if tensor.name == "output_norm.weight", let dim = tensor.dims.first {
                    stats.hiddenSize = stats.hiddenSize ?? dim
                } else if tensor.name == "output.weight" || tensor.name == "lm_head.weight" {
                    stats.hasOutputHead = true
                }
                let parts = tensor.name.split(separator: ".", maxSplits: 2)
                if parts.count == 3, parts[0] == "blk", let idx = Int(parts[1]), idx >= 0 {
                    if idx > maxBlock { maxBlock = idx }
                    if (parts[2] == "ffn_gate.weight" || parts[2] == "ffn_up.weight"), tensor.dims.count >= 2 {
                        stats.intermediateSize = stats.intermediateSize ?? tensor.dims[1]
                    }
                }
            }
        }
        if maxBlock >= 0 { stats.inferredLayers = maxBlock + 1 }
        return stats
    }

    private static func tokenArrayCount(_ metadata: [String: GGUFValue]) -> Int? {
        if case .array(let items)? = metadata["tokenizer.ggml.tokens"], !items.isEmpty { return items.count }
        return nil
    }

    private static func intValue(_ value: GGUFValue?) -> Int? {
        switch value {
        case .uint(let v): Int(exactly: v)
        case .int(let v): Int(exactly: v)
        default: nil
        }
    }

    private static func doubleValue(_ value: GGUFValue?) -> Double? {
        switch value {
        case .float(let v): v.isFinite ? v : nil
        case .uint(let v): Double(v)
        case .int(let v): Double(v)
        default: nil
        }
    }
}

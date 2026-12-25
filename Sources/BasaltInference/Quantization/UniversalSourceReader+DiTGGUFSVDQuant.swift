import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension UniversalSourceReader {
    package static func detectComfyUIDiTGGUF(at url: URL) throws(BasaltError) -> DetectedSourceCheckpoint? {
        guard url.pathExtension.lowercased() == "gguf" else { return nil }
        let (header, fileSize) = try GGUFHeaderInfo.read(from: url)
        guard let summary = ComfyUIDiTGGUF.summarize(header: header) else { return nil }
        return DetectedSourceCheckpoint(
            format: "comfyui-gguf:\(summary.family.rawValue)",
            effectiveBPW: summary.effectiveBitsPerWeight,
            totalBytes: fileSize,
            requiresCanonicalDecode: true
        )
    }

    package static func inspectComfyUIDiTGGUF(at url: URL) throws(BasaltError) -> ComfyUIDiTGGUFSummary {
        let (header, fileSize) = try GGUFHeaderInfo.read(from: url)
        return try ComfyUIDiTGGUF.validate(header: header, fileSize: fileSize, path: url.path)
    }

    package static func exportComfyUIDiTGGUFDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let (header, fileSize) = try GGUFHeaderInfo.read(from: source)
        let ditSummary = try ComfyUIDiTGGUF.validate(header: header, fileSize: fileSize, path: source.path)
        let gguf = try GGUFFile(url: source)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        try DiTGGUFSVDQuantExportHelper.writeDiTConfig(summary: ditSummary, to: output, dtype: dtype)
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx", "dit_family": ditSummary.family.rawValue])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(clamping: fileSize)
        for tensor in gguf.tensors {
            let shape = tensor.dims.count == 1 ? [tensor.count] : Array(tensor.dims.reversed())
            let arr = MLXArray(gguf.floats(tensor), shape).asType(dtype)
            summary.tensors += 1
            summary.outputTensors += 1
            summary.bytesAfter += arr.nbytes
            try writer.add([tensor.name: arr])
        }
        for tensor in gguf.gyroTrellisTensors {
            let shape = tensor.dims.count == 1 ? [tensor.count] : Array(tensor.dims.reversed())
            let arr = MLXArray(gguf.gyroFloats(tensor), shape).asType(dtype)
            summary.tensors += 1
            summary.outputTensors += 1
            summary.bytesAfter += arr.nbytes
            try writer.add([tensor.name: arr])
        }
        for tensor in gguf.ikLlamaTensors {
            let shape = tensor.dims.count == 1 ? [tensor.count] : Array(tensor.dims.reversed())
            let arr = MLXArray(try gguf.ikLlamaFloats(tensor), shape).asType(dtype)
            summary.tensors += 1
            summary.outputTensors += 1
            summary.bytesAfter += arr.nbytes
            try writer.add([tensor.name: arr])
        }
        summary.shards = try writer.finish()
        onStep?("canonical comfyui-gguf:\(ditSummary.family.rawValue) decode wrote \(summary.outputTensors) tensor(s) in \(summary.shards) shard(s)")
        return summary
    }

    package static func detectSVDQuantCheckpoint(
        _ rootJSON: [String: Any],
        bytes: Int64
    ) -> DetectedSourceCheckpoint? {
        guard let config = try? SVDQuantCore.parseConfig(jsonObject: rootJSON) else { return nil }
        return DetectedSourceCheckpoint(
            format: config.detectedFormatLabel,
            effectiveBPW: config.effectiveBPW,
            totalBytes: bytes,
            requiresCanonicalDecode: true
        )
    }

    package static func exportSVDQuantCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType = .bfloat16,
        onStep: (@Sendable (String) -> Void)? = nil
    ) throws -> WeightConverter.Summary {
        let cfgURL = source.appending(component: "config.json")
        guard let cfgData = try? Data(contentsOf: cfgURL),
              let config = try SVDQuantCore.parseConfig(data: cfgData, path: cfgURL.path) else {
            throw BasaltError.modelConfigurationInvalid(path: cfgURL.path, reason: "missing or invalid SVDQuant/Nunchaku quantization_config")
        }
        try prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shardNames = shardNames(in: source)
        let shardURLs = shardNames.map { source.appending(component: $0) }
        let qweightStems = DiTGGUFSVDQuantExportHelper.collectQWeightStems(in: shardURLs)
        var initialSummary = WeightConverter.Summary()
        initialSummary.bytesBefore = Int(directoryWeightBytes(source))
        var ctx = DiTGGUFSVDQuantExportHelper.ExportContext(
            companions: ShardCompanions(shards: shardURLs),
            writer: ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx", "quant_method": config.method]),
            summary: initialSummary,
            config: config,
            qweightStems: qweightStems,
            dtype: dtype
        )
        for shard in shardURLs {
            let arrays = try loadArrays(url: shard)
            try DiTGGUFSVDQuantExportHelper.exportSVDQuantShard(arrays: arrays, shard: shard, ctx: &ctx)
        }
        ctx.summary.shards = try ctx.writer.finish()
        onStep?("canonical \(config.detectedFormatLabel) decode wrote \(ctx.summary.outputTensors) tensor(s) in \(ctx.summary.shards) shard(s)")
        return ctx.summary
    }
}

private enum DiTGGUFSVDQuantExportHelper {
    struct ExportContext {
        var companions: ShardCompanions
        var writer: ShardWriter
        var summary: WeightConverter.Summary
        let config: SVDQuantConfig
        let qweightStems: Set<String>
        let dtype: DType
    }

    static let companionSuffixes = [
        ".wscales", ".scales", ".proj_down", ".proj_up", ".lora_down", ".lora_up", ".lora_scale",
    ]

    static func writeDiTConfig(summary: ComfyUIDiTGGUFSummary, to output: URL, dtype: DType) throws {
        let json: [String: Any] = [
            "model_type": "comfyui_dit_\(summary.family.rawValue)",
            "dit_family": summary.family.rawValue,
            "architectures": [summary.family.architectureName],
            "torch_dtype": dtype == .float16 ? "float16" : "bfloat16",
            "source_format": "comfyui-gguf",
        ]
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: output.appending(component: "config.json"))
    }

    static func collectQWeightStems(in shards: [URL]) -> Set<String> {
        var stems: Set<String> = []
        for shard in shards {
            let resolved = shard.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) else { continue }
            for key in header.tensors.keys where key.hasSuffix(".qweight") {
                stems.insert(String(key.dropLast(".qweight".count)))
            }
        }
        return stems
    }

    static func isOwnedCompanion(_ key: String, qweightStems: Set<String>) -> Bool {
        for suffix in companionSuffixes where key.hasSuffix(suffix) {
            let stem = String(key.dropLast(suffix.count))
            if qweightStems.contains(stem) { return true }
        }
        return false
    }

    static func exportSVDQuantShard(
        arrays: [String: MLXArray],
        shard: URL,
        ctx: inout ExportContext
    ) throws {
        for key in arrays.keys.sorted() where !isOwnedCompanion(key, qweightStems: ctx.qweightStems) {
            guard let tensor = arrays[key] else { continue }
            let outKey: String
            let outTensor: MLXArray
            if key.hasSuffix(".qweight") {
                let stem = String(key.dropLast(".qweight".count))
                let decoded = try decodeLayer(stem: stem, qweight: tensor, arrays: arrays, shard: shard, ctx: &ctx)
                outKey = stem + ".weight"
                outTensor = decoded
            } else {
                outKey = key
                outTensor = tensor.dtype.isFloatingPoint ? tensor.asType(ctx.dtype) : tensor
                ctx.summary.tensors += 1
            }
            ctx.summary.outputTensors += 1
            ctx.summary.bytesAfter += outTensor.nbytes
            try ctx.writer.add([outKey: outTensor])
        }
    }

    private static func decodeLayer(
        stem: String,
        qweight: MLXArray,
        arrays: [String: MLXArray],
        shard: URL,
        ctx: inout ExportContext
    ) throws -> MLXArray {
        let (packed, outFeatures, inFeatures) = try extractPackedBytes(qweight, path: "\(shard.path):\(stem)")
        let scalesArr = try (ctx.companions.tensor(stem + ".wscales", in: arrays, shard: shard)
            ?? ctx.companions.tensor(stem + ".scales", in: arrays, shard: shard))
        guard let scalesArr else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "missing .wscales/.scales for \(stem).qweight")
        }
        let scales = scalesArr.asType(.float32).asArray(Float.self)
        let lora = try resolveLoRA(stem: stem, arrays: arrays, shard: shard, ctx: &ctx)
        let dense = try SVDQuantCore.dequantizeAndFold(
            qweight: packed,
            scales: scales,
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            config: ctx.config,
            lora: lora
        )
        ctx.summary.tensors += 2 + (lora == nil ? 0 : 2)
        return MLXArray(dense, [outFeatures, inFeatures]).asType(ctx.dtype)
    }

    private static func extractPackedBytes(
        _ qweight: MLXArray,
        path: String
    ) throws -> (bytes: [UInt8], outFeatures: Int, inFeatures: Int) {
        guard qweight.ndim == 2 else {
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "SVDQuant qweight must be 2D, got \(qweight.shape)")
        }
        let outFeatures = qweight.dim(0)
        switch qweight.dtype {
        case .uint8:
            let (inFeatures, overflow) = qweight.dim(1).multipliedReportingOverflow(by: 2)
            guard !overflow else { throw BasaltError.modelConfigurationInvalid(path: path, reason: "qweight width overflows") }
            return (qweight.asArray(UInt8.self), outFeatures, inFeatures)
        case .int8:
            let (inFeatures, overflow) = qweight.dim(1).multipliedReportingOverflow(by: 2)
            guard !overflow else { throw BasaltError.modelConfigurationInvalid(path: path, reason: "qweight width overflows") }
            return (qweight.view(dtype: .uint8).asArray(UInt8.self), outFeatures, inFeatures)
        case .uint32, .int32:
            let (inFeatures, overflow) = qweight.dim(1).multipliedReportingOverflow(by: 8)
            guard !overflow else { throw BasaltError.modelConfigurationInvalid(path: path, reason: "qweight width overflows") }
            let words = qweight.dtype == .int32 ? qweight.view(dtype: .uint32).asArray(UInt32.self) : qweight.asArray(UInt32.self)
            var bytes: [UInt8] = []
            bytes.reserveCapacity(words.count * 4)
            for word in words {
                let le = word.littleEndian
                bytes.append(UInt8(truncatingIfNeeded: le))
                bytes.append(UInt8(truncatingIfNeeded: le >> 8))
                bytes.append(UInt8(truncatingIfNeeded: le >> 16))
                bytes.append(UInt8(truncatingIfNeeded: le >> 24))
            }
            return (bytes, outFeatures, inFeatures)
        default:
            throw BasaltError.modelConfigurationInvalid(path: path, reason: "unsupported SVDQuant qweight dtype \(qweight.dtype)")
        }
    }

    private static func resolveLoRA(
        stem: String,
        arrays: [String: MLXArray],
        shard: URL,
        ctx: inout ExportContext
    ) throws -> SVDQuantLoRABranch? {
        let downArr = try (ctx.companions.tensor(stem + ".proj_down", in: arrays, shard: shard)
            ?? ctx.companions.tensor(stem + ".lora_down", in: arrays, shard: shard))
        let upArr = try (ctx.companions.tensor(stem + ".proj_up", in: arrays, shard: shard)
            ?? ctx.companions.tensor(stem + ".lora_up", in: arrays, shard: shard))
        if downArr == nil && upArr == nil { return nil }
        guard let downArr, let upArr else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "SVDQuant \(stem) specifies only one LoRA factor")
        }
        guard downArr.ndim == 2, upArr.ndim == 2 else {
            throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "SVDQuant \(stem) LoRA tensors must be 2D")
        }
        let scale: Float
        if let scaleArr = try ctx.companions.tensor(stem + ".lora_scale", in: arrays, shard: shard) {
            guard scaleArr.size == 1 else {
                throw BasaltError.modelConfigurationInvalid(path: shard.path, reason: "SVDQuant \(stem).lora_scale must be scalar")
            }
            scale = scaleArr.asType(.float32).asArray(Float.self)[0]
            ctx.summary.tensors += 1
        } else {
            scale = 1.0
        }
        return SVDQuantLoRABranch(
            down: downArr.asType(.float32).asArray(Float.self),
            up: upArr.asType(.float32).asArray(Float.self),
            rank: downArr.dim(0),
            scale: scale
        )
    }
}

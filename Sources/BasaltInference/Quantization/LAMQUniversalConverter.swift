import BasaltCore
import Foundation
import MLX

package struct LAMQLayerEntry: Codable, Sendable, Equatable {
    package var shape: [Int]
    package var method: String
    package var bits: Int
    package var groupSize: Int
    package var rhtBlock: Int
    package var seed: UInt64
    package var hasBias: Bool
    package var tier: String
    package var importanceScore: Double

    enum CodingKeys: String, CodingKey {
        case shape, method, bits, seed, tier
        case groupSize = "group_size"
        case rhtBlock = "rht_block"
        case hasBias = "has_bias"
        case importanceScore = "importance_score"
    }
}

package struct LAMQEmbeddingBucketEntry: Codable, Sendable, Equatable {
    package var shape: [Int]
    package var bucketBoundaries: [Int]
    package var bucketBits: [Int]
    package var groupSize: Int

    enum CodingKeys: String, CodingKey {
        case shape
        case bucketBoundaries = "bucket_boundaries"
        case bucketBits = "bucket_bits"
        case groupSize = "group_size"
    }
}

package struct LAMQSplitManifest: Codable, Sendable, Equatable {
    package var version: Int
    package var hotFraction: Double
    package var hotTensors: [String]
    package var coldTensors: [String]
    package var hotBytes: Int64
    package var coldBytes: Int64

    enum CodingKeys: String, CodingKey {
        case version
        case hotFraction = "hot_fraction"
        case hotTensors = "hot_tensors"
        case coldTensors = "cold_tensors"
        case hotBytes = "hot_bytes"
        case coldBytes = "cold_bytes"
    }
}

package struct LAMQPackedManifest: Codable, Sendable, Equatable {
    package var format: String
    package var target: String
    package var method: String
    package var bits: Int
    package var quantPlan: String
    package var embedBuckets: Bool
    package var flashSplitHotFraction: Double?
    package var groupSize: Int
    package var layers: [String: LAMQLayerEntry]
    package var embeddingBuckets: [String: LAMQEmbeddingBucketEntry]?
    package var splitFile: String?

    enum CodingKeys: String, CodingKey {
        case format, target, method, bits, layers
        case quantPlan = "quant_plan"
        case embedBuckets = "embed_buckets"
        case flashSplitHotFraction = "flash_split_hot_fraction"
        case groupSize = "group_size"
        case embeddingBuckets = "embedding_buckets"
        case splitFile = "split_file"
    }
}

package enum LAMQUniversalConverter {
    package static let manifestFileName = "lamq.json"
    package static let splitFileName = "split.json"
    package static let formatIdentifier = "lamq-packed-1"
    package static let configKey = "lamq_quantization"

    static func isManifestFile(_ lowercasedName: String) -> Bool {
        lowercasedName == manifestFileName || lowercasedName == splitFileName
    }

    package static func detect(at directory: URL, bytes: Int64) throws(BasaltError) -> DetectedSourceCheckpoint? {
        let url = directory.appending(component: manifestFileName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            return nil
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: "Invalid \(manifestFileName): \(error.localizedDescription)")
        }
        if isUpstreamLAMQFormat(data: data) {
            let upstream = try LAMQFormatDetector.parseLAMQManifest(data: data, path: url.path)
            return DetectedSourceCheckpoint(
                format: "lamq:upstream",
                effectiveBPW: averageUpstreamBPW(for: upstream),
                totalBytes: bytes,
                requiresCanonicalDecode: true
            )
        }
        let manifest: LAMQPackedManifest
        do {
            manifest = try JSONDecoder().decode(LAMQPackedManifest.self, from: data)
            _ = try QuantizationTarget.parse(manifest.target)
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .modelConfigurationInvalid(path: url.path, reason: "Invalid \(manifestFileName): \(error.localizedDescription)")
        }
        let avgBPW = averageBPW(for: manifest)
        return DetectedSourceCheckpoint(
            format: manifest.target,
            effectiveBPW: avgBPW,
            totalBytes: bytes,
            requiresCanonicalDecode: true
        )
    }

    private static func isUpstreamLAMQFormat(data: Data) -> Bool {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let format = obj["format"] as? String else {
            return false
        }
        return format == BasaltCore::LAMQManifest.formatIdentifier
    }

    private static func averageUpstreamBPW(for manifest: BasaltCore::LAMQManifest) -> Double {
        var weightedBits = 0.0
        var totalParams = 0.0
        for spec in manifest.matrices.values {
            let count = Double(max(1, spec.rows * spec.columns))
            weightedBits += count * Double(spec.bits)
            totalParams += count
        }
        return totalParams > 0 ? (weightedBits / totalParams) : 4.0
    }

    private static func averageBPW(for manifest: LAMQPackedManifest) -> Double {
        let entries = Array(manifest.layers.values)
        let fallback: Double = switch manifest.method {
        case "rtr0p5": 0.55
        case "nested4": 4.08
        default: Double(manifest.bits) + 0.15
        }
        guard !entries.isEmpty else {
            return fallback
        }
        var weightedBits = 0.0
        var totalParams = 0.0
        for entry in entries {
            let count = Double(max(1, entry.shape.reduce(1, *)))
            let bpw: Double = if entry.method == "rtr0p5" {
                0.5 + 16.0 / Double(max(64, entry.shape.last ?? 64))
            } else if entry.method == "nested4" {
                4.0 + 16.0 / Double(max(8, entry.shape.last ?? 64))
            } else {
                Double(entry.bits) + 16.0 / Double(max(8, entry.groupSize))
            }
            weightedBits += count * bpw
            totalParams += count
        }
        return totalParams > 0 ? (weightedBits / totalParams) : fallback
    }
}

extension LAMQUniversalConverter {
    package static func convertDirectory(
        request: ModelConversionRequest,
        sourceURL: URL,
        outputURL: URL,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) async throws -> (shards: Int, bytesAfter: Int64) {
        try request.validateLAMQ()
        try QTIPNativeLoader.validateOutput(source: sourceURL, output: outputURL)
        let spec = try targetSpec(for: request.target)
        let options = request.resolvedLAMQOptions
        let shards = UniversalSourceReader.shardNames(in: sourceURL)
        guard !shards.isEmpty else {
            throw BasaltError.modelNotFound(identifier: sourceURL.path)
        }
        try prepareOutputDirectory(sourceURL: sourceURL, outputURL: outputURL, spec: spec, options: options)
        let plan = try LAMQPlanner.buildPlan(
            sourceURL: sourceURL, shards: shards, spec: spec, options: options)
        let written = try streamEncodeShards(
            sourceURL: sourceURL, outputURL: outputURL, shards: shards, plan: plan, onProgress: onProgress)
        try writeManifests(outputURL: outputURL, spec: spec, options: options, plan: plan, sizes: written.layerBytes)
        return (written.shards, written.totalBytes)
    }

    package struct TargetSpec: Sendable {
        package let targetString: String
        package let method: String
        package let bits: Int
        package let allowedBits: [Int]
    }

    private static func targetSpec(for target: QuantizationTarget) throws(BasaltError) -> TargetSpec {
        switch target {
        case .lamqTrellis(let b, let variant):
            guard variant.allowedBits.contains(b) else {
                throw .invalidRequestStructure(details: "convert: unsupported bits \(b) for \(variant.rawValue)")
            }
            return TargetSpec(
                targetString: target.specString,
                method: variant.rawValue,
                bits: b,
                allowedBits: variant.allowedBits
            )
        case .lamqRowTrellis05:
            return TargetSpec(
                targetString: target.specString,
                method: "rtr0p5",
                bits: 0,
                allowedBits: [0]
            )
        case .lamqLloydMax(let b):
            guard [4, 5, 6, 8].contains(b) else {
                throw .invalidRequestStructure(details: "convert: unsupported bits \(b) for lm")
            }
            return TargetSpec(
                targetString: target.specString,
                method: "lm",
                bits: b,
                allowedBits: [4, 5, 6, 8]
            )
        case .lamqNested4:
            return TargetSpec(
                targetString: target.specString,
                method: "nested4",
                bits: 4,
                allowedBits: [4]
            )
        default:
            throw .invalidRequestStructure(details: "convert: expected lamq:* target, got \(target.specString)")
        }
    }

    private static func prepareOutputDirectory(
        sourceURL: URL,
        outputURL: URL,
        spec: TargetSpec,
        options: LAMQConversionOptions
    ) throws {
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: sourceURL, to: outputURL, dtype: .bfloat16)
        let cfgURL = outputURL.appending(component: "config.json")
        let data = try Data(contentsOf: cfgURL)
        var json = (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        var meta: [String: Any] = [
            "format": formatIdentifier,
            "target": spec.targetString,
            "method": spec.method,
            "bits": spec.bits,
            "quant_plan": options.quantPlan.rawValue,
            "embed_buckets": options.embedBuckets,
            "manifest": manifestFileName,
        ]
        if let hot = options.flashSplitHotFraction {
            meta["flash_split_hot_fraction"] = hot
            meta["split_file"] = splitFileName
        }
        json[configKey] = meta
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: cfgURL)
    }

    private static func streamEncodeShards(
        sourceURL: URL,
        outputURL: URL,
        shards: [String],
        plan: LAMQPlanner.Plan,
        onProgress: @escaping @Sendable (ModelConversionProgress) -> Void
    ) throws -> (shards: Int, totalBytes: Int64, layerBytes: [String: Int64]) {
        var writer = ShardWriter(directory: outputURL, maxBytes: 5 << 30, metadata: ["format": "mlx", "lamq": formatIdentifier])
        var totalBytes: Int64 = 0
        var layerBytes: [String: Int64] = [:]
        for (idx, shardName) in shards.enumerated() {
            try Task.checkCancellation()
            onProgress(.init(
                phase: "quantizing",
                completed: idx + 1,
                total: max(1, shards.count),
                message: "LAMQ encoding shard \(idx + 1)/\(shards.count)"))
            let arrays = try loadArrays(url: sourceURL.appending(component: shardName))
            for key in arrays.keys.sorted() {
                guard let tensor = arrays[key] else { continue }
                let out = try encodeTensor(key: key, tensor: tensor, plan: plan)
                let bytes = Int64(out.values.reduce(0) { $0 + $1.nbytes })
                totalBytes += bytes
                let base = key.hasSuffix(".weight") ? String(key.dropLast(".weight".count)) : key
                layerBytes[base, default: 0] += bytes
                try writer.add(out)
            }
        }
        let shardCount = try writer.finish()
        let actualBytes = UniversalSourceReader.directoryWeightBytes(outputURL)
        return (shardCount, actualBytes > 0 ? actualBytes : totalBytes, layerBytes)
    }

    private static func encodeTensor(key: String, tensor: MLXArray, plan: LAMQPlanner.Plan) throws(BasaltError) -> [String: MLXArray] {
        guard key.hasSuffix(".weight") else {
            return [key: tensor]
        }
        let base = String(key.dropLast(".weight".count))
        if let entry = plan.layers[base] {
            return try LAMQCodebooks.encodeLinear(base: base, weight: tensor, entry: entry)
        }
        if let bucketEntry = plan.embeddingBuckets[base] {
            return LAMQCodebooks.encodeEmbeddingBuckets(base: base, weight: tensor, entry: bucketEntry)
        }
        let out = tensor.dtype.isFloatingPoint ? tensor.asType(.bfloat16) : tensor
        eval(out)
        return [key: out]
    }
}

extension LAMQUniversalConverter {
    private static func writeManifests(
        outputURL: URL,
        spec: TargetSpec,
        options: LAMQConversionOptions,
        plan: LAMQPlanner.Plan,
        sizes: [String: Int64]
    ) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        var splitName: String?
        if let hot = options.flashSplitHotFraction {
            splitName = splitFileName
            let split = LAMQPlanner.buildSplitManifest(
                hotFraction: hot,
                plan: plan,
                layerBytes: sizes
            )
            try encoder.encode(split).write(to: outputURL.appending(component: splitFileName))
        }
        let manifest = LAMQPackedManifest(
            format: formatIdentifier,
            target: spec.targetString,
            method: spec.method,
            bits: spec.bits,
            quantPlan: options.quantPlan.rawValue,
            embedBuckets: options.embedBuckets,
            flashSplitHotFraction: options.flashSplitHotFraction,
            groupSize: 64,
            layers: plan.layers,
            embeddingBuckets: plan.embeddingBuckets.isEmpty ? nil : plan.embeddingBuckets,
            splitFile: splitName
        )
        try encoder.encode(manifest).write(to: outputURL.appending(component: manifestFileName))
    }
}

extension LAMQUniversalConverter {
    package static func exportCanonicalDense(
        from source: URL,
        to output: URL,
        dtype: DType,
        onStep: (@Sendable (String) -> Void)?
    ) throws -> WeightConverter.Summary {
        let manifestURL = source.appending(component: manifestFileName)
        let manifestData = try Data(contentsOf: manifestURL)
        if isUpstreamLAMQFormat(data: manifestData) {
            return try exportUpstreamDense(from: source, to: output, dtype: dtype, onStep: onStep)
        }
        let manifest = try JSONDecoder().decode(LAMQPackedManifest.self, from: manifestData)
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let shards = UniversalSourceReader.shardNames(in: source)
        var companions = ShardCompanions(shards: shards.map { source.appending(component: $0) })
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        for name in shards {
            let shardURL = source.appending(component: name)
            let arrays = try loadArrays(url: shardURL)
            let ctx = ShardDecodeContext(arrays: arrays, shard: shardURL, manifest: manifest, dtype: dtype)
            for key in arrays.keys.sorted() where !isLAMQCompanionKey(key) {
                guard let tensor = arrays[key] else { continue }
                let out = try decodeWeightOrCopy(key: key, tensor: tensor, context: ctx, companions: &companions, summary: &summary)
                try writer.add(out)
            }
        }
        summary.shards = try writer.finish()
        onStep?("canonical LAMQ decode wrote \(summary.outputTensors) tensor(s) in \(summary.shards) shard(s)")
        return summary
    }

    private static func exportUpstreamDense(
        from source: URL,
        to output: URL,
        dtype: DType,
        onStep: (@Sendable (String) -> Void)?
    ) throws -> WeightConverter.Summary {
        try UniversalSourceReader.prepareCleanDenseConfigAndSidecars(from: source, to: output, dtype: dtype)
        let (_, weights) = try LAMQPackReader.loadLAMQModelWeights(directory: source, dtype: dtype)
        var writer = ShardWriter(directory: output, maxBytes: 5 << 30, metadata: ["format": "mlx"])
        var summary = WeightConverter.Summary()
        summary.bytesBefore = Int(UniversalSourceReader.directoryWeightBytes(source))
        for key in weights.keys.sorted() {
            guard let tensor = weights[key] else { continue }
            eval(tensor)
            summary.tensors += 1
            summary.outputTensors += 1
            summary.bytesAfter += tensor.nbytes
            try writer.add([key: tensor])
        }
        summary.shards = try writer.finish()
        onStep?("canonical upstream LAMQ decode wrote \(summary.outputTensors) tensor(s) in \(summary.shards) shard(s)")
        return summary
    }

    private struct ShardDecodeContext {
        let arrays: [String: MLXArray]
        let shard: URL
        let manifest: LAMQPackedManifest
        let dtype: DType
    }

    private static func isLAMQCompanionKey(_ key: String) -> Bool {
        if key.hasSuffix(".lamq_scales") { return true }
        return key.contains(".lamq_bucket_") && !key.hasSuffix(".lamq_bucket_0_codes")
    }

    private static func decodeWeightOrCopy(
        key: String,
        tensor: MLXArray,
        context: ShardDecodeContext,
        companions: inout ShardCompanions,
        summary: inout WeightConverter.Summary
    ) throws -> [String: MLXArray] {
        if key.hasSuffix(".lamq_codes") {
            let base = String(key.dropLast(".lamq_codes".count))
            guard let entry = context.manifest.layers[base],
                  let scales = try companions.tensor(base + ".lamq_scales", in: context.arrays, shard: context.shard),
                  isValidLayerEntry(entry) else {
                throw BasaltError.weightsCorrupted(path: context.shard.path, reason: "Invalid or missing LAMQ metadata or scales for \(base)")
            }
            let w = try LAMQCodebooks.decodeLinear(codes: tensor, scales: scales, entry: entry, dtype: context.dtype)
            eval(w)
            summary.tensors += 2
            summary.outputTensors += 1
            summary.bytesAfter += w.nbytes
            return [base + ".weight": w]
        }
        if key.hasSuffix(".lamq_bucket_0_codes") {
            let base = String(key.dropLast(".lamq_bucket_0_codes".count))
            guard let bucketEntry = context.manifest.embeddingBuckets?[base] else {
                throw BasaltError.weightsCorrupted(path: context.shard.path, reason: "Missing LAMQ embedding bucket metadata for \(base)")
            }
            let w = try decodeEmbeddingBuckets(
                base: base, firstCodes: tensor, entry: bucketEntry,
                context: context, companions: &companions, summary: &summary)
            return [base + ".weight": w]
        }
        let casted = tensor.dtype.isFloatingPoint ? tensor.asType(context.dtype) : tensor
        eval(casted)
        summary.tensors += 1
        summary.outputTensors += 1
        summary.bytesAfter += casted.nbytes
        return [key: casted]
    }
}

extension LAMQUniversalConverter {
    private static func isValidLayerEntry(_ entry: LAMQLayerEntry) -> Bool {
        guard let inDim = entry.shape.last, inDim > 0, entry.groupSize > 0 else {
            return false
        }
        if entry.method == "rtr0p5" {
            return (2 ... 3).contains(entry.shape.count) && inDim >= 64 && inDim.isMultiple(of: 64) && entry.bits == 0
        }
        if entry.method == "nested4" {
            return (2 ... 3).contains(entry.shape.count) && inDim.isMultiple(of: 8) && [2, 3, 4].contains(entry.bits)
        }
        return inDim.isMultiple(of: 8)
            && inDim.isMultiple(of: entry.groupSize)
            && (2 ... 8).contains(entry.bits)
    }

    private static func decodeEmbeddingBuckets(
        base: String,
        firstCodes: MLXArray,
        entry: LAMQEmbeddingBucketEntry,
        context: ShardDecodeContext,
        companions: inout ShardCompanions,
        summary: inout WeightConverter.Summary
    ) throws -> MLXArray {
        guard entry.shape.count == 2,
              !entry.bucketBits.isEmpty,
              entry.bucketBoundaries.count == entry.bucketBits.count + 1,
              entry.groupSize > 0,
              entry.shape[1].isMultiple(of: 8),
              entry.shape[1].isMultiple(of: entry.groupSize) else {
            throw BasaltError.weightsCorrupted(path: context.shard.path, reason: "Invalid LAMQ embedding bucket metadata for \(base)")
        }
        var slices: [MLXArray] = []
        for idx in 0 ..< entry.bucketBits.count {
            let codesKey = "\(base).lamq_bucket_\(idx)_codes"
            let scalesKey = "\(base).lamq_bucket_\(idx)_scales"
            let codes = idx == 0 ? firstCodes : (try companions.tensor(codesKey, in: context.arrays, shard: context.shard))
            let scales = try companions.tensor(scalesKey, in: context.arrays, shard: context.shard)
            guard let codes, let scales else {
                throw BasaltError.weightsCorrupted(path: context.shard.path, reason: "Missing LAMQ bucket \(idx) tensor for \(base)")
            }
            let rows = entry.bucketBoundaries[idx + 1] - entry.bucketBoundaries[idx]
            let cols = entry.shape[1]
            let decoded = LAMQCodebooks.decodeLloydMax(
                codes: codes, scales: scales, shape: [rows, cols],
                bits: entry.bucketBits[idx], groupSize: entry.groupSize, dtype: context.dtype)
            slices.append(decoded)
            summary.tensors += 2
        }
        let full = slices.count == 1 ? slices[0] : concatenated(slices, axis: 0)
        eval(full)
        summary.outputTensors += 1
        summary.bytesAfter += full.nbytes
        return full
    }
}

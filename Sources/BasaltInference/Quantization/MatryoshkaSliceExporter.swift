import BasaltCore
import Darwin
import Foundation
import MLX

public struct MatryoshkaAffineLinearTensors {
    public let weight: MLXArray
    public let scales: MLXArray
    public let biases: MLXArray
    public let bias: MLXArray?
    public let bits: Int
    public let groupSize: Int

    public init(weight: MLXArray, scales: MLXArray, biases: MLXArray, bias: MLXArray? = nil, bits: Int, groupSize: Int) {
        self.weight = weight; self.scales = scales; self.biases = biases
        self.bias = bias; self.bits = bits; self.groupSize = groupSize
    }
}

public struct MatryoshkaSliceManifest: Codable, Equatable, Sendable {
    public static let currentSchemaVersion = 1
    public static let fileName = "matryoshka_slice_manifest.json"

    public let schemaVersion: Int
    public let sourceModelType: String
    public let layerIndexMap: [String: Int]
    public let plan: MatryoshkaSliceServePlan
    public let tensorCount: Int
    public let shardFiles: [String]
    public let totalWeightBytes: UInt64

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version", sourceModelType = "source_model_type"
        case layerIndexMap = "layer_index_map", plan, tensorCount = "tensor_count"
        case shardFiles = "shard_files", totalWeightBytes = "total_weight_bytes"
    }

    public init(
        sourceModelType: String, layerIndexMap: [String: Int], plan: MatryoshkaSliceServePlan,
        tensorCount: Int, shardFiles: [String], totalWeightBytes: UInt64
    ) {
        self.schemaVersion = Self.currentSchemaVersion
        self.sourceModelType = sourceModelType; self.layerIndexMap = layerIndexMap; self.plan = plan
        self.tensorCount = tensorCount; self.shardFiles = shardFiles; self.totalWeightBytes = totalWeightBytes
    }

    public var keptLayers: [Int] { plan.keptLayers }
}

public struct MatryoshkaSliceExportResult: Equatable, Sendable {
    public let outputDirectory: URL
    public let manifest: MatryoshkaSliceManifest
    public let childConfiguration: MatFormerConfiguration

    public init(outputDirectory: URL, manifest: MatryoshkaSliceManifest, childConfiguration: MatFormerConfiguration) {
        self.outputDirectory = outputDirectory; self.manifest = manifest; self.childConfiguration = childConfiguration
    }
}

public enum MatryoshkaSliceExporter {
    private static let supportedQuantBits: Set<Int> = [2, 3, 4, 5, 6, 8]
    private static let sidecarFileNames: [String] = [
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json", "chat_template.jinja",
    ]
    private static let maxConfigBytes = 16 * 1_048_576
    private static let maxSidecarBytes = 64 * 1_048_576

    public static func sliceDenseTensor(_ tensor: MLXArray, outWidth: Int, inWidth: Int) throws(BasaltError) -> MLXArray {
        guard tensor.ndim == 2, tensor.dtype != .uint32 else {
            throw .modelConfigurationInvalid(path: "dense_slice", reason: "Dense slice requires 2D non-packed tensor.")
        }
        guard outWidth >= 1, inWidth >= 1, outWidth <= tensor.dim(0), inWidth <= tensor.dim(1) else {
            throw .invalidRequestStructure(details: "Dense slice [\(outWidth), \(inWidth)] exceeds \(tensor.shape).")
        }
        return stopGradient(tensor[0 ..< outWidth, 0 ..< inWidth])
    }

    public static func sliceAffineQuantizedLinear(
        _ tensors: MatryoshkaAffineLinearTensors, outWidth: Int, inWidth: Int
    ) throws(BasaltError) -> MatryoshkaAffineLinearTensors {
        let (w, s, b) = (tensors.weight, tensors.scales, tensors.biases)
        guard w.dtype == .uint32, w.ndim == 2, s.ndim == 2, b.ndim == 2,
              s.shape == b.shape, w.dim(0) == s.dim(0), w.dim(1) > 0, s.dim(1) > 0,
              tensors.bias.map({ $0.ndim == 1 && $0.dim(0) == w.dim(0) }) ?? true
        else { throw .modelConfigurationInvalid(path: "affine_slice", reason: "Invalid affine quantized tensor shapes or dtypes.") }
        guard outWidth >= 1, outWidth <= w.dim(0), inWidth >= 1, tensors.groupSize > 0,
              supportedQuantBits.contains(tensors.bits), inWidth % tensors.groupSize == 0
        else { throw .invalidRequestStructure(details: "Unaligned affine slice [\(outWidth), \(inWidth)] for bits=\(tensors.bits), groupSize=\(tensors.groupSize).") }
        let (inBits, inOv) = inWidth.multipliedReportingOverflow(by: tensors.bits)
        let (fullWBits, wOv) = w.dim(1).multipliedReportingOverflow(by: 32)
        let (fullUnpacked, uOv) = s.dim(1).multipliedReportingOverflow(by: tensors.groupSize)
        let (fullSBits, sOv) = fullUnpacked.multipliedReportingOverflow(by: tensors.bits)
        guard !inOv, !wOv, !uOv, !sOv, inBits % 32 == 0, fullWBits == fullSBits else {
            throw .modelConfigurationInvalid(path: "affine_slice", reason: "Packed weight width mismatches scales layout.")
        }
        let (packedIn, groups) = (inBits / 32, inWidth / tensors.groupSize)
        guard packedIn >= 1, packedIn <= w.dim(1), groups >= 1, groups <= s.dim(1) else {
            throw .invalidRequestStructure(details: "Affine slice columns exceed source tensors.")
        }
        return MatryoshkaAffineLinearTensors(
            weight: stopGradient(w[0 ..< outWidth, 0 ..< packedIn]),
            scales: stopGradient(s[0 ..< outWidth, 0 ..< groups]),
            biases: stopGradient(b[0 ..< outWidth, 0 ..< groups]),
            bias: tensors.bias.map { stopGradient($0[0 ..< outWidth]) },
            bits: tensors.bits, groupSize: tensors.groupSize
        )
    }

    public static func sliceWeights(_ weights: [String: MLXArray], plan: MatryoshkaSliceServePlan) throws(BasaltError) -> [String: MLXArray] {
        let checked = try MatryoshkaSliceServePolicy.default.evaluate(request: plan.request, against: plan.geometry)
        guard checked.dimensions == plan.dimensions else {
            throw .invalidRequestStructure(details: "MatryoshkaSliceServePlan dimensions do not match request.")
        }
        let layerRemap = Dictionary(uniqueKeysWithValues: checked.keptLayers.enumerated().map { ($1, $0) })
        var sliced: [String: MLXArray] = [:]
        sliced.reserveCapacity(weights.count)
        var consumed: Set<String> = []
        for key in weights.keys.sorted() where !consumed.contains(key) {
            if let oldIndex = parseLayerIndex(from: key), layerRemap[oldIndex] == nil {
                consumed.insert(key); continue
            }
            let prefix = tensorPrefix(for: key)
            if let rule = linearSliceRule(forPrefix: prefix, plan: checked) {
                try sliceLinearGroup(prefix: prefix, rule: rule, layerRemap: layerRemap, weights: weights, into: &sliced, consumed: &consumed)
            } else {
                try sliceNonLinearTensor(key: key, plan: checked, layerRemap: layerRemap, weights: weights, into: &sliced, consumed: &consumed)
            }
        }
        guard !sliced.isEmpty else {
            throw .modelConfigurationInvalid(path: "matryoshka_slice", reason: "Slicing produced zero retained tensors.")
        }
        return sliced
    }

    public static func export(
        from sourceDir: URL, to destinationDir: URL, request: MatryoshkaSliceRequest, policy: MatryoshkaSliceServePolicy = .default
    ) throws(BasaltError) -> MatryoshkaSliceExportResult {
        let sourceRoot = try validateSourceDirectory(sourceDir)
        let resolvedDest = try validateDestinationDirectory(destinationDir, sourceRoot: sourceRoot)
        let configURL = sourceRoot.appending(component: "config.json")
        let (parentConfig, rawParentJSON) = try loadContainedConfig(at: configURL, under: sourceRoot)
        let quantMeta = try UniversalModelConverter.parseMatryoshkaQuantizationMetadata(from: rawParentJSON, configPath: configURL.path)
        let sourceWeights = try loadContainedWeights(from: sourceRoot)
        try MatFormerModel.validateNoAliasCollisions(in: sourceWeights.keys, tieWordEmbeddings: parentConfig.tieWordEmbeddings)
        let detectedQuant = try detectQuantizationGeometry(metadata: quantMeta, weights: sourceWeights, configPath: configURL.path)
        let plan = try policy.evaluate(request: request, against: MatryoshkaModelGeometry(configuration: parentConfig, quantization: detectedQuant))
        let slicedWeights = try sliceWeights(sourceWeights, plan: plan)
        let layerRemap = Dictionary(uniqueKeysWithValues: plan.keptLayers.enumerated().map { ($1, $0) })
        let childConfig = makeChildConfiguration(from: parentConfig, plan: plan)
        let childQuant = try rewriteAndValidateQuantMetadata(quantMeta, layerRemap: layerRemap, slicedWeights: slicedWeights, configPath: configURL.path)
        let childConfigData = try buildRewrittenConfigData(rawParentJSON: rawParentJSON, plan: plan, childQuantMetadata: childQuant)
        let manifest = try publishExportAtomically(
            slicedWeights: slicedWeights, childConfigData: childConfigData, plan: plan,
            sourceModelType: parentConfig.modelType, sourceRoot: sourceRoot, destinationDir: resolvedDest
        )
        return MatryoshkaSliceExportResult(outputDirectory: resolvedDest, manifest: manifest, childConfiguration: childConfig)
    }
}

private extension MatryoshkaSliceExporter {
    struct LinearSliceRule { let fullIn: Int, fullOut: Int, inWidth: Int, outWidth: Int }
    struct NonAffinePackedSlice { let weight: MLXArray, scales: MLXArray, bits: Int, groupSize: Int }

    static func linearSliceRule(forPrefix prefix: String, plan: MatryoshkaSliceServePlan) -> LinearSliceRule? {
        let g = plan.geometry
        let (qFull, kvFull) = (g.numAttentionHeads * g.headDim, g.numKeyValueHeads * g.headDim)
        let (qOut, kvOut) = (plan.slicedAttentionHeads * g.headDim, plan.slicedKeyValueHeads * g.headDim)
        if prefix == "model.embed_tokens" || prefix == "embed_tokens" || prefix == "lm_head" {
            return LinearSliceRule(fullIn: g.hiddenSize, fullOut: g.vocabSize, inWidth: plan.slicedHiddenSize, outWidth: g.vocabSize)
        }
        if prefix.hasSuffix(".q_proj") { return LinearSliceRule(fullIn: g.hiddenSize, fullOut: qFull, inWidth: plan.slicedHiddenSize, outWidth: qOut) }
        if prefix.hasSuffix(".k_proj") || prefix.hasSuffix(".v_proj") {
            return LinearSliceRule(fullIn: g.hiddenSize, fullOut: kvFull, inWidth: plan.slicedHiddenSize, outWidth: kvOut)
        }
        if prefix.hasSuffix(".o_proj") { return LinearSliceRule(fullIn: qFull, fullOut: g.hiddenSize, inWidth: qOut, outWidth: plan.slicedHiddenSize) }
        if prefix.hasSuffix(".gate_proj") || prefix.hasSuffix(".up_proj") {
            return LinearSliceRule(fullIn: g.hiddenSize, fullOut: g.intermediateSize, inWidth: plan.slicedHiddenSize, outWidth: plan.slicedIntermediateSize)
        }
        if prefix.hasSuffix(".down_proj") {
            return LinearSliceRule(fullIn: g.intermediateSize, fullOut: g.hiddenSize, inWidth: plan.slicedIntermediateSize, outWidth: plan.slicedHiddenSize)
        }
        return nil
    }

    static func sliceLinearGroup(
        prefix: String, rule: LinearSliceRule, layerRemap: [Int: Int],
        weights: [String: MLXArray], into output: inout [String: MLXArray], consumed: inout Set<String>
    ) throws(BasaltError) {
        for suffix in [".weight", ".scales", ".biases", ".bias", ".global_scale"] where weights[prefix + suffix] != nil {
            consumed.insert(prefix + suffix)
        }
        let targetPrefix = remapLayerPrefix(prefix, layerRemap: layerRemap)
        if weights[prefix + ".weight"] != nil, weights[prefix + ".scales"] != nil {
            try slicePackedLinear(prefix: prefix, targetPrefix: targetPrefix, rule: rule, weights: weights, into: &output)
            return
        }
        guard weights[prefix + ".scales"] == nil, weights[prefix + ".biases"] == nil, weights[prefix + ".global_scale"] == nil else {
            throw .modelConfigurationInvalid(path: prefix, reason: "Orphan quantization tensor for '\(prefix)'.")
        }
        if let w = weights[prefix + ".weight"] {
            guard w.ndim == 2, w.dim(0) == rule.fullOut, w.dim(1) == rule.fullIn else {
                throw .modelConfigurationInvalid(path: prefix, reason: "Dense '\(prefix).weight' shape mismatch \(w.shape).")
            }
            try insertUnique(try sliceDenseTensor(w, outWidth: rule.outWidth, inWidth: rule.inWidth), forKey: targetPrefix + ".weight", into: &output)
        }
        try sliceOptionalBias(weights[prefix + ".bias"], fullOut: rule.fullOut, outWidth: rule.outWidth, key: targetPrefix + ".bias", into: &output)
    }

    static func slicePackedLinear(
        prefix: String, targetPrefix: String, rule: LinearSliceRule,
        weights: [String: MLXArray], into output: inout [String: MLXArray]
    ) throws(BasaltError) {
        guard let w = weights[prefix + ".weight"], let s = weights[prefix + ".scales"],
              w.dtype == .uint32, w.ndim == 2, s.ndim == 2, w.dim(0) == rule.fullOut, s.dim(0) == rule.fullOut,
              s.dim(1) > 0, w.dim(1) > 0, rule.fullIn % s.dim(1) == 0
        else { throw .modelConfigurationInvalid(path: prefix, reason: "Invalid packed quantization layout for '\(prefix)'.") }
        let (fullWBits, ov) = w.dim(1).multipliedReportingOverflow(by: 32)
        guard !ov, fullWBits % rule.fullIn == 0 else {
            throw .modelConfigurationInvalid(path: prefix, reason: "Packed weight columns mismatch input width for '\(prefix)'.")
        }
        let (groupSize, bits) = (rule.fullIn / s.dim(1), fullWBits / rule.fullIn)
        if let biases = weights[prefix + ".biases"] {
            let bundle = MatryoshkaAffineLinearTensors(weight: w, scales: s, biases: biases, bias: weights[prefix + ".bias"], bits: bits, groupSize: groupSize)
            let sliced = try sliceAffineQuantizedLinear(bundle, outWidth: rule.outWidth, inWidth: rule.inWidth)
            try insertUnique(sliced.weight, forKey: targetPrefix + ".weight", into: &output)
            try insertUnique(sliced.scales, forKey: targetPrefix + ".scales", into: &output)
            try insertUnique(sliced.biases, forKey: targetPrefix + ".biases", into: &output)
            if let slicedBias = sliced.bias { try insertUnique(slicedBias, forKey: targetPrefix + ".bias", into: &output) }
        } else {
            let pack = NonAffinePackedSlice(weight: w, scales: s, bits: bits, groupSize: groupSize)
            try sliceNonAffinePacked(pack, rule: rule, targetPrefix: targetPrefix, into: &output)
            try sliceOptionalBias(weights[prefix + ".bias"], fullOut: rule.fullOut, outWidth: rule.outWidth, key: targetPrefix + ".bias", into: &output)
        }
        if let gs = weights[prefix + ".global_scale"] {
            let slicedGS = UniversalSourceReader.isPerLeadingSliceGlobalScale(gs, count: rule.fullOut) ? stopGradient(gs[0 ..< rule.outWidth]) : stopGradient(gs)
            try insertUnique(slicedGS, forKey: targetPrefix + ".global_scale", into: &output)
        }
    }

    static func sliceNonAffinePacked(
        _ pack: NonAffinePackedSlice, rule: LinearSliceRule, targetPrefix: String, into output: inout [String: MLXArray]
    ) throws(BasaltError) {
        let (inBits, inOv) = rule.inWidth.multipliedReportingOverflow(by: pack.bits)
        guard !inOv, supportedQuantBits.contains(pack.bits), pack.groupSize > 0, rule.inWidth % pack.groupSize == 0, inBits % 32 == 0 else {
            throw .invalidRequestStructure(details: "Packed slice width \(rule.inWidth) unaligned with bits=\(pack.bits), groupSize=\(pack.groupSize).")
        }
        try insertUnique(stopGradient(pack.weight[0 ..< rule.outWidth, 0 ..< (inBits / 32)]), forKey: targetPrefix + ".weight", into: &output)
        try insertUnique(stopGradient(pack.scales[0 ..< rule.outWidth, 0 ..< (rule.inWidth / pack.groupSize)]), forKey: targetPrefix + ".scales", into: &output)
    }

    static func sliceOptionalBias(
        _ bias: MLXArray?, fullOut: Int, outWidth: Int, key: String, into output: inout [String: MLXArray]
    ) throws(BasaltError) {
        guard let bias else { return }
        guard bias.ndim == 1, bias.dim(0) == fullOut else {
            throw .modelConfigurationInvalid(path: key, reason: "Bias shape \(bias.shape) mismatches expected [\(fullOut)].")
        }
        try insertUnique(stopGradient(bias[0 ..< outWidth]), forKey: key, into: &output)
    }

    static func sliceNonLinearTensor(
        key: String, plan: MatryoshkaSliceServePlan, layerRemap: [Int: Int],
        weights: [String: MLXArray], into output: inout [String: MLXArray], consumed: inout Set<String>
    ) throws(BasaltError) {
        consumed.insert(key)
        guard let tensor = weights[key] else { return }
        let targetKey = remapLayerPrefix(key, layerRemap: layerRemap)
        if key.hasSuffix(".weight"), isRMSNormKey(key) {
            guard tensor.ndim == 1, tensor.dim(0) == plan.geometry.hiddenSize else {
                throw .modelConfigurationInvalid(path: key, reason: "RMSNorm '\(key)' shape \(tensor.shape) mismatches hidden_size.")
            }
            try insertUnique(stopGradient(tensor[0 ..< plan.slicedHiddenSize]), forKey: targetKey, into: &output)
        } else {
            try insertUnique(stopGradient(tensor), forKey: targetKey, into: &output)
        }
    }
}

private extension MatryoshkaSliceExporter {
    static func validateSourceDirectory(_ sourceDir: URL) throws(BasaltError) -> URL {
        guard !sourceDir.path.isEmpty, !sourceDir.path.contains("\0") else {
            throw .invalidRequestStructure(details: "Source checkpoint directory path is invalid.")
        }
        let dirFD = try PosixIO.openDirectory(path: sourceDir.path, allowSymlinks: true)
        dirFD.close()
        guard let canonical = HubPathContainment.canonicalPath(sourceDir.path) else { throw .modelNotFound(identifier: sourceDir.path) }
        return URL(fileURLWithPath: canonical)
    }

    static func validateDestinationDirectory(_ destinationDir: URL, sourceRoot: URL) throws(BasaltError) -> URL {
        let rawPath = destinationDir.path
        guard !rawPath.isEmpty, !rawPath.contains("\0"),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains(".."),
              HubPathContainment.isSafePathComponent(destinationDir.lastPathComponent)
        else { throw .invalidRequestStructure(details: "Unsafe Matryoshka destination path '\(rawPath)'.") }
        let parentURL = destinationDir.deletingLastPathComponent()
        let resolvedDest = HubPathContainment.canonicalPath(parentURL.path)
            .map { URL(fileURLWithPath: $0).appending(component: destinationDir.lastPathComponent) } ?? destinationDir.standardizedFileURL
        guard resolvedDest.path != sourceRoot.path, PosixIO.lstat(path: destinationDir.path) == nil, PosixIO.lstat(path: resolvedDest.path) == nil
        else { throw .modelConfigurationInvalid(path: destinationDir.path, reason: "Destination must be a new path distinct from source.") }
        return resolvedDest
    }

    static func loadContainedConfig(at configURL: URL, under sourceRoot: URL) throws(BasaltError) -> (MatFormerConfiguration, [String: Any]) {
        let data = try HubPathContainment.readContainedFile(configURL, under: sourceRoot, maxBytes: maxConfigBytes)
        let decoder = JSONDecoder(); decoder.allowsJSON5 = true
        let config: MatFormerConfiguration
        do { config = try decoder.decode(MatFormerConfiguration.self, from: data).validated() }
        catch let error as BasaltError { throw error }
        catch { throw .modelConfigurationInvalid(path: configURL.path, reason: error.localizedDescription) }
        guard let rawJSON = (try? JSONSerialization.jsonObject(with: data, options: .json5Allowed)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "Invalid JSON object in config.json.")
        }
        return (config, rawJSON)
    }

    static func loadContainedWeights(from sourceRoot: URL) throws(BasaltError) -> [String: MLXArray] {
        let manifest = try SafetensorsIndexResolver.resolve(in: sourceRoot)
        let expectedByShard = manifest.allowedKeysByShard
        var weights: [String: MLXArray] = [:]
        var loadedCount = 0
        for shardURL in manifest.shardURLs {
            guard HubPathContainment.isContainedOrHubBlob(shardURL, under: sourceRoot) else {
                throw .modelConfigurationInvalid(path: shardURL.path, reason: "Weight shard escapes checkpoint root.")
            }
            let shardName = shardURL.lastPathComponent
            if manifest.isIndexDriven, !ModelFitAnalyzer.isIndexedSafetensorsShardName(shardName) {
                throw .modelConfigurationInvalid(path: shardURL.path, reason: "Invalid indexed shard name '\(shardName)'.")
            }
            guard ModelFitAnalyzer.isPrimarySafetensorsShardName(shardName) else { continue }
            loadedCount += 1
            let loaded: [String: MLXArray]
            do { loaded = try MLX.loadArrays(url: shardURL) } catch {
                throw .modelConfigurationInvalid(path: shardURL.path, reason: error.localizedDescription)
            }
            let expected = expectedByShard?[shardName]
            for (key, tensor) in loaded {
                if let mapped = manifest.weightMap?[key], mapped != shardName {
                    throw .modelConfigurationInvalid(path: shardURL.path, reason: "Duplicate tensor '\(key)' across shards.")
                }
                if let expected, !expected.contains(key) { continue }
                try insertUnique(tensor, forKey: key, into: &weights)
            }
            if let expected {
                for key in expected.sorted() where weights[key] == nil {
                    throw .modelConfigurationInvalid(path: shardURL.path, reason: "Missing indexed tensor '\(key)'.")
                }
            }
        }
        guard loadedCount > 0 else { throw .modelNotFound(identifier: "No primary .safetensors shards in \(sourceRoot.path)") }
        return weights
    }

    static func detectQuantizationGeometry(
        metadata: MatryoshkaParsedQuantMetadata, weights: [String: MLXArray], configPath: String
    ) throws(BasaltError) -> MatryoshkaQuantizationGeometry {
        let scaleKeys = weights.keys.filter { $0.hasSuffix(".scales") }.sorted()
        if scaleKeys.isEmpty {
            guard metadata.parsed.isEmpty else {
                throw .modelConfigurationInvalid(path: configPath, reason: "Quantization metadata present without packed layers.")
            }
            return .denseBF16
        }
        guard !metadata.parsed.isEmpty else {
            throw .modelConfigurationInvalid(path: configPath, reason: "Quantized weights require quantization metadata.")
        }
        var (combinedGS, bits) = (1, 0)
        var modes: Set<String> = []
        for (_, section) in metadata.parsed.sorted(by: { $0.key < $1.key }) {
            for scaleKey in scaleKeys {
                let prefix = String(scaleKey.dropLast(".scales".count))
                guard let spec = section.effectiveSpec(for: prefix) else {
                    throw .modelConfigurationInvalid(path: configPath, reason: "Missing quantization spec for '\(prefix)'.")
                }
                combinedGS = try commonGroupWidth(combinedGS, spec.groupSize, path: configPath)
                modes.insert(spec.mode)
                if bits == 0 { bits = spec.bits }
            }
        }
        let resolvedMode = modes.count == 1 ? (modes.first ?? "affine") : "affine"
        let effectiveMode = (resolvedMode == "mxfp4" && combinedGS != 32) || (resolvedMode == "nvfp4" && combinedGS != 16) ? "affine" : resolvedMode
        return try MatryoshkaQuantizationGeometry(groupSize: combinedGS, bits: bits, mode: effectiveMode).validated()
    }
}

private extension MatryoshkaSliceExporter {
    static func rewriteAndValidateQuantMetadata(
        _ metadata: MatryoshkaParsedQuantMetadata, layerRemap: [Int: Int], slicedWeights: [String: MLXArray], configPath: String
    ) throws(BasaltError) -> [String: Any] {
        let packedPrefixes = try collectPackedPrefixes(in: slicedWeights)
        if packedPrefixes.isEmpty { return [:] }
        guard !metadata.parsed.isEmpty else {
            throw .modelConfigurationInvalid(path: configPath, reason: "Missing quantization metadata for sliced weights.")
        }
        var rewrittenRaw: [String: Any] = [:]
        for (sectionKey, rawSection) in metadata.raw.sorted(by: { $0.key < $1.key }) {
            var kept: [String: Any] = [:]
            for (entryKey, value) in rawSection {
                if let oldIdx = parseLayerIndex(from: entryKey) {
                    guard layerRemap[oldIdx] != nil else { continue }
                    kept[remapLayerPrefix(entryKey, layerRemap: layerRemap)] = value
                } else { kept[entryKey] = value }
            }
            rewrittenRaw[sectionKey] = kept
        }
        let reparsed = try UniversalModelConverter.parseMatryoshkaQuantizationMetadata(from: rewrittenRaw, configPath: configPath)
        for (_, section) in reparsed.parsed.sorted(by: { $0.key < $1.key }) {
            for prefix in packedPrefixes {
                guard let spec = section.effectiveSpec(for: prefix),
                      let w = slicedWeights[prefix + ".weight"], let s = slicedWeights[prefix + ".scales"],
                      w.dtype == .uint32, w.ndim == 2, s.ndim == 2, w.dim(0) == s.dim(0),
                      UniversalModelConverter.matchesFallbackPackedWidth(weightCols: w.dim(1), scaleCols: s.dim(1), spec: spec)
                else { throw .modelConfigurationInvalid(path: prefix, reason: "Sliced packed layer '\(prefix)' mismatches quant spec.") }
                if spec.mode == "affine" {
                    guard let b = slicedWeights[prefix + ".biases"], b.shape == s.shape, slicedWeights[prefix + ".global_scale"] == nil else {
                        throw .modelConfigurationInvalid(path: prefix, reason: "Affine sliced layer '\(prefix)' requires matching biases.")
                    }
                }
            }
        }
        return rewrittenRaw
    }

    static func buildRewrittenConfigData(
        rawParentJSON: [String: Any], plan: MatryoshkaSliceServePlan, childQuantMetadata: [String: Any]
    ) throws(BasaltError) -> Data {
        var child = rawParentJSON
        child["hidden_size"] = plan.slicedHiddenSize; child["intermediate_size"] = plan.slicedIntermediateSize
        child["num_hidden_layers"] = plan.keptLayers.count; child["num_attention_heads"] = plan.slicedAttentionHeads
        child["num_key_value_heads"] = plan.slicedKeyValueHeads; child["head_dim"] = plan.geometry.headDim
        for key in ["matformer_factors", "matformer_specs", "granularity", "quantization", "quantization_config"] {
            child.removeValue(forKey: key)
        }
        for (key, value) in childQuantMetadata { child[key] = value }
        guard JSONSerialization.isValidJSONObject(child) else { throw .inferenceError("Rewritten config.json is invalid JSON.") }
        do { return try JSONSerialization.data(withJSONObject: child, options: [.prettyPrinted, .sortedKeys]) } catch {
            throw .inferenceError("Failed serializing rewritten config.json: \(error.localizedDescription)")
        }
    }

    static func publishExportAtomically(
        slicedWeights: [String: MLXArray], childConfigData: Data, plan: MatryoshkaSliceServePlan,
        sourceModelType: String, sourceRoot: URL, destinationDir: URL
    ) throws(BasaltError) -> MatryoshkaSliceManifest {
        let fm = FileManager.default
        let parentDir = destinationDir.deletingLastPathComponent()
        do { try fm.createDirectory(at: parentDir, withIntermediateDirectories: true) } catch {
            throw .inferenceError("Failed creating parent directory: \(error.localizedDescription)")
        }
        guard let canonicalParent = HubPathContainment.canonicalPath(parentDir.path) else {
            throw .inferenceError("Failed resolving canonical parent directory '\(parentDir.path)'.")
        }
        let parentURL = URL(fileURLWithPath: canonicalParent)
        let finalDest = parentURL.appending(component: destinationDir.lastPathComponent)
        let stagingDir = parentURL.appending(component: ".\(destinationDir.lastPathComponent).staging-\(UUID().uuidString)")
        var published = false
        defer { if !published { try? fm.removeItem(at: stagingDir) } }
        do { try fm.createDirectory(at: stagingDir, withIntermediateDirectories: false) } catch {
            throw .inferenceError("Failed creating staging directory: \(error.localizedDescription)")
        }
        guard HubPathContainment.isContainedDirectory(stagingDir, under: parentURL) else {
            throw .invalidRequestStructure(details: "Staging directory failed containment check.")
        }
        let totalBytes = try writeShardAndIndex(weights: slicedWeights, in: stagingDir)
        try PosixIO.writeAtomic(data: childConfigData, to: stagingDir.appending(component: "config.json"))
        let layerMap = Dictionary(uniqueKeysWithValues: plan.keptLayers.enumerated().map { (String($1), $0) })
        let manifest = MatryoshkaSliceManifest(
            sourceModelType: sourceModelType, layerIndexMap: layerMap, plan: plan,
            tensorCount: slicedWeights.count, shardFiles: ["model.safetensors"], totalWeightBytes: totalBytes
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        let manifestData: Data
        do { manifestData = try encoder.encode(manifest) } catch { throw .inferenceError("Failed encoding manifest: \(error.localizedDescription)") }
        try PosixIO.writeAtomic(data: manifestData, to: stagingDir.appending(component: MatryoshkaSliceManifest.fileName))
        try copyContainedSidecars(from: sourceRoot, to: stagingDir)
        guard PosixIO.lstat(path: finalDest.path) == nil else {
            throw .modelConfigurationInvalid(path: finalDest.path, reason: "Destination directory appeared concurrently.")
        }
        do { try fm.moveItem(at: stagingDir, to: finalDest); published = true } catch {
            throw .inferenceError("Failed publishing exported Matryoshka slice: \(error.localizedDescription)")
        }
        return manifest
    }
}

private extension MatryoshkaSliceExporter {
    static func writeShardAndIndex(weights: [String: MLXArray], in stagingDir: URL) throws(BasaltError) -> UInt64 {
        let shardName = "model.safetensors"
        eval(Array(weights.values))
        var totalBytes: UInt64 = 0
        var weightMap: [String: String] = [:]
        weightMap.reserveCapacity(weights.count)
        for key in weights.keys.sorted() {
            if let tensor = weights[key] {
                let (next, ov) = totalBytes.addingReportingOverflow(UInt64(Swift.max(0, tensor.nbytes)))
                guard !ov else { throw .inferenceError("Exported safetensors total byte count overflow.") }
                totalBytes = next
            }
            weightMap[key] = shardName
        }
        do { try MLX.save(arrays: weights, url: stagingDir.appending(component: shardName)) } catch {
            throw .inferenceError("Failed saving sliced model.safetensors: \(error.localizedDescription)")
        }
        let indexObject: [String: Any] = ["metadata": ["format": "mlx", "total_size": NSNumber(value: totalBytes)], "weight_map": weightMap]
        let indexData: Data
        do { indexData = try JSONSerialization.data(withJSONObject: indexObject, options: [.prettyPrinted, .sortedKeys]) } catch {
            throw .inferenceError("Failed encoding model.safetensors.index.json: \(error.localizedDescription)")
        }
        try PosixIO.writeAtomic(data: indexData, to: stagingDir.appending(component: SafetensorsIndexResolver.indexFilename))
        return totalBytes
    }

    static func copyContainedSidecars(from sourceRoot: URL, to stagingDir: URL) throws(BasaltError) {
        for name in sidecarFileNames {
            let src = sourceRoot.appending(component: name)
            guard PosixIO.lstat(path: src.path) != nil else {
                if errno == ENOENT { continue }
                throw .modelConfigurationInvalid(path: src.path, reason: "Cannot stat sidecar '\(name)'.")
            }
            let data = try HubPathContainment.readContainedFile(src, under: sourceRoot, maxBytes: maxSidecarBytes)
            try PosixIO.writeAtomic(data: data, to: stagingDir.appending(component: name))
        }
    }

    static func makeChildConfiguration(from parent: MatFormerConfiguration, plan: MatryoshkaSliceServePlan) -> MatFormerConfiguration {
        MatFormerConfiguration {
            $0.modelType = parent.modelType; $0.architectures = parent.architectures
            $0.hiddenSize = plan.slicedHiddenSize; $0.numHiddenLayers = plan.keptLayers.count
            $0.intermediateSize = plan.slicedIntermediateSize; $0.numAttentionHeads = plan.slicedAttentionHeads
            $0.numKeyValueHeads = plan.slicedKeyValueHeads; $0.headDim = plan.geometry.headDim
            $0.vocabSize = parent.vocabSize; $0.rmsNormEps = parent.rmsNormEps; $0.ropeTheta = parent.ropeTheta
            $0.tieWordEmbeddings = parent.tieWordEmbeddings; $0.attentionBias = parent.attentionBias; $0.mlpBias = parent.mlpBias
            $0.matformerFactors = nil; $0.matformerSpecs = nil; $0.granularity = nil
        }
    }

    static func collectPackedPrefixes(in weights: [String: MLXArray]) throws(BasaltError) -> [String] {
        var prefixes: Set<String> = []
        for key in weights.keys where key.hasSuffix(".scales") { prefixes.insert(String(key.dropLast(".scales".count))) }
        for (key, tensor) in weights {
            for suffix in [".biases", ".global_scale"] where key.hasSuffix(suffix) {
                if !prefixes.contains(String(key.dropLast(suffix.count))) {
                    throw .modelConfigurationInvalid(path: key, reason: "Orphan quantization tensor without scales for '\(key)'.")
                }
            }
            if key.hasSuffix(".weight"), tensor.dtype == .uint32, !prefixes.contains(String(key.dropLast(".weight".count))) {
                throw .modelConfigurationInvalid(path: key, reason: "Packed uint32 weight without scales for '\(key)'.")
            }
        }
        return prefixes.sorted()
    }

    static func parseLayerIndex(from key: String) -> Int? {
        guard let range = key.range(of: "layers."), let dot = key[range.upperBound...].firstIndex(of: ".") else { return nil }
        return Int(key[range.upperBound ..< dot])
    }

    static func remapLayerPrefix(_ key: String, layerRemap: [Int: Int]) -> String {
        guard let range = key.range(of: "layers."), let dot = key[range.upperBound...].firstIndex(of: "."),
              let oldIndex = Int(key[range.upperBound ..< dot]), let newIndex = layerRemap[oldIndex]
        else { return key }
        return String(key[..<range.upperBound]) + "\(newIndex)" + String(key[dot...])
    }

    static func tensorPrefix(for key: String) -> String {
        for suffix in [".weight", ".scales", ".biases", ".bias", ".global_scale"] where key.hasSuffix(suffix) {
            return String(key.dropLast(suffix.count))
        }
        return key
    }

    static func isRMSNormKey(_ key: String) -> Bool {
        key == "model.norm.weight" || key == "norm.weight"
            || key.hasSuffix(".input_layernorm.weight") || key.hasSuffix(".post_attention_layernorm.weight")
    }

    static func insertUnique(_ array: MLXArray, forKey key: String, into dict: inout [String: MLXArray]) throws(BasaltError) {
        guard dict[key] == nil else {
            throw .modelConfigurationInvalid(path: key, reason: "Duplicate tensor key '\(key)' encountered during slicing.")
        }
        dict[key] = array
    }

    static func commonGroupWidth(_ a: Int, _ b: Int, path: String) throws(BasaltError) -> Int {
        guard a > 0, b > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "Quantization groups must have positive widths.")
        }
        var (x, y) = (a, b)
        while y != 0 { (x, y) = (y, x % y) }
        let (width, overflow) = (a / x).multipliedReportingOverflow(by: b)
        guard !overflow, width <= Int(Int32.max) else {
            throw .modelConfigurationInvalid(path: path, reason: "Combined quantization group width exceeds tensor dimensions.")
        }
        return width
    }
}

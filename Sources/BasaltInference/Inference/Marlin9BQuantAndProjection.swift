import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct Marlin9BConfigAudit: Sendable, Equatable {
    public let modelType: String
    public let hiddenSize, numHiddenLayers, vocabSize, maxPositionEmbeddings, mtpNumHiddenLayers: Int
    public let intermediateSize, headDim, numAttentionHeads, numKeyValueHeads: Int?
    public let tieWordEmbeddings: Bool

    public var matchesMarlin9BGeometry: Bool {
        modelType == Marlin9BCheckpointSpec.modelType
            && hiddenSize == Marlin9BCheckpointSpec.hiddenSize
            && numHiddenLayers == Marlin9BCheckpointSpec.numHiddenLayers
            && intermediateSize == Marlin9BCheckpointSpec.intermediateSize
            && headDim == Marlin9BCheckpointSpec.headDim
            && numAttentionHeads == Marlin9BCheckpointSpec.numAttentionHeads
            && numKeyValueHeads == Marlin9BCheckpointSpec.numKeyValueHeads
            && vocabSize == Marlin9BCheckpointSpec.vocabSize
            && maxPositionEmbeddings == Marlin9BCheckpointSpec.maxPositionEmbeddings
            && mtpNumHiddenLayers == Marlin9BCheckpointSpec.mtpNumHiddenLayers
            && tieWordEmbeddings == Marlin9BCheckpointSpec.tieWordEmbeddings
    }
}

public struct Marlin9BSanitizeReport: Sendable, Equatable {
    public let preservedLMHeadWeight: Bool
    public let strippedMTPKeyCount, remainingMTPKeyCount: Int
    public let lmHeadShape, embedTokensShape: [Int]
}

public struct MarlinUntiedSlots {
    public let lmHeadPath: String
    public let lmHead: Linear
    public let embedPath: String
    public let embedding: Embedding

    public init(lmHeadPath: String, lmHead: Linear, embedPath: String, embedding: Embedding) {
        self.lmHeadPath = lmHeadPath; self.lmHead = lmHead
        self.embedPath = embedPath; self.embedding = embedding
    }
}

public struct Marlin9BProjectionOptions {
    public var softDecode: MarlinSoftDecodeOptions
    public var targetDType: DType?
    public var referenceRMS: MLXArray?
    public var vocabChunkRows: Int

    public init(
        softDecode: MarlinSoftDecodeOptions = MarlinSoftDecodeOptions(),
        targetDType: DType? = nil,
        referenceRMS: MLXArray? = nil,
        vocabChunkRows: Int = Marlin9BProjectionBridge.defaultVocabChunkRows
    ) {
        self.softDecode = softDecode; self.targetDType = targetDType
        self.referenceRMS = referenceRMS; self.vocabChunkRows = vocabChunkRows
    }
}

public enum Marlin9BProjectionBridge {
    public static let defaultVocabChunkRows = 8_192

    public static func resolveUntiedSlots(in root: Module) throws(BasaltError) -> MarlinUntiedSlots {
        let modules = root.namedModules()
        let headMatch = ["language_model.lm_head", "lm_head"].compactMap { key in modules.first { $0.0 == key } }.first
            ?? modules.first { $0.0.split(separator: ".").last == "lm_head" }
        guard let (lmHeadPath, headMod) = headMatch, let lmHead = headMod as? Linear else {
            throw .modelConfigurationInvalid(path: "lm_head", reason: "marlin9b untied projection requires Linear lm_head")
        }
        let embedPaths = ["language_model.model.embed_tokens", "model.embed_tokens", "embed_tokens"]
        let embedMatch = embedPaths.compactMap { key in modules.first { $0.0 == key && $0.1 is Embedding } }.first
            ?? modules.first { $0.0.split(separator: ".").last == "embed_tokens" && $0.1 is Embedding }
        guard let (embedPath, embedMod) = embedMatch, let embedding = embedMod as? Embedding else {
            throw .modelConfigurationInvalid(path: "embed_tokens", reason: "marlin9b untied projection requires Embedding embed_tokens")
        }
        guard lmHead.shape == embedding.shape else {
            throw .modelConfigurationInvalid(
                path: lmHeadPath,
                reason: "marlin9b untied lm_head shape \(lmHead.shape) does not match embed_tokens \(embedding.shape)"
            )
        }
        return MarlinUntiedSlots(lmHeadPath: lmHeadPath, lmHead: lmHead, embedPath: embedPath, embedding: embedding)
    }

    public static func referenceEmbeddingRMS(
        embedding: Embedding, eps: Float = 1e-12, chunkRows: Int = defaultVocabChunkRows
    ) throws(BasaltError) -> MLXArray {
        guard eps.isFinite, eps > 0 else {
            throw .invalidRequestStructure(details: "marlin9b eps must be finite and > 0, got \(eps)")
        }
        guard chunkRows > 0 else {
            throw .invalidRequestStructure(details: "marlin9b chunkRows must be > 0, got \(chunkRows)")
        }
        let (vocabSize, hiddenDim) = embedding.shape
        guard vocabSize > 0, hiddenDim > 0 else {
            throw .invalidRequestStructure(details: "marlin9b embedding shape must be positive")
        }
        var total = MLXArray(Float(0), dtype: .float32)
        var start = 0
        while start < vocabSize {
            let end = min(start + chunkRows, vocabSize)
            let rows32 = gatherEmbeddingRows(embedding, flatIndices: MLX.arange(start, end, dtype: .int32))
            total = total + MLX.sqrt(MLX.maximum(rows32.square().mean(axis: -1), MLXArray(eps, dtype: .float32))).sum()
            start = end
        }
        return total / MLXArray(Float(vocabSize), dtype: .float32)
    }

    public static func softDecodeTopK(
        hidden: MLXArray, in model: Module, options: Marlin9BProjectionOptions = Marlin9BProjectionOptions()
    ) throws(BasaltError) -> MLXArray {
        let slots = try resolveUntiedSlots(in: model)
        return try softDecodeTopK(hidden: hidden, lmHead: slots.lmHead, embedding: slots.embedding, options: options)
    }

    public static func softDecodeTopK(
        hidden: MLXArray, lmHead: Linear, embedding: Embedding,
        options: Marlin9BProjectionOptions = Marlin9BProjectionOptions()
    ) throws(BasaltError) -> MLXArray {
        let valid = try options.softDecode.validated()
        guard options.vocabChunkRows > 0 else {
            throw .invalidRequestStructure(details: "marlin9b vocabChunkRows must be > 0, got \(options.vocabChunkRows)")
        }
        let (headVocab, headDim) = lmHead.shape
        let (embVocab, embDim) = embedding.shape
        guard hidden.ndim >= 1, headVocab > 0, headDim > 0,
              headVocab == embVocab, headDim == embDim, hidden.dim(-1) == headDim else {
            throw .invalidRequestStructure(
                details: "marlin9b softDecodeTopK shape mismatch: hidden=\(hidden.shape), head=\(lmHead.shape), embed=\(embedding.shape)"
            )
        }
        let leadingShape = Array(hidden.shape.dropLast())
        let outDType = options.targetDType ?? hidden.dtype
        let rows = hidden.size / headDim
        guard rows > 0 else { return MLXArray.zeros(leadingShape + [headDim], dtype: outDType) }
        let kEff = min(valid.topK, headVocab)
        let top = projectTopK(
            hidden2D: hidden.reshaped(rows, headDim), lmHead: lmHead,
            kEff: kEff, vocabSize: headVocab, chunkRows: options.vocabChunkRows
        )
        let probs = softmax(top.logits / MLXArray(valid.temperature, dtype: .float32), axis: -1, precise: true)
        let topEmb = gatherEmbeddingRows(embedding, flatIndices: top.indices.reshaped(-1)).reshaped(rows, kEff, headDim)
        let z32 = (probs.expandedDimensions(axis: -1) * topEmb).sum(axis: -2)
        let final2D: MLXArray
        if valid.matchEmbeddingRMS {
            let ref = try resolveReferenceRMS(embedding: embedding, valid: valid, override: options.referenceRMS, chunkRows: options.vocabChunkRows)
            final2D = applyRMSMatch(z32, referenceRMS: ref, eps: valid.eps, targetDType: outDType)
        } else {
            final2D = z32.asType(outDType)
        }
        return final2D.reshaped(leadingShape + [headDim])
    }
}

extension Marlin9BProjectionBridge {
    private static func resolveReferenceRMS(
        embedding: Embedding, valid: MarlinSoftDecodeOptions, override: MLXArray?, chunkRows: Int
    ) throws(BasaltError) -> MLXArray {
        if let override { return override.asType(.float32) }
        if let explicit = valid.referenceRMS { return MLXArray(explicit, dtype: .float32) }
        return try referenceEmbeddingRMS(embedding: embedding, eps: valid.eps, chunkRows: chunkRows)
    }

    private static func supportsRowSlicing(_ lmHead: Linear) -> Bool {
        let kind = ObjectIdentifier(type(of: lmHead))
        return kind == ObjectIdentifier(QuantizedLinear.self)
            || kind == ObjectIdentifier(SmallMQuantizedLinear.self)
            || kind == ObjectIdentifier(Linear.self)
    }

    private static func projectTopK(
        hidden2D: MLXArray, lmHead: Linear, kEff: Int, vocabSize: Int, chunkRows: Int
    ) -> (logits: MLXArray, indices: MLXArray) {
        if !supportsRowSlicing(lmHead) {
            return selectTopK(chunk: lmHead(hidden2D).asType(.float32), rowOffset: 0, k: kEff)
        }
        var acc: (logits: MLXArray, indices: MLXArray)?
        var start = 0
        while start < vocabSize {
            let end = min(start + chunkRows, vocabSize)
            let chunk = projectChunk(hidden2D: hidden2D, lmHead: lmHead, range: start ..< end, vocabSize: vocabSize)
            acc = mergeTopK(current: acc, candidate: selectTopK(chunk: chunk, rowOffset: start, k: min(kEff, end - start)), kEff: kEff)
            start = end
        }
        return acc ?? (MLXArray.zeros([hidden2D.dim(0), 0], dtype: .float32), MLXArray.zeros([hidden2D.dim(0), 0], dtype: .int32))
    }

    private static func projectChunk(hidden2D: MLXArray, lmHead: Linear, range: Range<Int>, vocabSize: Int) -> MLXArray {
        if let ql = lmHead as? QuantizedLinear {
            return projectQuantizedChunk(hidden2D: hidden2D, ql: ql, range: range, vocabSize: vocabSize)
        }
        let raw = MLX.matmul(hidden2D.asType(.float32), lmHead.weight[range, 0...].asType(.float32).T)
        guard let bias = lmHead.bias else { return raw }
        return raw + bias[range].asType(.float32)
    }

    private static func projectQuantizedChunk(
        hidden2D: MLXArray, ql: QuantizedLinear, range: Range<Int>, vocabSize: Int
    ) -> MLXArray {
        let (wSlice, sSlice) = (ql.weight[range, 0...], ql.scales[range, 0...])
        var chunk: MLXArray
        if ql.mode == .affine {
            chunk = MLX.quantizedMM(
                hidden2D.asType(.float32), wSlice, scales: sSlice.asType(.float32),
                biases: ql.biases.map { $0[range, 0...].asType(.float32) },
                transpose: true, groupSize: ql.groupSize, bits: ql.bits, mode: .affine
            ).asType(.float32)
        } else {
            let xIn = isSupportedQuantizedDType(hidden2D.dtype) ? hidden2D : hidden2D.asType(.float32)
            chunk = MLX.quantizedMM(
                xIn, wSlice, scales: sSlice, biases: nil,
                transpose: true, groupSize: ql.groupSize, bits: ql.bits, mode: ql.mode
            ).asType(.float32)
        }
        chunk = applyQuantizedGlobalScale(chunk, ql: ql, range: range, vocabSize: vocabSize)
        guard let bias = ql.bias else { return chunk }
        return chunk + bias[range].asType(.float32)
    }

    private static func isSupportedQuantizedDType(_ dtype: DType) -> Bool {
        dtype == .float16 || dtype == .bfloat16 || dtype == .float32
    }

    private static func applyQuantizedGlobalScale(
        _ chunk: MLXArray, ql: QuantizedLinear, range: Range<Int>, vocabSize: Int
    ) -> MLXArray {
        guard let gs = ql.globalScale else { return chunk }
        let count = range.upperBound - range.lowerBound
        let perRow = gs.ndim >= 1 && gs.dim(0) == vocabSize && (gs.size > 1 || vocabSize == 1)
        let rawFactor = (perRow ? gs[range] : gs).asType(.float32)
        let factor = ql.mode == .nvfp4 ? (rawFactor / Float(448 * 6)) : rawFactor
        return chunk * factor.reshaped(factor.size == 1 ? [1, 1] : [1, count])
    }

    private static func selectTopK(chunk: MLXArray, rowOffset: Int, k: Int) -> (logits: MLXArray, indices: MLXArray) {
        let (rows, width) = (chunk.dim(0), chunk.dim(1))
        if k >= width {
            let range = MLX.arange(rowOffset, rowOffset + width, dtype: .int32).reshaped(1, width)
            return (chunk, MLX.broadcast(range, to: [rows, width]))
        }
        let relIdx = argPartition(-chunk, kth: k - 1, axis: -1)[0..., ..<k]
        return (takeAlong(chunk, relIdx, axis: -1), relIdx.asType(.int32) + Int32(rowOffset))
    }

    private static func mergeTopK(
        current: (logits: MLXArray, indices: MLXArray)?,
        candidate: (logits: MLXArray, indices: MLXArray), kEff: Int
    ) -> (logits: MLXArray, indices: MLXArray) {
        guard let current else { return candidate }
        let mergedVals = concatenated([current.logits, candidate.logits], axis: -1)
        let mergedIdx = concatenated([current.indices, candidate.indices], axis: -1)
        guard mergedVals.dim(-1) > kEff else { return (mergedVals, mergedIdx) }
        let keep = argPartition(-mergedVals, kth: kEff - 1, axis: -1)[0..., ..<kEff]
        return (takeAlong(mergedVals, keep, axis: -1), takeAlong(mergedIdx, keep, axis: -1))
    }

    private static func gatherEmbeddingRows(_ embedding: Embedding, flatIndices: MLXArray) -> MLXArray {
        let idx = flatIndices.asType(.int32)
        let kind = ObjectIdentifier(type(of: embedding))
        if let qEmb = embedding as? QuantizedEmbedding,
           kind == ObjectIdentifier(QuantizedEmbedding.self) || kind == ObjectIdentifier(SmallMQuantizedEmbedding.self) {
            let gsRows: MLXArray? = qEmb.globalScale.map { gs in
                UniversalSourceReader.isPerLeadingSliceGlobalScale(gs, count: qEmb.weight.dim(0)) ? gs.take(idx, axis: 0) : gs
            }
            let spec = BaseConfiguration.Quantization(groupSize: qEmb.groupSize, bits: qEmb.bits, mode: qEmb.mode)
            return UniversalSourceReader.dequantizeWithGlobalScale(
                qEmb.weight.take(idx, axis: 0), scales: qEmb.scales.take(idx, axis: 0),
                biases: qEmb.biases.map { $0.take(idx, axis: 0) }, globalScale: gsRows,
                quantization: spec, dtype: .float32
            )
        }
        return kind == ObjectIdentifier(Embedding.self)
            ? embedding.weight.take(idx, axis: 0).asType(.float32)
            : embedding(idx).asType(.float32)
    }

    private static func applyRMSMatch(
        _ z32: MLXArray, referenceRMS: MLXArray, eps: Float, targetDType: DType
    ) -> MLXArray {
        let zRMS = MLX.sqrt(MLX.maximum(z32.square().mean(axis: -1, keepDims: true), MLXArray(eps, dtype: .float32)))
        return (z32 * (referenceRMS.asType(.float32) / zRMS)).asType(targetDType)
    }
}

extension Marlin9BProjectionBridge {
    public static func decodeAndVerifyConfig(
        from data: Data
    ) throws(BasaltError) -> (configuration: Qwen35TextConfiguration, audit: Marlin9BConfigAudit) {
        let decoded: Qwen35TextConfiguration
        let reencodedJSON: [String: Any]
        let sourceJSON: [String: Any]
        do {
            decoded = try JSONDecoder.json5().decode(Qwen35TextConfiguration.self, from: data)
            let encoded = try JSONEncoder().encode(decoded)
            reencodedJSON = (try JSONSerialization.jsonObject(with: encoded) as? [String: Any]) ?? [:]
            sourceJSON = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .modelConfigurationInvalid(path: "config.json", reason: "marlin9b decode failed: \(error.localizedDescription)")
        }
        let audit = extractConfigAudit(from: decoded, json: reencodedJSON, fallbackJSON: sourceJSON)
        guard audit.modelType == Marlin9BCheckpointSpec.modelType else {
            throw .modelConfigurationInvalid(
                path: "config.json", reason: "marlin9b expects model_type '\(Marlin9BCheckpointSpec.modelType)', got '\(audit.modelType)'"
            )
        }
        guard !audit.tieWordEmbeddings else {
            throw .modelConfigurationInvalid(path: "config.json", reason: "marlin9b requires tie_word_embeddings=false (untied lm_head)")
        }
        return (decoded, audit)
    }

    private static func extractConfigAudit(
        from decoded: Qwen35TextConfiguration, json: [String: Any], fallbackJSON: [String: Any]
    ) -> Marlin9BConfigAudit {
        let fields = Dictionary(uniqueKeysWithValues: Mirror(reflecting: decoded).children.compactMap { child -> (String, Any)? in
            child.label.map { ($0, child.value) }
        })
        let modelType = (fields["modelType"] as? String) ?? (json["model_type"] as? String) ?? ""
        let tied = (fields["tieWordEmbeddings"] as? Bool) ?? (json["tie_word_embeddings"] as? Bool) ?? true
        return Marlin9BConfigAudit(
            modelType: modelType,
            hiddenSize: reflectedInt(fields, key: "hiddenSize", fallback: json["hidden_size"]),
            numHiddenLayers: reflectedInt(fields, key: "hiddenLayers", fallback: json["num_hidden_layers"]),
            vocabSize: reflectedInt(fields, key: "vocabularySize", fallback: json["vocab_size"]),
            maxPositionEmbeddings: reflectedInt(fields, key: "maxPositionEmbeddings", fallback: json["max_position_embeddings"]),
            mtpNumHiddenLayers: reflectedInt(fields, key: "mtpNumHiddenLayers", fallback: json["mtp_num_hidden_layers"]),
            intermediateSize: optionalInt(fields, key: "intermediateSize", json: json, fallback: fallbackJSON, jsonKey: "intermediate_size"),
            headDim: optionalInt(fields, key: "headDim", json: json, fallback: fallbackJSON, jsonKey: "head_dim"),
            numAttentionHeads: optionalInt(fields, key: "attentionHeads", json: json, fallback: fallbackJSON, jsonKey: "num_attention_heads"),
            numKeyValueHeads: optionalInt(fields, key: "kvHeads", json: json, fallback: fallbackJSON, jsonKey: "num_key_value_heads"),
            tieWordEmbeddings: tied
        )
    }

    private static func reflectedInt(_ fields: [String: Any], key: String, fallback: Any?) -> Int {
        (fields[key] as? Int) ?? (fallback as? Int) ?? 0
    }

    private static func optionalInt(
        _ fields: [String: Any], key: String, json: [String: Any], fallback: [String: Any], jsonKey: String
    ) -> Int? {
        (json[jsonKey] as? Int) ?? (fields[key] as? Int) ?? (fallback[jsonKey] as? Int)
    }

    public static func sanitizeAndVerifyUntied(
        model: Qwen35TextModel, rawWeights: [String: MLXArray]
    ) throws(BasaltError) -> (weights: [String: MLXArray], report: Marlin9BSanitizeReport) {
        let incomingMTP = rawWeights.keys.filter { $0.hasPrefix("mtp.") || $0.contains(".mtp.") }
        let sanitized = model.sanitize(weights: rawWeights)
        let remainingMTP = sanitized.keys.filter { $0.hasPrefix("mtp.") || $0.contains(".mtp.") }
        guard remainingMTP.isEmpty else {
            throw .weightsCorrupted(
                path: remainingMTP.sorted().first ?? "mtp",
                reason: "marlin9b sanitize failed to strip \(remainingMTP.count) mtp.* key(s)"
            )
        }
        guard let headWeight = sanitized["lm_head.weight"] else {
            throw .weightsCorrupted(path: "lm_head.weight", reason: "marlin9b untied sanitize dropped or missed lm_head.weight")
        }
        guard let embedWeight = sanitized["model.embed_tokens.weight"] ?? sanitized["embed_tokens.weight"] else {
            throw .weightsCorrupted(path: "model.embed_tokens.weight", reason: "marlin9b sanitize missed embed_tokens.weight")
        }
        let report = Marlin9BSanitizeReport(
            preservedLMHeadWeight: true, strippedMTPKeyCount: incomingMTP.count,
            remainingMTPKeyCount: 0, lmHeadShape: headWeight.shape, embedTokensShape: embedWeight.shape
        )
        return (sanitized, report)
    }
}

public struct MarlinVocabularyQuantizationSummary: Sendable, Equatable {
    public let embedPath: String
    public let embedBits: Int
    public let lmHeadPath: String?
    public let lmHeadBits: Int?
    public let groupSize: Int
}

public struct MarlinMACaQConversionRecipe: Sendable, Codable, Equatable {
    public var preset: MarlinModelPreset
    public var tieWordEmbeddings: Bool
    public var bodyBits, groupSize, hadamardBlock, embeddingBits: Int
    public var lmHeadBits: Int?
    public var alpha: Float
    public var pvTune: Bool

    public init(
        preset: MarlinModelPreset, tieWordEmbeddings: Bool, bodyBits: Int,
        groupSize: Int = 64, embeddingBits: Int, lmHeadBits: Int?
    ) {
        self.preset = preset; self.tieWordEmbeddings = tieWordEmbeddings
        self.bodyBits = bodyBits; self.groupSize = groupSize
        self.hadamardBlock = min(groupSize, 64); self.embeddingBits = embeddingBits
        self.lmHeadBits = lmHeadBits; self.alpha = 0.75; self.pvTune = false
    }

    public static func marlin4B(
        bodyBits: Int = 4, groupSize: Int = 64, embeddingBits: Int = 6, pvTune: Bool = false
    ) throws(BasaltError) -> MarlinMACaQConversionRecipe {
        var recipe = MarlinMACaQConversionRecipe(
            preset: .marlin4B, tieWordEmbeddings: true, bodyBits: bodyBits,
            groupSize: groupSize, embeddingBits: embeddingBits, lmHeadBits: nil
        )
        recipe.pvTune = pvTune
        return try recipe.validated()
    }

    public static func marlin9B(
        bodyBits: Int = 4, groupSize: Int = 64, embeddingBits: Int = 4, lmHeadBits: Int = 6, pvTune: Bool = false
    ) throws(BasaltError) -> MarlinMACaQConversionRecipe {
        var recipe = MarlinMACaQConversionRecipe(
            preset: .marlin9B, tieWordEmbeddings: false, bodyBits: bodyBits,
            groupSize: groupSize, embeddingBits: embeddingBits, lmHeadBits: lmHeadBits
        )
        recipe.pvTune = pvTune
        return try recipe.validated()
    }

    public func validated() throws(BasaltError) -> MarlinMACaQConversionRecipe {
        guard [3, 4].contains(bodyBits) else {
            throw .invalidRequestStructure(details: "marlin MACaQ bodyBits must be 3 or 4, got \(bodyBits)")
        }
        guard [32, 64, 128].contains(groupSize) else {
            throw .invalidRequestStructure(details: "marlin MACaQ groupSize must be 32, 64, or 128, got \(groupSize)")
        }
        guard [32, 64].contains(hadamardBlock) else {
            throw .invalidRequestStructure(details: "marlin MACaQ hadamardBlock must be 32 or 64, got \(hadamardBlock)")
        }
        guard [4, 6, 8].contains(embeddingBits) else {
            throw .invalidRequestStructure(details: "marlin MACaQ embeddingBits must be 4, 6, or 8, got \(embeddingBits)")
        }
        guard alpha.isFinite, (Float(0) ... Float(1)).contains(alpha) else {
            throw .invalidRequestStructure(details: "marlin MACaQ alpha must be finite in [0, 1], got \(alpha)")
        }
        if tieWordEmbeddings {
            guard lmHeadBits == nil else {
                throw .invalidRequestStructure(details: "marlin tied recipe must not specify untied lmHeadBits")
            }
            guard embeddingBits >= bodyBits else {
                throw .invalidRequestStructure(details: "marlin tied embeddingBits (\(embeddingBits)) must be >= bodyBits (\(bodyBits))")
            }
        } else {
            guard let headBits = lmHeadBits, [6, 8].contains(headBits), headBits >= bodyBits else {
                throw .invalidRequestStructure(details: "marlin untied recipe requires lmHeadBits in [6, 8] and >= bodyBits (\(bodyBits))")
            }
        }
        return self
    }

    public var target: QuantizationTarget { .macaqAffine(bits: bodyBits, groupSize: groupSize) }
    package var macaqTargetMode: MACaQTargetMode { .affine(bits: bodyBits, groupSize: groupSize) }

    package func macaqConfig() throws(BasaltError) -> MACaQConfig {
        let valid = try validated()
        var cfg = MACaQConfig()
        cfg.hadamardBlock = valid.hadamardBlock; cfg.groupSize = valid.groupSize; cfg.alpha = valid.alpha
        return cfg
    }

    public func conversionRequest(
        source: String, outputId: String, calibrationText: String? = nil
    ) throws(BasaltError) -> ModelConversionRequest {
        let valid = try validated()
        var request = ModelConversionRequest(source: source, outputId: outputId, target: valid.target, pvTune: valid.pvTune)
        request.hadamardBlock = valid.hadamardBlock; request.alpha = valid.alpha; request.calibrationText = calibrationText
        return request
    }

    public func perLayerQuantizationMap() throws(BasaltError) -> [String: BaseConfiguration.Quantization] {
        let valid = try validated()
        var map: [String: BaseConfiguration.Quantization] = [
            "model.embed_tokens": BaseConfiguration.Quantization(groupSize: valid.groupSize, bits: valid.embeddingBits, mode: .affine)
        ]
        if let headBits = valid.lmHeadBits {
            map["lm_head"] = BaseConfiguration.Quantization(groupSize: valid.groupSize, bits: headBits, mode: .affine)
        }
        return map
    }

    public func isBodyProjectionPath(_ path: String) -> Bool {
        MACaQRefiner.blockKey(path) != nil && !MACaQRefiner.isExcludedTargetPath(path)
    }
}

extension MarlinMACaQConversionRecipe {
    public func quantizeVocabularyModules(in root: Module) throws(BasaltError) -> MarlinVocabularyQuantizationSummary {
        let valid = try validated()
        let modules = root.namedModules()
        let embedPaths = ["language_model.model.embed_tokens", "model.embed_tokens", "embed_tokens"]
        let embedMatch = embedPaths.compactMap { key in modules.first { $0.0 == key && $0.1 is Embedding } }.first
            ?? modules.first { $0.0.split(separator: ".").last == "embed_tokens" && $0.1 is Embedding }
        guard let (embedPath, embedMod) = embedMatch, let embedding = embedMod as? Embedding else {
            throw .modelConfigurationInvalid(path: "embed_tokens", reason: "marlin recipe could not locate embed_tokens")
        }
        var updates: [(String, Module)] = []
        let embedBits = try quantizeEmbeddingModule(path: embedPath, embedding: embedding, valid: valid, updates: &updates)
        var headPathOut: String?
        var headBitsOut: Int?
        if let requiredHeadBits = valid.lmHeadBits {
            let slots = try Marlin9BProjectionBridge.resolveUntiedSlots(in: root)
            headPathOut = slots.lmHeadPath
            headBitsOut = try quantizeHeadModule(
                path: slots.lmHeadPath, head: slots.lmHead, requiredBits: requiredHeadBits,
                groupSize: valid.groupSize, updates: &updates
            )
        }
        if !updates.isEmpty {
            root.update(modules: ModuleChildren.unflattened(updates))
            root.invalidateCompiledTraces()
            for (_, mod) in updates { eval(mod) }
        }
        return MarlinVocabularyQuantizationSummary(
            embedPath: embedPath, embedBits: embedBits,
            lmHeadPath: headPathOut, lmHeadBits: headBitsOut, groupSize: valid.groupSize
        )
    }

    private func quantizeEmbeddingModule(
        path: String, embedding: Embedding, valid: MarlinMACaQConversionRecipe, updates: inout [(String, Module)]
    ) throws(BasaltError) -> Int {
        if let existing = embedding as? QuantizedEmbedding {
            guard existing.bits >= valid.embeddingBits else {
                throw .modelConfigurationInvalid(path: path, reason: "existing embed_tokens is \(existing.bits)-bit, below \(valid.embeddingBits)-bit")
            }
            return existing.bits
        }
        let cols = embedding.shape.1
        guard cols > 0, cols.isMultiple(of: valid.groupSize) else {
            throw .modelConfigurationInvalid(path: path, reason: "embed_tokens width \(cols) is not divisible by groupSize \(valid.groupSize)")
        }
        updates.append((path, QuantizedEmbedding(embedding, groupSize: valid.groupSize, bits: valid.embeddingBits, mode: .affine)))
        return valid.embeddingBits
    }

    private func quantizeHeadModule(
        path: String, head: Linear, requiredBits: Int, groupSize: Int, updates: inout [(String, Module)]
    ) throws(BasaltError) -> Int {
        if let existing = head as? QuantizedLinear {
            guard existing.bits >= requiredBits else {
                throw .modelConfigurationInvalid(path: path, reason: "existing untied lm_head is \(existing.bits)-bit, below \(requiredBits)-bit")
            }
            return existing.bits
        }
        let cols = head.shape.1
        guard cols > 0, cols.isMultiple(of: groupSize) else {
            throw .modelConfigurationInvalid(path: path, reason: "untied lm_head width \(cols) is not divisible by groupSize \(groupSize)")
        }
        updates.append((path, QuantizedLinear(head, groupSize: groupSize, bits: requiredBits, mode: .affine)))
        return requiredBits
    }
}

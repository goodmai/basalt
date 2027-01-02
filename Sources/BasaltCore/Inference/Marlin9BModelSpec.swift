import Foundation

public enum Marlin9BQuantProfile: String, Sendable, Codable, Equatable, CaseIterable, Hashable {
    case ggufQ4KM = "gguf_q4_k_m"
    case ggufQ6K = "gguf_q6_k"
    case macaq3Bit = "macaq_3bit_g64"
    case macaq4Bit = "macaq_4bit_g64"
    case denseBF16 = "dense_bf16"

    public var target: QuantizationTarget {
        switch self {
        case .ggufQ4KM: .ggufKQuant(.q4_k_m)
        case .ggufQ6K: .ggufKQuant(.q6_k)
        case .macaq3Bit: .macaqAffine(bits: 3, groupSize: 64)
        case .macaq4Bit: .macaqAffine(bits: 4, groupSize: 64)
        case .denseBF16: .denseBF16
        }
    }

    public var bodyBits: Int {
        switch self {
        case .ggufQ4KM, .macaq4Bit: 4
        case .ggufQ6K: 6
        case .macaq3Bit: 3
        case .denseBF16: 16
        }
    }

    public var lmHeadBits: Int { self == .denseBF16 ? 16 : 6 }

    public var embeddingBits: Int {
        switch self {
        case .ggufQ4KM, .macaq3Bit, .macaq4Bit: 4
        case .ggufQ6K: 6
        case .denseBF16: 16
        }
    }

    public var groupSize: Int {
        switch self {
        case .macaq3Bit, .macaq4Bit: 64
        case .ggufQ4KM, .ggufQ6K: 256
        case .denseBF16: 0
        }
    }

    public var officialGGUFFilename: String? {
        switch self {
        case .ggufQ4KM: Marlin9BCheckpointSpec.officialQ4KMFilename
        case .ggufQ6K: Marlin9BCheckpointSpec.officialQ6KFilename
        case .macaq3Bit, .macaq4Bit, .denseBF16: nil
        }
    }

    public var estimatedWeightBytes: Int64 {
        switch self {
        case .ggufQ4KM: Marlin9BCheckpointSpec.officialQ4KMBytes
        case .ggufQ6K: Marlin9BCheckpointSpec.officialQ6KBytes
        case .macaq3Bit:
            (try? Marlin9BCheckpointSpec.estimatedMACaQBytes(bodyBits: 3, lmHeadBits: 6, embeddingBits: 4, groupSize: 64))
                ?? 4_450_000_000
        case .macaq4Bit:
            (try? Marlin9BCheckpointSpec.estimatedMACaQBytes(bodyBits: 4, lmHeadBits: 6, embeddingBits: 4, groupSize: 64))
                ?? 5_310_000_000
        case .denseBF16: Marlin9BCheckpointSpec.denseBF16Bytes
        }
    }
}

public enum Marlin9BWorkloadMode: String, Sendable, Codable, Equatable, CaseIterable {
    case dropIn = "drop_in"
    case loopedReasoning = "looped_reasoning"
}

public struct Marlin9BRAMFitReport: Sendable, Codable, Equatable {
    public let unifiedMemoryGB: Int
    public let metalWorkingSetLimitBytes: Int64
    public let profile: Marlin9BQuantProfile
    public let contextTokens, loops, virtualSlots: Int
    public let weightBytes, fixedSSMStateBytes, kvCacheBytes, loopScratchBytes: Int64
    public let runtimeOverheadBytes, totalResidentBytes, headroomBytes: Int64
    public let fitLevel: FitLevel

    public var fitsResident: Bool { fitLevel.fitsResident }
}

public struct Marlin9BExecutionRecommendation: Sendable, Codable, Equatable {
    public let profile: Marlin9BQuantProfile
    public let config: MarlinLoopedMemoryConfig
    public let fitLevel: FitLevel
    public let estimatedResidentBytes, headroomBytes: Int64
    public let supportsLoopedMemory: Bool
    public let maxRecommendedLoops: Int
    public let rationale: String
}

public enum Marlin9BCheckpointSpec: Sendable {
    public static let repoID = "SimeronAI/Marlin-9B"
    public static let upstreamRevision = "b745e56cf44f96511c66f46f1d374840a2a1f3e8"
    public static let license = "Apache-2.0"
    public static let releaseDate = "2026-12-30"
    public static let modelType = "qwen3_5_text"
    public static let architecture = "Qwen3_5ForCausalLM"

    public static let hiddenSize = 4096
    public static let numHiddenLayers = 32
    public static let linearAttentionLayers = 24
    public static let fullAttentionLayers = 8
    public static let fullAttentionInterval = 4
    public static let intermediateSize = 12_288
    public static let headDim = 256
    public static let numAttentionHeads = 16
    public static let numKeyValueHeads = 4
    public static let linearNumKeyHeads = 16
    public static let linearNumValueHeads = 32
    public static let linearKeyHeadDim = 128
    public static let linearValueHeadDim = 128
    public static let linearConvKernelDim = 4
    public static let vocabSize = 248_320
    public static let maxPositionEmbeddings = 262_144
    public static let mtpNumHiddenLayers = 1
    public static let tieWordEmbeddings = false
    public static let eosTokenID = 248_044
    public static let rmsNormEps: Double = 1e-6
    public static let ropeTheta: Double = 10_000_000.0
    public static let partialRotaryFactor: Double = 0.25

    public static let boundedThinkingBudget = 512
    public static let dropInLoopCount = 1
    public static let minRecommendedLoops = 2
    public static let maxRecommendedLoops = 8

    public static let officialQ4KMFilename = "Marlin-9B-Q4_K_M.gguf"
    public static let officialQ6KFilename = "Marlin-9B-Q6_K.gguf"
    public static let officialQ4KMBytes: Int64 = 5_300_000_000
    public static let officialQ6KBytes: Int64 = 7_300_000_000

    public static let dropInGPQAAccuracy: Double = 62.1
    public static let dropInHumanEvalAccuracy: Double = 90.8
    public static let dropInGSM8KAccuracy: Double = 93.2

    public static let embedTokenParameters: Int64 = Int64(vocabSize) * Int64(hiddenSize)
    public static let lmHeadParameters: Int64 = Int64(vocabSize) * Int64(hiddenSize)
    public static let mlpParameters: Int64 = Int64(numHiddenLayers) * 3 * Int64(hiddenSize) * Int64(intermediateSize)
    public static let fullAttentionParameters: Int64 = Int64(fullAttentionLayers) * Int64(hiddenSize) * Int64(
        (2 * numAttentionHeads + 2 * numKeyValueHeads) * headDim + numAttentionHeads * headDim
    )
    public static let linearAttentionParameters: Int64 = Int64(linearAttentionLayers) * Int64(hiddenSize) * Int64(
        2 * linearNumKeyHeads * linearKeyHeadDim + 3 * linearNumValueHeads * linearValueHeadDim + 2 * linearNumValueHeads
    )
    public static let bodyParameters: Int64 = mlpParameters + fullAttentionParameters + linearAttentionParameters
    public static let totalParameters: Int64 = bodyParameters + embedTokenParameters + lmHeadParameters
    public static let denseBF16Bytes: Int64 = totalParameters * 2
    public static let fullFP32HeadBytes: Int64 = lmHeadParameters * 4

    public static let linearConvChannels = 2 * linearNumKeyHeads * linearKeyHeadDim + linearNumValueHeads * linearValueHeadDim
    public static let fixedSSMStateBytes: Int64 = Int64(linearAttentionLayers) * (
        Int64(linearConvKernelDim - 1) * Int64(linearConvChannels) * 2
            + Int64(linearNumValueHeads * linearKeyHeadDim * linearValueHeadDim) * 4
    )
    public static let kvBytesPerToken: Int64 = Int64(2 * fullAttentionLayers * numKeyValueHeads * headDim * 2)
    public static let baseRuntimeOverheadBytes: Int64 = 512 * 1_048_576

    public static var layerTypes: [String] {
        (0 ..< numHiddenLayers).map { ($0 + 1).isMultiple(of: fullAttentionInterval) ? "full_attention" : "linear_attention" }
    }

    public static var canonicalConfigJSON: String {
        """
        {"architectures":["Qwen3_5ForCausalLM"],"model_type":"qwen3_5_text","hidden_size":4096,"num_hidden_layers":32,
         "intermediate_size":12288,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":256,
         "linear_num_value_heads":32,"linear_num_key_heads":16,"linear_key_head_dim":128,"linear_value_head_dim":128,
         "linear_conv_kernel_dim":4,"full_attention_interval":4,"vocab_size":248320,"max_position_embeddings":262144,
         "mtp_num_hidden_layers":1,"tie_word_embeddings":false,"eos_token_id":248044,"rms_norm_eps":1e-6,
         "rope_parameters":{"rope_type":"default","rope_theta":10000000.0,"partial_rotary_factor":0.25,"mrope_section":[11,11,10]}}
        """
    }
}

extension Marlin9BCheckpointSpec {
    private static func saturatingAdd(_ values: [Int64]) -> Int64 {
        var total: Int64 = 0
        for value in values {
            let (next, overflow) = total.addingReportingOverflow(value)
            total = overflow ? .max : next
        }
        return total
    }

    public static func estimatedAffineTensorBytes(elements: Int64, bits: Int, groupSize: Int) throws(BasaltError) -> Int64 {
        guard elements > 0 else {
            throw .invalidRequestStructure(details: "marlin9b affine estimate requires positive elements, got \(elements)")
        }
        guard [2, 3, 4, 5, 6, 8].contains(bits) else {
            throw .invalidRequestStructure(details: "marlin9b affine bits must be in [2,3,4,5,6,8], got \(bits)")
        }
        guard [32, 64, 128].contains(groupSize) else {
            throw .invalidRequestStructure(details: "marlin9b groupSize must be 32, 64, or 128, got \(groupSize)")
        }
        let bpw = Double(bits) + 32.0 / Double(groupSize)
        let bytesDouble = (Double(elements) * bpw / 8.0).rounded(.up)
        guard bytesDouble.isFinite, let bytes = Int64(exactly: bytesDouble), bytes > 0 else {
            throw .invalidRequestStructure(details: "marlin9b affine byte estimate overflowed")
        }
        return bytes
    }

    public static func estimatedMACaQBytes(
        bodyBits: Int, lmHeadBits: Int = 6, embeddingBits: Int = 4, groupSize: Int = 64
    ) throws(BasaltError) -> Int64 {
        guard [3, 4].contains(bodyBits) else {
            throw .invalidRequestStructure(details: "marlin9b MACaQ bodyBits must be 3 or 4, got \(bodyBits)")
        }
        guard [6, 8].contains(lmHeadBits) else {
            throw .invalidRequestStructure(details: "marlin9b untied lmHeadBits must be 6 or 8, got \(lmHeadBits)")
        }
        guard [4, 6, 8].contains(embeddingBits) else {
            throw .invalidRequestStructure(details: "marlin9b embeddingBits must be 4, 6, or 8, got \(embeddingBits)")
        }
        let bodyBase = try estimatedAffineTensorBytes(elements: bodyParameters, bits: bodyBits, groupSize: groupSize)
        let preScaleBytes = Int64(numHiddenLayers) * Int64(hiddenSize * 8 + intermediateSize * 2) * 2
        let headBytes = try estimatedAffineTensorBytes(elements: lmHeadParameters, bits: lmHeadBits, groupSize: groupSize)
        let embedBytes = try estimatedAffineTensorBytes(elements: embedTokenParameters, bits: embeddingBits, groupSize: groupSize)
        return saturatingAdd([bodyBase, preScaleBytes, headBytes, embedBytes])
    }

    public static func evaluateRAMFit(
        unifiedMemoryGB: Int, profile: Marlin9BQuantProfile,
        contextTokens: Int = 8_192, loops: Int = 1, virtualSlots: Int = MarlinModelPreset.defaultVirtualSlots
    ) throws(BasaltError) -> Marlin9BRAMFitReport {
        guard (1 ... 2_048).contains(unifiedMemoryGB) else {
            throw .invalidRequestStructure(details: "marlin9b unifiedMemoryGB must be in 1...2048, got \(unifiedMemoryGB)")
        }
        guard (1 ... maxPositionEmbeddings).contains(contextTokens) else {
            throw .invalidRequestStructure(details: "marlin9b contextTokens must be in 1...\(maxPositionEmbeddings), got \(contextTokens)")
        }
        _ = try MarlinLoopedMemoryConfig(loops: loops, virtualSlots: virtualSlots).validated()
        let limit = Int64((Double(unifiedMemoryGB) * 1_073_741_824.0 * 0.75).rounded(.towardZero))
        let weightBytes = profile.estimatedWeightBytes
        let extraTokens = loops > 1 ? virtualSlots : 0
        let kvCacheBytes = Int64(contextTokens + extraTokens) * kvBytesPerToken
        let loopScratchBytes: Int64 = loops > 1
            ? Int64(virtualSlots) * Int64(vocabSize) * 4 + Int64(contextTokens + virtualSlots) * Int64(hiddenSize) * 2
            : 0
        let total = saturatingAdd([weightBytes, fixedSSMStateBytes, kvCacheBytes, loopScratchBytes, baseRuntimeOverheadBytes])
        return Marlin9BRAMFitReport(
            unifiedMemoryGB: unifiedMemoryGB, metalWorkingSetLimitBytes: limit, profile: profile,
            contextTokens: contextTokens, loops: loops, virtualSlots: extraTokens,
            weightBytes: weightBytes, fixedSSMStateBytes: fixedSSMStateBytes, kvCacheBytes: kvCacheBytes,
            loopScratchBytes: loopScratchBytes, runtimeOverheadBytes: baseRuntimeOverheadBytes,
            totalResidentBytes: total, headroomBytes: limit - total,
            fitLevel: classifyFitLevel(total: total, limit: limit)
        )
    }

    private static func classifyFitLevel(total: Int64, limit: Int64) -> FitLevel {
        guard limit > 0, total <= limit else { return .tooTight }
        let utilization = Double(total) / Double(limit)
        if utilization <= 0.65 { return .perfect }
        if utilization <= 0.85 { return .good }
        return .marginal
    }
}

extension Marlin9BCheckpointSpec {
    private static func preferredProfiles(for unifiedMemoryGB: Int) -> [Marlin9BQuantProfile] {
        if unifiedMemoryGB >= 36 { return [.ggufQ6K, .macaq4Bit, .ggufQ4KM, .macaq3Bit] }
        if unifiedMemoryGB >= 24 { return [.macaq4Bit, .ggufQ4KM, .ggufQ6K, .macaq3Bit] }
        return [.macaq3Bit, .ggufQ4KM, .macaq4Bit]
    }

    private static func targetLoopCount(for unifiedMemoryGB: Int, workload: Marlin9BWorkloadMode) -> Int {
        guard workload == .loopedReasoning else { return dropInLoopCount }
        if unifiedMemoryGB >= 36 { return 8 }
        if unifiedMemoryGB >= 24 { return 4 }
        return 2
    }

    public static func recommend(
        unifiedMemoryGB: Int, contextTokens: Int = 8_192, workload: Marlin9BWorkloadMode = .loopedReasoning
    ) throws(BasaltError) -> Marlin9BExecutionRecommendation {
        let targetLoops = targetLoopCount(for: unifiedMemoryGB, workload: workload)
        var chosen: Marlin9BRAMFitReport?
        for candidate in preferredProfiles(for: unifiedMemoryGB) {
            let report = try evaluateRAMFit(
                unifiedMemoryGB: unifiedMemoryGB, profile: candidate, contextTokens: contextTokens, loops: targetLoops
            )
            if report.fitsResident { chosen = report; break }
        }
        let finalReport: Marlin9BRAMFitReport
        if let chosen {
            finalReport = chosen
        } else {
            finalReport = try evaluateRAMFit(
                unifiedMemoryGB: unifiedMemoryGB, profile: .macaq3Bit, contextTokens: contextTokens, loops: dropInLoopCount
            )
        }
        let loops = finalReport.fitsResident ? finalReport.loops : dropInLoopCount
        let maxLoops = finalReport.fitsResident ? (unifiedMemoryGB >= 24 ? maxRecommendedLoops : 4) : dropInLoopCount
        let cfg = MarlinLoopedMemoryConfig(
            loops: loops, virtualSlots: MarlinModelPreset.defaultVirtualSlots,
            softDecode: MarlinSoftDecodeOptions(), bosCount: 1, boundedThinkingBudget: boundedThinkingBudget
        )
        let rationale = loops > 1
            ? "\(finalReport.profile.rawValue) fits \(unifiedMemoryGB) GB UMA (\(finalReport.fitLevel.rawValue)) with k=\(loops) looped KV memory and B=\(boundedThinkingBudget)"
            : "\(finalReport.profile.rawValue) drop-in k=1 mode on \(unifiedMemoryGB) GB UMA (\(finalReport.fitLevel.rawValue))"
        return Marlin9BExecutionRecommendation(
            profile: finalReport.profile, config: cfg, fitLevel: finalReport.fitLevel,
            estimatedResidentBytes: finalReport.totalResidentBytes, headroomBytes: finalReport.headroomBytes,
            supportsLoopedMemory: finalReport.fitsResident && maxLoops >= minRecommendedLoops,
            maxRecommendedLoops: maxLoops, rationale: rationale
        )
    }
}

extension MarlinModelPreset {
    public var usesUntiedLMHead: Bool { !tieWordEmbeddings }
    public var effectiveTieWordEmbeddings: Bool { tieWordEmbeddings }
    public var pinnedUpstreamRevision: String { self == .marlin9B ? Marlin9BCheckpointSpec.upstreamRevision : Self.upstreamRevision }
}

public struct MarlinAffineMatrixShape: Sendable, Equatable {
    public let rows, cols, bits, groupSize: Int

    public init(rows: Int, cols: Int, bits: Int, groupSize: Int) {
        self.rows = rows; self.cols = cols; self.bits = bits; self.groupSize = groupSize
    }
}

public struct MarlinAffineQuantizedMatrixCPU: Sendable, Equatable {
    public let rows, cols, bits, groupSize, packedCols, groupsPerRow: Int
    public let packedWeights: [UInt32]
    public let scales: [Float]
    public let biases, linearBias: [Float]?

    public init(
        shape: MarlinAffineMatrixShape, packedWeights: [UInt32], scales: [Float],
        biases: [Float]?, linearBias: [Float]? = nil
    ) throws(BasaltError) {
        guard shape.rows > 0, shape.cols > 0 else {
            throw .invalidRequestStructure(details: "marlin cpu matrix requires positive rows/cols, got \(shape.rows)x\(shape.cols)")
        }
        guard [2, 3, 4, 6, 8].contains(shape.bits) else {
            throw .invalidRequestStructure(details: "marlin cpu affine bits must be in [2,3,4,6,8], got \(shape.bits)")
        }
        guard [32, 64, 128].contains(shape.groupSize), shape.cols.isMultiple(of: shape.groupSize) else {
            throw .invalidRequestStructure(details: "marlin cpu cols \(shape.cols) must be divisible by groupSize \(shape.groupSize)")
        }
        let (rowBits, bitsOverflow) = shape.cols.multipliedReportingOverflow(by: shape.bits)
        guard !bitsOverflow, rowBits.isMultiple(of: 32) else {
            throw .invalidRequestStructure(details: "marlin cpu cols*bits must be a valid multiple of 32")
        }
        let packedCols = rowBits / 32
        let groupsPerRow = shape.cols / shape.groupSize
        let (expectedPacked, pOv) = shape.rows.multipliedReportingOverflow(by: packedCols)
        let (expectedGroups, gOv) = shape.rows.multipliedReportingOverflow(by: groupsPerRow)
        guard !pOv, !gOv, packedWeights.count == expectedPacked, scales.count == expectedGroups else {
            throw .invalidRequestStructure(details: "marlin cpu packedWeights or scales length mismatch")
        }
        if let biases, biases.count != expectedGroups {
            throw .invalidRequestStructure(details: "marlin cpu biases length \(biases.count) != \(expectedGroups)")
        }
        if let linearBias, linearBias.count != shape.rows {
            throw .invalidRequestStructure(details: "marlin cpu linearBias length \(linearBias.count) != \(shape.rows)")
        }
        self.rows = shape.rows; self.cols = shape.cols; self.bits = shape.bits; self.groupSize = shape.groupSize
        self.packedCols = packedCols; self.groupsPerRow = groupsPerRow
        self.packedWeights = packedWeights; self.scales = scales; self.biases = biases; self.linearBias = linearBias
    }

    public func dequantizeRow(_ row: Int) throws(BasaltError) -> [Float] {
        guard (0 ..< rows).contains(row) else {
            throw .invalidRequestStructure(details: "marlin cpu row \(row) out of bounds 0..<\(rows)")
        }
        let packBase = row * packedCols
        let groupBase = row * groupsPerRow
        let mask: UInt32 = (UInt32(1) << UInt32(bits)) - 1
        var out = [Float](repeating: 0, count: cols)
        for c in 0 ..< cols {
            let bitPos = c * bits
            let wordOffset = bitPos / 32
            let shift = bitPos % 32
            let lo = packedWeights[packBase + wordOffset] >> UInt32(shift)
            let code: UInt32 = shift + bits <= 32
                ? (lo & mask)
                : ((lo | (packedWeights[packBase + wordOffset + 1] << UInt32(32 - shift))) & mask)
            let groupIdx = groupBase + (c / groupSize)
            out[c] = Float(code) * scales[groupIdx] + (biases?[groupIdx] ?? 0)
        }
        return out
    }

    public func dequantizeAll() throws(BasaltError) -> [[Float]] {
        var matrix: [[Float]] = []
        matrix.reserveCapacity(rows)
        for row in 0 ..< rows { matrix.append(try dequantizeRow(row)) }
        return matrix
    }

    public func referenceEmbeddingRMS(eps: Float = 1e-12) throws(BasaltError) -> Float {
        guard eps.isFinite, eps > 0 else {
            throw .invalidRequestStructure(details: "marlin cpu eps must be finite and > 0")
        }
        var rmsSum: Double = 0
        for row in 0 ..< rows {
            let values = try dequantizeRow(row)
            var sqSum: Double = 0
            for v in values { sqSum += Double(v) * Double(v) }
            rmsSum += sqrt(max(sqSum / Double(cols), Double(eps)))
        }
        return Float(rmsSum / Double(rows))
    }
}

public enum MarlinUntiedProjectionCPU: Sendable {
    public static func softDecodeTopK(
        hidden: [[Float]], outputHead: MarlinAffineQuantizedMatrixCPU,
        inputEmbeddings: MarlinAffineQuantizedMatrixCPU, options: MarlinSoftDecodeOptions = MarlinSoftDecodeOptions()
    ) throws(BasaltError) -> [[Float]] {
        let valid = try options.validated()
        guard !hidden.isEmpty, outputHead.rows == inputEmbeddings.rows, outputHead.cols == inputEmbeddings.cols else {
            throw .invalidRequestStructure(details: "marlin cpu untied projection shape mismatch")
        }
        let (vocab, dim) = (outputHead.rows, outputHead.cols)
        for row in hidden where row.count != dim {
            throw .invalidRequestStructure(details: "marlin cpu hidden row width \(row.count) != \(dim)")
        }
        let refRMS: Double?
        if valid.matchEmbeddingRMS {
            if let explicitRMS = valid.referenceRMS {
                refRMS = Double(explicitRMS)
            } else {
                refRMS = Double(try inputEmbeddings.referenceEmbeddingRMS(eps: valid.eps))
            }
        } else {
            refRMS = nil
        }
        var logitsByPos = Array(repeating: [Float](repeating: 0, count: vocab), count: hidden.count)
        for v in 0 ..< vocab {
            let headRow = try outputHead.dequantizeRow(v)
            let biasTerm = Double(outputHead.linearBias?[v] ?? 0)
            for pos in 0 ..< hidden.count {
                var dot = biasTerm
                for d in 0 ..< dim { dot += Double(hidden[pos][d]) * Double(headRow[d]) }
                logitsByPos[pos][v] = Float(dot)
            }
        }
        var outputs: [[Float]] = []
        outputs.reserveCapacity(hidden.count)
        for logits in logitsByPos {
            outputs.append(try softDecodeQuantizedRow(logits: logits, inputEmbeddings: inputEmbeddings, options: valid, refRMS: refRMS))
        }
        return outputs
    }

    public static func softDecodeTopK(
        hidden: [[Float]], outputWeights: [[Float]], outputBias: [Float]? = nil,
        inputEmbeddings: [[Float]], options: MarlinSoftDecodeOptions = MarlinSoftDecodeOptions()
    ) throws(BasaltError) -> [[Float]] {
        let valid = try options.validated()
        guard !hidden.isEmpty, !outputWeights.isEmpty, outputWeights.count == inputEmbeddings.count,
              let dim = outputWeights.first?.count, dim > 0 else {
            throw .invalidRequestStructure(details: "marlin cpu dense untied projection shape mismatch")
        }
        if let outputBias, outputBias.count != outputWeights.count {
            throw .invalidRequestStructure(details: "marlin cpu outputBias length mismatch")
        }
        var out: [[Float]] = []
        out.reserveCapacity(hidden.count)
        for vec in hidden {
            guard vec.count == dim else {
                throw .invalidRequestStructure(details: "marlin cpu hidden row width \(vec.count) != \(dim)")
            }
            var logits = [Float](repeating: 0, count: outputWeights.count)
            for v in 0 ..< outputWeights.count {
                let row = outputWeights[v]
                guard row.count == dim else {
                    throw .invalidRequestStructure(details: "marlin cpu outputWeights row \(v) width mismatch")
                }
                var dot = Double(outputBias?[v] ?? 0)
                for d in 0 ..< dim { dot += Double(vec[d]) * Double(row[d]) }
                logits[v] = Float(dot)
            }
            out.append(try MarlinModelPreset.cpuSoftDecodeTopK(logits: logits, inputEmbeddings: inputEmbeddings, options: valid))
        }
        return out
    }

    private static func softDecodeQuantizedRow(
        logits: [Float], inputEmbeddings: MarlinAffineQuantizedMatrixCPU, options: MarlinSoftDecodeOptions, refRMS: Double?
    ) throws(BasaltError) -> [Float] {
        let (vocab, dim) = (logits.count, inputEmbeddings.cols)
        guard logits.allSatisfy(\.isFinite) else {
            throw .nonFiniteLogits
        }
        let kEff = min(options.topK, vocab)
        let ranked = (0 ..< vocab).sorted { logits[$0] != logits[$1] ? logits[$0] > logits[$1] : $0 < $1 }
        let topIdx = Array(ranked.prefix(kEff))
        let invTau = 1.0 / Double(options.temperature)
        var maxScaled = -Double.infinity
        for idx in topIdx { maxScaled = max(maxScaled, Double(logits[idx]) * invTau) }
        var weights: [Double] = []
        weights.reserveCapacity(kEff)
        var weightSum: Double = 0
        for idx in topIdx {
            let w = exp(Double(logits[idx]) * invTau - maxScaled)
            weights.append(w)
            weightSum += w
        }
        guard weightSum.isFinite, weightSum > 0 else {
            throw .nonFiniteLogits
        }
        var z = [Double](repeating: 0, count: dim)
        for (pos, idx) in topIdx.enumerated() {
            let prob = weights[pos] / weightSum
            let embRow = try inputEmbeddings.dequantizeRow(idx)
            for d in 0 ..< dim { z[d] += prob * Double(embRow[d]) }
        }
        guard z.allSatisfy(\.isFinite) else {
            throw .nonFiniteLogits
        }
        if let refRMS {
            let meanSq = z.reduce(0.0) { $0 + $1 * $1 } / Double(dim)
            let scale = refRMS / sqrt(max(meanSq, Double(options.eps)))
            for d in 0 ..< dim { z[d] *= scale }
        }
        return z.map { Float($0) }
    }
}

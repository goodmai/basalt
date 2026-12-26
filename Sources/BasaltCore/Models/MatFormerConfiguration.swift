import Foundation

public enum MatFormerGranularity: Codable, Equatable, Hashable, Sendable {
    case small
    case medium
    case large
    case extraLarge
    case custom(widthRatio: Double, ffnRatio: Double, depthRatio: Double)

    public var label: String {
        switch self {
        case .small: "S"
        case .medium: "M"
        case .large: "L"
        case .extraLarge: "XL"
        case .custom(let w, let f, let d):
            String(format: "custom:%.3f,%.3f,%.3f", w, f, d)
        }
    }

    public static func parse(_ raw: String) throws(BasaltError) -> MatFormerGranularity {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw .invalidRequestStructure(details: "MatFormer granularity cannot be empty.")
        }
        switch trimmed.lowercased() {
        case "s", "small":
            return .small
        case "m", "medium", "med":
            return .medium
        case "l", "large":
            return .large
        case "xl", "extralarge", "extra_large", "extra-large":
            return .extraLarge
        default:
            return try parseCustom(trimmed)
        }
    }

    private static func parseCustom(_ trimmed: String) throws(BasaltError) -> MatFormerGranularity {
        let payload: String
        if let prefix = trimmed.range(of: "custom:", options: [.anchored, .caseInsensitive]) {
            payload = String(trimmed[prefix.upperBound...])
        } else {
            payload = trimmed
        }
        let parts = payload.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        guard parts.count == 3,
              let w = Double(parts[0]),
              let f = Double(parts[1]),
              let d = Double(parts[2])
        else {
            throw .invalidRequestStructure(
                details: "Unsupported MatFormer granularity '\(trimmed)'. Expected S, M, L, XL, or custom:w,f,d."
            )
        }
        let candidate = MatFormerGranularity.custom(widthRatio: w, ffnRatio: f, depthRatio: d)
        _ = try candidate.validatedCustomRatios()
        return candidate
    }

    package func validatedCustomRatios() throws(BasaltError) -> (width: Double, ffn: Double, depth: Double) {
        switch self {
        case .small:
            return (0.25, 0.25, 0.25)
        case .medium:
            return (0.5, 0.5, 0.5)
        case .large, .extraLarge:
            return (1.0, 1.0, 1.0)
        case .custom(let w, let f, let d):
            let ok = w.isFinite && f.isFinite && d.isFinite
                && w > 0 && w <= 1.0
                && f > 0 && f <= 1.0
                && d > 0 && d <= 1.0
            guard ok else {
                throw .invalidRequestStructure(
                    details: "Custom MatFormer ratios must be finite and in (0, 1], got (\(w), \(f), \(d))."
                )
            }
            return (w, f, d)
        }
    }
}

public struct MatFormerConfiguration: Codable, Equatable, Sendable {
    public static let supportedModelTypes: [String] = [
        "matformer",
        "elastic",
        "matryoshka",
        "hourglass_matryoshka",
    ]

    public static let supportedArchitectures: [String] = [
        "MatFormerForCausalLM",
        "ExtractedMatFormerForCausalLM",
        "ElasticForCausalLM",
    ]

    public var modelType: String = "matformer"
    public var architectures: [String]? = ["MatFormerForCausalLM"]
    public var hiddenSize: Int = 512
    public var numHiddenLayers: Int = 8
    public var intermediateSize: Int = 1024
    public var numAttentionHeads: Int = 8
    public var numKeyValueHeads: Int = 4
    public var headDim: Int?
    public var vocabSize: Int = 32_000
    public var rmsNormEps: Float = 1e-5
    public var ropeTheta: Float = 10_000.0
    public var tieWordEmbeddings: Bool = false
    public var attentionBias: Bool = false
    public var mlpBias: Bool = false
    public var matformerFactors: [Double]?
    public var matformerSpecs: [String: MatFormerTierSpec]?
    public var granularity: String?

    private struct RopeParameters: Decodable {
        let ropeTheta: Float?
        enum CodingKeys: String, CodingKey {
            case ropeTheta = "rope_theta"
        }
    }

    private enum ExtraDecodeKeys: String, CodingKey {
        case ropeParameters = "rope_parameters"
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case architectures
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case vocabSize = "vocab_size"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case mlpBias = "mlp_bias"
        case matformerFactors = "matformer_factors"
        case matformerSpecs = "matformer_specs"
        case granularity
    }

    public init(_ configure: (inout Self) -> Void = { _ in }) {
        configure(&self)
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let extra = try decoder.container(keyedBy: ExtraDecodeKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "matformer"
        architectures = try c.decodeIfPresent([String].self, forKey: .architectures)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numAttentionHeads
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim)
        vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
        let nestedTheta = try extra.decodeIfPresent(RopeParameters.self, forKey: .ropeParameters)?.ropeTheta
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? nestedTheta ?? 10_000.0
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        mlpBias = try c.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false
        matformerFactors = try c.decodeIfPresent([Double].self, forKey: .matformerFactors)
        matformerSpecs = try c.decodeIfPresent([String: MatFormerTierSpec].self, forKey: .matformerSpecs)
        granularity = try c.decodeIfPresent(String.self, forKey: .granularity)
    }

    public var resolvedHeadDim: Int {
        if let headDim, headDim > 0 { return headDim }
        return numAttentionHeads > 0 ? hiddenSize / numAttentionHeads : 0
    }

    public var dimensions: MatryoshkaModelDimensions {
        MatryoshkaModelDimensions(
            hiddenSize: hiddenSize,
            heads: numAttentionHeads,
            kvHeads: numKeyValueHeads,
            headDim: resolvedHeadDim,
            intermediateSize: intermediateSize,
            layerCount: numHiddenLayers
        )
    }

    public var defaultGranularity: MatFormerGranularity {
        if let granularity, let parsed = try? MatFormerGranularity.parse(granularity) {
            return parsed
        }
        return hasExtraLargeTierSpec ? .extraLarge : .large
    }

    public func validated() throws(BasaltError) -> Self {
        let hDim = resolvedHeadDim
        guard hiddenSize >= 1, numHiddenLayers >= 1, intermediateSize >= 1, vocabSize >= 1 else {
            throw .modelConfigurationInvalid(path: "matformer", reason: "Model dimensions must be positive.")
        }
        guard numAttentionHeads >= 1, numKeyValueHeads >= 1, numAttentionHeads % numKeyValueHeads == 0 else {
            throw .modelConfigurationInvalid(
                path: "matformer",
                reason: "num_attention_heads (\(numAttentionHeads)) must be divisible by num_key_value_heads (\(numKeyValueHeads))."
            )
        }
        guard hDim >= 1 else {
            throw .modelConfigurationInvalid(path: "matformer", reason: "head_dim must be positive.")
        }
        guard rmsNormEps.isFinite, rmsNormEps > 0, ropeTheta.isFinite, ropeTheta > 0 else {
            throw .modelConfigurationInvalid(path: "matformer", reason: "rms_norm_eps and rope_theta must be positive finite values.")
        }
        if let factors = matformerFactors {
            guard !factors.isEmpty, factors.allSatisfy({ $0.isFinite && $0 > 0 }) else {
                throw .modelConfigurationInvalid(path: "matformer", reason: "matformer_factors must be non-empty positive finite numbers.")
            }
        }
        try validateMatformerSpecs()
        if let granularity {
            _ = try MatFormerGranularity.parse(granularity)
        }
        return self
    }
}

extension MatFormerConfiguration {
    public func resolveSlice(
        for granularity: MatFormerGranularity,
        groupSize: Int = 64
    ) throws(BasaltError) -> MatryoshkaSliceSpec {
        let checked = try validated()
        guard groupSize >= 0 else {
            throw .invalidRequestStructure(details: "groupSize must be non-negative, got \(groupSize).")
        }
        if let explicit = try checked.resolveExplicitTierSpec(for: granularity) {
            return explicit
        }
        let hDim = checked.resolvedHeadDim
        let ratios = try checked.ratios(for: granularity)
        let widthAlign = groupSize > 0 ? Self.lcm(hDim, groupSize) : hDim
        let ffnAlign = groupSize > 0 ? groupSize : 1
        let headAlign = groupSize > 0 ? max(1, groupSize / Self.gcd(hDim, groupSize)) : 1
        if groupSize > 0 {
            try checked.validateQuantizedAlignment(groupSize: groupSize, hDim: hDim)
        }
        let width = Self.alignDown(
            target: Int((Double(checked.hiddenSize) * ratios.width).rounded()),
            step: widthAlign,
            minimum: min(widthAlign, checked.hiddenSize),
            maximum: checked.hiddenSize
        )
        let heads = Self.alignDown(
            target: Int((Double(checked.numAttentionHeads) * ratios.width).rounded()),
            step: headAlign,
            minimum: min(headAlign, checked.numAttentionHeads),
            maximum: checked.numAttentionHeads
        )
        let kvHeads = Self.resolveKVHeads(
            targetRatio: ratios.width,
            fullKVHeads: checked.numKeyValueHeads,
            activeHeads: heads
        )
        let intermediate = Self.alignDown(
            target: Int((Double(checked.intermediateSize) * ratios.ffn).rounded()),
            step: ffnAlign,
            minimum: min(ffnAlign, checked.intermediateSize),
            maximum: checked.intermediateSize
        )
        let depth = max(1, min(checked.numHiddenLayers, Int((Double(checked.numHiddenLayers) * ratios.depth).rounded())))
        let spec = MatryoshkaSliceSpec(
            width: width,
            heads: heads,
            kvHeads: kvHeads,
            intermediateWidth: intermediate,
            depth: depth
        )
        do {
            return try spec.validated(against: checked.dimensions)
        } catch {
            throw .modelConfigurationInvalid(path: "matformer", reason: "Invalid MatFormer slice: \(error)")
        }
    }

    public func submodelConfiguration(for slice: MatryoshkaSliceSpec) throws(BasaltError) -> MatFormerConfiguration {
        let checked = try validated()
        do {
            _ = try slice.validated(against: checked.dimensions)
        } catch {
            throw .modelConfigurationInvalid(path: "matformer", reason: "Invalid submodel slice: \(error)")
        }
        return MatFormerConfiguration {
            $0.modelType = checked.modelType
            $0.architectures = checked.architectures
            $0.hiddenSize = slice.width
            $0.numHiddenLayers = slice.depth
            $0.intermediateSize = slice.intermediateWidth
            $0.numAttentionHeads = slice.heads
            $0.numKeyValueHeads = slice.kvHeads
            $0.headDim = checked.resolvedHeadDim
            $0.vocabSize = checked.vocabSize
            $0.rmsNormEps = checked.rmsNormEps
            $0.ropeTheta = checked.ropeTheta
            $0.tieWordEmbeddings = checked.tieWordEmbeddings
            $0.attentionBias = checked.attentionBias
            $0.mlpBias = checked.mlpBias
            $0.matformerFactors = nil
            $0.matformerSpecs = nil
            $0.granularity = nil
        }
    }

    private func validateQuantizedAlignment(groupSize: Int, hDim: Int) throws(BasaltError) {
        let qFull = numAttentionHeads * hDim
        guard hiddenSize % groupSize == 0,
              intermediateSize % groupSize == 0,
              qFull % groupSize == 0
        else {
            throw .modelConfigurationInvalid(
                path: "matformer",
                reason: "hidden_size (\(hiddenSize)), intermediate_size (\(intermediateSize)), and q_proj (\(qFull)) must be divisible by groupSize (\(groupSize))."
            )
        }
    }

    private func ratios(for granularity: MatFormerGranularity) throws(BasaltError) -> (width: Double, ffn: Double, depth: Double) {
        if case .custom = granularity {
            return try granularity.validatedCustomRatios()
        }
        guard let rawFactors = matformerFactors, !rawFactors.isEmpty else {
            return try granularity.validatedCustomRatios()
        }
        let normalized = rawFactors
            .map { $0 > 1.0 ? (1.0 / $0) : $0 }
            .sorted(by: >)
        let last = normalized.count - 1
        let idx: Int
        switch granularity {
        case .extraLarge: idx = 0
        case .large: idx = normalized.count >= 4 ? 1 : 0
        case .medium: idx = normalized.count >= 4 ? 2 : min(1, last)
        case .small: idx = normalized.count >= 4 ? 3 : last
        case .custom: idx = 0
        }
        let chosen = normalized[min(idx, last)]
        return (chosen, chosen, chosen)
    }
}

private extension MatFormerConfiguration {
    static func resolveKVHeads(targetRatio: Double, fullKVHeads: Int, activeHeads: Int) -> Int {
        var candidate = max(1, min(fullKVHeads, min(activeHeads, Int((Double(fullKVHeads) * targetRatio).rounded()))))
        while candidate > 1 && activeHeads % candidate != 0 {
            candidate -= 1
        }
        return candidate
    }

    static func alignDown(target: Int, step: Int, minimum: Int, maximum: Int) -> Int {
        let safeStep = max(1, step)
        let clamped = max(minimum, min(maximum, target))
        let aligned = (clamped / safeStep) * safeStep
        if aligned >= minimum { return aligned }
        let ceiling = ((minimum + safeStep - 1) / safeStep) * safeStep
        return min(maximum, ceiling)
    }

    static func gcd(_ a: Int, _ b: Int) -> Int {
        var x = abs(a)
        var y = abs(b)
        while y != 0 {
            let t = x % y
            x = y
            y = t
        }
        return max(1, x)
    }

    static func lcm(_ a: Int, _ b: Int) -> Int {
        (abs(a) / gcd(a, b)) * abs(b)
    }
}

public struct MatFormerSelfSpeculativeConfig: Codable, Equatable, Sendable {
    public var draftGranularity: MatFormerGranularity
    public var draftLength: Int
    public var temperature: Float
    public var seed: UInt64

    public init(
        draftGranularity: MatFormerGranularity = .small,
        draftLength: Int = 4,
        temperature: Float = 0.0,
        seed: UInt64 = 0
    ) {
        self.draftGranularity = draftGranularity
        self.draftLength = draftLength
        self.temperature = temperature
        self.seed = seed
    }

    public func validated() throws(BasaltError) -> Self {
        _ = try draftGranularity.validatedCustomRatios()
        guard draftLength >= 1 else {
            throw .invalidRequestStructure(details: "MatFormer draftLength must be >= 1, got \(draftLength).")
        }
        guard temperature.isFinite, temperature >= 0 else {
            throw .invalidRequestStructure(details: "MatFormer temperature must be finite and >= 0.")
        }
        return self
    }
}

public struct MatFormerSpeculativeVerifyOutcome: Equatable, Sendable {
    public let acceptedTokens: [Int32]
    public let bonusToken: Int32
    public let draftCount: Int

    public init(acceptedTokens: [Int32], bonusToken: Int32, draftCount: Int) {
        self.acceptedTokens = acceptedTokens
        self.bonusToken = bonusToken
        self.draftCount = draftCount
    }

    public var acceptedCount: Int { acceptedTokens.count }
    public var emittedTokens: [Int32] { acceptedTokens + [bonusToken] }
    public var targetTrimCount: Int { max(0, draftCount - acceptedCount) }
    public var draftTrimCount: Int { max(0, draftCount - 1 - acceptedCount) }
    public var needsDraftCatchup: Bool { acceptedCount == draftCount }
}

public enum MatFormerSpeculativeCore {
    public static func verifyGreedy(
        draftTokens: [Int32],
        targetArgMaxTokens: [Int32]
    ) throws(BasaltError) -> MatFormerSpeculativeVerifyOutcome {
        guard !draftTokens.isEmpty else {
            throw .invalidRequestStructure(details: "draftTokens cannot be empty.")
        }
        guard targetArgMaxTokens.count == draftTokens.count + 1 else {
            throw .invalidRequestStructure(
                details: "Expected \(draftTokens.count + 1) target argmax tokens, got \(targetArgMaxTokens.count)."
            )
        }
        var accepted: [Int32] = []
        accepted.reserveCapacity(draftTokens.count)
        for index in 0 ..< draftTokens.count {
            if draftTokens[index] == targetArgMaxTokens[index] {
                accepted.append(draftTokens[index])
            } else {
                return MatFormerSpeculativeVerifyOutcome(
                    acceptedTokens: accepted,
                    bonusToken: targetArgMaxTokens[index],
                    draftCount: draftTokens.count
                )
            }
        }
        return MatFormerSpeculativeVerifyOutcome(
            acceptedTokens: accepted,
            bonusToken: targetArgMaxTokens[draftTokens.count],
            draftCount: draftTokens.count
        )
    }

    public static func verifyStochastic(
        draftTokens: [Int32],
        draftProbs: [[Double]],
        targetProbs: [[Double]],
        rng: inout SplitMix64
    ) throws(BasaltError) -> MatFormerSpeculativeVerifyOutcome {
        guard !draftTokens.isEmpty,
              draftProbs.count == draftTokens.count,
              targetProbs.count == draftTokens.count + 1
        else {
            throw .invalidRequestStructure(details: "Mismatched stochastic verification tensor counts.")
        }
        var accepted: [Int32] = []
        accepted.reserveCapacity(draftTokens.count)
        for i in 0 ..< draftTokens.count {
            let tok = Int(draftTokens[i])
            let pDraft = draftProbs[i]
            let pTarget = targetProbs[i]
            guard tok >= 0, tok < pDraft.count, pDraft.count == pTarget.count else {
                throw .invalidRequestStructure(details: "Invalid token index or probability vector size.")
            }
            let ratio = pDraft[tok] > 1e-12 ? min(1.0, pTarget[tok] / pDraft[tok]) : 1.0
            if uniformUnit(&rng) < ratio {
                accepted.append(draftTokens[i])
            } else {
                let residual = zip(pTarget, pDraft).map { max(0.0, $0 - $1) }
                let sampled = sampleCategorical(residual, fallback: pTarget, rng: &rng)
                return MatFormerSpeculativeVerifyOutcome(
                    acceptedTokens: accepted,
                    bonusToken: Int32(sampled),
                    draftCount: draftTokens.count
                )
            }
        }
        let bonus = sampleCategorical(targetProbs[draftTokens.count], fallback: targetProbs[draftTokens.count], rng: &rng)
        return MatFormerSpeculativeVerifyOutcome(
            acceptedTokens: accepted,
            bonusToken: Int32(bonus),
            draftCount: draftTokens.count
        )
    }

    private static func uniformUnit(_ rng: inout SplitMix64) -> Double {
        let bits = rng.next() >> 11
        return Double(bits) * (1.0 / Double(1 << 53))
    }

    private static func sampleCategorical(
        _ probs: [Double],
        fallback: [Double],
        rng: inout SplitMix64
    ) -> Int {
        let total = probs.reduce(0.0, +)
        let active = total > 1e-12 ? probs : fallback
        let norm = max(active.reduce(0.0, +), 1e-12)
        let u = uniformUnit(&rng) * norm
        var cumulative = 0.0
        for (idx, p) in active.enumerated() {
            cumulative += max(0.0, p)
            if u <= cumulative { return idx }
        }
        return max(0, active.count - 1)
    }
}

public enum MatFormerDetectionCore {
    public static func detectMatFormerConfig(jsonObject: [String: Any]) -> Bool {
        if let modelType = jsonObject["model_type"] as? String {
            let lower = modelType.lowercased()
            if MatFormerConfiguration.supportedModelTypes.contains(lower) {
                return true
            }
        }
        if let architectures = jsonObject["architectures"] as? [String] {
            for arch in architectures {
                if MatFormerConfiguration.supportedArchitectures.contains(arch) {
                    return true
                }
            }
        }
        if let factors = jsonObject["matformer_factors"], !(factors is NSNull) {
            if let numbers = factors as? [NSNumber], !numbers.isEmpty {
                return true
            }
            if let doubles = factors as? [Double], !doubles.isEmpty {
                return true
            }
        }
        if let specs = jsonObject["matformer_specs"] as? [String: Any], !specs.isEmpty {
            return true
        }
        return false
    }

    public static func detectMatFormerConfig(data: Data) -> Bool {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        return detectMatFormerConfig(jsonObject: object)
    }
}

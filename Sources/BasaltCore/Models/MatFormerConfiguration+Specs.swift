import Foundation

public struct MatFormerTierSpec: Codable, Equatable, Sendable {
    public var hiddenSize: Int?
    public var numHiddenLayers: Int?
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var intermediateSize: Int

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case intermediateSize = "intermediate_size"
    }

    public init(
        numAttentionHeads: Int,
        numKeyValueHeads: Int,
        intermediateSize: Int,
        hiddenSize: Int? = nil,
        numHiddenLayers: Int? = nil
    ) {
        self.hiddenSize = hiddenSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads
        self.intermediateSize = intermediateSize
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize)
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers)
        numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        numKeyValueHeads = try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numAttentionHeads
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
    }
}

extension MatFormerConfiguration {
    var hasExtraLargeTierSpec: Bool {
        tierSpec(for: .extraLarge) != nil
    }

    func validateMatformerSpecs() throws(BasaltError) {
        guard let specs = matformerSpecs else { return }
        guard !specs.isEmpty else {
            throw .modelConfigurationInvalid(path: "matformer", reason: "matformer_specs cannot be empty.")
        }
        for (tier, spec) in specs {
            let validHeads = spec.numAttentionHeads >= 1
                && spec.numAttentionHeads <= numAttentionHeads
                && spec.numKeyValueHeads >= 1
                && spec.numKeyValueHeads <= numKeyValueHeads
                && spec.numAttentionHeads % spec.numKeyValueHeads == 0
            let validDims = spec.intermediateSize >= 1
                && spec.intermediateSize <= intermediateSize
                && spec.hiddenSize.map { $0 >= 1 && $0 <= hiddenSize } ?? true
                && spec.numHiddenLayers.map { $0 >= 1 && $0 <= numHiddenLayers } ?? true
            guard validHeads && validDims else {
                throw .modelConfigurationInvalid(
                    path: "matformer",
                    reason: "Invalid matformer_specs tier '\(tier)'."
                )
            }
        }
    }

    func resolveExplicitTierSpec(
        for granularity: MatFormerGranularity
    ) throws(BasaltError) -> MatryoshkaSliceSpec? {
        guard let tier = tierSpec(for: granularity) else { return nil }
        let spec = MatryoshkaSliceSpec(
            width: tier.hiddenSize ?? hiddenSize,
            heads: tier.numAttentionHeads,
            kvHeads: tier.numKeyValueHeads,
            intermediateWidth: tier.intermediateSize,
            depth: tier.numHiddenLayers ?? numHiddenLayers
        )
        do {
            return try spec.validated(against: dimensions)
        } catch {
            throw .modelConfigurationInvalid(path: "matformer", reason: "Invalid MatFormer tier spec: \(error)")
        }
    }

    private func tierSpec(for granularity: MatFormerGranularity) -> MatFormerTierSpec? {
        guard let specs = matformerSpecs, !specs.isEmpty else { return nil }
        let aliases: [String]
        switch granularity {
        case .small: aliases = ["s", "small"]
        case .medium: aliases = ["m", "medium", "med"]
        case .large: aliases = ["l", "large"]
        case .extraLarge: aliases = ["xl", "extra_large", "extralarge", "extra-large"]
        case .custom: return nil
        }
        let sortedKeys = specs.keys.sorted()
        for alias in aliases {
            if let key = sortedKeys.first(where: { $0.lowercased() == alias }), let value = specs[key] {
                return value
            }
        }
        return nil
    }
}

import Foundation

package struct CaleRawCoreSpec: Sendable, Codable, Equatable {
    package let vocabSize: Int
    package let compactSize: Int
    package let eos: Int
    package let topK: Int
    package let parameters: [UInt64]
    package let vocabParams: UInt64?
    package let coreParams: UInt64?
    package let supports3B: Bool

    private struct Fields: Decodable {
        struct Text: Decodable {
            let vocabSize, eosTokenId: Int
            let numExpertsPerTok: Int?
            let hcCount, hcLowrank, headDim, numAttentionHeads, numKeyValueHeads: Int?
            let linearKeyHeadDim, linearValueHeadDim, linearNumKeyHeads, linearNumValueHeads, linearConvKernelDim: Int?
            let sharedExpertIntermediateSize, indexerBudget: Int?
            let rmsNormEps: Double?
            let outputGateType, hiddenAct: String?
            struct Rope: Decodable {
                let ropeTheta, partialRotaryFactor: Double
                let ropeType: String
            }
            let ropeParameters: Rope?

            var matches3B: Bool {
                let heads = headDim == 256 && numAttentionHeads == 16 && numKeyValueHeads == 2 && indexerBudget == 2048
                let linear = linearKeyHeadDim == 128 && linearValueHeadDim == 128 && linearNumKeyHeads == 16
                    && linearNumValueHeads == 32 && linearConvKernelDim == 4 && outputGateType == "sigmoid"
                let rope = ropeParameters?.ropeTheta == 10_000_000 && ropeParameters?.partialRotaryFactor == 0.25 && ropeParameters?.ropeType == "default"
                return heads && linear && rope && hcCount == 4 && hcLowrank == 256 && rmsNormEps == 1e-6 && hiddenAct == "silu"
                    && sharedExpertIntermediateSize == 512 && vocabSize == 248_320 && eosTokenId == 248_044
            }
        }
        let textConfig: Text
        let vSub: Int
        let topK: Int?
        let coreMlpParams, vocabParams: UInt64?
        let backboneNonvocabParams, totalRealBf16Params: UInt64?
        let quantization: String?
        var resolvedK: Int { topK ?? textConfig.numExpertsPerTok ?? 8 }

        var matches3B: Bool {
            textConfig.matches3B && resolvedK == 8 && vSub == 32_768 && quantization == "none_pure_bf16"
                && backboneNonvocabParams == 1_251_008_064 && totalRealBf16Params == 2_961_235_520
                && vocabParams == 134_217_728 && coreMlpParams == 1_576_009_728
        }
    }

    static func parse(
        _ data: Data, topology: CaleModelTopology, kinds: [String: String]?, counts: [String: UInt64]?, bucketed: Bool
    ) throws(CaleManifestError) -> Self? {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let fields: Fields
        do {
            let modes = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            let raw = modes?["vocab_mode"] as? String == "core_bpe_raw", full = modes?["router_mode"] as? String == "full256_a2"
            guard raw || full else { return nil }
            guard raw && full && !bucketed else { throw CaleManifestError.invalidJSON("incomplete or mixed raw Cale core layout") }
            fields = try decoder.decode(Fields.self, from: data)
        } catch let error as CaleManifestError { throw error }
        catch { throw .invalidJSON("invalid raw Cale metadata: \(error.localizedDescription)") }
        try validate(fields, topology: topology)
        let parameters = try layerParameters(count: topology.numHiddenLayers, kinds: kinds, counts: counts)
        return Self(vocabSize: fields.textConfig.vocabSize, compactSize: fields.vSub, eos: fields.textConfig.eosTokenId,
                    topK: fields.resolvedK, parameters: parameters, vocabParams: fields.vocabParams,
                    coreParams: fields.coreMlpParams, supports3B: fields.matches3B)
    }

    private static func validate(_ fields: Fields, topology: CaleModelTopology) throws(CaleManifestError) {
        let text = fields.textConfig
        guard let hidden = topology.hiddenSize, (1 ... 65_536).contains(hidden), let experts = topology.numExperts,
              (1 ... CaleCheckpointManifestCore.maxExpertsPerLayer).contains(experts),
              (1 ... experts).contains(fields.resolvedK),
              (1 ... 1_048_576).contains(fields.vSub), fields.vSub <= text.vocabSize,
              (0 ..< text.vocabSize).contains(text.eosTokenId) else {
            throw .invalidJSON("invalid raw Cale dimensions or end token")
        }
    }

    private static func layerParameters(
        count: Int, kinds: [String: String]?, counts: [String: UInt64]?
    ) throws(CaleManifestError) -> [UInt64] {
        guard (1 ... CaleCheckpointManifestCore.maxLayerCount).contains(count),
              let kinds, let counts, kinds.count == count, counts.count == count else {
            throw .invalidJSON("raw Cale core requires one kind and parameter count per compact layer")
        }
        var parameters: [UInt64] = []
        for index in 0 ..< count {
            let key = layerKey(index)
            guard kinds[key] == "hybrid_dense_routed_moe", let total = counts[key], total > 0 else {
                throw .invalidJSON("missing or unsupported raw Cale core at \(key)")
            }
            parameters.append(total)
        }
        return parameters
    }

    package static func layerKey(_ index: Int) -> String {
        (0 ..< 10).contains(index) ? "L0\(index)" : "L\(index)"
    }
}

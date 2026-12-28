import BasaltCore
import Foundation
import MLX
import MLXLMCommon

struct GlimmerVocabularyQuantization: Sendable {
    private typealias Spec = GlimmerBackboneSpec
    let tied: Bool

    init?(_ kind: GlimmerConversionGate.TargetKind, hiddenSize: Int, tied: Bool) {
        if case .affine4g64 = kind { return nil }
        guard hiddenSize.isMultiple(of: Spec.vocabularyGroupSize) else { return nil }
        self.tied = tied
    }

    func bits(for key: String) -> Int? {
        switch key {
        case "model.embed_tokens.weight": Spec.embeddingBits
        case "lm_head.weight" where !tied: Spec.outputHeadBits
        default: nil
        }
    }

    func configuration(emitVLM: Bool) -> [String: Any] {
        func block(_ bits: Int) -> [String: Any] {
            ["bits": bits, "group_size": Spec.vocabularyGroupSize, "mode": "affine"]
        }
        var config = block(Spec.embeddingBits)
        if !tied {
            config[emitVLM ? "language_model.lm_head" : "lm_head"] = block(Spec.outputHeadBits)
        }
        return config
    }

    func takeMatchingAffine(
        from raw: inout [String: MLXArray], plan: GlimmerConversionGate.AdmittedPlan,
        perLayer: BaseConfiguration.PerLayerQuantization?, saveDType: DType,
        emit: ([String: MLXArray]) throws -> Void
    ) throws {
        guard case .safetensorsAffine(let sourceBits, let group) = plan.sourceKind else { return }
        for base in ["model.embed_tokens", "lm_head"] {
            let key = base + ".weight"
            guard let bits = bits(for: key),
                  let weight = raw[key], weight.dtype == .uint32,
                  let scales = raw[base + ".scales"], scales.dtype == saveDType,
                  let biases = raw[base + ".biases"], biases.dtype == saveDType,
                  raw[base + ".global_scale"] == nil, raw[base + ".pre_scale"] == nil else { continue }
            let spec = perLayer?.resolvedQuantization(layer: base, extraCandidates: ["language_model." + base])
                ?? BaseConfiguration.Quantization(groupSize: group, bits: sourceBits, mode: .affine)
            guard spec.mode == .affine, spec.bits == bits, spec.groupSize == Spec.vocabularyGroupSize else { continue }
            let end = scales.asType(.float32) * Float((1 << bits) - 1) + biases.asType(.float32)
            guard isFinite(biases).all().item(Bool.self), isFinite(end).all().item(Bool.self) else {
                throw BasaltError.weightsCorrupted(path: plan.sourceURL.path, reason: "non-finite affine range in '\(base)'")
            }
            try emit([key: weight, base + ".scales": scales, base + ".biases": biases])
            raw[key] = nil
            raw[base + ".scales"] = nil
            raw[base + ".biases"] = nil
        }
    }
}

extension GlimmerConversionGate.RawSourceDetection {
    func estimatedTextBytes(target: QuantizationTarget) -> Int64? {
        typealias Spec = GlimmerBackboneSpec
        guard let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any],
              let (text, isVLM) = try? MuseGlimmerConversionGuard.validateConfigGeometry(
                data: configData, json: json, path: sourceURL.path),
              !isVLM, !text.tieWordEmbeddings, !text.attentionBias,
              text.hiddenLayers == Spec.layerCount, text.hiddenSize == Spec.hiddenSize,
              text.intermediateSize == Spec.intermediateSize, text.vocabularySize == Spec.vocabSize,
              text.attentionHeads == Spec.attentionHeads, text.kvHeads == Spec.kvHeads,
              text.headDimensions == Spec.headDim else { return nil }
        switch target {
        case .macaqAffine(bits: 3, groupSize: 64): return GlimmerConversionTrack.pvMacaq3BitGroup64.estimatedOutputBytes
        case .macaqAffine(bits: 4, groupSize: 64): return GlimmerConversionTrack.pvMacaq4BitGroup64.estimatedOutputBytes
        case .macaqMXFP4: return GlimmerConversionTrack.pvMacaqMXFP4.estimatedOutputBytes
        default: return nil
        }
    }
}

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

package enum HybridRepeatBoundaryFamily: String, Sendable, Equatable, CaseIterable {
    case qwen4
    case qwen35
    case qwen3Next
    case gatedDeltaNet
    case nemotron
    case gigachat4
    case aliceAI
    case bailingHybrid
    case lfm
    case rwkv7
    case mamba3
    case xlstm
}

package enum HybridRepeatBoundaryQuantization: String, Sendable, Equatable, CaseIterable {
    case affine
    case mxfp4
    case nvfp4
    case mxfp8
    case macaq
    case nf4
    case gguf
    case streamedQuantized
    case otherQuantized
}

package enum HybridRepeatBoundaryReason: Sendable, Equatable {
    case nonRecurrentOrUnsupportedArchitecture
    case unquantizedLanguageBackbone(family: HybridRepeatBoundaryFamily)
    case quantizedLanguageBackbone(
        family: HybridRepeatBoundaryFamily,
        quantization: HybridRepeatBoundaryQuantization,
        matchedPath: String
    )
}

package struct HybridRepeatBoundaryClassification: Sendable, Equatable {
    package let preservesTemplateBoundary: Bool
    package let reason: HybridRepeatBoundaryReason

    package init(preservesTemplateBoundary: Bool, reason: HybridRepeatBoundaryReason) {
        self.preservesTemplateBoundary = preservesTemplateBoundary
        self.reason = reason
    }

    package var family: HybridRepeatBoundaryFamily? {
        switch reason {
        case .nonRecurrentOrUnsupportedArchitecture:
            nil
        case .unquantizedLanguageBackbone(let family):
            family
        case .quantizedLanguageBackbone(let family, _, _):
            family
        }
    }

    package var quantization: HybridRepeatBoundaryQuantization? {
        if case .quantizedLanguageBackbone(_, let quantization, _) = reason {
            return quantization
        }
        return nil
    }

    package var matchedPath: String? {
        if case .quantizedLanguageBackbone(_, _, let path) = reason {
            return path
        }
        return nil
    }

    package var telemetryLabel: String {
        switch reason {
        case .nonRecurrentOrUnsupportedArchitecture:
            "non_recurrent_or_unsupported"
        case .unquantizedLanguageBackbone(let family):
            "unquantized_backbone:\(family.rawValue)"
        case .quantizedLanguageBackbone(let family, let quantization, _):
            "preserve_template_boundary:\(family.rawValue):\(quantization.rawValue)"
        }
    }
}

package enum HybridRepeatBoundaryPolicy {
    private struct BackboneTarget {
        let family: HybridRepeatBoundaryFamily
        let module: Module
        let prefix: String
    }

    private static let excludedPathSegments: Set<Substring> = [
        "lm_head",
        "visual",
        "vision_tower",
        "vision_model",
        "audio_tower",
        "audio_encoder",
        "merger",
        "multi_modal_projector",
        "projector",
        "embed_tokens",
        "embeddings",
        "word_embeddings",
        "ngram_embedding",
        "dflash",
        "mtp",
    ]

    package static func preservesTemplateBoundary(_ model: any LanguageModel) -> Bool {
        classification(for: model).preservesTemplateBoundary
    }

    package static func classification(for model: any LanguageModel) -> HybridRepeatBoundaryClassification {
        guard let target = resolveBackbone(model) else {
            return HybridRepeatBoundaryClassification(
                preservesTemplateBoundary: false,
                reason: .nonRecurrentOrUnsupportedArchitecture
            )
        }
        guard let match = firstQuantizedProjection(in: target) else {
            return HybridRepeatBoundaryClassification(
                preservesTemplateBoundary: false,
                reason: .unquantizedLanguageBackbone(family: target.family)
            )
        }
        return HybridRepeatBoundaryClassification(
            preservesTemplateBoundary: true,
            reason: .quantizedLanguageBackbone(
                family: target.family,
                quantization: match.quantization,
                matchedPath: match.path
            )
        )
    }

    private static func firstQuantizedProjection(
        in target: BackboneTarget
    ) -> (path: String, quantization: HybridRepeatBoundaryQuantization)? {
        var best: (path: String, quantization: HybridRepeatBoundaryQuantization)?
        for (path, module) in target.module.namedModules() {
            guard !path.isEmpty,
                  !isExcludedPath(path),
                  let kind = quantizationKind(for: module)
            else { continue }
            let fullPath = target.prefix.isEmpty ? path : "\(target.prefix).\(path)"
            if let current = best {
                if fullPath < current.path {
                    best = (fullPath, kind)
                }
            } else {
                best = (fullPath, kind)
            }
        }
        return best
    }

    private static func isExcludedPath(_ path: String) -> Bool {
        path.split(separator: ".").contains { excludedPathSegments.contains($0) }
    }
}

extension HybridRepeatBoundaryPolicy {
    private static func resolveBackbone(_ model: any LanguageModel) -> BackboneTarget? {
        qwen4Backbone(for: model)
            ?? deltaNetBackbone(for: model)
            ?? ssmHybridBackbone(for: model)
            ?? lfmBackbone(for: model)
            ?? pureRecurrentBackbone(for: model)
    }

    private static func qwen4Backbone(for model: any LanguageModel) -> BackboneTarget? {
        if let qwen = model as? Qwen4ExpModel {
            return BackboneTarget(family: .qwen4, module: qwen.model, prefix: "model")
        }
        if let qwenVL = model as? Qwen4MoeVLModel {
            return BackboneTarget(family: .qwen4, module: qwenVL.model.languageModel, prefix: "model.language_model")
        }
        if let qwen = model as? Qwen4Model {
            return BackboneTarget(family: .qwen4, module: qwen.model, prefix: "model")
        }
        if let qwenVL = model as? Qwen4VLModel {
            return BackboneTarget(family: .qwen4, module: qwenVL.model.languageModel, prefix: "model.language_model")
        }
        return nil
    }

    private static func deltaNetBackbone(for model: any LanguageModel) -> BackboneTarget? {
        if let vlm = model as? MLXVLM::Qwen35 {
            return multimodalTarget(of: vlm, family: .qwen35)
        }
        if let wrapper = model as? MLXLLM::Qwen35Model {
            return multimodalTarget(of: wrapper, family: .qwen35)
                ?? childTarget(of: wrapper, key: "model", family: .qwen35)
        }
        if let text = model as? MLXLLM::Qwen35TextModel {
            return childTarget(of: text, key: "model", family: .qwen35)
        }
        if let qwen3Next = model as? MLXLLM::Qwen3NextModel {
            return childTarget(of: qwen3Next, key: "model", family: .qwen3Next)
        }
        if let gdn2 = model as? GatedDeltaNet2Model {
            return BackboneTarget(family: .gatedDeltaNet, module: gdn2.model, prefix: "model")
        }
        if let gdn = model as? GatedDeltaNetStandaloneModel {
            return BackboneTarget(family: .gatedDeltaNet, module: gdn.model, prefix: "model")
        }
        return nil
    }

    private static func ssmHybridBackbone(for model: any LanguageModel) -> BackboneTarget? {
        if let nemotron = model as? MLXLLM::NemotronHModel {
            return childTarget(of: nemotron, key: "backbone", family: .nemotron)
        }
        if let lightning = model as? NemotronLightningModel {
            return BackboneTarget(family: .nemotron, module: lightning.backbone, prefix: "backbone")
        }
        if let gigachat = model as? GigaChat4Model {
            return BackboneTarget(family: .gigachat4, module: gigachat.model, prefix: "model")
        }
        if let alice = model as? AliceAIModel {
            return BackboneTarget(family: .aliceAI, module: alice.model, prefix: "model")
        }
        if let bailing = model as? BailingHybridModel {
            return BackboneTarget(family: .bailingHybrid, module: bailing.model, prefix: "model")
        }
        return nil
    }

    private static func lfmBackbone(for model: any LanguageModel) -> BackboneTarget? {
        if let lfm2 = model as? MLXLLM::LFM2Model {
            return childTarget(of: lfm2, key: "model", family: .lfm)
        }
        if let lfm2Moe = model as? MLXLLM::LFM2MoEModel {
            return childTarget(of: lfm2Moe, key: "model", family: .lfm)
        }
        if let lfm3 = model as? MLXLLM::LFM3Model {
            return childTarget(of: lfm3, key: "model", family: .lfm)
        }
        if let lfm3VL = model as? MLXVLM::LFM3VL {
            return multimodalTarget(of: lfm3VL, family: .lfm)
        }
        if let lfm3Audio = model as? MLXVLM::LFM3Audio {
            return multimodalTarget(of: lfm3Audio, family: .lfm)
        }
        if let lfm3Omni = model as? MLXVLM::LFM3Omni {
            return multimodalTarget(of: lfm3Omni, family: .lfm)
        }
        return nil
    }

    private static func pureRecurrentBackbone(for model: any LanguageModel) -> BackboneTarget? {
        if let rwkv = model as? RWKV7Model {
            return BackboneTarget(family: .rwkv7, module: rwkv.model, prefix: "model")
        }
        if let mamba3 = model as? Mamba3Model {
            return BackboneTarget(family: .mamba3, module: mamba3.model, prefix: "model")
        }
        if let xlstm = model as? XLSTMModel {
            return BackboneTarget(family: .xlstm, module: xlstm.backbone, prefix: "backbone")
        }
        return nil
    }

    private static func childModule(of module: Module, key: String) -> Module? {
        guard case .value(let child) = module.children()[key] else { return nil }
        return child
    }

    private static func childTarget(
        of module: Module,
        key: String,
        family: HybridRepeatBoundaryFamily
    ) -> BackboneTarget? {
        guard let child = childModule(of: module, key: key) else { return nil }
        return BackboneTarget(family: family, module: child, prefix: key)
    }

    private static func multimodalTarget(
        of root: Module,
        family: HybridRepeatBoundaryFamily
    ) -> BackboneTarget? {
        if let languageModel = childModule(of: root, key: "language_model") {
            return unwrapInnerBackbone(of: languageModel, prefix: "language_model", family: family)
        }
        if let inner = childModule(of: root, key: "model"),
           let languageModel = childModule(of: inner, key: "language_model")
        {
            return unwrapInnerBackbone(of: languageModel, prefix: "model.language_model", family: family)
        }
        return nil
    }

    private static func unwrapInnerBackbone(
        of languageModel: Module,
        prefix: String,
        family: HybridRepeatBoundaryFamily
    ) -> BackboneTarget {
        if let inner = childModule(of: languageModel, key: "model") {
            return BackboneTarget(family: family, module: inner, prefix: "\(prefix).model")
        }
        if let backbone = childModule(of: languageModel, key: "backbone") {
            return BackboneTarget(family: family, module: backbone, prefix: "\(prefix).backbone")
        }
        return BackboneTarget(family: family, module: languageModel, prefix: prefix)
    }
}

extension HybridRepeatBoundaryPolicy {
    private static func quantizationKind(for module: Module) -> HybridRepeatBoundaryQuantization? {
        let target = (module as? QATAdapterLinear)?.baseLayer ?? module
        guard !(target is Embedding) else { return nil }
        if let explicit = explicitQuantizationKind(for: target) {
            return explicit
        }
        if let quantized = target as? any Quantized {
            return quantizationKind(for: quantized.mode)
        }
        return isOtherQuantizedProjection(target) ? .otherQuantized : nil
    }

    private static func explicitQuantizationKind(for module: Module) -> HybridRepeatBoundaryQuantization? {
        if isMACaQProjection(module) {
            return .macaq
        }
        if let streamed = module as? StreamedSwitchLinear {
            return streamedQuantizationKind(streamed)
        }
        if module is Edge0StreamedSwitchMLP {
            return .streamedQuantized
        }
        if module is NF4Linear || module is NF4SwitchLinear {
            return .nf4
        }
        if module is GGUFLinear || module is GSQRCOSwitchLinear {
            return .gguf
        }
        return nil
    }

    private static func isMACaQProjection(_ module: Module) -> Bool {
        module is MACaQQuantizedLinear
            || module is MACaQSwitchLinear
            || module is MACaQStreamedSwitchLinear
    }

    private static func streamedQuantizationKind(
        _ streamed: StreamedSwitchLinear
    ) -> HybridRepeatBoundaryQuantization? {
        guard streamed.store.layouts.indices.contains(streamed.module) else { return nil }
        let layout = streamed.store.layouts[streamed.module]
        if layout.macaq != nil {
            return .macaq
        }
        guard layout.quantization != nil || layout.ggmlType != nil else { return nil }
        return .streamedQuantized
    }

    private static func quantizationKind(for mode: QuantizationMode) -> HybridRepeatBoundaryQuantization {
        switch mode {
        case .affine: .affine
        case .mxfp4: .mxfp4
        case .nvfp4: .nvfp4
        case .mxfp8: .mxfp8
        }
    }

    private static func isOtherQuantizedProjection(_ module: Module) -> Bool {
        module is TFQ6SwitchLinear
            || module is HiFloat4Linear
            || module is D4S4Linear
            || module is LAMQPackedLinear
            || module is TernaryBitNetLinear
    }
}

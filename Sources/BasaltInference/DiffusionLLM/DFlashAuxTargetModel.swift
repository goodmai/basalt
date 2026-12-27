import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class DFlashAuxTargetModel: Module, LanguageModel, SpeculativeCacheRewindModel {
    public let inner: any LanguageModel
    public let config: DFlash2Config

    public init(inner: any LanguageModel, config: DFlash2Config) {
        self.inner = inner
        self.config = config
        super.init()
    }

    public var maximumNativeTargetCacheRewind: Int {
        (inner as? any SpeculativeCacheRewindModel)?.maximumNativeTargetCacheRewind ?? 0
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        inner(inputs, cache: cache)
    }

    public func callAsFunction(
        _ input: LMInput.Text,
        cache: [KVCache]?,
        state: LMOutput.State?
    ) -> LMOutput {
        guard state?[mtpEmitFlagKey] == true else {
            return inner(input, cache: cache, state: state)
        }
        return forwardCapturingAux(input: input, cache: cache, state: state)
    }

    public func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard state?[mtpEmitFlagKey] == true else {
            return try inner.prepare(input, cache: cache, state: state, prefill: prefill)
        }
        let text = input.text.tokens.ndim == 1 ? input.text[text: .newAxis] : input.text
        return .logits(forwardCapturingAux(input: text, cache: cache, state: state))
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        try inner.newCache(parameters: parameters)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        inner.sanitize(weights: weights)
    }

    private static let logger = BasaltLogger(module: "DFlashAuxTargetModel")

    private func forwardCapturingAux(
        input: LMInput.Text,
        cache: [KVCache]?,
        state: LMOutput.State?
    ) -> LMOutput {
        let probe = DFlash2AuxHiddenProbe(
            targetLayerIds: config.targetLayerIds,
            targetHiddenSize: config.targetHiddenSize,
            tapStyle: config.tapStyle
        )
        let output = withBasaltForwardProbe(probe) {
            inner(input, cache: cache, state: state)
        }
        var outState = output.state ?? state ?? LMOutput.State()
        let seqLen = input.tokens.dim(-1)
        let batch = input.tokens.ndim > 1 ? input.tokens.dim(0) : 1
        let expectedShape = [batch, seqLen, config.targetHiddenSize]
        let allCaptured = !config.targetLayerIds.isEmpty && config.targetLayerIds.allSatisfy { layerID in
            probe.capturedByLayer[layerID]?.shape == expectedShape
        }
        let acceptsPreMerged = inner is NemotronLightningModel || inner is MuseGlimmerTextModel
        let preMerged = acceptsPreMerged ? output.state?[mtpLastHiddenStatesKey] : nil
        let (fusedWidth, widthOverflow) = config.targetHiddenSize.multipliedReportingOverflow(by: config.auxFeatureCount)
        if allCaptured {
            outState[mtpLastHiddenStatesKey] = probe.fusedAuxHidden(
                fallbackHiddenSize: config.targetHiddenSize,
                batch: batch,
                seqLen: seqLen
            )
        } else if !config.targetLayerIds.isEmpty,
                  !widthOverflow,
                  preMerged?.shape == [batch, seqLen, fusedWidth],
                  let preMerged
        {
            outState[mtpLastHiddenStatesKey] = preMerged
        } else {
            let missing = config.targetLayerIds.filter { probe.capturedByLayer[$0]?.shape != expectedShape }
            Self.logger.warn("DFlash aux probe missed or mismatched target layers \(missing) (expected \(expectedShape)); omitting aux hidden state")
            outState[mtpLastHiddenStatesKey] = nil
        }
        return LMOutput(logits: output.logits, state: outState)
    }

    static func wrapIfNeeded(
        _ model: any LanguageModel,
        drafter: any MTPDrafterModel
    ) -> any LanguageModel {
        guard let adapter = extractAdapter(from: drafter) else { return model }
        if model is DFlashAuxTargetModel
            || model is Qwen4Model
            || model is Qwen4ExpModel
            || model is Inkling2Model
            || model is GigaChat4Model
            || (model as? NemotronLightningModel)?.dflashTargetLayerIds != nil
            || (model as? MuseGlimmerTextModel)?.dflashTargetLayerIds != nil
        {
            return model
        }
        return DFlashAuxTargetModel(inner: model, config: adapter.draftModel.config)
    }

    static func extractAdapter(from drafter: any MTPDrafterModel) -> DFlashSidecarAdapter? {
        if let direct = drafter as? DFlashSidecarAdapter { return direct }
        if let greedy = drafter as? GreedyDraftingMTPDrafter {
            return extractAdapter(from: greedy.inner)
        }
        if let probing = drafter as? ProbingMTPDrafter {
            return extractAdapter(from: probing.inner)
        }
        if let clustered = drafter as? ClusteredHeadStatefulMTPDrafter {
            return extractAdapter(from: clustered.inner)
        }
        return nil
    }
}

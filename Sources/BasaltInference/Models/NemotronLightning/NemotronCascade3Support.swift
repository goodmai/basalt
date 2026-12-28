import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package struct NemotronLightningMetadata: Sendable, Equatable {
    package static let cascade3DFlash2TargetLayerIds = [20, 27, 34, 43, 49]
    package static let maximumNativeRewind = NemotronMambaCache.maximumRewind

    package static let empty = NemotronLightningMetadata(
        moeLatentSize: nil,
        effectiveDType: nil,
        eosTokenIds: [],
        nGroups: nil,
        nGroup: nil,
        topkGroup: nil,
        routedScalingFactor: nil,
        rescalePrenormResidual: false,
        mlpHiddenAct: nil,
        maxPositionEmbeddings: nil
    )

    package let moeLatentSize: Int?
    package let effectiveDType: String?
    package let eosTokenIds: [Int]
    package let nGroups: Int?
    package let nGroup: Int?
    package let topkGroup: Int?
    package let routedScalingFactor: Float?
    package let rescalePrenormResidual: Bool
    package let mlpHiddenAct: String?
    package let maxPositionEmbeddings: Int?

    package static func parse(from json: [String: Any]) -> NemotronLightningMetadata {
        let latent = strictInt(json["moe_latent_size"]).flatMap { $0 > 0 ? $0 : nil }
        let effectiveDType = resolveEffectiveDType(
            dtype: json["dtype"] as? String,
            torchDType: json["torch_dtype"] as? String
        )
        return NemotronLightningMetadata(
            moeLatentSize: latent,
            effectiveDType: effectiveDType,
            eosTokenIds: parseEOSTokenIDs(json["eos_token_id"]),
            nGroups: strictInt(json["n_groups"]),
            nGroup: strictInt(json["n_group"]),
            topkGroup: strictInt(json["topk_group"]),
            routedScalingFactor: strictFloat(json["routed_scaling_factor"]),
            rescalePrenormResidual: (json["rescale_prenorm_residual"] as? Bool) ?? false,
            mlpHiddenAct: json["mlp_hidden_act"] as? String,
            maxPositionEmbeddings: strictInt(json["max_position_embeddings"])
        )
    }

    package static func resolveEffectiveDType(dtype: String?, torchDType: String?) -> String? {
        let cleanDType = dtype?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let cleanTorch = torchDType?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let normDType = cleanDType.flatMap { $0.isEmpty ? nil : $0 }
        let normTorch = cleanTorch.flatMap { $0.isEmpty ? nil : $0 }
        if let normTorch, normTorch == "bfloat16" || normTorch == "float16" {
            if normDType == nil || normDType == "float32" || normDType == normTorch {
                return normTorch
            }
        }
        if let normDType, normDType == "bfloat16" || normDType == "float16" {
            return normDType
        }
        return normTorch ?? normDType
    }

    package static func parseEOSTokenIDs(_ raw: Any?) -> [Int] {
        if let single = strictInt(raw) {
            return [single]
        }
        guard let list = raw as? [Any] else { return [] }
        var seen: Set<Int> = []
        var ids: [Int] = []
        for item in list {
            if let value = strictInt(item), seen.insert(value).inserted {
                ids.append(value)
            }
        }
        return ids
    }

    private static func strictInt(_ raw: Any?) -> Int? {
        guard let number = raw as? NSNumber else { return nil }
        if case .integer(let value) = JSONNumber(number) {
            return value
        }
        return nil
    }

    private static func strictFloat(_ raw: Any?) -> Float? {
        guard let number = raw as? NSNumber else { return nil }
        let value: Float
        switch JSONNumber(number) {
        case .boolean: return nil
        case .integer(let intVal): value = Float(intVal)
        case .floating(let doubleVal): value = Float(doubleVal)
        }
        return value.isFinite ? value : nil
    }
}

package enum NemotronTokenizerAlignmentError: Error, Sendable, Equatable {
    case vocabSizeMismatch(expected: Int, actual: Int)
    case missingTokenizerSHA256(expected: String)
    case sha256Mismatch(expected: String, actual: String)
}

package enum NemotronTokenizerAlignment {
    package static func validate(
        expectedVocabSize: Int,
        actualVocabSize: Int,
        expectedSHA256: String? = nil,
        actualSHA256: String? = nil
    ) throws(NemotronTokenizerAlignmentError) {
        guard actualVocabSize == expectedVocabSize else {
            throw .vocabSizeMismatch(expected: expectedVocabSize, actual: actualVocabSize)
        }
        guard let expectedRaw = expectedSHA256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !expectedRaw.isEmpty else {
            return
        }
        guard let actualRaw = actualSHA256?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
              !actualRaw.isEmpty else {
            throw .missingTokenizerSHA256(expected: expectedRaw)
        }
        guard actualRaw == expectedRaw else {
            throw .sha256Mismatch(expected: expectedRaw, actual: actualRaw)
        }
    }

    package static func validateSHA256(
        in directory: URL,
        expectedVocabSize: Int,
        actualVocabSize: Int,
        expectedSHA256: String
    ) throws(NemotronTokenizerAlignmentError) {
        let actualSHA = QualityReference.tokenizerSha(modelDirectory: directory)
        try validate(
            expectedVocabSize: expectedVocabSize,
            actualVocabSize: actualVocabSize,
            expectedSHA256: expectedSHA256,
            actualSHA256: actualSHA
        )
    }
}

extension NemotronLightningModel: SpeculativeCacheRewindModel {
    package static let maximumNativeRewind = NemotronMambaCache.maximumRewind

    public var maximumNativeTargetCacheRewind: Int {
        Self.maximumNativeRewind
    }

    package static func makeCascade3DFlash2Config(
        targetHiddenSize: Int = 2688,
        blockSize: Int = 8,
        maskTokenId: Int = 0
    ) -> DFlash2Config {
        var cfg = DFlash2Config(
            hiddenSize: targetHiddenSize,
            numHiddenLayers: 5,
            numAttentionHeads: max(1, targetHiddenSize / 128),
            blockSize: blockSize,
            maskTokenId: maskTokenId,
            targetLayerIds: NemotronLightningMetadata.cascade3DFlash2TargetLayerIds
        )
        cfg.targetHiddenSize = targetHiddenSize
        cfg.tapStyle = .output
        return cfg
    }

    package func snapshotCache(_ cache: [any KVCache]) -> HybridCacheCheckpoint {
        HybridCacheCheckpoint.capture(cache)
    }

    package func restoreCache(_ snapshot: HybridCacheCheckpoint, into cache: [any KVCache]) {
        snapshot.restore(into: cache)
        Self.disarmRewind(in: cache)
    }

    package func captureAuxLayerTaps(
        _ tokens: MLXArray,
        cache: [any KVCache]? = nil,
        targetLayerIds: [Int],
        tapStyle: DFlashTapStyle = .output
    ) -> (logits: MLXArray, layers: [Int: MLXArray]) {
        let ids = tokens.ndim == 1 ? tokens[.newAxis] : tokens
        let probe = DFlash2AuxHiddenProbe(
            targetLayerIds: targetLayerIds,
            targetHiddenSize: configuration.hiddenSize,
            tapStyle: tapStyle
        )
        let logits = withBasaltForwardProbe(probe) {
            callAsFunction(ids, cache: cache)
        }
        return (logits, probe.capturedByLayer)
    }

    package func captureEagle3Features(
        _ tokens: MLXArray,
        cache: [any KVCache]? = nil,
        tapConfig: EAGLE3LayerTapConfig
    ) -> (logits: MLXArray, low: MLXArray, mid: MLXArray, high: MLXArray)? {
        let result = captureAuxLayerTaps(tokens, cache: cache, targetLayerIds: tapConfig.layerIds, tapStyle: .output)
        guard let low = result.layers[tapConfig.lowLayer],
              let mid = result.layers[tapConfig.midLayer],
              let high = result.layers[tapConfig.highLayer] else {
            return nil
        }
        return (result.logits, low, mid, high)
    }

    struct AuxCaptureConfig {
        let targetLayerIds: [Int]
        let targetHiddenSize: Int
        let tapStyle: DFlashTapStyle
        let usesExternalProbe: Bool
    }

    func resolveAuxCaptureConfig() -> AuxCaptureConfig? {
        if let active = currentBasaltForwardProbe as? DFlash2AuxHiddenProbe {
            let hidden = active.targetHiddenSize > 0 ? active.targetHiddenSize : configuration.hiddenSize
            return AuxCaptureConfig(
                targetLayerIds: active.targetLayerIds,
                targetHiddenSize: hidden,
                tapStyle: active.tapStyle,
                usesExternalProbe: true
            )
        }
        if let layerIds = dflashTargetLayerIds, !layerIds.isEmpty {
            return AuxCaptureConfig(
                targetLayerIds: layerIds,
                targetHiddenSize: configuration.hiddenSize,
                tapStyle: dflashTapStyle,
                usesExternalProbe: false
            )
        }
        if let eagle3 = eagle3TapConfig {
            return AuxCaptureConfig(
                targetLayerIds: eagle3.layerIds,
                targetHiddenSize: configuration.hiddenSize,
                tapStyle: .output,
                usesExternalProbe: false
            )
        }
        return nil
    }
}

extension NemotronLightningModel {
    func forwardEmittingSinglePass(
        ids: MLXArray,
        cache: [any KVCache]?,
        state: LMOutput.State?,
        auxConfig: AuxCaptureConfig?
    ) -> LMOutput {
        if let cache,
           let compiled = forwardCompiledSingleToken(ids: ids, cache: cache, emitHidden: true, auxConfig: auxConfig)
        {
            return Self.emittingCompiledOutput(compiled, state: state, auxConfig: auxConfig, batch: ids.dim(0), seqLen: 1)
        }
        if let fused = forwardFusedSSMPrefill(ids: ids, cache: cache, emitHidden: true, auxConfig: auxConfig) {
            return Self.emittingCompiledOutput(fused, state: state, auxConfig: auxConfig, batch: ids.dim(0), seqLen: ids.dim(1))
        }
        backing.recorder.shouldRecord = auxConfig == nil
        backing.recorder.lastOutput = nil
        defer {
            backing.recorder.shouldRecord = false
            backing.recorder.lastOutput = nil
        }
        var outState = state ?? LMOutput.State()
        let innerCache = Self.backingCache(for: cache)
        guard let auxConfig else {
            let logits = backing.model(ids, cache: innerCache)
            if let hidden = backing.recorder.lastOutput {
                outState[mtpLastHiddenStatesKey] = hidden
                return LMOutput(logits: logits, state: outState)
            }
            return LMOutput(logits: logits, state: state)
        }
        if auxConfig.usesExternalProbe {
            let logits = backing.model(ids, cache: innerCache)
            return LMOutput(logits: logits, state: state)
        }
        let probe = DFlash2AuxHiddenProbe(
            targetLayerIds: auxConfig.targetLayerIds,
            targetHiddenSize: auxConfig.targetHiddenSize,
            tapStyle: auxConfig.tapStyle
        )
        let logits = withBasaltForwardProbe(probe) { backing.model(ids, cache: innerCache) }
        let expected = [ids.dim(0), ids.dim(1), auxConfig.targetHiddenSize]
        let allCaptured = !auxConfig.targetLayerIds.isEmpty
            && auxConfig.targetLayerIds.allSatisfy { probe.capturedByLayer[$0]?.shape == expected }
        outState[mtpLastHiddenStatesKey] = allCaptured
            ? probe.fusedAuxHidden(fallbackHiddenSize: auxConfig.targetHiddenSize, batch: ids.dim(0), seqLen: ids.dim(1))
            : nil
        return LMOutput(logits: logits, state: outState)
    }

    static func emittingCompiledOutput(
        _ compiled: NemotronCompiledStepOutput,
        state: LMOutput.State?,
        auxConfig: AuxCaptureConfig?,
        batch: Int,
        seqLen: Int
    ) -> LMOutput {
        var outState = state ?? LMOutput.State()
        if let auxConfig {
            outState[mtpLastHiddenStatesKey] = fuseCapturedLayers(
                compiled.captured,
                auxConfig: auxConfig,
                batch: batch,
                seqLen: seqLen
            )
        } else if let hidden = compiled.finalHidden {
            outState[mtpLastHiddenStatesKey] = hidden
        }
        return LMOutput(logits: compiled.logits, state: outState)
    }

    private static func fuseCapturedLayers(
        _ captured: [Int: MLXArray],
        auxConfig: AuxCaptureConfig,
        batch: Int,
        seqLen: Int
    ) -> MLXArray? {
        guard !auxConfig.targetLayerIds.isEmpty else { return nil }
        let expectedShape = [batch, seqLen, auxConfig.targetHiddenSize]
        var parts: [MLXArray] = []
        parts.reserveCapacity(auxConfig.targetLayerIds.count)
        for layerID in auxConfig.targetLayerIds {
            guard let tensor = captured[layerID], tensor.shape == expectedShape else {
                return nil
            }
            parts.append(tensor)
        }
        return parts.count > 1 ? concatenated(parts, axis: -1) : parts.first
    }
}

extension NemotronLightningModel {
    static func backingCache(for cache: [KVCache]?) -> [KVCache]? {
        cache?.map { ($0 as? NemotronMambaCache)?.inner ?? $0 }
    }

    package static func armRewind(in cache: [any KVCache]) {
        for case let mamba as NemotronMambaCache in cache {
            mamba.armRewind()
        }
    }

    package static func disarmRewind(in cache: [any KVCache]) {
        for case let mamba as NemotronMambaCache in cache {
            mamba.disarmRewind()
        }
    }

    package static func hasArmedMamba(in cache: [any KVCache]) -> Bool {
        cache.contains { ($0 as? NemotronMambaCache)?.isRewindArmed == true }
    }

    package static func supportsSpeculativeRewind(in cache: [any KVCache]) -> Bool {
        var foundMamba = false
        for layer in cache {
            if let nemotron = layer as? NemotronMambaCache {
                foundMamba = true
                guard nemotron.makeSSMMask(N: 1) == nil else { return false }
            } else {
                guard layer.maxSize == nil, !(layer is RotatingKVCache), layer.isTrimmable else {
                    return false
                }
            }
        }
        return foundMamba
    }

    package static func canAcceptArmedWrite(in cache: [any KVCache], seqLen: Int) -> Bool {
        guard seqLen > 0 else { return false }
        var foundMamba = false
        for layer in cache {
            if let nemotron = layer as? NemotronMambaCache {
                foundMamba = true
                guard nemotron.canAcceptArmedWrite(seqLen) else { return false }
            } else {
                guard layer.maxSize == nil, !(layer is RotatingKVCache), layer.isTrimmable else {
                    return false
                }
            }
        }
        return foundMamba
    }

    static func advanceMambaOffsets(in cache: [any KVCache], by count: Int) {
        guard count > 0 else { return }
        for case let mamba as NemotronMambaCache in cache {
            mamba.offset += count
        }
    }

    static func recordArmedMambaStep(in cache: [any KVCache]) {
        for case let mamba as NemotronMambaCache in cache {
            mamba.recordArmedStep()
        }
    }

    static func encodeBlockPattern(_ blocks: [String]) throws -> String {
        var pattern = ""
        pattern.reserveCapacity(blocks.count)
        for block in blocks {
            switch block {
            case "mamba", "linear_attention", "conv": pattern.append("M")
            case "attention", "full_attention": pattern.append("*")
            case "mlp": pattern.append("-")
            case "moe": pattern.append("E")
            default:
                throw BasaltError.modelConfigurationInvalid(
                    path: "nemotron_h",
                    reason: "unsupported NemotronH block type '\(block)'"
                )
            }
        }
        return pattern
    }
}

extension NemotronLightningModel {
    func forwardArmedWithRewind(
        ids: MLXArray,
        cache: [any KVCache],
        state: LMOutput.State?,
        auxConfig: AuxCaptureConfig?,
        emitHidden: Bool
    ) -> LMOutput {
        let seqLen = ids.dim(1)
        let activeAux = emitHidden ? auxConfig : nil
        if seqLen > 1,
           let compiled = forwardCompiledArmedBatch(
               ids: ids,
               cache: cache,
               emitHidden: emitHidden,
               auxConfig: activeAux
           )
        {
            guard emitHidden else {
                return LMOutput(logits: compiled.logits, state: state)
            }
            return Self.emittingCompiledOutput(
                compiled,
                state: state,
                auxConfig: activeAux,
                batch: ids.dim(0),
                seqLen: seqLen
            )
        }
        return forwardArmedSerialWithRewind(
            ids: ids,
            cache: cache,
            state: state,
            activeAux: activeAux,
            emitHidden: emitHidden
        )
    }

    private func forwardArmedSerialWithRewind(
        ids: MLXArray,
        cache: [any KVCache],
        state: LMOutput.State?,
        activeAux: AuxCaptureConfig?,
        emitHidden: Bool
    ) -> LMOutput {
        let batch = ids.dim(0)
        let seqLen = ids.dim(1)
        backing.recorder.shouldRecord = emitHidden && activeAux == nil
        backing.recorder.lastOutput = nil
        defer {
            backing.recorder.shouldRecord = false
            backing.recorder.lastOutput = nil
        }
        var logitSteps: [MLXArray] = []
        logitSteps.reserveCapacity(seqLen)
        var hiddenSteps: [MLXArray] = []
        var perLayer: [Int: [MLXArray]] = [:]
        for pos in 0 ..< seqLen {
            let stepTokens = ids[0..., pos ..< (pos + 1)]
            let step = runRewindStep(stepTokens: stepTokens, cache: cache, auxConfig: activeAux, emitHidden: emitHidden)
            Self.recordArmedMambaStep(in: cache)
            logitSteps.append(step.logits)
            if let hidden = step.hidden { hiddenSteps.append(hidden) }
            for (layerID, tensor) in step.captured {
                perLayer[layerID, default: []].append(tensor)
            }
        }
        let logits = logitSteps.count == 1 ? logitSteps[0] : concatenated(logitSteps, axis: 1)
        guard emitHidden else {
            return LMOutput(logits: logits, state: state)
        }
        var outState = state ?? LMOutput.State()
        if let activeAux {
            outState[mtpLastHiddenStatesKey] = Self.fuseStepLayers(
                perLayer,
                auxConfig: activeAux,
                batch: batch,
                seqLen: seqLen
            )
        } else if hiddenSteps.count == seqLen {
            outState[mtpLastHiddenStatesKey] = hiddenSteps.count == 1
                ? hiddenSteps[0]
                : concatenated(hiddenSteps, axis: 1)
        }
        return LMOutput(logits: logits, state: outState)
    }

    private func runRewindStep(
        stepTokens: MLXArray,
        cache: [any KVCache],
        auxConfig: AuxCaptureConfig?,
        emitHidden: Bool
    ) -> (logits: MLXArray, hidden: MLXArray?, captured: [Int: MLXArray]) {
        if let compiled = forwardCompiledSingleToken(
            ids: stepTokens,
            cache: cache,
            emitHidden: emitHidden,
            auxConfig: auxConfig
        ) {
            return (compiled.logits, compiled.finalHidden, compiled.captured)
        }
        let innerCache = Self.backingCache(for: cache)
        backing.recorder.lastOutput = nil
        guard let auxConfig else {
            return (backing.model(stepTokens, cache: innerCache), backing.recorder.lastOutput, [:])
        }
        let stepProbe = DFlash2AuxHiddenProbe(
            targetLayerIds: auxConfig.targetLayerIds,
            targetHiddenSize: auxConfig.targetHiddenSize,
            tapStyle: auxConfig.tapStyle
        )
        let stepLogits = withBasaltForwardProbe(stepProbe) { backing.model(stepTokens, cache: innerCache) }
        return (stepLogits, nil, stepProbe.capturedByLayer)
    }

    private static func fuseStepLayers(
        _ perLayer: [Int: [MLXArray]],
        auxConfig: AuxCaptureConfig,
        batch: Int,
        seqLen: Int
    ) -> MLXArray? {
        guard !auxConfig.targetLayerIds.isEmpty else { return nil }
        let expectedStepShape = [batch, 1, auxConfig.targetHiddenSize]
        var parts: [MLXArray] = []
        parts.reserveCapacity(auxConfig.targetLayerIds.count)
        for layerID in auxConfig.targetLayerIds {
            guard let steps = perLayer[layerID],
                  steps.count == seqLen,
                  steps.allSatisfy({ $0.shape == expectedStepShape }) else {
                return nil
            }
            parts.append(steps.count == 1 ? steps[0] : concatenated(steps, axis: 1))
        }
        return parts.count > 1 ? concatenated(parts, axis: -1) : parts.first
    }
}

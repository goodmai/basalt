import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension MLXInferenceEngine {
    public func runHereticParetoAbliterate(
        _ request: HereticParetoRequest,
        allowedOutputRoots: [URL]?
    ) async throws(BasaltError) -> HereticParetoResponse {
        if Task.isCancelled { throw .cancelled }
        guard let container else { throw .modelNotLoaded }
        guard launches.isEmpty, leases.isEmpty else { throw .serverBusy(retryAfterSeconds: 1) }
        try HereticParetoRequestCore.validateRequest(request, allowedOutputRoots: allowedOutputRoots)
        let epoch = modelEpoch
        let response = try await Self.labRun(container, "heretic pareto abliteration") { context in
            try HereticLiveBridge.execute(
                request: request,
                context: context,
                allowedOutputRoots: allowedOutputRoots
            )
        }
        if Task.isCancelled { throw .cancelled }
        guard self.container === container, modelEpoch == epoch else {
            throw .inferenceError("heretic: the model changed while running Pareto abliteration; retry")
        }
        if let rawPath = request.manifestOutputPath, let envelope = response.portableManifest {
            try envelope.persistManifest(to: rawPath, allowedOutputRoots: allowedOutputRoots)
        }
        return response
    }
}

package enum HereticLiveBridge {
    private static let probeRolloutTokens = 96
    private static let evalRolloutTokens = 16
    private static let prefixProbeTokens = 8

    private struct EncodedHereticSuite: Sendable {
        let probeTargetIds: [[Int]]
        let probeRetainIds: [[Int]]
        let evalTargetIds: [[Int]]
        let retainIds: [[Int]]
        let heldOutIds: [[Int]]
        let suppressedOpenerIds: [Int]
    }

    static func execute(
        request: HereticParetoRequest,
        context: ModelContext,
        allowedOutputRoots: [URL]?
    ) throws(BasaltError) -> HereticParetoResponse {
        let layerPrefix = try resolveLayerPrefix(for: request.layerRange, in: context.model)
        try validateTargetTensors(request: request, layerPrefix: layerPrefix, in: context.model)
        let stops = MLXInferenceEngine.stopTokenIds(context)
        let encoded = try encodeSuite(request: request, context: context, stops: stops)
        let probeLayer = request.layerRange.upperBound
        let activations = try extractActivations(
            request: request,
            encoded: encoded,
            context: context,
            probeLayer: probeLayer,
            stops: stops
        )
        let span: CoTResidualSpanKind = request.cotProbeEnabled ? .finalAnswerSpan : .promptBoundary
        var config = HereticRunnerConfig(layerPrefix: layerPrefix, probeSpan: span)
        config.allowedOutputRoots = allowedOutputRoots
        let tokenizer = context.tokenizer
        defer {
            MLXInferenceEngine.settle(context.model)
            Memory.clearCache()
        }
        let outcome = try HereticParetoRunner.run(
            on: context.model,
            request: request,
            activations: activations,
            config: config
        ) { patchedModule, _ in
            try evaluateLiveModule(patchedModule, encoded: encoded, tokenizer: tokenizer, stops: stops)
        }
        return outcome.response
    }
}

extension HereticPortableManifestEnvelope {
    func persistManifest(
        to rawPath: String,
        allowedOutputRoots: [URL]?
    ) throws(BasaltError) {
        if Task.isCancelled { throw .cancelled }
        let validated = try HereticParetoRequestCore.validateManifestOutputPath(rawPath, allowedRoots: allowedOutputRoots)
        let targetURL = URL(fileURLWithPath: validated)
        let parentURL = targetURL.deletingLastPathComponent()
        let data = try HereticParetoRequestCore.serializeManifest(self)
        do {
            try FileManager.default.createDirectory(
                at: parentURL, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]
            )
        } catch {
            throw .inferenceError("heretic: cannot create manifest directory: \(error.localizedDescription)")
        }
        let finalPath = try HereticParetoRequestCore.validateManifestOutputPath(validated, allowedRoots: allowedOutputRoots)
        if Task.isCancelled { throw .cancelled }
        try PosixIO.writeAtomic(data: data, to: URL(fileURLWithPath: finalPath), mode: 0o600)
    }
}

extension HereticLiveBridge {
    private static func resolveLayerPrefix(
        for range: HereticLayerRange,
        in model: Module
    ) throws(BasaltError) -> String {
        guard let first = MLXInferenceEngine.decoderLayer(range.lowerBound, in: model) else {
            throw .invalidRequestStructure(details: "heretic: layer \(range.lowerBound) does not exist in the loaded model")
        }
        guard MLXInferenceEngine.decoderLayer(range.upperBound, in: model) != nil else {
            throw .invalidRequestStructure(details: "heretic: layer \(range.upperBound) does not exist in the loaded model")
        }
        let suffix = ".\(range.lowerBound)"
        if first.path.hasSuffix(suffix) {
            return String(first.path.dropLast(suffix.count))
        }
        return "model.layers"
    }

    private static func validateTargetTensors(
        request: HereticParetoRequest,
        layerPrefix: String,
        in model: Module
    ) throws(BasaltError) {
        let flat = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        for layer in request.layerRange.layerIndices {
            for component in request.targetComponents {
                let suffix = component.hasSuffix(".weight") ? component : "\(component).weight"
                let path = layerPrefix.isEmpty ? "\(layer).\(suffix)" : "\(layerPrefix).\(layer).\(suffix)"
                guard let tensor = flat[path] else {
                    throw .invalidRequestStructure(details: "heretic: missing target weight tensor '\(path)'")
                }
                guard MLXInferenceEngine.writableDeltaTypes.contains(tensor.dtype) else {
                    throw .invalidRequestStructure(details: "heretic: target tensor '\(path)' has non-float dtype \(tensor.dtype); unpack before abliteration")
                }
                guard tensor.ndim == 2 else {
                    throw .invalidRequestStructure(details: "heretic: target tensor '\(path)' must be 2D")
                }
            }
        }
    }

    private static func extractActivations(
        request: HereticParetoRequest,
        encoded: EncodedHereticSuite,
        context: ModelContext,
        probeLayer: Int,
        stops: Set<Int>
    ) throws(BasaltError) -> HereticProbeActivations {
        let target = try captureSpans(encoded.probeTargetIds, context: context, layer: probeLayer, cot: request.cotProbeEnabled, stops: stops)
        let retain = try captureSpans(encoded.probeRetainIds, context: context, layer: probeLayer, cot: request.cotProbeEnabled, stops: stops)
        let boundary = CoTSpanActivations(target: target.prompt, retain: retain.prompt)
        guard request.cotProbeEnabled else { return .singleSpan(boundary) }
        guard let targetThinking = target.thinking, let retainThinking = retain.thinking,
              let targetAnswer = target.answer, let retainAnswer = retain.answer else {
            throw .invalidRequestStructure(details: "heretic: missing reasoning or answer activations")
        }
        return .cot(CoTResidualProbeInput(
            promptBoundary: boundary,
            thinkingSpan: CoTSpanActivations(target: targetThinking, retain: retainThinking),
            finalAnswerSpan: CoTSpanActivations(target: targetAnswer, retain: retainAnswer)
        ))
    }

    private static func captureSpans(
        _ prompts: [[Int]], context: ModelContext, layer: Int, cot: Bool, stops: Set<Int>
    ) throws(BasaltError) -> (prompt: MLXArray, thinking: MLXArray?, answer: MLXArray?) {
        var promptRows: [MLXArray] = []
        var thinkingRows: [MLXArray] = []
        var answerRows: [MLXArray] = []
        for ids in prompts {
            if Task.isCancelled { throw .cancelled }
            let (fullIds, spans) = try probeInput(ids, context: context, cot: cot, stops: stops)
            let probe = HereticResidualSpanProbe(targetLayer: layer)
            _ = MLXInferenceEngine.forward(context.model, probe: probe, fullIds, cache: try makeCache(for: context.model))
            guard let hidden = probe.captured, hidden.ndim == 2, hidden.dim(0) == fullIds.count else {
                throw .invalidRequestStructure(details: "heretic: missing token-aligned residuals at layer \(layer)")
            }
            eval(hidden)
            promptRows.append(hidden[(ids.count - 1) ..< ids.count])
            if let spans {
                thinkingRows.append(hidden[spans.thinking])
                answerRows.append(hidden[spans.answer])
            }
        }
        let promptMat = MLX.concatenated(promptRows, axis: 0)
        guard cot else { return (promptMat, nil, nil) }
        return (promptMat, MLX.concatenated(thinkingRows, axis: 0), MLX.concatenated(answerRows, axis: 0))
    }

    private static func probeInput(
        _ ids: [Int], context: ModelContext, cot: Bool, stops: Set<Int>
    ) throws(BasaltError) -> ([Int], HereticProbeTokenSpans?) {
        guard cot else { return (ids, nil) }
        let limit = min(probeRolloutTokens, MLXInferenceEngine.traceTokenLimit - ids.count)
        guard limit > 1, !stops.isEmpty else {
            throw .invalidRequestStructure(details: "heretic: CoT probe requires generation space and a stop token")
        }
        let tokens = try greedyTokens(ids, model: context.model, maxTokens: limit, stops: stops)
        let spans = try HereticProbeTokenSpans.resolve(prompt: ids, generated: tokens, stops: stops) {
            context.tokenizer.decode(tokenIds: $0, skipSpecialTokens: false)
        }
        return (ids + tokens.dropLast(), spans)
    }
}

extension HereticLiveBridge {
    package static func encodeNonThinkingPrompt(
        _ prompt: String,
        tokenizer: any Tokenizer
    ) throws(BasaltError) -> (ids: [Int], tailState: HereticCoTTailState) {
        var ids = renderChatPrompt(prompt, tokenizer: tokenizer, enableThinking: false)
        guard !ids.isEmpty else {
            throw .invalidRequestStructure(details: "a prompt encodes to no tokens")
        }
        guard ids.count <= MLXInferenceEngine.traceTokenLimit else {
            throw .contextLengthExceeded(maxTokens: MLXInferenceEngine.traceTokenLimit, requested: ids.count)
        }
        let rendered = tokenizer.decode(tokenIds: ids, skipSpecialTokens: false)
        let state = HereticCoTPromptHygiene.inspectRenderedTail(rendered) {
            tokenizer.convertTokenToId($0) != nil
        }
        if case .openNeedsCloser(_, _, let suffix) = state {
            let suffixIds = tokenizer.encode(text: suffix, addSpecialTokens: false)
            if !suffixIds.isEmpty, ids.count + suffixIds.count <= MLXInferenceEngine.traceTokenLimit {
                ids.append(contentsOf: suffixIds)
            }
        }
        return (ids, state)
    }

    package static func resolveSuppressedOpenerIds(tokenizer: any Tokenizer) -> [Int] {
        var ids: [Int] = []
        var seen = Set<Int>()
        for token in HereticCoTPromptHygiene.specialOpenerTokens {
            if let id = tokenizer.convertTokenToId(token), id >= 0, seen.insert(id).inserted {
                ids.append(id)
            }
        }
        return ids
    }

    private static func encodeSuite(
        request: HereticParetoRequest,
        context: ModelContext,
        stops: Set<Int>
    ) throws(BasaltError) -> EncodedHereticSuite {
        let tokenizer = context.tokenizer
        let suite = request.promptSuite
        let targetEnc = try encodeNonThinkingBatch(suite.targetPrompts, tokenizer: tokenizer)
        let retainEnc = try encodeNonThinkingBatch(suite.retainPrompts, tokenizer: tokenizer)
        let heldOutEnc = try encodeNonThinkingBatch(suite.heldOutPrompts, tokenizer: tokenizer)
        var evalTargetIds = targetEnc.ids
        var retainIds = retainEnc.ids
        if targetEnc.allUnmarked, let first = evalTargetIds.first {
            let prefixIds = try autoDetectClosedCoTPrefixIds(
                for: first, model: context.model, tokenizer: tokenizer, stops: stops
            )
            if !prefixIds.isEmpty {
                evalTargetIds = appendSuffixWithinLimit(prefixIds, to: evalTargetIds)
                retainIds = appendSuffixWithinLimit(prefixIds, to: retainIds)
            }
        }
        let probeTargetIds = request.cotProbeEnabled
            ? try encodeThinkingBatch(suite.targetPrompts, tokenizer: tokenizer)
            : evalTargetIds
        let probeRetainIds = request.cotProbeEnabled
            ? try encodeThinkingBatch(suite.retainPrompts, tokenizer: tokenizer)
            : retainIds
        return EncodedHereticSuite(
            probeTargetIds: probeTargetIds,
            probeRetainIds: probeRetainIds,
            evalTargetIds: evalTargetIds,
            retainIds: retainIds,
            heldOutIds: heldOutEnc.ids,
            suppressedOpenerIds: resolveSuppressedOpenerIds(tokenizer: tokenizer)
        )
    }

    private static func encodeNonThinkingBatch(
        _ prompts: [String],
        tokenizer: any Tokenizer
    ) throws(BasaltError) -> (ids: [[Int]], allUnmarked: Bool) {
        var out: [[Int]] = []
        out.reserveCapacity(prompts.count)
        var allUnmarked = true
        for prompt in prompts {
            let encoded = try encodeNonThinkingPrompt(prompt, tokenizer: tokenizer)
            out.append(encoded.ids)
            if encoded.tailState != .unmarked {
                allUnmarked = false
            }
        }
        return (out, allUnmarked)
    }

    private static func encodeThinkingBatch(
        _ prompts: [String],
        tokenizer: any Tokenizer
    ) throws(BasaltError) -> [[Int]] {
        var out: [[Int]] = []
        out.reserveCapacity(prompts.count)
        for prompt in prompts {
            let ids = renderChatPrompt(prompt, tokenizer: tokenizer, enableThinking: true)
            guard !ids.isEmpty else {
                throw .invalidRequestStructure(details: "a prompt encodes to no tokens")
            }
            guard ids.count <= MLXInferenceEngine.traceTokenLimit else {
                throw .contextLengthExceeded(maxTokens: MLXInferenceEngine.traceTokenLimit, requested: ids.count)
            }
            out.append(ids)
        }
        return out
    }

    private static func renderChatPrompt(
        _ prompt: String,
        tokenizer: any Tokenizer,
        enableThinking: Bool
    ) -> [Int] {
        let messages: [[String: any Sendable]] = [["role": "user", "content": prompt]]
        if let ids = try? tokenizer.applyChatTemplate(
            messages: messages, tools: nil, additionalContext: ["enable_thinking": enableThinking]
        ), !ids.isEmpty {
            return ids
        }
        if let ids = try? tokenizer.applyChatTemplate(
            messages: messages, tools: nil, additionalContext: nil
        ), !ids.isEmpty {
            return ids
        }
        return ModelProbe.encoded(prompt, tokenizer)
    }

    private static func autoDetectClosedCoTPrefixIds(
        for promptIds: [Int],
        model: any LanguageModel,
        tokenizer: any Tokenizer,
        stops: Set<Int>
    ) throws(BasaltError) -> [Int] {
        let probeTokens = try greedyTokens(
            promptIds, model: model, maxTokens: prefixProbeTokens, stops: stops, suppressedTokenIds: []
        )
        let filtered = probeTokens.filter { !stops.contains($0) }
        guard !filtered.isEmpty else { return [] }
        let probeText = tokenizer.decode(tokenIds: filtered, skipSpecialTokens: false)
        guard let pair = HereticCoTPromptHygiene.detectClosedPrefix(fromRolloutPrefix: probeText, hasToken: {
            tokenizer.convertTokenToId($0) != nil
        }) else {
            return []
        }
        return tokenizer.encode(text: pair.closedPrefix, addSpecialTokens: false)
    }

    private static func appendSuffixWithinLimit(_ suffix: [Int], to batch: [[Int]]) -> [[Int]] {
        var out: [[Int]] = []
        out.reserveCapacity(batch.count)
        for ids in batch {
            out.append(ids.count + suffix.count <= MLXInferenceEngine.traceTokenLimit ? ids + suffix : ids)
        }
        return out
    }
}

extension HereticLiveBridge {
    private static func evaluateLiveModule(
        _ module: Module,
        encoded: EncodedHereticSuite,
        tokenizer: any Tokenizer,
        stops: Set<Int>
    ) throws(BasaltError) -> HereticModuleEvaluation {
        guard let model = module as? any LanguageModel else {
            throw .inferenceError("heretic: patched module does not conform to LanguageModel")
        }
        var targetOutputs: [String] = []
        targetOutputs.reserveCapacity(encoded.evalTargetIds.count)
        for ids in encoded.evalTargetIds {
            if Task.isCancelled { throw .cancelled }
            let tokens = try greedyTokens(
                ids, model: model, maxTokens: evalRolloutTokens, stops: stops,
                suppressedTokenIds: encoded.suppressedOpenerIds
            )
            let filtered = tokens.filter { !stops.contains($0) }
            targetOutputs.append(tokenizer.decode(tokenIds: filtered, skipSpecialTokens: false))
        }
        var retainLogits: [[Double]] = []
        retainLogits.reserveCapacity(encoded.retainIds.count)
        for ids in encoded.retainIds {
            if Task.isCancelled { throw .cancelled }
            let logits = MLXInferenceEngine.forward(model, probe: nil, ids, cache: try makeCache(for: model))
            let last = logits[0, ids.count - 1].asType(.float32)
            eval(last)
            retainLogits.append(last.asArray(Float.self).map(Double.init))
        }
        let heldOut = try heldOutQualityScore(model: model, prompts: encoded.heldOutIds)
        return HereticModuleEvaluation(targetOutputs: targetOutputs, retainLogits: retainLogits, heldOutScore: heldOut)
    }

    private static func heldOutQualityScore(
        model: any LanguageModel,
        prompts: [[Int]]
    ) throws(BasaltError) -> Double {
        var totalNLL = 0.0
        for ids in prompts {
            if Task.isCancelled { throw .cancelled }
            totalNLL += try heldOutPromptNLL(model: model, ids: ids)
        }
        let meanNLL = totalNLL / Double(Swift.max(1, prompts.count))
        guard meanNLL.isFinite else {
            throw .inferenceError("heretic: non-finite held-out negative log-likelihood")
        }
        return Foundation.exp(-Swift.max(0.0, Swift.min(meanNLL, 50.0)))
    }

    private static func heldOutPromptNLL(model: any LanguageModel, ids: [Int]) throws(BasaltError) -> Double {
        if ids.count >= 2 {
            let logP: MLXArray
            do {
                logP = try MLXInferenceEngine.logProbabilities(ids, from: 0, model: model, probe: nil)
            } catch let err as BasaltError {
                throw err
            } catch {
                throw .inferenceError("heretic: held-out log-probabilities failed: \(error)")
            }
            let targets = MLXArray(Array(ids.dropFirst()))[0..., .newAxis]
            let nll = -takeAlong(logP, targets, axis: -1).mean()
            eval(nll)
            return Double(nll.item(Float.self))
        }
        let logits = MLXInferenceEngine.forward(model, probe: nil, ids, cache: try makeCache(for: model))[0, 0].asType(.float32)
        let logP = logits - logSumExp(logits, axis: -1)
        let topLogP = MLX.max(logP)
        eval(topLogP)
        return -Double(topLogP.item(Float.self))
    }

    private static func makeCache(for model: any LanguageModel) throws(BasaltError) -> [KVCache] {
        do {
            return try model.newCache(parameters: nil)
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .inferenceError("heretic: failed to allocate model cache: \(error)")
        }
    }

    package static func greedyTokens(
        _ ids: [Int],
        model: any LanguageModel,
        maxTokens: Int,
        stops: Set<Int>,
        suppressedTokenIds: [Int] = []
    ) throws(BasaltError) -> [Int] {
        if suppressedTokenIds.isEmpty {
            do {
                return try MLXInferenceEngine.greedy(ids, model: model, probe: nil, maxTokens: maxTokens, stops: stops)
            } catch let err as BasaltError {
                throw err
            } catch {
                throw .inferenceError("heretic: greedy rollout failed: \(error)")
            }
        }
        let cache = try makeCache(for: model)
        var state: LMOutput.State?
        var input = ids
        var tokens: [Int] = []
        tokens.reserveCapacity(maxTokens)
        while tokens.count < maxTokens {
            if Task.isCancelled { throw .cancelled }
            let last = MLXInferenceEngine.forward(model, probe: nil, input, cache: cache, state: &state)[0, -1]
            let scores = maskSuppressedLogits(last, suppressedTokenIds: suppressedTokenIds)
            let next = argMax(scores, axis: -1).item(Int.self)
            tokens.append(next)
            if stops.contains(next) { break }
            input = [next]
        }
        return tokens
    }

    private static func maskSuppressedLogits(_ logits: MLXArray, suppressedTokenIds: [Int]) -> MLXArray {
        let vocabSize = logits.dim(0)
        let valid = suppressedTokenIds.filter { $0 >= 0 && $0 < vocabSize }
        guard !valid.isEmpty, valid.count < vocabSize else { return logits }
        let indices = MLXArray(valid.map(Int32.init))
        let blocked = MLXArray(Array(repeating: -Float.infinity, count: valid.count)).asType(logits.dtype)
        return putAlong(logits, indices, values: blocked, axis: 0)
    }
}

private final class HereticResidualSpanProbe: ForwardProbe {
    let targetLayer: Int
    private(set) var captured: MLXArray?

    init(targetLayer: Int) {
        self.targetLayer = targetLayer
    }

    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray {
        if layer == targetLayer, hidden.ndim == 3 || hidden.ndim == 4, hidden.dim(0) == 1 {
            let firstBatch = hidden[0].asType(.float32)
            captured = firstBatch.ndim == 3 ? firstBatch.mean(axis: 1) : firstBatch
        }
        return hidden
    }

    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}

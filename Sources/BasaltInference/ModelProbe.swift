import Foundation
import MLX
import MLXLMCommon
import Tokenizers
import MLXVLM
import BasaltCore

package struct ModelProbe: Codable, Sendable {
    package enum Check: String, Codable, Sendable {
        case chatTemplate = "chat template"
        case roundTrip = "tokenizer round trip"
        case stopTokens = "stop tokens"
        case finiteLogits = "finite logits"
        case entropy
        case perplexity
        case knownAnswer = "known answer"
    }

    package enum Verdict: Codable, Sendable, Comparable {
        case pass, warn, fail
    }

    package struct Finding: Codable, Sendable, Equatable {
        package let check: Check
        package let verdict: Verdict
        package let detail: String
    }

    package enum Template: Sendable, Equatable {
        case rendered(tokens: Int)
        case missing
        case failed(String)
    }

    package struct StopToken: Sendable, Equatable {
        let id: Int
        let name: String?
    }

    package struct Answer: Sendable, Equatable {
        let expected: String
        let got: String
    }

    package struct Facts: Sendable, Equatable {
        var template: Template
        var echoed: String
        var stopTokens: [StopToken]
        var vocabularySize: Int
        var nonFiniteLogits: Int
        var meanEntropy: Float
        var perplexity: Float
        var answers: [Answer]
    }

    static let conversation: [[String: any Sendable]] = [
        ["role": "user", "content": "Hi"],
        ["role": "assistant", "content": "Hello. How can I help?"],
        ["role": "user", "content": "Repeat exactly: blue cat"],
    ]
    static let roundTripText = "The quick brown fox jumps over the lazy dog, 42 times."
    static let knownAnswers = [
        (prompt: "Repeat the input exactly.\nInput: green tree\nOutput: green tree\nInput: blue cat\nOutput:", expected: "blue cat"),
        (prompt: "2 + 3 = 5\n4 + 4 =", expected: "8"),
    ]
    static let answerTokens = 4
    static let probeChunkSize = 4
    static let perplexityText = """
        It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, \
        it was the epoch of belief, it was the epoch of incredulity, it was the season of Light, it was the season of Darkness, \
        it was the spring of hope, it was the winter of despair.
        """
    static let entropyFloor: Float = 0.01
    static let uniformEntropyShare: Float = 0.9
    static let perplexityCeiling: Float = 40
    static let familyPerplexityCeilings: [String: Float] = [
        "qwen3_5": 30, "qwen4": 30, "qwen4_text": 30, "qwen4_exp": 30, "qwen4_exp_latent": 30, "qwen4_edge": 30, "qwen4_moe": 30, "qwen4_moe_text": 30, "prism_hadamard_qwen35": 5, "gemma4": 24, "gemma4_unified": 99, "lfm2_moe": 8,
        Raon1NanoModel.modelType: perplexityCeiling, Raon1MiniModel.modelType: perplexityCeiling,
    ]

    package var findings: [Finding]

    package var verdict: Verdict { findings.map(\.verdict).max() ?? .pass }
    package var failure: Finding? { findings.first { $0.verdict == .fail } }

    package init(findings: [Finding]) {
        self.findings = findings
    }

    package init(_ facts: Facts, family: String? = nil) {
        findings = [
            Self.template(facts.template), Self.roundTrip(facts.echoed),
            Self.stops(facts.stopTokens, vocabularySize: facts.vocabularySize), Self.finite(facts.nonFiniteLogits),
        ].compactMap { $0 }
        guard facts.nonFiniteLogits == 0 else { return }
        findings += [Self.entropy(facts.meanEntropy, vocabularySize: facts.vocabularySize), Self.perplexity(facts.perplexity, family: family)].compactMap { $0 }
        findings += facts.answers.compactMap(Self.answer)
    }

    static func template(_ template: Template) -> Finding? {
        switch template {
        case .rendered(let tokens) where tokens > 0:
            nil
        case .rendered:
            Finding(check: .chatTemplate, verdict: .fail, detail: "the chat template rendered a three-turn conversation to no tokens")
        case .missing:
            Finding(check: .chatTemplate, verdict: .warn, detail: "the model has no chat template; chat requests are joined as plain text")
        case .failed(let error):
            Finding(check: .chatTemplate, verdict: .fail, detail: "the chat template does not render a three-turn conversation: \(error)")
        }
    }

    static func roundTrip(_ echoed: String) -> Finding? {
        echoed.trimmingCharacters(in: .whitespacesAndNewlines) == roundTripText ? nil
            : Finding(check: .roundTrip, verdict: .warn, detail: "encoding then decoding \"\(roundTripText)\" gave \"\(echoed)\"")
    }

    static func stops(_ tokens: [StopToken], vocabularySize: Int) -> Finding? {
        guard !tokens.isEmpty else {
            return Finding(check: .stopTokens, verdict: .fail, detail: "no EOS or stop token, so a generation only ends at max_tokens")
        }
        let outside = tokens.filter { !(0 ..< vocabularySize).contains($0.id) }.map(\.id).sorted()
        let unnamed = tokens.filter { $0.name == nil }.map(\.id).sorted()
        if !outside.isEmpty {
            return Finding(check: .stopTokens, verdict: .fail, detail: "stop token ids \(outside) are not in the vocabulary of \(vocabularySize) tokens")
        }
        return unnamed.isEmpty ? nil
            : Finding(check: .stopTokens, verdict: .warn, detail: "the tokenizer has no name for stop token ids \(unnamed)")
    }

    static func finite(_ nonFinite: Int) -> Finding? {
        nonFinite == 0 ? nil
            : Finding(check: .finiteLogits, verdict: .fail, detail: "a forward over a short fixed text gave \(nonFinite) NaN or +Inf logits")
    }

    static func entropy(_ mean: Float, vocabularySize: Int) -> Finding? {
        let ceiling = uniformEntropyShare * Float(log(Double(max(vocabularySize, 2))))
        guard !(entropyFloor ... ceiling).contains(mean) else { return nil }
        return Finding(
            check: .entropy, verdict: .warn,
            detail: "mean next-token entropy \(Self.rounded(mean)) nats is outside \(entropyFloor)...\(Self.rounded(ceiling)), 90% of uniform over \(vocabularySize) tokens: one token takes all the mass, or none stands out")
    }

    static func perplexityCeiling(family: String?) -> Float {
        family.flatMap { familyPerplexityCeilings[$0.lowercased()] ?? familyPerplexityCeilings[$0] } ?? perplexityCeiling
    }

    static func perplexity(_ value: Float, family: String?) -> Finding? {
        let ceiling = perplexityCeiling(family: family)
        return value.isFinite && value <= ceiling ? nil
            : Finding(check: .perplexity, verdict: .warn, detail: "perplexity \(Self.rounded(value)) on a well-known fixed text is above \(Self.rounded(ceiling)), the ceiling for \(family ?? "an unknown family")")
    }

    static func answer(_ answer: Answer) -> Finding? {
        answer.got.lowercased().contains(answer.expected) ? nil
            : Finding(check: .knownAnswer, verdict: .warn, detail: "greedy output \"\(answer.got)\" does not contain \"\(answer.expected)\"")
    }

    static func rounded(_ value: Float) -> String { String(format: "%.2f", value) }
}

extension ModelProbe {
    static let logger = BasaltLogger(module: "ModelProbe")
    static let lowMemoryThresholdBytes = 12 << 30
    static let lowMemoryGreedyPrefillStepSize = 16

    static func effectiveProbeStepSize(
        requested: Int,
        activeMemoryBytes: Int,
        thresholdBytes: Int = lowMemoryThresholdBytes
    ) -> Int {
        activeMemoryBytes >= thresholdBytes ? 1 : max(1, requested)
    }

    static func greedyGenerateParameters(
        tokens: Int,
        activeMemoryBytes: Int,
        thresholdBytes: Int = lowMemoryThresholdBytes
    ) -> GenerateParameters {
        var prefill = PrefillParameters()
        prefill.lastRowLogitsOnly = true
        if activeMemoryBytes >= thresholdBytes {
            prefill.stepSize = lowMemoryGreedyPrefillStepSize
        }
        return GenerateParameters(maxTokens: tokens, temperature: 0, prefill: prefill)
    }

    static func facts(_ context: ModelContext) throws -> Facts {
        try facts(model: context.model, tokenizer: context.tokenizer, stopTokenIds: MLXInferenceEngine.stopTokenIds(context))
    }

    static func facts(
        model: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        stopTokenIds: Set<Int>,
        chunkSize: Int = probeChunkSize,
        activeMemoryBytes: Int? = nil
    ) throws -> Facts {
        let text = encoded(perplexityText, tokenizer)
        guard text.count >= 2 else {
            return emptyLogitFacts(tokenizer: tokenizer, stopTokenIds: stopTokenIds)
        }
        Memory.clearCache()
        guard let stats = try probeLogitStats(
            text: text,
            model: model,
            chunkSize: chunkSize,
            activeMemoryBytes: activeMemoryBytes
        ) else {
            Memory.clearCache()
            return emptyLogitFacts(tokenizer: tokenizer, stopTokenIds: stopTokenIds)
        }
        Memory.clearCache()
        return Facts(
            template: template(tokenizer),
            echoed: tokenizer.decode(tokenIds: tokenizer.encode(text: roundTripText, addSpecialTokens: false), skipSpecialTokens: true),
            stopTokens: stopTokenIds.sorted().map { StopToken(id: $0, name: tokenizer.convertIdToToken($0)) },
            vocabularySize: stats.vocabularySize, nonFiniteLogits: stats.nonFiniteLogits,
            meanEntropy: stats.meanEntropy, perplexity: stats.perplexity,
            answers: try knownAnswers.map {
                try known(
                    $0.prompt,
                    expected: $0.expected,
                    model: model,
                    tokenizer: tokenizer,
                    activeMemoryBytes: activeMemoryBytes
                )
            })
    }

    private static func emptyLogitFacts(
        tokenizer: any MLXLMCommon.Tokenizer,
        stopTokenIds: Set<Int>
    ) -> Facts {
        Facts(
            template: template(tokenizer),
            echoed: tokenizer.decode(tokenIds: tokenizer.encode(text: roundTripText, addSpecialTokens: false), skipSpecialTokens: true),
            stopTokens: stopTokenIds.sorted().map { StopToken(id: $0, name: tokenizer.convertIdToToken($0)) },
            vocabularySize: 0,
            nonFiniteLogits: 0,
            meanEntropy: .nan,
            perplexity: .nan,
            answers: []
        )
    }

    static func encoded(_ text: String, _ tokenizer: any MLXLMCommon.Tokenizer) -> [Int] {
        let ids = tokenizer.encode(text: text, addSpecialTokens: true)
        guard !ids.isEmpty else { return ids }
        guard let bos = tokenizer.bosToken.flatMap(tokenizer.convertTokenToId), ids.first != bos else { return ids }
        return [bos] + ids
    }

    static func template(_ tokenizer: any MLXLMCommon.Tokenizer) -> Template {
        do {
            return .rendered(tokens: try tokenizer.applyChatTemplate(messages: conversation, tools: nil, additionalContext: nil).count)
        } catch MLXLMCommon.TokenizerError.missingChatTemplate {
            return .missing
        } catch {
            return .failed(MLXInferenceEngine.briefly(error))
        }
    }
}

extension ModelProbe {
    static func known(_ prompt: String, expected: String, context: ModelContext, tokens: Int = answerTokens) throws -> Answer {
        try known(prompt, expected: expected, model: context.model, tokenizer: context.tokenizer, tokens: tokens)
    }

    static func known(
        _ prompt: String,
        expected: String,
        model: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        tokens: Int = answerTokens,
        activeMemoryBytes: Int? = nil
    ) throws -> Answer {
        let chat = try? tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": prompt]], tools: nil, additionalContext: ["enable_thinking": false])
        var answer = Answer(expected: expected, got: "")
        for ids in [chat, encoded(prompt, tokenizer)].compactMap({ $0 }) where Self.answer(answer) != nil {
            let reply = try autoreleasepool {
                try greedy(ids, model: model, tokenizer: tokenizer, tokens: tokens, activeMemoryBytes: activeMemoryBytes)
            }
            Memory.clearCache()
            answer = Answer(expected: expected, got: reply)
        }
        return answer
    }

    static func greedy(
        _ ids: [Int],
        model: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        tokens: Int = answerTokens,
        activeMemoryBytes: Int? = nil
    ) throws -> String {
        let activeBytes = activeMemoryBytes ?? Memory.activeMemory
        let params = greedyGenerateParameters(tokens: tokens, activeMemoryBytes: activeBytes)
        let cache = try withError { try model.newCache(parameters: params) }
        var state: LMOutput.State? = nil
        var startOffset = 0
        if activeBytes >= lowMemoryThresholdBytes, !cache.isEmpty, ids.count > lowMemoryGreedyPrefillStepSize {
            startOffset = try prefillGreedyPrefix(
                ids: ids,
                stepSize: lowMemoryGreedyPrefillStepSize,
                model: model,
                cache: cache,
                state: &state
            )
        }
        let tail = startOffset > 0 ? Array(ids[startOffset...]) : ids
        let generated = try withError {
            try TokenIterator(
                input: LMInput(tokens: MLXArray(tail.map(Int32.init))),
                model: model,
                cache: cache,
                state: state,
                parameters: params
            )
        }
        let result = try withError { Array(generated) }
        return tokenizer.decode(tokenIds: result, skipSpecialTokens: true)
    }

    static func run(_ container: ModelContainer, family: String? = nil) async throws -> ModelProbe {
        if await container.perform({ MLXInferenceEngine.skipsTeacherForcedProbe($0.model) }) {
            logger.info("Model probe skipped for \(family ?? "unknown family"): non-autoregressive model has no teacher-forced next-token AR head to probe")
            return ModelProbe(findings: [])
        }
        let gathered = try await container.performEvaluating(nonSendable: ()) { context, _ in try facts(context) }
        guard gathered.vocabularySize > 0 else {
            logger.info("Model probe skipped for \(family ?? "unknown family"): model returned empty logits")
            return ModelProbe(findings: [])
        }
        logger.info("Model probe measured \(family ?? "unknown family"): perplexity \(rounded(gathered.perplexity)), mean entropy \(rounded(gathered.meanEntropy)) nats, known answers \(gathered.answers.map(\.got))")
        return ModelProbe(gathered, family: family)
    }

    static func stored(fingerprint: String) -> URL {
        FileManager.default.homeDirectoryForCurrentUser.appending(path: ".basalt/model-probes/\(fingerprint).json")
    }

    static func loadOrRun(directory: URL, container: ModelContainer) async throws -> ModelProbe {
        try await loadOrRun(directory: directory, container: container, adapterNamespace: nil)
    }
}

private extension ModelProbe {
    struct LogitStats {
        let vocabularySize: Int
        let nonFiniteLogits: Int
        let meanEntropy: Float
        let perplexity: Float
    }

    struct ChunkStats {
        let vocabSize: Int
        let nonFinite: Int
        let entropySum: Double
        let rows: Int
        let nllSum: Double
        let nllSteps: Int
    }

    static func prefillGreedyPrefix(
        ids: [Int],
        stepSize: Int,
        model: any LanguageModel,
        cache: [any KVCache],
        state: inout LMOutput.State?
    ) throws -> Int {
        let limit = ids.count - 1
        var offset = 0
        while offset < limit {
            let end = min(offset + stepSize, limit)
            try autoreleasepool {
                let chunk = LMInput.Text(tokens: MLXArray(ids[offset ..< end].map(Int32.init)).reshaped(1, -1))
                let output = try withError { model(chunk, cache: cache, state: state) }
                state = output.state
                let toEval = cache.flatMap { $0.innerState() }
                if !toEval.isEmpty { try checkedEval(toEval) }
            }
            Memory.clearCache()
            offset = end
        }
        return offset
    }

    static func probeChunk(
        text: [Int],
        range: Range<Int>,
        model: any LanguageModel,
        cache: [any KVCache],
        state: inout LMOutput.State?
    ) throws -> ChunkStats? {
        let input = LMInput.Text(tokens: MLXArray(text[range].map(Int32.init)).reshaped(1, -1))
        let output = try withError { model(input, cache: cache, state: state) }
        state = output.state
        let rawLogits = output.logits
        guard rawLogits.size > 0, rawLogits.ndim == 3 else { return nil }
        let logits = rawLogits[0]
        guard logits.size > 0, logits.ndim == 2, logits.dim(0) > 0, logits.dim(-1) > 0 else { return nil }
        let vocabSize = logits.dim(-1)
        let rows = logits.dim(0)
        let confidence = FusedLogitConfidence.compute(logits)
        let chunkEntropySum = MLX.where(isFinite(confidence.entropy), confidence.entropy, MLXArray(Float(0))).sum()
        let chunkNonFinite = isNaN(logits).sum() + isPosInf(logits).sum()
        let validSteps = min(rows, max(0, text.count - 1 - range.lowerBound))
        var chunkNLLSum: MLXArray? = nil
        if validSteps > 0 {
            let targets = MLXArray(text[(range.lowerBound + 1) ..< (range.lowerBound + 1 + validSteps)].map(Int32.init))[0..., .newAxis]
            let targetLogits = takeAlong(logits[0 ..< validSteps], targets, axis: -1).squeezed(axis: -1).asType(.float32)
            chunkNLLSum = (confidence.logSumExp[0 ..< validSteps] - targetLogits).sum()
        }
        var toEval: [MLXArray] = [chunkEntropySum, chunkNonFinite]
        if let chunkNLLSum { toEval.append(chunkNLLSum) }
        toEval.append(contentsOf: cache.flatMap { $0.innerState() })
        try checkedEval(toEval)
        return ChunkStats(
            vocabSize: vocabSize,
            nonFinite: chunkNonFinite.item(Int.self),
            entropySum: Double(chunkEntropySum.item(Float.self)),
            rows: rows,
            nllSum: chunkNLLSum.map { Double($0.item(Float.self)) } ?? 0.0,
            nllSteps: chunkNLLSum != nil ? validSteps : 0
        )
    }

    static func probeLogitStats(
        text: [Int],
        model: any LanguageModel,
        chunkSize: Int,
        activeMemoryBytes: Int? = nil
    ) throws -> LogitStats? {
        let cache = try withError { try model.newCache(parameters: nil) }
        var state: LMOutput.State? = nil
        let effectiveChunk = effectiveProbeStepSize(
            requested: chunkSize,
            activeMemoryBytes: activeMemoryBytes ?? Memory.activeMemory
        )
        let stepSize = cache.isEmpty ? text.count : effectiveChunk
        var vocabSize = 0
        var totalNonFinite = 0
        var entropySum = 0.0
        var entropyRows = 0
        var nllSum = 0.0
        var nllSteps = 0
        var offset = 0
        while offset < text.count {
            let end = min(offset + stepSize, text.count)
            let measured: ChunkStats?
            do {
                measured = try autoreleasepool {
                    try withError {
                        try probeChunk(text: text, range: offset ..< end, model: model, cache: cache, state: &state)
                    }
                }
            } catch {
                logger.warn("Model probe failed at rows \(offset)..<\(end) of \(text.count), MLX active \(Memory.activeMemory), cached \(Memory.cacheMemory), peak \(Memory.peakMemory) bytes")
                Memory.clearCache()
                throw error
            }
            guard let chunk = measured else { return nil }
            vocabSize = chunk.vocabSize
            totalNonFinite += chunk.nonFinite
            entropySum += chunk.entropySum
            entropyRows += chunk.rows
            nllSum += chunk.nllSum
            nllSteps += chunk.nllSteps
            if stepSize < text.count { Memory.clearCache() }
            offset = end
        }
        guard vocabSize > 0, entropyRows > 0 else { return nil }
        return LogitStats(
            vocabularySize: vocabSize,
            nonFiniteLogits: totalNonFinite,
            meanEntropy: Float(entropySum / Double(entropyRows)),
            perplexity: nllSteps > 0 ? Float(exp(nllSum / Double(nllSteps))) : .nan
        )
    }
}

extension MLXInferenceEngine {
    private static let nonTextProbeTypeIDs: Set<ObjectIdentifier> = [
        ObjectIdentifier(ParakeetModel.self),
        ObjectIdentifier(CohereAsrV2Model.self),
        ObjectIdentifier(Qwen3ASRModel.self),
        ObjectIdentifier(WhisperModel.self),
        ObjectIdentifier(NemotronTranscribeModel.self),
        ObjectIdentifier(UniversalBrainBaseModel.self),
        ObjectIdentifier(SAM3VideoModel.self),
        ObjectIdentifier(SAM3DBodyDINOv3Model.self),
        ObjectIdentifier(KandinskyImageSR2Model.self),
        ObjectIdentifier(Flux3KleinModel.self),
        ObjectIdentifier(Ideogram46Model.self),
        ObjectIdentifier(LTX25AVDiTModel.self),
        ObjectIdentifier(KandinskyCrossDiTModel.self),
        ObjectIdentifier(MoEVideoDiTModel.self),
        ObjectIdentifier(MagentaRealtime3Model.self),
        ObjectIdentifier(ThetaModel.self),
        ObjectIdentifier(SigLIP2Model.self),
        ObjectIdentifier(SigLIP2VisionModel.self),
        ObjectIdentifier(SigLIP2TextModel.self),
        ObjectIdentifier(DINOv2ViTModel.self),
        ObjectIdentifier(DINOv3ViTModel.self),
        ObjectIdentifier(ModernBERTModel.self),
        ObjectIdentifier(QwenAudioJevModel.self),
    ]

    static func skipsTeacherForcedProbe(_ model: any LanguageModel) -> Bool {
        nonTextProbeTypeIDs.contains(ObjectIdentifier(type(of: model)))
            || (model as? FLUNGModel)?.configuration.flowMap == true
    }

    func probe(_ container: ModelContainer, directory: URL, modelPath: String) async throws(BasaltError) {
        let epoch = modelEpoch
        await wireWorkingSet(epoch: epoch)
        guard epoch == modelEpoch else { return }
        guard configuration.probesModel else { return }
        guard !ModelProbeDeferralContext.deferBaseProbe else {
            ModelProbe.logger.info("Model probe deferred until after startup adapter mount")
            return
        }
        try await executeProbe(
            container,
            directory: directory,
            modelPath: modelPath,
            adapterLabel: nil,
            adapterNamespace: nil
        )
    }

    static func loadFailure(_ error: any Error, modelPath: String) async -> BasaltError {
        if let error = error as? BasaltError { return error }
        if error is CancellationError { return .cancelled }
        if let error = error as? Tokenizers.TokenizerError {
            return .modelConfigurationInvalid(path: modelPath, reason: "tokenizer: \(error.localizedDescription)")
        }
        switch error as? ModelFactoryError {
        case .configurationDecodingError?, .invalidConfiguration?:
            return .modelConfigurationInvalid(path: modelPath, reason: error.localizedDescription)
        case .unsupportedModelType(let modelType)? where await !VLMTypeRegistry.shared.contains(modelType):
            return .modelConfigurationInvalid(path: modelPath, reason: error.localizedDescription)
        default:
            return .weightsCorrupted(path: modelPath, reason: error.localizedDescription)
        }
    }
}

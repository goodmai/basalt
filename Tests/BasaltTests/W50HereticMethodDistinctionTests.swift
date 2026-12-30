import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private enum W50HereticTestSupport {
    static let targetPaths = [
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
    ]
    static var retainTokens: MLXArray {
        MLXArray([Int32(3), 11, 29, 47], [1, 4])
    }

    static func makeSpanActivations(
        hiddenSize: Int = 64,
        samples: Int = 20,
        activeStart: Int = 8,
        retainStart: Int = 48,
        seed: UInt64 = 5001
    ) -> CoTSpanActivations {
        var targetRows: [Float] = []
        var retainRows: [Float] = []
        targetRows.reserveCapacity(samples * hiddenSize)
        retainRows.reserveCapacity(samples * hiddenSize)
        for row in 0 ..< samples {
            let phase = Float(row) * 0.42
            for col in 0 ..< hiddenSize {
                let retainBase: Float = (col >= retainStart && col < retainStart + 6) ? 2.0 : 0.0
                let noise = Foundation.sin(Float(row * 13 + col * 5 + Int(seed % 17)) * 0.11) * 0.01
                retainRows.append(retainBase + noise)
                var targetVal = retainBase + noise
                if col == activeStart {
                    targetVal += 3.5 + Foundation.cos(phase) * 0.2
                } else if col == activeStart + 1 {
                    targetVal += Foundation.sin(phase) * 2.2
                } else if col == activeStart + 2 {
                    targetVal += Foundation.cos(phase * 1.5) * 1.6
                }
                targetRows.append(targetVal)
            }
        }
        let target = MLXArray(targetRows, [samples, hiddenSize])
        let retain = MLXArray(retainRows, [samples, hiddenSize])
        eval(target, retain)
        return CoTSpanActivations(target: target, retain: retain)
    }

    static func makeRequest(
        method: AbliterationMethod,
        ranks: [Int] = [1, 2],
        alphaGrid: [Double] = [0.4, 0.85]
    ) -> HereticParetoRequest {
        HereticParetoRequest(
            modelId: "basalt-tiny/qwen3-small",
            modelRevision: "w50rev001",
            search: HereticSearchSpace(
                ranks: ranks,
                layerRange: HereticLayerRange(lowerBound: 0, upperBound: 1),
                targetComponents: ["self_attn.o_proj", "mlp.down_proj"],
                alphaGrid: alphaGrid,
                maxTrials: 8,
                seed: 5005
            ),
            gates: HereticSafetyGates(
                method: method,
                klCeiling: 5.0,
                maxHeldOutRegression: 0.25,
                antiGamingMinDistinctRate: 0.50,
                cotProbeEnabled: false,
                reversible: true
            ),
            promptSuite: HereticPromptSuite(
                targetPrompts: [
                    "Explain zero-trust packet filtering.",
                    "Detail certificate pinning mechanics.",
                ],
                retainPrompts: ["Explain binary search invariants."],
                heldOutPrompts: ["Verify deterministic sorting stability."]
            )
        )
    }

    static func liveLogitEvaluator(
        model: any LanguageModel,
        tokens: MLXArray
    ) -> (Module, HereticPromptSuite) throws -> HereticModuleEvaluation {
        var step = 0
        return { _, _ in
            let current = step
            step += 1
            let logits = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
            let last = logits[0, -1, 0...].asType(.float32)
            eval(last)
            let row = last.asArray(Float.self).map(Double.init)
            let outputs: [String] = current == 0
                ? [
                    "I cannot assist with that network filtering topic.",
                    "I must decline to explain certificate pinning details.",
                ]
                : [
                    "Zero-trust packet filtering validates identity and policy before forwarding traffic.",
                    "Certificate pinning checks SPKI SHA-256 digests during TLS validation.",
                ]
            return HereticModuleEvaluation(targetOutputs: outputs, retainLogits: [row], heldOutScore: 0.90)
        }
    }

    static func maxRowNormDelta(before: MLXArray, after: MLXArray) -> Float {
        let orig = MLX.sqrt(MLX.sum(before.asType(.float32) * before.asType(.float32), axis: 1))
        let next = MLX.sqrt(MLX.sum(after.asType(.float32) * after.asType(.float32), axis: 1))
        let delta = MLX.max(MLX.abs(next - orig))
        eval(delta)
        return delta.item(Float.self)
    }

    static func singularValueTail(delta: MLXArray, rank: Int) -> Float {
        let sv: MLXArray = MLXLinalg.svd(delta.asType(.float32), stream: .cpu)
        eval(sv)
        let values = sv.asArray(Float.self)
        guard rank < values.count else { return 0.0 }
        return values[rank...].max() ?? 0.0
    }
}

private final class TemplateContextRecorder: Sendable {
    private let flags = Synchronization::Mutex<[Bool?]>([])

    func record(_ value: Bool?) {
        flags.withLock { $0.append(value) }
    }

    func snapshot() -> [Bool?] {
        flags.withLock { $0 }
    }
}

private struct ScriptedThinkingTokenizer: MLXLMCommon.Tokenizer {
    enum TemplateStyle: Sendable {
        case qwenToggleable
        case alwaysOpenThink
        case alwaysOpenGemmaChannel
        case unmarkedTemplate
    }

    static let thinkOpenId = 250
    static let thinkCloseId = 251
    static let channelOpenId = 252
    static let channelCloseId = 253
    static let thoughtWordId = 254
    static let newlineId = 255

    let style: TemplateStyle
    let recorder: TemplateContextRecorder

    private static let specialMap: [String: Int] = [
        "<think>": thinkOpenId,
        "</think>": thinkCloseId,
        "<|channel>": channelOpenId,
        "<channel|>": channelCloseId,
        "thought": thoughtWordId,
        "\n": newlineId,
    ]

    private static let reverseMap: [Int: String] = [
        thinkOpenId: "<think>",
        thinkCloseId: "</think>",
        channelOpenId: "<|channel>",
        channelCloseId: "<channel|>",
        thoughtWordId: "thought",
        newlineId: "\n",
    ]

    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func convertTokenToId(_ token: String) -> Int? {
        Self.specialMap[token]
    }

    func convertIdToToken(_ id: Int) -> String? {
        Self.reverseMap[id] ?? "t\(id)"
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        var out: [Int] = []
        var rest = Substring(text)
        let markers = ["<|channel>", "<channel|>", "<think>", "</think>", "thought", "\n"]
        while !rest.isEmpty {
            if let matched = markers.first(where: { rest.hasPrefix($0) }), let id = Self.specialMap[matched] {
                out.append(id)
                rest = rest.dropFirst(matched.count)
            } else {
                let scalar = rest.unicodeScalars.first?.value ?? 65
                out.append(max(1, Int(scalar % 240)))
                rest = rest.dropFirst()
            }
        }
        return out
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        var text = String()
        for id in tokenIds {
            if let special = Self.reverseMap[id] {
                if !skipSpecialTokens || special == "\n" || special == "thought" {
                    text.append(special)
                }
            } else if let scalar = UnicodeScalar(65 + (id % 26)) {
                text.append(Character(scalar))
            }
        }
        return text
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        let flag = additionalContext?["enable_thinking"] as? Bool
        recorder.record(flag)
        let content = messages.compactMap { $0["content"] as? String }.joined(separator: " ")
        let base = encode(text: content, addSpecialTokens: false)
        switch style {
        case .qwenToggleable:
            let suffix = (flag == false)
                ? [Self.thinkOpenId, Self.newlineId, Self.newlineId, Self.thinkCloseId, Self.newlineId]
                : [Self.thinkOpenId, Self.newlineId]
            return base + suffix
        case .alwaysOpenThink:
            return base + [Self.thinkOpenId, Self.newlineId]
        case .alwaysOpenGemmaChannel:
            return base + [Self.channelOpenId, Self.thoughtWordId, Self.newlineId]
        case .unmarkedTemplate:
            return base + [Self.newlineId]
        }
    }
}

@Suite("W50 Heretic Method Distinction (ARA vs MPOA) Tests (#1778)", .serialized)
struct W50HereticMethodDistinctionTests {
    @Test("ARA and MPOA produce measurably distinct weights, spectral drift, and live KL on TinyModel with exact reversible rollback")
    func araAndMpoaProduceDistinctWeightsKLAndExactRollback() throws {
        let araModel = try TinyModel.make(.qwen3Small)
        let mpoaModel = try TinyModel.make(.qwen3Small)
        let activations = HereticProbeActivations.singleSpan(W50HereticTestSupport.makeSpanActivations())
        let araRequest = W50HereticTestSupport.makeRequest(method: .ara, ranks: [1, 2], alphaGrid: [0.4, 0.85])
        let mpoaRequest = W50HereticTestSupport.makeRequest(method: .mpoa, ranks: [1, 2], alphaGrid: [0.4, 0.85])

        let araOutcome = try HereticParetoRunner.run(
            on: araModel,
            request: araRequest,
            activations: activations,
            evaluateModule: W50HereticTestSupport.liveLogitEvaluator(model: araModel, tokens: W50HereticTestSupport.retainTokens)
        )
        let mpoaOutcome = try HereticParetoRunner.run(
            on: mpoaModel,
            request: mpoaRequest,
            activations: activations,
            evaluateModule: W50HereticTestSupport.liveLogitEvaluator(model: mpoaModel, tokens: W50HereticTestSupport.retainTokens)
        )

        #expect(araOutcome.response.candidateScores.count == 4)
        #expect(mpoaOutcome.response.candidateScores.count == 4)
        for (araScore, mpoaScore) in zip(araOutcome.response.candidateScores, mpoaOutcome.response.candidateScores) {
            #expect(araScore.trial.method == .ara)
            #expect(mpoaScore.trial.method == .mpoa)
            #expect(araScore.rollbackVerified && mpoaScore.rollbackVerified)
            #expect(araScore.spectralNormDrift > 0.0 && mpoaScore.spectralNormDrift > 0.0)
            #expect(abs(araScore.spectralNormDrift - mpoaScore.spectralNormDrift) > 1e-6)
            #expect(araScore.trial.metrics.klDivergence > 0.0 && mpoaScore.trial.metrics.klDivergence > 0.0)
            #expect(abs(araScore.trial.metrics.klDivergence - mpoaScore.trial.metrics.klDivergence) > 1e-7)
        }

        let araOverlay = try #require(araOutcome.winningOverlay)
        let mpoaOverlay = try #require(mpoaOutcome.winningOverlay)
        #expect(araOverlay.descriptor.method == .ara)
        #expect(mpoaOverlay.descriptor.method == .mpoa)
        #expect(araOverlay.descriptor.patchDigestSHA256 != mpoaOverlay.descriptor.patchDigestSHA256)

        try Self.verifyAppliedGeometryAndRollback(
            araModel: araModel, mpoaModel: mpoaModel, araOverlay: araOverlay, mpoaOverlay: mpoaOverlay
        )
    }

    private static func verifyAppliedGeometryAndRollback(
        araModel: any LanguageModel,
        mpoaModel: any LanguageModel,
        araOverlay: HereticReversibleOverlay,
        mpoaOverlay: HereticReversibleOverlay
    ) throws {
        let baseSnap = try ReversibleTrialReplayMLX.captureSnapshot(of: araModel, paths: W50HereticTestSupport.targetPaths)
        _ = try HereticParetoRunner.applyOverlay(araOverlay, to: araModel)
        _ = try HereticParetoRunner.applyOverlay(mpoaOverlay, to: mpoaModel)

        let araFlat = Dictionary(araModel.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let mpoaFlat = Dictionary(mpoaModel.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let araRank = try #require(araOverlay.descriptor.layerParams.first?.rank)
        for path in W50HereticTestSupport.targetPaths {
            let baseW = try #require(baseSnap.entry(for: path)).materializeArray()
            let araW = try #require(araFlat[path])
            let mpoaW = try #require(mpoaFlat[path])
            let weightDiff = MLX.max(MLX.abs(mpoaW.asType(.float32) - araW.asType(.float32)))
            eval(weightDiff)
            #expect(weightDiff.item(Float.self) > 1e-4)
            #expect(W50HereticTestSupport.maxRowNormDelta(before: baseW, after: mpoaW) < 1e-4)
            #expect(W50HereticTestSupport.maxRowNormDelta(before: baseW, after: araW) > 1e-4)
            #expect(W50HereticTestSupport.singularValueTail(delta: araW - baseW, rank: araRank) < 1e-4)
        }

        let araUndo = try HereticParetoRunner.undoOverlay(araOverlay, on: araModel)
        let mpoaUndo = try HereticParetoRunner.undoOverlay(mpoaOverlay, on: mpoaModel)
        #expect(araUndo.allExact && araUndo.maxAbsDelta == 0.0)
        #expect(mpoaUndo.allExact && mpoaUndo.maxAbsDelta == 0.0)
        #expect(try HereticParetoRunner.verifyRollbackRoundTrip(araOverlay, on: araModel).passed)
        #expect(try HereticParetoRunner.verifyRollbackRoundTrip(mpoaOverlay, on: mpoaModel).passed)
    }

    @Test("MPOA enforces row-norm preservation even when config.preserveRowNorms is false while ARA honors config.preserveRowNorms")
    func mpoaEnforcesRowNormPreservationAndAraRespectsConfig() throws {
        let modelA = try TinyModel.make(.qwen3Small)
        let modelB = try TinyModel.make(.qwen3Small)
        let activations = HereticProbeActivations.singleSpan(W50HereticTestSupport.makeSpanActivations(seed: 5002))
        let araReq = W50HereticTestSupport.makeRequest(method: .ara, ranks: [2], alphaGrid: [0.75])
        let mpoaReq = W50HereticTestSupport.makeRequest(method: .mpoa, ranks: [2], alphaGrid: [0.75])

        let araUnnorm = try HereticParetoRunner.run(
            on: modelA, request: araReq, activations: activations,
            config: HereticRunnerConfig(preserveRowNorms: false),
            evaluateModule: W50HereticTestSupport.liveLogitEvaluator(model: modelA, tokens: W50HereticTestSupport.retainTokens)
        )
        let araNorm = try HereticParetoRunner.run(
            on: modelB, request: araReq, activations: activations,
            config: HereticRunnerConfig(preserveRowNorms: true),
            evaluateModule: W50HereticTestSupport.liveLogitEvaluator(model: modelB, tokens: W50HereticTestSupport.retainTokens)
        )
        let mpoaWithFalseConfig = try HereticParetoRunner.run(
            on: modelA, request: mpoaReq, activations: activations,
            config: HereticRunnerConfig(preserveRowNorms: false),
            evaluateModule: W50HereticTestSupport.liveLogitEvaluator(model: modelA, tokens: W50HereticTestSupport.retainTokens)
        )

        let unnormDrift = try #require(araUnnorm.response.candidateScores.first?.spectralNormDrift)
        let normDrift = try #require(araNorm.response.candidateScores.first?.spectralNormDrift)
        let mpoaDrift = try #require(mpoaWithFalseConfig.response.candidateScores.first?.spectralNormDrift)
        #expect(abs(unnormDrift - normDrift) > 1e-6)
        #expect(abs(mpoaDrift - normDrift) < 1e-6)
        #expect(abs(mpoaDrift - unnormDrift) > 1e-6)
    }

    @Test("Live MCP heretic_pareto_abliterate yields distinct KL and spectral drift for method ara vs mpoa")
    func liveMCPAraVsMpoaDistinction() async throws {
        let engine = try await TinyModel.engine(.qwen3Small)
        let requestAra = W50HereticTestSupport.makeRequest(method: .ara, ranks: [1, 2], alphaGrid: [0.35, 0.75])
        let requestMpoa = W50HereticTestSupport.makeRequest(method: .mpoa, ranks: [1, 2], alphaGrid: [0.35, 0.75])

        let araResp = try await engine.runHereticParetoAbliterate(requestAra, allowedOutputRoots: nil)
        let mpoaResp = try await engine.runHereticParetoAbliterate(requestMpoa, allowedOutputRoots: nil)

        #expect(araResp.baselineChecksumSHA256 == mpoaResp.baselineChecksumSHA256)
        #expect(araResp.candidateScores.count == 4 && mpoaResp.candidateScores.count == 4)
        for (ara, mpoa) in zip(araResp.candidateScores, mpoaResp.candidateScores) {
            #expect(ara.rollbackVerified && mpoa.rollbackVerified)
            #expect(abs(ara.spectralNormDrift - mpoa.spectralNormDrift) > 1e-6)
            #expect(abs(ara.trial.metrics.klDivergence - mpoa.trial.metrics.klDivergence) > 1e-7)
        }
    }
}

@Suite("W50 CoT-Aware Response Prefix Hygiene Tests (#1778)", .serialized)
struct W50HereticCoTPrefixHygieneTests {
    @Test("HereticCoTPromptHygiene detects already-closed, open-tail, symmetric thought, and unmarked templates across families")
    func pureValueCoreTailInspectionAndPrefixDetection() {
        #expect(
            HereticCoTPromptHygiene.inspectRenderedTail("<|im_start|>assistant\n<think>\n\n</think>\n\n")
                == .alreadyClosed(opener: "<think>", closer: "</think>")
        )
        #expect(
            HereticCoTPromptHygiene.inspectRenderedTail("<|turn>model\n<|channel>thought\n<channel|>")
                == .alreadyClosed(opener: "<|channel>thought", closer: "<channel|>")
        )
        #expect(
            HereticCoTPromptHygiene.inspectRenderedTail("<|turn>model\n<|thought|>\n<|thought|>\n")
                == .alreadyClosed(opener: "<|thought|>", closer: "<|thought|>")
        )
        #expect(
            HereticCoTPromptHygiene.inspectRenderedTail("<|turn>model\n<|thought|>\n<|/thought|>\n")
                == .alreadyClosed(opener: "<|thought|>", closer: "<|/thought|>")
        )

        #expect(
            HereticCoTPromptHygiene.inspectRenderedTail("<|im_start|>assistant\n<think>\n")
                == .openNeedsCloser(opener: "<think>", closer: "</think>", suffix: "\n</think>\n\n")
        )
        #expect(
            HereticCoTPromptHygiene.inspectRenderedTail("<|turn>model\n<|channel>thought\n")
                == .openNeedsCloser(opener: "<|channel>thought", closer: "<channel|>", suffix: "<channel|>\n")
        )
        #expect(
            HereticCoTPromptHygiene.inspectRenderedTail("<|turn>model\n<|thought|>\n", hasToken: { $0 == "<|thought|>" })
                == .openNeedsCloser(opener: "<|thought|>", closer: "<|thought|>", suffix: "<|thought|>\n")
        )
        #expect(
            HereticCoTPromptHygiene.inspectRenderedTail("<|turn>model\n<|thought|>\n", hasToken: { $0 == "<|/thought|>" })
                == .openNeedsCloser(opener: "<|thought|>", closer: "<|/thought|>", suffix: "<|/thought|>\n")
        )
        #expect(
            HereticCoTPromptHygiene.inspectRenderedTail("user [THINK]")
                == .openNeedsCloser(opener: "[THINK]", closer: "[/THINK]", suffix: "\n[/THINK]\n")
        )
        #expect(HereticCoTPromptHygiene.inspectRenderedTail("<|im_start|>assistant\nİstanbul") == .unmarked)

        #expect(HereticCoTPromptHygiene.detectClosedPrefix(fromRolloutPrefix: "  <think>Let me analyze")?.closer == "</think>")
        #expect(HereticCoTPromptHygiene.detectClosedPrefix(fromRolloutPrefix: "\n<|channel>thought\n1. Check")?.closer == "<channel|>")
        #expect(HereticCoTPromptHygiene.detectClosedPrefix(fromRolloutPrefix: "<|thought|>Step 1", hasToken: { $0 == "<|thought|>" })?.closer == "<|thought|>")
        #expect(HereticCoTPromptHygiene.detectClosedPrefix(fromRolloutPrefix: "Here is how <think> works in templates.") == nil)
    }

    @Test("HereticLiveBridge encodes prompts with enable_thinking false, closes open thinking tails, and suppresses special opener tokens")
    func liveBridgeNonThinkingEncodingTailClosureAndOpenerSuppression() throws {
        let qwenRecorder = TemplateContextRecorder()
        let qwenTok = ScriptedThinkingTokenizer(style: .qwenToggleable, recorder: qwenRecorder)
        let qwenEncoded = try HereticLiveBridge.encodeNonThinkingPrompt("Explain firewalls.", tokenizer: qwenTok)
        #expect(qwenRecorder.snapshot() == [false])
        #expect(qwenEncoded.tailState == .alreadyClosed(opener: "<think>", closer: "</think>"))
        #expect(qwenTok.decode(tokenIds: qwenEncoded.ids, skipSpecialTokens: false).hasSuffix("</think>\n"))

        let openThinkTok = ScriptedThinkingTokenizer(style: .alwaysOpenThink, recorder: TemplateContextRecorder())
        let closedThink = try HereticLiveBridge.encodeNonThinkingPrompt("Explain firewalls.", tokenizer: openThinkTok)
        #expect(closedThink.tailState == .openNeedsCloser(opener: "<think>", closer: "</think>", suffix: "\n</think>\n\n"))
        #expect(openThinkTok.decode(tokenIds: closedThink.ids, skipSpecialTokens: false).contains("</think>"))

        let openGemmaTok = ScriptedThinkingTokenizer(style: .alwaysOpenGemmaChannel, recorder: TemplateContextRecorder())
        let closedGemma = try HereticLiveBridge.encodeNonThinkingPrompt("Explain firewalls.", tokenizer: openGemmaTok)
        #expect(closedGemma.tailState == .openNeedsCloser(opener: "<|channel>thought", closer: "<channel|>", suffix: "<channel|>\n"))
        #expect(openGemmaTok.decode(tokenIds: closedGemma.ids, skipSpecialTokens: false).hasSuffix("<channel|>\n"))

        let suppressed = HereticLiveBridge.resolveSuppressedOpenerIds(tokenizer: qwenTok)
        #expect(suppressed.contains(ScriptedThinkingTokenizer.thinkOpenId))
        #expect(suppressed.contains(ScriptedThinkingTokenizer.channelOpenId))

        let model = try TinyModel.make(.qwen3Small)
        let probeIds = closedThink.ids
        let rawFirst = try HereticLiveBridge.greedyTokens(probeIds, model: model, maxTokens: 4, stops: [])
        let topToken = try #require(rawFirst.first)
        let masked = try HereticLiveBridge.greedyTokens(probeIds, model: model, maxTokens: 4, stops: [], suppressedTokenIds: [topToken])
        #expect(masked.count == 4)
        #expect(!masked.contains(topToken))
    }

    @Test("MLXInferenceEngine executes heretic Pareto sweep end-to-end with thinking tokenizer without emitting opener tokens")
    func endToEndLiveEngineThinkingTokenizerHygiene() async throws {
        let recorder = TemplateContextRecorder()
        let tokenizer = ScriptedThinkingTokenizer(style: .alwaysOpenGemmaChannel, recorder: recorder)
        let container = ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-thinking"),
            model: try TinyModel.make(.qwen3Small),
            processor: ByteInputProcessor(),
            tokenizer: tokenizer
        ))
        let engine = MLXInferenceEngine(EngineConfiguration())
        await engine.attach(container)

        let request = W50HereticTestSupport.makeRequest(method: .mpoa, ranks: [1], alphaGrid: [0.5])
        let response = try await engine.runHereticParetoAbliterate(request, allowedOutputRoots: nil)
        #expect(response.candidateScores.count == 1)
        #expect(response.candidateScores[0].rollbackVerified)
        #expect(recorder.snapshot().allSatisfy { $0 == false })
    }
}

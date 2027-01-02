import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

@Suite("Feature matrix: on every tiny family a feature leaves greedy output unchanged, or reports itself off and falls back (#327)", .serialized)
struct FeatureMatrixTests {
    enum Feature: String, CaseIterable, Sendable {
        case lookup, mtp, cacheBlend, kvZones, headSplit, headSplitZoned, quest, kvSharedRow

        func applies(to family: TinyModel.Family) -> Bool {
            switch self {
            case .lookup: ![.qwen35Moe, .qwen3Next, .lfm2Moe, .sigmoidMoe, .bailingHybrid, .rwkv7, .retnet, .xlstm, .mamba3Siso, .mamba3Mimo, .gdn2, .tttLinear, .tttMlp, .titans, .lact, .aliceAI, .raon1Nano, .raon1Mini, .qwen4, .qwen4Exp, .qwen4Exp256, .qwen4ExpLatent].contains(family)
            case .mtp: [.qwen35, .prism, .gemma4Unified, .aliceAI].contains(family)
            case .cacheBlend: [.qwen3, .qwen3HeadDim32].contains(family)
            case .kvZones: [.qwen3HeadDim32, .qwen3Next, .hunyuanV1Dense, .gemma4KEqV, .gemma4KEqV512, .deepseekVLV2, .museGlimmer30BScale].contains(family)
            case .headSplit, .headSplitZoned: [.qwen3HeadDim32, .qwen3Next, .hunyuanV1Dense, .deepseekVLV2].contains(family)
            case .quest: ![.lastKV, .gemma4, .gemma4Moe, .gemma4Unified, .flint, .inkling2Loop, .bailingHybrid, .rwkv7, .retnet, .xlstm, .mamba3Siso, .mamba3Mimo, .tttLinear, .tttMlp, .titans, .lact, .plt, .deepseekV3, .deepseekV4, .hyV4Flash, .llama4, .kimiK2, .frontierSparseMoE, .gigachatAudio, .gigachat4, .gigachat35Omni, .raon1Nano, .raon1Mini, .qwen4, .qwen4Exp, .qwen4Exp256, .qwen4ExpLatent, .qwen4Moe, .photon, .mirage, .hnet].contains(family)
            case .kvSharedRow: [.gemma4KEqV, .gemma4KEqV512].contains(family)
            }
        }

        func makeEngine() -> MLXInferenceEngine {
            let bytes = FeatureMatrixTests.promptCacheBytes
            return switch self {
            case .lookup: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, speculativeLookup: true))
            case .mtp: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, mtp: true))
            case .cacheBlend: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, cacheBlendRatio: 0.15))
            case .kvZones: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, kvPrecision: .q8, kvZones: .standard))
            case .headSplit: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, kvHeadSplit: 0.5))
            case .headSplitZoned: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, kvPrecision: .k8v4, kvZones: .standard, kvHeadSplit: 0.5))
            case .quest: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, questTopK: 2))
            case .kvSharedRow: MLXInferenceEngine(EngineConfiguration(promptCacheBytes: bytes, kvSharedRow: true))
            }
        }

        func prepare(_ engine: MLXInferenceEngine, _ container: ModelContainer, _ family: TinyModel.Family) async throws {
            switch self {
            case .mtp where family == .gemma4Unified:
                await engine.useMTPDrafter(in: container) { _ in try? Gemma4AssistantMTPTests.drafter() }
            case .mtp where family == .aliceAI:
                await engine.useMTPDrafter(in: container) { ctx in
                    guard let alice = ctx.model as? AliceAIModel else { return nil }
                    return withRandomState(MLXRandom.RandomState(seed: 9824)) {
                        GreedyDraftingMTPDrafter(AliceAIMTPDraftModel(alice.configuration))
                    }
                }
            case .mtp where applies(to: family):
                await engine.useMTPDrafter(in: container) { _ in try? GreedyDraftingMTPDrafter(MTPPromptCacheTests.head()) }
            case .kvZones: await engine.probeKVZones()
            case .headSplit: try await FeatureMatrixTests.probeHeads(engine, container, storingScores: applies(to: family))
            case .headSplitZoned:
                await engine.probeKVZones()
                try await FeatureMatrixTests.probeHeads(engine, container, storingScores: applies(to: family))
            case .quest: await engine.probeQuest()
            case .kvSharedRow: await engine.probeKEqVRow(config: try JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
            case .lookup, .mtp, .cacheBlend: break
            }
        }

        func reportsOn(_ engine: MLXInferenceEngine, _ replies: [GenerationResponse]) async -> Bool {
            switch self {
            case .lookup, .mtp: return replies.contains { $0.draftTokens != nil }
            case .cacheBlend:
                let store = await engine.cacheBlend
                return (store?.chunkCount ?? 0) > 0
            case .kvZones: return await engine.supportsKVZones
            case .headSplit: return await engine.kvHeadMask != nil
            case .headSplitZoned:
                let (mask, zones) = await (engine.kvHeadMask, engine.supportsKVZones)
                return mask != nil && zones
            case .quest: return await engine.questApplies
            case .kvSharedRow:
                let leasedRows = await engine.readPromptCaches { !$0.rowTemplates.isEmpty }
                return await engine.kvSharedRowApplies && leasedRows
            }
        }
    }

    static let promptCacheBytes = 1 << 26
    static let families = TinyModel.Family.allCases.filter { $0 != .qwen3Small && $0.decodesTokenByToken && $0.joinsSweeps }

    static var turns: [GenerationRequest] {
        [greedy(Conversation.firstTurn, key: nil, maxTokens: 16), greedy(Conversation.firstTurn, key: "matrix", maxTokens: 16),
         greedy(Conversation.afterToolCall, key: "matrix")]
    }

    static func run(_ family: TinyModel.Family, _ feature: Feature?) async throws -> (engine: MLXInferenceEngine, replies: [GenerationResponse]) {
        let container = try TinyModel.container(family)
        let engine = feature?.makeEngine() ?? MLXInferenceEngine(EngineConfiguration(promptCacheBytes: promptCacheBytes))
        await engine.attach(container)
        try await feature?.prepare(engine, container, family)
        var replies: [GenerationResponse] = []
        for request in turns { replies.append(try await engine.generate(request: request)) }
        return (engine, replies)
    }

    static func probeHeads(_ engine: MLXInferenceEngine, _ container: ModelContainer, storingScores: Bool) async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: "feature-matrix-\(UUID().uuidString)")
        let stored = KVHeadClassifier.storedSelection(for: directory, ratio: 0.5)
        defer { try? FileManager.default.removeItem(at: stored) }
        var fixture: Data?
        if storingScores {
            let heads = try await container.performEvaluating(nonSendable: ()) { context, _ in
                try KVHeadClassifier.attentionHeads(model: context.model)
            }
            try #require(heads.contains { $0 > 1 })
            let mask = KVHeadMask(retrieval: heads.map { _ in [0] })
            let selection = KVHeadSelection(mask: mask, meanKL: 0, answersKept: true)
            try #require(selection.fits(heads))
            let data = try JSONEncoder().encode(selection)
            try FileManager.default.createDirectory(at: stored.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: stored, options: .atomic)
            fixture = data
        }
        await engine.probeKVHeads(directory: directory)
        if let fixture {
            #expect(try Data(contentsOf: stored) == fixture)
        }
    }

    @Test("A plain first turn, a cached first turn and a second turn reusing it decode the same greedy text with the feature on; the feature reports itself on exactly where it applies",
          .timeLimit(.minutes(5)), arguments: families.filter { !groupedFamilies.contains($0) })
    func featureLeavesGreedyOutputUnchanged(family: TinyModel.Family) async throws {
        try await checkGreedyOutput(family, features: Feature.allCases)
    }

    static let groupedFamilies = families.filter { $0 == .inkling2Loop || $0 == .dory2 }

    static var featureGroups: [[Feature]] {
        let features = Feature.allCases
        let size = 3
        return stride(from: 0, to: features.count, by: size).map {
            Array(features.dropFirst($0).prefix(size))
        }
    }

    @Test("Inkling2 Loop and Dory2 preserve greedy output and report feature applicability across all three turns",
          .timeLimit(.minutes(5)), arguments: groupedFamilies, featureGroups)
    func featureLeavesGreedyOutputUnchangedInGroups(family: TinyModel.Family, features: [Feature]) async throws {
        try await checkGreedyOutput(family, features: features)
    }

    private func checkGreedyOutput(_ family: TinyModel.Family, features: [Feature]) async throws {
        let plain = try await Self.run(family, nil).replies
        for feature in features {
            let (engine, replies) = try await Self.run(family, feature)
            #expect(replies.map(\.generatedText) == plain.map(\.generatedText), "\(feature) on \(family)")
            let applies = feature.applies(to: family)
            let reported = await feature.reportsOn(engine, replies)
            if feature == .lookup {
                #expect(applies || !reported, "lookup drafted on \(family), which it must decode plainly")
            } else {
                #expect(reported == applies, "\(feature) on \(family) reported \(reported ? "on" : "off")")
            }
            if feature == .cacheBlend || feature == .kvSharedRow || feature == .mtp {
                #expect(replies.map(\.cachedPromptTokens) == plain.map(\.cachedPromptTokens), "\(feature) on \(family)")
            }
        }
    }

    static let soloCacheFamilies: [TinyModel.Family] = [.lastKV, .hnet, .qwen4Exp256, .museGlimmer, .museGlimmerText, .museGlimmer30BScale]

    @Test("Four concurrent requests decoded in one batch each get their solo greedy text, sliding-window families included (#319, #255)",
          .timeLimit(.minutes(1)), arguments: families.filter { ![.inkling2Loop, .rwkv7, .retnet, .xlstm, .mamba3Siso, .mamba3Mimo, .tttLinear, .tttMlp, .titans, .lact, .plt, .aliceAI, .raon1Nano, .raon1Mini, .qwen4, .qwen4Exp, .qwen4ExpLatent, .qwen4Moe, .photon, .deepseekV4, .hyV4Flash, .frontierSparseMoE, .moshi, .mirage].contains($0) && !soloCacheFamilies.contains($0) })
    func batchedDecodeMatchesSolo(family: TinyModel.Family) async throws {
        let expected = try await BatchedRoutingTests.solo(4, family: family)
        let engine = await BatchFixture.engine(try TinyModel.make(family), id: "tiny-\(family)", batchSlots: 4)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker(), gate: GenerationGate(maxConcurrent: 4))
        #expect(try await BatchedRoutingTests.concurrently(orchestrator, count: 4).map(\.text) == expected)
        #expect(await engine.batchedRows == 4)
    }

    @Test("Custom caches fall back to solo decode under concurrent batch slots while matching solo greedy text (#1615)",
          .timeLimit(.minutes(1)), arguments: soloCacheFamilies)
    func concurrentRequestsFallBackToSoloAndMatchGreedyText(family: TinyModel.Family) async throws {
        let expected = try await BatchedRoutingTests.solo(4, family: family)
        let engine = await BatchFixture.engine(try TinyModel.make(family), id: "tiny-\(family)", batchSlots: 4)
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker(), gate: GenerationGate(maxConcurrent: 4))
        #expect(try await BatchedRoutingTests.concurrently(orchestrator, count: 4).map(\.text) == expected)
        #expect(await engine.batchedRows == 0)
    }
}

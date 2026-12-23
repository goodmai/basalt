import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Co-resident Nemotron expert cache budget and post-decide hygiene (#1686)")
struct NemotronCoResidentBudgetTests {
    private static let gib: Int64 = 1_073_741_824
    private static let decision3BitBytes = ByteCount(6_417_224_320)
    private static let cascade3DenseBytes = ByteCount(4_405_000_000)
    private static let cascade3ExpertBytes = ByteCount(12_879_000_000)
    private static let cascade3KVBytes = ByteCount(99_405_004)
    private static let m4Pro24GBWorkingSet = ByteCount(18_186 * 1_048_576)
    private static let host24GB = ExpertArenaHost(
        totalRAMBytes: ByteCount(24 * Self.gib),
        availableMemoryBytes: ByteCount(24 * Self.gib),
        metalWorkingSetBytes: m4Pro24GBWorkingSet
    )
    private static let ownQuestionTemplate = """
    {%- if decision_part != 'question' -%}
    {{- 'SYS\\n<|im_start|>user\\n' -}}
    {%- endif -%}
    {{- decision_content -}}
    {%- if decision_part != 'state' -%}
    {{- '<|im_end|>\\n<|im_start|>assistant\\n<think></think><SPECIAL_253>' -}}
    {%- endif -%}
    """

    @Test("24 GB co-resident Decision-8B-3bit + Cascade-3-3bit clamps explicit 6 GiB cache to preserve >= 3 GB headroom")
    func clampsExplicitCacheOn24GB() throws {
        let explicit = ExpertStreaming(cacheBytes: ByteCount(6 * Self.gib), residentFraction: 0.5)
        let result = CoResidentExpertBudget.clamped(
            streaming: explicit,
            denseWeights: Self.cascade3DenseBytes,
            expertBytes: Self.cascade3ExpertBytes,
            kvBytes: Self.cascade3KVBytes,
            coResidentBytes: Self.decision3BitBytes,
            host: Self.host24GB
        )
        let clampedFrom = try #require(result.clampedFrom)
        let newCache = try #require(result.streaming.cacheBytes)
        #expect(clampedFrom == ByteCount(6 * Self.gib))
        #expect(result.streaming.residentFraction == nil)
        #expect(newCache < ByteCount(6 * Self.gib))
        #expect(newCache > ByteCount(2 * Self.gib))

        let totalResidentBytes = Self.decision3BitBytes.rawValue + Self.cascade3DenseBytes.rawValue + newCache.rawValue
        #expect(totalResidentBytes <= 18_500_000_000)
        #expect(Self.m4Pro24GBWorkingSet.rawValue - totalResidentBytes >= 3_000_000_000)
    }

    @Test("Single-model runs without significant co-resident memory keep their explicit cache override untouched")
    func leavesSingleModelUntouched() {
        let explicit = ExpertStreaming(cacheBytes: ByteCount(6 * Self.gib))
        for coResident in [ByteCount.zero, ByteCount(128 << 20), CoResidentExpertBudget.minCoResidentBytes - ByteCount(1)] {
            let result = CoResidentExpertBudget.clamped(
                streaming: explicit,
                denseWeights: Self.cascade3DenseBytes,
                expertBytes: Self.cascade3ExpertBytes,
                kvBytes: Self.cascade3KVBytes,
                coResidentBytes: coResident,
                host: Self.host24GB
            )
            #expect(result.clampedFrom == nil)
            #expect(result.streaming == explicit)
        }
    }

    @Test("36 GB, 48 GB, and 64 GB hosts keep explicit 6 GiB cache unclamped beside Decision-8B-3bit", arguments: [36, 48, 64])
    func largerHostsKeepExplicitCache(ramGB: Int64) {
        let host = ExpertArenaHost(
            totalRAMBytes: ByteCount(ramGB * Self.gib),
            availableMemoryBytes: ByteCount(ramGB * Self.gib),
            metalWorkingSetBytes: ByteCount((ramGB * 3 / 4) * Self.gib)
        )
        let explicit = ExpertStreaming(cacheBytes: ByteCount(6 * Self.gib))
        let result = CoResidentExpertBudget.clamped(
            streaming: explicit,
            denseWeights: Self.cascade3DenseBytes,
            expertBytes: Self.cascade3ExpertBytes,
            kvBytes: Self.cascade3KVBytes,
            coResidentBytes: Self.decision3BitBytes,
            host: host
        )
        #expect(result.clampedFrom == nil)
        #expect(result.streaming.cacheBytes == ByteCount(6 * Self.gib))
    }

    @Test("Auto-sized expert cache is clamped when co-resident memory leaves less headroom than default 25 percent share")
    func clampsAutoShareWhenTight() throws {
        let auto = ExpertStreaming()
        let result = CoResidentExpertBudget.clamped(
            streaming: auto,
            denseWeights: ByteCount(6 * Self.gib),
            expertBytes: Self.cascade3ExpertBytes,
            kvBytes: Self.cascade3KVBytes,
            coResidentBytes: Self.decision3BitBytes,
            host: Self.host24GB
        )
        let clampedFrom = try #require(result.clampedFrom)
        let newCache = try #require(result.streaming.cacheBytes)
        #expect(clampedFrom > newCache)
        #expect(newCache >= .zero)
    }

    @Test("Overcommitted co-resident footprint clamps cache to zero without overflowing or turning negative")
    func saturatesAtZeroWhenOvercommitted() throws {
        let explicit = ExpertStreaming(cacheBytes: ByteCount(6 * Self.gib))
        let result = CoResidentExpertBudget.clamped(
            streaming: explicit,
            denseWeights: ByteCount(10 * Self.gib),
            expertBytes: Self.cascade3ExpertBytes,
            kvBytes: Self.cascade3KVBytes,
            coResidentBytes: ByteCount(10 * Self.gib),
            host: Self.host24GB
        )
        #expect(try #require(result.clampedFrom) == ByteCount(6 * Self.gib))
        #expect(result.streaming.cacheBytes == .zero)
        #expect(CoResidentExpertBudget.saturatingAdd(ByteCount(Int64.max - 4), ByteCount(16)) == ByteCount(Int64.max))
    }

    @Test("Directory without stacked experts leaves streaming configuration untouched")
    func directoryWithoutExpertsUnchanged() throws {
        let root = FileManager.default.temporaryDirectory.appending(component: "coresident-no-experts-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let explicit = ExpertStreaming(cacheBytes: ByteCount(6 * Self.gib))
        let result = CoResidentExpertBudget.clamped(
            streaming: explicit,
            directory: root,
            kvBytes: Self.cascade3KVBytes,
            coResidentBytes: Self.decision3BitBytes,
            host: Self.host24GB
        )
        #expect(result.clampedFrom == nil)
        #expect(result.streaming == explicit)
    }

    @Test("NemotronDecisionEngine completes repeated decide calls cleanly across consecutive evaluations")
    func decisionEngineRepeatedCallsSucceed() async throws {
        var config = TinyModel.nemotronDecisionConfig
        config.maskTokenId = 253
        config.stateEndTokenId = 254
        config.modelMaxLength = 1_024
        config.maxPositionEmbeddings = 1_024
        let model = try TinyModel.makeNemotronDecision(config: config)
        let manifest = NemotronDecisionManifest(
            labels: [.noul: [.id(10), .id(11)]],
            temperatures: [.noul: 1.0],
            layout: .stateSeesOwnQuestion
        )
        let prompt = try NemotronDecisionPrompt(template: Self.ownQuestionTemplate, maskTokenID: 253)
        let engine = NemotronDecisionEngine(
            model: model,
            tokenizer: ByteTokenizer(),
            prompt: prompt,
            manifest: manifest,
            modelID: "tiny-coresident",
            layout: .stateSeesOwnQuestion
        )
        let request = SystemOneRequest(
            state: "route prompt",
            questions: ["route": SystemOneQuestion(type: .noul, instructions: "needs tool?")],
            calibrated: true
        )
        let first = try await engine.decide(request)
        let second = try await engine.decide(request)
        #expect(first.usage.outputDecodingTokens == 0)
        #expect(first.usage.branchForwardCalls == 1)
        #expect(first.answers["route"]?.noul == second.answers["route"]?.noul)
        await engine.unload()
    }
}

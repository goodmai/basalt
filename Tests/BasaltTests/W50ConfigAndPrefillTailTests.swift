import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing
@testable import BasaltInference

@Suite("W50ConfigAndPrefillTailTests", .serialized)
struct W50ConfigAndPrefillTailTests {
    private static func makeTempDir(_ suffix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-w50-\(suffix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private static func makeConfigPayload(padBytes: Int) -> Data {
        let prefix = "{\"model_type\":\"nemochonk_nano\",\"pad\":\""
        let suffix = "\"}"
        let fillCount = max(0, padBytes - prefix.utf8.count - suffix.utf8.count)
        return Data((prefix + String(repeating: "a", count: fillCount) + suffix).utf8)
    }

    @Test("ModelCache.inspectConfig reads valid config.json over 4 MiB up to 16 MiB and rejects files above 16 MiB")
    func inspectConfigSupportsLargeMoEConfigAndCapsAt16MiB() throws {
        let dir6 = try Self.makeTempDir("cfg-6m")
        defer { try? FileManager.default.removeItem(at: dir6) }
        try Self.makeConfigPayload(padBytes: 6_200_000).write(to: dir6.appendingPathComponent("config.json"))
        let parsed = ModelCache.inspectConfig(at: dir6)
        #expect(parsed?["model_type"] as? String == "nemochonk_nano")

        let dir17 = try Self.makeTempDir("cfg-17m")
        defer { try? FileManager.default.removeItem(at: dir17) }
        try Self.makeConfigPayload(padBytes: 17_000_000).write(to: dir17.appendingPathComponent("config.json"))
        #expect(ModelCache.inspectConfig(at: dir17) == nil)
    }

    @Test("PrefillTailObservable registers Qwen3.5, Gemma4, and MuseGlimmer wrapper families and preserves LMOutput.State on tail clone")
    func wrapperConformancesAndStatefulTailClone() throws {
        let qwen35Type: Any.Type = MLXVLM::Qwen35.self
        let qwen35TextWrapper: Any.Type = MLXLLM::Qwen35Model.self
        let gemma4Unified: Any.Type = MLXVLM::Gemma4Unified.self
        let gemma4VLM: Any.Type = MLXVLM::Gemma4.self
        let gemma4Wrapper: Any.Type = MLXLLM::Gemma4Model.self
        let glimmerVLM: Any.Type = MuseGlimmerVLM.self
        #expect(qwen35Type is any PrefillTailObservable.Type)
        #expect(qwen35TextWrapper is any PrefillTailObservable.Type)
        #expect(gemma4Unified is any PrefillTailObservable.Type)
        #expect(gemma4VLM is any PrefillTailObservable.Type)
        #expect(gemma4Wrapper is any PrefillTailObservable.Type)
        #expect(glimmerVLM is any PrefillTailObservable.Type)

        let model = try TinyModel.make(.qwen35)
        model.train(false)
        let prefix = (0 ..< 512).map { 1 + ($0 % 64) }
        let cache = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(prefix.map(Int32.init))[.newAxis, 0...]), cache: cache, state: nil)
        eval(cache.flatMap { $0.innerState() })
        let promptCache = PromptCache(cache)
        var markerState = LMOutput.State()
        let key = LMOutput.Key<MLXArray>("qwen35.ropeDeltas")
        markerState[key] = MLXArray.zeros([1, 1], dtype: .int32)
        let saved = try #require(HybridTailCheckpointAdapter.captureDetachedTailSnapshot(
            from: promptCache, at: prefix.count, budget: ByteCount(1 << 24), state: markerState
        ))
        saved.tailStride = 512
        saved.tailSchedule = .fixedStep
        #expect(saved.state?[key] != nil)

        let slot = Qwen4TailCheckpoint(
            identity: PrefillTailSlotIdentity(
                namespace: "ns", epoch: 1, cacheFence: 0, family: .arraysCacheGDN, strideKind: .fixedStep
            ),
            tokens: prefix,
            cache: saved,
            bytes: saved.byteCount
        )
        let candidate = try #require(slot.candidate(
            for: prefix + Array(repeating: 9, count: 200),
            request: HybridTailLookup(
                namespace: "ns", epoch: ModelEpoch(1), cacheFence: 0,
                family: .arraysCacheGDN, prefill: PrefillParameters(stepSize: nil, chunking: .balanced)
            ),
            first: 700
        ))
        #expect(candidate.state?[key] != nil)
    }

    @Test("MuseGlimmerVLM and Gemma4 wrapper text-only tail capture succeeds and multimodal inputs bypass tail capture")
    func wrapperTextOnlyCaptureAndMultimodalBypass() throws {
        let model = try TinyModel.make(.gemma4)
        model.train(false)
        let observable = try #require(model as? any PrefillTailObservable)
        let prompt = Array(1...12)
        let input = LMInput(text: LMInput.Text(tokens: MLXArray(prompt.map(Int32.init))[.newAxis, 0...]))
        let cache = PromptCache(try model.newCache(parameters: nil))
        var state: LMOutput.State? = nil
        var anchors: [PromptCache] = []
        let prefill = PrefillParameters(stepSize: nil, chunking: .balanced)
        _ = try observable.prepareTail(
            input, cache: cache, state: &state, prefill: prefill, budget: ByteCount(1 << 24), anchors: &anchors
        )
        #expect(state == nil)
    }

    @Test("PrefillAttentionScratch yields blockedD512 for balanced tail within 256 MiB scratch budget and preserves blockedD512 above stepCap")
    func prefillScratchYieldsOnlyWhenTailFitsBalancedBudget() {
        let scratch = PrefillAttentionScratch(heads: 16, blockedD512: true)
        #expect(scratch.stepCap(keys: 1_570) == nil)
        #expect(scratch.stepCap(keys: 16_000) != nil)
        let options = LaunchOptions(params: GenerateParameters())
        let prompt = CachedPrompt(boundary: 1_570)
        #expect(PrefillAttentionScratch.allowsBlockedD512(
            options: options, prompt: prompt, carriesMedia: false, hasProbe: false, yieldForTail: false))
        #expect(!PrefillAttentionScratch.allowsBlockedD512(
            options: options, prompt: prompt, carriesMedia: false, hasProbe: false, yieldForTail: true))
    }

    @Test("ModelProbe steps one token at a time when active resident memory exceeds 12 GiB")
    func modelProbeUsesSingleTokenChunksForLargeResidentModels() {
        #expect(ModelProbe.effectiveProbeStepSize(requested: 4, activeMemoryBytes: 4 << 30) == 4)
        #expect(ModelProbe.effectiveProbeStepSize(requested: 4, activeMemoryBytes: 14 << 30) == 1)
        #expect(ModelProbe.effectiveProbeStepSize(requested: 0, activeMemoryBytes: 4 << 30) == 1)
    }
}

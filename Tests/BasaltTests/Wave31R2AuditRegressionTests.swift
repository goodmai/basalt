@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import NIOCore
import Synchronization
import Testing

private final class R2HandoffOrderModel: Module, LanguageModel {
    let vocabSize = 16
    let favorite: Int32 = 4
    let promptLength: Int
    let gdnCache: Qwen4GDNCache
    let recorder: ConfidenceMTPRecorder
    let sawFirstNext = Mutex(false)
    let checkpointsClearedBeforeFirstNext = Mutex(false)

    init(promptLength: Int, gdnCache: Qwen4GDNCache, recorder: ConfidenceMTPRecorder) {
        self.promptLength = promptLength
        self.gdnCache = gdnCache
        self.recorder = recorder
        super.init()
    }

    private func makeLogits(batch: Int, steps: Int) -> MLXArray {
        var flat = [Float](repeating: -3.0, count: batch * steps * vocabSize)
        for idx in 0 ..< (batch * steps) { flat[idx * vocabSize + Int(favorite)] = 5.0 }
        return MLXArray(flat, [batch, steps, vocabSize])
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let b = inputs.ndim > 1 ? inputs.dim(0) : 1
        let t = inputs.dim(-1)
        return makeLogits(batch: b, steps: t)
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let b = input.tokens.ndim > 1 ? input.tokens.dim(0) : 1
        let t = input.tokens.dim(-1)
        if let gdn = cache?.first as? Qwen4GDNCache {
            if gdn.offset >= promptLength {
                let isFirst = sawFirstNext.withLock { seen -> Bool in
                    if seen { return false }
                    seen = true
                    return true
                }
                if isFirst {
                    checkpointsClearedBeforeFirstNext.withLock { $0 = !gdn.hasCheckpoints }
                    recorder.recordHandoffEvent("first_next")
                }
            }
            if !gdn.hasCheckpoints { gdn.pushCheckpoint() }
            for _ in 0 ..< t {
                gdn.advance(1)
                gdn.pushCheckpoint()
            }
        }
        let kvPair = cache?.dropFirst().first?.update(keys: MLXArray.zeros([b, 1, t, 4]), values: MLXArray.zeros([b, 1, t, 4]))
        var outState = state ?? LMOutput.State()
        if outState[mtpEmitFlagKey] == true {
            outState[mtpLastHiddenStatesKey] = MLXArray.ones([b, t, 4], dtype: .float32)
            if let kvPair {
                outState[mtpSharedKVStatesKey] = ["full_attention": kvPair]
                outState[mtpSharedKVSourceIndicesKey] = ["full_attention": 1]
                outState[mtpSharedKVOffsetsKey] = ["full_attention": kvPair.0.dim(2)]
            }
        }
        return LMOutput(logits: makeLogits(batch: b, steps: t), state: outState)
    }

    func prepare(_ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
        .tokens(input.text)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] { [gdnCache, KVCacheSimple()] }
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
}

private final class R2ConfigurableDrafter: Module, StatefulMTPDrafterModel, ConfidenceMTPDrafterModel {
    let requiresSharedTargetKV: Bool
    let requiresPromptPrefill: Bool
    let draftToken: Int32
    let stepConfidences: [Float]

    init(
        requiresSharedTargetKV: Bool,
        requiresPromptPrefill: Bool,
        draftToken: Int32 = 4,
        stepConfidences: [Float] = [0.95, 0.20, 0.10]
    ) {
        self.requiresSharedTargetKV = requiresSharedTargetKV
        self.requiresPromptPrefill = requiresPromptPrefill
        self.draftToken = draftToken
        self.stepConfidences = stepConfidences
        super.init()
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
    func makeState(parameters _: GenerateParameters?) -> MTPDrafterState { MTPDrafterState(cache: []) }
    func prepareDrafterState(target _: any LanguageModel, input _: MTPPrefillInput, state _: inout MTPDrafterState, sampler _: any LogitSampler) {}
    func commitDrafterState(target _: any LanguageModel, input _: MTPCommitInput, state _: inout MTPDrafterState, sampler _: any LogitSampler) {}

    func draftBlock(target _: any LanguageModel, input: MTPDraftInput, sampler _: any LogitSampler) -> MLXArray {
        let count = Swift.max(1, input.blockSize - 1)
        return MLXArray([Int32](repeating: draftToken, count: count), [1, count])
    }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, state _: inout MTPDrafterState, sampler: any LogitSampler) -> MLXArray {
        draftBlock(target: target, input: input, sampler: sampler)
    }

    func draftBlockWithConfidence(
        target: any LanguageModel,
        input: MTPDraftInput,
        state _: inout MTPDrafterState?,
        sampler: any LogitSampler
    ) -> (tokens: MLXArray, confidences: [Float]) {
        let count = Swift.max(1, input.blockSize - 1)
        let tokens = draftBlock(target: target, input: input, sampler: sampler)
        let confs = (0 ..< count).map { idx in idx < stepConfidences.count ? stepConfidences[idx] : 0.1 }
        return (tokens, confs)
    }
}

@Suite("Wave 31 R2 Audit Regression Tests (#1782)", .serialized)
struct Wave31R2AuditRegressionTests {
    private func jsonObject(_ buffer: ByteBuffer) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: Data(String(buffer: buffer).utf8)) as? [String: Any])
    }

    @Test("C1: Both standard MTP handoff branches run reset -> sync -> handoff strictly before first worker next")
    func standardMTPHandoffOrdersResetSyncBeforeFirstNext() async throws {
        let prompt = LMInput(tokens: MLXArray([Int32(1), 2, 3, 4]))
        let params = GenerateParameters(maxTokens: 4, temperature: 0)
        let configs: [(sharedKV: Bool, promptPrefill: Bool, expectConfInit: Int)] = [
            (false, true, 1),
            (true, false, 0),
        ]
        for cfg in configs {
            let gdn = Qwen4GDNCache()
            let recorder = ConfidenceMTPRecorder()
            let target = R2HandoffOrderModel(promptLength: 4, gdnCache: gdn, recorder: recorder)
            let drafter = R2ConfigurableDrafter(
                requiresSharedTargetKV: cfg.sharedKV,
                requiresPromptPrefill: cfg.promptPrefill
            )
            let ctx = ModelContext(
                configuration: ModelConfiguration(id: "c1-order-test"),
                model: target, processor: ByteInputProcessor(), tokenizer: ByteTokenizer()
            )
            try await ConfidenceMTPPathCounters.$recorder.withValue(recorder) {
                let launcher = GenerationLauncher(
                    input: prompt, params: params, components: GenerationComponents(),
                    tools: nil, context: ctx, started: .now
                )
                let (stream, task, _, _) = try launcher.handOffMTP(
                    input: prompt, target: target, drafter: drafter,
                    mainCache: try target.newCache(parameters: params), drafterState: nil,
                    options: MTPHandoffOptions(blockSize: 4, promptTokens: 4, parameters: params)
                )
                for await _ in stream {}
                await task.value
            }
            let snap = recorder.snapshot()
            #expect(snap.iteratorInitCount == cfg.expectConfInit)
            #expect(snap.handoffEvents == ["reset", "sync", "handoff", "first_next"])
            #expect(target.checkpointsClearedBeforeFirstNext.withLock { $0 })
        }
    }

    private static func runIsolatedConfidenceTask(
        promptIDs: [Int32],
        params: GenerateParameters,
        minConf: Float
    ) async throws -> ConfidenceMTPPathStats {
        let prompt = LMInput(tokens: MLXArray(promptIDs))
        let gdn = Qwen4GDNCache()
        let recorder = ConfidenceMTPRecorder()
        let target = R2HandoffOrderModel(promptLength: promptIDs.count, gdnCache: gdn, recorder: recorder)
        let drafter = R2ConfigurableDrafter(
            requiresSharedTargetKV: false,
            requiresPromptPrefill: true,
            stepConfidences: [0.95, 0.15, 0.05]
        )
        return try await ConfidenceMTPPathCounters.$recorder.withValue(recorder) {
            var iter = try ConfidenceMTPSpeculativeIterator(
                input: prompt, mainModel: target, drafter: drafter,
                mainCache: try target.newCache(parameters: params),
                parameters: params,
                options: ConfidenceMTPOptions(
                    blockSize: 4,
                    confidencePolicy: MTPDraftConfidencePolicy(minConfidence: minConf)
                )
            )
            var count = 0
            while iter.next() != nil {
                count += 1
                await Task.yield()
            }
            #expect(count == 6)
            return recorder.snapshot()
        }
    }

    @Test("M2: Overlapping concurrent launches with distinct thresholds keep isolated TaskLocal recorder stats")
    func overlappingLaunchesKeepIsolatedTaskLocalCounters() async throws {
        let promptIDs: [Int32] = [1, 2, 3, 4, 5, 6]
        var paramsA = GenerateParameters(maxTokens: 6, temperature: 0)
        paramsA.prefill = PrefillParameters(stepSize: 2)
        var paramsB = GenerateParameters(maxTokens: 6, temperature: 0)
        paramsB.prefill = PrefillParameters(stepSize: 3)

        async let highStats = Self.runIsolatedConfidenceTask(promptIDs: promptIDs, params: paramsA, minConf: 0.80)
        async let offStats = Self.runIsolatedConfidenceTask(promptIDs: promptIDs, params: paramsB, minConf: 0.0)
        let (high, off) = try await (highStats, offStats)
        #expect(high.iteratorInitCount == 1 && high.prefillChunkCount == 3)
        #expect(high.confidenceTrimRounds >= 1 && high.trimmedDraftTokens > 0)
        #expect(off.iteratorInitCount == 1 && off.prefillChunkCount == 2)
        #expect(off.confidenceTrimRounds == 0 && off.trimmedDraftTokens == 0)
    }

    @Test("L1: Forced multi-chunk prefill and deterministic low-confidence drafts trim tokens while matching greedy baseline")
    func multiChunkPrefillAndDeterministicConfidenceTrimMatchGreedy() throws {
        let prompt = LMInput(tokens: MLXArray([Int32(1), 2, 3, 4, 5, 6]))
        var params = GenerateParameters(maxTokens: 6, temperature: 0)
        params.prefill = PrefillParameters(stepSize: 2)
        let rec = ConfidenceMTPRecorder()
        let gdn = Qwen4GDNCache()
        let target = R2HandoffOrderModel(promptLength: 6, gdnCache: gdn, recorder: rec)
        let drafter = R2ConfigurableDrafter(
            requiresSharedTargetKV: false,
            requiresPromptPrefill: true,
            stepConfidences: [0.90, 0.10, 0.05]
        )
        let tokens = try ConfidenceMTPPathCounters.$recorder.withValue(rec) { () throws -> [Int] in
            var iter = try ConfidenceMTPSpeculativeIterator(
                input: prompt, mainModel: target, drafter: drafter,
                mainCache: try target.newCache(parameters: params),
                parameters: params,
                options: ConfidenceMTPOptions(
                    blockSize: 4,
                    confidencePolicy: MTPDraftConfidencePolicy(minConfidence: 0.50)
                )
            )
            var out: [Int] = []
            while let tok = iter.next() { out.append(tok) }
            return out
        }
        let stats = rec.snapshot()
        #expect(tokens == [4, 4, 4, 4, 4, 4])
        #expect(stats.prefillChunkCount == 3)
        #expect(stats.confidenceTrimRounds >= 1 && stats.trimmedDraftTokens > 0)
    }
}

extension Wave31R2AuditRegressionTests {
    @Test("H2: ModelCache rejects oversized/invalid refs/main and escaped dirs before JSON parse while allowing Hub blobs")
    func modelCacheContainmentRejectsRefsAndEscapedDirsBeforeParse() throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-r2-h2-\(UUID().uuidString)")
        let hub = base.appendingPathComponent("hub")
        let outside = base.appendingPathComponent("outside")
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createDirectory(at: hub, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside.appendingPathComponent("snapshots/main"), withIntermediateDirectories: true)
        try Data(#"{"quantization":{"bits":3}}"#.utf8).write(to: outside.appendingPathComponent("config.json"))
        try Data(#"{"quantization":{"bits":3}}"#.utf8).write(to: outside.appendingPathComponent("snapshots/main/config.json"))

        let bigRefRoot = hub.appendingPathComponent("models--bad--BigRef")
        try FileManager.default.createDirectory(at: bigRefRoot.appendingPathComponent("refs"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: bigRefRoot.appendingPathComponent("snapshots/main"), withIntermediateDirectories: true)
        try Data(#"{"quantization":{"bits":4}}"#.utf8).write(to: bigRefRoot.appendingPathComponent("snapshots/main/config.json"))
        try Data(repeating: 0x61, count: 5000).write(to: bigRefRoot.appendingPathComponent("refs/main"))
        #expect(ModelCache.localConfig(forModelRoot: bigRefRoot, repoId: "bad/BigRef", root: hub) == nil)
        #expect(ModelCache.resolve(repoId: "bad/BigRef", root: hub) == nil)

        let badCompRoot = hub.appendingPathComponent("models--bad--BadComp")
        try FileManager.default.createDirectory(at: badCompRoot.appendingPathComponent("refs"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: badCompRoot.appendingPathComponent("snapshots/main"), withIntermediateDirectories: true)
        try Data(#"{"quantization":{"bits":4}}"#.utf8).write(to: badCompRoot.appendingPathComponent("snapshots/main/config.json"))
        try Data("../outside".utf8).write(to: badCompRoot.appendingPathComponent("refs/main"))
        #expect(ModelCache.localConfig(forModelRoot: badCompRoot, repoId: "bad/BadComp", root: hub) == nil)
        #expect(ModelCache.resolve(repoId: "bad/BadComp", root: hub) == nil)

        let escapedModel = hub.appendingPathComponent("models--bad--EscapedModel")
        try FileManager.default.createSymbolicLink(at: escapedModel, withDestinationURL: outside)
        #expect(ModelCache.localConfig(forModelRoot: escapedModel, repoId: "bad/EscapedModel", root: hub) == nil)
        #expect(ModelCache.resolve(repoId: "bad/EscapedModel", root: hub) == nil)

        let escapedQuantRoot = hub.appendingPathComponent("models--bad--EscapedQuant")
        let eqSnap = escapedQuantRoot.appendingPathComponent("snapshots/main")
        try FileManager.default.createDirectory(at: eqSnap, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: eqSnap.appendingPathComponent("4bit"), withDestinationURL: outside)
        #expect(ModelCache.localConfig(forModelRoot: escapedQuantRoot, repoId: "bad/EscapedQuant", root: hub) == nil)
        #expect(ModelCache.resolve(repoId: "bad/EscapedQuant", quant: "4bit", root: hub) == nil)

        let goodRoot = hub.appendingPathComponent("models--good--HubBlob")
        try FileManager.default.createDirectory(at: goodRoot.appendingPathComponent("refs"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: goodRoot.appendingPathComponent("blobs"), withIntermediateDirectories: true)
        let revSnap = goodRoot.appendingPathComponent("snapshots/rev42")
        try FileManager.default.createDirectory(at: revSnap, withIntermediateDirectories: true)
        try Data("rev42\n".utf8).write(to: goodRoot.appendingPathComponent("refs/main"))
        let blob = goodRoot.appendingPathComponent("blobs/cfgblob")
        try Data(#"{"quantization":{"bits":4,"mode":"affine"}}"#.utf8).write(to: blob)
        try FileManager.default.createSymbolicLink(at: revSnap.appendingPathComponent("config.json"), withDestinationURL: blob)
        let resolved = try #require(ModelCache.resolve(repoId: "good/HubBlob", root: hub))
        #expect(resolved.lastPathComponent == "rev42")
        let cfg = try #require(ModelCache.localConfig(forModelRoot: goodRoot, repoId: "good/HubBlob", root: hub))
        #expect((cfg["quantization"] as? [String: Any])?["bits"] as? Int == 4)
    }

    @Test("H3: Inkling2ZeroWrapSWACache validates rank/dtype/length/metaState bounds in both dense and FP8 modes and roundtrips")
    func swaCacheValidatesStateMetaStateAndRoundtrips() {
        for useFP8 in [false, true] {
            let swa = Inkling2ZeroWrapSWACache(window: 4, useFP8: useFP8)
            let k2 = MLXRandom.normal([1, 2, 2, 8], key: MLXRandom.key(3101)).asType(.float16)
            _ = swa.update(keys: k2, values: k2)
            #expect(swa.offset == 2 && swa.state.count == 2)

            swa.state = []
            #expect(swa.offset == 0 && swa.firstPosition == 0 && swa.state.isEmpty)

            swa.state = [MLXArray.zeros([1, 2, 2], dtype: .float16), MLXArray.zeros([1, 2, 2], dtype: .float16)]
            #expect(swa.offset == 0 && swa.state.isEmpty)

            let wrongDType: DType = useFP8 ? .float16 : .uint8
            swa.state = [MLXArray.zeros([1, 2, 2, 8], dtype: wrongDType), MLXArray.zeros([1, 2, 2, 8], dtype: wrongDType)]
            #expect(swa.offset == 0 && swa.state.isEmpty)

            let goodDType: DType = useFP8 ? .uint8 : .float16
            swa.state = [MLXArray.zeros([1, 2, 5, 8], dtype: goodDType), MLXArray.zeros([1, 2, 5, 8], dtype: goodDType)]
            #expect(swa.offset == 0 && swa.state.isEmpty)

            let k6 = MLXRandom.normal([1, 2, 6, 8], key: MLXRandom.key(3102)).asType(.float16)
            _ = swa.update(keys: k6, values: k6)
            #expect(swa.offset == 6 && swa.firstPosition == 2)
            let savedState = swa.state
            let savedMeta = swa.metaState

            swa.metaState = [String(Int.max), "0"]
            #expect(swa.offset == 6 && swa.firstPosition == 2)
            swa.metaState = [String(Int(Int32.max)), String(Int(Int32.max) - 4)]
            #expect(swa.offset == 6 && swa.firstPosition == 2)
            swa.metaState = ["10", "1"]
            #expect(swa.offset == 6 && swa.firstPosition == 2)

            let restored = Inkling2ZeroWrapSWACache(window: 4, useFP8: useFP8)
            restored.state = savedState
            restored.metaState = savedMeta
            #expect(restored.offset == 6 && restored.firstPosition == 2)
            let k1 = MLXRandom.normal([1, 2, 1, 8], key: MLXRandom.key(3103)).asType(.float16)
            let (outK, _) = restored.update(keys: k1, values: k1)
            #expect(restored.offset == 7 && restored.firstPosition == 3 && outK.dim(2) == 4)

            let nearMax = Inkling2ZeroWrapSWACache(window: 4, useFP8: useFP8)
            nearMax.state = savedState
            let capOffset = Int(Int32.max) - 1
            nearMax.metaState = [String(capOffset), String(capOffset - 4)]
            #expect(nearMax.offset == capOffset)
            _ = nearMax.update(keys: k2, values: k2)
            #expect(nearMax.offset == capOffset)
        }
    }

    @Test("H4: RelPos Flash dense and FP8 match CPU at Int32.max query with K=2, W=1 empty window")
    func relPosFlashInt32MaxEmptyWindowMatchesCPU() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let q = MLXArray([Float(0.5), -0.25, 0.75, 0.1], [1, 1, 1, 4])
        let k = MLXArray([Float(0.2), 0.4, -0.3, 0.6, -0.1, 0.3, 0.5, -0.2], [1, 1, 2, 4])
        let v = MLXArray([Float(1.0), -2.0, 3.0, -4.0, 2.0, 1.0, -1.0, 0.5], [1, 1, 2, 4])
        let r = MLXArray([Float(0.3), -0.5], [1, 1, 1, 2])
        let proj = MLXArray([Float(0.1), 0.2, -0.1, 0.4], [2, 2])
        let sinks = MLXArray([Float(0.25)], [1, 1, 1])
        let pos = Inkling2Positions(query: Int(Int32.max), key: 0)

        let denseReq = Inkling2RelPosFlashRequest(
            queries: q, keys: k, values: v, relative: r, relProj: proj,
            sinks: sinks, positions: pos, window: 1, scale: 0.5
        )
        let ref = Inkling2MetalFastPathTests.referenceRelPosAttention(denseReq)
        let denseOut = try #require(Inkling2RelPosFlashKernel.attend(denseReq))
        let fp8Out = try #require(Inkling2RelPosFlashKernel.attendFP8(Inkling2RelPosFlashFP8Request(
            queries: q,
            keyCodes: Inkling2FP8Codec.encode(k),
            valueCodes: Inkling2FP8Codec.encode(v),
            keyScales: nil, valueScales: nil,
            keyLength: 2, scaleBlockSize: 1,
            relative: r, relProj: proj, sinks: sinks,
            positions: pos, window: 1, scale: 0.5
        )))
        eval(ref, denseOut, fp8Out)
        #expect(all(isFinite(denseOut)).item(Bool.self) && abs(denseOut - ref).max().item(Float.self) <= 1e-5)
        #expect(all(isFinite(fp8Out)).item(Bool.self) && abs(fp8Out - ref).max().item(Float.self) <= 1e-5)
    }
}

extension Wave31R2AuditRegressionTests {
    @Test("H5: Partial Inkling2 update throwing under .noUnusedKeys still invalidates compiled traces")
    func inklingPartialUpdateFailureStillInvalidatesCompiledTraces() throws {
        let model = try Inkling2MetalFastPathTests.tinyModel(kvMode: .fp16)
        let fresh = try Inkling2MetalFastPathTests.tinyModel(kvMode: .fp16)
        let prompt = MLXArray([Int32(4), 11, 27, 9, 63, 18]).reshaped(1, 6)
        let step = MLXArray([Int32(31)]).reshaped(1, 1)

        let warmCache = try model.newCache(parameters: nil)
        _ = model(prompt, cache: warmCache)
        let before = model(step, cache: warmCache).asType(.float32)
        eval(before)

        let layer0 = try #require(model.model.languageModel.layers.first)
        let shape = layer0.attention.relativeLogits.proj.shape
        let updatedProj = MLXRandom.normal(shape, scale: 1.8, key: MLXRandom.key(9922)).asType(layer0.attention.relativeLogits.proj.dtype)
        let badParams = ModuleParameters.unflattened([
            "model.language_model.layers.0.self_attn.rel_logits_proj.proj": updatedProj,
            "model.language_model.layers.0.self_attn.rel_logits_proj.extra_unused": MLXArray([Float(1.0)]),
        ])
        #expect(throws: (any Error).self) {
            try model.update(parameters: badParams, verify: .noUnusedKeys)
        }
        let goodParams = ModuleParameters.unflattened([
            "model.language_model.layers.0.self_attn.rel_logits_proj.proj": updatedProj,
        ])
        try fresh.update(parameters: goodParams, verify: .noUnusedKeys)

        let cacheA = try model.newCache(parameters: nil)
        let cacheB = try fresh.newCache(parameters: nil)
        _ = model(prompt, cache: cacheA)
        _ = fresh(prompt, cache: cacheB)
        let outAfterThrow = model(step, cache: cacheA).asType(.float32)
        let outFresh = fresh(step, cache: cacheB).asType(.float32)
        eval(outAfterThrow, outFresh)
        #expect(abs(outAfterThrow - outFresh).max().item(Float.self) <= 1e-3)
        #expect(abs(outAfterThrow - before).max().item(Float.self) > 1e-4)
    }

    @Test("M1: REST /v1/models preserves cached embedding sizeBytes across size filter, asc/desc sort, limit=1, unknown last")
    func restModelsPreservesCachedEmbeddingSizeBytes() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-r2-m1-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let llmSnap = root.appendingPathComponent("models--org--llm-mid/snapshots/main")
        let embSnap = root.appendingPathComponent("models--org--emb-large/snapshots/main")
        try FileManager.default.createDirectory(at: llmSnap, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: embSnap, withIntermediateDirectories: true)
        try Data(#"{"quantization":{"bits":4}}"#.utf8).write(to: llmSnap.appendingPathComponent("config.json"))
        try Data(repeating: 0x11, count: 4_000).write(to: llmSnap.appendingPathComponent("model.safetensors"))
        try Data(#"{"quantization":{"bits":4}}"#.utf8).write(to: embSnap.appendingPathComponent("config.json"))
        try Data(repeating: 0x22, count: 12_000).write(to: embSnap.appendingPathComponent("model.safetensors"))

        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let embeddings = [
            EmbeddingModelInfo(id: "org/emb-large", task: .embedding),
            EmbeddingModelInfo(id: "org/emb-unknown", task: .embedding),
        ]
        let controller = ModelsController(
            orchestrator: orchestrator, defaultModelId: "org/llm-mid",
            embeddingModels: embeddings, cacheRoot: root
        )
        let router = Router(context: BasicRequestContext.self)
        router.get("/v1/models") { try await controller.listModels(request: $0, context: $1) }
        let app = Application(router: router)

        try await app.test(.router) { client in
            try await client.execute(uri: "/v1/models?size=%3E=10KB", method: .get) { res in
                #expect(res.status == .ok)
                let data = try #require((try jsonObject(res.body))["data"] as? [[String: Any]])
                #expect(data.map { $0["id"] as? String } == ["org/emb-large"])
            }
            try await client.execute(uri: "/v1/models?sort=size&order=desc&limit=1", method: .get) { res in
                #expect(res.status == .ok)
                let data = try #require((try jsonObject(res.body))["data"] as? [[String: Any]])
                #expect(data.map { $0["id"] as? String } == ["org/emb-large"])
            }
            try await client.execute(uri: "/v1/models?sort=size&order=asc", method: .get) { res in
                #expect(res.status == .ok)
                let data = try #require((try jsonObject(res.body))["data"] as? [[String: Any]])
                let ids = data.map { ($0["display_name"] as? String) ?? ($0["id"] as? String) }
                #expect(ids == ["org/llm-mid", "org/emb-large", "org/emb-unknown"])
            }
            try await client.execute(uri: "/v1/models?sort=size&order=desc", method: .get) { res in
                #expect(res.status == .ok)
                let data = try #require((try jsonObject(res.body))["data"] as? [[String: Any]])
                let ids = data.map { ($0["display_name"] as? String) ?? ($0["id"] as? String) }
                #expect(ids == ["org/emb-large", "org/llm-mid", "org/emb-unknown"])
            }
        }
    }

    @Test("M3: ModelScopeModelSummary decodes legacy 6-field JSON without tags and roundtrips full new JSON")
    func modelScopeModelSummaryLegacyAndNewCodable() throws {
        let legacyJSON = #"""
        {"id":"Qwen/Qwen3-4B","name":"Qwen3-4B","downloads":42,"likes":7,"source":"ms","alreadyDownloaded":true}
        """#
        let decodedLegacy = try JSONDecoder().decode(ModelScopeModelSummary.self, from: Data(legacyJSON.utf8))
        #expect(decodedLegacy.id == "Qwen/Qwen3-4B" && decodedLegacy.downloads == 42 && decodedLegacy.tags.isEmpty)
        #expect(decodedLegacy.modifiedAt == nil && decodedLegacy.createdAt == nil && decodedLegacy.sizeBytes == nil)

        var full = ModelScopeModelSummary(id: "goodmai/PHOTON-4bit", name: "PHOTON-4bit", downloads: 100, likes: 25)
        full.modifiedAt = Date(timeIntervalSince1970: 1_766_500_000)
        full.createdAt = Date(timeIntervalSince1970: 1_760_000_000)
        full.sizeBytes = 8_500_000_000
        full.tags = ["mlx", "4bit"]
        let encoded = try JSONEncoder().encode(full)
        let roundtripped = try JSONDecoder().decode(ModelScopeModelSummary.self, from: encoded)
        #expect(roundtripped == full)
    }

    @Test("M4: Shortlist confidence uses precomputed GPU inverse map and localIndices without rebuilding CPU lookup")
    func shortlistConfidenceUsesPrecomputedInverseMapAndLocalIndices() throws {
        var keep = [Bool](repeating: false, count: 64)
        for gid in [7, 19, 31, 47, 58] { keep[gid] = true }
        let fullHead = Linear(8, 64, bias: false)
        let shortlist = try DraftShortlistVocabulary(head: fullHead, keep: keep, sourcePath: "test")
        eval(shortlist.globalToShortlistArray)
        #expect(shortlist.globalToShortlistArray.shape == [64])
        #expect(shortlist.globalToShortlistArray[31].item(Int32.self) == 2)
        #expect(shortlist.globalToShortlistArray[12].item(Int32.self) == -1)

        let row0: [Float] = [0.0, 0.0, 2.0, 0.0, 0.0]
        let row1: [Float] = [0.0, 0.0, 0.0, 0.0, 1.0]
        let row2: [Float] = [3.0, 0.0, 0.0, 0.0, 0.0]
        let logits = MLXArray(row0 + row1 + row2, [1, 3, 5])
        let globalTokens = MLXArray([Int32(31), 58, 7], [1, 3])
        let localIdx = MLXArray([Int32(2), 4, 0], [1, 3])

        let viaLocal = DFlashSidecarAdapter.selectedTokenConfidences(
            tokens: globalTokens, localIndices: localIdx, logits: logits, globalToLocal: shortlist.globalToShortlistArray
        )
        let viaGPUInverse = DFlashSidecarAdapter.selectedTokenConfidences(
            tokens: globalTokens, localIndices: nil, logits: logits, globalToLocal: shortlist.globalToShortlistArray
        )
        let expected: [Float] = [
            exp(2.0) / (exp(2.0) + 4.0),
            exp(1.0) / (exp(1.0) + 4.0),
            exp(3.0) / (exp(3.0) + 4.0),
        ]
        #expect(viaLocal.count == 3 && viaGPUInverse.count == 3)
        for i in 0 ..< 3 {
            #expect(abs(viaLocal[i] - expected[i]) <= 1e-5)
            #expect(abs(viaGPUInverse[i] - expected[i]) <= 1e-5)
        }

        let withOOV = DFlashSidecarAdapter.selectedTokenConfidences(
            tokens: MLXArray([Int32(12), -1, 999], [1, 3]),
            localIndices: nil,
            logits: logits,
            globalToLocal: shortlist.globalToShortlistArray
        )
        #expect(withOOV == [0.0, 0.0, 0.0])
    }
}

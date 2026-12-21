import Foundation
import HTTPTypes
import Hummingbird
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("FWEM Security, Tenant Isolation, and Boundary Regression Tests", .serialized)
struct FWEMSecurityAndPolicyTests {
    @Test("C1: Session key is fail-closed by default, never inherits shared, isolates principals, and honors no-store or service requests")
    func tenantIsolationAndNoStoreRegression() {
        var disabledOpts = FWEMRuntimeOptions(adapterPath: "/tmp/fwem")
        disabledOpts.persistSessions = false
        var enabledOpts = disabledOpts
        enabledOpts.persistSessions = true

        var sharedHeaders = HTTPFields()
        let baseReq = GenerationRequest(prompt: "hello", maxTokens: 8)
        let normalREST = PromptCacheKey.scoped(baseReq, headers: sharedHeaders).routed(by: sharedHeaders)
        #expect(normalREST.cacheKey == PromptCacheKey.shared)
        let ctxDefault = MLXInferenceEngine.makeFWEMRequestContext(fwem: disabledOpts, request: normalREST, allowStore: true)
        #expect(ctxDefault?.enabled == true)
        #expect(ctxDefault?.namespace == nil)
        #expect(ctxDefault?.allowStore == false)

        let ctxMissingSession = MLXInferenceEngine.makeFWEMRequestContext(fwem: enabledOpts, request: normalREST, allowStore: true)
        #expect(ctxMissingSession?.namespace == nil)
        #expect(ctxMissingSession?.allowStore == false)

        var unauthSessionHeaders = HTTPFields()
        unauthSessionHeaders[GenerationRequest.sessionHeader] = "client-without-principal"
        let reqUnauth = PromptCacheKey.scoped(baseReq, headers: unauthSessionHeaders).routed(by: unauthSessionHeaders)
        let ctxUnauth = MLXInferenceEngine.makeFWEMRequestContext(fwem: enabledOpts, request: reqUnauth, allowStore: true)
        #expect(ctxUnauth?.namespace == nil)
        #expect(ctxUnauth?.allowStore == false)

        var headersA = HTTPFields()
        headersA[GenerationRequest.sessionHeader] = "shared-client-id"
        headersA[APIKeyAuthenticator<BasicRequestContext>.budgetKeyHeader] = "vk-tenant-a"
        let reqA = PromptCacheKey.scoped(baseReq, headers: headersA).routed(by: headersA)

        var headersB = HTTPFields()
        headersB[GenerationRequest.sessionHeader] = "shared-client-id"
        headersB[APIKeyAuthenticator<BasicRequestContext>.budgetKeyHeader] = "vk-tenant-b"
        let reqB = PromptCacheKey.scoped(baseReq, headers: headersB).routed(by: headersB)

        let ctxA = MLXInferenceEngine.makeFWEMRequestContext(fwem: enabledOpts, request: reqA, allowStore: true)
        let ctxB = MLXInferenceEngine.makeFWEMRequestContext(fwem: enabledOpts, request: reqB, allowStore: true)
        #expect(ctxA?.namespace != nil)
        #expect(ctxB?.namespace != nil)
        #expect(ctxA?.namespace != ctxB?.namespace)

        var noStoreHeaders = headersA
        noStoreHeaders[.cacheControl] = "no-store"
        let reqNoStore = PromptCacheKey.scoped(baseReq, headers: noStoreHeaders).routed(by: noStoreHeaders)
        let ctxNoStore = MLXInferenceEngine.makeFWEMRequestContext(fwem: enabledOpts, request: reqNoStore, allowStore: true)
        #expect(ctxNoStore?.namespace == nil)
        #expect(ctxNoStore?.allowStore == false)

        var serviceReq = reqA
        serviceReq.isServiceRequest = true
        let ctxService = MLXInferenceEngine.makeFWEMRequestContext(fwem: enabledOpts, request: serviceReq, allowStore: true)
        #expect(ctxService?.namespace == nil)
        #expect(ctxService?.allowStore == false)

        sharedHeaders[PromptCacheKey.cacheStoreHeader] = "off"
        let reqOff = PromptCacheKey.scoped(baseReq, headers: sharedHeaders).routed(by: headersA)
        let ctxOff = MLXInferenceEngine.makeFWEMRequestContext(fwem: enabledOpts, request: reqOff, allowStore: true)
        #expect(ctxOff?.namespace == nil)
        #expect(ctxOff?.allowStore == false)
    }

    @Test("H1 and H2: Bounds writer/LoRA budgets, combined read overrides, and prevents Int.max overflow in planner")
    func boundsAndOverflowSafety() throws {
        let hugeWriter = FWEMCheckpointConfig(
            model: FWEMModelConfig(
                lm: "x",
                expansion: 1,
                writer: FWEMWriterDimensions(embHidden: 200_000, headHidden: 200_000, headLayers: 2, layerHeads: 4, layerHidden: 200_000)
            )
        )
        #expect(throws: BasaltError.self) { _ = try hugeWriter.validated(hiddenSize: 2560) }

        let badLoRA = FWEMCheckpointConfig(
            model: FWEMModelConfig(
                lm: "x",
                expansion: 1,
                writer: FWEMWriterDimensions(embHidden: 64, headHidden: 64, headLayers: 1, layerHeads: 4, layerHidden: 64),
                lora: FWEMLoRASpec(rank: 1024, alpha: 1024)
            )
        )
        #expect(throws: BasaltError.self) { _ = try badLoRA.validated(hiddenSize: 64) }

        let validCfg = FWEMCheckpointConfig(
            model: FWEMModelConfig(
                lm: "x",
                expansion: 2,
                writer: FWEMWriterDimensions(embHidden: 64, headHidden: 64, headLayers: 1, layerHeads: 4, layerHidden: 64),
                reads: FWEMReadLimits(maxReads: 8, answerReads: 16)
            )
        )
        var badSingleOverride = FWEMRuntimeOptions(adapterPath: "/tmp/fwem")
        badSingleOverride.maxReadsOverride = 32
        #expect(throws: BasaltError.self) { _ = try validCfg.resolvedReadLimits(options: badSingleOverride) }

        var intMaxOverride = FWEMRuntimeOptions(adapterPath: "/tmp/fwem")
        intMaxOverride.answerReadsOverride = Int.max
        #expect(throws: BasaltError.self) { _ = try intMaxOverride.validated() }

        let plan = FWEMEvictionPlanner.plan(tokenCount: 3, activeWindow: 1, evictChunkSize: Int.max)
        #expect(plan.evictedChunks == [0 ..< 2])
        #expect(plan.retainedWindow == 2 ..< 3)
    }

    @Test("H3: loadMemoryState rejects bad metadata, integer dtypes, overflow counters, and NaN or Inf tensors")
    func snapshotValidationHardening() throws {
        let cfg = FWEMCheckpointConfig(
            model: FWEMModelConfig(
                lm: "tiny",
                expansion: 2,
                writer: FWEMWriterDimensions(embHidden: 16, headHidden: 16, headLayers: 1, layerHeads: 2, layerHidden: 16)
            )
        )
        let geom = try cfg.validated(hiddenSize: 8)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("fwem-snap-sec-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let w1 = MLXArray.zeros([geom.neuronCount, geom.hiddenSize], dtype: .float32)
        let w2 = MLXArray.zeros([geom.hiddenSize, geom.neuronCount], dtype: .float32)

        let badCountURL = dir.appendingPathComponent("bad-count.safetensors")
        try save(
            arrays: ["w1": w1, "w2": w2],
            metadata: ["format": "fwem-memory-v1", "write_count": "\(Int.max)", "evicted_tokens": "0"],
            url: badCountURL
        )
        #expect(throws: BasaltError.self) { _ = try FWEMLoader.loadMemoryState(from: badCountURL, geometry: geom, precision: .float32) }

        let badDtypeURL = dir.appendingPathComponent("bad-dtype.safetensors")
        try save(
            arrays: ["w1": MLXArray.zeros([geom.neuronCount, geom.hiddenSize], type: Int32.self), "w2": w2],
            metadata: ["format": "fwem-memory-v1", "write_count": "1", "evicted_tokens": "1"],
            url: badDtypeURL
        )
        #expect(throws: BasaltError.self) { _ = try FWEMLoader.loadMemoryState(from: badDtypeURL, geometry: geom, precision: .float32) }

        let nanW1 = MLXArray(Array(repeating: Float.nan, count: geom.neuronCount * geom.hiddenSize), [geom.neuronCount, geom.hiddenSize])
        let nanURL = dir.appendingPathComponent("nan.safetensors")
        try save(
            arrays: ["w1": nanW1, "w2": w2],
            metadata: ["format": "fwem-memory-v1", "write_count": "1", "evicted_tokens": "1"],
            url: nanURL
        )
        #expect(throws: BasaltError.self) { _ = try FWEMLoader.loadMemoryState(from: nanURL, geometry: geom, precision: .bfloat16) }

        let badFmtURL = dir.appendingPathComponent("bad-format.safetensors")
        try save(arrays: ["w1": w1, "w2": w2], metadata: ["format": "other-v1"], url: badFmtURL)
        #expect(throws: BasaltError.self) { _ = try FWEMLoader.loadMemoryState(from: badFmtURL, geometry: geom, precision: .float32) }
    }

    @Test("H4: Rejects incompatible backbone without mtpLastHiddenStatesKey and cleanly restores embed_tokens")
    func incompatibleBackboneRejectedAndRolledBack() throws {
        let model = try TinyModel.make(.qwen3)
        let dir = try FWEMTestFixture.makeAdapterDirectory(for: model, hiddenSize: 64, expansion: 2, includeLoRA: false)
        defer { try? FileManager.default.removeItem(at: dir) }

        let opts = FWEMRuntimeOptions(adapterPath: dir.path, activeWindow: 8, evictChunkSize: 4)
        #expect(throws: BasaltError.self) { _ = try FWEMLoader.loadAndAttach(from: dir, to: model, options: opts) }
        #expect(FWEMRuntime.attached(to: model) == nil)
    }
}

extension FWEMSecurityAndPolicyTests {
    @Test("M1, M2, M4, and M5: Ephemeral telemetry, idempotent retry, diverged reset, and fail-closed on incompatible launch modes")
    func ephemeralTelemetryIdempotentRetryAndFailClosedModes() throws {
        let model = try TinyModel.make(.qwen35)
        let dir = try FWEMTestFixture.makeAdapterDirectory(for: model, hiddenSize: 64, expansion: 2, includeLoRA: false)
        defer { try? FileManager.default.removeItem(at: dir) }

        var opts = FWEMRuntimeOptions(adapterPath: dir.path, activeWindow: 6, evictChunkSize: 4, statePrecision: .float32)
        opts.persistSessions = true
        let runtime = try FWEMLoader.loadAndAttach(from: dir, to: model, options: opts)
        defer { runtime.detach(from: model) }

        let prompt = Array(1 ... 12)
        let ephem = try runtime.prepareMemoryForPrompt(on: model, promptTokens: prompt, namespace: nil, allowStore: false)
        #expect(ephem.writes == 2)
        #expect(runtime.sessionStore.activeSessionCount == 0)
        #expect(runtime.telemetrySnapshot().totalWrites == 2)
        #expect(runtime.telemetrySnapshot().totalEvictedTokens == 6)

        let first = try runtime.prepareMemoryForPrompt(on: model, promptTokens: prompt, namespace: "p1:a|s1:x", allowStore: true)
        #expect(first.writes == 2)
        let retry = try runtime.prepareMemoryForPrompt(on: model, promptTokens: prompt, namespace: "p1:a|s1:x", allowStore: true)
        #expect(retry.writes == 0)
        let retryDiff = max(abs(first.memory.w1 - retry.memory.w1))
        eval(retryDiff)
        #expect(retryDiff.item(Float.self) == 0.0)

        let failingModel = try TinyModel.make(.qwen3)
        #expect(throws: BasaltError.self) {
            _ = try runtime.prepareMemoryForPrompt(on: failingModel, promptTokens: Array(50 ... 61), namespace: "p1:a|s1:x", allowStore: true)
        }
        let preserved = try runtime.prepareMemoryForPrompt(on: model, promptTokens: prompt, namespace: "p1:a|s1:x", allowStore: true)
        #expect(preserved.writes == 0)
        let preservedDiff = max(abs(first.memory.w1 - preserved.memory.w1))
        eval(preservedDiff)
        #expect(preservedDiff.item(Float.self) == 0.0)

        let diverged = try runtime.prepareMemoryForPrompt(on: model, promptTokens: Array(50 ... 61), namespace: "p1:a|s1:x", allowStore: true)
        #expect(diverged.writes == 2)

        let shortFollowUp = try runtime.prepareMemoryForPrompt(on: model, promptTokens: [7, 8, 9], namespace: "p1:a|s1:x", allowStore: true)
        #expect(shortFollowUp.writes == 0)
        #expect(shortFollowUp.memory.committedChunks.isEmpty)
        let shortW2 = sum(abs(shortFollowUp.memory.w2))
        eval(shortW2)
        #expect(shortW2.item(Float.self) == 0.0)
        #expect(runtime.sessionStore.activeSessionCount == 0)

        #expect(MLXInferenceEngine.makeFWEMRequestContext(fwem: nil, request: GenerationRequest(prompt: "hi"), allowStore: true) == nil)
    }

    @Test("M3: loadSafetensorsVerified rejects in-place source file mutation detected by post-copy fstat")
    func stagingRejectsConcurrentInPlaceMutation() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("fwem-stage-mut-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appendingPathComponent("sample.safetensors")
        let arr = MLXArray.zeros([4, 4], dtype: .float32)
        try save(arrays: ["w": arr], metadata: ["format": "fwem-memory-v1"], url: fileURL)

        let clean = try FWEMLoader.loadSafetensorsVerified(at: fileURL, maxBytes: 1024 * 1024)
        #expect(clean.arrays["w"] != nil)

        #expect(throws: BasaltError.self) {
            _ = try FWEMLoader.loadSafetensorsVerified(at: fileURL, maxBytes: 1024 * 1024) {
                try? FileManager.default.setAttributes(
                    [.modificationDate: Date().addingTimeInterval(120)],
                    ofItemAtPath: fileURL.path
                )
            }
        }

        #expect(throws: BasaltError.self) {
            _ = try FWEMLoader.loadSafetensorsVerified(at: fileURL, maxBytes: 1024 * 1024) {
                if let handle = try? FileHandle(forUpdating: fileURL) {
                    defer { try? handle.close() }
                    _ = try? handle.seekToEnd()
                    try? handle.write(contentsOf: Data([0x00]))
                }
            }
        }
    }

    @Test("M5: Rejects incompatible launch modes (MTP and ring attention) when FWEM is attached instead of silent fallback")
    func failClosedOnIncompatibleLaunchModes() throws {
        let model = try TinyModel.make(.qwen35)
        let dir = try FWEMTestFixture.makeAdapterDirectory(for: model, hiddenSize: 64, expansion: 2, includeLoRA: false)
        defer { try? FileManager.default.removeItem(at: dir) }

        let opts = FWEMRuntimeOptions(adapterPath: dir.path, activeWindow: 6, evictChunkSize: 4)
        let runtime = try FWEMLoader.loadAndAttach(from: dir, to: model, options: opts)
        defer { runtime.detach(from: model) }

        let modelCtx = ModelContext(
            configuration: ModelConfiguration(id: "tiny"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        )
        let lmInput = LMInput(tokens: MLXArray([Int32(1), 2, 3]))
        let launcher = GenerationLauncher(
            input: lmInput, params: GenerateParameters(maxTokens: 2), components: GenerationComponents(),
            tools: nil, context: modelCtx, started: .now
        )
        var mtpOpts = LaunchOptions(params: GenerateParameters(maxTokens: 2))
        mtpOpts.mtp = true
        var ringOpts = LaunchOptions(params: GenerateParameters(maxTokens: 2))
        ringOpts.ringShards = 2
        FWEMRequestContext.withContext(FWEMRequestContext(enabled: true, namespace: nil, allowStore: false)) {
            #expect(throws: BasaltError.self) {
                _ = try MLXInferenceEngine.launchCustomIterator(
                    start: launcher, input: lmInput, options: mtpOpts, context: modelCtx, launchParams: GenerateParameters(maxTokens: 2)
                )
            }
            #expect(throws: BasaltError.self) {
                _ = try MLXInferenceEngine.launchCustomIterator(
                    start: launcher, input: lmInput, options: ringOpts, context: modelCtx, launchParams: GenerateParameters(maxTokens: 2)
                )
            }
        }
    }
}

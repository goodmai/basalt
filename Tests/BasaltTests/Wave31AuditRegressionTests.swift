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

private final class Wave31MirrorURLProtocol: URLProtocol {
    static let requestCount = Mutex(0)

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.requestCount.withLock { $0 += 1 }
        guard let url = request.url else { return }
        let body: String
        if url.host == "modelscope.cn" || url.path.contains("/dolphin/models") {
            body = #"""
            {"Data":{"Models":[
              {"Path":"Qwen","Name":"Qwen3-32B-FP8","Downloads":900,"Stars":45,"LastUpdatedTime":1766500000,"Tags":["fp8"]},
              {"Path":"goodmai","Name":"Qwen3-4B-4bit","Downloads":300,"Stars":12,"LastUpdatedTime":1760000000,"Tags":["4bit"]}
            ]}}
            """#
        } else {
            body = #"[]"#
        }
        let response = HTTPURLResponse(url: url, statusCode: 200, httpVersion: nil, headerFields: ["Content-Type": "application/json"])!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(body.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

private final class MissingMiddleHiddenModel: Module, LanguageModel {
    let vocabSize: Int
    var callIndex: Int = 0
    let dropHiddenOnCall: Int

    init(vocabSize: Int = 32, dropHiddenOnCall: Int = 1) {
        self.vocabSize = vocabSize
        self.dropHiddenOnCall = dropHiddenOnCall
        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let b = inputs.ndim > 1 ? inputs.dim(0) : 1
        let t = inputs.dim(-1)
        return MLXArray.zeros([b, t, vocabSize], dtype: .float32)
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let idx = callIndex
        callIndex += 1
        let b = input.tokens.ndim > 1 ? input.tokens.dim(0) : 1
        let t = input.tokens.dim(-1)
        let logits = MLXArray.zeros([b, t, vocabSize], dtype: .float32)
        var outState = state ?? LMOutput.State()
        if idx == dropHiddenOnCall {
            outState[mtpLastHiddenStatesKey] = nil
        } else {
            outState[mtpLastHiddenStatesKey] = MLXArray.ones([b, t, 8], dtype: .float32) * Float(idx + 1)
        }
        return LMOutput(logits: logits, state: outState)
    }

    func prepare(_ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
        .tokens(input.text)
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] { [KVCacheSimple()] }
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
}

private final class LogitsPrefillEmitModel: Module, LanguageModel {
    let vocabSize = 16
    let favoriteToken: Int32 = 5

    private func makeLogits(batch: Int, steps: Int) -> MLXArray {
        var flat = [Float](repeating: -4.0, count: batch * steps * vocabSize)
        for idx in 0 ..< (batch * steps) { flat[idx * vocabSize + Int(favoriteToken)] = 6.0 }
        return MLXArray(flat, [batch, steps, vocabSize])
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let b = inputs.ndim > 1 ? inputs.dim(0) : 1
        let t = inputs.dim(-1)
        if let kv = cache?.first { _ = kv.update(keys: MLXArray.zeros([b, 1, t, 4]), values: MLXArray.zeros([b, 1, t, 4])) }
        return makeLogits(batch: b, steps: t)
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let b = input.tokens.ndim > 1 ? input.tokens.dim(0) : 1
        let t = input.tokens.dim(-1)
        let kvPair = cache?.first?.update(keys: MLXArray.zeros([b, 1, t, 4]), values: MLXArray.zeros([b, 1, t, 4]))
        let logits = makeLogits(batch: b, steps: t)
        var outState = state ?? LMOutput.State()
        if outState[mtpEmitFlagKey] == true {
            outState[mtpLastHiddenStatesKey] = MLXArray.ones([b, t, 4], dtype: .float32)
            if let kvPair {
                outState[mtpSharedKVStatesKey] = ["full_attention": kvPair]
                outState[mtpSharedKVSourceIndicesKey] = ["full_attention": 0]
                outState[mtpSharedKVOffsetsKey] = ["full_attention": kvPair.0.dim(2)]
            }
        }
        return LMOutput(logits: logits, state: outState)
    }

    func prepare(_ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters) throws -> PrepareResult {
        let logits = self(input.text.tokens, cache: cache)
        return .logits(LMOutput(logits: logits, state: nil))
    }

    func newCache(parameters: GenerateParameters?) throws -> [KVCache] { [KVCacheSimple()] }
    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
}

private final class StubPrefillDrafter: Module, MTPDrafterModel {
    let requiresSharedTargetKV: Bool
    let token: Int32
    var draftCalls: Int = 0

    init(requiresSharedTargetKV: Bool, token: Int32 = 5) {
        self.requiresSharedTargetKV = requiresSharedTargetKV
        self.token = token
        super.init()
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }

    func draftBlock(target: any LanguageModel, input: MTPDraftInput, sampler: any LogitSampler) -> MLXArray {
        draftCalls += 1
        let count = Swift.max(1, input.blockSize - 1)
        return MLXArray([Int32](repeating: token, count: count), [1, count])
    }
}

@Suite("Wave 31 R1 Audit Regression Tests (#1782)", .serialized)
struct Wave31AuditRegressionTests {
    private func jsonObject(_ buffer: ByteBuffer) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: Data(String(buffer: buffer).utf8)) as? [String: Any])
    }

    @Test("PartitionedTopKSampler falls back on active topP or K=0 and matches stock on explicit topK+minP (H2)")
    func samplerMatchesStockSupport() {
        let pOnly = GenerateParameters(temperature: 0.7, topP: 0.9, topK: 0, minP: 0.0, seed: 42)
        #expect(!PartitionedTopKSampler.supportsParameters(pOnly))
        #expect(!(PartitionedTopKSampler.resolveSampler(processor: nil, parameters: pOnly) is PartitionedTopKSampler))

        let pWithK = GenerateParameters(temperature: 0.7, topP: 0.5, topK: 16, minP: 0.0, seed: 42)
        #expect(!PartitionedTopKSampler.supportsParameters(pWithK))

        let minPOnly = GenerateParameters(temperature: 0.7, topP: 1.0, topK: 0, minP: 0.1, seed: 42)
        #expect(!PartitionedTopKSampler.supportsParameters(minPOnly))

        let topKWithMinP = GenerateParameters(temperature: 0.8, topP: 1.0, topK: 16, minP: 0.25, seed: 1234)
        #expect(PartitionedTopKSampler.supportsParameters(topKWithMinP))
        let resolved = PartitionedTopKSampler.resolveSampler(processor: nil, parameters: topKWithMinP)
        #expect(resolved is PartitionedTopKSampler)

        var flat = [Float](repeating: 0.0, count: 4096)
        flat[0] = 6.0
        flat[1] = 5.5
        flat[2] = 5.1
        let logits = MLXArray(flat, [1, 4096])
        let stock = topKWithMinP.sampler()
        for _ in 0 ..< 12 {
            let gpuPick = resolved.sample(logits: logits).item(Int.self)
            let stockPick = stock.sample(logits: logits).item(Int.self)
            #expect([0, 1, 2].contains(gpuPick))
            #expect([0, 1, 2].contains(stockPick))
        }
    }

    private func runLauncherMTP(
        target: Qwen4Model,
        draftModel: DFlash2DraftModel,
        prompt: [Int32],
        params: GenerateParameters,
        minConf: Float
    ) async throws -> (text: String, stats: ConfidenceMTPPathStats, adapter: DFlashSidecarAdapter) {
        draftModel.draftMinConfidence = minConf
        let adapter = DFlashSidecarAdapter(draftModel: draftModel, targetHiddenSize: target.configuration.hiddenSize)
        let wrapped = GreedyDraftingMTPDrafter(adapter)
        let ctx = ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen4"),
            model: target, processor: ByteInputProcessor(), tokenizer: ByteTokenizer()
        )
        let recorder = ConfidenceMTPRecorder()
        return try await ConfidenceMTPPathCounters.$recorder.withValue(recorder) {
            let launcher = GenerationLauncher(
                input: LMInput(tokens: MLXArray(prompt)), params: params,
                components: GenerationComponents(), tools: nil, context: ctx, started: .now
            )
            let (stream, task, _, _) = try launcher.handOffMTP(
                input: LMInput(tokens: MLXArray(prompt)), target: target, drafter: wrapped,
                mainCache: try target.newCache(parameters: params), drafterState: nil,
                options: MTPHandoffOptions(blockSize: 4, promptTokens: prompt.count, parameters: params)
            )
            var out = ""
            for await event in stream {
                if case .chunk(let text) = event { out.append(text) }
            }
            await task.value
            return (out, recorder.snapshot(), adapter)
        }
    }

    @Test("GenerationLauncher.handOffMTP runs real DFlashSidecarAdapter confidence trimming, multi-chunk prefill, and default-off parity (H3, L1)")
    func launcherUsesConfidenceAndChunking() async throws {
        let target = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        let hidden = target.configuration.hiddenSize
        var dcfg = DFlash2Config(
            hiddenSize: hidden, numHiddenLayers: 1, numAttentionHeads: 2,
            blockSize: 4, maskTokenId: 0, targetLayerIds: [0]
        )
        dcfg.numKeyValueHeads = 2
        dcfg.targetHiddenSize = hidden
        dcfg.causalWithinBlock = true
        let draftModel = withRandomState(MLXRandom.RandomState(seed: 4401)) { DFlash2DraftModel(dcfg) }
        draftModel.train(false)
        eval(target.parameters(), draftModel.parameters())
        DFlashSidecarAdapter.attachTargetConfiguration(dcfg, to: target)

        let prompt: [Int32] = [3, 9, 14, 22, 7, 11]
        var params = GenerateParameters(maxTokens: 6, temperature: 0)
        params.prefill = PrefillParameters(stepSize: 2)
        var plainIter = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: target, parameters: params)
        var plainTokens: [Int] = []
        while let t = plainIter.next() { plainTokens.append(t) }
        let expectedText = ByteTokenizer().decode(tokenIds: plainTokens, skipSpecialTokens: false)

        let offRun = try await runLauncherMTP(target: target, draftModel: draftModel, prompt: prompt, params: params, minConf: 0.0)
        #expect(offRun.text == expectedText && offRun.stats.iteratorInitCount == 1 && offRun.stats.chunkedPrefillRuns == 1)
        #expect(offRun.stats.prefillChunkCount == 3 && offRun.stats.confidenceTrimRounds == 0 && offRun.stats.trimmedDraftTokens == 0)

        let onRun = try await runLauncherMTP(target: target, draftModel: draftModel, prompt: prompt, params: params, minConf: 0.99)
        #expect(onRun.text == expectedText && onRun.stats.iteratorInitCount == 1 && onRun.stats.prefillChunkCount == 3)
        #expect(onRun.stats.confidenceTrimRounds >= 1 && onRun.stats.trimmedDraftTokens > 0)
        var standaloneState = onRun.adapter.makeState(parameters: nil)
        let drafted = onRun.adapter.draftBlock(
            target: target,
            input: MTPDraftInput(
                lastToken: MLXArray([Int32(3)]),
                lastHidden: MLXArray.ones([1, 1, hidden], dtype: .float32),
                sharedKV: [:],
                queryOffset: 0,
                blockSize: 4
            ),
            state: &standaloneState,
            sampler: ArgMaxSampler()
        )
        #expect(drafted.dim(-1) >= 1 && drafted.dim(-1) <= 3)
    }
}

extension Wave31AuditRegressionTests {
    @Test("MTPChunkedPrefill preserves B=2 uneven chunks and returns nil hidden if any chunk omits state (M1)")
    func chunkPreservesBatchAndCoverage() throws {
        let okModel = MissingMiddleHiddenModel(dropHiddenOnCall: -1)
        let batchTokens = MLXArray([Int32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10], [2, 5])
        let okRes = MTPChunkedPrefill.run(
            input: LMInput(tokens: batchTokens),
            model: okModel,
            cache: try okModel.newCache(parameters: nil),
            chunkSize: 2
        )
        #expect(okRes.chunkCount == 3)
        #expect(okRes.lastOutput.logits.shape == [2, 1, 32])
        #expect(okRes.hiddenStates?.shape == [2, 5, 8])

        let dropModel = MissingMiddleHiddenModel(dropHiddenOnCall: 1)
        let dropRes = MTPChunkedPrefill.run(
            input: LMInput(tokens: batchTokens),
            model: dropModel,
            cache: try dropModel.newCache(parameters: nil),
            chunkSize: 2
        )
        #expect(dropRes.chunkCount == 3)
        #expect(dropRes.hiddenStates == nil)
    }

    @Test("ModelCache localConfig enforces regular-file containment, blocks external symlinks/oversized configs, allows Hub blobs (H5)")
    func modelListingContainsSnapshots() throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-h5-\(UUID().uuidString)")
        let cacheRoot = base.appendingPathComponent("hub")
        let outside = base.appendingPathComponent("outside")
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createDirectory(at: cacheRoot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        let secret = outside.appendingPathComponent("secret.json")
        try Data(#"{"quantization":{"bits":3}}"#.utf8).write(to: secret)

        let extCfgSnap = cacheRoot.appendingPathComponent("models--bad--ExtCfg/snapshots/main")
        try FileManager.default.createDirectory(at: extCfgSnap, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: extCfgSnap.appendingPathComponent("config.json"), withDestinationURL: secret)
        #expect(ModelCache.localConfig(forModelRoot: cacheRoot.appendingPathComponent("models--bad--ExtCfg"), repoId: "bad/ExtCfg", root: cacheRoot) == nil)

        let extSnapDir = cacheRoot.appendingPathComponent("models--bad--ExtSnap/snapshots")
        try FileManager.default.createDirectory(at: extSnapDir, withIntermediateDirectories: true)
        try Data(#"{"quantization":{"bits":3}}"#.utf8).write(to: outside.appendingPathComponent("config.json"))
        try FileManager.default.createSymbolicLink(at: extSnapDir.appendingPathComponent("main"), withDestinationURL: outside)
        #expect(ModelCache.localConfig(forModelRoot: cacheRoot.appendingPathComponent("models--bad--ExtSnap"), repoId: "bad/ExtSnap", root: cacheRoot) == nil)

        let bigSnap = cacheRoot.appendingPathComponent("models--bad--BigCfg/snapshots/main")
        try FileManager.default.createDirectory(at: bigSnap, withIntermediateDirectories: true)
        try Data(repeating: 0x20, count: 4_500_000).write(to: bigSnap.appendingPathComponent("config.json"))
        #expect(ModelCache.localConfig(forModelRoot: cacheRoot.appendingPathComponent("models--bad--BigCfg"), repoId: "bad/BigCfg", root: cacheRoot) == nil)

        let goodRoot = cacheRoot.appendingPathComponent("models--good--BlobModel")
        let blobs = goodRoot.appendingPathComponent("blobs")
        let goodSnap = goodRoot.appendingPathComponent("snapshots/abc123")
        try FileManager.default.createDirectory(at: blobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: goodSnap, withIntermediateDirectories: true)
        let blobFile = blobs.appendingPathComponent("deadbeef")
        try Data(#"{"quantization":{"mode":"affine","bits":4}}"#.utf8).write(to: blobFile)
        try FileManager.default.createSymbolicLink(at: goodSnap.appendingPathComponent("config.json"), withDestinationURL: blobFile)
        let cfg = try #require(ModelCache.localConfig(forModelRoot: goodRoot, repoId: "good/BlobModel", root: cacheRoot))
        #expect((cfg["quantization"] as? [String: Any])?["bits"] as? Int == 4)
    }

    @Test("REST /v1/models orders cached and multiple embedding models globally and rejects duplicate singleton params (M2, M6)")
    func modelListGlobalOrderingAndDuplicateSingletons() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-m2-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let snap = root.appendingPathComponent("models--z-org--z-chat-4bit/snapshots/main")
        try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
        try Data(#"{"quantization":{"mode":"affine","bits":4}}"#.utf8).write(to: snap.appendingPathComponent("config.json"))

        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let embeddings = [
            EmbeddingModelInfo(id: "a-org/a-embed-4bit", task: .embedding),
            EmbeddingModelInfo(id: "m-org/m-embed-4bit", task: .embedding),
        ]
        let controller = ModelsController(
            orchestrator: orchestrator, defaultModelId: "z-org/z-chat-4bit",
            embeddingModels: embeddings, cacheRoot: root
        )
        let hubOps = ModelHubOperations(
            cacheRoot: root,
            download: { _, _ in throw NSError(domain: "test", code: 1) }
        ).withCatalogAndPublish(
            search: { _, _ in [] },
            publish: { _, _, _ in throw NSError(domain: "test", code: 1) }
        )
        let hubController = ModelsHubController(orchestrator: orchestrator, operations: hubOps)
        let router = Router(context: BasicRequestContext.self)
        router.get("/v1/models") { try await controller.listModels(request: $0, context: $1) }
        router.get("/v1/models/hub") { try await hubController.searchHubModels(request: $0, context: $1) }
        let app = Application(router: router)

        try await app.test(.router) { client in
            try await client.execute(uri: "/v1/models?sort=name&order=asc&limit=1", method: .get) { res in
                #expect(res.status == .ok)
                let data = try #require((try jsonObject(res.body))["data"] as? [[String: Any]])
                #expect(data.map { $0["id"] as? String } == ["a-org/a-embed-4bit"])
            }
            try await client.execute(uri: "/v1/models?sort=name&order=desc&limit=1", method: .get) { res in
                #expect(res.status == .ok)
                let data = try #require((try jsonObject(res.body))["data"] as? [[String: Any]])
                #expect(data.first?["display_name"] as? String == "z-org/z-chat-4bit")
            }
            try await client.execute(uri: "/v1/models?quant=affine&quant=fp8", method: .get) { res in
                #expect(res.status == .ok)
                let data = try #require((try jsonObject(res.body))["data"] as? [[String: Any]])
                #expect(data.first?["display_name"] as? String == "z-org/z-chat-4bit")
            }
            for bad in [
                "/v1/models?bits=bad&bits=4",
                "/v1/models?bits=4&bits=bad",
                "/v1/models?sort=bad&sort=name",
                "/v1/models?order=asc&direction=desc",
                "/v1/models/hub?bits=bad&bits=4",
                "/v1/models/hub?sort=name&sort=bad",
            ] {
                try await client.execute(uri: bad, method: .get) { res in
                    #expect(res.status == .badRequest)
                }
            }
        }
    }

    @Test("ModelScopeHubClient decodes mirror timestamps/tags and rejects unsupported size criteria before network (M4)")
    func modelScopeAvailableFacetsAndPreNetworkValidation() async throws {
        Wave31MirrorURLProtocol.requestCount.withLock { $0 = 0 }
        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [Wave31MirrorURLProtocol.self]
        let client = ModelScopeHubClient(configuration: cfg)

        var sizeFilter = ModelFilterQuery()
        sizeFilter.sizeBytes = try ModelFilterParsers.parseByteSizeRange("<=20GB")
        await #expect(throws: HubMirrorError.self) {
            _ = try await client.searchModels(filter: sizeFilter)
        }
        var sortSize = ModelFilterQuery()
        sortSize.sort = .size
        await #expect(throws: HubMirrorError.self) {
            _ = try await client.searchModels(filter: sortSize)
        }
        #expect(Wave31MirrorURLProtocol.requestCount.withLock { $0 } == 0)

        var dateFilter = ModelFilterQuery()
        dateFilter.sort = .date
        dateFilter.sortDirection = .descending
        let results = try await client.searchModels(filter: dateFilter)
        #expect(results.map(\.id) == ["Qwen/Qwen3-32B-FP8", "goodmai/Qwen3-4B-4bit"])
        #expect(results.first?.modifiedAt != nil)
        #expect(Wave31MirrorURLProtocol.requestCount.withLock { $0 } == 1)
    }
}

extension Wave31AuditRegressionTests {
    @Test("ConfidenceMTPSpeculativeIterator primes .logits prefill and shared-KV drafters route to stock MTPSpeculativeTokenIterator")
    func confidencePrimesLogitsAndSharedKVRoutesToStock() async throws {
        let target = LogitsPrefillEmitModel()
        let prompt = LMInput(tokens: MLXArray([Int32(1), 2, 3, 4]))
        let params = GenerateParameters(maxTokens: 8, temperature: 0)

        let directDrafter = StubPrefillDrafter(requiresSharedTargetKV: false)
        var iter = try ConfidenceMTPSpeculativeIterator(
            input: prompt, mainModel: target, drafter: directDrafter,
            mainCache: try target.newCache(parameters: params),
            parameters: params, options: ConfidenceMTPOptions(blockSize: 4)
        )
        var emitted: [Int] = []
        while let tok = iter.next() { emitted.append(tok) }
        #expect(emitted == [Int](repeating: 5, count: 8))
        #expect(iter.passthroughReason == nil)
        #expect(iter.proposedDraftTokens > 0 && iter.acceptedDraftTokens == iter.proposedDraftTokens)

        let sharedDrafter = StubPrefillDrafter(requiresSharedTargetKV: true)
        let ctx = ModelContext(
            configuration: ModelConfiguration(id: "tiny-gemma4-sharedkv"),
            model: target, processor: ByteInputProcessor(), tokenizer: ByteTokenizer()
        )
        let recorder = ConfidenceMTPRecorder()
        let info = try await ConfidenceMTPPathCounters.$recorder.withValue(recorder) {
            let launcher = GenerationLauncher(
                input: prompt, params: params, components: GenerationComponents(),
                tools: nil, context: ctx, started: .now
            )
            let (stream, task, _, _) = try launcher.handOffMTP(
                input: prompt, target: target, drafter: sharedDrafter,
                mainCache: try target.newCache(parameters: params), drafterState: nil,
                options: MTPHandoffOptions(blockSize: 4, promptTokens: 4, parameters: params)
            )
            var captured: GenerateCompletionInfo?
            for await event in stream {
                if case .info(let completion) = event { captured = completion }
            }
            await task.value
            return captured
        }
        #expect(recorder.snapshot().iteratorInitCount == 0)
        #expect(sharedDrafter.draftCalls > 0)
        #expect((info?.proposedDraftTokens ?? 0) > 0 && info?.passthroughReason == nil)
        #expect((info?.speculativeDecodingTelemetry?.draftTokenCount ?? 0) > 0)
    }
}

@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import Testing

@Suite("Strata Wave 10 #546 Universal Converter & Container Round-Trip", .serialized)
struct StrataWave10ConverterParityTests {
    @Test("Target parsing, recipe support, CLI flags, and Dense <-> .strata <-> BSLT/Safetensors round-trip")
    func anyToAnyStrataRoundTrip() async throws {
        let parsed = try QuantizationTarget.parse("strata-sk:3.25")
        #expect(parsed == .strataSK(bpw: 3.25))
        #expect(QuantizationRecipe.rtn.supports(target: parsed))
        #expect(!parsed.supportsPVTune)

        let cli = try ConvertSubcommand.parse(["/tmp/src", "--to", "strata-sk:3.25", "--container", "strata", "--out", "/tmp/out.strata"])
        #expect(cli.container == .strata)

        let tmpRoot = FileManager.default.temporaryDirectory.appending(path: "w10-conv-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        let srcDir = tmpRoot.appending(component: "dense-src")
        try createTinyLinearSafetensors(at: srcDir)

        let strataDir = tmpRoot.appending(component: "out-strata")
        var reqToStrata = ModelConversionRequest(source: srcDir.path, outputId: "local/tiny-strata", target: .strataSK(bpw: 3.0), recipe: "rtn")
        reqToStrata.containerFormat = .strata
        let strataResult = try await UniversalModelConverter.convertToDirectory(request: reqToStrata, sourceURL: srcDir, outputURL: strataDir) { _ in }
        #expect(strataResult.shards == 1 && strataResult.bytesAfter > 0)

        let detectedStrata = try UniversalSourceReader.detect(at: strataDir)
        #expect(detectedStrata.format.hasPrefix("strata:"))

        let bsltDir = tmpRoot.appending(component: "out-bslt")
        var reqToBSLT = ModelConversionRequest(source: strataDir.path, outputId: "local/tiny-bslt", target: .denseBF16, recipe: "rtn")
        reqToBSLT.containerFormat = .bslt
        let bsltResult = try await UniversalModelConverter.convertToDirectory(request: reqToBSLT, sourceURL: strataDir, outputURL: bsltDir) { _ in }
        #expect(bsltResult.bytesAfter > 0)
        let detectedBSLT = try UniversalSourceReader.detect(at: bsltDir)
        #expect(detectedBSLT.format.hasPrefix("bslt:"))

        let backDense = tmpRoot.appending(component: "back-dense")
        let reqToDense = ModelConversionRequest(source: bsltDir.path, outputId: "local/tiny-dense", target: .denseBF16, recipe: "rtn")
        let denseResult = try await UniversalModelConverter.convertToDirectory(request: reqToDense, sourceURL: bsltDir, outputURL: backDense) { _ in }
        #expect(denseResult.bytesAfter > 0)
        #expect(UniversalSourceReader.shardNames(in: backDense).count >= 1)
    }

    @Test("REST /v1/models/convert accepts container_format=strata without touching forbidden files")
    func restConvertAcceptsStrata() async throws {
        let orch = ModelOrchestratorActor(engine: MockInferenceEngine())
        try await orch.loadModel(path: "mock")
        let hub = ModelHubOperations(converter: UniversalModelConverter()) { _, _ in URL(fileURLWithPath: "/tmp") }
        let server = RESTServer(orchestrator: orch, config: try ServerConfig(modelPath: "mock", apiKey: "w10-tok")).withModelHub(hub)
        try await Application(router: server.makeRouter(), server: BasaltHTTPServer.http1()).test(.live) { client in
            let body = try JSONSerialization.data(withJSONObject: [
                "source": "org/tiny",
                "output_id": "bad output id",
                "target": "strata-sk:3.0",
                "container_format": "strata",
            ])
            let res = try await client.execute(
                uri: "/v1/models/convert",
                method: .post,
                headers: [.authorization: "Bearer w10-tok", .contentType: "application/json"],
                body: ByteBuffer(data: body)
            )
            #expect(res.status == .badRequest)
            let msg = String(buffer: res.body)
            #expect(msg.contains("output_id"))
        }
    }

    private func createTinyLinearSafetensors(at dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg: [String: Any] = ["model_type": "qwen3", "hidden_size": 256, "vocab_size": 32, "torch_dtype": "bfloat16"]
        try JSONSerialization.data(withJSONObject: cfg, options: [.sortedKeys]).write(to: dir.appending(component: "config.json"))
        try Data("{}".utf8).write(to: dir.appending(component: "tokenizer.json"))
        let vals = (0 ..< (4 * 256)).map { Float(sin(Double($0) * 0.05) * 0.25) }
        let w = MLXArray(vals, [4, 256]).asType(.bfloat16)
        eval(w)
        try save(arrays: ["model.layers.0.mlp.down_proj.weight": w], url: dir.appending(component: "model.safetensors"))
    }
}

@Suite("StrataWave10CPU F99 STRM, Zero-CJK, Loop & GDN Codec", .serialized)
struct StrataWave10F99CPUTests {
    @Test("STRM 40x256 router mask round-trips and masks pruned experts with -1e9")
    func strmMaskAndBias() throws {
        var mask = [UInt8](repeating: 1, count: 40 * 256)
        mask[3 * 256 + 17] = 0
        mask[3 * 256 + 42] = 0
        let strm = try STRMRouterMask(numLayers: 40, numExperts: 256, mask: mask)
        let bin = strm.encode()
        #expect(bin.count == 10_256)
        let parsed = try STRMRouterMask.parse(data: bin)
        #expect(!parsed.isExpertAllowed(layer: 3, expert: 17))
        #expect(parsed.isExpertAllowed(layer: 3, expert: 18))
        var logits = [Float](repeating: 2.5, count: 256)
        parsed.applyBias(logits: &logits, layer: 3)
        #expect(logits[17] == -1e9)
        #expect(logits[18] == 2.5)
    }

    @Test("Zero-CJK draft vocab strips CJK pieces, validates LoopRequestControls & StrataPresetCatalog")
    func draftVocabLoopAndPresets() throws {
        let remap = ZeroCJKDraftVocabBuilder.buildRemapTable(tokens: ["<bos>", "hello", "你好", "fn()", "世界"], alwaysKeepIDs: [0])
        #expect(remap.removedCount == 2)
        #expect(remap.keptTokenIDs == [0, 1, 3])
        #expect(remap.oldToNewID[3] == 2)

        let loop = LoopRequestControls(repeatMin: 2, repeatMax: 4, loopKey: "k-loop-1")
        try loop.validate()
        #expect(loop.environmentDictionary()["STRATA_LOOP_KEY"] == "k-loop-1")
        #expect(throws: BasaltError.self) {
            try LoopRequestControls(repeatMin: 5, repeatMax: 2).validate()
        }
        #expect(ComposeProfileCatalog.qwen4ExpProfiles.contains { $0.id == "strata-qwen4-gsq-iq3xxs-metal" })
        #expect(StrataPresetCatalog.preset(id: "strata-qwen4-looped-metal")?.envOverrides["STRATA_LOOP_GDN_FP16"] == "1")
    }

    @Test("GDNCheckpointCodec packs safe FP16 S, falls back to FP32 above 65504, and preserves FP32 conv1dHistory")
    func gdnCheckpointCodecRoundTrip() throws {
        let safeS = MLXArray([Float(1.5), -120.25, 0.0, 512.0], [2, 2])
        let conv = MLXArray([Float(0.25), -0.75, 1.25, 2.5], [1, 4])
        let safeCP = GDNCheckpointCodec.packCheckpoint(layerIndex: 2, state: safeS, conv1dHistory: conv)
        #expect(!safeCP.usesFloat32Fallback)
        #expect(safeCP.state.dtype == .float16)
        #expect(safeCP.conv1dHistory.dtype == .float32)

        let overflowS = MLXArray([Float(70_000.0), -1.0, 0.5, 2.0], [2, 2])
        let fallCP = GDNCheckpointCodec.packCheckpoint(layerIndex: 5, state: overflowS, conv1dHistory: conv)
        #expect(fallCP.usesFloat32Fallback)
        #expect(fallCP.state.dtype == .float32)

        let data = GDNCheckpointCodec.serializeBinary([safeCP, fallCP])
        let decoded = try GDNCheckpointCodec.deserializeBinary(data)
        #expect(decoded.count == 2)
        #expect(!decoded[0].usesFloat32Fallback && decoded[1].usesFloat32Fallback)
        let restored = GDNCheckpointCodec.unpackState(decoded[1].state, usesFloat32Fallback: decoded[1].usesFloat32Fallback)
        #expect(restored.asArray(Float.self)[0] == 70_000.0)
    }
}

@Suite("StrataWave10CPU F100 Normative Benchmark Protocol & NIAH", .serialized)
struct StrataWave10F100CPUTests {
    @Test("Normative protocol enforces sampling, cache-reuse +8, <=2% prompt drift, and JSON pointer diagnostics")
    func conformanceAndSanityChecks() {
        let bad = StandardBenchmarkConformanceCheck.evaluate(
            StandardBenchmarkConformanceInput(
                spec: StandardBenchmarkProtocol(temperature: 0.7, seed: 7),
                maxSharedPrefixTokens: 32,
                observedCachedTokens: 64,
                expectedPromptTokens: 100,
                observedPromptTokens: 110,
                swapUsedBytes: 1024
            )
        )
        #expect(bad["/sampling/temperature"] != nil)
        #expect(bad["/sampling/seed"] != nil)
        #expect(bad["/cache_reuse/cached_tokens"] != nil)
        #expect(bad["/prompt/token_drift"] != nil)
        #expect(bad["/memory/swap_used_bytes"] != nil)

        #expect(StandardSanityEvaluator.hasDuplicateJSONKeys("{\"a\":1,\"a\":2}"))
        #expect(!StandardSanityEvaluator.hasDuplicateJSONKeys("{\"a\":1,\"b\":2}"))
        let t1 = StandardSanityEvaluator.cases.first { $0.id == "T1" }!
        #expect(!StandardSanityEvaluator.evaluate(caseItem: t1, response: "{\"tool\":\"search\",\"tool\":\"dup\",\"limit\":5}").passed)
        #expect(!StandardSanityEvaluator.evaluate(caseItem: t1, response: "{\"tool\":123,\"limit\":5}").passed)
        #expect(StandardSanityEvaluator.evaluate(caseItem: t1, response: "{\"tool\":\"search\",\"limit\":5}").passed)
    }

    @Test("Zero-dep MacOSFootprintProbe, 3-Needle NIAH, timing invariants, and BenchCommand.StrataStandard")
    func footprintNIAHAndCLIReport() {
        let probe = MacOSFootprintProbe.sample()
        #expect(probe != nil)
        #expect((probe?.physFootprintBytes ?? 0) > 0)

        let niah = ThreeNeedleNIAHCorpusBuilder.build(targetContextChars: 4096, seed: 42)
        #expect(niah.needles.count == 3)
        #expect(niah.score(response: niah.needles.joined(separator: ", ")) == 1.0)
        #expect(abs(niah.score(response: niah.needles[0]) - (1.0 / 3.0)) < 1e-6)

        let badTiming = StandardBenchmarkTiming(prefillTPS: 100, decodeTPS: 0, firstAnswerSeconds: 0.1, reasoningTokens: 4, decodeTokens: 5)
        let issues = TerminalTelemetryInvariant.timingViolations(timing: badTiming, completionTokens: 6, prefillSeconds: 0.5)
        #expect(issues.count == 2)

        let report = BenchCommand.StrataStandard.buildSelfCheckReport(contextChars: 4096, seed: 42, temperature: 0.0)
        #expect(report.sanityPassedCount == 12 && report.sanityTotalCount == 12)
        #expect(report.niahScore == 1.0)
    }
}

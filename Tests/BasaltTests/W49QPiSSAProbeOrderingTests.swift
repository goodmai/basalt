import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

private actor ProbeOrderRecordingEngine: InferenceEngine {
    enum Event: Sendable, Equatable {
        case load(deferProbe: Bool)
        case baseProbe
        case loadAdapters([String])
        case probeLoadedModel(adapter: String?)
        case unload
    }

    private var loaded = false
    private var loadedAdapters: [String] = []
    private var currentAdapter: String?
    private(set) var events: [Event] = []
    private let probesModel: Bool
    private let baseProbeError: BasaltError?
    private let deferredProbeError: BasaltError?

    init(
        probesModel: Bool = true,
        baseProbeError: BasaltError? = nil,
        deferredProbeError: BasaltError? = nil
    ) {
        self.probesModel = probesModel
        self.baseProbeError = baseProbeError
        self.deferredProbeError = deferredProbeError
    }

    var isLoaded: Bool { loaded }
    var adapterNames: [String] { loadedAdapters }
    var activeAdapter: String? { currentAdapter }

    func load(modelPath: String) async throws(BasaltError) {
        try await load(modelPath: modelPath, deferProbe: false)
    }

    func load(modelPath: String, deferProbe: Bool) async throws(BasaltError) {
        _ = modelPath
        events.append(.load(deferProbe: deferProbe))
        if probesModel, !deferProbe {
            events.append(.baseProbe)
            if let baseProbeError { throw baseProbeError }
        }
        loaded = true
    }

    func unload() async {
        loaded = false
        currentAdapter = nil
        events.append(.unload)
    }

    func loadAdapters(_ directories: [String: URL]) async throws(BasaltError) {
        guard loaded else { throw .modelNotLoaded }
        let names = directories.keys.sorted()
        loadedAdapters = names
        events.append(.loadAdapters(names))
    }

    func useAdapter(_ name: String?) async throws(BasaltError) {
        currentAdapter = name
    }

    func probeLoadedModel(adapterName: String?) async throws(BasaltError) {
        guard probesModel else { return }
        guard loaded else { throw .modelNotLoaded }
        currentAdapter = adapterName
        events.append(.probeLoadedModel(adapter: adapterName))
        if let deferredProbeError { throw deferredProbeError }
    }

    func generate(request: GenerationRequest) async throws(BasaltError) -> GenerationResponse {
        _ = request
        throw .inferenceError("unused in startup probe ordering test")
    }

    func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        _ = request
        throw .inferenceError("unused in startup probe ordering test")
    }
}

private enum W49ProbeFixture {
    static func makeTempRoot(_ prefix: String) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appending(component: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    static func makeModelDirectory(under root: URL, name: String, configJSON: String) throws -> URL {
        let dir = root.appending(component: name)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(configJSON.utf8).write(to: dir.appending(component: "config.json"))
        return dir
    }

    static func makeLoRAAdapter(under root: URL, name: String, fillB: Float) throws -> URL {
        let dir = root.appending(component: name)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let config = #"{"fine_tune_type": "lora", "num_layers": 4, "lora_parameters": {"rank": 2, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj"]}}"#
        try Data(config.utf8).write(to: dir.appending(component: "adapter_config.json"))
        var arrays: [String: MLXArray] = [:]
        let fillA: Float = fillB.isNaN ? 1.0 : 0.01
        for layer in 0 ..< 4 {
            arrays["model.layers.\(layer).self_attn.q_proj.lora_a"] = MLXArray([Float](repeating: fillA, count: 64 * 2), [64, 2])
            arrays["model.layers.\(layer).self_attn.q_proj.lora_b"] = MLXArray([Float](repeating: fillB, count: 2 * 64), [2, 64])
        }
        MLX.eval(Array(arrays.values))
        try MLX.save(arrays: arrays, url: dir.appending(component: "adapters.safetensors"))
        return dir
    }
}

@Suite("AdapterProbeOrderPolicy matrix and fingerprint isolation (#1779)")
struct W49AdapterProbeOrderPolicyTests {
    struct PolicyCase: Sendable {
        let label: String
        let probesModel: Bool
        let method: String?
        let adapters: [String]
        let defaultAdapter: String?
        let expected: AdapterProbeOrderPolicy.Schedule
    }

    static let policyCases: [PolicyCase] = [
        PolicyCase(label: "QPiSSA with default adapter defers probe", probesModel: true, method: "qpissa", adapters: ["init"], defaultAdapter: "init", expected: .afterAdapterMount(adapterName: "init")),
        PolicyCase(label: "QPiSSA with startup adapter and no default adapter defers probe", probesModel: true, method: "qpissa", adapters: ["init"], defaultAdapter: nil, expected: .afterAdapterMount(adapterName: "init")),
        PolicyCase(label: "QPiSSA mixed case prefers init when multiple adapters lack default", probesModel: true, method: "QPiSSA", adapters: ["beta", "init", "alpha"], defaultAdapter: nil, expected: .afterAdapterMount(adapterName: "init")),
        PolicyCase(label: "QPiSSA respects explicit default adapter over init", probesModel: true, method: "qpissa", adapters: ["init", "sft"], defaultAdapter: "sft", expected: .afterAdapterMount(adapterName: "sft")),
        PolicyCase(label: "QPiSSA without init picks first sorted adapter", probesModel: true, method: "qpissa", adapters: ["zeta", "alpha"], defaultAdapter: nil, expected: .afterAdapterMount(adapterName: "alpha")),
        PolicyCase(label: "LoftQ with default adapter defers probe", probesModel: true, method: "loftq", adapters: ["init"], defaultAdapter: "init", expected: .afterAdapterMount(adapterName: "init")),
        PolicyCase(label: "LoftQ with startup adapter and no default adapter defers probe", probesModel: true, method: "loftq", adapters: ["init"], defaultAdapter: nil, expected: .afterAdapterMount(adapterName: "init")),
        PolicyCase(label: "LoftQ without adapters probes at base load", probesModel: true, method: "loftq", adapters: [], defaultAdapter: nil, expected: .atBaseLoad),
        PolicyCase(label: "Standard model with default adapter defers probe", probesModel: true, method: nil, adapters: ["sft"], defaultAdapter: "sft", expected: .afterAdapterMount(adapterName: "sft")),
        PolicyCase(label: "Standard model with optional adapter and no default probes at base load", probesModel: true, method: nil, adapters: ["sft"], defaultAdapter: nil, expected: .atBaseLoad),
        PolicyCase(label: "Standard model without adapters probes at base load", probesModel: true, method: nil, adapters: [], defaultAdapter: nil, expected: .atBaseLoad),
        PolicyCase(label: "IR-QLoRA without default adapter probes at base load", probesModel: true, method: "ir-qlora", adapters: ["init"], defaultAdapter: nil, expected: .atBaseLoad),
        PolicyCase(label: "IR-QLoRA with default adapter defers probe", probesModel: true, method: "ir-qlora", adapters: ["init"], defaultAdapter: "init", expected: .afterAdapterMount(adapterName: "init")),
        PolicyCase(label: "Legacy boolean quant_aligned_init marker with adapter defers probe", probesModel: true, method: QuantAlignedInitManifest.configKey, adapters: ["init"], defaultAdapter: nil, expected: .afterAdapterMount(adapterName: "init")),
        PolicyCase(label: "No-model-probe disables probe on QPiSSA", probesModel: false, method: "qpissa", adapters: ["init"], defaultAdapter: "init", expected: .disabled),
        PolicyCase(label: "No-model-probe disables probe on LoftQ", probesModel: false, method: "loftq", adapters: ["init"], defaultAdapter: nil, expected: .disabled),
        PolicyCase(label: "No-model-probe disables probe on standard model", probesModel: false, method: nil, adapters: [], defaultAdapter: nil, expected: .disabled),
        PolicyCase(label: "Whitespace default adapter on standard model does not defer", probesModel: true, method: nil, adapters: ["sft"], defaultAdapter: "   ", expected: .atBaseLoad),
        PolicyCase(label: "Unregistered default adapter on standard model does not defer", probesModel: true, method: nil, adapters: ["sft"], defaultAdapter: "missing", expected: .atBaseLoad),
    ]

    @Test("AdapterProbeOrderPolicy matrix covers QPiSSA, LoftQ, standard default adapter, non-adapter, and --no-model-probe", arguments: policyCases)
    func policyMatrix(_ testCase: PolicyCase) {
        let schedule = AdapterProbeOrderPolicy.schedule(
            probesModel: testCase.probesModel,
            quantAlignedInitMethod: testCase.method,
            startupAdapterNames: testCase.adapters,
            defaultAdapter: testCase.defaultAdapter
        )
        #expect(schedule == testCase.expected, "\(testCase.label)")
        #expect(schedule.defersBaseProbe == testCase.expected.defersBaseProbe, "\(testCase.label)")
        #expect(schedule.postMountAdapterName == testCase.expected.postMountAdapterName, "\(testCase.label)")
        #expect(
            AdapterProbeOrderPolicy.shouldDeferBaseProbe(
                probesModel: testCase.probesModel,
                quantAlignedInitMethod: testCase.method,
                startupAdapterNames: testCase.adapters,
                defaultAdapter: testCase.defaultAdapter
            ) == testCase.expected.defersBaseProbe,
            "\(testCase.label)"
        )
    }

    @Test("ModelProbe fingerprint isolates adapter-mounted probes from unmounted base probes and between distinct adapters")
    func probeFingerprintIsolation() throws {
        let root = try W49ProbeFixture.makeTempRoot("w49-probe-fp")
        defer { try? FileManager.default.removeItem(at: root) }
        let modelDir = try W49ProbeFixture.makeModelDirectory(under: root, name: "model", configJSON: #"{"model_type":"qwen3_5"}"#)
        let baseFP = ModelProbe.fingerprint(modelDirectory: modelDir)
        #expect(baseFP == PromptCacheDiskStore.fingerprint(modelDirectory: modelDir))
        let initV1 = ModelProbe.fingerprint(modelDirectory: modelDir, adapterNamespace: "init@sha256:aaaa")
        let initV1Repeat = ModelProbe.fingerprint(modelDirectory: modelDir, adapterNamespace: "init@sha256:aaaa")
        let initV2 = ModelProbe.fingerprint(modelDirectory: modelDir, adapterNamespace: "init@sha256:bbbb")
        let other = ModelProbe.fingerprint(modelDirectory: modelDir, adapterNamespace: "sft@sha256:aaaa")
        #expect(initV1 == initV1Repeat)
        #expect(initV1 != baseFP)
        #expect(initV1 != initV2)
        #expect(initV1 != other)
        #expect(!initV1.contains("/") && !initV1.contains(":"))
        #expect(ModelProbe.stored(fingerprint: initV1) != ModelProbe.stored(fingerprint: baseFP))
    }
}

@Suite("ServeCommand startup probe ordering (#1779)")
struct W49QPiSSAProbeOrderingTests {
    @Test("ServeCommand startup ordering defers probe until after loadAdapters for QPiSSA, LoftQ, and standard default-adapter setups")
    func deferredStartupOrdering() async throws {
        let root = try W49ProbeFixture.makeTempRoot("w49-probe-defer")
        defer { try? FileManager.default.removeItem(at: root) }
        let adapterDir = root.appending(component: "adapter")
        try FileManager.default.createDirectory(at: adapterDir, withIntermediateDirectories: true)
        let qpissaDir = try W49ProbeFixture.makeModelDirectory(under: root, name: "qpissa", configJSON: #"{"model_type":"qwen3_5","quant_aligned_init":{"method":"qpissa"}}"#)
        let loftqDir = try W49ProbeFixture.makeModelDirectory(under: root, name: "loftq", configJSON: #"{"model_type":"qwen3_5","quant_aligned_init":{"method":"loftq"}}"#)
        let standardDir = try W49ProbeFixture.makeModelDirectory(under: root, name: "standard", configJSON: #"{"model_type":"qwen3_5"}"#)

        let scenarios: [(String, URL, [String], String)] = [
            ("qpissa-default", qpissaDir, ["--model", qpissaDir.path, "--adapter", "init=\(adapterDir.path)", "--default-adapter", "init"], "init"),
            ("qpissa-no-default", qpissaDir, ["--model", qpissaDir.path, "--adapter", "init=\(adapterDir.path)"], "init"),
            ("loftq-default", loftqDir, ["--model", loftqDir.path, "--adapter", "init=\(adapterDir.path)", "--default-adapter", "init"], "init"),
            ("loftq-no-default", loftqDir, ["--model", loftqDir.path, "--adapter", "init=\(adapterDir.path)"], "init"),
            ("standard-default", standardDir, ["--model", standardDir.path, "--adapter", "sft=\(adapterDir.path)", "--default-adapter", "sft"], "sft"),
        ]

        for (label, modelDir, args, expectedAdapter) in scenarios {
            let engine = ProbeOrderRecordingEngine(probesModel: true)
            let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
            let command = try ServeCommand.parse(args)
            try await command.load(orchestrator, from: modelDir.path)
            let events = await engine.events
            #expect(
                events == [.load(deferProbe: true), .loadAdapters([expectedAdapter]), .probeLoadedModel(adapter: expectedAdapter)],
                "\(label): got \(events)"
            )
            #expect(await orchestrator.isLoaded, "\(label)")
            #expect(await engine.activeAdapter == expectedAdapter, "\(label)")
        }
    }

    @Test("ServeCommand startup ordering probes during base load when deferral does not apply and skips all probes with --no-model-probe")
    func immediateAndDisabledProbeOrdering() async throws {
        let root = try W49ProbeFixture.makeTempRoot("w49-probe-immediate")
        defer { try? FileManager.default.removeItem(at: root) }
        let adapterDir = root.appending(component: "adapter")
        try FileManager.default.createDirectory(at: adapterDir, withIntermediateDirectories: true)
        let standardDir = try W49ProbeFixture.makeModelDirectory(under: root, name: "standard", configJSON: #"{"model_type":"qwen3_5"}"#)
        let loftqDir = try W49ProbeFixture.makeModelDirectory(under: root, name: "loftq", configJSON: #"{"model_type":"qwen3_5","quant_aligned_init":{"method":"loftq"}}"#)
        let qpissaDir = try W49ProbeFixture.makeModelDirectory(under: root, name: "qpissa", configJSON: #"{"model_type":"qwen3_5","quant_aligned_init":{"method":"qpissa"}}"#)

        let plainEngine = ProbeOrderRecordingEngine(probesModel: true)
        let plainOrch = ModelOrchestratorActor(engine: plainEngine, telemetry: TelemetryTracker())
        try await ServeCommand.parse(["--model", standardDir.path]).load(plainOrch, from: standardDir.path)
        #expect(await plainEngine.events == [.load(deferProbe: false), .baseProbe])

        let optionalAdapterEngine = ProbeOrderRecordingEngine(probesModel: true)
        let optionalAdapterOrch = ModelOrchestratorActor(engine: optionalAdapterEngine, telemetry: TelemetryTracker())
        try await ServeCommand.parse(["--model", standardDir.path, "--adapter", "sft=\(adapterDir.path)"]).load(optionalAdapterOrch, from: standardDir.path)
        #expect(await optionalAdapterEngine.events == [.load(deferProbe: false), .baseProbe, .loadAdapters(["sft"])])

        let bareLoftQEngine = ProbeOrderRecordingEngine(probesModel: true)
        let bareLoftQOrch = ModelOrchestratorActor(engine: bareLoftQEngine, telemetry: TelemetryTracker())
        try await ServeCommand.parse(["--model", loftqDir.path]).load(bareLoftQOrch, from: loftqDir.path)
        #expect(await bareLoftQEngine.events == [.load(deferProbe: false), .baseProbe])

        for modelDir in [qpissaDir, loftqDir] {
            let noProbeEngine = ProbeOrderRecordingEngine(probesModel: false)
            let noProbeOrch = ModelOrchestratorActor(engine: noProbeEngine, telemetry: TelemetryTracker())
            let command = try ServeCommand.parse([
                "--model", modelDir.path, "--no-model-probe",
                "--adapter", "init=\(adapterDir.path)", "--default-adapter", "init",
            ])
            try await command.load(noProbeOrch, from: modelDir.path)
            #expect(await noProbeEngine.events == [.load(deferProbe: false), .loadAdapters(["init"])])
        }
    }

    @Test("Deferred post-adapter probe failure fails closed with ExitCode.failure and unloads the model identically to base probe")
    func deferredProbeFailureFailsClosed() async throws {
        let root = try W49ProbeFixture.makeTempRoot("w49-probe-fail-closed")
        defer { try? FileManager.default.removeItem(at: root) }
        let adapterDir = root.appending(component: "adapter")
        try FileManager.default.createDirectory(at: adapterDir, withIntermediateDirectories: true)
        let qpissaDir = try W49ProbeFixture.makeModelDirectory(under: root, name: "qpissa", configJSON: #"{"model_type":"qwen3_5","quant_aligned_init":{"method":"qpissa"}}"#)
        let standardDir = try W49ProbeFixture.makeModelDirectory(under: root, name: "standard", configJSON: #"{"model_type":"qwen3_5"}"#)
        let probeFailure = BasaltError.modelProbeFailed(
            path: qpissaDir.path,
            check: ModelProbe.Check.finiteLogits.rawValue,
            reason: "NaN logits (post-adapter mount 'init')"
        )

        let deferredEngine = ProbeOrderRecordingEngine(probesModel: true, deferredProbeError: probeFailure)
        let deferredOrch = ModelOrchestratorActor(engine: deferredEngine, telemetry: TelemetryTracker())
        let deferredCmd = try ServeCommand.parse([
            "--model", qpissaDir.path, "--adapter", "init=\(adapterDir.path)", "--default-adapter", "init",
        ])
        let deferredExit = await #expect(throws: ExitCode.self) {
            try await deferredCmd.load(deferredOrch, from: qpissaDir.path)
        }
        #expect(deferredExit?.rawValue == ExitCode.failure.rawValue)
        #expect(
            await deferredEngine.events == [
                .load(deferProbe: true),
                .loadAdapters(["init"]),
                .probeLoadedModel(adapter: "init"),
                .unload,
            ]
        )
        #expect(await !deferredOrch.isLoaded)

        let ggufEngine = ProbeOrderRecordingEngine(probesModel: true, deferredProbeError: probeFailure)
        let ggufOrch = ModelOrchestratorActor(engine: ggufEngine, telemetry: TelemetryTracker())
        let ggufCmd = try ServeCommand.parse([
            "--model", "residual.gguf", "--adapter", "init=\(adapterDir.path)", "--default-adapter", "init",
        ])
        let thrown = await #expect(throws: BasaltError.self) {
            try await ggufCmd.load(ggufOrch, from: qpissaDir.path)
        }
        if case .modelProbeFailed(_, let check, _)? = thrown {
            #expect(check == ModelProbe.Check.finiteLogits.rawValue)
        } else {
            Issue.record("expected .modelProbeFailed for gguf deferred probe, got \(String(describing: thrown))")
        }
        #expect(await !ggufOrch.isLoaded)

        let baseEngine = ProbeOrderRecordingEngine(probesModel: true, baseProbeError: probeFailure)
        let baseOrch = ModelOrchestratorActor(engine: baseEngine, telemetry: TelemetryTracker())
        let baseExit = await #expect(throws: ExitCode.self) {
            try await ServeCommand.parse(["--model", standardDir.path]).load(baseOrch, from: standardDir.path)
        }
        #expect(baseExit?.rawValue == ExitCode.failure.rawValue)
        #expect(await baseEngine.events == [.load(deferProbe: false), .baseProbe])
        #expect(await !baseOrch.isLoaded)
    }
}

@Suite("MLXInferenceEngine post-adapter ModelProbe execution (#1779)", .serialized)
struct W49QPiSSAMLXPostAdapterProbeTests {
    @Test("MLXInferenceEngine probeLoadedModel mounts the requested startup adapter, isolates its cache key, and fails closed on NaN adapter logits")
    func postAdapterProbeExecutionAndFailureRollback() async throws {
        let root = try W49ProbeFixture.makeTempRoot("w49-mlx-post-probe")
        defer { try? FileManager.default.removeItem(at: root) }
        let nonce = UUID().uuidString
        let modelDir = try W49ProbeFixture.makeModelDirectory(
            under: root,
            name: "tiny-model",
            configJSON: #"{"model_type":"qwen3","test_nonce":"\#(nonce)"}"#
        )
        let validDir = try W49ProbeFixture.makeLoRAAdapter(under: root, name: "init-valid", fillB: 0.01)
        let brokenDir = try W49ProbeFixture.makeLoRAAdapter(under: root, name: "init-broken", fillB: .nan)

        var config = EngineConfiguration.standard
        config.wiresWorkingSet = false
        config.probesModel = true
        let engine = MLXInferenceEngine(config)
        let container = ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-qwen3-post-probe"),
            model: try TinyModel.make(.qwen3),
            processor: ByteInputProcessor(),
            tokenizer: ASCIITokenizer()
        ))
        await engine.attach(container, modelDescription: modelDir.path)
        try await engine.loadAdapters(["init": validDir, "broken": brokenDir])

        let validNamespace = try #require(await engine.modelFacts.adapters["init"]?.namespace)
        let brokenNamespace = try #require(await engine.modelFacts.adapters["broken"]?.namespace)
        let baseCacheURL = ModelProbe.stored(fingerprint: ModelProbe.fingerprint(modelDirectory: modelDir))
        let validCacheURL = ModelProbe.stored(fingerprint: ModelProbe.fingerprint(modelDirectory: modelDir, adapterNamespace: validNamespace))
        let brokenCacheURL = ModelProbe.stored(fingerprint: ModelProbe.fingerprint(modelDirectory: modelDir, adapterNamespace: brokenNamespace))
        defer {
            try? FileManager.default.removeItem(at: baseCacheURL)
            try? FileManager.default.removeItem(at: validCacheURL)
            try? FileManager.default.removeItem(at: brokenCacheURL)
        }

        try await engine.probeLoadedModel(adapterName: "init")
        #expect(await engine.activeAdapter == "init")
        #expect(FileManager.default.fileExists(atPath: validCacheURL.path))
        #expect(!FileManager.default.fileExists(atPath: baseCacheURL.path))

        let failure = await #expect(throws: BasaltError.self) {
            try await engine.probeLoadedModel(adapterName: "broken")
        }
        if case .modelProbeFailed(_, let check, let reason)? = failure {
            #expect(check == ModelProbe.Check.finiteLogits.rawValue)
            #expect(reason.contains("post-adapter mount 'broken'"))
        } else {
            Issue.record("expected .modelProbeFailed for NaN adapter, got \(String(describing: failure))")
        }
        #expect(await engine.activeAdapter == "init")
    }
}

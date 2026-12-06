import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import Jinja
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

private enum SageFixtureBuilder {
    static let prompt = [5, 9, 13, 17, 21, 25, 29, 33]

    static func qwen35MoeConfigJSON(quantization: [String: Any]? = nil) throws -> Data {
        let baseURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/ReferenceLogits/qwen3_5_moe/config.json")
        var json = try #require(
            try JSONSerialization.jsonObject(with: Data(contentsOf: baseURL)) as? [String: Any])
        if let quantization {
            json["quantization"] = quantization
        }
        return try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
    }

    static func qwen35MoeTextConfigJSON() throws -> Data {
        let raw = TinyModel.Family.qwen35Moe.config.replacingOccurrences(
            of: "\"model_type\": \"qwen3_5_text\"",
            with: "\"model_type\": \"qwen3_5_moe_text\"")
        return Data(raw.utf8)
    }

    static func baseModelWeights(quantization: (groupSize: Int, bits: Int, mode: QuantizationMode)? = nil, nvfp4GlobalScale: Bool = false) throws -> [String: MLXArray] {
        let cfgData = try qwen35MoeConfigJSON()
        let config = try JSONDecoder.json5().decode(MLXLLM::Qwen35Configuration.self, from: cfgData)
        let model = withRandomState(MLXRandom.RandomState(seed: 19)) { Qwen35MoEModel(config) }
        try model.prepare()
        eval(model)
        if let q = quantization {
            quantize(model: model, groupSize: q.groupSize, bits: q.bits, mode: q.mode)
            eval(model)
        }
        var weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        if nvfp4GlobalScale {
            var updated: [String: MLXArray] = [:]
            let scales = MLXArray([Float(1.25), 0.75, 2.0, 0.5], [4])
            for (key, value) in weights {
                updated[key] = value
                if key.contains(".switch_mlp."), key.hasSuffix(".scales") {
                    let base = String(key.dropLast(".scales".count))
                    updated[base + ".global_scale"] = scales
                }
            }
            weights = updated
        }
        return weights
    }

    static func fuseGateUp(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = weights
        for key in Array(out.keys) where key.hasSuffix(".switch_mlp.gate_proj.weight") {
            let prefix = String(key.dropLast(".switch_mlp.gate_proj.weight".count))
            guard let gate = out.removeValue(forKey: key),
                  let up = out.removeValue(forKey: "\(prefix).switch_mlp.up_proj.weight"),
                  let down = out.removeValue(forKey: "\(prefix).switch_mlp.down_proj.weight") else { continue }
            out["\(prefix).experts.gate_up_proj"] = concatenated([gate, up], axis: -2)
            out["\(prefix).experts.down_proj"] = down
        }
        return out
    }

    static func unfuseExperts(_ weights: [String: MLXArray], prefixMode: String) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (rawKey, value) in weights {
            let key = rewritePrefix(rawKey, mode: prefixMode)
            if let marker = key.range(of: ".switch_mlp.") {
                let stem = String(key[..<marker.lowerBound])
                let tail = String(key[marker.upperBound...])
                let parts = tail.split(separator: ".", maxSplits: 1).map(String.init)
                guard parts.count == 2 else { continue }
                let (proj, suffix) = (parts[0], parts[1])
                let experts = value.dim(0)
                for e in 0 ..< experts {
                    let slice = suffix == "global_scale" ? value[e].reshaped([1]) : value[e]
                    out["\(stem).experts.\(e).\(proj).\(suffix)"] = slice
                }
            } else {
                out[key] = value
            }
        }
        return out
    }

    static func rewritePrefix(_ key: String, mode: String) -> String {
        guard key.hasPrefix("language_model.model.") else {
            if mode == "bare", key.hasPrefix("language_model.") {
                return String(key.dropFirst("language_model.".count))
            }
            return key
        }
        let rest = String(key.dropFirst("language_model.model.".count))
        switch mode {
        case "hf": return "model.language_model.\(rest)"
        case "bare": return "model.\(rest)"
        default: return key
        }
    }

    static func writeShardedCheckpoint(
        configData: Data,
        weights: [String: MLXArray],
        zeroIndexedShards: Bool = true,
        symlinkSnapshot: Bool = false
    ) throws -> (root: URL, directory: URL) {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("sage-a15-\(UUID().uuidString)")
        let rawDir = symlinkSnapshot ? root.appendingPathComponent("raw") : root
        try fm.createDirectory(at: rawDir, withIntermediateDirectories: true)
        try configData.write(to: rawDir.appendingPathComponent("config.json"))
        let sortedKeys = weights.keys.sorted()
        let split = max(1, sortedKeys.count / 2)
        let shard0Name = zeroIndexedShards ? "model-00000-of-00002.safetensors" : "model-00001-of-00002.safetensors"
        let shard1Name = zeroIndexedShards ? "model-00001-of-00002.safetensors" : "model-00002-of-00002.safetensors"
        let part0 = Dictionary(uniqueKeysWithValues: sortedKeys[..<split].compactMap { k in weights[k].map { (k, $0) } })
        let part1 = Dictionary(uniqueKeysWithValues: sortedKeys[split...].compactMap { k in weights[k].map { (k, $0) } })
        try save(arrays: part0, url: rawDir.appendingPathComponent(shard0Name))
        try save(arrays: part1, url: rawDir.appendingPathComponent(shard1Name))
        var weightMap: [String: String] = [:]
        for k in part0.keys { weightMap[k] = shard0Name }
        for k in part1.keys { weightMap[k] = shard1Name }
        let index: [String: Any] = ["metadata": ["total_size": 0], "weight_map": weightMap]
        try JSONSerialization.data(withJSONObject: index, options: [.sortedKeys])
            .write(to: rawDir.appendingPathComponent("model.safetensors.index.json"))
        guard symlinkSnapshot else { return (root, rawDir) }
        let blobs = root.appendingPathComponent("blobs")
        let snapshot = root.appendingPathComponent("snapshots/rev")
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        try fm.createDirectory(at: snapshot, withIntermediateDirectories: true)
        for (idx, name) in ["config.json", shard0Name, shard1Name, "model.safetensors.index.json"].enumerated() {
            let blobName = "sha256blob\(idx)"
            try fm.copyItem(at: rawDir.appendingPathComponent(name), to: blobs.appendingPathComponent(blobName))
            try fm.createSymbolicLink(
                atPath: snapshot.appendingPathComponent(name).path,
                withDestinationPath: "../../blobs/\(blobName)")
        }
        return (root, snapshot)
    }

    static func evaluateModel(_ container: ModelContainer) async throws -> (logits: [Float], tokens: [Int]) {
        try await container.perform { context in
            let inputs = MLXArray(prompt.map(Int32.init)).reshaped(1, -1)
            let logits = context.model(inputs, cache: try context.model.newCache(parameters: nil)).asType(.float32)
            eval(logits)
            let greedy = try LookupFixture.baseline(context.model, prompt: prompt, maxTokens: 12)
            return (logits.flattened().asArray(Float.self), greedy)
        }
    }

    static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
    }
}

@Suite("Sage-A1.5 unfused qwen3_5_moe experts and ExpertStreaming parity (#980)", .serialized)
struct SageA15SupportTests {
    @Test("Dense unfused qwen3_5_moe experts across 00000-indexed shards and HF symlinks match fused gate_up_proj/down_proj",
          arguments: ["language_model", "hf", "bare"])
    func denseUnfusedParityAcrossPrefixes(prefixMode: String) async throws {
        let cfg = try SageFixtureBuilder.qwen35MoeConfigJSON()
        let baseWeights = try SageFixtureBuilder.baseModelWeights()
        let fused = try SageFixtureBuilder.writeShardedCheckpoint(
            configData: cfg, weights: SageFixtureBuilder.fuseGateUp(baseWeights), zeroIndexedShards: false)
        let unfused = try SageFixtureBuilder.writeShardedCheckpoint(
            configData: cfg,
            weights: SageFixtureBuilder.unfuseExperts(baseWeights, prefixMode: prefixMode),
            zeroIndexedShards: true,
            symlinkSnapshot: true)
        defer {
            try? FileManager.default.removeItem(at: fused.root)
            try? FileManager.default.removeItem(at: unfused.root)
        }

        let fusedContainer = try await loadModelContainer(from: fused.directory, using: ByteTokenizerLoader())
        let unfusedContainer = try #require(
            try await Qwen35MoEUnfusedLoader.loadContainer(from: unfused.directory, tokenizerLoader: ByteTokenizerLoader()))

        let expected = try await SageFixtureBuilder.evaluateModel(fusedContainer)
        let actual = try await SageFixtureBuilder.evaluateModel(unfusedContainer)
        #expect(actual.tokens == expected.tokens)
        #expect(SageFixtureBuilder.maxAbsDiff(actual.logits, expected.logits) <= 1e-5)
    }

    @Test("4-bit quantized unfused qwen3_5_moe experts across 00000-indexed shards and HF symlinks match fused quantized forward bitwise")
    func quantizedAffineUnfusedParity() async throws {
        let cfg = try SageFixtureBuilder.qwen35MoeConfigJSON(quantization: ["bits": 4, "group_size": 32, "mode": "affine"])
        let baseWeights = try SageFixtureBuilder.baseModelWeights(quantization: (32, 4, .affine))
        let fused = try SageFixtureBuilder.writeShardedCheckpoint(configData: cfg, weights: baseWeights, zeroIndexedShards: false)
        let unfused = try SageFixtureBuilder.writeShardedCheckpoint(
            configData: cfg,
            weights: SageFixtureBuilder.unfuseExperts(baseWeights, prefixMode: "hf"),
            zeroIndexedShards: true,
            symlinkSnapshot: true)
        defer {
            try? FileManager.default.removeItem(at: fused.root)
            try? FileManager.default.removeItem(at: unfused.root)
        }

        let fusedContainer = try await loadModelContainer(from: fused.directory, using: ByteTokenizerLoader())
        let unfusedContainer = try #require(
            try await Qwen35MoEUnfusedLoader.loadContainer(from: unfused.directory, tokenizerLoader: ByteTokenizerLoader()))

        let expected = try await SageFixtureBuilder.evaluateModel(fusedContainer)
        let actual = try await SageFixtureBuilder.evaluateModel(unfusedContainer)
        #expect(actual.tokens == expected.tokens)
        #expect(actual.logits == expected.logits)
    }

    @Test("NVFP4 unfused qwen3_5_moe experts preserve per-expert global_scale and match fused NVFP4 forward and deep check")
    func nvfp4UnfusedGlobalScaleParity() async throws {
        let cfg = try SageFixtureBuilder.qwen35MoeConfigJSON(quantization: ["bits": 4, "group_size": 16, "mode": "nvfp4"])
        let baseWeights = try SageFixtureBuilder.baseModelWeights(quantization: (16, 4, .nvfp4), nvfp4GlobalScale: true)
        let fused = try SageFixtureBuilder.writeShardedCheckpoint(configData: cfg, weights: baseWeights, zeroIndexedShards: false)
        let unfused = try SageFixtureBuilder.writeShardedCheckpoint(
            configData: cfg,
            weights: SageFixtureBuilder.unfuseExperts(baseWeights, prefixMode: "bare"),
            zeroIndexedShards: true,
            symlinkSnapshot: true)
        defer {
            try? FileManager.default.removeItem(at: fused.root)
            try? FileManager.default.removeItem(at: unfused.root)
        }

        let fusedContainer = try await loadModelContainer(from: fused.directory, using: ByteTokenizerLoader())
        let unfusedContainer = try #require(
            try await Qwen35MoEUnfusedLoader.loadContainer(from: unfused.directory, tokenizerLoader: ByteTokenizerLoader()))

        let expected = try await SageFixtureBuilder.evaluateModel(fusedContainer)
        let actual = try await SageFixtureBuilder.evaluateModel(unfusedContainer)
        #expect(actual.tokens == expected.tokens)
        #expect(actual.logits == expected.logits)

        let tensors = Dictionary(uniqueKeysWithValues: unfused.directory.safetensorsHeaders())
        let problems = await ModelDeepCheck.loadProblems(configuration: cfg, tensors: tensors, metadata: [:])
        #expect(problems.isEmpty)
    }

    @Test("qwen3_5_moe_text unfused checkpoint loads cleanly and matches resident Qwen35TextModel")
    func qwen35MoeTextUnfusedParity() async throws {
        let cfg = try SageFixtureBuilder.qwen35MoeTextConfigJSON()
        let textConfig = try JSONDecoder.json5().decode(Qwen35TextConfiguration.self, from: cfg)
        let model = withRandomState(MLXRandom.RandomState(seed: 23)) { Qwen35TextModel(textConfig) }
        try model.prepare()
        eval(model)
        let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let unfused = try SageFixtureBuilder.writeShardedCheckpoint(
            configData: cfg,
            weights: SageFixtureBuilder.unfuseExperts(weights, prefixMode: "language_model"),
            zeroIndexedShards: true)
        defer { try? FileManager.default.removeItem(at: unfused.root) }

        let loaded = try #require(
            try await Qwen35MoEUnfusedLoader.loadContainer(from: unfused.directory, tokenizerLoader: ByteTokenizerLoader()))
        let inputs = MLXArray(SageFixtureBuilder.prompt.map(Int32.init)).reshaped(1, -1)
        let expectedLogits = model(inputs, cache: try model.newCache(parameters: nil)).asType(.float32)
        eval(expectedLogits)
        let expectedTokens = try LookupFixture.baseline(model, prompt: SageFixtureBuilder.prompt, maxTokens: 12)
        let actual = try await SageFixtureBuilder.evaluateModel(loaded)
        #expect(actual.tokens == expectedTokens)
        #expect(actual.logits == expectedLogits.flattened().asArray(Float.self))
    }

    @Test("ExpertStreaming streams unfused dense and 4-bit qwen3_5_moe checkpoints across 00000-indexed symlink shards with bitwise parity",
          arguments: [false, true])
    func expertStreamingUnfusedParity(quantized: Bool) async throws {
        let quantSpec: [String: Any]? = quantized ? ["bits": 4, "group_size": 32, "mode": "affine"] : nil
        let cfg = try SageFixtureBuilder.qwen35MoeConfigJSON(quantization: quantSpec)
        let baseWeights = try SageFixtureBuilder.baseModelWeights(quantization: quantized ? (32, 4, .affine) : nil)
        let unfused = try SageFixtureBuilder.writeShardedCheckpoint(
            configData: cfg,
            weights: SageFixtureBuilder.unfuseExperts(baseWeights, prefixMode: "hf"),
            zeroIndexedShards: true,
            symlinkSnapshot: true)
        defer { try? FileManager.default.removeItem(at: unfused.root) }

        #expect(ModelFitAnalyzer.hasStackedExperts(in: unfused.directory))
        let summary = try #require(ModelFitAnalyzer.stackedExperts(in: unfused.directory))
        #expect(summary.expertBytes > .zero && summary.residentWeights > .zero)
        let tightBudget = summary.residentWeights + summary.expertBytes / 2
        let classified = ModelFitAnalyzer.classifyDirectory(unfused.directory, workingSetBudget: tightBudget)
        #expect(classified.fitLevel == .moeTieredStreaming)
        #expect(ModelFitAnalyzer.autoExpertStreaming(directory: unfused.directory, workingSetBudget: tightBudget, environment: [:]) != nil)

        let resident = try #require(
            try await Qwen35MoEUnfusedLoader.loadContainer(from: unfused.directory, tokenizerLoader: ByteTokenizerLoader()))
        let expected = try await SageFixtureBuilder.evaluateModel(resident)
        for cache in [ByteCount(1 << 30), ByteCount(1)] {
            let streamed = try #require(
                try await ExpertStreamingLoader.loadContainer(
                    from: unfused.directory, streaming: ExpertStreaming(cacheBytes: cache), tokenizerLoader: ByteTokenizerLoader()))
            let actual = try await SageFixtureBuilder.evaluateModel(streamed)
            #expect(actual.tokens == expected.tokens)
            #expect(actual.logits == expected.logits)
            let stats = try #require(await streamed.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
            #expect(stats.misses > 0)
        }
    }
}

@Suite("Sage-A1.5 model-mtp sidecar and verification template validation (#980)", .serialized)
struct SageA15MTPAndVerificationTests {
    @Test("MTPSidecar discovers model-mtp.safetensors through HF symlinks, stacks unfused MTP experts, and matches plain greedy decode")
    func modelMTPSidecarUnfusedExperts() async throws {
        let cfg = try SageFixtureBuilder.qwen35MoeConfigJSON()
        let baseWeights = try SageFixtureBuilder.baseModelWeights()
        let ckpt = try SageFixtureBuilder.writeShardedCheckpoint(
            configData: cfg, weights: baseWeights, zeroIndexedShards: true, symlinkSnapshot: true)
        defer { try? FileManager.default.removeItem(at: ckpt.root) }

        let qwenCfg = try JSONDecoder.json5().decode(MLXLLM::Qwen35Configuration.self, from: cfg)
        let mtp = withRandomState(MLXRandom.RandomState(seed: 31)) { Qwen35MTPDraftModel(qwenCfg, preconvertedNorms: true) }
        eval(mtp)
        let rawMTP = Dictionary(uniqueKeysWithValues: mtp.parameters().flattened())
        var unfusedMTP: [String: MLXArray] = [:]
        for (key, value) in rawMTP {
            if let marker = key.range(of: ".switch_mlp.") {
                let stem = String(key[..<marker.lowerBound])
                let tail = String(key[marker.upperBound...])
                let parts = tail.split(separator: ".", maxSplits: 1).map(String.init)
                for e in 0 ..< value.dim(0) {
                    unfusedMTP["model.language_model.\(stem).experts.\(e).\(parts[0]).\(parts[1])"] = value[e]
                }
            } else {
                unfusedMTP["model.language_model.\(key)"] = value
            }
        }
        let rawMTPURL = ckpt.root.appendingPathComponent("raw/model-mtp.safetensors")
        let blobURL = ckpt.root.appendingPathComponent("blobs/sha256mtp")
        try save(arrays: unfusedMTP, url: rawMTPURL)
        try FileManager.default.copyItem(at: rawMTPURL, to: blobURL)
        try FileManager.default.createSymbolicLink(
            atPath: ckpt.directory.appendingPathComponent("model-mtp.safetensors").path,
            withDestinationPath: "../../blobs/sha256mtp")

        let discovered = try #require(MTPSidecar.file(in: ckpt.directory))
        #expect(discovered.lastPathComponent == "model-mtp.safetensors")

        let container = try await loadModelContainer(from: ckpt.directory, using: ByteTokenizerLoader())
        try await container.perform { context in
            let found = try #require(try MTPSidecar.loadWithSource(directory: ckpt.directory, target: context.model))
            #expect(found.source.lastPathComponent == "model-mtp.safetensors")
            let prompt = LMInput(tokens: MLXArray(SageFixtureBuilder.prompt.map(Int32.init)))
            let params = GenerateParameters(maxTokens: 10, temperature: 0)
            let plain = Array(IteratorSequence(try TokenIterator(input: prompt, model: context.model, parameters: params)))
            var spec = try MTPSpeculativeTokenIterator(
                input: prompt, mainModel: context.model, drafter: found.drafter, parameters: params, blockSize: 4)
            var drafted: [Int] = []
            while let token = spec.next() { drafted.append(token) }
            #expect(spec.proposedCount > 0)
            #expect(drafted == plain)
        }
    }

    @Test("buildTemplateContext forwards verification boolean and engine rejects missing or whitespace system message with HTTP 400")
    func verificationContextAndStrict400Refusal() async throws {
        var reqTrue = GenerationRequest(prompt: "", messages: [
            ChatMessageInput(role: .system, text: "Verify steps."),
            ChatMessageInput(role: .user, text: "2+2?"),
        ])
        reqTrue.templateVerification = true
        let ctxTrue = MLXInferenceEngine.buildTemplateContext(request: reqTrue, profile: QwenProfile())
        #expect(ctxTrue?["verification"] as? Bool == true)

        var reqFalse = reqTrue
        reqFalse.templateVerification = false
        let ctxFalse = MLXInferenceEngine.buildTemplateContext(request: reqFalse, profile: QwenProfile())
        #expect(ctxFalse?["verification"] as? Bool == false)

        let reqNil = GenerationRequest(prompt: "", messages: reqTrue.messages)
        let ctxNil = MLXInferenceEngine.buildTemplateContext(request: reqNil, profile: QwenProfile())
        #expect(ctxNil?["verification"] == nil)

        let engine = try await TinyModel.engine(.qwen35Moe)
        let container = try #require(await engine.container)
        let badTurnLists: [[ChatMessageInput]] = [
            [ChatMessageInput(role: .user, text: "No system message.")],
            [ChatMessageInput(role: .system, text: "   \n\t  "), ChatMessageInput(role: .user, text: "Blank system.")],
        ]
        for turns in badTurnLists {
            var badReq = GenerationRequest(prompt: "", maxTokens: 4, temperature: 0, messages: turns)
            badReq.templateVerification = true
            do {
                _ = try await engine.renderedSageTokens(for: badReq, container: container)
                Issue.record("expected HTTP 400 invalidRequestStructure for missing/blank system message")
            } catch let error as BasaltError {
                #expect(error.httpStatus == 400)
            }
        }
    }

    @Test("Sage-A1.5 verification template appends protocol trigger idempotently and rejects non-boolean verification via REST with HTTP 400")
    func sageTemplateIdempotencyAndRestValidation() async throws {
        let templateSource = """
        {%- set verify_tail = 'Verification protocol: enabled' %}
        {%- set verify_trigger = '\\n\\n' + verify_tail %}
        {%- set verify_on = verification is defined and verification %}
        {%- if verify_on and (messages[0].role != 'system' or not messages[0].content|trim) %}
            {{- raise_exception('verification=true requires a non-empty system message') }}
        {%- endif %}
        {%- for m in messages %}
            {%- set content = m.content|trim %}
            {%- if loop.first and m.role == 'system' and verify_on and not content.endswith(verify_tail) %}
                {%- set content = content + verify_trigger %}
            {%- endif %}
            {{- '<|im_start|>' + m.role + '\\n' + content + '<|im_end|>\\n' }}
        {%- endfor %}
        """
        let template = try Template(templateSource, with: .init(lstripBlocks: true, trimBlocks: true))
        let once = try template.render([
            "messages": .array([
                .object(["role": .string("system"), "content": .string("Be exact.")]),
                .object(["role": .string("user"), "content": .string("Solve.")]),
            ]),
            "verification": .boolean(true),
        ])
        #expect(once.contains("Be exact.\n\nVerification protocol: enabled<|im_end|>"))

        let already = try template.render([
            "messages": .array([
                .object(["role": .string("system"), "content": .string("Be exact.\n\nVerification protocol: enabled")]),
                .object(["role": .string("user"), "content": .string("Solve.")]),
            ]),
            "verification": .boolean(true),
        ])
        #expect(already == once)

        let engine = try await TinyModel.engine(.qwen35Moe)
        let orchestrator = ModelOrchestratorActor(engine: engine, maxTokens: 4096, telemetry: TelemetryTracker())
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "Duckets/Sage-A1.5-MLX-4bit"))
        let app = Application(router: server.makeRouter())
        try await app.test(.router) { client in
            let invalidBodies = [
                #"{"messages":[{"role":"system","content":"Be exact."},{"role":"user","content":"Hi"}],"max_tokens":2,"chat_template_kwargs":{"verification":"true"}}"#,
                #"{"messages":[{"role":"system","content":"Be exact."},{"role":"user","content":"Hi"}],"max_tokens":2,"chat_template_kwargs":{"verification":1}}"#,
                #"{"messages":[{"role":"system","content":"   "},{"role":"user","content":"Hi"}],"max_tokens":2,"chat_template_kwargs":{"verification":true}}"#,
                #"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"chat_template_kwargs":{"verification":true}}"#,
            ]
            for body in invalidBodies {
                try await client.execute(
                    uri: "/v1/chat/completions", method: .post, headers: [.contentType: "application/json"],
                    body: ByteBuffer(string: body)
                ) { res in
                    #expect(res.status == .badRequest)
                }
            }
        }
    }
}

private extension MLXInferenceEngine {
    func renderedSageTokens(for request: GenerationRequest, container: ModelContainer) async throws -> [Int] {
        try await render(request, tools: nil, images: [:], container: container).input.text.tokens.asArray(Int.self)
    }
}

private extension URL {
    func safetensorsHeaders() -> [(String, ModelInspector.Tensor)] {
        let urls = (try? ExpertStreamingLoader.shardURLs(in: self)) ?? []
        var out: [(String, ModelInspector.Tensor)] = []
        for url in urls {
            let resolved = url.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: resolved.path)[.size] as? Int64) ?? 0
            if case .success(let header) = ModelInspector.readSafetensors(at: resolved, fileSize: size) {
                out.append(contentsOf: header.tensors.map { ($0.key, $0.value) })
            }
        }
        return out
    }
}

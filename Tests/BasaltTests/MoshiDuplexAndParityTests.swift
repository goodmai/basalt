import Foundation
import Hummingbird
import HummingbirdTesting
import HTTPTypes
import MLX
import MLXLMCommon
import MLXNN
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer
@testable import BasaltSpeech

private struct MoshiReference {
    let weights: [String: MLXArray]
    let config: MoshiConfiguration

    init(_ model: MoshiModel) {
        self.weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.asType(.float32)) })
        self.config = model.configuration
    }

    func forwardText(_ tokens: [Int32]) throws -> MLXArray {
        var h = try weight("text_emb.weight")[MLXArray(tokens)].expandedDimensions(axis: 0)
        h = try runTemporal(h, offset: 0)
        return try linear(try rmsNorm(h, "out_norm.weight"), "text_linear")
    }

    func stepSequence(
        textTokens: [Int32],
        agentAudio: [[Int32]],
        userAudio: [[Int32]]
    ) throws -> [(textToken: Int32, agentCodes: [Int32], textLogits: MLXArray, audioLogits: MLXArray)] {
        var fusedRows: [MLXArray] = []
        for t in 0 ..< textTokens.count {
            var v = try weight("text_emb.weight")[MLXArray([textTokens[t]])]
            for q in 0 ..< config.numAgentCodebooks {
                v = v + (try weight("emb.\(q).weight")[MLXArray([agentAudio[t][q]])])
            }
            for q in 0 ..< config.numUserCodebooks {
                v = v + (try weight("emb.\(config.numAgentCodebooks + q).weight")[MLXArray([userAudio[t][q]])])
            }
            fusedRows.append(v)
        }
        let hSeq = try runTemporal(concatenated(fusedRows, axis: 0).expandedDimensions(axis: 0), offset: 0)
        var out: [(Int32, [Int32], MLXArray, MLXArray)] = []
        for t in 0 ..< textTokens.count {
            let hT = try rmsNorm(hSeq[0 ..< 1, t ..< (t + 1)], "out_norm.weight").squeezed(axis: 1)
            let txtLogits = try linear(hT, "text_linear")
            let nextTxt = argMax(txtLogits, axis: -1).asType(.int32).item(Int32.self)
            let dep = try runDepformer(temporalHidden: hT, textToken: nextTxt)
            out.append((nextTxt, dep.codes, txtLogits, dep.logits))
        }
        return out
    }

    private func runTemporal(_ x: MLXArray, offset: Int) throws -> MLXArray {
        var h = x
        let rope = RoPE(dimensions: config.headDim, traditional: false, base: config.ropeTheta)
        for layer in 0 ..< config.numHiddenLayers {
            let p = "transformer.\(layer)."
            let xn = try rmsNorm(h, p + "input_layernorm.weight")
            let attn = try gqa(xn, prefix: p + "self_attn.", heads: config.numAttentionHeads, kvHeads: config.numKeyValueHeads, headDim: config.headDim, rope: rope)
            h = h + attn
            let mn = try rmsNorm(h, p + "post_attention_layernorm.weight")
            let mlp = try linear(silu(try linear(mn, p + "mlp.gate_proj")) * (try linear(mn, p + "mlp.up_proj")), p + "mlp.down_proj")
            h = h + mlp
        }
        return h
    }

    private func runDepformer(temporalHidden: MLXArray, textToken: Int32) throws -> (codes: [Int32], logits: MLXArray) {
        let dep = config.depformer
        let qCount = config.numAgentCodebooks
        var seqInputs: [MLXArray] = []
        var codes: [Int32] = []
        var stepLogits: [MLXArray] = []
        var keysByLayer = Array(repeating: [MLXArray](), count: dep.numHiddenLayers)
        var valsByLayer = Array(repeating: [MLXArray](), count: dep.numHiddenLayers)

        for s in 0 ..< qCount {
            let tokEmb = s == 0
                ? try weight("depformer.depformer_text_emb.weight")[MLXArray([textToken])]
                : try weight("depformer.depformer_emb.\(s - 1).weight")[MLXArray([codes[s - 1]])]
            var h = (try linear(temporalHidden, "depformer.depformer_in.\(s)") + tokEmb).expandedDimensions(axis: 1)
            for l in 0 ..< dep.numHiddenLayers {
                let stepIdx = dep.weightsPerStep ? s : 0
                let p = "depformer.layers.\(l).steps.\(stepIdx)."
                let xn = try rmsNorm(h, p + "input_layernorm.weight")
                let (attnOut, kNew, vNew) = try stepAttention(xn, prefix: p + "self_attn.", pastK: keysByLayer[l], pastV: valsByLayer[l], dep: dep)
                keysByLayer[l] = kNew
                valsByLayer[l] = vNew
                h = h + attnOut
                let mn = try rmsNorm(h, p + "post_attention_layernorm.weight")
                h = h + (try linear(silu(try linear(mn, p + "mlp.gate_proj")) * (try linear(mn, p + "mlp.up_proj")), p + "mlp.down_proj"))
            }
            let logits = try linear(try rmsNorm(h, "depformer.out_norm.weight").squeezed(axis: 1), "depformer.linears.\(s)")
            let code = argMax(logits, axis: -1).asType(.int32).item(Int32.self)
            codes.append(code)
            stepLogits.append(logits)
            seqInputs.append(h)
        }
        return (codes, stacked(stepLogits, axis: 1))
    }

    private func stepAttention(
        _ x: MLXArray,
        prefix: String,
        pastK: [MLXArray],
        pastV: [MLXArray],
        dep: MoshiDepformerConfiguration
    ) throws -> (out: MLXArray, keys: [MLXArray], vals: [MLXArray]) {
        let q = try linear(x, prefix + "q_proj").reshaped(1, 1, dep.numAttentionHeads, dep.headDim).transposed(0, 2, 1, 3)
        let k = try linear(x, prefix + "k_proj").reshaped(1, 1, dep.numKeyValueHeads, dep.headDim).transposed(0, 2, 1, 3)
        let v = try linear(x, prefix + "v_proj").reshaped(1, 1, dep.numKeyValueHeads, dep.headDim).transposed(0, 2, 1, 3)
        let nextK = pastK + [k]
        let nextV = pastV + [v]
        let allK = concatenated(nextK, axis: 2)
        let allV = concatenated(nextV, axis: 2)
        let scale = 1.0 / Float(dep.headDim).squareRoot()
        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: allK, values: allV, scale: scale, mask: .none)
        let out = try linear(attn.transposed(0, 2, 1, 3).reshaped(1, 1, -1), prefix + "o_proj")
        return (out, nextK, nextV)
    }

    private func gqa(
        _ x: MLXArray,
        prefix: String,
        heads: Int,
        kvHeads: Int,
        headDim: Int,
        rope: RoPE
    ) throws -> MLXArray {
        let b = x.dim(0), t = x.dim(1)
        let q = rope(try linear(x, prefix + "q_proj").reshaped(b, t, heads, headDim).transposed(0, 2, 1, 3))
        let k = rope(try linear(x, prefix + "k_proj").reshaped(b, t, kvHeads, headDim).transposed(0, 2, 1, 3))
        let v = try linear(x, prefix + "v_proj").reshaped(b, t, kvHeads, headDim).transposed(0, 2, 1, 3)
        let mask: MLXFast.ScaledDotProductAttentionMaskMode = t > 1 ? .causal : .none
        let attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1.0 / Float(headDim).squareRoot(), mask: mask)
        return try linear(attn.transposed(0, 2, 1, 3).reshaped(b, t, -1), prefix + "o_proj")
    }

    private func rmsNorm(_ x: MLXArray, _ key: String) throws -> MLXArray {
        let w = try weight(key)
        return x * rsqrt(mean(x * x, axis: -1, keepDims: true) + config.rmsNormEps) * w
    }

    private func weight(_ key: String) throws -> MLXArray {
        try #require(weights[key], "Missing reference weight \(key)")
    }

    private func linear(_ x: MLXArray, _ key: String) throws -> MLXArray {
        matmul(x, try weight(key + ".weight").T)
    }
}

private enum MoshiTestCheckpoint {
    static func writeCombined(moshi: MoshiModel, mimi: MimiStreamingCodec, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var configDict = try #require(
            JSONSerialization.jsonObject(with: Data(TinyModel.Family.moshiConfig.utf8)) as? [String: Any]
        )
        let mimiData = try JSONEncoder().encode(mimi.config)
        configDict["mimi_config"] = try JSONSerialization.jsonObject(with: mimiData)
        let merged = try JSONSerialization.data(withJSONObject: configDict)
        try merged.write(to: dir.appending(component: "config.json"))

        var raw: [String: MLXArray] = [:]
        for (k, v) in moshi.parameters().flattened() { raw[k] = v.asType(.float32) }
        for (k, v) in mimi.parameters().flattened() { raw["mimi." + k] = v.asType(.float32) }
        try MLX.save(arrays: raw, url: dir.appending(component: "moshi.safetensors"))
    }
}

@Suite("Moshi-7B temporal + depth transformers, inner monologue, duplex session, and /v1/audio/duplex routes (#826, #228)", .serialized)
struct MoshiDuplexAndParityTests {
    static func relativeGap(_ got: MLXArray, _ reference: MLXArray) -> Float {
        MLX.abs(got - reference).max().item(Float.self) / max(MLX.abs(reference).max().item(Float.self), 1e-12)
    }

    @Test("TinyModel.Family.moshi is registered in ModelCapabilities and type registries and matches stock MLX temporal + depth ops")
    func moshiTemporalAndDepthParityAgainstStockMLX() async throws {
        #expect(ModelCapabilities.of(modelType: "moshi")?.allows(.promptCacheReuse) == true)
        let loadable = await MLXInferenceEngine.loadableModelTypes(among: ["moshi", "moshiko", "personaplex"])
        #expect(Set(loadable) == Set(["moshi", "moshiko", "personaplex"]))

        let model = try #require(try TinyModel.make(.moshi) as? MoshiModel)
        let reference = MoshiReference(model)

        let prompt: [Int32] = [1, 17, 42, 99, 5, 13]
        let gotTextLogits = model(MLXArray(prompt).reshaped(1, -1), cache: nil)
        let refTextLogits = try reference.forwardText(prompt)
        eval(gotTextLogits, refTextLogits)
        #expect(Self.relativeGap(gotTextLogits, refTextLogits) <= 1e-4)

        let textSteps: [Int32] = [1, 14, 29, 77]
        let agentAudio: [[Int32]] = [
            [64, 64, 64, 64, 64, 64, 64, 64],
            [3, 12, 21, 30, 41, 52, 7, 19],
            [8, 17, 26, 35, 44, 53, 62, 11],
            [15, 24, 33, 42, 51, 60, 4, 28],
        ]
        let userAudio: [[Int32]] = [
            [5, 10, 15, 20, 25, 30, 35, 40],
            [6, 11, 16, 21, 26, 31, 36, 41],
            [7, 12, 17, 22, 27, 32, 37, 42],
            [8, 13, 18, 23, 28, 33, 38, 43],
        ]
        let refSteps = try reference.stepSequence(textTokens: textSteps, agentAudio: agentAudio, userAudio: userAudio)
        let cache = try model.newCache(parameters: nil)
        for t in 0 ..< textSteps.count {
            let step = model.stepFrame(
                textToken: MLXArray([textSteps[t]]),
                agentAudioCodes: MLXArray(agentAudio[t]).reshaped(1, -1),
                userAudioCodes: MLXArray(userAudio[t]).reshaped(1, -1),
                cache: cache,
                sampling: .greedy
            )
            eval(step.textToken, step.agentAudioCodes, step.textLogits, step.audioLogits)
            #expect(step.textToken.item(Int32.self) == refSteps[t].textToken)
            #expect(step.agentAudioCodes.reshaped(-1).asArray(Int32.self) == refSteps[t].agentCodes)
            #expect(Self.relativeGap(step.textLogits, refSteps[t].textLogits) <= 1e-4)
            #expect(Self.relativeGap(step.audioLogits, refSteps[t].audioLogits) <= 1e-4)
        }
    }

    @Test("MoshiWeightSanitizer splits Kyutai packed QKV and SwiGLU tensors and ignores mimi.* prefix")
    func moshiSanitizeKyutaiLayout() throws {
        let model = try #require(try TinyModel.make(.moshi) as? MoshiModel)
        let cfg = model.configuration
        let dep = cfg.depformer
        var kyutai: [String: MLXArray] = [
            "mimi.encoder.init_conv.conv.weight": MLXArray.zeros([1], dtype: .float32),
            "text_emb.weight": model.textEmb.weight,
            "out_norm.alpha": model.outNorm.weight,
            "text_linear.weight": try #require(model.textLinear).weight,
            "depformer_text_emb.weight": model.depformer.depformerTextEmb.weight,
        ]
        for (i, emb) in model.audioEmbs.enumerated() { kyutai["emb.\(i).weight"] = emb.weight }
        for (i, lin) in model.depformer.depformerIn.enumerated() { kyutai["depformer_in.\(i).weight"] = lin.weight }
        for (i, emb) in model.depformer.depformerEmb.enumerated() { kyutai["depformer_emb.\(i).weight"] = emb.weight }
        for (i, lin) in model.depformer.linears.enumerated() { kyutai["linears.\(i).weight"] = lin.weight }
        for (i, layer) in model.transformer.enumerated() {
            let p = "transformer.layers.\(i)."
            kyutai[p + "input_layernorm.weight"] = layer.inputLayernorm.weight
            kyutai[p + "post_attention_layernorm.weight"] = layer.postAttentionLayernorm.weight
            kyutai[p + "self_attn.in_proj_weight"] = concatenated([layer.selfAttn.qProj.weight, layer.selfAttn.kProj.weight, layer.selfAttn.vProj.weight], axis: 0)
            kyutai[p + "self_attn.out_proj.weight"] = layer.selfAttn.oProj.weight
            kyutai[p + "gating.linear_in.weight"] = concatenated([layer.mlp.gateProj.weight, layer.mlp.upProj.weight], axis: 0)
            kyutai[p + "gating.linear_out.weight"] = layer.mlp.downProj.weight
        }
        for (l, dLayer) in model.depformer.layers.enumerated() {
            let p = "depformer.layers.\(l)."
            var inProjs: [MLXArray] = []
            var outProjs: [MLXArray] = []
            for (s, step) in dLayer.steps.enumerated() {
                kyutai[p + "norm1.alpha"] = step.inputLayernorm.weight
                kyutai[p + "norm2.alpha"] = step.postAttentionLayernorm.weight
                inProjs.append(concatenated([step.selfAttn.qProj.weight, step.selfAttn.kProj.weight, step.selfAttn.vProj.weight], axis: 0))
                outProjs.append(step.selfAttn.oProj.weight)
                kyutai[p + "gating.\(s).linear_in.weight"] = concatenated([step.mlp.gateProj.weight, step.mlp.upProj.weight], axis: 0)
                kyutai[p + "gating.\(s).linear_out.weight"] = step.mlp.downProj.weight
            }
            if dep.weightsPerStep {
                kyutai[p + "self_attn.in_proj_weight"] = concatenated(inProjs, axis: 0)
                kyutai[p + "self_attn.out_proj.weight"] = concatenated(outProjs, axis: 0)
            }
        }
        let sanitized = model.sanitize(weights: kyutai)
        #expect(!sanitized.keys.contains { $0.hasPrefix("mimi.") })
        #expect(sanitized["transformer.0.self_attn.q_proj.weight"] != nil)
        #expect(sanitized["transformer.0.mlp.gate_proj.weight"] != nil)
        #expect(sanitized["depformer.layers.0.steps.3.self_attn.v_proj.weight"] != nil)
    }

    @Test("MoshiDuplexProvider runs 80 ms streaming frames end-to-end and BasaltServer serves /v1/audio/duplex routes")
    func fullDuplexSessionAndRESTRoutes() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "moshi-duplex-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let moshi = try #require(try TinyModel.make(.moshi) as? MoshiModel)
        let mimi = MimiStreamingCodec(config: .tinyReal, seed: 826)
        try MoshiTestCheckpoint.writeCombined(moshi: moshi, mimi: mimi, to: dir)

        let provider = try await MoshiDuplexProvider(directory: dir, modelID: "kyutai/moshiko-tiny")
        let info = await provider.info
        #expect(info.sampleRate == 24_000 && info.frameSamples == 1_920 && abs(info.frameStrideMs - 80.0) < 1e-6)

        let session = try await provider.startSession()
        let pcm = (0 ..< (1_920 * 2)).map { Float(0.35 * sin(2.0 * .pi * 260.0 * Double($0) / 24_000.0)) }
        let inputStream = DuplexAudioFrameChunker.streamFrames(from: pcm, sourceRate: 24_000, targetRate: 24_000, frameSamples: 1_920)
        var outputs: [DuplexFrameOutput] = []
        for try await step in await session.stream(inputStream) {
            outputs.append(step)
        }
        #expect(outputs.count == 2)
        #expect(outputs.allSatisfy { $0.pcmSamples.count == 1_920 && $0.userAudioCodes.count == 8 && $0.agentAudioCodes.count == 8 && $0.textToken != nil })
        await #expect(throws: BasaltError.self) {
            _ = try await session.step(DuplexFrameInput(pcmSamples: Array(repeating: 0, count: 1_920)))
        }

        let orchestrator = ModelOrchestratorActor(engine: MockInferenceEngine(), telemetry: TelemetryTracker())
        let server = RESTServer(orchestrator: orchestrator, config: try ServerConfig(modelPath: "org/mock-model"))
            .withDuplexSpeech(provider)
        let wavData = WAVEncoder.encode(samples: Array(pcm.prefix(1_920)), sampleRate: 24_000)

        try await Application(router: server.makeRouter()).test(.router) { client in
            let modelsRes = try await client.execute(uri: "/v1/audio/duplex/models", method: .get) { res in
                (res.status, Data(res.body.readableBytesView))
            }
            #expect(modelsRes.0 == .ok)
            let modelsJSON = try #require(JSONSerialization.jsonObject(with: modelsRes.1) as? [String: Any])
            let models = try #require(modelsJSON["models"] as? [[String: Any]])
            #expect(models.first?["model_id"] as? String == "kyutai/moshiko-tiny")

            let sseBody = #"{"audio":"\#(wavData.base64EncodedString())","format":"wav","stream_format":"sse"}"#
            let sseRes = try await client.execute(
                uri: "/v1/audio/duplex",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: sseBody)
            ) { res in (res.status, res.headers[.contentType], String(buffer: res.body)) }
            #expect(sseRes.0 == .ok && sseRes.1 == "text/event-stream")
            #expect(sseRes.2.contains("event: duplex.delta"))
            #expect(sseRes.2.contains("event: duplex.done"))

            let wavBody = #"{"audio":"\#(wavData.base64EncodedString())","format":"wav","stream_format":"audio"}"#
            let wavRes = try await client.execute(
                uri: "/v1/audio/duplex",
                method: .post,
                headers: [.contentType: "application/json"],
                body: ByteBuffer(string: wavBody)
            ) { res in (res.status, res.headers[.contentType], Data(res.body.readableBytesView)) }
            #expect(wavRes.0 == .ok && wavRes.1 == "audio/wav")
            let decoded = try WAVEncoder.decode(wavRes.2)
            #expect(decoded.sampleRate == 24_000 && decoded.samples.count == 1_920)
        }
    }

    @Test("BasaltSpeech DuplexAudioFrameChunker resamples 16 kHz audio and SpeechPipelineDuplexSession runs turn commits")
    func basaltSpeechChunkerAndPipelineSession() async throws {
        var chunker = DuplexAudioFrameChunker(sampleRate: 24_000, frameSamples: 1_920)
        let pcm16k = (0 ..< 1_600).map { Float(0.4 * sin(2.0 * .pi * 220.0 * Double($0) / 16_000.0)) }
        var frames = chunker.push(pcm16k, sourceRate: 16_000)
        if let tail = chunker.flush() { frames.append(tail) }
        #expect(frames.count == 2)
        #expect(frames.allSatisfy { $0.pcmSamples.count == 1_920 && $0.sampleRate == 24_000 })

        let pipeline = SpeechPipelineDuplexSession(
            sampleRate: 24_000,
            frameSamples: 1_920,
            synthesizer: SineSpeechSynthesizer(sampleRate: 24_000, chunkSizes: [240])
        )
        _ = try await pipeline.step(DuplexFrameInput(pcmSamples: frames[0].pcmSamples, vadOverride: 0.9, eotOverride: 0.1))
        _ = try await pipeline.step(DuplexFrameInput(pcmSamples: frames[0].pcmSamples, vadOverride: 0.9, eotOverride: 0.1))
        let committed = try await pipeline.step(DuplexFrameInput(pcmSamples: frames[1].pcmSamples, vadOverride: 0.05, eotOverride: 0.9))
        #expect(committed.turnDecision == .commitTurn(speakerId: 0))
        #expect(committed.pcmSamples.count == 240)
        await pipeline.close()
    }
}

import Foundation
import Testing
import MLX
import BasaltCore
@testable import BasaltInference
@testable import BasaltSpeech

private enum Speech1296Fixtures {
    static func deterministicTensor(shape: [Int], seed: Int, scale: Float = 0.25) -> SpeechTensor {
        let count = shape.reduce(1, *)
        let values = (0 ..< count).map { i -> Float in
            let angle = Double((i + 1) * 17 + seed * 31) * 0.19
            return Float(sin(angle)) * scale
        }
        return SpeechTensor(shape: shape, values: values, dtype: .f32)
    }

    static func makeF5AndVocosCheckpoint(spec: FlowMatchingTTSSpec, f5Dir: URL, vocosDir: URL) throws {
        try FileManager.default.createDirectory(at: f5Dir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: vocosDir, withIntermediateDirectories: true)
        var ditTensors: [String: SpeechTensor] = [
            "initted": SpeechTensor(shape: [1], intValues: [1]),
            "ema_model.transformer.text_embed.weight": deterministicTensor(shape: [spec.vocabSize, spec.hiddenDim], seed: 1, scale: 0.4),
            "ema_model.transformer.time_embed.time_mlp.0.weight": deterministicTensor(shape: [spec.hiddenDim, 2], seed: 2, scale: 0.4),
            "ema_model.transformer.input_embed.proj.weight": deterministicTensor(shape: [spec.hiddenDim, spec.melBins * 2 + spec.hiddenDim], seed: 3, scale: 0.2),
            "ema_model.transformer.proj_out.weight": deterministicTensor(shape: [spec.melBins, spec.hiddenDim], seed: 4, scale: 0.3),
            "ema_model.transformer.proj_out.bias": deterministicTensor(shape: [spec.melBins], seed: 5, scale: 0.1),
        ]
        var vocosTensors: [String: SpeechTensor] = [
            "head.istft.window": deterministicTensor(shape: [8], seed: 6, scale: 1.0),
            "head.out.weight": deterministicTensor(shape: [spec.hopSamples, spec.melBins], seed: 7, scale: 0.5),
            "head.out.bias": deterministicTensor(shape: [spec.hopSamples], seed: 8, scale: 0.05),
        ]
        try SpeechSafetensorsStore.writeFile(ditTensors, to: f5Dir.appending(component: "model_v1.safetensors"))
        try SpeechSafetensorsStore.writeFile(vocosTensors, to: vocosDir.appending(component: "model.safetensors"))
        ditTensors.removeAll()
        vocosTensors.removeAll()
    }

    static func makeCosyVoice3Checkpoint(spec: FlowMatchingTTSSpec, dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let rawHiftW = deterministicTensor(shape: [spec.hopSamples, spec.melBins], seed: 17, scale: 0.55)
        let normG = rowL2Norms(rawHiftW)
        let tensors: [String: SpeechTensor] = [
            "step": SpeechTensor(shape: [1], intValues: [10]),
            "llm.text_embedding.weight": deterministicTensor(shape: [spec.vocabSize, spec.hiddenDim], seed: 11, scale: 0.4),
            "flow.decoder.estimator.time_cond.weight": deterministicTensor(shape: [spec.hiddenDim, 2], seed: 12, scale: 0.4),
            "flow.decoder.estimator.mel_in.weight": deterministicTensor(shape: [spec.hiddenDim, spec.melBins * 2 + spec.hiddenDim], seed: 13, scale: 0.2),
            "flow.decoder.estimator.vel_out.weight": deterministicTensor(shape: [spec.melBins, spec.hiddenDim], seed: 14, scale: 0.3),
            "flow.decoder.estimator.vel_out.bias": deterministicTensor(shape: [spec.melBins], seed: 15, scale: 0.1),
            "vocoder.stft_proj.weight_g": normG,
            "vocoder.stft_proj.weight_v": rawHiftW,
            "vocoder.stft_proj.bias": deterministicTensor(shape: [spec.hopSamples], seed: 18, scale: 0.05),
        ]
        try SpeechSafetensorsStore.writeFile(tensors, to: dir.appending(component: "cosyvoice3.safetensors"))
    }

    static func makeMimiCheckpoint(spec: MimiRVQSpec, dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var raw: [String: SpeechTensor] = [
            "mimi.step": SpeechTensor(shape: [1], intValues: [1]),
        ]
        let encInit = deterministicTensor(shape: [spec.latentDim, spec.frameSamples], seed: 21, scale: 0.15)
        raw["mimi.encoder.init_conv.weight_g"] = rowL2Norms(encInit)
        raw["mimi.encoder.init_conv.weight_v"] = encInit
        raw["mimi.encoder.init_conv.bias"] = deterministicTensor(shape: [spec.latentDim], seed: 22, scale: 0.02)
        raw["mimi.encoder.final_conv.weight"] = deterministicTensor(shape: [spec.latentDim, spec.latentDim], seed: 23, scale: 0.2)
        raw["mimi.encoder.final_conv.bias"] = deterministicTensor(shape: [spec.latentDim], seed: 24, scale: 0.02)
        raw["mimi.decoder.init_conv.weight"] = deterministicTensor(shape: [spec.latentDim, spec.latentDim], seed: 25, scale: 0.2)
        raw["mimi.decoder.init_conv.bias"] = deterministicTensor(shape: [spec.latentDim], seed: 26, scale: 0.02)
        raw["mimi.decoder.final_conv.weight"] = deterministicTensor(shape: [spec.frameSamples, spec.latentDim], seed: 27, scale: 0.25)
        raw["mimi.decoder.final_conv.bias"] = deterministicTensor(shape: [spec.frameSamples], seed: 28, scale: 0.01)

        raw["mimi.quantizer.rvq_first.input_proj.weight"] = deterministicTensor(shape: [spec.codebookDim, spec.latentDim], seed: 29, scale: 0.25)
        raw["mimi.quantizer.rvq_first.output_proj.weight"] = deterministicTensor(shape: [spec.latentDim, spec.codebookDim], seed: 30, scale: 0.25)
        raw["mimi.quantizer.rvq_rest.input_proj.weight"] = deterministicTensor(shape: [spec.codebookDim, spec.latentDim], seed: 31, scale: 0.25)
        raw["mimi.quantizer.rvq_rest.output_proj.weight"] = deterministicTensor(shape: [spec.latentDim, spec.codebookDim], seed: 32, scale: 0.25)

        addMimiCodebooks(spec: spec, into: &raw)
        addMimiTransformers(spec: spec, into: &raw)
        try SpeechSafetensorsStore.writeFile(raw, to: dir.appending(component: "tokenizer-e351c8d8-checkpoint125.safetensors"))
    }

    static func makeMoshiCheckpoint(spec: MoshiStrictSpec, dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var raw: [String: SpeechTensor] = [
            "mimi.ignored.weight": SpeechTensor(shape: [2], values: [1, 2]),
            "lm.text_emb.weight": deterministicTensor(shape: [spec.textVocabSize, spec.hiddenSize], seed: 41, scale: 0.2),
            "lm.out_norm.alpha": SpeechTensor(shape: [1, 1, spec.hiddenSize], values: Array(repeating: 1.0, count: spec.hiddenSize)),
            "lm.text_linear.weight": deterministicTensor(shape: [spec.textVocabSize, spec.hiddenSize], seed: 42, scale: 0.2),
            "lm.depformer_text_emb.weight": deterministicTensor(shape: [spec.textVocabSize, spec.depformerDim], seed: 43, scale: 0.2),
        ]
        for q in 0 ..< spec.totalCodebooks {
            raw["lm.emb.\(q).weight"] = deterministicTensor(shape: [spec.audioVocabSize, spec.hiddenSize], seed: 50 + q, scale: 0.2)
        }
        for l in 0 ..< spec.temporalLayers {
            let p = "lm.transformer.layers.\(l)."
            raw[p + "norm1.alpha"] = SpeechTensor(shape: [1, spec.hiddenSize], values: Array(repeating: 1.0, count: spec.hiddenSize))
            raw[p + "norm2.alpha"] = SpeechTensor(shape: [1, spec.hiddenSize], values: Array(repeating: 1.0, count: spec.hiddenSize))
            raw[p + "self_attn.in_proj_weight"] = deterministicTensor(shape: [spec.hiddenSize * 3, spec.hiddenSize], seed: 70 + l, scale: 0.2)
            raw[p + "self_attn.out_proj.weight"] = deterministicTensor(shape: [spec.hiddenSize, spec.hiddenSize], seed: 75 + l, scale: 0.2)
            raw[p + "gating.linear_in.weight"] = deterministicTensor(shape: [spec.hiddenSize * 4, spec.hiddenSize], seed: 80 + l, scale: 0.2)
            raw[p + "gating.linear_out.weight"] = deterministicTensor(shape: [spec.hiddenSize, spec.hiddenSize * 2], seed: 85 + l, scale: 0.2)
        }
        for s in 0 ..< spec.numAgentCodebooks {
            raw["lm.depformer_in.\(s).weight"] = deterministicTensor(shape: [spec.depformerDim, spec.hiddenSize], seed: 90 + s, scale: 0.2)
            raw["lm.linears.\(s).weight"] = deterministicTensor(shape: [spec.audioVocabSize - 1, spec.depformerDim], seed: 100 + s, scale: 0.2)
            if s + 1 < spec.numAgentCodebooks {
                raw["lm.depformer_emb.\(s).weight"] = deterministicTensor(shape: [spec.audioVocabSize, spec.depformerDim], seed: 110 + s, scale: 0.2)
            }
        }
        for l in 0 ..< spec.depformerLayers {
            raw["lm.depformer.layers.\(l).norm1.alpha"] = SpeechTensor(shape: [1, spec.depformerDim], values: Array(repeating: 1.0, count: spec.depformerDim))
            raw["lm.depformer.layers.\(l).self_attn.out_proj.weight"] = deterministicTensor(shape: [spec.depformerDim, spec.depformerDim], seed: 120 + l, scale: 0.2)
        }
        try SpeechSafetensorsStore.writeFile(raw, to: dir.appending(component: "moshi.safetensors"))
    }

    static func makeOmniCheckpoint(spec: OmniThinkerTalkerSpec, dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let projPrefix = spec.variant == .qwen25Omni ? "talker.thinker_to_talker." : "talker.thinker_proj."
        let headPrefix = spec.variant == .qwen25Omni ? "talker.codec_head." : "talker.mtp_heads."
        let wavPrefix = spec.variant == .qwen25Omni ? "token2wav." : "code2wav."
        var raw: [String: SpeechTensor] = [
            "thinker.model.embed_tokens.weight": deterministicTensor(shape: [4, 4], seed: 130, scale: 0.1),
            projPrefix + "weight": deterministicTensor(shape: [spec.talkerHiddenSize, spec.thinkerHiddenSize], seed: 131, scale: 0.35),
            projPrefix + "bias": deterministicTensor(shape: [spec.talkerHiddenSize], seed: 132, scale: 0.05),
            "talker.model.embed_tokens.weight": deterministicTensor(shape: [spec.textVocabSize, spec.talkerHiddenSize], seed: 133, scale: 0.3),
            "talker.state_proj.weight": deterministicTensor(shape: [spec.talkerHiddenSize, spec.talkerHiddenSize], seed: 134, scale: 0.2),
            wavPrefix + "wave_head.weight": deterministicTensor(shape: [spec.samplesPerPacket, spec.talkerHiddenSize], seed: 135, scale: 0.55),
            wavPrefix + "wave_head.bias": deterministicTensor(shape: [spec.samplesPerPacket], seed: 136, scale: 0.03),
        ]
        for q in 0 ..< spec.numCodebooks {
            raw[headPrefix + "\(q).weight"] = deterministicTensor(shape: [spec.codebookSize, spec.talkerHiddenSize], seed: 140 + q, scale: 0.3)
            raw[wavPrefix + "codebook_embeds.\(q).weight"] = deterministicTensor(shape: [spec.codebookSize, spec.talkerHiddenSize], seed: 150 + q, scale: 0.4)
        }
        try SpeechSafetensorsStore.writeFile(raw, to: dir.appending(component: "omni_talker.safetensors"))
    }
}

private extension Speech1296Fixtures {
    static func rowL2Norms(_ tensor: SpeechTensor) -> SpeechTensor {
        let rows = tensor.shape[0]
        let cols = tensor.values.count / max(1, rows)
        var norms: [Float] = []
        norms.reserveCapacity(rows)
        for r in 0 ..< rows {
            var sumSq = 0.0
            for c in 0 ..< cols {
                let v = Double(tensor.values[r * cols + c])
                sumSq += v * v
            }
            norms.append(Float(sumSq.squareRoot()))
        }
        return SpeechTensor(shape: [rows, 1], values: norms, dtype: .f32)
    }

    static func addMimiCodebooks(spec: MimiRVQSpec, into raw: inout [String: SpeechTensor]) {
        for s in 0 ..< spec.semanticCodebooks {
            let cb = zeroOriginCodebook(size: spec.codebookSize, dim: spec.codebookDim, seed: 300 + s, scale: 0.06)
            let usage = SpeechTensor(shape: [spec.codebookSize], values: Array(repeating: 4.0, count: spec.codebookSize))
            let sum = SpeechTensor(shape: cb.shape, values: cb.values.map { $0 * 4.0 })
            raw["mimi.quantizer.rvq_first.vq.layers.\(s)._codebook.embed_sum"] = sum
            raw["mimi.quantizer.rvq_first.vq.layers.\(s)._codebook.cluster_usage"] = usage
        }
        for a in 0 ..< spec.acousticCodebooks {
            let scale = Float(0.06 / pow(1.6, Double(a)))
            let cb = zeroOriginCodebook(size: spec.codebookSize, dim: spec.codebookDim, seed: 400 + a, scale: scale)
            let usage = SpeechTensor(shape: [spec.codebookSize], values: Array(repeating: 2.0, count: spec.codebookSize))
            let sum = SpeechTensor(shape: cb.shape, values: cb.values.map { $0 * 2.0 })
            raw["mimi.quantizer.rvq_rest.vq.layers.\(a)._codebook.embed_sum"] = sum
            raw["mimi.quantizer.rvq_rest.vq.layers.\(a)._codebook.cluster_usage"] = usage
        }
    }

    static func zeroOriginCodebook(size: Int, dim: Int, seed: Int, scale: Float) -> SpeechTensor {
        var values = deterministicTensor(shape: [size, dim], seed: seed, scale: scale).values
        for d in 0 ..< dim {
            values[d] = 0
        }
        return SpeechTensor(shape: [size, dim], values: values, dtype: .f32)
    }

    static func addMimiTransformers(spec: MimiRVQSpec, into raw: inout [String: SpeechTensor]) {
        for layer in 0 ..< spec.transformerLayers {
            for prefix in ["mimi.encoder_transformer.transformer.layers.\(layer).", "mimi.decoder_transformer.transformer.layers.\(layer)."] {
                raw[prefix + "norm1.weight"] = SpeechTensor(shape: [spec.latentDim], values: Array(repeating: 1.0, count: spec.latentDim))
                raw[prefix + "self_attn.in_proj_weight"] = deterministicTensor(shape: [spec.latentDim * 3, spec.latentDim], seed: 500 + layer, scale: 0.15)
                raw[prefix + "self_attn.out_proj.weight"] = deterministicTensor(shape: [spec.latentDim, spec.latentDim], seed: 510 + layer, scale: 0.15)
                raw[prefix + "linear1.weight"] = deterministicTensor(shape: [spec.latentDim * 2, spec.latentDim], seed: 520 + layer, scale: 0.15)
                raw[prefix + "linear2.weight"] = deterministicTensor(shape: [spec.latentDim, spec.latentDim * 2], seed: 530 + layer, scale: 0.15)
            }
        }
    }
}

private actor StubDuplexToolExecutor: DuplexToolCallExecutor {
    private var gate: CheckedContinuation<Void, Never>?
    private var enteredWaiter: CheckedContinuation<Void, Never>?
    private var entered = false
    private var released = false
    private let outputText: String
    private let blockUntilReleased: Bool

    init(outputText: String, blockUntilReleased: Bool = false) {
        self.outputText = outputText
        self.blockUntilReleased = blockUntilReleased
    }

    func execute(_ call: DuplexToolInvocation) async throws(BasaltError) -> DuplexToolResult {
        entered = true
        enteredWaiter?.resume()
        enteredWaiter = nil
        if blockUntilReleased && !released {
            await withCheckedContinuation { cont in
                gate = cont
            }
        }
        return DuplexToolResult(
            callID: call.callID,
            outputText: outputText,
            succeeded: true,
            sessionEpoch: call.sessionEpoch
        )
    }

    func waitUntilEntered() async {
        guard !entered else { return }
        await withCheckedContinuation { cont in
            enteredWaiter = cont
        }
    }

    func release() {
        released = true
        gate?.resume()
        gate = nil
    }
}

@Suite("Speech & Omni #1296 pure-CPU strict loading, ODE flow matching, Mimi RVQ, Moshi/PersonaPlex duplex, and Qwen-Omni bridge")
struct SpeechOmni1296PureCPUTests {
    @Test("SpeechSafetensorsStore round-trips F32/F16/BF16/I32, resolves HF symlinks & shards, and rejects corrupt or missing weights")
    func safetensorsStrictRoundTripAndRefusals() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "speech1296-st-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let tensors: [String: SpeechTensor] = [
            "w_f32": SpeechTensor(shape: [2, 2], values: [0.5, -1.25, 2.0, 0.0], dtype: .f32),
            "w_f16": SpeechTensor(shape: [2], values: [0.5, -0.25], dtype: .f16),
            "w_bf16": SpeechTensor(shape: [2], values: [1.5, -2.0], dtype: .bf16),
            "ids": SpeechTensor(shape: [3], intValues: [1, 7, 42]),
        ]
        let blob = root.appending(component: "sha256_blob")
        let link = root.appending(component: "model.safetensors")
        try SpeechSafetensorsStore.writeFile(tensors, to: blob)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: blob)

        let loaded = try SpeechSafetensorsStore.readFile(at: link, family: "test")
        #expect(loaded["w_f32"]?.values == [0.5, -1.25, 2.0, 0.0])
        #expect(loaded["w_f16"]?.values == [0.5, -0.25])
        #expect(loaded["w_bf16"]?.values == [1.5, -2.0])
        #expect(loaded["ids"]?.intValues == [1, 7, 42])

        let badIndexDir = root.appending(component: "traversal")
        try FileManager.default.createDirectory(at: badIndexDir, withIntermediateDirectories: true)
        let badIndex = #"{"weight_map":{"a":"../escape.safetensors"}}"#
        try Data(badIndex.utf8).write(to: badIndexDir.appending(component: "model.safetensors.index.json"))
        #expect(throws: BasaltError.self) {
            _ = try SpeechSafetensorsStore.readDirectory(
                at: badIndexDir,
                preferredFiles: ["model.safetensors"],
                allowMultiShardFallback: false,
                family: "test"
            )
        }

        let emptyDir = root.appending(component: "empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        #expect(throws: BasaltError.self) {
            _ = try SpeechSafetensorsStore.readDirectory(
                at: emptyDir,
                preferredFiles: ["model.safetensors"],
                allowMultiShardFallback: true,
                family: "test"
            )
        }
    }

    @Test("FlowMatchingSampler Euler, Midpoint, and RK4 match analytic ODE solutions with CFG and sway/cosine schedules")
    func flowMatchingODENumericalParityAndWAVValidation() throws {
        let swayTimes = FlowMatchingSampler.timeGrid(steps: 8, schedule: .sway, swayCoef: -1.0)
        let cosTimes = FlowMatchingSampler.timeGrid(steps: 8, schedule: .cosine)
        let swayFirst = try #require(swayTimes.first)
        let swayLast = try #require(swayTimes.last)
        let cosFirst = try #require(cosTimes.first)
        let cosLast = try #require(cosTimes.last)
        #expect(abs(swayFirst - 0.0) < 1e-6 && abs(swayLast - 1.0) < 1e-6)
        #expect(abs(cosFirst - 0.0) < 1e-6 && abs(cosLast - 1.0) < 1e-6)
        #expect(zip(swayTimes, swayTimes.dropFirst()).allSatisfy { $0 <= $1 + 1e-6 })

        let a: Float = 0.8
        let initial: [Float] = [1.0, -0.5, 0.25]
        let exact = initial.map { $0 * exp(a) }
        let eulerCfg = FlowMatchingSamplingConfig(steps: 16, solver: .euler, schedule: .uniform, cfgStrength: 0)
        let midCfg = FlowMatchingSamplingConfig(steps: 16, solver: .midpoint, schedule: .uniform, cfgStrength: 0)
        let rk4Cfg = FlowMatchingSamplingConfig(steps: 16, solver: .rk4, schedule: .uniform, cfgStrength: 0)

        let eulerOut = FlowMatchingSampler.integrate(initial: initial, config: eulerCfg) { x, _, _ in x.map { a * $0 } }
        let midOut = FlowMatchingSampler.integrate(initial: initial, config: midCfg) { x, _, _ in x.map { a * $0 } }
        let rk4Out = FlowMatchingSampler.integrate(initial: initial, config: rk4Cfg) { x, _, _ in x.map { a * $0 } }

        let eulerErr = zip(eulerOut, exact).map { abs($0 - $1) }.max() ?? 1
        let midErr = zip(midOut, exact).map { abs($0 - $1) }.max() ?? 1
        let rk4Err = zip(rk4Out, exact).map { abs($0 - $1) }.max() ?? 1
        #expect(midErr < eulerErr * 0.1)
        #expect(rk4Err < 1e-5)

        let cfgConf = FlowMatchingSamplingConfig(steps: 4, solver: .euler, schedule: .uniform, cfgStrength: 2.0)
        let cfgOut = FlowMatchingSampler.integrate(initial: [0.0], config: cfgConf) { _, _, isCond in
            isCond ? [3.0] : [1.0]
        }
        #expect(abs(cfgOut[0] - 7.0) < 1e-5)

        let silent = Array(repeating: Float(0), count: 256)
        #expect(throws: BasaltError.self) {
            _ = try SpeechWAVValidator.validate(samples: silent, sampleRate: 24_000)
        }
        let nonFinite: [Float] = Array(repeating: 0.2, count: 63) + [Float.nan]
        #expect(throws: BasaltError.self) {
            _ = try SpeechWAVValidator.validate(samples: nonFinite, sampleRate: 24_000)
        }
        let sine = (0 ..< 256).map { Float(0.35 * sin(2.0 * .pi * 440.0 * Double($0) / 24_000.0)) }
        let wavReport = try SpeechWAVValidator.validate(samples: sine, sampleRate: 24_000)
        #expect(wavReport.rms > 0.2 && wavReport.peak <= 0.36 && wavReport.wavByteCount == 44 + 256 * 2)
    }

    @Test("F5-TTS and CosyVoice 3 load strict safetensors without random fallback and synthesize non-silent finite WAVs")
    func f5AndCosyVoice3StrictLoadAndSynthesis() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "speech1296-tts-\(UUID().uuidString)")
        let f5Dir = root.appending(component: "f5")
        let vocosDir = root.appending(component: "vocos")
        let cosyDir = root.appending(component: "cosy3")
        let emptyDir = root.appending(component: "empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let f5Spec = FlowMatchingTTSSpec(family: .f5TTS, vocabSize: 64, hiddenDim: 16, melBins: 8, hopSamples: 32)
        try Speech1296Fixtures.makeF5AndVocosCheckpoint(spec: f5Spec, f5Dir: f5Dir, vocosDir: vocosDir)
        let f5Model = try FlowMatchingTTSModel(f5Directory: f5Dir, vocosDirectory: vocosDir, spec: f5Spec)
        #expect(f5Model.loadReport.loadedParameterCount == f5Spec.expectedShapes.count)

        let f5Sampling = FlowMatchingSamplingConfig(steps: 6, solver: .midpoint, schedule: .sway, cfgStrength: 1.5, seed: 99)
        let (f5Samples, f5Report) = try f5Model.synthesize(
            textTokens: [1, 5, 12, 20],
            referenceMel: [0.2, -0.1, 0.3, -0.2, 0.1, 0.4, -0.3, 0.2],
            frameCount: 4,
            sampling: f5Sampling
        )
        #expect(f5Samples.count == 128 && f5Report.rms >= 1e-4 && f5Report.peak <= 1.0)
        #expect(throws: BasaltError.self) {
            _ = try FlowMatchingTTSModel(f5Directory: emptyDir, vocosDirectory: vocosDir, spec: f5Spec)
        }

        let cosySpec = FlowMatchingTTSSpec(family: .cosyVoice3, vocabSize: 64, hiddenDim: 16, melBins: 8, hopSamples: 32)
        try Speech1296Fixtures.makeCosyVoice3Checkpoint(spec: cosySpec, dir: cosyDir)
        let cosyModel = try FlowMatchingTTSModel(cosyVoice3Directory: cosyDir, spec: cosySpec)
        #expect(cosyModel.loadReport.fusedWeightNormCount == 1)
        let cosySampling = FlowMatchingSamplingConfig(steps: 4, solver: .euler, schedule: .cosine, cfgStrength: 0.7, seed: 7)
        let (cosySamples, cosyReport) = try cosyModel.synthesize(
            textTokens: [2, 8, 19],
            referenceMel: [0.1, 0.2, -0.2, 0.3, -0.1, 0.2, 0.1, -0.2],
            frameCount: 4,
            sampling: cosySampling
        )
        #expect(cosySamples.count == 128 && cosyReport.rms >= 1e-4 && cosyReport.peak <= 1.0)
        #expect(throws: BasaltError.self) {
            _ = try FlowMatchingTTSModel(cosyVoice3Directory: emptyDir, spec: cosySpec)
        }
    }

    @Test("MimiStrictCodec loads Kyutai split RVQ weights strictly, enforces residual energy reduction, and refuses corrupt checkpoints")
    func mimiStrictLoadShapeAndResidualEnergyReduction() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "speech1296-mimi-\(UUID().uuidString)")
        let mimiDir = root.appending(component: "mimi")
        let emptyDir = root.appending(component: "empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let spec = MimiRVQSpec(sampleRate: 24_000, frameSamples: 120, latentDim: 16, codebookDim: 8, codebookSize: 32, acousticCodebooks: 3)
        try Speech1296Fixtures.makeMimiCheckpoint(spec: spec, dir: mimiDir)
        let codec = try MimiStrictCodec(directory: mimiDir, spec: spec)
        #expect(codec.loadReport.fusedWeightNormCount == 1)
        #expect(codec.loadReport.emaCodebookCount == spec.totalCodebooks)

        let pcm = (0 ..< 360).map { Float(0.45 * sin(2.0 * .pi * 320.0 * Double($0) / 24_000.0)) }
        let encoded = try codec.encode(pcm)
        #expect(encoded.semanticCodes.count == 3 && encoded.semanticCodes.allSatisfy { $0.count == 1 })
        #expect(encoded.acousticCodes.count == 3 && encoded.acousticCodes.allSatisfy { $0.count == 3 })
        #expect(encoded.allCodes.allSatisfy { $0.count == 4 })
        #expect(encoded.semanticResidualEnergies.count == 2)
        #expect(encoded.acousticResidualEnergies.count == 4)
        for i in 0 ..< (encoded.acousticResidualEnergies.count - 1) {
            #expect(encoded.acousticResidualEnergies[i + 1] <= encoded.acousticResidualEnergies[i] + 1e-9)
        }
        let firstEnergy = try #require(encoded.acousticResidualEnergies.first)
        let lastEnergy = try #require(encoded.acousticResidualEnergies.last)
        #expect(lastEnergy < firstEnergy)

        let decoded = try codec.decode(encoded.allCodes, expectedSamples: pcm.count)
        #expect(decoded.count == pcm.count && decoded.allSatisfy(\.isFinite))
        #expect(throws: BasaltError.self) {
            _ = try MimiStrictCodec(directory: emptyDir, spec: spec)
        }
    }
}

extension SpeechOmni1296PureCPUTests {
    @Test("Moshi strict weight loader maps Kyutai packed QKV/SwiGLU tensors and refuses missing checkpoints")
    func moshiStrictWeightLoadAndRefusal() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "speech1296-moshi-\(UUID().uuidString)")
        let moshiDir = root.appending(component: "moshi")
        let emptyDir = root.appending(component: "empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let spec = MoshiStrictSpec(hiddenSize: 16, depformerDim: 8, temporalLayers: 1, depformerLayers: 1, numAgentCodebooks: 4, numUserCodebooks: 4)
        try Speech1296Fixtures.makeMoshiCheckpoint(spec: spec, dir: moshiDir)
        let (weights, report) = try MoshiStrictWeightLoader.loadStrict(from: moshiDir, spec: spec)
        #expect(report.loadedParameterCount == spec.expectedShapes.count)
        #expect(weights["transformer.0.self_attn.q_proj.weight"] != nil)
        #expect(weights["transformer.0.mlp.gate_proj.weight"] != nil)
        #expect(throws: BasaltError.self) {
            _ = try MoshiStrictWeightLoader.loadStrict(from: emptyDir, spec: spec)
        }
    }

    @Test("PersonaPlex pinned prompt and VoiceChat full-duplex reducer handle backchannel, barge-in, and stale tool-call drops")
    func personaPlexAndVoiceChatFullDuplexReducer() throws {
        let spec = MoshiStrictSpec(hiddenSize: 16, depformerDim: 8, temporalLayers: 1, depformerLayers: 1, numAgentCodebooks: 4, numUserCodebooks: 4)
        let persona = PersonaVoicePrompt(
            personaID: "assistant-calm",
            rolePrompt: "Concise helpful voice assistant.",
            roleTokens: [1, 2, 3, 4],
            voicePromptCodes: [[5, 6, 7, 8], [9, 10, 11, 12]]
        )
        var state = MoshiPersonaDuplexState(
            numAgentCodebooks: 4,
            numUserCodebooks: 4,
            delays: spec.delays,
            persona: persona,
            backchannelThresholdFrames: 1,
            bargeInThresholdFrames: 3
        )
        #expect(state.pinnedPrefixFrames == 6)

        _ = MoshiPersonaDuplexReducer.reduce(&state, event: .audioFrame(userCodes: [1, 2, 3, 4], vadProbability: 0.1, semanticEOT: 0.9, frameDurationSeconds: 0.08))
        let speakEff = MoshiPersonaDuplexReducer.reduce(&state, event: .modelTokens(textToken: 12, rawAgentCodes: [10, 11, 12, 13]))
        guard case .emitAgentFrame(_, _, let suppressed) = speakEff else {
            Issue.record("expected emitAgentFrame")
            return
        }
        #expect(!suppressed && state.phase == .speaking)

        let bcEff = MoshiPersonaDuplexReducer.reduce(&state, event: .audioFrame(userCodes: [2, 3, 4, 5], vadProbability: 0.85, semanticEOT: 0.1, frameDurationSeconds: 0.08))
        guard case .acknowledgeBackchannel = bcEff else {
            Issue.record("expected backchannel on 1 speech frame")
            return
        }
        _ = MoshiPersonaDuplexReducer.reduce(&state, event: .audioFrame(userCodes: [0, 0, 0, 0], vadProbability: 0.05, semanticEOT: 0.9, frameDurationSeconds: 0.08))
        #expect(state.phase == .speaking && state.backchannelCount == 1)

        let toolEff = MoshiPersonaDuplexReducer.reduce(&state, event: .requestToolCall(callID: "tc-1", toolName: "weather", argumentsJSON: "{}"))
        guard case .dispatchToolCall(let call) = toolEff else {
            Issue.record("expected dispatchToolCall")
            return
        }
        for _ in 0 ..< 2 {
            _ = MoshiPersonaDuplexReducer.reduce(&state, event: .audioFrame(userCodes: [3, 4, 5, 6], vadProbability: 0.9, semanticEOT: 0.1, frameDurationSeconds: 0.08))
        }
        let bargeEff = MoshiPersonaDuplexReducer.reduce(&state, event: .audioFrame(userCodes: [3, 4, 5, 6], vadProbability: 0.9, semanticEOT: 0.1, frameDurationSeconds: 0.08))
        guard case .acknowledgeBargeIn(_, let cancelledID) = bargeEff else {
            Issue.record("expected barge-in cancelling pending tool call")
            return
        }
        #expect(cancelledID == "tc-1" && state.interruptionCount == 1)
        let staleEff = MoshiPersonaDuplexReducer.reduce(
            &state,
            event: .completeToolCall(DuplexToolResult(callID: call.callID, outputText: "22C", succeeded: true, sessionEpoch: call.sessionEpoch))
        )
        #expect(staleEff == .none && state.droppedStaleToolCalls == 1 && state.persona == persona)
    }

    @Test("MoshiPersonaDuplexCoordinator executes tools asynchronously with deterministic continuation and shielded close under TSan")
    func coordinatorConcurrentToolExecutionTSan() async throws {
        let executor = StubDuplexToolExecutor(outputText: "Sunny 24C", blockUntilReleased: true)
        let coordinator = MoshiPersonaDuplexCoordinator(
            state: MoshiPersonaDuplexState(numAgentCodebooks: 4, numUserCodebooks: 4, backchannelThresholdFrames: 1, bargeInThresholdFrames: 2),
            toolExecutor: executor
        )
        let toolTask = Task {
            try await coordinator.invokeTool(callID: "tc-live", toolName: "weather", argumentsJSON: "{}")
        }
        await executor.waitUntilEntered()
        await executor.release()
        let toolResultEffect = try await toolTask.value
        guard case .resumeAfterToolCall(let resumedID, let text) = toolResultEffect else {
            Issue.record("expected resumeAfterToolCall")
            return
        }
        #expect(resumedID == "tc-live" && text == "Sunny 24C")
        await coordinator.close()
        await #expect(throws: BasaltError.self) {
            _ = try await coordinator.process(.resetTurn)
        }
    }

    @Test("Qwen2.5-Omni and Qwen3-Omni Thinker-Talker streaming bridge loads strict safetensors and emits non-silent PCM packets")
    func omniThinkerTalkerStreamingBridgeParity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "speech1296-omni-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        for variant in OmniModelVariant.allCases {
            let dir = root.appending(component: variant.rawValue)
            let spec = OmniThinkerTalkerSpec(variant: variant, thinkerHiddenSize: 12, talkerHiddenSize: 8, textVocabSize: 64, numCodebooks: 4, codebookSize: 16)
            try Speech1296Fixtures.makeOmniCheckpoint(spec: spec, dir: dir)
            let bridge = try OmniThinkerTalkerBridge(directory: dir, spec: spec)
            #expect(bridge.loadReport.loadedParameterCount == spec.expectedShapes.count)

            let session = OmniThinkerTalkerSession(bridge: bridge)
            let thinkerInput = AsyncThrowingStream<OmniThinkerStep, any Error> { cont in
                for idx in 0 ..< 3 {
                    let hidden = (0 ..< spec.thinkerHiddenSize).map { Float(sin(Double((idx + 1) * ($0 + 1)) * 0.4)) }
                    cont.yield(OmniThinkerStep(
                        stepIndex: idx,
                        textToken: Int32(idx + 3),
                        textPiece: "tok\(idx)",
                        hiddenState: hidden,
                        modalities: [.text, .audio, .vision],
                        isFinal: idx == 2
                    ))
                }
                cont.finish()
            }
            var packets: [OmniStreamPacket] = []
            for try await packet in await session.stream(thinkerInput) {
                packets.append(packet)
            }
            #expect(packets.count == 3)
            #expect(packets.allSatisfy { $0.codecTokens.count == spec.numCodebooks && $0.pcmSamples.count == spec.samplesPerPacket })
            let wavReport = try SpeechWAVValidator.validate(samples: packets.flatMap(\.pcmSamples), sampleRate: spec.sampleRate)
            #expect(wavReport.rms >= 1e-4 && wavReport.peak <= 1.0)
            await session.interrupt()
            let afterInterrupt = await session.snapshot
            #expect(afterInterrupt.sessionEpoch == 2 && afterInterrupt.packetIndex == 0)
            await session.close()
        }
        let emptyDir = root.appending(component: "empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        #expect(throws: BasaltError.self) {
            _ = try OmniThinkerTalkerBridge(directory: emptyDir, spec: OmniThinkerTalkerSpec())
        }
    }
}

@Suite("Speech & Omni #1296 MLX safetensors interop and strict refusal parity", .serialized)
struct SpeechOmni1296MLXInteropTests {
    @Test("MLX.save safetensors round-trips identically through BasaltSpeech.SpeechSafetensorsStore and BasaltInference strict loaders refuse empty checkpoints")
    func mlxSafetensorsInteropAndStrictRefusal() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "speech1296-mlx-\(UUID().uuidString)")
        let emptyDir = root.appending(component: "empty")
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let mlxF32 = MLXArray([Float(0.25), -0.5, 1.0, -1.75]).reshaped(2, 2)
        let mlxI32 = MLXArray([Int32(3), 11, 29])
        eval(mlxF32, mlxI32)
        let url = root.appending(component: "interop.safetensors")
        try MLX.save(arrays: ["matrix": mlxF32, "tokens": mlxI32], url: url)

        let readBack = try SpeechSafetensorsStore.readFile(at: url, family: "interop")
        #expect(readBack["matrix"]?.shape == [2, 2])
        #expect(readBack["matrix"]?.values == [0.25, -0.5, 1.0, -1.75])
        #expect(readBack["tokens"]?.intValues == [3, 11, 29])

        #expect(throws: BasaltError.self) {
            _ = try F5TTSSynthesizer(directory: emptyDir)
        }
        #expect(throws: BasaltError.self) {
            _ = try CosyVoice3Synthesizer(directory: emptyDir)
        }
        #expect(throws: BasaltError.self) {
            _ = try MimiStreamingCodec(directory: emptyDir)
        }
    }
}

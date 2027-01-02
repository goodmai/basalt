import AVFoundation
import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltSpeech

private actor W58StartGate {
    private var waiting = false
    private var released = false
    private var waitCont: CheckedContinuation<Void, Never>?
    private var observerCont: CheckedContinuation<Void, Never>?

    func wait() async {
        if released { return }
        waiting = true
        observerCont?.resume()
        observerCont = nil
        await withCheckedContinuation { cont in
            if released { cont.resume() } else { waitCont = cont }
        }
    }

    func waitUntilWaiting() async {
        if waiting { return }
        await withCheckedContinuation { cont in
            if waiting { cont.resume() } else { observerCont = cont }
        }
    }

    func release() {
        released = true
        waitCont?.resume()
        waitCont = nil
    }
}

private actor W58GatedSynthesizer: SpeechSynthesizer {
    private var entered = false
    private var enteredWaiter: CheckedContinuation<Void, Never>?
    private var releaseWaiter: CheckedContinuation<Void, Never>?
    private let chunkSampleRate: Int

    init(chunkSampleRate: Int = SpeechRequest.defaultSampleRate) {
        self.chunkSampleRate = chunkSampleRate
    }

    var voices: [VoiceSpec] { [] }

    func waitUntilEntered() async {
        if entered { return }
        await withCheckedContinuation { cont in
            if entered { cont.resume() } else { enteredWaiter = cont }
        }
    }

    func release() {
        releaseWaiter?.resume()
        releaseWaiter = nil
    }

    func synthesize(_ request: SpeechRequest) async throws(BasaltError) -> AsyncThrowingStream<AudioChunk, any Error> {
        entered = true
        enteredWaiter?.resume()
        enteredWaiter = nil
        await withCheckedContinuation { cont in
            releaseWaiter = cont
        }
        let rate = chunkSampleRate
        return AsyncThrowingStream { cont in
            cont.yield(AudioChunk(samples: [0.1, -0.1, 0.05, -0.05], sampleRate: rate, isFinal: true))
            cont.finish()
        }
    }
}

private actor W58GatedToolExecutor: DuplexToolCallExecutor {
    private var continuations: [CheckedContinuation<DuplexToolResult, Never>] = []
    private var calls: [DuplexToolInvocation] = []
    private var targetCount = 0
    private var waitCont: CheckedContinuation<Void, Never>?

    func execute(_ call: DuplexToolInvocation) async throws(BasaltError) -> DuplexToolResult {
        calls.append(call)
        if let cont = waitCont, calls.count >= targetCount {
            waitCont = nil
            cont.resume()
        }
        return await withCheckedContinuation { cont in
            continuations.append(cont)
        }
    }

    func waitForCalls(_ count: Int) async -> [DuplexToolInvocation] {
        if calls.count >= count { return calls }
        targetCount = count
        await withCheckedContinuation { cont in
            if calls.count >= count { cont.resume() } else { waitCont = cont }
        }
        return calls
    }

    func complete(at index: Int, result: DuplexToolResult) {
        continuations[index].resume(returning: result)
    }
}

private enum W58D2AudioFixtures {
    static func makeTinyGGUFBytes(tower: Qwen3ASRAudioTower) throws -> Data {
        let cfg = tower.config
        let metadata: [(key: String, value: GGUFValue)] = [
            ("general.architecture", .string("clip")),
            ("clip.has_audio_encoder", .bool(true)),
            ("clip.audio.num_mel_bins", .uint(UInt64(cfg.numMelBins))),
            ("clip.audio.downsample_hidden_size", .uint(UInt64(cfg.downsampleHiddenSize))),
            ("clip.audio.embedding_length", .uint(UInt64(cfg.dModel))),
            ("clip.audio.block_count", .uint(UInt64(cfg.encoderLayers))),
            ("clip.audio.attention.head_count", .uint(UInt64(cfg.encoderAttentionHeads))),
            ("clip.audio.feed_forward_length", .uint(UInt64(cfg.encoderFfnDim))),
            ("clip.audio.projection_dim", .uint(UInt64(cfg.outputDim))),
            ("clip.audio.n_window", .uint(UInt64(cfg.nWindow))),
            ("clip.audio.n_window_infer", .uint(UInt64(cfg.nWindowInfer))),
            ("clip.audio.conv_chunksize", .uint(UInt64(cfg.convChunksize))),
        ]
        var tensors: [GGUFWriterTensor] = []
        for (localKey, rawValue) in tower.parameters().flattened().sorted(by: { $0.0 < $1.0 }) {
            let exported = Qwen4AuTGGUFKeyMapper.isConv2dWeightKey(localKey) ? rawValue.transposed(0, 3, 1, 2) : rawValue
            eval(exported)
            let floats = exported.asType(.float32).asArray(Float.self)
            var payload = Data(capacity: floats.count * 4)
            for v in floats {
                var bits = v.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { payload.append(contentsOf: $0) }
            }
            let dims = exported.ndim == 1 ? [exported.size] : Array(exported.shape.reversed())
            tensors.append(GGUFWriterTensor(name: ggufName(for: localKey), type: .f32, dims: dims, payload: payload))
        }
        return try GGUFWriterCore.encode(metadata: metadata, tensors: tensors)
    }

    static func ggufName(for localKey: String) -> String {
        switch localKey {
        case "ln_post.weight": return "a.post_ln.weight"
        case "ln_post.bias": return "a.post_ln.bias"
        case "projector.linear_1.weight": return "a.mm.0.weight"
        case "projector.linear_1.bias": return "a.mm.0.bias"
        case "projector.linear_2.weight": return "a.mm.2.weight"
        case "projector.linear_2.bias": return "a.mm.2.bias"
        default: return "a." + localKey
        }
    }

    static func makeWAV(sampleRate: UInt32, sampleCount: Int) -> Data {
        let dataBytes = UInt32(sampleCount * 2)
        var out = Data()
        func put16(_ v: UInt16) {
            out.append(UInt8(truncatingIfNeeded: v))
            out.append(UInt8(truncatingIfNeeded: v >> 8))
        }
        func put32(_ v: UInt32) {
            put16(UInt16(truncatingIfNeeded: v))
            put16(UInt16(truncatingIfNeeded: v >> 16))
        }
        out.append(contentsOf: "RIFF".utf8)
        put32(36 &+ dataBytes)
        out.append(contentsOf: "WAVEfmt ".utf8)
        put32(16)
        put16(1)
        put16(1)
        put32(sampleRate)
        put32(sampleRate &* 2)
        put16(2)
        put16(16)
        out.append(contentsOf: "data".utf8)
        put32(dataBytes)
        for i in 0 ..< sampleCount {
            let v = Int16(sin(Double(i) * 0.1) * 4000.0)
            put16(UInt16(bitPattern: v))
        }
        return out
    }
}

@Suite("W58D2AudioDefectTests", .serialized)
struct W58D2AudioDefectTests {
    @Test("AuT GGUF loader blocks FIFOs, escaping symlinks, and pre-decode oversized or mismatched tensor shapes")
    func ggufProjectorContainmentAndPreDecodeCaps() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("w58d2-gguf-\(UUID().uuidString)")
        let inside = root.appendingPathComponent("inside")
        let outside = root.appendingPathComponent("outside")
        try FileManager.default.createDirectory(at: inside, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let fifoURL = inside.appendingPathComponent("pipe.gguf")
        #expect(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
        #expect(throws: BasaltError.self) { _ = try Qwen4AuTProjectorLoader.loadAudioTower(from: fifoURL) }

        let cfg = try Qwen3ASRAudioConfig {
            $0.numMelBins = 16; $0.downsampleHiddenSize = 4; $0.dModel = 16; $0.encoderLayers = 1
            $0.encoderAttentionHeads = 2; $0.encoderFfnDim = 32; $0.outputDim = 16; $0.nWindow = 2; $0.nWindowInfer = 8
        }.validated()
        let tower = withRandomState(MLXRandom.RandomState(seed: 5801)) { Qwen3ASRAudioTower(cfg) }
        eval(tower)
        let ggufBytes = try W58D2AudioFixtures.makeTinyGGUFBytes(tower: tower)

        let outsideFile = outside.appendingPathComponent("real.gguf")
        try ggufBytes.write(to: outsideFile)
        let escapingLink = inside.appendingPathComponent("escape.gguf")
        try FileManager.default.createSymbolicLink(at: escapingLink, withDestinationURL: outsideFile)
        #expect(throws: BasaltError.self) { _ = try Qwen4AuTProjectorLoader.loadAudioTower(from: escapingLink) }

        let insideBlob = inside.appendingPathComponent("blob.gguf")
        try ggufBytes.write(to: insideBlob)
        let containedLink = inside.appendingPathComponent("linked.gguf")
        try FileManager.default.createSymbolicLink(at: containedLink, withDestinationURL: insideBlob)
        let loaded = try Qwen4AuTProjectorLoader.loadAudioTower(from: containedLink)
        #expect(loaded.outputDim == 16)

        let expected = try Qwen4AuTProjectorLoader.expectedGGUFAudioShapes(config: cfg, hasPostNorm: true)
        let oversized = GGUFTensor(name: "a.post_ln.weight", type: .f32, dims: [100_000_000], offset: 0)
        let wrongConv = GGUFTensor(name: "a.conv2d1.weight", type: .f32, dims: [3, 3, 2, 4], offset: 0)
        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTProjectorLoader.validatePreDecodeGGUFTensor(localKey: "ln_post.weight", tensor: oversized, expectedShapes: expected, channels: 4, path: "<t>")
        }
        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTProjectorLoader.validatePreDecodeGGUFTensor(localKey: Qwen4AuTProjectorLoader.firstConvWeight, tensor: wrongConv, expectedShapes: expected, channels: 4, path: "<t>")
        }
    }

    @Test("Checkpoint-wide Conv2d inference transposes square c=3 OIHW weights and preserves OHWI MLX weights")
    func qwen3ASRAndAuTSquareConv2dLayoutInference() throws {
        let cfg = try Qwen3ASRAudioConfig {
            $0.numMelBins = 16; $0.downsampleHiddenSize = 3; $0.dModel = 12; $0.encoderLayers = 1
            $0.encoderAttentionHeads = 2; $0.encoderFfnDim = 24; $0.outputDim = 16; $0.nWindow = 2; $0.nWindowInfer = 8
        }.validated()
        let tower = withRandomState(MLXRandom.RandomState(seed: 5802)) { Qwen3ASRAudioTower(cfg) }
        eval(tower)
        let mel = MLXRandom.normal([1, 16, 8], key: MLXRandom.key(5803))
        let reference = tower(mel)
        eval(reference)

        var ptWeights: [String: MLXArray] = [:]
        var mlxWeights: [String: MLXArray] = [:]
        var towerPT: [String: MLXArray] = [:]
        for (localKey, value) in tower.parameters().flattened() {
            let exported = Qwen4AuTGGUFKeyMapper.isConv2dWeightKey(localKey) ? value.transposed(0, 3, 1, 2) : value
            ptWeights["a." + localKey] = exported
            mlxWeights["a." + localKey] = value
            towerPT["audio_tower." + localKey] = exported
        }

        let outPT = try Qwen4AuTProjectorLoader.loadAudioTower(weights: ptWeights, config: cfg).encodeMelFeatures(mel)
        let outMLX = try Qwen4AuTProjectorLoader.loadAudioTower(weights: mlxWeights, config: cfg).encodeMelFeatures(mel)
        eval(outPT, outMLX)
        #expect(MLX.abs(outPT - reference).max().item(Float.self) == 0)
        #expect(MLX.abs(outMLX - reference).max().item(Float.self) == 0)

        let reloaded = Qwen3ASRAudioTower(cfg)
        let sanitized = Qwen3ASRAudioTower.sanitizeAudioTowerWeights(towerPT, config: cfg)
        try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        eval(reloaded)
        let reloadedOut = reloaded(mel)
        eval(reloadedOut)
        #expect(MLX.abs(reloadedOut - reference).max().item(Float.self) == 0)
    }

    @Test("QwenAudioJevModel sanitize reloads quantized biased affine and MXFP4 checkpoints and transposes square PyTorch Conv1d")
    func qwenAudioJevQuantizedReloadAndSquareConv1d() throws {
        let mel = MLXRandom.normal([1, 16, 16], key: MLXRandom.key(5804))
        let ids = MLXArray([Int32(1), 250, 250, 250, 250, 2]).reshaped(1, 6)
        for mode in [QuantizationMode.affine, .mxfp4] {
            let source = try #require(try TinyModel.make(.qwenAudioJev) as? QwenAudioJevModel)
            MLXNN.quantize(model: source, groupSize: 32, bits: 4, mode: mode, filter: { _, module in
                guard let linear = module as? Linear else { return false }
                return linear.weight.dim(-1).isMultiple(of: 32)
            })
            eval(source)
            let expected = try source.decide(inputIds: ids, melFeatures: mel, question: .choice(options: ["speech", "music"]))
            let exported = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
            let reloaded = try QwenAudioJevModel(configurationData: Data(TinyModel.Family.qwenAudioJevConfig.utf8))
            let sanitized = reloaded.sanitize(weights: exported)
            try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
            eval(reloaded)
            let choiceHead = try #require(reloaded.jevDecisionHead.choice as? QuantizedLinear)
            #expect(choiceHead.mode == mode && choiceHead.bias != nil)
            let actual = try reloaded.decide(inputIds: ids, melFeatures: mel, question: .choice(options: ["speech", "music"]))
            #expect(actual.selectedIndex == expected.selectedIndex && abs(actual.probability - expected.probability) < 1e-5)
        }

        var squareCfg = try QwenAudioJevConfiguration.decode(from: Data(TinyModel.Family.qwenAudioJevConfig.utf8))
        squareCfg.audioConfig.convDim = 3
        squareCfg.audioConfig.convKernelSize = 3
        let squareModel = withRandomState(MLXRandom.RandomState(seed: 5805)) { QwenAudioJevModel(squareCfg) }
        eval(squareModel)
        let refAudio = try squareModel.encodeAudio(mel)
        eval(refAudio)
        let ptMap = Dictionary(uniqueKeysWithValues: squareModel.parameters().flattened().map { key, value in
            let swapped = (key.hasPrefix("audio_encoder.conv") && key.hasSuffix(".conv.weight")) ? value.transposed(0, 2, 1) : value
            return (key, swapped)
        })
        let freshSquare = QwenAudioJevModel(squareCfg)
        try freshSquare.update(parameters: ModuleParameters.unflattened(freshSquare.sanitize(weights: ptMap)), verify: [.all])
        eval(freshSquare)
        let gotAudio = try freshSquare.encodeAudio(mel)
        eval(gotAudio)
        #expect(MLX.abs(gotAudio - refAudio).max().item(Float.self) == 0)
    }
}

extension W58D2AudioDefectTests {
    @Test("QwenAudioJev and Qwen3ASR reject Int64 token truncation, NaN mel or logits, and integer overflow traps")
    func numericOverflowInt64TruncationAndNaNGuards() throws {
        let jev = try #require(try TinyModel.make(.qwenAudioJev) as? QwenAudioJevModel)
        let mel = MLXRandom.normal([1, 16, 16], key: MLXRandom.key(5806))
        let truncatedIds = MLXArray([Int64(1) << 32, Int64(250), Int64(250), Int64(2)]).reshaped(1, 4)
        #expect(throws: BasaltError.self) { _ = try jev.forwardMultimodalHidden(inputIds: truncatedIds, melFeatures: mel) }
        let nanMel = MLXArray([Float.nan] + Array(repeating: Float(0), count: 16 * 16 - 1)).reshaped(1, 16, 16)
        #expect(throws: BasaltError.self) { _ = try jev.encodeAudio(nanMel) }
        let okIds = MLXArray([Int32(1), 2, 3, 4, 5, 6]).reshaped(1, 6)
        #expect(throws: BasaltError.self) { _ = try jev.forwardMultimodalHidden(inputIds: okIds, melFeatures: mel, audioSpanStart: Int.max) }

        var ovAudio = QwenAudioJevAudioConfig(); ovAudio.encoderDim = Int.max / 2
        #expect(throws: BasaltError.self) { _ = try ovAudio.validated() }
        var ovText = QwenAudioJevTextConfig(); ovText.headDim = Int.max - 1; ovText.partialRotaryFactor = 1.0
        #expect(throws: BasaltError.self) { _ = try ovText.validated() }
        #expect(try QwenAudioJevDecisionCore.downsampledFrameCount(melFrames: Int.max, config: QwenAudioJevAudioConfig()) > 0)
        #expect(throws: BasaltError.self) {
            _ = try QwenAudioJevDecisionCore.decodeScore(
                logits: [0.0, 0.0], levels: 2,
                minValue: -Double.greatestFiniteMagnitude, maxValue: Double.greatestFiniteMagnitude, maxScoreLevels: 10
            )
        }

        #expect(Qwen3ASRAudioConfig.convOutputLength(Int.max) == (Int.max - 1) / 2 + 1)
        #expect(throws: BasaltError.self) {
            _ = try Qwen3ForcedAlignmentCore.timestampPositions(in: [1, 2], timestampTokenId: 1, expectedWordCount: Int.max)
        }
        let repairedWide = Qwen3ForcedAlignmentCore.repairMonotonic([Int.min / 2, Int.max / 2, 0, Int.max / 2])
        #expect(repairedWide.count == 4 && repairedWide[0] <= repairedWide[1] && repairedWide[2] <= repairedWide[3])

        let aligner = try #require(try TinyModel.make(.qwen3ForcedAligner) as? Qwen3ASRModel)
        let alignIds = MLXArray([Int32(248), 250, 250, 250, 249, 40, 251, 251]).reshaped(1, 8)
        let badMel = MLXArray([Float.nan] + Array(repeating: Float(0), count: 16 * 24 - 1)).reshaped(1, 16, 24)
        #expect(throws: BasaltError.self) { _ = try aligner.predictTimestamps(inputIds: alignIds, melFeatures: badMel, words: ["hi"]) }
        let asr = try #require(try TinyModel.make(.qwen3ASR) as? Qwen3ASRModel)
        #expect(throws: BasaltError.self) {
            _ = try asr.transcribe(audio: [0.1, .nan, 0.2], tokenizer: ByteTokenizer(), temperature: 0, language: "en", maxTokens: 4)
        }
        #expect(throws: BasaltError.self) {
            _ = try QwenAudio4Bridge.extractSpeakerEmbedding(audioTower: asr.audioTower, melFeatures: MLXArray.zeros([1, 7, 9], dtype: .float32))
        }
    }

    @Test("Sample-rate bounds and pre-allocation amplification caps reject malicious audio inputs")
    func sampleRateAndAmplificationCaps() async throws {
        let aligner = Qwen3ForcedAligner(vocabSize: 32, hiddenDim: 16)
        await #expect(throws: BasaltError.self) { _ = try await aligner.align(samples: [0.1, 0.2, 0.3], sampleRate: 1, transcript: "hello") }
        let enhancer = MossFormer2Enhancer(config: .tiny)
        await #expect(throws: BasaltError.self) { _ = try await enhancer.enhance([0.1, 0.2, 0.3], sampleRate: 500_000) }

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("w58d2-wav-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let lowRateWAV = W58D2AudioFixtures.makeWAV(sampleRate: 1, sampleCount: 32)
        let lowRateURL = dir.appendingPathComponent("one_hz.wav")
        try lowRateWAV.write(to: lowRateURL)
        #expect(throws: BasaltError.self) { _ = try ReferenceAudioConditioner.loadWaveform(at: lowRateURL.path) }

        let okURL = dir.appendingPathComponent("two_sec.wav")
        try W58D2AudioFixtures.makeWAV(sampleRate: 8_000, sampleCount: 16_000).write(to: okURL)
        let clipped = try ReferenceAudioConditioner.loadWaveform(at: okURL.path, targetSampleRate: 16_000, maxSeconds: 0.25)
        #expect(clipped.count == 4_000)

        #expect(AppleSpeechSynthesizer(sampleRate: 1_000_000).sampleRate == AudioChunk.validSampleRateRange.upperBound)
        #expect(throws: BasaltError.self) { _ = try AppleSpeechSynthesizer.validatedConversionCapacity(frameLength: 1024, sourceRate: 100, targetRate: 24_000) }
        #expect(throws: BasaltError.self) { _ = try AppleSpeechSynthesizer.validatedConversionCapacity(frameLength: 50_000_000, sourceRate: 8_000, targetRate: 192_000) }

        #expect(DuplexAudioFrameChunker(sampleRate: 24_000, frameSamples: 10_000_000).frameSamples == AudioChunk.validSampleRateRange.upperBound)
        #expect(throws: BasaltError.self) { _ = try QwenAudioPayloadAudio.decodeRaw(lowRateWAV, format: "wav", sampleRate: nil) }
        #expect(QwenAudioWordTimestamp(word: "ok", startMs: 10, endMs: 20, confidence: .nan).confidence == nil)
        #expect(throws: BasaltError.self) { _ = try QwenAudioJevDecisionCore.slaneyMelFilterbank(numMelBins: 128, fftSize: 400, sampleRate: 1) }
        #expect(throws: BasaltError.self) { _ = try QwenAudioJevDecisionCore.slaneyMelFilterbank(numMelBins: 100_000, fftSize: 65_536, sampleRate: 16_000) }
    }
}

extension W58D2AudioDefectTests {
    @Test("SpeechPipelineDuplexSession cancels queued turns cleanly and rejects out-of-range synthesizer chunks")
    func speechPipelineDuplexCancellationAndInvalidChunkRate() async throws {
        let synth = W58GatedSynthesizer()
        let turnConfig = VoiceTurnConfig(vadSpeechThreshold: 0.5, semanticTurnThreshold: 0.5, minSpeechSeconds: 0.01, minSilenceSeconds: 0.01)
        let session = SpeechPipelineDuplexSession(sampleRate: 24_000, frameSamples: 480, synthesizer: synth, turnConfig: turnConfig)
        let speechFrame = DuplexFrameInput(pcmSamples: Array(repeating: Float(0.2), count: 480), sampleRate: 24_000, vadOverride: 0.9, eotOverride: 0.0)
        let commitFrame = DuplexFrameInput(pcmSamples: Array(repeating: Float(0), count: 480), sampleRate: 24_000, vadOverride: 0.0, eotOverride: 0.95)
        _ = try await session.step(speechFrame)

        let firstStep = Task { try await session.step(commitFrame) }
        await synth.waitUntilEntered()

        let cancelledStep = Task { try await session.step(speechFrame) }
        cancelledStep.cancel()
        let cancelErr = await #expect(throws: BasaltError.self) { _ = try await cancelledStep.value }
        #expect(cancelErr?.errorDescription == BasaltError.cancelled.errorDescription)

        await synth.release()
        let out1 = try await firstStep.value
        #expect(out1.pcmSamples.count == 4)

        let badSynth = W58GatedSynthesizer(chunkSampleRate: 1)
        let badSession = SpeechPipelineDuplexSession(sampleRate: 24_000, frameSamples: 480, synthesizer: badSynth, turnConfig: turnConfig)
        _ = try await badSession.step(speechFrame)
        let badTask = Task { try await badSession.step(commitFrame) }
        await badSynth.waitUntilEntered()
        await badSynth.release()
        await #expect(throws: BasaltError.self) { _ = try await badTask.value }
    }

    @Test("QwenAudio4LiveSessionActor honours pre-cancelled tasks, rolls back pending tasks, and Moshi fences overlapping tools")
    func liveSessionCancellationRollbackAndToolEpochFencing() async throws {
        let liveCfg = QwenAudio4LiveSessionConfig(sessionID: "w58-d2-live")
        var core = try QwenAudio4LiveRuntimeCore(config: liveCfg)
        let p1 = try core.registerBackgroundTask(taskID: "t1", kind: .toolCall, toolName: "lookup")
        core.rollbackPendingTasks(dispatchIDs: [p1.dispatchID])
        #expect(core.pendingTasks.isEmpty && core.stats.backgroundToolsDispatched == 0)

        let liveSession = try QwenAudio4LiveSessionActor(config: liveCfg)
        let gate = W58StartGate()
        let cancelledLive = Task {
            await gate.wait()
            return try await liveSession.executeBackgroundTask(taskID: "t-cancel", toolName: "noop") { "ok" }
        }
        await gate.waitUntilWaiting()
        cancelledLive.cancel()
        await gate.release()
        let liveErr = await #expect(throws: BasaltError.self) { _ = try await cancelledLive.value }
        #expect(liveErr?.errorDescription == BasaltError.cancelled.errorDescription)
        let snap = await liveSession.snapshot()
        #expect(snap.pendingTasks.isEmpty)
        _ = await liveSession.shutdown()

        let executor = W58GatedToolExecutor()
        let coordinator = MoshiPersonaDuplexCoordinator(toolExecutor: executor)
        let toolA = Task { try await coordinator.invokeTool(callID: "dup", toolName: "search", argumentsJSON: "{}") }
        _ = await executor.waitForCalls(1)
        let toolB = Task { try await coordinator.invokeTool(callID: "dup", toolName: "search", argumentsJSON: "{}") }
        let calls = await executor.waitForCalls(2)
        #expect(calls[1].sessionEpoch > calls[0].sessionEpoch)
        await executor.complete(at: 0, result: DuplexToolResult(callID: "dup", outputText: "stale", succeeded: true, sessionEpoch: calls[1].sessionEpoch))
        #expect(try await toolA.value == .none)
        await executor.complete(at: 1, result: DuplexToolResult(callID: "dup", outputText: "fresh", succeeded: true, sessionEpoch: calls[1].sessionEpoch))
        #expect(try await toolB.value == .resumeAfterToolCall(callID: "dup", injectedText: "fresh"))
        let coordSnap = await coordinator.snapshot
        #expect(coordSnap.droppedStaleToolCalls >= 1)
    }

    @Test("Safetensors and TTS loaders reject FIFOs, escaping symlinks, empty weight_norm g, and empty EMA usage")
    func safetensorsContainmentAndWeightNormEMAGuards() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("w58d2-st-\(UUID().uuidString)")
        let inside = root.appendingPathComponent("inside")
        let outside = root.appendingPathComponent("outside")
        try FileManager.default.createDirectory(at: inside, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let fifoURL = inside.appendingPathComponent("pipe.safetensors")
        #expect(Darwin.mkfifo(fifoURL.path, 0o600) == 0)
        #expect(!SpeechSafetensorsStore.isRegularFile(fifoURL))
        #expect(!TTSStrictWeightLoader.isRegularFile(fifoURL))
        #expect(throws: BasaltError.self) { _ = try SpeechSafetensorsStore.readFile(at: fifoURL, family: "test") }
        #expect(throws: BasaltError.self) { _ = try TTSStrictWeightLoader.loadSafetensors(at: fifoURL, family: "test") }

        let outsideFile = outside.appendingPathComponent("secret.safetensors")
        try SpeechSafetensorsStore.writeFile(["w": SpeechTensor(shape: [2], values: [1, 2])], to: outsideFile)
        let escapeLink = inside.appendingPathComponent("escape.safetensors")
        try FileManager.default.createSymbolicLink(at: escapeLink, withDestinationURL: outsideFile)
        #expect(throws: BasaltError.self) { _ = try SpeechSafetensorsStore.readFile(at: escapeLink, family: "test") }
        #expect(throws: BasaltError.self) { _ = try TTSStrictWeightLoader.loadSafetensors(at: escapeLink, family: "test") }

        let emptyG = SpeechTensor(shape: [], values: [])
        let validV = SpeechTensor(shape: [2, 2], values: [1, 0, 0, 1])
        #expect(throws: BasaltError.self) {
            _ = try SpeechSafetensorsStore.fuseWeightNorm(g: emptyG, v: validV, key: "conv", family: "test", path: "p")
        }

        let emaDir = inside.appendingPathComponent("bad-ema")
        try FileManager.default.createDirectory(at: emaDir, withIntermediateDirectories: true)
        let badEMA: [String: SpeechTensor] = [
            "quantizer.semantic.codebooks.0.embed_sum": SpeechTensor(shape: [4, 2], values: Array(repeating: 1, count: 8)),
            "quantizer.semantic.codebooks.0.cluster_usage": SpeechTensor(shape: [0], values: []),
        ]
        try SpeechSafetensorsStore.writeFile(badEMA, to: emaDir.appendingPathComponent("mimi.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try MimiStrictCodec(directory: emaDir, spec: MimiRVQSpec(frameSamples: 8, latentDim: 4, codebookDim: 2, codebookSize: 4, acousticCodebooks: 1))
        }
    }
}

extension W58D2AudioDefectTests {
    @Test("AuT and Jev metadata/config bounds reject unbounded layers, Int32/product overflows, Int.max block index, and eager JSON decode traps before allocation")
    func autAndJevMetadataBoundsBeforeAllocation() throws {
        var hugeLayers = Qwen3ASRAudioConfig(); hugeLayers.encoderLayers = 100_000
        #expect(throws: BasaltError.self) { _ = try hugeLayers.validated() }
        #expect(throws: BasaltError.self) { _ = try Qwen4AuTProjectorLoader.expectedGGUFAudioShapes(config: hugeLayers, hasPostNorm: true) }
        #expect(throws: BasaltError.self) { _ = try Qwen4AuTProjectorLoader.loadAudioTower(weights: [:], config: hugeLayers) }
        var hugeFfn = Qwen3ASRAudioConfig(); hugeFfn.dModel = 10_000; hugeFfn.encoderAttentionHeads = 10; hugeFfn.encoderFfnDim = 10_000
        #expect(throws: BasaltError.self) { _ = try hugeFfn.validated() }
        var hugeConv = Qwen3ASRAudioConfig(); hugeConv.downsampleHiddenSize = 5_000
        #expect(throws: BasaltError.self) { _ = try hugeConv.validated() }
        var nonInt32 = Qwen3ASRAudioConfig(); nonInt32.dModel = Int(Int32.max) + 2; nonInt32.encoderAttentionHeads = 1
        #expect(throws: BasaltError.self) { _ = try nonInt32.validated() }

        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTGGUFKeyMapper.inferAudioConfig(
                from: ["clip.has_audio_encoder": .bool(true)],
                tensorDims: ["a.blk.\(Int.max).attn_q.weight": [16, 16]]
            )
        }
        let mismatchMeta: [String: GGUFValue] = [
            "clip.has_audio_encoder": .bool(true), "clip.audio.num_mel_bins": .uint(16),
            "clip.audio.downsample_hidden_size": .uint(4), "clip.audio.embedding_length": .uint(16),
            "clip.audio.block_count": .uint(8), "clip.audio.attention.head_count": .uint(2),
            "clip.audio.feed_forward_length": .uint(32), "clip.audio.projection_dim": .uint(16),
            "clip.audio.n_window": .uint(2), "clip.audio.n_window_infer": .uint(8),
        ]
        #expect(throws: BasaltError.self) {
            _ = try Qwen4AuTGGUFKeyMapper.inferAudioConfig(from: mismatchMeta, tensorDims: ["a.blk.0.attn_q.weight": [16, 16]])
        }
        #expect(throws: BasaltError.self) {
            try Qwen4AuTProjectorLoader.validateGGUFLayerCoverage(localKeys: ["conv2d1.weight"], expectedLayers: 4, path: "<gguf>")
        }

        let hugeHiddenJSON = Data(#"{"model_type":"qwen_audio_jev","hidden_size":9000000000000000000,"text_config":{"hidden_size":9000000000000000000,"intermediate_size":64}}"#.utf8)
        #expect(throws: BasaltError.self) { _ = try QwenAudioJevConfiguration.decode(from: hugeHiddenJSON) }
        var jevAudio = QwenAudioJevAudioConfig(); jevAudio.numBlocks = 10_000
        #expect(throws: BasaltError.self) { _ = try jevAudio.validated() }
        var jevAdaptor = QwenAudioJevAudioConfig(); jevAdaptor.adaptorNumLayers = 500
        #expect(throws: BasaltError.self) { _ = try jevAdaptor.validated() }
        var jevInt32Audio = QwenAudioJevAudioConfig(); jevInt32Audio.attentionHeads = 1 << 20; jevInt32Audio.headDim = 1 << 14
        #expect(throws: BasaltError.self) { _ = try jevInt32Audio.validated() }
        var jevText = QwenAudioJevTextConfig(); jevText.numHiddenLayers = 10_000
        #expect(throws: BasaltError.self) { _ = try jevText.validated() }
        var jevTextWidth = QwenAudioJevTextConfig(); jevTextWidth.numAttentionHeads = 1 << 20; jevTextWidth.headDim = 1 << 14
        #expect(throws: BasaltError.self) { _ = try jevTextWidth.validated() }
    }
}

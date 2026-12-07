import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Tokenizers
import BasaltCore

public actor MoshiDuplexProvider: DuplexSpeechProvider {
    private struct SessionBuffers {
        var temporalCache: [KVCache]
        var encodeState: MimiStreamingState
        var decodeState: MimiStreamingState
        var core: DuplexDelayState
        var epoch: UInt64
    }

    public nonisolated let modelID: String
    public nonisolated let sampleRate: Int
    public nonisolated let frameSamples: Int
    public nonisolated let loadedTensorCount: Int

    private var moshi: MoshiModel?
    private var mimi: MimiStreamingCodec?
    private let sampling: MoshiStepSampling
    private let turnConfig: VoiceTurnConfig
    private let tokenizer: (any Tokenizers.Tokenizer)?
    private let textDecoder: (@Sendable (Int32) -> String?)?
    private var sessions: [UInt64: SessionBuffers] = [:]
    private var nextSessionID: UInt64 = 1
    private var providerEpoch: UInt64 = 0

    public init(
        modelID: String = "kyutai/moshiko-mlx-q4",
        moshi: sending MoshiModel,
        mimi: sending MimiStreamingCodec,
        sampling: MoshiStepSampling = .greedy,
        turnConfig: VoiceTurnConfig = VoiceTurnConfig(),
        textDecoder: (@Sendable (Int32) -> String?)? = nil
    ) {
        self.modelID = modelID
        self.sampleRate = mimi.config.sampleRate
        self.frameSamples = mimi.config.frameSamples
        self.loadedTensorCount = mimi.loadedTensorCount
        self.moshi = moshi
        self.mimi = mimi
        self.sampling = sampling
        self.turnConfig = turnConfig
        self.tokenizer = nil
        self.textDecoder = textDecoder
    }

    public init(
        directory: URL,
        modelID: String? = nil,
        sampling: MoshiStepSampling = .greedy,
        turnConfig: VoiceTurnConfig = VoiceTurnConfig()
    ) async throws(BasaltError) {
        let resolvedID = modelID ?? directory.lastPathComponent
        let (builtMoshi, builtMimi, tensorCount) = try Self.loadModels(from: directory)
        let loadedTokenizer = try? await AutoTokenizer.from(modelFolder: directory)
        self.modelID = resolvedID
        self.sampleRate = builtMimi.config.sampleRate
        self.frameSamples = builtMimi.config.frameSamples
        self.loadedTensorCount = tensorCount
        self.moshi = builtMoshi
        self.mimi = builtMimi
        self.sampling = sampling
        self.turnConfig = turnConfig
        self.tokenizer = loadedTokenizer
        self.textDecoder = nil
    }

    public var info: DuplexSpeechModelInfo {
        DuplexSpeechModelInfo(
            modelID: modelID,
            sampleRate: sampleRate,
            frameSamples: frameSamples,
            frameStrideMs: Double(frameSamples) / Double(max(1, sampleRate)) * 1_000.0,
            available: moshi != nil && mimi != nil
        )
    }

    public func startSession() async throws(BasaltError) -> any DuplexSpeechSession {
        guard let moshi, let mimi else { throw .modelNotLoaded }
        let id = nextSessionID
        nextSessionID &+= 1
        let buffers = try Self.makeSessionBuffers(
            moshi: moshi,
            mimi: mimi,
            turnConfig: turnConfig,
            epoch: providerEpoch
        )
        sessions[id] = buffers
        return MoshiDuplexSession(
            sessionID: id,
            provider: self,
            sampleRate: mimi.config.sampleRate,
            frameSamples: mimi.config.frameSamples
        )
    }

    public func unload() {
        providerEpoch &+= 1
        sessions.removeAll()
        moshi = nil
        mimi = nil
        Memory.clearCache()
    }

    fileprivate func executeStep(sessionID: UInt64, input: DuplexFrameInput) throws(BasaltError) -> DuplexFrameOutput {
        guard let moshi, let mimi, var session = sessions[sessionID] else {
            throw .modelNotLoaded
        }
        guard session.epoch == providerEpoch else { throw .modelNotLoaded }
        let started = ContinuousClock.now
        let framePCM = Self.normalizePCM(input.pcmSamples, sourceRate: input.sampleRate, targetRate: mimi.config.sampleRate, frameSamples: mimi.config.frameSamples)
        let userCodes = mimi.encodeStreaming(framePCM, state: &session.encodeState).first
            ?? Array(repeating: Int32(0), count: mimi.config.numCodebooks)

        let stepResult = moshi.stepFrame(
            textToken: MLXArray([session.core.prevTextToken]),
            agentAudioCodes: MLXArray(session.core.prevAgentCodes).reshaped(1, -1),
            userAudioCodes: MLXArray(userCodes).reshaped(1, -1),
            cache: session.temporalCache,
            sampling: sampling
        )
        eval(stepResult.textToken, stepResult.agentAudioCodes)
        guard session.epoch == providerEpoch, sessions[sessionID] != nil else { throw .modelNotLoaded }

        let nextText = stepResult.textToken.reshaped(-1).item(Int32.self)
        let rawAgent = stepResult.agentAudioCodes.reshaped(-1).asArray(Int32.self)
        let vad = input.vadOverride ?? SileroVADScorer.score(framePCM, sampleRate: mimi.config.sampleRate)
        let eot = input.eotOverride ?? (vad < turnConfig.vadSpeechThreshold ? 0.8 : 0.1)
        let (delayedAgent, decision) = session.core.advance(
            nextText: nextText,
            rawAgentCodes: rawAgent,
            vadProbability: vad,
            semanticEOTProbability: eot,
            speakerPosteriors: input.speakerPosteriors,
            frameDurationSeconds: Double(framePCM.count) / Double(mimi.config.sampleRate)
        )
        let outPCM = mimi.decodeStreaming([delayedAgent], state: &session.decodeState, expectedSamples: mimi.config.frameSamples)
        let frameIdx = session.core.stepIndex - 1
        sessions[sessionID] = session

        let elapsed = started.duration(to: .now)
        let ms = Double(elapsed.components.seconds) * 1_000.0 + Double(elapsed.components.attoseconds) / 1e15
        var output = DuplexFrameOutput(
            frameIndex: frameIdx,
            turnDecision: decision,
            pcmSamples: outPCM,
            sampleRate: mimi.config.sampleRate,
            frameLatencyMs: ms
        )
        let padId = Int32(moshi.configuration.textPaddingId)
        output.textToken = nextText
        output.textPiece = nextText == padId ? nil : decodeTextToken(nextText)
        output.userAudioCodes = userCodes
        output.agentAudioCodes = delayedAgent
        return output
    }

    private func decodeTextToken(_ token: Int32) -> String? {
        if let custom = textDecoder?(token) {
            return custom
        }
        guard let tokenizer else { return nil }
        let decoded = tokenizer.decode(tokens: [Int(token)])
        return decoded.isEmpty ? nil : decoded
    }

    fileprivate func resetSession(sessionID: UInt64) {
        guard let moshi, let mimi, var session = sessions[sessionID] else { return }
        session.temporalCache = (try? moshi.newCache(parameters: nil)) ?? []
        session.encodeState = mimi.newStreamingState()
        session.decodeState = mimi.newStreamingState()
        session.core.reset(
            initialTextToken: Int32(moshi.configuration.textStartId),
            initialAudioToken: Int32(moshi.configuration.audioPaddingId)
        )
        sessions[sessionID] = session
    }

    fileprivate func closeSession(sessionID: UInt64) {
        guard sessions.removeValue(forKey: sessionID) != nil else { return }
        Memory.clearCache()
    }
}

extension MoshiDuplexProvider {
    private static func makeSessionBuffers(
        moshi: MoshiModel,
        mimi: MimiStreamingCodec,
        turnConfig: VoiceTurnConfig,
        epoch: UInt64
    ) throws(BasaltError) -> SessionBuffers {
        let cache: [KVCache]
        do {
            cache = try moshi.newCache(parameters: nil)
        } catch {
            throw .inferenceHardwareFailure(reason: "moshi: failed to initialize KV cache: \(error.localizedDescription)")
        }
        let core = DuplexDelayState(
            numCodebooks: moshi.configuration.numAgentCodebooks,
            delays: moshi.configuration.delays,
            initialTextToken: Int32(moshi.configuration.textStartId),
            initialAudioToken: Int32(moshi.configuration.audioPaddingId),
            turnConfig: turnConfig
        )
        return SessionBuffers(
            temporalCache: cache,
            encodeState: mimi.newStreamingState(),
            decodeState: mimi.newStreamingState(),
            core: core,
            epoch: epoch
        )
    }

    private static func normalizePCM(_ samples: [Float], sourceRate: Int, targetRate: Int, frameSamples: Int) -> [Float] {
        let resampled = sourceRate > 0 && sourceRate != targetRate && !samples.isEmpty
            ? AudioChunk(samples: samples, sampleRate: sourceRate).resampled(to: targetRate).samples
            : samples
        if resampled.count >= frameSamples {
            return Array(resampled.prefix(frameSamples))
        }
        return resampled + Array(repeating: Float(0), count: frameSamples - resampled.count)
    }

    private static func loadModels(from directory: URL) throws(BasaltError) -> (MoshiModel, MimiStreamingCodec, Int) {
        let configURL = directory.appending(component: "config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "moshi: missing config.json")
        }
        let moshiConfig: MoshiConfiguration
        do {
            let data = try Data(contentsOf: configURL)
            moshiConfig = try JSONDecoder.json5().decode(MoshiConfiguration.self, from: data).validated(path: configURL.path)
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .modelConfigurationInvalid(path: configURL.path, reason: "moshi: invalid config.json: \(error.localizedDescription)")
        }
        let baseMimi: MimiCodecConfig = if let embedded = moshiConfig.mimiConfig { embedded } else { try MimiCodecConfig.from(directory: directory) }
        let mimiConfig = try baseMimi.validated(path: directory.path)
        let moshi = MoshiModel(moshiConfig)
        let mimi = MimiStreamingCodec(config: mimiConfig, seed: 575)
        let (raw, sourcePath) = try TTSStrictWeightLoader.loadDirectoryTensors(
            in: directory,
            preferredSingleFiles: ["moshi.safetensors", "model.safetensors"],
            allowMultiFileFallback: true,
            family: "moshi"
        )
        let sanitizedMoshi = moshi.sanitize(weights: raw)
        let expectedMoshi = Dictionary(uniqueKeysWithValues: moshi.parameters().flattened())
        try TTSStrictWeightLoader.applyStrictUpdates(
            expected: expectedMoshi,
            mapped: sanitizedMoshi,
            into: moshi,
            family: "moshi",
            path: sourcePath
        )
        let mimiReport = try loadMimiFromDirectoryOrCombined(raw: raw, directory: directory, sourcePath: sourcePath, into: mimi)
        return (moshi, mimi, expectedMoshi.count + mimiReport.modelParameterCount)
    }

    private static func loadMimiFromDirectoryOrCombined(
        raw: [String: MLXArray],
        directory: URL,
        sourcePath: String,
        into mimi: MimiStreamingCodec
    ) throws(BasaltError) -> MimiWeightLoader.StrictLoadReport {
        if raw.keys.contains(where: { $0.hasPrefix("mimi.") }) {
            return try MimiWeightLoader.applyStrictDictionary(raw, path: sourcePath, into: mimi)
        }
        let standaloneCandidates = ["mimi.safetensors", "tokenizer-e351c8d8-checkpoint125.safetensors"]
        for file in standaloneCandidates {
            let url = directory.appending(component: file)
            if TTSStrictWeightLoader.isRegularFile(url) {
                return try MimiWeightLoader.loadStrict(from: url, into: mimi)
            }
        }
        throw .weightsCorrupted(
            path: directory.path,
            reason: "moshi: missing mimi codec weights (expected mimi.* tensors or mimi.safetensors)"
        )
    }
}

public actor MoshiDuplexSession: DuplexSpeechSession {
    private let sessionID: UInt64
    private let provider: MoshiDuplexProvider
    public let sampleRate: Int
    public let frameSamples: Int
    private var closed = false

    init(sessionID: UInt64, provider: MoshiDuplexProvider, sampleRate: Int, frameSamples: Int) {
        self.sessionID = sessionID
        self.provider = provider
        self.sampleRate = sampleRate
        self.frameSamples = frameSamples
    }

    public func step(_ input: DuplexFrameInput) async throws(BasaltError) -> DuplexFrameOutput {
        guard !closed else { throw .modelNotLoaded }
        return try await provider.executeStep(sessionID: sessionID, input: input)
    }

    public func stream(
        _ input: AsyncThrowingStream<DuplexFrameInput, any Error>
    ) -> AsyncThrowingStream<DuplexFrameOutput, any Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                defer {
                    await withTaskCancellationShield {
                        await close()
                    }
                }
                do {
                    for try await frame in input {
                        guard !Task.isCancelled else { break }
                        let out = try await step(frame)
                        continuation.yield(out)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public func reset() async {
        guard !closed else { return }
        await provider.resetSession(sessionID: sessionID)
    }

    public func close() async {
        guard !closed else { return }
        closed = true
        await withTaskCancellationShield {
            await provider.closeSession(sessionID: sessionID)
        }
    }
}

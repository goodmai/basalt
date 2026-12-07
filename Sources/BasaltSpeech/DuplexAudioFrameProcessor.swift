import Foundation
import BasaltCore

public struct DuplexAudioFrameChunker: Sendable, Equatable {
    public let sampleRate: Int
    public let frameSamples: Int
    private var pending: [Float] = []

    public init(sampleRate: Int = SpeechRequest.defaultSampleRate, frameSamples: Int = 1_920) {
        self.sampleRate = max(8_000, sampleRate)
        self.frameSamples = max(1, frameSamples)
    }

    public mutating func push(_ samples: [Float], sourceRate: Int) -> [DuplexFrameInput] {
        guard !samples.isEmpty else { return [] }
        let normalized: [Float]
        if sourceRate > 0 && sourceRate != sampleRate {
            normalized = AudioChunk(samples: samples, sampleRate: sourceRate).resampled(to: sampleRate).samples
        } else {
            normalized = samples
        }
        pending.append(contentsOf: normalized)
        var frames: [DuplexFrameInput] = []
        var offset = 0
        while offset + frameSamples <= pending.count {
            let slice = Array(pending[offset ..< (offset + frameSamples)])
            frames.append(DuplexFrameInput(pcmSamples: slice, sampleRate: sampleRate))
            offset += frameSamples
        }
        if offset > 0 {
            pending.removeFirst(offset)
        }
        return frames
    }

    public mutating func flush() -> DuplexFrameInput? {
        guard !pending.isEmpty else { return nil }
        let padCount = max(0, frameSamples - pending.count)
        let frame = pending + Array(repeating: Float(0), count: padCount)
        pending.removeAll(keepingCapacity: false)
        return DuplexFrameInput(pcmSamples: frame, sampleRate: sampleRate)
    }

    public static func streamFrames(
        from samples: [Float],
        sourceRate: Int,
        targetRate: Int = SpeechRequest.defaultSampleRate,
        frameSamples: Int = 1_920
    ) -> AsyncThrowingStream<DuplexFrameInput, any Error> {
        AsyncThrowingStream { continuation in
            var chunker = DuplexAudioFrameChunker(sampleRate: targetRate, frameSamples: frameSamples)
            for frame in chunker.push(samples, sourceRate: sourceRate) {
                continuation.yield(frame)
            }
            if let tail = chunker.flush() {
                continuation.yield(tail)
            }
            continuation.finish()
        }
    }
}

public actor SpeechPipelineDuplexSession: DuplexSpeechSession {
    public let sampleRate: Int
    public let frameSamples: Int
    private let synthesizer: (any SpeechSynthesizer)?
    private var turnCore: VoiceTurnCore
    private var stepIndex = 0
    private var closed = false

    public init(
        sampleRate: Int = SpeechRequest.defaultSampleRate,
        frameSamples: Int = 1_920,
        synthesizer: (any SpeechSynthesizer)? = nil,
        turnConfig: VoiceTurnConfig = VoiceTurnConfig()
    ) {
        self.sampleRate = max(8_000, sampleRate)
        self.frameSamples = max(1, frameSamples)
        self.synthesizer = synthesizer
        self.turnCore = VoiceTurnCore(config: turnConfig)
    }

    public func step(_ input: DuplexFrameInput) async throws(BasaltError) -> DuplexFrameOutput {
        guard !closed else { throw .modelNotLoaded }
        let started = ContinuousClock.now
        let vad = input.vadOverride ?? SileroVADScorer.score(input.pcmSamples, sampleRate: input.sampleRate)
        let eot = input.eotOverride ?? (vad < turnCore.config.vadSpeechThreshold ? 0.85 : 0.1)
        let duration = Double(max(1, input.pcmSamples.count)) / Double(max(1, input.sampleRate))
        let decision = turnCore.step(
            vadProbability: vad,
            semanticEOTProbability: eot,
            speakerPosteriors: input.speakerPosteriors,
            frameDurationSeconds: duration
        )
        stepIndex += 1
        var outputSamples: [Float] = []
        if case .commitTurn = decision, let synthesizer {
            let req = try SpeechRequest(model: ComposeSpec.appleSpeech, input: "OK", voice: "alloy")
            let stream = try await synthesizer.synthesize(req)
            do {
                for try await chunk in stream {
                    outputSamples.append(contentsOf: chunk.samples)
                }
            } catch let err as BasaltError {
                throw err
            } catch {
                throw .inferenceError(error.localizedDescription)
            }
        }
        let elapsed = started.duration(to: .now)
        let ms = Double(elapsed.components.seconds) * 1_000.0 + Double(elapsed.components.attoseconds) / 1e15
        return DuplexFrameOutput(
            frameIndex: stepIndex - 1,
            turnDecision: decision,
            pcmSamples: outputSamples,
            sampleRate: sampleRate,
            frameLatencyMs: ms
        )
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
        stepIndex = 0
        turnCore.resetSession()
    }

    public func close() async {
        closed = true
        turnCore.resetSession()
    }
}

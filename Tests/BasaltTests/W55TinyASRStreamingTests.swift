import BasaltCore
import BasaltInference
import Foundation
import Synchronization
import Testing

private final class DeterministicClock: Sendable {
    private let ticks: Mutex<[Double]>

    init(_ values: [Double]) {
        self.ticks = Mutex(values)
    }

    func now() -> Double {
        ticks.withLock { queue in
            guard !queue.isEmpty else { return 0 }
            if queue.count == 1 { return queue[0] }
            return queue.removeFirst()
        }
    }
}

private struct ScriptedDriverError: Error, Sendable {
    let reason: String
}

private actor MinimalStreamingASRDriver: StreamingASREngineDriver {
    private(set) var resetCount = 0

    func feed(pcm16kMono samples: [Float]) async throws -> StreamingASRHypothesis {
        StreamingASRHypothesis(words: [StreamingWordTimestamp(word: "ok", startSeconds: 0, endSeconds: 0.2, isCommitted: true)])
    }

    func flush() async throws -> StreamingASRHypothesis {
        StreamingASRHypothesis(words: [], isFinal: true)
    }

    func reset() async throws {
        resetCount += 1
    }
}

private actor ScriptedStreamingASRDriver: StreamingASREngineDriver {
    struct FeedStep: Sendable {
        let hypothesis: StreamingASRHypothesis
        let holdUntilReleased: Bool
        let failureReason: String?

        init(
            hypothesis: StreamingASRHypothesis = StreamingASRHypothesis(),
            holdUntilReleased: Bool = false,
            failureReason: String? = nil
        ) {
            self.hypothesis = hypothesis
            self.holdUntilReleased = holdUntilReleased
            self.failureReason = failureReason
        }
    }

    private var feedSteps: [FeedStep]
    private var flushHypotheses: [StreamingASRHypothesis]
    private(set) var feedCallCount = 0
    private(set) var flushCallCount = 0
    private(set) var resetCalls: [(language: String, maxCPUThreads: Int)] = []
    private(set) var activeCalls = 0
    private(set) var maxConcurrentCalls = 0
    private var enteredHoldCount = 0
    private var entryWaiters: [(target: Int, continuation: CheckedContinuation<Void, Never>)] = []
    private var releaseWaiters: [CheckedContinuation<Void, Never>] = []
    private var pendingReleases = 0

    init(feedSteps: [FeedStep] = [], flushHypotheses: [StreamingASRHypothesis] = []) {
        self.feedSteps = feedSteps
        self.flushHypotheses = flushHypotheses
    }

    func feed(pcm16kMono samples: [Float]) async throws -> StreamingASRHypothesis {
        feedCallCount += 1
        activeCalls += 1
        maxConcurrentCalls = max(maxConcurrentCalls, activeCalls)
        defer { activeCalls -= 1 }
        let step = feedSteps.isEmpty ? FeedStep() : feedSteps.removeFirst()
        if step.holdUntilReleased {
            await parkUntilReleased()
        }
        if let failureReason = step.failureReason {
            throw ScriptedDriverError(reason: failureReason)
        }
        return step.hypothesis
    }

    func flush() async throws -> StreamingASRHypothesis {
        flushCallCount += 1
        activeCalls += 1
        maxConcurrentCalls = max(maxConcurrentCalls, activeCalls)
        defer { activeCalls -= 1 }
        return flushHypotheses.isEmpty ? StreamingASRHypothesis(words: [], isFinal: true) : flushHypotheses.removeFirst()
    }

    func reset() async throws {
        resetCalls.append((language: "", maxCPUThreads: 0))
    }

    func reset(language: String, maxCPUThreads: Int) async throws {
        resetCalls.append((language: language, maxCPUThreads: maxCPUThreads))
    }

    func waitUntilFeedEnteredHold(count target: Int = 1) async {
        if enteredHoldCount >= target { return }
        await withCheckedContinuation { continuation in
            if enteredHoldCount >= target {
                continuation.resume()
            } else {
                entryWaiters.append((target: target, continuation: continuation))
            }
        }
    }

    func releaseOneFeed() {
        if !releaseWaiters.isEmpty {
            releaseWaiters.removeFirst().resume()
        } else {
            pendingReleases += 1
        }
    }

    private func parkUntilReleased() async {
        enteredHoldCount += 1
        var remaining: [(target: Int, continuation: CheckedContinuation<Void, Never>)] = []
        for waiter in entryWaiters {
            if enteredHoldCount >= waiter.target {
                waiter.continuation.resume()
            } else {
                remaining.append(waiter)
            }
        }
        entryWaiters = remaining
        if pendingReleases > 0 {
            pendingReleases -= 1
            return
        }
        await withCheckedContinuation { continuation in
            releaseWaiters.append(continuation)
        }
    }
}

@Suite("TinyASR INT4 Zipformer CPU streaming ASR reducer, word timestamps and End-of-Turn session actor (#1845)")
struct W55TinyASRStreamingTests {
    fileprivate func makeSpeechSamples(count: Int = 5_120, amplitude: Float = 0.25) -> [Float] {
        (0 ..< count).map { idx in
            amplitude * sin(Float(idx) * 2.0 * .pi * 440.0 / 16_000.0)
        }
    }

    fileprivate func makeSilenceSamples(count: Int = 5_120) -> [Float] {
        Array(repeating: Float(0), count: count)
    }

    fileprivate func deltaStep(
        _ word: String,
        start: Double,
        end: Double,
        committed: Bool,
        hold: Bool = false
    ) -> ScriptedStreamingASRDriver.FeedStep {
        ScriptedStreamingASRDriver.FeedStep(
            hypothesis: StreamingASRHypothesis(
                words: [StreamingWordTimestamp(word: word, startSeconds: start, endSeconds: end, isCommitted: committed)],
                speechProbability: 0.9,
                mode: .incrementalDelta
            ),
            holdUntilReleased: hold
        )
    }

    @Test("Config validation enforces 16 kHz mono, chunk bounds, single language, hysteresis thresholds and CPU thread cap")
    func configValidationMatrix() throws {
        let valid = try StreamingASRConfig(
            backend: .tinyASRZipformerINT4CPU,
            audioFormat: StreamingASRAudioFormat(sampleRateHz: 16_000, channels: 1, chunkDurationMs: 320),
            language: " En-US ",
            endOfTurn: StreamingASREndOfTurnPolicy(vadSpeechThreshold: 0.55, vadSilenceThreshold: 0.30, minSpeechSeconds: 0.20, endOfTurnSilenceSeconds: 0.75, minHoldChunks: 2),
            maxCPUThreads: 4
        ).validated()
        #expect(valid.language == "en-us")
        #expect(valid.chunkSampleCount == 5_120)
        #expect(valid.backend.isCPUOnly)
        #expect(!StreamingASRBackendKind.mlxBatch.isCPUOnly)
        let encoded = try JSONEncoder().encode(valid)
        let decoded = try JSONDecoder().decode(StreamingASRConfig.self, from: encoded)
        #expect(decoded == valid)

        #expect(throws: BasaltError.self) { try StreamingASRConfig(audioFormat: StreamingASRAudioFormat(sampleRateHz: 48_000)).validated() }
        #expect(throws: BasaltError.self) { try StreamingASRConfig(audioFormat: StreamingASRAudioFormat(channels: 2)).validated() }
        #expect(throws: BasaltError.self) { try StreamingASRConfig(audioFormat: StreamingASRAudioFormat(chunkDurationMs: 10)).validated() }
        #expect(throws: BasaltError.self) { try StreamingASRConfig(audioFormat: StreamingASRAudioFormat(chunkDurationMs: 5_000)).validated() }
        for badLanguage in ["", "   ", "auto", "multi", "multilingual", "und", "en,ru", "en ru", "english", "123"] {
            #expect(throws: BasaltError.self) { try StreamingASRConfig(language: badLanguage).validated() }
        }
        #expect(throws: BasaltError.self) { try StreamingASRConfig(backend: .tinyASRZipformerINT4CPU, maxCPUThreads: 0).validated() }
        #expect(throws: BasaltError.self) { try StreamingASRConfig(backend: .tinyASRZipformerINT4CPU, maxCPUThreads: 5).validated() }
        #expect(try StreamingASRConfig(backend: .mlxBatch, maxCPUThreads: 8).validated().maxCPUThreads == 8)
        #expect(throws: BasaltError.self) { try StreamingASRConfig(backend: .mlxBatch, maxCPUThreads: 9).validated() }
        #expect(throws: BasaltError.self) { try StreamingASRConfig(endOfTurn: StreamingASREndOfTurnPolicy(vadSpeechThreshold: 0.40, vadSilenceThreshold: 0.50)).validated() }
        #expect(throws: BasaltError.self) { try StreamingASRConfig(endOfTurn: StreamingASREndOfTurnPolicy(vadSpeechThreshold: .nan)).validated() }
        #expect(throws: BasaltError.self) { try StreamingASRConfig(endOfTurn: StreamingASREndOfTurnPolicy(minSpeechSeconds: 0)).validated() }
        #expect(throws: BasaltError.self) { try StreamingASRConfig(endOfTurn: StreamingASREndOfTurnPolicy(endOfTurnSilenceSeconds: .infinity)).validated() }
        #expect(throws: BasaltError.self) { try StreamingASRConfig(endOfTurn: StreamingASREndOfTurnPolicy(minHoldChunks: 0)).validated() }
    }

    @Test("Partial-to-commit stability never mutates, shrinks or regresses already-committed prefix words")
    func partialToCommitPrefixStability() throws {
        var reducer = try StreamingASRTranscriptReducer(config: StreamingASRConfig(language: "en"))
        let step1 = reducer.ingest(
            hypothesis: StreamingASRHypothesis(words: [
                StreamingWordTimestamp(word: "hello", startSeconds: 0.0, endSeconds: 0.30, confidence: 0.92, isCommitted: true),
                StreamingWordTimestamp(word: "world", startSeconds: 0.30, endSeconds: 0.60, confidence: 0.70, isCommitted: false),
            ]),
            audioDurationSeconds: 0.32,
            wallDurationSeconds: 0.04,
            vadProbability: 0.85
        )
        #expect(step1.count == 2)
        let originalHello = try #require(reducer.committedWords.first)
        #expect(originalHello.word == "hello")
        #expect(originalHello.isCommitted)
        #expect(reducer.unstableWords.map(\.word) == ["world"])

        let step2 = reducer.ingest(
            hypothesis: StreamingASRHypothesis(words: [
                StreamingWordTimestamp(word: "MUTATED", startSeconds: 9.0, endSeconds: 9.5, confidence: 0.10, isCommitted: false),
                StreamingWordTimestamp(word: "world", startSeconds: 0.25, endSeconds: 0.62, confidence: 0.95, isCommitted: true),
                StreamingWordTimestamp(word: "today", startSeconds: 0.62, endSeconds: 0.90, confidence: 0.65, isCommitted: false),
            ]),
            audioDurationSeconds: 0.32,
            wallDurationSeconds: 0.03,
            vadProbability: 0.82
        )
        #expect(step2.count == 2)
        #expect(reducer.committedWords.count == 2)
        #expect(reducer.committedWords[0] == originalHello)
        #expect(reducer.committedWords[1].word == "world")
        #expect(reducer.committedWords[1].startSeconds == 0.30)
        #expect(reducer.committedWords[1].endSeconds == 0.62)
        #expect(reducer.unstableWords.map(\.word) == ["today"])

        let step3 = reducer.ingest(
            hypothesis: StreamingASRHypothesis(words: [
                StreamingWordTimestamp(word: "retracted", startSeconds: 0.0, endSeconds: 0.1, isCommitted: false),
            ]),
            audioDurationSeconds: 0.32,
            wallDurationSeconds: 0.02,
            vadProbability: 0.78
        )
        #expect(step3.isEmpty)
        #expect(reducer.committedWords.count == 2)
        #expect(reducer.committedWords[0] == originalHello)
        #expect(reducer.committedWords[1].word == "world")
        #expect(reducer.unstableWords.isEmpty)
    }

    @Test("Reducer enforces strictly monotonic non-overlapping word timestamps and contiguous prefix commit order")
    func monotonicTimestampsAndContiguousPrefixCommit() throws {
        var reducer = try StreamingASRTranscriptReducer(config: StreamingASRConfig(language: "en"))
        _ = reducer.ingest(
            hypothesis: StreamingASRHypothesis(words: [
                StreamingWordTimestamp(word: "first", startSeconds: -0.5, endSeconds: 0.40, confidence: 1.5, isCommitted: true),
                StreamingWordTimestamp(word: "second", startSeconds: 0.20, endSeconds: 0.35, confidence: 0.8, isCommitted: false),
                StreamingWordTimestamp(word: "third", startSeconds: .nan, endSeconds: 0.30, confidence: -0.2, isCommitted: true),
            ]),
            audioDurationSeconds: 0.32,
            wallDurationSeconds: 0.03,
            vadProbability: 0.90
        )
        #expect(reducer.committedWords.count == 1)
        #expect(reducer.committedWords[0].startSeconds == 0.0)
        #expect(reducer.committedWords[0].endSeconds == 0.40)
        #expect(reducer.committedWords[0].confidence == 1.0)
        #expect(reducer.unstableWords.count == 2)
        #expect(reducer.unstableWords.allSatisfy { !$0.isCommitted })
        #expect(reducer.unstableWords[0].startSeconds == 0.40)
        #expect(reducer.unstableWords[0].endSeconds == 0.40)
        #expect(reducer.unstableWords[1].startSeconds == 0.40)
        #expect(reducer.unstableWords[1].endSeconds == 0.40)
        #expect(reducer.unstableWords[1].confidence == 0.0)

        let flushed = reducer.flush(wallDurationSeconds: 0.01)
        #expect(flushed.count == 2)
        let allCommitted = reducer.committedWords
        #expect(allCommitted.count == 3)
        #expect(allCommitted.allSatisfy { $0.isCommitted })
        for idx in 1 ..< allCommitted.count {
            #expect(allCommitted[idx].startSeconds >= allCommitted[idx - 1].endSeconds)
            #expect(allCommitted[idx].endSeconds >= allCommitted[idx].startSeconds)
        }
        let transcription = reducer.snapshot.toTranscription()
        #expect(transcription.text == "first second third")
        #expect(transcription.language == "en")
        #expect(transcription.words.count == 3)
        #expect(transcription.segments.count == 1)
    }
}

extension W55TinyASRStreamingTests {
    @Test("Brief sub-threshold speech burst followed by silence never triggers End-of-Turn")
    func briefNoiseDoesNotTriggerEndOfTurn() throws {
        let policy = StreamingASREndOfTurnPolicy(
            vadSpeechThreshold: 0.55,
            vadSilenceThreshold: 0.35,
            minSpeechSeconds: 0.25,
            endOfTurnSilenceSeconds: 0.60,
            minHoldChunks: 2
        )
        var reducer = try StreamingASRTranscriptReducer(config: StreamingASRConfig(language: "en", endOfTurn: policy))
        let burst = reducer.ingest(
            hypothesis: StreamingASRHypothesis(words: [], mode: .incrementalDelta),
            audioDurationSeconds: 0.10,
            wallDurationSeconds: 0.01,
            vadProbability: 0.70
        )
        #expect(burst.isEmpty)
        for _ in 0 ..< 3 {
            let silent = reducer.ingest(
                hypothesis: StreamingASRHypothesis(words: [], mode: .incrementalDelta),
                audioDurationSeconds: 0.35,
                wallDurationSeconds: 0.01,
                vadProbability: 0.05
            )
            #expect(silent.isEmpty)
        }
        #expect(reducer.completedTurnCount == 0)
    }

    @Test("End-of-Turn hysteresis respects deadband, cancels on resumed speech and fires once per turn")
    func endOfTurnHysteresisDeadbandAndResumption() throws {
        let policy = StreamingASREndOfTurnPolicy(
            vadSpeechThreshold: 0.55,
            vadSilenceThreshold: 0.35,
            minSpeechSeconds: 0.25,
            endOfTurnSilenceSeconds: 0.60,
            minHoldChunks: 2
        )
        var reducer = try StreamingASRTranscriptReducer(config: StreamingASRConfig(language: "en", endOfTurn: policy))
        _ = reducer.ingest(
            hypothesis: StreamingASRHypothesis(words: [
                StreamingWordTimestamp(word: "turn", startSeconds: 0.10, endSeconds: 0.40, isCommitted: true),
                StreamingWordTimestamp(word: "maybe", startSeconds: 0.40, endSeconds: 0.60, isCommitted: false),
            ], mode: .incrementalDelta),
            audioDurationSeconds: 0.32,
            wallDurationSeconds: 0.02,
            vadProbability: 0.80
        )
        let deadbandSpeak = reducer.ingest(hypothesis: StreamingASRHypothesis(mode: .incrementalDelta), audioDurationSeconds: 0.32, wallDurationSeconds: 0.02, vadProbability: 0.42)
        #expect(reducer.isSpeaking)
        #expect(reducer.trailingSilenceSeconds == 0)
        #expect(deadbandSpeak.count == 1)

        _ = reducer.ingest(hypothesis: StreamingASRHypothesis(mode: .incrementalDelta), audioDurationSeconds: 0.32, wallDurationSeconds: 0.02, vadProbability: 0.10)
        #expect(!reducer.isSpeaking)
        #expect(reducer.consecutiveSilentChunks == 1)

        _ = reducer.ingest(
            hypothesis: StreamingASRHypothesis(words: [StreamingWordTimestamp(word: "one", startSeconds: 0.75, endSeconds: 1.05, isCommitted: false)], mode: .incrementalDelta),
            audioDurationSeconds: 0.32,
            wallDurationSeconds: 0.02,
            vadProbability: 0.75
        )
        #expect(reducer.isSpeaking)
        #expect(reducer.trailingSilenceSeconds == 0)

        _ = reducer.ingest(hypothesis: StreamingASRHypothesis(mode: .incrementalDelta), audioDurationSeconds: 0.32, wallDurationSeconds: 0.02, vadProbability: 0.15)
        #expect(reducer.completedTurnCount == 0)

        let finalEvents = reducer.ingest(hypothesis: StreamingASRHypothesis(mode: .incrementalDelta), audioDurationSeconds: 0.32, wallDurationSeconds: 0.02, vadProbability: 0.45)
        #expect(!reducer.isSpeaking)
        #expect(reducer.completedTurnCount == 1)
        if case .endOfTurn(let epoch, let turnIndex, let words, let transcript, let silence, let telemetry) = finalEvents.last {
            #expect(epoch == 1)
            #expect(turnIndex == 1)
            #expect(words.map(\.word) == ["turn", "one"])
            #expect(transcript == "turn one")
            #expect(abs(silence - 0.64) < 1e-6)
            #expect(telemetry.isFasterThanRealTime)
            #expect(abs(telemetry.realTimeFactor - (0.12 / 1.92)) < 1e-6)
        } else {
            Issue.record("expected endOfTurn event, got \(String(describing: finalEvents.last))")
        }

        let extraSilence = reducer.ingest(hypothesis: StreamingASRHypothesis(mode: .incrementalDelta), audioDurationSeconds: 0.40, wallDurationSeconds: 0.01, vadProbability: 0.05)
        #expect(extraSilence.isEmpty)
        #expect(reducer.completedTurnCount == 1)
    }

    @Test("Session actor uses SileroVADScorer fallback for End-of-Turn and supports minimal 3-method drivers")
    func sileroVADFallbackAndMinimalDriverConformance() async throws {
        let minimalDriver = MinimalStreamingASRDriver()
        let policy = StreamingASREndOfTurnPolicy(endOfTurnSilenceSeconds: 0.60, minHoldChunks: 2)
        let session = try StreamingASRSessionActor(
            config: StreamingASRConfig(language: "en", endOfTurn: policy),
            driver: minimalDriver
        )
        _ = try await session.feed(pcm16kMono: makeSpeechSamples())
        let silent1 = try await session.feed(pcm16kMono: makeSilenceSamples())
        #expect(silent1.isEmpty)
        let silent2 = try await session.feed(pcm16kMono: makeSilenceSamples())
        if case .endOfTurn(let epoch, let turnIndex, let words, _, _, _) = silent2.last {
            #expect(epoch == 1)
            #expect(turnIndex == 1)
            #expect(words.map(\.word) == ["ok"])
        } else {
            Issue.record("expected endOfTurn via SileroVADScorer fallback, got \(silent2)")
        }
        _ = try await session.reset()
        let resetCount = await minimalDriver.resetCount
        #expect(resetCount == 1)
        await session.close()
    }
}

extension W55TinyASRStreamingTests {
    @Test("Session actor rejects empty, NaN, Inf, stereo, non-16kHz and oversized audio before invoking driver")
    func invalidAudioRejectedAtBoundary() async throws {
        let driver = ScriptedStreamingASRDriver()
        let session = try StreamingASRSessionActor(config: StreamingASRConfig(language: "en"), driver: driver)
        await #expect(throws: BasaltError.self) { _ = try await session.feed(pcm16kMono: []) }
        await #expect(throws: BasaltError.self) { _ = try await session.feed(pcm16kMono: [0.1, .nan, 0.2]) }
        await #expect(throws: BasaltError.self) { _ = try await session.feed(pcm16kMono: [0.1, .infinity]) }
        await #expect(throws: BasaltError.self) { _ = try await session.feed(pcm16kMono: [-.infinity, 0.0]) }
        await #expect(throws: BasaltError.self) { _ = try await session.feed(pcm16kMono: makeSpeechSamples(), sampleRateHz: 44_100) }
        await #expect(throws: BasaltError.self) { _ = try await session.feed(pcm16kMono: makeSpeechSamples(), channels: 2) }
        await #expect(throws: BasaltError.self) { _ = try await session.feed(pcm16kMono: Array(repeating: Float(0), count: 16_000 * 31)) }
        let feedCount = await driver.feedCallCount
        #expect(feedCount == 0)
        let telemetry = await session.telemetry
        #expect(telemetry.chunksProcessed == 0)
        await session.close()
    }

    @Test("Single-language session invariant locks active language and resets state cleanly on language switch")
    func singleLanguageSessionResetInvariant() async throws {
        let clock = DeterministicClock([0.0, 0.05, 0.10, 0.12])
        let driver = ScriptedStreamingASRDriver(feedSteps: [
            ScriptedStreamingASRDriver.FeedStep(
                hypothesis: StreamingASRHypothesis(
                    words: [StreamingWordTimestamp(word: "hello", startSeconds: 0.0, endSeconds: 0.30, isCommitted: true)],
                    speechProbability: 0.9
                )
            ),
            ScriptedStreamingASRDriver.FeedStep(
                hypothesis: StreamingASRHypothesis(
                    words: [StreamingWordTimestamp(word: "privet", startSeconds: 0.0, endSeconds: 0.30, isCommitted: true)],
                    speechProbability: 0.9
                )
            ),
        ])
        let session = try StreamingASRSessionActor(
            config: StreamingASRConfig(language: "en", maxCPUThreads: 2),
            driver: driver,
            clock: { clock.now() }
        )
        _ = try await session.feed(pcm16kMono: makeSpeechSamples(), language: "EN")
        await #expect(throws: BasaltError.self) { _ = try await session.feed(pcm16kMono: makeSpeechSamples(), language: "ru") }
        await #expect(throws: BasaltError.self) { _ = try await session.switchLanguage("en,ru") }
        let epochBefore = await session.sessionEpoch
        let wordsBefore = await session.snapshot.committedWords
        #expect(epochBefore == 1)
        #expect(wordsBefore.map(\.word) == ["hello"])

        let resetEvent = try await session.switchLanguage("RU")
        if case .sessionReset(let epoch, let language, let reason) = resetEvent {
            #expect(epoch == 2)
            #expect(language == "ru")
            #expect(reason == .languageChanged)
        } else {
            Issue.record("expected sessionReset event, got \(resetEvent)")
        }

        let resetSnapshot = await session.snapshot
        #expect(resetSnapshot.sessionEpoch == 2)
        #expect(resetSnapshot.language == "ru")
        #expect(resetSnapshot.committedWords.isEmpty)
        #expect(resetSnapshot.telemetry.chunksProcessed == 0)
        let resetCalls = await driver.resetCalls
        #expect(resetCalls.count == 1)
        #expect(resetCalls[0].language == "ru")
        #expect(resetCalls[0].maxCPUThreads == 2)

        _ = try await session.feed(pcm16kMono: makeSpeechSamples(), language: "ru")
        let ruSnapshot = await session.snapshot
        #expect(ruSnapshot.committedWords.map(\.word) == ["privet"])
        #expect(abs(ruSnapshot.telemetry.realTimeFactor - (0.02 / 0.32)) < 1e-6)
        await session.close()
    }
}

extension W55TinyASRStreamingTests {
    @Test("Concurrent feed calls serialize cleanly on the driver and stream typed events without Metal")
    func concurrentFeedSerializationAndEventStream() async throws {
        let clock = DeterministicClock([0.0, 0.02, 0.10, 0.12, 0.20, 0.22, 0.30, 0.31])
        let driver = ScriptedStreamingASRDriver(
            feedSteps: [
                deltaStep("alpha", start: 0.0, end: 0.30, committed: true, hold: true),
                deltaStep("beta", start: 0.30, end: 0.60, committed: true),
                deltaStep("gamma", start: 0.60, end: 0.90, committed: false),
            ],
            flushHypotheses: [StreamingASRHypothesis(words: [], isFinal: true, mode: .incrementalDelta)]
        )
        let session = try StreamingASRSessionActor(config: StreamingASRConfig(language: "en"), driver: driver, clock: { clock.now() })
        let stream = await session.events()
        let collector = Task { () -> [StreamingASREvent] in
            var received: [StreamingASREvent] = []
            for await event in stream { received.append(event) }
            return received
        }
        let samples = makeSpeechSamples()
        let firstTask = Task { try await session.feed(pcm16kMono: samples) }
        await driver.waitUntilFeedEnteredHold(count: 1)
        let secondTask = Task { try await session.feed(pcm16kMono: samples) }
        let thirdTask = Task { try await session.feed(pcm16kMono: samples) }
        await driver.releaseOneFeed()

        _ = try await firstTask.value
        _ = try await secondTask.value
        _ = try await thirdTask.value
        let flushEvents = try await session.flush()
        #expect(flushEvents.count == 2)
        let maxConcurrent = await driver.maxConcurrentCalls
        let feedCount = await driver.feedCallCount
        #expect(maxConcurrent == 1)
        #expect(feedCount == 3)

        let finalSnapshot = await session.snapshot
        #expect(finalSnapshot.committedWords.map(\.word) == ["alpha", "beta", "gamma"])
        #expect(finalSnapshot.unstableWords.isEmpty)
        for idx in 1 ..< finalSnapshot.committedWords.count {
            #expect(finalSnapshot.committedWords[idx].startSeconds >= finalSnapshot.committedWords[idx - 1].endSeconds)
        }
        await session.close()
        let streamedEvents = await collector.value
        #expect(streamedEvents.count >= 4)
        await #expect(throws: BasaltError.self) { _ = try await session.feed(pcm16kMono: samples) }
        await #expect(throws: BasaltError.self) { _ = try await session.flush() }
    }

    @Test("Concurrent reset during in-flight feed bumps epoch immediately and discards stale epoch-1 output")
    func concurrentResetDiscardsStaleInFlightFeed() async throws {
        let driver = ScriptedStreamingASRDriver(feedSteps: [
            ScriptedStreamingASRDriver.FeedStep(
                hypothesis: StreamingASRHypothesis(
                    words: [StreamingWordTimestamp(word: "stale", startSeconds: 0.0, endSeconds: 0.30, isCommitted: true)],
                    speechProbability: 0.9
                ),
                holdUntilReleased: true
            ),
        ])
        let session = try StreamingASRSessionActor(config: StreamingASRConfig(language: "en"), driver: driver)
        let stream = await session.events()
        var iterator = stream.makeAsyncIterator()

        let inFlightFeed = Task { try await session.feed(pcm16kMono: makeSpeechSamples()) }
        await driver.waitUntilFeedEnteredHold(count: 1)

        let resetTask = Task { try await session.switchLanguage("de") }
        let firstStreamEvent = await iterator.next()
        if case .sessionReset(let epoch, let language, let reason) = firstStreamEvent {
            #expect(epoch == 2)
            #expect(language == "de")
            #expect(reason == .languageChanged)
        } else {
            Issue.record("expected immediate sessionReset event, got \(String(describing: firstStreamEvent))")
        }

        await driver.releaseOneFeed()
        let staleEvents = try await inFlightFeed.value
        _ = try await resetTask.value

        #expect(staleEvents.isEmpty)
        let snapshot = await session.snapshot
        #expect(snapshot.sessionEpoch == 2)
        #expect(snapshot.language == "de")
        #expect(snapshot.committedWords.isEmpty)
        #expect(snapshot.telemetry.chunksProcessed == 0)
        let maxConcurrent = await driver.maxConcurrentCalls
        #expect(maxConcurrent == 1)
        await session.close()
    }

    @Test("Cancelled or failing feed releases driver turn so subsequent feeds and flush proceed without deadlock")
    func cancellationAndDriverErrorReleaseTurnCleanly() async throws {
        let driver = ScriptedStreamingASRDriver(feedSteps: [
            ScriptedStreamingASRDriver.FeedStep(
                hypothesis: StreamingASRHypothesis(
                    words: [StreamingWordTimestamp(word: "aborted", startSeconds: 0.0, endSeconds: 0.2, isCommitted: true)],
                    speechProbability: 0.9
                ),
                holdUntilReleased: true
            ),
            ScriptedStreamingASRDriver.FeedStep(failureReason: "transient cpu decoder error"),
            ScriptedStreamingASRDriver.FeedStep(
                hypothesis: StreamingASRHypothesis(
                    words: [StreamingWordTimestamp(word: "recovered", startSeconds: 0.0, endSeconds: 0.3, isCommitted: true)],
                    speechProbability: 0.9
                )
            ),
        ])
        let session = try StreamingASRSessionActor(config: StreamingASRConfig(language: "en"), driver: driver)

        let cancelledTask = Task { try await session.feed(pcm16kMono: makeSpeechSamples()) }
        await driver.waitUntilFeedEnteredHold(count: 1)
        cancelledTask.cancel()
        await driver.releaseOneFeed()
        await #expect(throws: BasaltError.self) { _ = try await cancelledTask.value }
        await #expect(throws: BasaltError.self) { _ = try await session.feed(pcm16kMono: makeSpeechSamples()) }

        let recoveredEvents = try await session.feed(pcm16kMono: makeSpeechSamples())
        #expect(recoveredEvents.count == 1)
        let snapshot = await session.snapshot
        #expect(snapshot.committedWords.map(\.word) == ["recovered"])

        let flushEvents = try await session.flush()
        #expect(flushEvents.count == 1)
        await session.close()
    }
}

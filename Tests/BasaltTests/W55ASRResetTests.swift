import BasaltCore
import BasaltInference
import Testing

private actor ResetProbe: StreamingASREngineDriver {
    private(set) var operations = 0
    private var parked: CheckedContinuation<Void, Never>?
    private let ready = AsyncStream<Void>.makeStream()

    func feed(pcm16kMono samples: [Float]) async throws -> StreamingASRHypothesis {
        operations += 1
        return StreamingASRHypothesis(words: [], speechProbability: 0)
    }

    func flush() async throws -> StreamingASRHypothesis {
        operations += 1
        return StreamingASRHypothesis(words: [], isFinal: true)
    }

    func reset() async throws {}

    func reset(language: String, maxCPUThreads: Int) async throws {
        if language == "de" { throw BasaltError.inferenceError("driver reset failed") }
        if language == "fr" {
            await withCheckedContinuation { continuation in
                parked = continuation
                ready.continuation.finish()
            }
        }
    }

    func waitForReset() async {
        for await _ in ready.stream {}
    }

    func resume() {
        parked?.resume()
        parked = nil
    }
}

@Suite("Streaming ASR driver reset and transcript epochs (#1845)")
struct W55ASRResetTests {
    @Test("A failed reset prevents feeding and flushing stale driver state until recovery")
    func failedReset() async throws {
        let driver = ResetProbe()
        let session = try StreamingASRSessionActor(driver: driver)
        let audio = Array(repeating: Float.zero, count: 5_120)
        await #expect(throws: BasaltError.self) { try await session.switchLanguage("de") }
        await #expect(throws: BasaltError.self) { try await session.feed(pcm16kMono: audio, language: "de") }
        await #expect(throws: BasaltError.self) { try await session.flush() }
        #expect(await driver.operations == 0)
        #expect(await session.telemetry.chunksProcessed == 0)
        try await session.switchLanguage("en")
        try await session.feed(pcm16kMono: audio, language: "en")
        try await session.flush()
        #expect(await driver.operations == 2)
        await session.close()
    }

    @Test("An older reset completing after a new epoch cannot acknowledge the new language")
    func supersededReset() async throws {
        let driver = ResetProbe()
        let session = try StreamingASRSessionActor(driver: driver)
        var events = await session.events().makeAsyncIterator()
        let first = Task { try await session.switchLanguage("fr") }
        await driver.waitForReset()
        let second = Task { try await session.switchLanguage("en") }
        _ = await events.next()
        let invalidation = await events.next()
        await driver.resume()
        await #expect(throws: BasaltError.self) { try await first.value }
        let applied = try await second.value
        #expect(invalidation == applied)
        try await session.flush()
        #expect(await driver.operations == 1)
        await session.close()
    }
}

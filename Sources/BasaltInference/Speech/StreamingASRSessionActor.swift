import BasaltCore
import Foundation

public protocol StreamingASREngineDriver: Sendable {
    func feed(pcm16kMono samples: [Float]) async throws -> StreamingASRHypothesis
    func flush() async throws -> StreamingASRHypothesis
    func reset() async throws
    func reset(language: String, maxCPUThreads: Int) async throws
}

public extension StreamingASREngineDriver {
    func reset(language: String, maxCPUThreads: Int) async throws {
        try await reset()
    }
}

public actor StreamingASRSessionActor {
    private enum WaiterSlot {
        case pendingRegistration
        case waiting(CheckedContinuation<Bool, Never>)
    }

    private let driver: any StreamingASREngineDriver
    private let nowSeconds: @Sendable () -> Double
    private var reducer: StreamingASRTranscriptReducer
    private var isClosed = false
    private var isDriverBusy = false
    private var driverNeedsReset = false
    private var nextWaiterID: UInt64 = 0
    private var waiterOrder: [UInt64] = []
    private var waiters: [UInt64: WaiterSlot] = [:]
    private var nextSubscriberID: UInt64 = 0
    private var subscribers: [UInt64: AsyncStream<StreamingASREvent>.Continuation] = [:]

    public var config: StreamingASRConfig { reducer.config }
    public var sessionEpoch: UInt64 { reducer.sessionEpoch }
    public var snapshot: StreamingASRTranscriptSnapshot { reducer.snapshot }
    public var telemetry: StreamingASRTelemetry { reducer.telemetry }

    public init(
        config: StreamingASRConfig = StreamingASRConfig(),
        driver: any StreamingASREngineDriver,
        clock: (@Sendable () -> Double)? = nil
    ) throws(BasaltError) {
        self.reducer = try StreamingASRTranscriptReducer(config: config)
        self.driver = driver
        if let clock {
            self.nowSeconds = clock
        } else {
            let origin = ContinuousClock.now
            self.nowSeconds = { (ContinuousClock.now - origin) / .seconds(1) }
        }
    }

    public func events(
        bufferingPolicy: AsyncStream<StreamingASREvent>.Continuation.BufferingPolicy = .unbounded
    ) -> AsyncStream<StreamingASREvent> {
        let subscriberID = nextSubscriberID
        nextSubscriberID &+= 1
        let (stream, continuation) = AsyncStream<StreamingASREvent>.makeStream(bufferingPolicy: bufferingPolicy)
        if isClosed {
            continuation.finish()
            return stream
        }
        subscribers[subscriberID] = continuation
        continuation.onTermination = { [weak self] _ in
            guard let self else { return }
            Task { await self.removeSubscriber(id: subscriberID) }
        }
        return stream
    }

    @discardableResult
    public func feed(
        pcm16kMono samples: [Float],
        sampleRateHz: Int = StreamingASRAudioFormat.requiredSampleRateHz,
        channels: Int = StreamingASRAudioFormat.requiredChannels,
        language: String? = nil
    ) async throws(BasaltError) -> [StreamingASREvent] {
        guard !Task.isCancelled else { throw .cancelled }
        guard !isClosed else { throw .inferenceError("streaming ASR session is closed") }
        let chunk = try StreamingASRAudioChunk(
            samples: samples,
            sampleRateHz: sampleRateHz,
            channels: channels
        )
        try reducer.validateSessionLanguage(language)
        let capturedEpoch = reducer.sessionEpoch
        try await acquireDriverTurn()
        defer { releaseDriverTurn() }
        guard !Task.isCancelled else { throw .cancelled }
        guard !isClosed, reducer.sessionEpoch == capturedEpoch else { return [] }
        try requireReadyDriver()
        let started = nowSeconds()
        let hypothesis = try await invokeDriverFeed(chunk.samples)
        let wallSeconds = max(0, nowSeconds() - started)
        guard !Task.isCancelled else { throw .cancelled }
        guard !isClosed, reducer.sessionEpoch == capturedEpoch else { return [] }
        let vad = hypothesis.speechProbability ?? SileroVADScorer.score(chunk.samples, sampleRate: chunk.sampleRateHz)
        let emitted = reducer.ingest(
            hypothesis: hypothesis,
            audioDurationSeconds: chunk.durationSeconds,
            wallDurationSeconds: wallSeconds,
            vadProbability: vad
        )
        broadcast(emitted)
        return emitted
    }

    @discardableResult
    public func flush() async throws(BasaltError) -> [StreamingASREvent] {
        guard !Task.isCancelled else { throw .cancelled }
        guard !isClosed else { throw .inferenceError("streaming ASR session is closed") }
        let capturedEpoch = reducer.sessionEpoch
        try await acquireDriverTurn()
        defer { releaseDriverTurn() }
        guard !Task.isCancelled else { throw .cancelled }
        guard !isClosed, reducer.sessionEpoch == capturedEpoch else { return [] }
        try requireReadyDriver()
        let started = nowSeconds()
        let hypothesis = try await invokeDriverFlush()
        let wallSeconds = max(0, nowSeconds() - started)
        guard !Task.isCancelled else { throw .cancelled }
        guard !isClosed, reducer.sessionEpoch == capturedEpoch else { return [] }
        let emitted = reducer.flush(hypothesis: hypothesis, wallDurationSeconds: wallSeconds)
        broadcast(emitted)
        return emitted
    }

    @discardableResult
    public func switchLanguage(_ newLanguage: String) async throws(BasaltError) -> StreamingASREvent {
        try await reset(language: newLanguage, reason: .languageChanged)
    }

    @discardableResult
    public func reset(
        language: String? = nil,
        reason: StreamingASRResetReason? = nil
    ) async throws(BasaltError) -> StreamingASREvent {
        guard !isClosed else { throw .inferenceError("streaming ASR session is closed") }
        let resolvedReason = try resolveResetReason(language: language, explicit: reason)
        let resetEvent = try reducer.reset(language: language, reason: resolvedReason)
        let targetEpoch = reducer.sessionEpoch
        let targetLanguage = reducer.config.language
        let targetThreads = reducer.config.maxCPUThreads
        driverNeedsReset = true
        broadcast([resetEvent])
        try await withTaskCancellationShield { () async throws(BasaltError) in
            await acquireDriverTurnShielded()
            defer { releaseDriverTurn() }
            guard !isClosed, reducer.sessionEpoch == targetEpoch else { throw .cancelled }
            try await invokeDriverReset(language: targetLanguage, maxCPUThreads: targetThreads)
            guard !isClosed, reducer.sessionEpoch == targetEpoch else { throw .cancelled }
            driverNeedsReset = false
        }
        return resetEvent
    }

    public func close() async {
        guard !isClosed else { return }
        isClosed = true
        let activeSubscribers = subscribers
        subscribers.removeAll()
        for continuation in activeSubscribers.values {
            continuation.finish()
        }
        await withTaskCancellationShield {
            await acquireDriverTurnShielded()
            defer { releaseDriverTurn() }
            try? await driver.reset()
        }
    }
}

extension StreamingASRSessionActor {
    private func requireReadyDriver() throws(BasaltError) {
        guard !driverNeedsReset else {
            throw .inferenceError("streaming ASR requires a successful reset before processing audio")
        }
    }

    private func resolveResetReason(
        language: String?,
        explicit: StreamingASRResetReason?
    ) throws(BasaltError) -> StreamingASRResetReason {
        if let explicit { return explicit }
        guard let language else { return .manual }
        let normalized = try StreamingASRConfig.validatedLanguageCode(language)
        return normalized == reducer.config.language ? .manual : .languageChanged
    }

    private func removeSubscriber(id: UInt64) {
        subscribers.removeValue(forKey: id)
    }

    private func broadcast(_ emitted: [StreamingASREvent]) {
        guard !emitted.isEmpty, !subscribers.isEmpty else { return }
        for event in emitted {
            for continuation in subscribers.values {
                continuation.yield(event)
            }
        }
    }

    private func acquireDriverTurn() async throws(BasaltError) {
        guard !Task.isCancelled else { throw .cancelled }
        if !isDriverBusy {
            isDriverBusy = true
            return
        }
        let waiterID = nextWaiterID
        nextWaiterID &+= 1
        waiters[waiterID] = .pendingRegistration
        let acquired = await withTaskCancellationHandler {
            await withCheckedContinuation { (continuation: CheckedContinuation<Bool, Never>) in
                guard let slot = waiters[waiterID], case .pendingRegistration = slot, !Task.isCancelled else {
                    waiters.removeValue(forKey: waiterID)
                    continuation.resume(returning: false)
                    return
                }
                if !isDriverBusy {
                    waiters.removeValue(forKey: waiterID)
                    isDriverBusy = true
                    continuation.resume(returning: true)
                    return
                }
                waiterOrder.append(waiterID)
                waiters[waiterID] = .waiting(continuation)
            }
        } onCancel: {
            Task { await self.cancelWaiter(id: waiterID) }
        }
        if acquired {
            if Task.isCancelled {
                releaseDriverTurn()
                throw .cancelled
            }
            return
        }
        throw .cancelled
    }

    private func acquireDriverTurnShielded() async {
        if !isDriverBusy {
            isDriverBusy = true
            return
        }
        let waiterID = nextWaiterID
        nextWaiterID &+= 1
        waiters[waiterID] = .pendingRegistration
        _ = await withCheckedContinuation { (continuation: CheckedContinuation<Bool, Never>) in
            if !isDriverBusy {
                waiters.removeValue(forKey: waiterID)
                isDriverBusy = true
                continuation.resume(returning: true)
                return
            }
            waiterOrder.append(waiterID)
            waiters[waiterID] = .waiting(continuation)
        }
    }

    private func releaseDriverTurn() {
        while !waiterOrder.isEmpty {
            let id = waiterOrder.removeFirst()
            if let slot = waiters.removeValue(forKey: id), case .waiting(let continuation) = slot {
                continuation.resume(returning: true)
                return
            }
        }
        isDriverBusy = false
    }

    private func cancelWaiter(id: UInt64) {
        guard let slot = waiters.removeValue(forKey: id) else { return }
        waiterOrder.removeAll { $0 == id }
        if case .waiting(let continuation) = slot {
            continuation.resume(returning: false)
        }
    }

    private func invokeDriverFeed(_ samples: [Float]) async throws(BasaltError) -> StreamingASRHypothesis {
        do {
            return try await driver.feed(pcm16kMono: samples)
        } catch let error as BasaltError {
            throw error
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .inferenceError("streaming ASR feed failed: \(error.localizedDescription)")
        }
    }

    private func invokeDriverFlush() async throws(BasaltError) -> StreamingASRHypothesis {
        do {
            return try await driver.flush()
        } catch let error as BasaltError {
            throw error
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .inferenceError("streaming ASR flush failed: \(error.localizedDescription)")
        }
    }

    private func invokeDriverReset(language: String, maxCPUThreads: Int) async throws(BasaltError) {
        do {
            try await driver.reset(language: language, maxCPUThreads: maxCPUThreads)
        } catch let error as BasaltError {
            throw error
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .inferenceError("streaming ASR reset failed: \(error.localizedDescription)")
        }
    }
}

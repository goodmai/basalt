import Foundation
import Synchronization

public struct PlayStrategyHTTPResponse: Sendable, Equatable {
    public let statusCode: Int
    public let headers: [String: String]
    public let body: Data

    public init(statusCode: Int, headers: [String: String] = [:], body: Data = Data()) {
        self.statusCode = statusCode
        self.headers = headers
        self.body = body
    }
}

public protocol PlayStrategyHTTPTransport: Sendable {
    func data(for request: URLRequest) async throws -> PlayStrategyHTTPResponse
    func lineStream(for request: URLRequest) async throws -> (
        statusCode: Int,
        headers: [String: String],
        lines: AsyncThrowingStream<String, Error>
    )
}

public struct URLSessionPlayStrategyTransport: PlayStrategyHTTPTransport {
    private struct PumpArgs: Sendable {
        let session: URLSession
        let request: URLRequest
        let maxLineBytes: Int
    }

    private let session: URLSession
    private let maxLineBytes: Int

    public init(
        session: URLSession = URLSession(configuration: .ephemeral),
        maxLineBytes: Int = 1_048_576
    ) {
        self.session = session
        self.maxLineBytes = max(4096, maxLineBytes)
    }

    public func data(for request: URLRequest) async throws -> PlayStrategyHTTPResponse {
        let (data, response) = try await session.data(for: request)
        let http = response as? HTTPURLResponse
        return PlayStrategyHTTPResponse(
            statusCode: http?.statusCode ?? 0,
            headers: Self.normalizeHeaders(http),
            body: data
        )
    }

    public func lineStream(for request: URLRequest) async throws -> (
        statusCode: Int,
        headers: [String: String],
        lines: AsyncThrowingStream<String, Error>
    ) {
        let args = PumpArgs(session: session, request: request, maxLineBytes: maxLineBytes)
        let (stream, continuation) = AsyncThrowingStream<String, Error>.makeStream()
        let taskHolder = Mutex<(task: Task<Void, Never>?, cancelled: Bool)>((nil, false))
        return try await withTaskCancellationHandler {
            let (status, headers) = try await withCheckedThrowingContinuation {
                (headerCont: CheckedContinuation<(Int, [String: String]), Error>) in
                let task = Task {
                    await Self.pumpBytes(
                        args: args,
                        headerContinuation: headerCont,
                        streamContinuation: continuation
                    )
                }
                let alreadyCancelled = taskHolder.withLock { state in
                    state.task = task
                    return state.cancelled
                }
                if alreadyCancelled || Task.isCancelled { task.cancel() }
                continuation.onTermination = { _ in task.cancel() }
            }
            return (status, headers, stream)
        } onCancel: {
            taskHolder.withLock { state in
                state.cancelled = true
                state.task?.cancel()
            }
        }
    }

    private static func pumpBytes(
        args: PumpArgs,
        headerContinuation: CheckedContinuation<(Int, [String: String]), Error>,
        streamContinuation: AsyncThrowingStream<String, Error>.Continuation
    ) async {
        var resumedHeader = false
        do {
            let (bytes, response) = try await args.session.bytes(for: args.request)
            let http = response as? HTTPURLResponse
            let status = http?.statusCode ?? 0
            let headers = normalizeHeaders(http)
            resumedHeader = true
            headerContinuation.resume(returning: (status, headers))
            try await readNDJSONLines(
                bytes: bytes, maxLineBytes: args.maxLineBytes, streamContinuation: streamContinuation
            )
            streamContinuation.finish()
        } catch {
            if !resumedHeader {
                headerContinuation.resume(throwing: error)
                streamContinuation.finish()
            } else {
                streamContinuation.finish(throwing: error)
            }
        }
    }

    private static func readNDJSONLines(
        bytes: URLSession.AsyncBytes,
        maxLineBytes: Int,
        streamContinuation: AsyncThrowingStream<String, Error>.Continuation
    ) async throws {
        var buffer = Data()
        for try await byte in bytes {
            if Task.isCancelled { break }
            if byte == 0x0A {
                let line = String(decoding: buffer, as: UTF8.self)
                buffer.removeAll(keepingCapacity: true)
                streamContinuation.yield(line)
            } else if byte != 0x0D {
                guard buffer.count < maxLineBytes else {
                    throw PlayStrategyBotError.malformedNDJSON("NDJSON line exceeded \(maxLineBytes) bytes")
                }
                buffer.append(byte)
            }
        }
        if !buffer.isEmpty {
            streamContinuation.yield(String(decoding: buffer, as: UTF8.self))
        }
    }

    private static func normalizeHeaders(_ http: HTTPURLResponse?) -> [String: String] {
        guard let fields = http?.allHeaderFields else { return [:] }
        var out: [String: String] = [:]
        for (key, value) in fields {
            out[String(describing: key).lowercased()] = String(describing: value)
        }
        return out
    }
}

public struct PlayStrategyBackoffPolicy: Sendable, Equatable {
    public let baseDelaySeconds: Double
    public let maxDelaySeconds: Double
    public let defaultRateLimitSeconds: Int
    public let maxRetries: Int

    public init(
        baseDelaySeconds: Double = 1.0,
        maxDelaySeconds: Double = 60.0,
        defaultRateLimitSeconds: Int = 60,
        maxRetries: Int = 4
    ) {
        self.baseDelaySeconds = max(0.01, baseDelaySeconds)
        self.maxDelaySeconds = max(self.baseDelaySeconds, maxDelaySeconds)
        self.defaultRateLimitSeconds = max(1, defaultRateLimitSeconds)
        self.maxRetries = max(0, maxRetries)
    }

    public func retryAfterSeconds(headers: [String: String]) -> Int {
        for (key, value) in headers where key.lowercased() == "retry-after" {
            let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
            if let sec = Int(trimmed), sec > 0 { return sec }
        }
        return defaultRateLimitSeconds
    }

    public func reconnectDelay(attempt: Int) -> Duration {
        let clampedAttempt = min(10, max(0, attempt))
        let secs = min(maxDelaySeconds, baseDelaySeconds * pow(2.0, Double(clampedAttempt)))
        return .milliseconds(Int((secs * 1000.0).rounded()))
    }
}

public struct PlayStrategyChallengeCreateRequest: Sendable, Equatable {
    public let rated: Bool
    public let clockLimitSeconds: Int
    public let clockIncrementSeconds: Int
    public let variant: PlayStrategyVariantKey
    public let color: String

    public init(
        rated: Bool = false,
        clockLimitSeconds: Int = 180,
        clockIncrementSeconds: Int = 2,
        variant: PlayStrategyVariantKey = .international,
        color: String = "random"
    ) {
        self.rated = rated
        self.clockLimitSeconds = max(10, clockLimitSeconds)
        self.clockIncrementSeconds = max(0, clockIncrementSeconds)
        self.variant = variant
        self.color = color
    }

    func formEncodedBody() -> Data {
        let fields = [
            "rated=\(rated ? "true" : "false")",
            "clock.limit=\(clockLimitSeconds)",
            "clock.increment=\(clockIncrementSeconds)",
            "clock.byoyomi=0",
            "clock.periods=0",
            "clock.delay=0",
            "variant=\(variant.apiVariantKey)",
            "color=\(color)",
        ]
        return Data(fields.joined(separator: "&").utf8)
    }
}

public actor PlayStrategyBotClient {
    public let baseURL: URL
    private let token: String
    private let transport: any PlayStrategyHTTPTransport
    private let sleep: @Sendable (Duration) async throws -> Void
    private let backoff: PlayStrategyBackoffPolicy

    public init(
        baseURLString: String = "https://playstrategy.org",
        token: String,
        transport: any PlayStrategyHTTPTransport = URLSessionPlayStrategyTransport(),
        backoff: PlayStrategyBackoffPolicy = PlayStrategyBackoffPolicy(),
        sleep: @escaping @Sendable (Duration) async throws -> Void = { try await Task.sleep(for: $0) }
    ) throws(PlayStrategyBotError) {
        let trimmedToken = token.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedToken.isEmpty else { throw .token(.emptyToken) }
        guard let url = URL(string: baseURLString), let scheme = url.scheme,
              scheme == "https" || scheme == "http"
        else {
            throw .invalidBaseURL(baseURLString)
        }
        self.baseURL = url
        self.token = trimmedToken
        self.transport = transport
        self.backoff = backoff
        self.sleep = sleep
    }

    public func fetchAccountProfile() async throws -> PlayStrategyAccountProfile {
        let request = makeRequest(path: "/api/account", method: "GET", accept: "application/json")
        let response = try await performDataWithRetry(request)
        do {
            return try JSONDecoder().decode(PlayStrategyAccountProfile.self, from: response.body)
        } catch {
            throw PlayStrategyBotError.malformedNDJSON(redact("\(error.localizedDescription)"))
        }
    }

    public func verifyBotAccount() async throws -> PlayStrategyAccountProfile {
        let profile = try await fetchAccountProfile()
        guard profile.isBot else {
            throw PlayStrategyBotError.notABotAccount(username: profile.username, title: profile.title)
        }
        return profile
    }

    public func upgradeToBotAccount() async throws {
        let request = makeRequest(path: "/api/bot/account/upgrade", method: "POST", accept: "application/json")
        _ = try await performDataWithRetry(request)
    }

    public func ongoingGames() async throws -> [PlayStrategyGameSummary] {
        let request = makeRequest(path: "/api/account/playing", method: "GET", accept: "application/json")
        let response = try await performDataWithRetry(request)
        do {
            let decoded = try JSONDecoder().decode(PlayStrategyNowPlayingResponse.self, from: response.body)
            return decoded.nowPlaying
        } catch {
            throw PlayStrategyBotError.malformedNDJSON(redact("\(error.localizedDescription)"))
        }
    }

    public func onlineBots(limit: Int = 50) async throws -> [PlayStrategyOnlineBotUser] {
        let nb = max(1, min(100, limit))
        let request = makeRequest(path: "/api/bot/online?nb=\(nb)", method: "GET", accept: "application/x-ndjson")
        let response = try await performDataWithRetry(request)
        let raw = String(decoding: response.body, as: UTF8.self)
        var bots: [PlayStrategyOnlineBotUser] = []
        for line in raw.split(separator: "\n") {
            if let bot = try PlayStrategyNDJSONParser.decodeOnlineBot(line: String(line)) {
                bots.append(bot)
            }
        }
        return bots
    }

    public func streamEvents() -> AsyncThrowingStream<PlayStrategyStreamEvent, Error> {
        let request = makeRequest(path: "/api/stream/event", method: "GET", accept: "application/x-ndjson")
        return AsyncThrowingStream { continuation in
            let task = Task {
                await self.pumpNDJSONStream(
                    request: request,
                    decode: { try? PlayStrategyNDJSONParser.decodeStreamEvent(line: $0) },
                    isTerminal: { _ in false },
                    continuation: continuation
                )
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public func streamGame(gameId: String) -> AsyncThrowingStream<PlayStrategyGameStreamEvent, Error> {
        let safeGame = encodePathSegment(gameId)
        let request = makeRequest(
            path: "/api/bot/game/stream/\(safeGame)",
            method: "GET",
            accept: "application/x-ndjson"
        )
        return AsyncThrowingStream { continuation in
            let task = Task {
                await self.pumpNDJSONStream(
                    request: request,
                    decode: { try? PlayStrategyNDJSONParser.decodeGameEvent(line: $0) },
                    isTerminal: { Self.isTerminalGameEvent($0) },
                    continuation: continuation
                )
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

extension PlayStrategyBotClient {
    public func acceptChallenge(id: String) async throws {
        let safeId = encodePathSegment(id)
        let request = makeRequest(path: "/api/challenge/\(safeId)/accept", method: "POST", accept: "application/json")
        _ = try await performDataWithRetry(request)
    }

    public func declineChallenge(id: String, reason: String = "generic") async throws {
        let safeId = encodePathSegment(id)
        let body = Data("reason=\(encodeFormValue(reason))".utf8)
        let request = makeRequest(
            path: "/api/challenge/\(safeId)/decline",
            method: "POST",
            accept: "application/json",
            contentType: "application/x-www-form-urlencoded",
            body: body
        )
        _ = try await performDataWithRetry(request)
    }

    public func createChallenge(
        username: String,
        options: PlayStrategyChallengeCreateRequest = PlayStrategyChallengeCreateRequest()
    ) async throws -> PlayStrategyCreatedChallenge {
        let safeUser = encodePathSegment(username)
        let request = makeRequest(
            path: "/api/challenge/\(safeUser)",
            method: "POST",
            accept: "application/json",
            contentType: "application/x-www-form-urlencoded",
            body: options.formEncodedBody()
        )
        let response = try await performDataWithRetry(request)
        do {
            return try JSONDecoder().decode(PlayStrategyCreatedChallenge.self, from: response.body)
        } catch {
            throw PlayStrategyBotError.malformedNDJSON(redact("\(error.localizedDescription)"))
        }
    }

    public func cancelChallenge(id: String) async throws {
        let safeId = encodePathSegment(id)
        let request = makeRequest(path: "/api/challenge/\(safeId)/cancel", method: "POST", accept: "application/json")
        _ = try await performDataWithRetry(request)
    }

    public func submitMove(gameId: String, move: String, offeringDraw: Bool? = nil) async throws {
        let safeGame = encodePathSegment(gameId)
        let safeMove = encodePathSegment(move)
        let query: String
        if let offeringDraw {
            query = "?offeringDraw=\(offeringDraw ? "true" : "false")"
        } else {
            query = ""
        }
        let request = makeRequest(
            path: "/api/bot/game/\(safeGame)/move/\(safeMove)\(query)",
            method: "POST",
            accept: "application/json"
        )
        _ = try await performDataWithRetry(request)
    }

    public func resignGame(gameId: String) async throws {
        let safeGame = encodePathSegment(gameId)
        let request = makeRequest(path: "/api/bot/game/\(safeGame)/resign", method: "POST", accept: "application/json")
        _ = try await performDataWithRetry(request)
    }

    public func abortGame(gameId: String) async throws {
        let safeGame = encodePathSegment(gameId)
        let request = makeRequest(path: "/api/bot/game/\(safeGame)/abort", method: "POST", accept: "application/json")
        _ = try await performDataWithRetry(request)
    }

    public func sendChat(gameId: String, room: String = "player", text: String) async throws {
        let safeGame = encodePathSegment(gameId)
        let body = Data("room=\(encodeFormValue(room))&text=\(encodeFormValue(text))".utf8)
        let request = makeRequest(
            path: "/api/bot/game/\(safeGame)/chat",
            method: "POST",
            accept: "application/json",
            contentType: "application/x-www-form-urlencoded",
            body: body
        )
        _ = try await performDataWithRetry(request)
    }
}

extension PlayStrategyBotClient {
    private enum StreamStatusAction {
        case proceed
        case retry
    }

    private func pumpNDJSONStream<Event: Sendable>(
        request: URLRequest,
        decode: @Sendable (String) -> Event?,
        isTerminal: @Sendable (Event) -> Bool,
        continuation: AsyncThrowingStream<Event, Error>.Continuation
    ) async {
        var attempt = 0
        var reachedTerminal = false
        while !Task.isCancelled && !reachedTerminal {
            do {
                let (status, headers, lines) = try await transport.lineStream(for: request)
                if try await handleStreamStatus(status: status, headers: headers, attempt: &attempt) == .retry {
                    continue
                }
                var receivedAnyEvent = false
                for try await line in lines {
                    if Task.isCancelled { break }
                    if let event = decode(line) {
                        receivedAnyEvent = true
                        continuation.yield(event)
                        if isTerminal(event) {
                            reachedTerminal = true
                            break
                        }
                    }
                }
                if receivedAnyEvent { attempt = 0 }
                if reachedTerminal || Task.isCancelled || attempt >= backoff.maxRetries { break }
                attempt += 1
                try await sleep(backoff.reconnectDelay(attempt: attempt - 1))
            } catch {
                guard let retryDelay = classifyStreamError(error, attempt: &attempt) else {
                    continuation.finish(throwing: sanitizeError(error))
                    return
                }
                try? await sleep(retryDelay)
            }
        }
        continuation.finish()
    }

    private func classifyStreamError(_ error: Error, attempt: inout Int) -> Duration? {
        if error is CancellationError { return nil }
        if let botErr = error as? PlayStrategyBotError,
           case .httpStatus(let code, _) = botErr,
           (400 ... 499).contains(code), code != 429
        {
            return nil
        }
        guard attempt < backoff.maxRetries else { return nil }
        attempt += 1
        return backoff.reconnectDelay(attempt: attempt - 1)
    }

    private func sanitizeError(_ error: Error) -> Error {
        if error is CancellationError { return error }
        if let botErr = error as? PlayStrategyBotError { return botErr }
        return PlayStrategyBotError.transportFailure(redact("\(error.localizedDescription)"))
    }

    private func handleStreamStatus(
        status: Int,
        headers: [String: String],
        attempt: inout Int
    ) async throws -> StreamStatusAction {
        if (200 ... 299).contains(status) { return .proceed }
        if status == 429 {
            let sec = backoff.retryAfterSeconds(headers: headers)
            guard attempt < backoff.maxRetries else {
                throw PlayStrategyBotError.rateLimited(retryAfterSeconds: sec)
            }
            attempt += 1
            try await sleep(.seconds(sec))
            return .retry
        }
        throw PlayStrategyBotError.httpStatus(statusCode: status, message: "stream rejected with status \(status)")
    }

    private static func isTerminalGameEvent(_ event: PlayStrategyGameStreamEvent) -> Bool {
        switch event {
        case .gameFull(let full): return !full.state.isOngoing
        case .gameState(let state): return !state.isOngoing
        case .chatLine, .opponentGone, .unknown: return false
        }
    }
}

extension PlayStrategyBotClient {
    private func performDataWithRetry(_ request: URLRequest) async throws -> PlayStrategyHTTPResponse {
        var attempt = 0
        while true {
            try Task.checkCancellation()
            let response: PlayStrategyHTTPResponse
            do {
                response = try await transport.data(for: request)
            } catch {
                if attempt < backoff.maxRetries {
                    attempt += 1
                    try await sleep(backoff.reconnectDelay(attempt: attempt - 1))
                    continue
                }
                throw PlayStrategyBotError.transportFailure(redact("\(error.localizedDescription)"))
            }
            if (200 ... 299).contains(response.statusCode) { return response }
            if response.statusCode == 429 {
                let sec = backoff.retryAfterSeconds(headers: response.headers)
                guard attempt < backoff.maxRetries else {
                    throw PlayStrategyBotError.rateLimited(retryAfterSeconds: sec)
                }
                attempt += 1
                try await sleep(.seconds(sec))
                continue
            }
            if response.statusCode >= 500, attempt < backoff.maxRetries {
                attempt += 1
                try await sleep(backoff.reconnectDelay(attempt: attempt - 1))
                continue
            }
            let bodyText = redact(String(decoding: response.body.prefix(512), as: UTF8.self))
            throw PlayStrategyBotError.httpStatus(statusCode: response.statusCode, message: bodyText)
        }
    }

    private func makeRequest(
        path: String,
        method: String,
        accept: String,
        contentType: String? = nil,
        body: Data? = nil
    ) -> URLRequest {
        let url = URL(string: path, relativeTo: baseURL)?.absoluteURL ?? baseURL
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        request.setValue(accept, forHTTPHeaderField: "Accept")
        if let contentType {
            request.setValue(contentType, forHTTPHeaderField: "Content-Type")
        }
        request.httpBody = body
        return request
    }

    private func encodePathSegment(_ raw: String) -> String {
        var allowed = CharacterSet.urlPathAllowed
        allowed.remove(charactersIn: "/?&#")
        return raw.addingPercentEncoding(withAllowedCharacters: allowed) ?? raw
    }

    private func encodeFormValue(_ raw: String) -> String {
        var allowed = CharacterSet.urlQueryAllowed
        allowed.remove(charactersIn: "&=+?")
        return raw.addingPercentEncoding(withAllowedCharacters: allowed) ?? raw
    }

    private func redact(_ text: String) -> String {
        PlayStrategySecretRedactor.redact(text, token: token)
    }
}

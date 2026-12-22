import BasaltCore
import Foundation

package struct LocalStudioScope: Equatable, Sendable {
    let base: URL
    let epoch: Int
    let account: String
}

extension EngineSupervisor {
    package func localStudioScope(for desired: EngineState) -> LocalStudioScope? {
        guard state == desired else { return nil }
        return localStudio?.scope
    }

    package var localStudio: LocalStudioClient? {
        guard case .ready = state.phase, let endpoint else { return nil }
        return LocalStudioClient(endpoint: endpoint, epoch: state.epoch)
    }
}

package struct LocalStudioClient: Sendable {
    package let scope: LocalStudioScope
    private let endpoint: EngineEndpoint
    private let session: URLSession

    init?(endpoint: EngineEndpoint, epoch: Int, session: URLSession = .engine) {
        guard let token = endpoint.localAdminToken else { return nil }
        self.endpoint = endpoint
        self.session = session
        self.scope = LocalStudioScope(
            base: endpoint.base, epoch: epoch, account: CanonicalManifestDigest.sha256Hex(of: Data(token.utf8))
        )
    }

    package static func handler(
        resolve: @escaping @Sendable () async -> LocalStudioClient?
    ) -> @Sendable (LocalStudioEffect) -> EffectRun<LocalStudioAction> {
        { effect in
            let id = "studio.local"
            switch effect {
            case .cancel: return .cancel(id: id)
            case .perform(let scope, let generation, let command):
                return .run(id: id) { send in
                    guard let client = await resolve(), client.scope == scope else {
                        await send(.response(generation, .expired))
                        return
                    }
                    do {
                        try Task.checkCancellation()
                        try await client.perform(command) { reply in
                            guard await resolve()?.scope == scope else { throw LocalStudioProblem.access }
                            try Task.checkCancellation()
                            await send(.response(generation, reply))
                        }
                    } catch {
                        let current = await resolve()?.scope
                        guard !Task.isCancelled else { return }
                        let problem = error as? LocalStudioProblem ?? .unavailable
                        await send(.response(generation, current == scope ? .failure(problem) : .expired))
                    }
                }
            }
        }
    }

    private struct Validation: Decodable {
        let valid: Bool
        let normalizedCorpus: CorpusSourceMix
        let warnings: [String]
    }

    private func perform(
        _ command: LocalStudioCommand,
        receive: @Sendable (LocalStudioReply) async throws -> Void
    ) async throws {
        let request = try request(for: command)
        let (bytes, response) = try await session.bytes(for: request, delegate: NoRedirects())
        let task = bytes.task
        defer { task.cancel() }
        try Self.check(response, for: request)
        try await withTaskCancellationHandler {
            if case .events(let job) = command {
                try await stream(bytes, after: job, receive: receive)
                return
            }
            var body = Data()
            for try await byte in bytes {
                guard body.count < Self.limit else { throw LocalStudioProblem.malformed }
                body.append(byte)
            }
            try Task.checkCancellation()
            try await receive(Self.reply(command, data: body))
        } onCancel: { task.cancel() }
    }

    private static func reply(_ command: LocalStudioCommand, data: Data) throws(LocalStudioProblem) -> LocalStudioReply {
        let decoder = JSONDecoder()
        do {
            switch command {
            case .inspect:
                return .inspected(try decoder.decode(StudioInspection.self, from: data))
            case .validate:
                let response = try decoder.decode(Validation.self, from: data)
                guard response.valid, response.warnings.isEmpty else { return .failure(.invalid) }
                return .validated(response.normalizedCorpus)
            case .start, .stop, .status:
                return .snapshot(try decoder.decode(StudioJobSnapshot.self, from: data))
            case .events: throw LocalStudioProblem.malformed
            }
        } catch { throw .malformed }
    }

    private func stream(
        _ bytes: URLSession.AsyncBytes,
        after job: StudioJobSnapshot,
        receive: @Sendable (LocalStudioReply) async throws -> Void
    ) async throws {
        var current = job
        var parser = LocalStudioFrames()
        for try await byte in bytes {
            guard let next = try parser.push(byte) else { continue }
            try Task.checkCancellation()
            guard next.follows(current), next.sequence > current.sequence else { throw LocalStudioProblem.malformed }
            try await receive(.snapshot(next))
            if next.phase.isTerminal { return }
            current = next
        }
        throw LocalStudioProblem.unavailable
    }

    static let limit = 256 * 1024
}

private extension LocalStudioCommand {
    var timeout: TimeInterval {
        switch self {
        case .events: 7 * 24 * 3600
        case .inspect, .start: 300
        case .stop: 120
        case .status, .validate: 30
        }
    }
}

extension LocalStudioClient {
    func request(for command: LocalStudioCommand) throws -> URLRequest {
        let root = "admin/api/studio"
        let encoder = JSONEncoder()
        var request: URLRequest
        var mime = "application/json"
        switch command {
        case .inspect(let recipe):
            request = endpoint.request("\(root)/inspect", method: "POST", body: try encoder.encode(recipe))
        case .validate(let corpus):
            request = endpoint.request("\(root)/validate", method: "POST", body: try encoder.encode(["corpus": corpus]))
        case .start(let start):
            guard isCanonicalStudioUUID(start.sessionID), isCanonicalStudioUUID(start.requestID) else {
                throw LocalStudioProblem.invalid
            }
            request = endpoint.request("\(root)/jobs", method: "POST", body: try encoder.encode(start))
        case .events(let job), .status(let job), .stop(let job):
            guard job.sound else { throw LocalStudioProblem.invalid }
            let path = "\(root)/jobs/\(job.jobID)"
            if case .stop = command {
                request = endpoint.request("\(path)/cancel", method: "POST", body: Data("{}".utf8))
            } else {
                if case .events = command { mime = "text/event-stream" }
                request = endpoint.request(mime == "text/event-stream" ? "\(path)/events" : path)
                request.url = request.url?.appending(queryItems: [URLQueryItem(name: "after", value: String(job.sequence))])
            }
        }
        request.timeoutInterval = command.timeout
        request.cachePolicy = .reloadIgnoringLocalCacheData
        request.setValue("no-store", forHTTPHeaderField: "Cache-Control")
        request.setValue(mime, forHTTPHeaderField: "Accept")
        return request
    }

    static func check(_ response: URLResponse, for request: URLRequest) throws(LocalStudioProblem) {
        guard let http = response as? HTTPURLResponse else { throw .malformed }
        switch http.statusCode {
        case 200, 202: break
        case 400, 413, 422: throw .invalid
        case 401, 403: throw .access
        case 404, 410: throw .missing
        case 409: throw .conflict
        case 429: throw .exhausted
        default: throw .unavailable
        }
        guard response.url == request.url, response.mimeType == request.value(forHTTPHeaderField: "Accept") else {
            throw .malformed
        }
    }
}

struct LocalStudioFrames {
    private var line = [UInt8]()
    private var bytes = 0
    private var afterCR = false
    private var id: Int?
    private var parser = SSEParser()

    mutating func push(_ byte: UInt8) throws(LocalStudioProblem) -> StudioJobSnapshot? {
        let trailingLF = afterCR && byte == 10
        afterCR = byte == 13
        if trailingLF && bytes == 0 { return nil }
        guard bytes < LocalStudioClient.limit else { throw .malformed }
        bytes += 1
        if trailingLF { return nil }
        guard afterCR || byte == 10 else {
            line.append(byte)
            return nil
        }
        return try finishLine()
    }

    private mutating func finishLine() throws(LocalStudioProblem) -> StudioJobSnapshot? {
        guard let text = String(validating: line, as: UTF8.self) else { throw .malformed }
        if text == "id" || text.hasPrefix("id:") {
            var number = text.dropFirst(3)
            if number.first == " " { number = number.dropFirst() }
            guard number.utf8.allSatisfy({ (48...57).contains($0) }),
                  let value = Int(number), value > 0 else { throw .malformed }
            id = value
        }
        line.append(10)
        defer { line.removeAll(keepingCapacity: true) }
        let event = parser.feed(line).first
        guard line.count == 1 else { return nil }
        defer {
            bytes = 0
            id = nil
        }
        guard let event, !event.data.isEmpty else { return nil }
        guard event.name == nil || event.name == "snapshot" || event.name == "message",
              let job = try? JSONDecoder().decode(StudioJobSnapshot.self, from: Data(event.data.utf8)),
              id == job.sequence else { throw .malformed }
        return job
    }
}

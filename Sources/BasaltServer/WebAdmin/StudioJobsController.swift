import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird

struct StudioJobsController: Sendable {
    private enum Endpoint {
        case inspect
        case start
        case status
        case events
        case cancel
    }

    private struct Empty: Codable {}

    let registry: StudioJobRegistry
    let host: (any StudioTrainingHost)?
    let configured: Bool

    func add(to group: RouterGroup<BasicRequestContext>) {
        group.post("/inspect") { await handle(.inspect, $0, $1) }
        group.post("/jobs") { await handle(.start, $0, $1) }
        group.get("/jobs/{id}") { await handle(.status, $0, $1) }
        group.get("/jobs/{id}/events") { await handle(.events, $0, $1) }
        group.post("/jobs/{id}/cancel") { await handle(.cancel, $0, $1) }
    }

    private func handle(_ action: Endpoint, _ request: Request, _ context: BasicRequestContext) async -> Response {
        guard configured, request.headers[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] == "master" else {
            return ProviderErrorResponse.response(status: .unauthorized, message: "unauthorized", shape: .native)
        }
        guard RequestGuardMiddleware.allowsBrowser(request) else {
            return ProviderErrorResponse.response(status: .forbidden, message: "forbidden", shape: .native)
        }
        do {
            if request.method == .post {
                guard request.uri.query == nil else { throw StudioJobError.invalid }
                let data = try await WebAdminController.collectJSONBody(request)
                return try await mutate(action, data: data, context: context)
            }
            let id = try Self.jobID(context)
            let after = try Self.cursor(request.uri.query)
            if action == .events {
                let subscription = try await registry.subscribe(id, after: after)
                return stream(id, after: after, subscription: subscription)
            }
            return try Self.json(try await registry.snapshot(id, after: after))
        } catch let error as StudioJobError {
            return error.response()
        } catch let error as WebAdminController.WebAdminBodyFailure {
            return error.response(path: request.uri.path)
        } catch {
            return ProviderErrorResponse.response(status: .internalServerError, message: "unavailable", shape: .native)
        }
    }

    private func mutate(_ action: Endpoint, data: Data, context: BasicRequestContext) async throws -> Response {
        switch action {
        case .inspect:
            guard let host else { throw StudioJobError.unavailable }
            let recipe = try Self.decode(StudioTrainingRecipe.self, data)
            return try Self.json(try await registry.inspect(recipe, host: host))
        case .start:
            guard let host else { throw StudioJobError.unavailable }
            let command = try Self.decode(StudioStart.self, data)
            return try Self.json(try await registry.start(command, host: host), status: .accepted)
        case .cancel:
            _ = try Self.decode(Empty.self, data)
            return try Self.json(try await registry.cancel(Self.jobID(context)))
        case .events, .status:
            throw StudioJobError.invalid
        }
    }

    private static func json<T: Encodable>(_ value: T, status: HTTPResponse.Status = .ok) throws -> Response {
        try WebAdminController.jsonResponse(status, value, cacheControl: "no-store")
    }

    private static func jobID(_ context: BasicRequestContext) throws(StudioJobError) -> String {
        guard let raw = context.parameters.get("id") else { throw .invalid }
        return try StudioJob.canonicalUUID(raw).uuidString
    }

    private static func cursor(_ query: String?) throws(StudioJobError) -> Int {
        guard let query else { return 0 }
        let digits = query.dropFirst("after=".count)
        guard query.hasPrefix("after="), digits.utf8.allSatisfy({ (48...57).contains($0) }),
              let value = Int(digits) else { throw .invalid }
        return value
    }

    private static func decode<T: Codable>(_ type: T.Type, _ data: Data) throws(StudioJobError) -> T {
        guard let raw = OrderedJSON.parse(data), let value = try? JSONDecoder().decode(type, from: data),
              let encoded = try? JSONEncoder().encode(value), let expected = OrderedJSON.parse(encoded),
              exactFields(raw, expected) else { throw .invalid }
        return value
    }

    private static func exactFields(_ input: OrderedJSON, _ expected: OrderedJSON) -> Bool {
        switch (input, expected) {
        case (.scalar, .scalar):
            return true
        case (.array(let left), .array(let right)):
            return left.count == right.count && zip(left, right).allSatisfy { exactFields($0.0, $0.1) }
        case (.object(let members), .object(let fields)):
            guard members.count == fields.count, Set(members.map(\.key)).count == members.count else { return false }
            return fields.allSatisfy { field in
                guard let actual = input[field.key] else { return false }
                return exactFields(actual, field.value)
            }
        default:
            return false
        }
    }

    static func frame(_ snapshot: StudioJobSnapshot, after cursor: Int) throws -> ByteBuffer {
        if snapshot.sequence == cursor, !snapshot.phase.isTerminal {
            return ByteBuffer(string: SSEStream.heartbeatFrame)
        }
        let json = try WebAdminController.encodedJSON(snapshot)
        return ByteBuffer(string: "id: \(snapshot.sequence)\ndata: \(String(decoding: json, as: UTF8.self))\n\n")
    }

    private func stream(_ id: String, after: Int, subscription: StudioJobRegistry.Subscription) -> Response {
        let body = ResponseBody { writer in
            let timer = Task {
                while !Task.isCancelled {
                    try await Task.sleep(for: .seconds(15))
                    await registry.heartbeat(subscription.id)
                }
            }
            defer {
                timer.cancel()
                await withTaskCancellationShield {
                    _ = await timer.result
                    await registry.unsubscribe(subscription.id)
                }
            }
            var cursor = after
            for await _ in subscription.updates {
                try Task.checkCancellation()
                let snapshot = try await registry.snapshot(id, after: cursor)
                try await writer.write(Self.frame(snapshot, after: cursor))
                if snapshot.phase.isTerminal { break }
                cursor = snapshot.sequence
            }
            try await writer.finish(nil)
        }
        return Response(status: .ok, headers: [.contentType: "text/event-stream", .cacheControl: "no-store"], body: body)
    }
}

private extension StudioJobError {
    func response() -> Response {
        let pair: (HTTPResponse.Status, StudioFailureCode) = switch self {
        case .busy: (.conflict, .busy)
        case .stale: (.conflict, .stale)
        case .exhausted: (.tooManyRequests, .busy)
        case .invalid: (.badRequest, .invalidInput)
        case .unavailable: (.serviceUnavailable, .unavailable)
        case .missing: (.notFound, .unavailable)
        }
        var response = ProviderErrorResponse.response(status: pair.0, message: pair.1.rawValue, shape: .native)
        if self == .exhausted { response.headers[.retryAfter] = nil }
        return response
    }
}

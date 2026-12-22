import BasaltCore
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltServer

@Suite("Authenticated Studio job routes share a server session", TrainingScratch(), .timeLimit(.minutes(1)))
struct StudioJobRoutesTests {
    private let prefix = "/admin/api/studio"
    private let key = UUID().uuidString
    private let virtual = UUID().uuidString
    private var headers: HTTPFields { [.contentType: "application/json", .authorization: "Bearer " + key] }

    private func makeServer(
        _ host: StudioHostFixture, enabled: Bool = true, port: Int = 8080, root: URL? = nil
    ) throws -> RESTServer {
        let engine = MockInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        let config = try ServerConfig(
            modelPath: "local", restPort: port, apiKey: enabled ? key : nil,
            access: .init(virtualKeys: enabled ? [VirtualKey(key: virtual, id: "guest")] : [])
        )
        var server = RESTServer(orchestrator: orchestrator, config: config)
        server.studioHost = host
        server.webAdminState = WebAdminStateActor(studioRoot: try root ?? StudioHostFixture.privateRoot())
        return server
    }

    @Test("Unmatched admin requests cannot be cached", arguments: ["/admin/api", "/admin/api/", "/admin/api/missing"])
    func unmatchedAPI(_ path: String) async throws {
        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080, allowedOrigins: []))
        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: path, method: .get, headers: headers) {
                #expect($0.status == .notFound)
                #expect($0.headers[.cacheControl] == "no-store")
            }
        }
    }

    @Test("Errors thrown from admin handlers retain the no-store policy", arguments: [404, 413])
    func admissionHeaders(_ status: Int) async throws {
        let router = Router(context: BasicRequestContext.self)
        router.add(middleware: RequestGuardMiddleware(bindHost: "127.0.0.1", bindPort: 8080, allowedOrigins: []))
        router.get("/admin/api/error") { _, _ -> Response in
            throw HTTPError(status == 404 ? .notFound : .contentTooLarge)
        }
        try await Application(router: router).test(.router) { client in
            try await client.execute(uri: "/admin/api/error", method: .get, headers: headers) {
                #expect($0.status.code == status)
                #expect($0.headers[.cacheControl] == "no-store")
            }
        }
    }

    private func inspect(_ client: some TestClientProtocol) async throws -> StudioInspection {
        try await client.execute(
            uri: prefix + "/inspect", method: .post, headers: headers,
            body: ByteBuffer(bytes: JSONEncoder().encode(StudioHostFixture.recipe()))
        ) { response in
            try #require(response.status == .ok)
            #expect(response.headers[.cacheControl] == "no-store")
            return try JSONDecoder().decode(StudioInspection.self, from: Data(buffer: response.body))
        }
    }

    private func submit(_ command: StudioStart, to client: some TestClientProtocol) async throws -> StudioJobSnapshot {
        try await client.execute(
            uri: prefix + "/jobs", method: .post, headers: headers,
            body: ByteBuffer(bytes: JSONEncoder().encode(command))
        ) { response in
            try #require(response.status == .accepted)
            #expect(response.headers[.cacheControl] == "no-store")
            return try JSONDecoder().decode(StudioJobSnapshot.self, from: Data(buffer: response.body))
        }
    }

    @Test("Missing, forged and virtual credentials cannot reach any Studio job operation", arguments: [false, true])
    func auth(_ enabled: Bool) async throws {
        let host = StudioHostFixture()
        let server = try makeServer(host, enabled: enabled)
        let id = UUID().uuidString
        let paths = ["/inspect", "/jobs", "/jobs/\(id)/cancel", "/jobs/\(id)", "/jobs/\(id)/events"]
        try await Application(router: server.makeRouter()).test(.router) { client in
            for path in paths {
                let read = path.hasSuffix(id) || path.hasSuffix("events")
                for credential in ["", virtual] {
                    var fields: HTTPFields = [.contentType: "application/json"]
                    fields[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] = "master"
                    if !credential.isEmpty { fields[.authorization] = "Bearer " + credential }
                    try await client.execute(
                        uri: prefix + path, method: read ? .get : .post, headers: fields,
                        body: read ? nil : ByteBuffer(string: "{}")
                    ) { response in
                        #expect(response.status == (enabled && !credential.isEmpty ? .forbidden : .unauthorized))
                        #expect(response.headers[.cacheControl] == "no-store")
                    }
                }
            }
        }
        #expect(await host.inspected == 0)
        #expect(await host.reservations == 0)
    }

    @Test("A port-zero listener accepts only its assigned loopback port and rejects cross-origin mutations before admission")
    func origin() async throws {
        let host = StudioHostFixture(.saving)
        let server = try makeServer(host, port: 0)
        let jobs = server.webAdminState.studioJobs
        defer { host.unblock(); await jobs.shutdown() }
        let app = Application(router: server.makeRouter())
        try await app.test(.router) { client in
            let bytes = try ByteBuffer(bytes: JSONEncoder().encode(StudioHostFixture.recipe()))
            var browser = headers
            browser[.origin] = "http://127.0.0.1:44001"
            try await client.execute(uri: prefix + "/inspect", method: .post, headers: browser, body: bytes) {
                #expect($0.status == .forbidden)
                #expect($0.headers[.cacheControl] == "no-store")
            }
            server.listener.assign(44001)
            let preview = try await client.execute(uri: prefix + "/inspect", method: .post, headers: browser, body: bytes) {
                try #require($0.status == .ok)
                return try JSONDecoder().decode(StudioInspection.self, from: Data(buffer: $0.body))
            }
            #expect(preview.sessionID == server.webAdminState.benchmarkSession)
            let command = StudioHostFixture.command(preview)
            browser[.origin] = "http://127.0.0.1:44002"
            try await client.execute(
                uri: prefix + "/jobs", method: .post, headers: browser, body: ByteBuffer(bytes: JSONEncoder().encode(command))
            ) {
                #expect($0.status == .forbidden)
                #expect($0.headers[.cacheControl] == "no-store")
            }
            #expect(await host.reservations == 0)
            let started = try await submit(command, to: client)
            await host.wait()
            let path = prefix + "/jobs/" + started.jobID + "/cancel"
            for value in ["https://outside.invalid", "null"] {
                browser[.origin] = value
                try await client.execute(uri: path, method: .post, headers: browser, body: ByteBuffer(string: "{}")) {
                    #expect($0.status == .forbidden)
                }
            }
            var sibling = headers
            sibling[try #require(HTTPField.Name("Sec-Fetch-Site"))] = "same-site"
            var referrer = headers
            referrer[.referer] = "https://outside.invalid/"
            for fields in [sibling, referrer] {
                try await client.execute(uri: path, method: .post, headers: fields, body: ByteBuffer(string: "{}")) {
                    #expect($0.status == .forbidden)
                }
            }
            var plain = headers
            plain[.contentType] = "text/plain"
            try await client.execute(uri: path, method: .post, headers: plain, body: ByteBuffer(string: "{}")) {
                #expect($0.status == .unsupportedMediaType)
            }
            #expect(try await jobs.snapshot(started.jobID, after: 0).phase == .running)
            try await client.execute(uri: path, method: .post, headers: headers, body: ByteBuffer(string: "{}")) {
                #expect($0.status == .ok)
                let snapshot = try JSONDecoder().decode(StudioJobSnapshot.self, from: Data(buffer: $0.body))
                #expect(snapshot.phase == .cancelling)
            }
        }
    }

    @Test("Native and browser requests recover the same job, SSE returns the terminal snapshot with a sequence ID")
    func recovery() async throws {
        let host = StudioHostFixture()
        let server = try makeServer(host)
        let jobs = server.webAdminState.studioJobs
        defer { await jobs.shutdown() }
        try await Application(router: server.makeRouter()).test(.router) { client in
            let preview = try await inspect(client)
            #expect(await host.runs == 0)
            let command = StudioHostFixture.command(preview)
            let start = try await submit(command, to: client)
            let final = try await StudioHostFixture.finished(start.jobID, in: jobs)
            #expect(try await submit(command, to: client) == final)
            #expect(await host.runs == 1)
            let endpoint = prefix + "/jobs/" + start.jobID
            let recovered = try await client.execute(uri: endpoint + "?after=3", method: .get, headers: headers) {
                #expect($0.status == .ok)
                #expect($0.headers[.cacheControl] == "no-store")
                return try JSONDecoder().decode(StudioJobSnapshot.self, from: Data(buffer: $0.body))
            }
            #expect(recovered.events.map(\.sequence) == [4, 5])
            #expect(recovered.artifactID == final.artifactID)
            try await client.execute(uri: endpoint + "/events?after=3", method: .get, headers: headers) { response in
                #expect(response.status == .ok)
                #expect(response.headers[.contentType] == "text/event-stream")
                #expect(response.headers[.cacheControl] == "no-store")
                let frame = String(buffer: response.body)
                #expect(frame.hasPrefix("id: 5\ndata: ") && frame.hasSuffix("\n\n"))
                let data = Data(frame.dropFirst("id: 5\ndata: ".count).utf8)
                let snapshot = try JSONDecoder().decode(StudioJobSnapshot.self, from: data)
                #expect(snapshot == recovered)
            }
            for endpoint in [endpoint, endpoint + "/events"] {
                for query in ["after=-1", "after=6", "after=9999999999999999999999", "after=1&after=2", "token=abc"] {
                    try await client.execute(uri: endpoint + "?" + query, method: .get, headers: headers) {
                        #expect($0.status == .badRequest)
                    }
                }
            }
            try await client.execute(uri: endpoint + "/cancel", method: .post, headers: headers, body: ByteBuffer(string: "{}")) {
                #expect($0.status == .ok)
                let snapshot = try JSONDecoder().decode(StudioJobSnapshot.self, from: Data(buffer: $0.body))
                #expect(snapshot == final)
            }
        }
    }
}

extension StudioJobRoutesTests {
    @Test("Bad JSON, forged inspection data and host conflicts never start a job")
    func rejection() async throws {
        let host = StudioHostFixture(.busy)
        let server = try makeServer(host)
        let jobs = server.webAdminState.studioJobs
        defer { await jobs.shutdown() }
        try await Application(router: server.makeRouter()).test(.router) { client in
            let preview = try await inspect(client)
            let command = StudioHostFixture.command(preview)
            let data = try JSONEncoder().encode(command)
            let raw = String(decoding: data, as: UTF8.self)
            let bad = [
                raw.replacingOccurrences(of: command.requestID, with: "invalid"),
                raw.replacingOccurrences(of: #""rank":"#, with: #""rank":8,"rank":"#),
                raw.replacingOccurrences(of: #""steps":"#, with: #""unknown":1,"steps":"#)
            ]
            for body in bad {
                try await client.execute(uri: prefix + "/jobs", method: .post, headers: headers, body: ByteBuffer(string: body)) {
                    #expect($0.status == .badRequest)
                }
            }
            for value in [command.sessionID, command.fingerprint] {
                let forged = raw.replacingOccurrences(of: value, with: UUID().uuidString)
                try await client.execute(uri: prefix + "/jobs", method: .post, headers: headers, body: ByteBuffer(string: forged)) {
                    #expect($0.status == .conflict)
                }
            }
            #expect(await host.reservations == 0)
            try await client.execute(uri: prefix + "/jobs", method: .post, headers: headers, body: ByteBuffer(bytes: data)) {
                #expect($0.status == .conflict)
                #expect($0.headers[.cacheControl] == "no-store")
            }
            #expect(await host.reservations == 1)
            #expect(await host.runs == 0)
        }
    }
}

extension StudioJobRoutesTests {
    @Test("A linked publish root fails closed and the 257th action cannot evict a prior receipt")
    func capacity() async throws {
        let host = StudioHostFixture()
        let base = try StudioHostFixture.privateRoot()
        let root = base.appending(component: "studio")
        let server = try makeServer(host, root: base)
        let jobs = server.webAdminState.studioJobs
        let first = StudioHostFixture.command(try await jobs.inspect(StudioHostFixture.recipe(), host: host))
        defer { await jobs.shutdown() }
        let unrelated = try TrainingScratch.make()
        try FileManager.default.createSymbolicLink(at: root, withDestinationURL: unrelated)
        let original = try await jobs.start(first, host: host)
        let saved = try await StudioHostFixture.finished(original.jobID, in: jobs)
        #expect(saved.phase == .failed && saved.failure == .storage)
        func next() -> StudioStart {
            StudioStart(recipe: first.recipe, fingerprint: first.fingerprint, requestID: UUID().uuidString, sessionID: first.sessionID)
        }
        for _ in 1..<256 {
            let item = try await jobs.start(next(), host: host)
            let final = try await StudioHostFixture.finished(item.jobID, in: jobs)
            #expect(final.failure == .storage)
        }
        let excess = next()
        await #expect(throws: StudioJobError.exhausted) { _ = try await jobs.start(excess, host: host) }
        try await Application(router: server.makeRouter()).test(.router) { client in
            try await client.execute(
                uri: prefix + "/jobs", method: .post, headers: headers, body: ByteBuffer(bytes: JSONEncoder().encode(excess))
            ) { response in
                #expect(response.status == .tooManyRequests)
                #expect(response.headers[.retryAfter] == nil)
                #expect(response.headers[.cacheControl] == "no-store")
            }
            #expect(try await submit(first, to: client) == saved)
        }
        #expect(await host.runs == 0)
        #expect(await host.releases.count == 256)
        #expect(try FileManager.default.contentsOfDirectory(atPath: unrelated.path).isEmpty)
    }
}

extension StudioJobRoutesTests {
    @Test("Inspect can explain an empty split but jobs require both splits before reserving",
          arguments: [StudioHostFixture.Behavior.emptyTrain, .emptyValidation])
    func incompleteSplit(_ mode: StudioHostFixture.Behavior) async throws {
        let host = StudioHostFixture(mode)
        let server = try makeServer(host)
        let jobs = server.webAdminState.studioJobs
        defer { await jobs.shutdown() }
        try await Application(router: server.makeRouter()).test(.router) { client in
            let preview = try await inspect(client)
            #expect(preview.trainCount + preview.validationCount == 4)
            #expect(min(preview.trainCount, preview.validationCount) == 0)
            let command = StudioHostFixture.command(preview)
            let complete = StudioHostFixture()
            let other = try await jobs.inspect(StudioHostFixture.recipe(steps: 3), host: complete)
            try await client.execute(
                uri: prefix + "/jobs", method: .post, headers: headers, body: ByteBuffer(bytes: JSONEncoder().encode(command))
            ) { response in
                #expect(response.status == .badRequest)
                #expect(response.headers[.cacheControl] == "no-store")
                let error = try JSONDecoder().decode(ErrorResponse.self, from: Data(buffer: response.body))
                #expect(error.error == StudioFailureCode.invalidInput.rawValue)
            }
            #expect(await host.reservations == 0)
            #expect(await host.runs == 0)
            let valid = StudioHostFixture.command(other, id: command.requestID)
            let accepted = try await jobs.start(valid, host: complete)
            let terminal = try await StudioHostFixture.finished(accepted.jobID, in: jobs)
            #expect(terminal.phase == .succeeded)
        }
    }

    @Test("Only canonical uppercase UUIDs are accepted across jobs, retries, status, events and cancel")
    func canonicalIdentifiers() async throws {
        let host = StudioHostFixture()
        let server = try makeServer(host)
        let jobs = server.webAdminState.studioJobs
        defer { await jobs.shutdown() }
        try await Application(router: server.makeRouter()).test(.router) { client in
            let preview = try await inspect(client)
            let id = "01234567-89AB-4CDE-8FAB-0123456789AB"
            let command = StudioHostFixture.command(preview, id: id)
            let accepted = try await submit(command, to: client)
            let terminal = try await StudioHostFixture.finished(accepted.jobID, in: jobs)
            for raw in [id.lowercased(), id.replacingOccurrences(of: "AB", with: "ab")] {
                let retry = StudioHostFixture.command(preview, id: raw)
                let session = StudioStart(
                    recipe: preview.recipe, fingerprint: preview.fingerprint, requestID: id, sessionID: raw
                )
                for invalid in [retry, session] {
                    try await client.execute(
                        uri: prefix + "/jobs", method: .post, headers: headers,
                        body: ByteBuffer(bytes: JSONEncoder().encode(invalid))
                    ) { #expect($0.status == .badRequest) }
                }
                for suffix in ["", "/events", "/cancel"] {
                    try await client.execute(
                        uri: prefix + "/jobs/" + raw + suffix, method: suffix == "/cancel" ? .post : .get,
                        headers: headers, body: suffix == "/cancel" ? ByteBuffer(string: "{}") : nil
                    ) { #expect($0.status == .badRequest) }
                }
            }
            #expect(try await submit(command, to: client) == terminal)
            #expect(await host.reservations == 1)
            #expect(await host.runs == 1)
        }
    }

    @Test("A heartbeat preserves the cursor and cannot displace cancellation or a terminal snapshot")
    func heartbeat() async throws {
        let host = StudioHostFixture(.saving)
        let server = try makeServer(host)
        let jobs = server.webAdminState.studioJobs
        defer { host.unblock(); await jobs.shutdown() }
        let preview = try await jobs.inspect(StudioHostFixture.recipe(), host: host)
        let queued = try await jobs.start(StudioHostFixture.command(preview), host: host)
        await host.wait()
        let current = try await jobs.snapshot(queued.jobID, after: 0)
        let subscription = try await jobs.subscribe(queued.jobID, after: current.sequence)
        var signals = subscription.updates.makeAsyncIterator()
        await jobs.heartbeat(subscription.id)
        let first = await signals.next()
        #expect(first == current.sequence)
        let idle = try await jobs.snapshot(queued.jobID, after: current.sequence)
        #expect(idle.events.isEmpty)
        let comment = try StudioJobsController.frame(idle, after: current.sequence)
        #expect(String(buffer: comment) == ": keep-alive\n\n")
        let cancelling = try await jobs.cancel(queued.jobID)
        await jobs.heartbeat(subscription.id)
        let next = await signals.next()
        #expect(next == cancelling.sequence)
        let update = try StudioJobsController.frame(cancelling, after: current.sequence)
        #expect(String(buffer: update).hasPrefix("id: \(cancelling.sequence)\ndata: "))
        host.unblock()
        let final = try await StudioHostFixture.finished(queued.jobID, in: jobs)
        await jobs.heartbeat(subscription.id)
        let last = await signals.next()
        #expect(last == final.sequence)
        let closed = await signals.next()
        #expect(closed == nil)
        let terminal = try await jobs.snapshot(queued.jobID, after: final.sequence)
        #expect(terminal.phase == .cancelled)
        #expect(terminal.events.isEmpty)
        let replay = try StudioJobsController.frame(terminal, after: final.sequence)
        #expect(String(buffer: replay).hasPrefix("id: \(final.sequence)\ndata: "))
    }
}

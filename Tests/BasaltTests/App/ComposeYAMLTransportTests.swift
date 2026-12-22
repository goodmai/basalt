@testable import BasaltAppCore
import BasaltCore
import BasaltServer
import Foundation
import HTTPTypes
import Hummingbird
import NIOCore
import Testing

private struct ComposeTransferGate: Sendable {
    let entered = AsyncStream<Bool>.makeStream()
    let body = AsyncStream<Void>.makeStream()
    let end = AsyncStream<Void>.makeStream()

    func release() {
        entered.continuation.finish()
        body.continuation.finish()
        end.continuation.finish()
    }

    func transfer(at url: URL) async throws -> URLSessionDataTask {
        var iterator = entered.stream.makeAsyncIterator()
        let started = await iterator.next()
        try #require(started == true)
        let tasks = await URLSession.engine.allTasks
        let matches = tasks.filter { $0.originalRequest?.url == url && $0.state != .completed }
        try #require(matches.count == 1)
        let task = try #require(matches.first as? URLSessionDataTask)
        try await Self.observe(task, completion: false)
        let response = try #require(task.response as? HTTPURLResponse)
        try #require(response.statusCode == 200 && response.expectedContentLength < 0)
        return task
    }

    static func observe(_ task: URLSessionDataTask, completion: Bool) async throws {
        while task.state != .completed {
            if !completion, task.countOfBytesReceived > 0, task.response != nil { return }
            try Task.checkCancellation()
            await Task.yield()
        }
        try #require(completion)
    }
}

private struct ComposeTransportFixture: Sendable {
    let supervisor: EngineSupervisor
    let state: ComposeBlockBuilderState
    let ticket: ComposeReviewFlow.Ticket
    let endpoint: EngineEndpoint

    init(port: Int, state: ComposeBlockBuilderState) async throws {
        let records = EngineRecords(load: { nil }, save: { _ in }, remove: {})
        let environment = EngineEnvironment(now: { .zero }, sleep: { _ in }, probe: { _ in false }, records: records)
        let engine = EngineSupervisor(
            launch: HelperLaunch(executable: URL(fileURLWithPath: "/dev/null"), arguments: []),
            environment: environment, token: "compose-test"
        )
        await engine.send(.adopted(port: port))
        let session = await engine.localStudio?.scope
        let epoch = await engine.state.epoch
        let owner = try #require(ComposeReviewTarget(state: state, session: session, epoch: epoch))
        var flow = ComposeReviewFlow()
        flow.begin(owner)
        self.ticket = try #require(flow.pending(for: owner))
        self.state = state
        self.supervisor = engine
        self.endpoint = .loopback(port: port, token: "compose-test")
    }

    func review() async -> ComposeReviewReply {
        await supervisor.reviewCompose(state, for: ticket)
    }

    func rotateEpoch() async throws {
        let port = try #require(endpoint.base.port)
        await supervisor.stop()
        await supervisor.send(.adopted(port: port))
        let current = await supervisor.localStudio?.scope
        let session = try #require(current)
        #expect(session.epoch != ticket.target.session.epoch)
        #expect(session.base == ticket.target.session.base && session.account == ticket.target.session.account)
        #expect(await supervisor.endpoint == endpoint)
    }
}

private actor ComposeRouteLog {
    private(set) var visits: [String] = []
    func append(_ path: String) { visits.append(path) }
}

@Suite("Compose REST under real loopback suspension", .timeLimit(.minutes(1)))
struct ComposeYAMLTransportTests {
    enum Transfer: CaseIterable, Equatable, Sendable {
        case exactLimit, excessByte, openOverflow, cancel, rotate

        var count: Int {
            switch self {
            case .exactLimit: 1 << 20
            case .excessByte: (1 << 20) + 1
            case .openOverflow: (1 << 20) + (64 << 10)
            case .cancel, .rotate: 128 << 10
            }
        }
    }

    private static func onLoopback(
        _ router: Router<BasicRequestContext>, run: @Sendable (Int) async throws -> Void
    ) async throws {
        let ports = AsyncStream<Int>.makeStream()
        let app = Application(
            router: router, server: BasaltHTTPServer.http1(),
            configuration: .init(address: .hostname("127.0.0.1", port: 0)),
            onServerRunning: { channel in ports.continuation.yield(channel.localAddress?.port ?? 0) }
        )
        let service = Task {
            defer { ports.continuation.finish() }
            try await app.run()
        }
        do {
            var next = ports.stream.makeAsyncIterator()
            let port = try #require(await next.next())
            try #require((1...65535).contains(port))
            try await run(port)
        } catch {
            service.cancel()
            _ = await service.result
            throw error
        }
        service.cancel()
        _ = await service.result
    }

    private static func router(
        _ transfer: Transfer, state: ComposeBlockBuilderState, gate: ComposeTransferGate
    ) throws -> Router<BasicRequestContext> {
        let report = state.validationReport
        let canonical = ComposeBlockAPI.Compilation(
            yaml: state.compiledYAML, topologicalOrder: report.orderedNodeIDs, warnings: report.warnings.map { "\($0)" }
        )
        let data = try JSONEncoder().encode(canonical)
        let split = 64 << 10
        try #require(!state.compiledYAML.isEmpty && data.count < split)
        let first = data + Data(repeating: 32, count: split - data.count)
        let last = Data(repeating: 32, count: transfer.count - split)
        let router = Router()
        router.post("/admin/api/compose/blocks/compile") { request, _ in
            let bytes = Data(try await request.body.collect(upTo: 256 << 10).readableBytesView)
            guard request.headers[.authorization] == "Bearer compose-test",
                  let blocks = OrderedJSON.decodeExact(ComposeBlockAPI.Blocks.self, from: bytes),
                  blocks.graph == state.graph, blocks.name == state.pipelineName else {
                return Response(status: .badRequest)
            }
            let response = ResponseBody { writer in
                try await writer.write(ByteBuffer(bytes: first))
                gate.entered.continuation.yield(true)
                var resume = gate.body.stream.makeAsyncIterator()
                _ = await resume.next()
                try await writer.write(ByteBuffer(bytes: last))
                if transfer == .openOverflow {
                    var finish = gate.end.stream.makeAsyncIterator()
                    _ = await finish.next()
                }
                try await writer.finish(nil)
            }
            return Response(status: .ok, headers: [.contentType: "application/json", .cacheControl: "no-store"], body: response)
        }
        return router
    }

    @Test(arguments: Transfer.allCases)
    func chunkedCompilation(_ transfer: Transfer) async throws {
        let state = ComposeBlockBuilderState(mode: .pro)
        let gate = ComposeTransferGate()
        let router = try Self.router(transfer, state: state, gate: gate)
        try await Self.onLoopback(router) { port in
            let fixture = try await ComposeTransportFixture(port: port, state: state)
            let operation = Task {
                defer { gate.entered.continuation.finish() }
                return await fixture.review()
            }
            defer { gate.release() }
            do {
                let url = fixture.endpoint.base.appending(path: "admin/api/compose/blocks/compile")
                let task = try await gate.transfer(at: url)
                if transfer == .rotate { try await fixture.rotateEpoch() }
                if transfer == .cancel { operation.cancel() }
                else { gate.body.continuation.finish() }
                let reply = await operation.value
                try await Self.check(transfer, reply: reply, task: task, yaml: state.compiledYAML)
            } catch {
                operation.cancel()
                gate.release()
                _ = await operation.value
                throw error
            }
        }
    }

    private static func check(
        _ transfer: Transfer, reply: ComposeReviewReply, task: URLSessionDataTask, yaml: String
    ) async throws {
        switch (transfer, reply) {
        case (.exactLimit, .checked(_, let source)):
            #expect(source.utf8.elementsEqual(yaml.utf8))
        case (.excessByte, .failure(.incompatible)):
            break
        case (.rotate, .failure(.access)):
            #expect(task.error == nil)
        case (.cancel, .failure(.access)), (.openOverflow, .failure(.incompatible)):
            try await ComposeTransferGate.observe(task, completion: true)
            #expect((task.error as? URLError)?.code == .cancelled)
        default:
            Issue.record("Unexpected review result for \(transfer)")
        }
    }

    @Test func redirectNeverReplaysTheRequestOrFollowsWithGET() async throws {
        let router = Router()
        let log = ComposeRouteLog()
        router.post("/admin/api/compose/blocks/compile") { request, _ in
            _ = try await request.body.collect(upTo: 256 << 10)
            await log.append(request.uri.path)
            return Response(status: HTTPResponse.Status(code: 302, reasonPhrase: "Found"), headers: [.location: "/redirect-target"])
        }
        router.get("/redirect-target") { request, _ in
            await log.append(request.uri.path)
            return Response(status: .ok)
        }
        router.post("/redirect-target") { request, _ in
            await log.append(request.uri.path)
            return Response(status: .ok)
        }
        try await Self.onLoopback(router) { port in
            let fixture = try await ComposeTransportFixture(port: port, state: .init(mode: .pro))
            let reply = await fixture.review()
            #expect(await log.visits == ["/admin/api/compose/blocks/compile"])
            guard case .failure(.unavailable) = reply else { Issue.record("Expected rejection of HTTP 302"); return }
        }
    }
}

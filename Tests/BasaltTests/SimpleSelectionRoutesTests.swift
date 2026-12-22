@testable import BasaltAppCore
@testable import BasaltCore
import BasaltInference
import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import NIOCore
import Testing
@testable import BasaltServer

private actor SimpleSelectionEngine: InferenceEngine, SimpleAdapterSource {
    let mock = MockInferenceEngine()
    let directory: URL

    let namespace: String

    init(directory: URL) {
        self.directory = directory
        namespace = AdapterContentDigest.directorySHA256(at: directory)
    }

    var isLoaded: Bool { get async { await mock.isLoaded } }

    var simpleWeightsReady = true
    var activeDeltas: [OverlayInfo] = []

    func markModified(_ overlay: Bool) {
        simpleWeightsReady = overlay
        if overlay {
            activeDeltas = [OverlayInfo(id: OverlayID(1), description: "fixture", createdAt: Date())]
        }
    }

    func simpleAdapter(_ name: String) -> SimpleAdapterIdentity? {
        guard name == "math" else { return nil }
        let directory = self.directory
        return SimpleAdapterIdentity(directory: directory, namespace: namespace) { continuing in
            AdapterContentDigest.verifiedSHA256(at: directory, continuing: continuing)
        }
    }

    func load(modelPath: String) async throws(BasaltError) { try await mock.load(modelPath: modelPath) }
    func unload() async { await mock.unload() }

    func generate(request: GenerationRequest) async throws(BasaltError) -> GenerationResponse {
        try await mock.generate(request: request)
    }

    func generateStream(request: GenerationRequest) async throws(BasaltError) -> AsyncStream<StreamChunk> {
        try await mock.generateStream(request: request)
    }
}

private struct SimpleSelectionFixture: Sendable {
    let root: URL
    let model: URL
    let engine: SimpleSelectionEngine
    let host: ModelOrchestratorActor<SimpleSelectionEngine>

    init(resuming first: SimpleSelectionFixture) async throws {
        root = first.root
        model = first.model
        engine = SimpleSelectionEngine(directory: first.engine.directory)
        host = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await host.loadModel(path: model.path)
        await host.setModelId("org/base")
    }

    init() async throws {
        let adapter = try TrainingScratch.make()
        let weights = try TrainingScratch.make()
        root = weights.appending(component: "selections")
        model = weights
        let header = #"{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#
        var shard = ByteBuffer()
        shard.writeInteger(UInt64(header.utf8.count), endianness: .little)
        shard.writeString(header)
        shard.writeInteger(UInt32(0))
        let data = Data(buffer: shard)
        try data.write(to: weights.appending(component: "model.safetensors"))
        try data.write(to: adapter.appending(component: "adapters.safetensors"))
        try Data(#"{"model_type":"qwen3"}"#.utf8).write(to: weights.appending(component: "config.json"))
        try Data(#"{"rank":4}"#.utf8).write(to: adapter.appending(component: "adapter_config.json"))
        engine = SimpleSelectionEngine(directory: adapter)
        host = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        try await host.loadModel(path: weights.path)
        await host.setModelId("org/base")
    }
}

@Suite("Shared Simple promotion REST", TrainingScratch(), .timeLimit(.minutes(1)))
struct SimpleSelectionRoutesTests {
    private let path = "/admin/api/simple/selection"
    private let key = UUID().uuidString
    private let guest = UUID().uuidString
    private var headers: HTTPFields { [.contentType: "application/json", .authorization: "Bearer " + key] }

    private func server(
        _ fixture: SimpleSelectionFixture, enabled: Bool = true, harness: Bool = false
    ) throws -> RESTServer {
        var config = try ServerConfig(
            modelPath: "local", restPort: 8080, apiKey: enabled ? key : nil,
            access: .init(virtualKeys: enabled ? [VirtualKey(key: guest, id: "guest")] : [])
        )
        if harness { config.harnessRouting = HarnessRoutingTable(defaultAdapter: "math") }
        var server = RESTServer(orchestrator: fixture.host, config: config)
        server.simpleRoot = fixture.root
        return server
    }

    private func send(
        _ client: some TestClientProtocol, _ fields: [String: String]? = nil, status: HTTPResponse.Status = .ok
    ) async throws -> Data {
        let body = try fields.map { try ByteBuffer(bytes: JSONEncoder().encode($0)) }
        return try await client.execute(
            uri: path, method: fields == nil ? .get : .post, headers: headers, body: body
        ) { response in
            try #require(response.status == status)
            #expect(response.headers[.cacheControl] == "no-store")
            return Data(buffer: response.body)
        }
    }

    private func request(_ kind: String = "model", id: String = "org/base", version: String = "empty") -> [String: String] {
        ["action": "preview", "kind": kind, "id": id, "modelID": "org/base", "version": version]
    }

    private func preview(
        _ client: some TestClientProtocol, _ fields: [String: String]
    ) async throws -> SimpleSelectionPreview {
        try JSONDecoder().decode(SimpleSelectionPreview.self, from: await send(client, fields))
    }

    private func confirm(_ ticket: SimpleSelectionPreview, action: String = "confirm") -> [String: String] {
        ["action": action, "version": ticket.version, "token": ticket.token]
    }

    private func state(
        _ client: some TestClientProtocol, _ fields: [String: String]? = nil
    ) async throws -> SimpleSelectionState {
        try JSONDecoder().decode(SimpleSelectionState.self, from: await send(client, fields))
    }

    private func submit(_ client: some TestClientProtocol, _ ticket: SimpleSelectionPreview) async throws -> Int {
        try await client.execute(
            uri: path, method: .post, headers: headers, body: ByteBuffer(bytes: JSONEncoder().encode(confirm(ticket)))
        ) { response in response.status.code }
    }

    @Test("Two concurrent confirmations commit exactly once")
    func concurrentConfirm() async throws {
        let fixture = try await SimpleSelectionFixture()
        let router = try server(fixture).makeRouter()
        try await Application(router: router).test(.router) { client in
            let ticket = try await preview(client, request())
            async let first = submit(client, ticket)
            async let second = submit(client, ticket)
            let statuses = try await [first, second]
            #expect(statuses.sorted() == [200, 409])
            let committed = try await state(client)
            #expect(committed.current == ticket.proposed)
            #expect(committed.previous == nil)
        }
    }

    @Test("Cancellation and failed validation leave no selection directory")
    func cancel() async throws {
        let fixture = try await SimpleSelectionFixture()
        let router = try server(fixture).makeRouter()
        try await Application(router: router).test(.router) { client in
            let initial = try await state(client)
            #expect(initial.version == "empty")
            _ = try await send(client, request("adapter", id: "unknown"), status: .unprocessableContent)
            _ = try await send(client, request("compose", id: "absent"), status: .unprocessableContent)
            _ = try await send(client, request("unknown"), status: .badRequest)
            let ticket = try await preview(client, request())
            #expect(ticket.proposed?.kind == .model)
            let cancelled = try await state(client, confirm(ticket, action: "cancel"))
            #expect(cancelled == initial)
            _ = try await send(client, confirm(ticket), status: .conflict)
            #expect(!FileManager.default.fileExists(atPath: fixture.root.path))
        }
    }

    @Test("A stale token cannot win twice and rollback survives a fresh router without disturbing an active chat")
    func roundTrip() async throws {
        let fixture = try await SimpleSelectionFixture()
        let slot = try await fixture.host.gate.admit()
        defer { await fixture.host.gate.release(slot) }
        let router = try server(fixture).makeRouter()
        try await Application(router: router).test(.router) { client in
            let ticket = try await preview(client, request())
            let installed = try await state(client, confirm(ticket))
            #expect(installed.current == ticket.proposed)
            #expect(installed.version != ticket.version)
            _ = try await send(client, confirm(ticket), status: .conflict)
            let adapter = try await preview(client, request("adapter", id: "math", version: installed.version))
            let switched = try await state(client, confirm(adapter))
            #expect(switched.current?.kind == .adapter)
            #expect(switched.previous == installed.current)
        }
        let fresh = try server(fixture).makeRouter()
        try await Application(router: fresh).test(.router) { client in
            let installed = try await state(client)
            #expect(installed.current?.id == "math")
            let undo = try await preview(client, ["action": "rollback", "version": installed.version])
            #expect(undo.rollback)
            #expect(undo.proposed == installed.previous)
            #expect(try await state(client) == installed)
            let restored = try await state(client, confirm(undo))
            #expect(restored.current?.kind == .model)
            #expect(!restored.canRollback)
            _ = try await send(client, ["action": "rollback", "version": restored.version], status: .conflict)
        }
        #expect(await fixture.host.gate.inFlight == 1)
        #expect(await fixture.engine.mock.loadCount == 1)
        #expect(await fixture.engine.mock.requests.isEmpty)
    }
}

extension SimpleSelectionRoutesTests {
    @Test("Missing, damaged and replaced files invalidate the preview", arguments: ["missing", "short", "changed"])
    func changedWeights(_ damage: String) async throws {
        let fixture = try await SimpleSelectionFixture()
        let router = try server(fixture).makeRouter()
        try await Application(router: router).test(.router) { client in
            let ticket = try await preview(client, request())
            let file = fixture.model.appending(component: "model.safetensors")
            switch damage {
            case "missing": try FileManager.default.removeItem(at: file)
            case "short": try Data([0]).write(to: file)
            default: try Data(contentsOf: file).write(to: file, options: .atomic)
            }
            _ = try await send(client, confirm(ticket), status: damage == "changed" ? .conflict : .unprocessableContent)
            #expect(!FileManager.default.fileExists(atPath: fixture.root.path))
        }
    }

    @Test("Files changed since adapter registration require a fresh registration")
    func staleAdapter() async throws {
        let fixture = try await SimpleSelectionFixture()
        let router = try server(fixture).makeRouter()
        let file = fixture.engine.directory.appending(component: "adapter_config.json")
        try Data(#"{"rank":16}"#.utf8).write(to: file)
        try await Application(router: router).test(.router) { client in
            _ = try await send(client, request("adapter", id: "math"), status: .unprocessableContent)
            #expect(!FileManager.default.fileExists(atPath: fixture.root.path))
        }
    }

    @Test("The current Compose generation, including edit then revert, is checked on confirm")
    func compose() async throws {
        let fixture = try await SimpleSelectionFixture()
        let preset = ComposeSpec(name: "desk", models: ["chat": .init(source: .local("org/base"))], answer: "chat")
        let registry = PipelineRegistry([:])
        let systems = [ComposeSpec.defaultPipeline: PipelineSystem(decisions: nil, stages: PipelineStages())]
        await registry.replace(systems, preset: preset, revision: BasaltProvenance.sha256Hex("fixture"))
        let summary = ComposeStatus(
            name: "desk", pipelines: [ComposeSpec.defaultPipeline],
            models: [.init(name: "chat", source: "org/base", keep: "resident", state: .ready)], spentToday: 0
        )
        let control = ComposeControl(status: { summary }, apply: { _ throws(BasaltError) in
            throw .invalidRequestStructure(details: "unexpected apply")
        })
        let router = try server(fixture).withPipelines(registry, compose: control).makeRouter()
        try await Application(router: router).test(.router) { client in
            let command = request("compose", id: "desk")
            let ticket = try await preview(client, command)
            var changed = preset
            changed.models["chat"] = .init(source: .local("another/model"))
            await registry.replace(systems, preset: changed, revision: BasaltProvenance.sha256Hex("changed"))
            _ = try await send(client, command, status: .unprocessableContent)
            await registry.replace(systems, preset: preset, revision: BasaltProvenance.sha256Hex("fixture"))
            _ = try await send(client, confirm(ticket), status: .conflict)
            #expect(!FileManager.default.fileExists(atPath: fixture.root.path))
            let fresh = try await preview(client, command)
            let current = try await state(client, confirm(fresh))
            #expect(current.current?.kind == .compose)
            let resolve = ["action": "resolve", "version": current.version]
            #expect(try await state(client, resolve) == current)
            await registry.replace(systems, preset: preset, revision: BasaltProvenance.sha256Hex("edited"))
            _ = try await send(client, resolve, status: .unprocessableContent)
            await registry.replace(systems, preset: preset)
            _ = try await send(client, resolve, status: .unprocessableContent)
            #expect(try await state(client) == current)
        }
    }

    @Test("A settings update or same-path model reload invalidates the ticket", arguments: [false, true])
    func epochs(_ reload: Bool) async throws {
        let fixture = try await SimpleSelectionFixture()
        let admin = WebAdminStateActor()
        let router = try server(fixture).makeWebAdminRouter(state: admin)
        try await Application(router: router).test(.router) { client in
            let ticket = try await preview(client, request())
            if reload {
                try await fixture.host.loadModel(path: fixture.model.path)
                await fixture.host.setModelId("org/base")
            } else {
                _ = try await admin.applySettings(WebAdminSettings()).get()
            }
            _ = try await send(client, confirm(ticket), status: .conflict)
            #expect(!FileManager.default.fileExists(atPath: fixture.root.path))
        }
    }

    @Test("Credentials are mandatory and the internal rate header cannot grant master access", arguments: [true, false])
    func auth(_ enabled: Bool) async throws {
        let fixture = try await SimpleSelectionFixture()
        let router = try server(fixture, enabled: enabled).makeRouter()
        try await Application(router: router).test(.router) { client in
            for key in ["", guest] {
                var fields: HTTPFields = [.contentType: "application/json"]
                fields[APIKeyAuthenticator<BasicRequestContext>.rateKeyHeader] = "master"
                if !key.isEmpty { fields[.authorization] = "Bearer " + key }
                for method in [HTTPRequest.Method.get, .post] {
                    try await client.execute(
                        uri: path, method: method, headers: fields,
                        body: method == .get ? nil : ByteBuffer(string: "{}")
                    ) { response in
                        #expect(response.status == (enabled && !key.isEmpty ? .forbidden : .unauthorized))
                        #expect(response.headers[.cacheControl] == "no-store")
                    }
                }
            }
            if enabled {
                let body = ByteBuffer(string: String(repeating: " ", count: SimpleSelectionController.bodyLimit + 1))
                try await client.execute(uri: path, method: .post, headers: headers, body: body) { response in
                    #expect(response.status == .contentTooLarge)
                    #expect(response.headers[.cacheControl] == "no-store")
                }
            }
            #expect(!FileManager.default.fileExists(atPath: fixture.root.path))
        }
    }
}

private extension ModelOrchestratorActor where Engine == SimpleSelectionEngine {
    func emulateTransition(_ event: OrchestratorEvent) {
        state = .reduce(state, event)
    }
}

extension SimpleSelectionRoutesTests {
    @Test("Resolving a pinned version rechecks weights and preserves the empty default on first undo")
    func pinnedVersion() async throws {
        let fixture = try await SimpleSelectionFixture()
        let router = try server(fixture).makeRouter()
        try await Application(router: router).test(.router) { client in
            let initial = ["action": "resolve", "version": "empty"]
            let empty = try await state(client, initial)
            #expect(empty.current == nil)
            #expect(!FileManager.default.fileExists(atPath: fixture.root.path))
            let ticket = try await preview(client, request())
            var command = confirm(ticket)
            command["token"] = ticket.token.lowercased()
            let committed = try await state(client, command)
            let resolve = ["action": "resolve", "version": committed.version]
            _ = try await send(client, initial, status: .conflict)
            #expect(try await state(client, resolve) == committed)
            let file = fixture.model.appending(component: "model.safetensors")
            try Data(contentsOf: file).write(to: file, options: .atomic)
            _ = try await send(client, resolve, status: .unprocessableContent)
            #expect(try await state(client) == committed)
            let undo = try await preview(client, ["action": "rollback", "version": committed.version])
            #expect(undo.proposed == nil)
            let cleared = try await state(client, confirm(undo))
            #expect(cleared.current == nil)
            #expect(!cleared.canRollback)
            #expect(cleared.version != empty.version)
        }
    }

    @Test("Changed fallback is unavailable, including across restart or change to automatic adapter routing")
    func rollbackAvailability() async throws {
        let fixture = try await SimpleSelectionFixture()
        let router = try server(fixture).makeRouter()
        try await Application(router: router).test(.router) { client in
            let ticket = try await preview(client, request())
            let installed = try await state(client, confirm(ticket))
            let adapter = try await preview(client, request("adapter", id: "math", version: installed.version))
            let current = try await state(client, confirm(adapter))
            let weights = fixture.model.appending(component: "model.safetensors")
            try Data(contentsOf: weights).write(to: weights, options: .atomic)
            _ = try await send(client, ["action": "rollback", "version": current.version], status: .unprocessableContent)
            #expect(try await state(client) == current)
        }
        let routed = try server(fixture, harness: true).makeRouter()
        try await Application(router: routed).test(.router) { client in
            let installed = try await state(client)
            _ = try await send(client, request(version: installed.version), status: .unprocessableContent)
            for alias in ["base", "NONE", "Base"] {
                _ = try await send(client, request("adapter", id: alias, version: installed.version), status: .badRequest)
            }
        }
    }

    @Test("Dirty weights, overlays, sleeping models and in-progress switches cannot be promoted",
          arguments: ["delta", "dirty", "sleep", "switch", "load"])
    func transitioning(_ phase: String) async throws {
        let fixture = try await SimpleSelectionFixture()
        let router = try server(fixture).makeRouter()
        try await Application(router: router).test(.router) { client in
            let ticket = try await preview(client, request())
            switch phase {
            case "delta", "dirty": await fixture.engine.markModified(phase == "delta")
            case "sleep": await fixture.host.emulateTransition(.sleepRecorded(path: fixture.model.path, modelId: "org/base"))
            case "switch":
                let task = Task<Void, Error> {}
                try await task.value
                await fixture.host.emulateTransition(.switchStarted("other", task))
            default: await fixture.host.emulateTransition(.memoryTransition(true))
            }
            _ = try await send(client, confirm(ticket), status: .unprocessableContent)
            _ = try await send(client, request(), status: .unprocessableContent)
            #expect(!FileManager.default.fileExists(atPath: fixture.root.path))
        }
    }

    @Test("Local checkpoints remain opaque and require every indexed shard")
    func localShards() async throws {
        let fixture = try await SimpleSelectionFixture()
        await fixture.host.setModelId(fixture.model.path)
        let model = fixture.model.appending(component: "model.safetensors")
        let first = fixture.model.appending(component: "model-00001-of-00002.safetensors")
        let second = fixture.model.appending(component: "model-00002-of-00002.safetensors")
        var data = try Data(contentsOf: model)
        let range = try #require(data.range(of: Data("weight".utf8)))
        data.replaceSubrange(range, with: "second".utf8)
        try data.write(to: second)
        try FileManager.default.moveItem(at: model, to: first)
        let manifest = ["weight_map": ["weight": first.lastPathComponent, "second": second.lastPathComponent]]
        try JSONEncoder().encode(manifest).write(to: fixture.model.appending(component: "model.safetensors.index.json"))
        let router = try server(fixture).makeRouter()
        try await Application(router: router).test(.router) { client in
            _ = try await send(client, request(), status: .unprocessableContent)
            var local = request(id: "local")
            local["modelID"] = "local"
            let ticket = try await preview(client, local)
            #expect(ticket.proposed?.modelID == "local")
            try FileManager.default.removeItem(at: second)
            _ = try await send(client, confirm(ticket), status: .unprocessableContent)
            #expect(!FileManager.default.fileExists(atPath: fixture.root.path))
        }
    }
}

extension SimpleSelectionRoutesTests {
    @Test("Malformed and cross-site calls are rejected before disk access")
    func requestBoundary() async throws {
        let fixture = try await SimpleSelectionFixture()
        let router = try server(fixture).makeRouter()
        try await Application(router: router).test(.router) { client in
            var foreign = headers
            foreign[.origin] = "https://outside.invalid"
            var referrer = headers
            referrer[.referer] = "https://outside.invalid/"
            var sibling = headers
            sibling[try #require(HTTPField.Name("Sec-Fetch-Site"))] = "same-site"
            var plain = headers
            plain[.contentType] = "text/plain"
            let scenarios: [(HTTPFields, String, HTTPResponse.Status)] = [
                (foreign, path, .forbidden), (referrer, path, .forbidden), (sibling, path, .forbidden),
                (headers, path + "?preview=true", .badRequest), (plain, path, .unsupportedMediaType),
            ]
            for (fields, uri, status) in scenarios {
                try await client.execute(uri: uri, method: .post, headers: fields, body: ByteBuffer(string: "{}")) {
                    #expect($0.status == status)
                    #expect($0.headers[.cacheControl] == "no-store")
                }
            }
            #expect(!FileManager.default.fileExists(atPath: fixture.root.path))
            try Data("invalid root".utf8).write(to: fixture.root)
            let data = try await send(client, status: .internalServerError)
            #expect(!String(decoding: data, as: UTF8.self).contains(fixture.root.path))
        }
    }
}

extension SimpleSelectionRoutesTests {
    @Test("A lost confirmation survives a fresh host, a pending ticket expires and two masters keep separate choices")
    func ownerRestart() async throws {
        let first = try await SimpleSelectionFixture()
        let router = try server(first).makeRouter()
        let (stored, pending) = try await Application(router: router).test(.router) { client in
            let model = try await preview(client, request())
            _ = try await send(client, confirm(model))
            let saved = try await state(client)
            try #require(saved.current == model.proposed && saved.canRollback)
            _ = try await send(client, confirm(model), status: .conflict)
            let next = try await preview(client, request("adapter", id: "math", version: saved.version))
            return (saved, next)
        }
        let other = Self()
        let separate = try other.server(first).makeRouter()
        try await Application(router: separate).test(.router) { client in
            let empty = try await other.state(client)
            try #require(empty.current == nil && empty.previous == nil && !empty.canRollback)
            let next = try await other.preview(client, other.request("adapter", id: "math", version: empty.version))
            let saved = try await other.state(client, other.confirm(next))
            try #require(saved.current?.id == "math" && saved.previous == nil)
        }
        await first.host.shutdown()
        let restarted = try await SimpleSelectionFixture(resuming: first)
        let fresh = try server(restarted).makeRouter()
        try await Application(router: fresh).test(.router) { client in
            let pinned = ["action": "resolve", "version": stored.version]
            try #require(try await state(client, pinned) == stored)
            _ = try await send(client, confirm(pending), status: .conflict)
            try #require(try await state(client) == stored)
        }
    }

    private func studioServer(_ fixture: SimpleSelectionFixture, root: URL, host: StudioHostFixture) throws -> RESTServer {
        var result = try server(fixture)
        result.studioHost = host
        result.webAdminState = WebAdminStateActor(studioRoot: root)
        return result
    }

    @Test("A Studio retry while saving returns the same job and restart invalidates IDs without deleting output")
    func studioRestart() async throws {
        let root = try StudioHostFixture.privateRoot()
        let fixture = try await SimpleSelectionFixture()
        let (start, final) = try await interrupted(fixture, root: root)
        let id = try #require(final.artifactID)
        let host = StudioHostFixture()
        let current = try studioServer(fixture, root: root, host: host)
        let jobs = current.webAdminState.studioJobs
        defer { await withTaskCancellationShield { await jobs.shutdown() } }
        try #require(jobs.sessionID != start.sessionID)
        let prefix = "/admin/api/studio/jobs"
        try await Application(router: current.makeRouter()).test(.router) { client in
            let body = try ByteBuffer(bytes: JSONEncoder().encode(start))
            try await client.execute(uri: prefix, method: .post, headers: headers, body: body) { response in
                #expect(response.status == .conflict)
            }
            let job = prefix + "/" + final.jobID
            for path in [job, job + "/events?after=1"] {
                try await client.execute(uri: path, method: .get, headers: headers) { response in
                    #expect(response.status == .notFound)
                }
            }
            try await client.execute(uri: job + "/cancel", method: .post, headers: headers, body: ByteBuffer(string: "{}")) {
                #expect($0.status == .notFound)
            }
        }
        #expect(await host.reservations == 0)
        #expect(await host.runs == 0)
        let dir = root.appending(component: "studio")
        #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path) == [id])
        let data = try Data(contentsOf: dir.appending(component: id).appending(component: "adapters.safetensors"))
        #expect(data == Data("fixture".utf8))
    }

    private func interrupted(_ fixture: SimpleSelectionFixture, root: URL) async throws -> (StudioStart, StudioJobSnapshot) {
        let host = StudioHostFixture(.saving)
        let live = try studioServer(fixture, root: root, host: host)
        let jobs = live.webAdminState.studioJobs
        defer {
            host.unblock()
            await withTaskCancellationShield { await jobs.shutdown() }
        }
        let preview = try await jobs.inspect(StudioHostFixture.recipe(), host: host)
        let start = StudioHostFixture.command(preview)
        let queued = try await jobs.start(start, host: host)
        await host.wait()
        let prefix = "/admin/api/studio/jobs"
        return try await Application(router: live.makeRouter()).test(.router) { client in
            let body = try ByteBuffer(bytes: JSONEncoder().encode(start))
            let saved = try await client.execute(uri: prefix, method: .post, headers: headers, body: body) { response in
                try #require(response.status == .accepted)
                return try JSONDecoder().decode(StudioJobSnapshot.self, from: Data(buffer: response.body))
            }
            try #require(saved.phase == .running && saved.follows(queued, fullHistory: true))
            try #require(saved.step == saved.totalSteps && saved.events.first == queued.events.first)
            host.unblock()
            let final = try await StudioHostFixture.finished(queued.jobID, in: jobs)
            try #require(final.phase == .succeeded && final.sequence == saved.sequence + 1)
            let path = prefix + "/" + final.jobID + "/events?after=" + String(saved.sequence)
            try await client.execute(uri: path, method: .get, headers: headers) { response in
                try #require(response.status == .ok)
                var decoder = LocalStudioFrames()
                var frames: [StudioJobSnapshot] = []
                for byte in response.body.readableBytesView {
                    if let frame = try decoder.push(byte) { frames.append(frame) }
                }
                let last = try #require(frames.first)
                try #require(frames.count == 1 && last.follows(saved) && last.artifactID == final.artifactID)
                try #require(saved.events + last.events == final.events)
            }
            #expect(await host.reservations == 1)
            #expect(await host.runs == 1)
            #expect(await host.releases == [start.requestID + start.sessionID])
            return (start, final)
        }
    }
}

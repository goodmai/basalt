import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCloud
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("A Compose preview belongs to one active deployment (#1674)", .timeLimit(.minutes(1)))
struct ComposePreviewEpochTests {
    private actor FirstAdmission {
        nonisolated let entered = AsyncStream<Void>.makeStream()
        private var reached = false
        private var ticket: CheckedContinuation<Void, Never>?

        func pauseOnce() async {
            guard !reached else { return }
            reached = true
            await withCheckedContinuation { continuation in
                ticket = continuation
                entered.continuation.yield(())
            }
        }

        func release() {
            reached = true
            ticket?.resume()
            ticket = nil
        }
    }

    private static func source(_ output: String) throws -> ComposeApply {
        let graph = ComposeBlockGraph(
            nodes: [
                ComposeBlockNode(id: "chat", kind: .model, label: "Chat", modelOrRef: "org/chat"),
                ComposeBlockNode(id: "result", kind: .output, label: "Result", modelOrRef: output)
            ],
            edges: [ComposeBlockEdge(from: "chat", to: "result")])
        return ComposeApply(yaml: try graph.compileComposeV3YAML(name: "preview", distillation: nil))
    }

    private static func makeHost(_ gate: FirstAdmission) async throws -> ComposeHost {
        let spec = try ComposeHost.parse(source("text"))
        let chat = ModelOrchestratorActor(engine: MLXInferenceEngine(), telemetry: TelemetryTracker())
        let services = ComposeServices(
            resolve: { $0 }, load: { _, _, _, _ in chat }, decider: { _ in throw BasaltError.modelNotLoaded },
            decisions: { _, _, _, _, _ in nil }, key: { _ in "" }, cloudLimits: { _ in [:] })
        var start = ComposeStart(
            chat: chat, decider: nil, decisions: nil, cloudGate: CloudGate(limits: [:], storage: nil),
            startup: PipelineStages(), besideDecode: true)
        start.admission = ComposeAdmission(sizes: ComposeFileTests.sizes(["org/chat": ComposeFileTests.gb])) {
            await gate.pauseOnce()
            return (16 * ComposeFileTests.gb, .desktop)
        }
        let host = ComposeHost(services: services, spec: spec, start: start)
        try await host.start(defaultDecisions: nil)
        return host
    }

    private static func run(
        _ host: ComposeHost, _ input: ComposeApply, apply: Bool, signal: AsyncStream<Void>.Continuation? = nil
    ) async -> Result<ComposeDiff, BasaltError> {
        defer { signal?.finish() }
        do {
            if apply { return .success(try await host.apply(input)) }
            return .success(try await host.preview(input))
        } catch {
            return .failure(error)
        }
    }

    @Test("An overlapping apply invalidates dry runs on either side of admission", arguments: [false, true])
    func overlapping(applyFirst: Bool) async throws {
        let gate = FirstAdmission()
        let host = try await Self.makeHost(gate)
        let next = try Self.source("json")
        let current = await host.spec
        let target = try ComposeHost.parse(next)
        try #require(current != target)
        async let pending = Self.run(host, next, apply: applyFirst, signal: gate.entered.continuation)
        var waiting = gate.entered.stream.makeAsyncIterator()
        guard await waiting.next() != nil else {
            await gate.release()
            _ = try await pending.get()
            Issue.record("The first request did not reach admission")
            return
        }
        let other = await Self.run(host, next, apply: !applyFirst)
        await gate.release()
        let first = await pending
        let (applied, preview) = applyFirst ? (first, other) : (other, first)
        _ = try applied.get()
        guard case .failure(.serverBusy(retryAfterSeconds: 5)) = preview else {
            Issue.record("A stale Compose dry run passed admission")
            return
        }
        #expect(await host.spec == target)
        let fresh = try await host.preview(next)
        #expect(fresh.refusal == nil && fresh.restart == nil && fresh.reloaded.isEmpty)
    }
}
